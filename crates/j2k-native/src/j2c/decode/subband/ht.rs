// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    add_roi_shift_to_bitplanes, apply_roi_maxshift_inverse_i64, code_block_required_by_index,
    collect_pending_ht_blocks, count_ht_code_blocks, cover_band_block, ht_block_decode,
    ht_code_block_has_decodable_passes, should_decode_ht_sub_band_in_parallel, stored_placement,
    tier1_code_blocks, ComponentInfo, CpuDecodeParallelism, DecodeAllocationBudget, DecodingError,
    DecompositionStorage, Header, HtCodeBlockBatchJob, HtCodeBlockDecodeJob, HtCodeBlockDecoder,
    HtSubBandDecodeJob, Result, SubBand, TileDecodeContext, Vec,
};
use crate::j2c::build::CodeBlockCoding;

#[cfg(feature = "parallel")]
use super::{
    copy_decoded_ht_blocks_to_sub_band, decode_ht_sub_band_blocks_parallel,
    release_coefficient_slab, HtParallelParameters,
};

#[expect(
    clippy::too_many_arguments,
    reason = "this codec boundary keeps geometry, state buffers, and validated options explicit without allocation or indirection"
)]
pub(super) fn decode_sub_band_ht_blocks_i64(
    sub_band_idx: usize,
    sub_band: &SubBand,
    component_info: &ComponentInfo,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'_>,
    header: &Header<'_>,
    num_bitplanes: u8,
    profile_enabled: bool,
) -> Result<()> {
    let coded_bitplanes = add_roi_shift_to_bitplanes(num_bitplanes, component_info.roi_shift, 31)?;
    let stripe_causal = component_info
        .coding_style
        .parameters
        .code_block_style
        .vertically_causal_context;

    for precinct in sub_band
        .precincts
        .clone()
        .map(|idx| &storage.precincts[idx])
    {
        for code_block in precinct
            .code_blocks
            .clone()
            .map(|idx| &storage.code_blocks[idx])
        {
            if code_block.coding != Some(CodeBlockCoding::HighThroughput) {
                continue;
            }
            if !code_block_required_by_index(storage, sub_band_idx, code_block) {
                tile_ctx.debug_counters.skipped_code_blocks += 1;
                continue;
            }

            if !ht_code_block_has_decodable_passes(code_block, coded_bitplanes, header.strict)? {
                continue;
            }

            tile_ctx.operation_control.check()?;
            tile_ctx.debug_counters.decoded_code_blocks += 1;
            ht_block_decode::decode_with_stats(
                code_block,
                coded_bitplanes,
                stripe_causal,
                &mut tile_ctx.ht_block_decode_context,
                storage,
                header.strict,
                Some(&mut tile_ctx.debug_counters.ht_phase_stats),
                profile_enabled,
            )?;

            let base_store = &mut storage.coefficients_i64[sub_band.coefficients.clone()];
            stored_placement(code_block, sub_band).store_rows(
                tile_ctx.ht_block_decode_context.coefficient_rows(),
                base_store,
                sub_band.storage_rect.width() as usize,
                |coefficients, out_row| {
                    for (output, coefficient) in
                        out_row.iter_mut().zip(coefficients.iter().copied())
                    {
                        let coefficient = i64::from(ht_block_decode::coefficient_to_i32(
                            coefficient,
                            coded_bitplanes,
                        ));
                        *output =
                            apply_roi_maxshift_inverse_i64(coefficient, component_info.roi_shift);
                    }
                },
            )?;
        }
    }

    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "this codec boundary keeps geometry, state buffers, and validated options explicit without allocation or indirection"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the ordered JPEG 2000 state machine stays cohesive to preserve marker, packet, pass, and sample order"
)]
pub(super) fn decode_sub_band_ht_blocks(
    sub_band_idx: usize,
    sub_band: &SubBand,
    component_info: &ComponentInfo,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'_>,
    header: &Header<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    num_bitplanes: u8,
    dequantization_step: f32,
    irreversible_midpoint: bool,
    profile_enabled: bool,
) -> Result<()> {
    let coded_bitplanes = add_roi_shift_to_bitplanes(num_bitplanes, component_info.roi_shift, 31)?;
    let stripe_causal = component_info
        .coding_style
        .parameters
        .code_block_style
        .vertically_causal_context;

    if let Some(ht_decoder) = ht_decoder.as_deref_mut() {
        let mut budget = DecodeAllocationBudget::for_storage(storage)?;
        let pending_blocks = collect_pending_ht_blocks(
            sub_band_idx,
            sub_band,
            storage,
            header,
            num_bitplanes,
            component_info.roi_shift,
            &mut budget,
        )?;

        let mut batch_jobs = Vec::new();
        budget.reserve_new(&mut batch_jobs, pending_blocks.len())?;
        for pending in &pending_blocks {
            // A hooked decode stores whole code-blocks.
            let (output_x, output_y) = pending
                .placement
                .whole_target(pending.width, pending.height)?;
            batch_jobs.push(HtCodeBlockBatchJob {
                output_x,
                output_y,
                code_block: HtCodeBlockDecodeJob {
                    data: &pending.combined.data,
                    cleanup_length: pending.combined.cleanup_length,
                    refinement_length: pending.combined.refinement_length,
                    width: pending.width,
                    height: pending.height,
                    output_stride: sub_band.storage_rect.width() as usize,
                    missing_bit_planes: pending.missing_bit_planes,
                    number_of_coding_passes: pending.number_of_coding_passes,
                    num_bitplanes,
                    roi_shift: component_info.roi_shift,
                    stripe_causal,
                    strict: header.strict,
                    dequantization_step,
                },
            });
        }

        let base_store = &mut storage.coefficients[sub_band.coefficients.clone()];
        if ht_decoder.decode_sub_band_with_midpoint(
            HtSubBandDecodeJob {
                width: sub_band.storage_rect.width(),
                height: sub_band.storage_rect.height(),
                jobs: &batch_jobs,
            },
            base_store,
            irreversible_midpoint,
        )? {
            tile_ctx.debug_counters.decoded_code_blocks += batch_jobs.len();
            return Ok(());
        }

        let output_stride = sub_band.storage_rect.width() as usize;
        for job in batch_jobs {
            tile_ctx.operation_control.check()?;
            tile_ctx.debug_counters.decoded_code_blocks += 1;
            let base_idx =
                (job.output_y * sub_band.storage_rect.width()) as usize + job.output_x as usize;
            let output_len = if job.code_block.height == 0 {
                0
            } else {
                output_stride
                    .checked_mul(job.code_block.height as usize - 1)
                    .and_then(|prefix| prefix.checked_add(job.code_block.width as usize))
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?
            };
            ht_decoder.decode_code_block_with_midpoint(
                job.code_block,
                &mut base_store[base_idx..base_idx + output_len],
                irreversible_midpoint,
            )?;
        }

        return Ok(());
    }

    // Only unprofiled Auto can choose parallel decoding; serial decodes need no count.
    let code_block_count =
        if !profile_enabled && cpu_decode_parallelism == CpuDecodeParallelism::Auto {
            count_ht_code_blocks(sub_band_idx, sub_band, storage)?
        } else {
            0
        };
    if !profile_enabled
        && should_decode_ht_sub_band_in_parallel(cpu_decode_parallelism, code_block_count)
    {
        #[cfg(feature = "parallel")]
        {
            let mut budget = DecodeAllocationBudget::for_storage(storage)?;
            let mut collection_budget = budget;
            let pending_result = collect_pending_ht_blocks(
                sub_band_idx,
                sub_band,
                storage,
                header,
                num_bitplanes,
                component_info.roi_shift,
                &mut collection_budget,
            );
            let pending_blocks = match pending_result {
                Ok(pending_blocks) => {
                    budget = collection_budget;
                    pending_blocks
                }
                Err(error)
                    if tile_ctx.parallel_coefficients.capacity() != 0
                        && super::super::reuse::is_capacity_error(&error) =>
                {
                    release_coefficient_slab(
                        &mut tile_ctx.parallel_coefficients,
                        &mut storage.structural_workspace_bytes,
                        #[cfg(test)]
                        &mut tile_ctx.debug_counters.parallel_coefficients,
                        &mut budget,
                    )?;
                    let mut retry_budget = budget;
                    let pending_blocks = collect_pending_ht_blocks(
                        sub_band_idx,
                        sub_band,
                        storage,
                        header,
                        num_bitplanes,
                        component_info.roi_shift,
                        &mut retry_budget,
                    )?;
                    budget = retry_budget;
                    pending_blocks
                }
                Err(error) => return Err(error),
            };
            let decoded_blocks = decode_ht_sub_band_blocks_parallel(
                &pending_blocks,
                sub_band,
                HtParallelParameters {
                    strict: header.strict,
                    num_bitplanes,
                    roi_shift: component_info.roi_shift,
                    stripe_causal,
                    dequantization_step,
                    irreversible_midpoint,
                },
                &mut tile_ctx.ht_task_workspaces,
                &mut tile_ctx.parallel_coefficients,
                &mut storage.structural_workspace_bytes,
                #[cfg(test)]
                &mut tile_ctx.debug_counters.ht_parallel_tasks,
                #[cfg(test)]
                &mut tile_ctx.debug_counters.ht_task_workspace_growths,
                #[cfg(test)]
                &mut tile_ctx.debug_counters.parallel_coefficients,
                &mut budget,
            )?;
            tile_ctx.debug_counters.decoded_code_blocks += decoded_blocks.len();
            copy_decoded_ht_blocks_to_sub_band(
                &decoded_blocks,
                sub_band,
                storage,
                #[cfg(test)]
                &mut tile_ctx.debug_counters.parallel_coefficients,
            )?;
            return Ok(());
        }
    }

    for precinct in sub_band
        .precincts
        .clone()
        .map(|idx| &storage.precincts[idx])
    {
        for code_block in tier1_code_blocks(
            &storage.code_blocks[precinct.code_blocks.clone()],
            storage.tier1_band,
        ) {
            if code_block.coding != Some(CodeBlockCoding::HighThroughput) {
                continue;
            }
            if !code_block_required_by_index(storage, sub_band_idx, code_block) {
                tile_ctx.debug_counters.skipped_code_blocks += 1;
                continue;
            }
            tile_ctx.operation_control.check()?;
            tile_ctx.debug_counters.decoded_code_blocks += 1;

            #[cfg(feature = "simd")]
            if let Some(prepared) = ht_block_decode::prepare_direct_cleanup(
                code_block,
                coded_bitplanes,
                component_info.roi_shift,
                &mut tile_ctx.ht_block_decode_context,
                storage,
                header.strict,
                profile_enabled,
            )? {
                let placement = stored_placement(code_block, sub_band);
                cover_band_block(
                    &mut storage.coefficients,
                    &mut storage.tier1_band_columns,
                    sub_band,
                    placement,
                )?;
                let whole = placement.is_whole(code_block.rect.width(), code_block.rect.height());
                let stored_stride = sub_band.storage_rect.width();
                let base_store = &mut storage.coefficients[sub_band.coefficients.clone()];
                // The decoder writes every row and column of the block, so a
                // block the sub-band stores only part of goes through scratch.
                let (output, output_stride) = if whole {
                    (
                        &mut base_store[placement.target_index(stored_stride as usize)?..],
                        stored_stride,
                    )
                } else {
                    let mut budget = DecodeAllocationBudget::for_storage(storage)?;
                    (
                        super::placement::zeroed_block_scratch(
                            &mut tile_ctx.ht_clipped_block_scratch,
                            code_block.rect.width(),
                            code_block.rect.height(),
                            &mut budget,
                        )?,
                        code_block.rect.width(),
                    )
                };
                if irreversible_midpoint {
                    ht_block_decode::decode_prepared_cleanup_to_f32::<true>(
                        prepared,
                        code_block,
                        coded_bitplanes,
                        header.strict,
                        output,
                        output_stride,
                        dequantization_step,
                        &mut tile_ctx.ht_block_decode_context,
                        &mut tile_ctx.debug_counters.ht_phase_stats,
                    )?;
                } else {
                    ht_block_decode::decode_prepared_cleanup_to_f32::<false>(
                        prepared,
                        code_block,
                        coded_bitplanes,
                        header.strict,
                        output,
                        output_stride,
                        dequantization_step,
                        &mut tile_ctx.ht_block_decode_context,
                        &mut tile_ctx.debug_counters.ht_phase_stats,
                    )?;
                }
                if !whole {
                    placement.copy_from_block(
                        &tile_ctx.ht_clipped_block_scratch,
                        code_block.rect.width(),
                        &mut storage.coefficients[sub_band.coefficients.clone()],
                        stored_stride as usize,
                    )?;
                }
                continue;
            }

            ht_block_decode::decode_with_stats(
                code_block,
                coded_bitplanes,
                stripe_causal,
                &mut tile_ctx.ht_block_decode_context,
                storage,
                header.strict,
                Some(&mut tile_ctx.debug_counters.ht_phase_stats),
                profile_enabled,
            )?;

            let placement = stored_placement(code_block, sub_band);
            cover_band_block(
                &mut storage.coefficients,
                &mut storage.tier1_band_columns,
                sub_band,
                placement,
            )?;
            let base_store = &mut storage.coefficients[sub_band.coefficients.clone()];
            placement.store_rows(
                tile_ctx.ht_block_decode_context.coefficient_rows(),
                base_store,
                sub_band.storage_rect.width() as usize,
                |coefficients, out_row| {
                    ht_block_decode::store_coefficient_row(
                        coefficients,
                        out_row,
                        coded_bitplanes,
                        component_info.roi_shift,
                        irreversible_midpoint,
                        dequantization_step,
                    );
                },
            )?;
        }
    }

    Ok(())
}
