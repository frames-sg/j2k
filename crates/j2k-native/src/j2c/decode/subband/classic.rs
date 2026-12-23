// SPDX-License-Identifier: MIT OR Apache-2.0

//! Original JPEG 2000 Tier-1 execution for one sub-band.

use super::{
    add_roi_shift_to_bitplanes, apply_roi_maxshift_inverse_i64, bitplane,
    classic_decode_job_parameters, code_block_required_by_index, collect_pending_classic_blocks,
    count_classic_code_blocks, cover_band_block, decode_j2k_code_block_scalar_with_workspace,
    decode_j2k_code_block_scalar_with_workspace_midpoint,
    should_decode_classic_sub_band_in_parallel, stored_placement, tier1_code_blocks,
    ComponentParameters, CpuDecodeParallelism, DecodeAllocationBudget, DecodingError,
    HtCodeBlockDecoder, J2kCodeBlockBatchJob, J2kCodeBlockDecodeJob, J2kCodeBlockDecodeWorkspace,
    J2kSubBandDecodeJob, MainHeader, Result, SubBandRecord, TileRecords, TileWorkspace, Vec,
    MAX_BITPLANE_COUNT,
};
use crate::backend::{j2k_code_block_reconstruction, j2k_sub_band_reconstruction};
use crate::j2c::bitplane::{Coefficient, Part1BlockToDecode};
use crate::j2c::decode::state::code_blocks_of;
use crate::measures::{BlockCoder, Dimensions};

use crate::{J2kCodeBlockSegment, J2kCodeBlockStyle, J2kSubBandType};

#[cfg(feature = "parallel")]
use super::{
    copy_decoded_classic_blocks_to_sub_band, decode_classic_sub_band_blocks_parallel,
    release_coefficient_slab,
};

/// A sub-band's share of each classic code-block decode job.
#[derive(Clone, Copy)]
pub(super) struct ClassicJobParameters {
    pub(super) sub_band_kind: J2kSubBandType,
    pub(super) style: J2kCodeBlockStyle,
    pub(super) strict: bool,
    pub(super) total_bitplanes: u8,
    pub(super) roi_shift: u8,
    pub(super) dequantization_step: f32,
    pub(super) irreversible_midpoint: bool,
}

impl ClassicJobParameters {
    /// The decode job for one code block of the sub-band, whose payload
    /// `data` splits into `segments`, with rows `output_stride` samples apart.
    #[expect(
        clippy::too_many_arguments,
        reason = "the block's own job fields are passed explicitly, as the job names them"
    )]
    pub(super) fn job<'a>(
        self,
        data: &'a [u8],
        segments: &'a [J2kCodeBlockSegment],
        width: u32,
        height: u32,
        output_stride: usize,
        zero_bit_planes: u8,
        number_of_coding_passes: u8,
    ) -> J2kCodeBlockDecodeJob<'a> {
        J2kCodeBlockDecodeJob {
            data,
            segments,
            width,
            height,
            output_stride,
            missing_bit_planes: zero_bit_planes,
            number_of_coding_passes,
            total_bitplanes: self.total_bitplanes,
            roi_shift: self.roi_shift,
            sub_band_type: self.sub_band_kind,
            style: self.style,
            strict: self.strict,
            dequantization_step: self.dequantization_step,
        }
    }

    /// Decode `job` with the CPU decoder, reconstructing at the midpoint when
    /// the sub-band asks for it.
    pub(super) fn decode(
        self,
        job: J2kCodeBlockDecodeJob<'_>,
        output: &mut [f32],
        workspace: &mut J2kCodeBlockDecodeWorkspace,
    ) -> Result<()> {
        if self.irreversible_midpoint {
            decode_j2k_code_block_scalar_with_workspace_midpoint(job, output, workspace)
        } else {
            decode_j2k_code_block_scalar_with_workspace(job, output, workspace)
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the Tier-1 boundary keeps geometry, state buffers, and validated options explicit"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the ordered JPEG 2000 Tier-1 state machine stays cohesive across scalar, parallel, and adapter paths"
)]
pub(super) fn decode_sub_band_classic_blocks(
    sub_band_index: usize,
    sub_band: &SubBandRecord,
    component: &ComponentParameters,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'_>,
    main_header: &MainHeader<'_>,
    decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    num_bitplanes: u8,
    dequantization_step: f32,
    irreversible_midpoint: bool,
) -> Result<()> {
    let coded_bitplanes =
        add_roi_shift_to_bitplanes(num_bitplanes, component.roi_shift, MAX_BITPLANE_COUNT)?;
    if records.decodes_integers {
        return decode_sub_band_classic_blocks_i64(
            sub_band_index,
            sub_band,
            component,
            workspace,
            records,
            main_header,
            coded_bitplanes,
        );
    }

    let (sub_band_type, style) = classic_decode_job_parameters(sub_band.kind, component);
    let parameters = ClassicJobParameters {
        sub_band_kind: sub_band_type,
        style,
        strict: main_header.damage_is_error,
        total_bitplanes: num_bitplanes,
        roi_shift: component.roi_shift,
        dequantization_step,
        irreversible_midpoint,
    };
    if let Some(decoder) = decoder.as_deref_mut() {
        let mut budget = DecodeAllocationBudget::for_storage(records)?;
        let pending_blocks = collect_pending_classic_blocks(
            sub_band_index,
            sub_band,
            component,
            records,
            &mut budget,
        )?;
        let mut batch_jobs = Vec::new();
        budget.reserve_new(&mut batch_jobs, pending_blocks.len())?;
        for pending in &pending_blocks {
            // A hooked decode stores whole code-blocks.
            let (output_x, output_y) = pending
                .placement
                .whole_target(pending.width, pending.height)?;
            batch_jobs.push(J2kCodeBlockBatchJob {
                output_x,
                output_y,
                code_block: parameters.job(
                    &pending.combined_data,
                    &pending.segments,
                    pending.width,
                    pending.height,
                    sub_band.stored_area.width() as usize,
                    pending.zero_bit_planes,
                    pending.number_of_coding_passes,
                ),
            });
        }

        let base_store = &mut records.coefficients_f32[sub_band.coefficients.clone()];
        let sub_band_job = J2kSubBandDecodeJob {
            width: sub_band.stored_area.width(),
            height: sub_band.stored_area.height(),
            jobs: &batch_jobs,
        };
        let reconstruction = j2k_sub_band_reconstruction(&sub_band_job, irreversible_midpoint);
        if decoder.decode_j2k_sub_band_with_reconstruction(
            sub_band_job,
            base_store,
            reconstruction,
        )? {
            workspace.debug_counters.decoded_code_blocks += batch_jobs.len();
            return Ok(());
        }

        let (workspace_width, workspace_height) =
            batch_jobs
                .iter()
                .fold((0_u32, 0_u32), |(width, height), job| {
                    (
                        width.max(job.code_block.width),
                        height.max(job.code_block.height),
                    )
                });
        let planned_workspace =
            bitplane::classic_decode_workspace_bytes(workspace_width, workspace_height)?;
        budget.include_bytes(planned_workspace)?;
        let mut scalar_workspace = J2kCodeBlockDecodeWorkspace::default();
        scalar_workspace.prepare(workspace_width, workspace_height)?;
        let actual_workspace = scalar_workspace.allocated_bytes()?;
        if actual_workspace > planned_workspace {
            budget.include_bytes(actual_workspace - planned_workspace)?;
        }

        let output_stride = sub_band.stored_area.width() as usize;
        for job in batch_jobs {
            workspace.operation_control.check()?;
            workspace.debug_counters.decoded_code_blocks += 1;
            let base_idx =
                (job.output_y * sub_band.stored_area.width()) as usize + job.output_x as usize;
            let output_len = if job.code_block.height == 0 {
                0
            } else {
                output_stride
                    .checked_mul(job.code_block.height as usize - 1)
                    .and_then(|prefix| prefix.checked_add(job.code_block.width as usize))
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?
            };
            let output_slice = &mut base_store[base_idx..base_idx + output_len];
            let reconstruction =
                j2k_code_block_reconstruction(&job.code_block, irreversible_midpoint);
            if decoder.decode_j2k_code_block_with_reconstruction(
                job.code_block,
                output_slice,
                reconstruction,
            )? {
                continue;
            }
            parameters.decode(job.code_block, output_slice, &mut scalar_workspace)?;
        }
        return Ok(());
    }

    // Only Auto can choose parallel decoding; serial decodes need no count.
    let code_block_count = if cpu_decode_parallelism == CpuDecodeParallelism::Auto {
        count_classic_code_blocks(sub_band_index, sub_band, records)?
    } else {
        0
    };
    if should_decode_classic_sub_band_in_parallel(cpu_decode_parallelism, code_block_count) {
        #[cfg(feature = "parallel")]
        {
            let mut budget = DecodeAllocationBudget::for_storage(records)?;
            let mut collection_budget = budget;
            let pending_result = collect_pending_classic_blocks(
                sub_band_index,
                sub_band,
                component,
                records,
                &mut collection_budget,
            );
            let pending_blocks = match pending_result {
                Ok(pending_blocks) => {
                    budget = collection_budget;
                    pending_blocks
                }
                Err(error)
                    if workspace.parallel_coefficients.capacity() != 0
                        && super::super::reuse::is_capacity_error(&error) =>
                {
                    release_coefficient_slab(
                        &mut workspace.parallel_coefficients,
                        &mut records.structural_workspace_bytes,
                        #[cfg(test)]
                        &mut workspace.debug_counters.parallel_coefficients,
                        &mut budget,
                    )?;
                    let mut retry_budget = budget;
                    let pending_blocks = collect_pending_classic_blocks(
                        sub_band_index,
                        sub_band,
                        component,
                        records,
                        &mut retry_budget,
                    )?;
                    budget = retry_budget;
                    pending_blocks
                }
                Err(error) => return Err(error),
            };
            let decoded_blocks = decode_classic_sub_band_blocks_parallel(
                &pending_blocks,
                sub_band,
                parameters,
                &mut workspace.parallel_coefficients,
                &mut records.structural_workspace_bytes,
                #[cfg(test)]
                &mut workspace.debug_counters.parallel_coefficients,
                &mut budget,
            )?;
            workspace.debug_counters.decoded_code_blocks += decoded_blocks.len();
            copy_decoded_classic_blocks_to_sub_band(
                &decoded_blocks,
                sub_band,
                records,
                #[cfg(test)]
                &mut workspace.debug_counters.parallel_coefficients,
            )?;
            return Ok(());
        }
    }

    for precinct in &records.precincts[sub_band.precincts.clone()] {
        for code_block in tier1_code_blocks(
            &records.code_blocks[precinct.code_blocks.clone()],
            records.tier1_band,
        ) {
            if code_block.block_coder != Some(BlockCoder::Part1) {
                continue;
            }
            if !code_block_required_by_index(records, sub_band_index, code_block) {
                workspace.debug_counters.skipped_code_blocks += 1;
                continue;
            }
            workspace.operation_control.check()?;
            workspace.debug_counters.decoded_code_blocks += 1;
            let placement = stored_placement(code_block, sub_band);
            let output_stride = sub_band.stored_area.width() as usize;

            bitplane::decode(
                code_block,
                &Part1BlockToDecode {
                    size: Dimensions {
                        width: code_block.area.width(),
                        height: code_block.area.height(),
                    },
                    zero_bit_planes: code_block.zero_bit_planes,
                    pass_count: code_block.passes_to_decode,
                    magnitude_bit_planes: coded_bitplanes,
                    sub_band_kind: sub_band.kind,
                    style: component.coding.parameters.code_block_style,
                    damage_is_error: main_header.damage_is_error,
                },
                records,
                &mut workspace.classic_segments,
                &mut workspace.classic_block,
            )?;
            cover_band_block(
                &mut records.coefficients_f32,
                &mut records.tier1_band_columns,
                sub_band,
                placement,
            )?;
            let base_store = &mut records.coefficients_f32[sub_band.coefficients.clone()];
            let midpoint = workspace
                .classic_block
                .midpoint_reconstructor(code_block.passes_to_decode, component.roi_shift);
            let write_row = |coefficients: &[Coefficient], out_row: &mut [_]| {
                midpoint.reconstruct_row(
                    coefficients,
                    out_row,
                    dequantization_step,
                    irreversible_midpoint,
                );
            };
            let classic_block = &mut workspace.classic_block;
            classic_block.try_for_each_row(placement.kept_rows(), |index, row| {
                placement.store_row((index, row), base_store, output_stride, write_row)
            })?;
        }
    }
    Ok(())
}

fn decode_sub_band_classic_blocks_i64(
    sub_band_index: usize,
    sub_band: &SubBandRecord,
    component: &ComponentParameters,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'_>,
    main_header: &MainHeader<'_>,
    coded_bitplanes: u8,
) -> Result<()> {
    for code_block in code_blocks_of(&records.precincts, &records.code_blocks, sub_band) {
        if code_block.block_coder != Some(BlockCoder::Part1) {
            continue;
        }
        if !code_block_required_by_index(records, sub_band_index, code_block) {
            workspace.debug_counters.skipped_code_blocks += 1;
            continue;
        }
        workspace.operation_control.check()?;
        workspace.debug_counters.decoded_code_blocks += 1;
        let placement = stored_placement(code_block, sub_band);
        let output_stride = sub_band.stored_area.width() as usize;

        bitplane::decode(
            code_block,
            &Part1BlockToDecode {
                size: Dimensions {
                    width: code_block.area.width(),
                    height: code_block.area.height(),
                },
                zero_bit_planes: code_block.zero_bit_planes,
                pass_count: code_block.passes_to_decode,
                magnitude_bit_planes: coded_bitplanes,
                sub_band_kind: sub_band.kind,
                style: component.coding.parameters.code_block_style,
                damage_is_error: main_header.damage_is_error,
            },
            records,
            &mut workspace.classic_segments,
            &mut workspace.classic_block,
        )?;
        let base_store = &mut records.coefficients_i64[sub_band.coefficients.clone()];
        let midpoint = workspace
            .classic_block
            .midpoint_reconstructor(code_block.passes_to_decode, component.roi_shift);
        let write_row = |coefficients: &[Coefficient], out_row: &mut [_]| {
            for (output, coefficient) in out_row.iter_mut().zip(coefficients.iter().copied()) {
                *output = apply_roi_maxshift_inverse_i64(
                    midpoint.reconstruct_reversible(coefficient),
                    component.roi_shift,
                );
            }
        };
        let classic_block = &mut workspace.classic_block;
        classic_block.try_for_each_row(placement.kept_rows(), |index, row| {
            placement.store_row((index, row), base_store, output_stride, write_row)
        })?;
    }
    Ok(())
}
