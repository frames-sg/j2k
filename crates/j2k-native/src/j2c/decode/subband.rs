// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    add_roi_shift_to_bitplanes, apply_roi_maxshift_inverse_i64, bitplane,
    classic_decode_job_parameters, collect_classic_code_block_data,
    decode_j2k_code_block_scalar_with_workspace,
    decode_j2k_code_block_scalar_with_workspace_midpoint, ht_block_decode,
    ht_code_block_has_decodable_passes, sub_band_decode_parameters, CodeBlock, ComponentInfo,
    CpuDecodeParallelism, DecodeAllocationBudget, DecodingError, DecompositionStorage, Header,
    HtCodeBlockBatchJob, HtCodeBlockDecodeJob, HtCodeBlockDecoder, HtSubBandDecodeJob,
    J2kCodeBlockBatchJob, J2kCodeBlockDecodeJob, J2kCodeBlockDecodeWorkspace, J2kSubBandDecodeJob,
    Result, SubBand, SubBandDecodeParameters, Tile, TileDecodeContext, Vec, MAX_BITPLANE_COUNT,
};

use core::ops::Range;

#[cfg(feature = "parallel")]
fn charge_actual_workspace(
    budget: &mut DecodeAllocationBudget,
    planned: usize,
    actual: usize,
) -> Result<()> {
    if actual > planned {
        budget.include_bytes(actual - planned)
    } else {
        budget.release_bytes(planned - actual)
    }
}

mod classic;
mod ht;
#[cfg(feature = "parallel")]
mod parallel;
mod pending;
mod placement;
#[cfg(feature = "parallel")]
mod tile_parallel;
use self::classic::decode_sub_band_classic_blocks;
#[cfg(feature = "parallel")]
use self::classic::ClassicJobParameters;
use self::ht::{decode_sub_band_ht_blocks, decode_sub_band_ht_blocks_i64};
#[cfg(all(feature = "parallel", not(test)))]
use self::parallel::{copy_decoded_classic_blocks_to_sub_band, copy_decoded_ht_blocks_to_sub_band};
#[cfg(all(test, feature = "parallel"))]
pub(super) use self::parallel::{
    copy_decoded_classic_blocks_to_sub_band, copy_decoded_ht_blocks_to_sub_band, DecodedBlock,
};
#[cfg(feature = "parallel")]
use self::parallel::{
    decode_classic_sub_band_blocks_parallel, decode_ht_sub_band_blocks_parallel,
    release_coefficient_slab, HtParallelParameters,
};
use self::pending::{collect_pending_classic_blocks, collect_pending_ht_blocks};
pub(in crate::j2c::decode) use self::pending::{count_classic_code_blocks, count_ht_code_blocks};
pub(in crate::j2c::decode) use self::placement::zero_columns;
pub(crate) use self::placement::BlockPlacement;
#[cfg(all(test, feature = "parallel"))]
pub(crate) use self::tile_parallel::MIN_BAND_WORK;
#[cfg(feature = "parallel")]
pub(in crate::j2c::decode) use self::tile_parallel::{
    plan_band_route, plan_band_route_beside, pool_entry_bytes, routes_tile, BandOutput, BandRoute,
    BandRouting, BlockScratch, PayloadSource, LOCK_BYTES,
};

/// Decode the code-blocks of the tile's `components` into their sub-bands.
#[expect(
    clippy::too_many_arguments,
    reason = "this codec boundary keeps geometry, state buffers, and validated options explicit without allocation or indirection"
)]
pub(crate) fn decode_component_tile_bit_planes<'a>(
    tile: &Tile<'a>,
    components: Range<usize>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    header: &Header<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
) -> Result<()> {
    #[cfg(feature = "parallel")]
    let cpu_decode_parallelism = match tile_parallel::plan_tile_route(
        tile,
        components.clone(),
        tile_ctx,
        storage,
        header,
        ht_decoder,
        cpu_decode_parallelism,
    ) {
        Ok(tile_parallel::TileRoute::Decoded) => return Ok(()),
        Ok(tile_parallel::TileRoute::PerSubBand) => cpu_decode_parallelism,
        Ok(tile_parallel::TileRoute::Serial) => CpuDecodeParallelism::Serial,
        Err(_) => {
            // Planning can fail in a later band before earlier blocks decode,
            // and workers can fail in any order. Retry serially to preserve
            // the serial error. Skipped blocks need zeros after partial writes.
            // Storage holds either this component or the whole active tile.
            storage.coefficients.fill(0.0);
            storage.coefficients_i64.fill(0);
            storage.stale_coefficients = false;
            CpuDecodeParallelism::Serial
        }
    };
    if core::mem::take(&mut storage.stale_coefficients) {
        storage.coefficients.fill(0.0);
        storage.coefficients_i64.fill(0);
    }

    let component_infos = tile
        .component_infos
        .get(components.clone())
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    for (tile_decompositions_idx, component_info) in components.zip(component_infos) {
        // Only decode the resolution levels we actually care about.
        for resolution in
            0..component_info.num_resolution_levels() - header.skipped_resolution_levels
        {
            let tile_composition = &storage.tile_decompositions[tile_decompositions_idx];
            let sub_band_iter = tile_composition.sub_band_iter(resolution, &storage.decompositions);

            for sub_band_idx in sub_band_iter {
                decode_sub_band_bitplanes(
                    sub_band_idx,
                    resolution,
                    component_info,
                    tile_ctx,
                    storage,
                    header,
                    ht_decoder,
                    cpu_decode_parallelism,
                    profile_enabled,
                )?;
            }
        }
    }

    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "this codec boundary keeps geometry, state buffers, and validated options explicit without allocation or indirection"
)]
pub(super) fn decode_sub_band_bitplanes(
    sub_band_idx: usize,
    resolution: u8,
    component_info: &ComponentInfo,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'_>,
    header: &Header<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
) -> Result<()> {
    tile_ctx.operation_control.check()?;
    let sub_band = storage.sub_bands[sub_band_idx].clone();
    let SubBandDecodeParameters {
        dequantization_step,
        irreversible_midpoint,
        num_bitplanes,
    } = sub_band_decode_parameters(&sub_band, resolution, component_info)?;
    let style = component_info.coding_style.parameters.code_block_style;

    if style.allows_mixed_block_coding() {
        decode_sub_band_classic_blocks(
            sub_band_idx,
            &sub_band,
            component_info,
            tile_ctx,
            storage,
            header,
            ht_decoder,
            cpu_decode_parallelism,
            num_bitplanes,
            dequantization_step,
            irreversible_midpoint,
        )?;
        if storage.exact_integer_decode {
            return decode_sub_band_ht_blocks_i64(
                sub_band_idx,
                &sub_band,
                component_info,
                tile_ctx,
                storage,
                header,
                num_bitplanes,
                profile_enabled,
            );
        }
        return decode_sub_band_ht_blocks(
            sub_band_idx,
            &sub_band,
            component_info,
            tile_ctx,
            storage,
            header,
            ht_decoder,
            cpu_decode_parallelism,
            num_bitplanes,
            dequantization_step,
            irreversible_midpoint,
            profile_enabled,
        );
    }

    if style.uses_high_throughput_block_coding() {
        if storage.exact_integer_decode {
            decode_sub_band_ht_blocks_i64(
                sub_band_idx,
                &sub_band,
                component_info,
                tile_ctx,
                storage,
                header,
                num_bitplanes,
                profile_enabled,
            )?;
            return Ok(());
        }
        decode_sub_band_ht_blocks(
            sub_band_idx,
            &sub_band,
            component_info,
            tile_ctx,
            storage,
            header,
            ht_decoder,
            cpu_decode_parallelism,
            num_bitplanes,
            dequantization_step,
            irreversible_midpoint,
            profile_enabled,
        )?;
        return Ok(());
    }
    decode_sub_band_classic_blocks(
        sub_band_idx,
        &sub_band,
        component_info,
        tile_ctx,
        storage,
        header,
        ht_decoder,
        cpu_decode_parallelism,
        num_bitplanes,
        dequantization_step,
        irreversible_midpoint,
    )
}

/// Where `code_block` lands in `sub_band`'s stored rectangle.
pub(super) fn stored_placement(code_block: &CodeBlock, sub_band: &SubBand) -> BlockPlacement {
    BlockPlacement::new(code_block.rect, sub_band.storage_rect)
}

/// Before the serial Tier-1 writes `placement` into `sub_band`'s band in a
/// band decode that left the band unzeroed: zero the band's columns between
/// the `written` ones (see [`DecompositionStorage::tier1_band_columns`],
/// passed with its `coefficients`) and the block's first. A column a block
/// writes was zeroed or written by no earlier block, so the block's samples
/// are final, and once the band decode zeroes the columns after the last,
/// no column holds a previous band's samples. The band decode checked that
/// every block of the band spans all its rows.
pub(super) fn cover_band_block(
    coefficients: &mut [f32],
    written: &mut Option<u32>,
    sub_band: &SubBand,
    placement: BlockPlacement,
) -> Result<()> {
    let Some(columns) = *written else {
        return Ok(());
    };
    if placement.width == 0 || placement.height == 0 {
        return Ok(());
    }
    let rows = sub_band.storage_rect.height();
    if placement.target_y != 0 || placement.height != rows {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let store = coefficients
        .get_mut(sub_band.coefficients.clone())
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    zero_columns(
        store,
        sub_band.storage_rect.width() as usize,
        rows as usize,
        columns as usize..placement.target_x.max(columns) as usize,
    )?;
    let end = placement
        .target_x
        .checked_add(placement.width)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    *written = Some(columns.max(end));
    Ok(())
}

/// Code-blocks are built in row order within each precinct. A banded Tier-1
/// decode visits only the row it is decoding; whole-window paths visit all.
pub(in crate::j2c::decode) fn tier1_code_blocks(
    blocks: &[CodeBlock],
    band_y0: Option<u32>,
) -> &[CodeBlock] {
    let Some(band_y0) = band_y0 else {
        return blocks;
    };
    let start = blocks.partition_point(|block| block.rect.y0 < band_y0);
    let end = blocks.partition_point(|block| block.rect.y0 <= band_y0);
    &blocks[start..end]
}

pub(super) fn code_block_required_by_index(
    storage: &DecompositionStorage<'_>,
    sub_band_idx: usize,
    code_block: &CodeBlock,
) -> bool {
    storage
        .roi_plan
        .as_ref()
        .is_none_or(|plan| plan.code_block_required(sub_band_idx, code_block.rect))
}

pub(crate) fn should_decode_classic_sub_band_in_parallel(
    parallelism: CpuDecodeParallelism,
    code_block_count: usize,
) -> bool {
    // As for HT, one worker decodes straight into the sub-band: staging would
    // give every block its own workspace and copy the slab back.
    should_decode_ht_sub_band_in_parallel(parallelism, code_block_count)
}

pub(crate) fn should_decode_ht_sub_band_in_parallel(
    parallelism: CpuDecodeParallelism,
    code_block_count: usize,
) -> bool {
    parallelism == CpuDecodeParallelism::Auto && code_block_count >= 4 && {
        // One worker cannot overlap HT entropy jobs; keep its existing serial
        // workspace instead of collecting and scattering parallel staging.
        #[cfg(feature = "parallel")]
        {
            rayon::current_num_threads() > 1
        }
        #[cfg(not(feature = "parallel"))]
        {
            false
        }
    }
}
