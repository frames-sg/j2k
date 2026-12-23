// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    add_roi_shift_to_bitplanes, apply_roi_maxshift_inverse_i64, bitplane,
    classic_decode_job_parameters, collect_classic_code_block_data,
    decode_j2k_code_block_scalar_with_workspace,
    decode_j2k_code_block_scalar_with_workspace_midpoint, ht_block_decode,
    ht_code_block_has_decodable_passes, sub_band_decode_parameters, CodeBlockRecord,
    ComponentParameters, CpuDecodeParallelism, DecodeAllocationBudget, DecodingError,
    HtCodeBlockBatchJob, HtCodeBlockDecodeJob, HtCodeBlockDecoder, HtSubBandDecodeJob,
    J2kCodeBlockBatchJob, J2kCodeBlockDecodeJob, J2kCodeBlockDecodeWorkspace, J2kSubBandDecodeJob,
    MainHeader, Result, SubBandDecodeParameters, SubBandRecord, TileRecords, TileToDecode,
    TileWorkspace, Vec, MAX_BITPLANE_COUNT,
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
    copy_decoded_classic_blocks_to_sub_band, copy_decoded_ht_blocks_to_sub_band,
    DecodedBlockToPlace,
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
    tile: &TileToDecode<'a>,
    components: Range<usize>,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    main_header: &MainHeader<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
) -> Result<()> {
    #[cfg(feature = "parallel")]
    let cpu_decode_parallelism = match tile_parallel::plan_tile_route(
        tile,
        components.clone(),
        workspace,
        records,
        main_header,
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
            records.coefficients_f32.fill(0.0);
            records.coefficients_i64.fill(0);
            records.stale_coefficients = false;
            CpuDecodeParallelism::Serial
        }
    };
    if core::mem::take(&mut records.stale_coefficients) {
        records.coefficients_f32.fill(0.0);
        records.coefficients_i64.fill(0);
    }

    let component_list = tile
        .components
        .get(components.clone())
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    for (component, component_parameters) in components.zip(component_list) {
        // The finest levels aren't needed for an image of reduced size.
        let needed = component_parameters.resolution_levels() - main_header.omitted_resolutions;
        for resolution in 0..needed {
            let sub_bands = records.tile_components[component]
                .sub_bands_added(resolution, &records.decomposition_levels);
            for sub_band_index in sub_bands {
                decode_sub_band_bitplanes(
                    sub_band_index,
                    resolution,
                    component_parameters,
                    workspace,
                    records,
                    main_header,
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
    sub_band_index: usize,
    resolution: u8,
    component: &ComponentParameters,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'_>,
    main_header: &MainHeader<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
) -> Result<()> {
    workspace.operation_control.check()?;
    let sub_band = records.sub_bands[sub_band_index].clone();
    let SubBandDecodeParameters {
        dequantization_step,
        irreversible_midpoint,
        num_bitplanes,
    } = sub_band_decode_parameters(&sub_band, resolution, component)?;
    let style = component.coding.parameters.code_block_style;

    if style.mixed() {
        decode_sub_band_classic_blocks(
            sub_band_index,
            &sub_band,
            component,
            workspace,
            records,
            main_header,
            ht_decoder,
            cpu_decode_parallelism,
            num_bitplanes,
            dequantization_step,
            irreversible_midpoint,
        )?;
        if records.decodes_integers {
            return decode_sub_band_ht_blocks_i64(
                sub_band_index,
                &sub_band,
                component,
                workspace,
                records,
                main_header,
                num_bitplanes,
                profile_enabled,
            );
        }
        return decode_sub_band_ht_blocks(
            sub_band_index,
            &sub_band,
            component,
            workspace,
            records,
            main_header,
            ht_decoder,
            cpu_decode_parallelism,
            num_bitplanes,
            dequantization_step,
            irreversible_midpoint,
            profile_enabled,
        );
    }

    if style.high_throughput() {
        if records.decodes_integers {
            decode_sub_band_ht_blocks_i64(
                sub_band_index,
                &sub_band,
                component,
                workspace,
                records,
                main_header,
                num_bitplanes,
                profile_enabled,
            )?;
            return Ok(());
        }
        decode_sub_band_ht_blocks(
            sub_band_index,
            &sub_band,
            component,
            workspace,
            records,
            main_header,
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
        sub_band_index,
        &sub_band,
        component,
        workspace,
        records,
        main_header,
        ht_decoder,
        cpu_decode_parallelism,
        num_bitplanes,
        dequantization_step,
        irreversible_midpoint,
    )
}

/// Where `code_block` lands in `sub_band`'s stored rectangle.
pub(super) fn stored_placement(
    code_block: &CodeBlockRecord,
    sub_band: &SubBandRecord,
) -> BlockPlacement {
    BlockPlacement::new(code_block.area, sub_band.stored_area)
}

/// Before the serial Tier-1 writes `placement` into `sub_band`'s band in a
/// band decode that left the band unzeroed: zero the band's columns between
/// the `written` ones (see [`TileRecords::tier1_band_columns`],
/// passed with its `coefficients`) and the block's first. A column a block
/// writes was zeroed or written by no earlier block, so the block's samples
/// are final, and once the band decode zeroes the columns after the last,
/// no column holds a previous band's samples. The band decode checked that
/// every block of the band spans all its rows.
pub(super) fn cover_band_block(
    coefficients: &mut [f32],
    written: &mut Option<u32>,
    sub_band: &SubBandRecord,
    placement: BlockPlacement,
) -> Result<()> {
    let Some(columns) = *written else {
        return Ok(());
    };
    if placement.width == 0 || placement.height == 0 {
        return Ok(());
    }
    let rows = sub_band.stored_area.height();
    if placement.target_y != 0 || placement.height != rows {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let store = coefficients
        .get_mut(sub_band.coefficients.clone())
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    zero_columns(
        store,
        sub_band.stored_area.width() as usize,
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
    blocks: &[CodeBlockRecord],
    band_y0: Option<u32>,
) -> &[CodeBlockRecord] {
    let Some(band_y0) = band_y0 else {
        return blocks;
    };
    let start = blocks.partition_point(|block| block.area.y.start() < band_y0);
    let end = blocks.partition_point(|block| block.area.y.start() <= band_y0);
    &blocks[start..end]
}

pub(super) fn code_block_required_by_index(
    records: &TileRecords<'_>,
    sub_band_index: usize,
    code_block: &CodeBlockRecord,
) -> bool {
    records
        .region_plan
        .as_ref()
        .is_none_or(|plan| plan.code_block_required(sub_band_index, code_block.area))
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
