// SPDX-License-Identifier: MIT OR Apache-2.0

//! Banded Tier-1 for the row-streamed region IDWT.
//!
//! The streamed IDWT reads each stored sub-band one row at a time, top to
//! bottom, and never returns to a row it has read. So Tier-1 can decode a
//! sub-band one band at a time, the code-blocks of one code-block row, just
//! before the IDWT reads the band's first row, and keep only that band.
//!
//! Every band of every sub-band is decoded once and in order, including bands
//! the IDWT never reads, so a decode visits, decodes and rejects the same
//! code-blocks as the whole-window path. Only the order differs, so when a
//! banded decode fails, Tier-1 reruns over whole windows to report the error
//! the whole-window path would.

use super::record_workspace;
use super::{
    decode_component_tile_bit_planes_budgeted, tier1, CpuDecodeParallelism, DecodeProfileTimings,
    MainHeader, Result, TileRecords, TileToDecode, TileWorkspace,
};
use crate::error::{DecodeError, DecodingError};
use crate::j2c::build;
use crate::j2c::codestream::Transformation;
use crate::profile;

mod ring;
mod schedule;

#[cfg(feature = "parallel")]
pub(super) use self::ring::TileLines;
pub(super) use self::ring::{
    line_reconstructions, plan_tile_lines, take_line_buffer, RowOutput, RowTarget,
};
use self::schedule::{decode_bands, stream_rows};

/// Uses only what is known before the tile is laid out, so `streams_rows` can
/// require it of every tile up front. Bands decode on the calling thread, so
/// they apply only where Tier-1 is serial anyway.
pub(super) fn applies(
    main_header: &MainHeader<'_>,
    tile: &TileToDecode<'_>,
    parallelism: CpuDecodeParallelism,
    clip_to_idwt_windows: bool,
) -> bool {
    clip_to_idwt_windows
        && tier1_runs_serially(parallelism)
        && tile
            .components
            .iter()
            .all(|component| component.decomposition_levels() > main_header.omitted_resolutions)
}

pub(super) fn tier1_runs_serially(parallelism: CpuDecodeParallelism) -> bool {
    #[cfg(feature = "parallel")]
    {
        parallelism != CpuDecodeParallelism::Auto || rayon::current_num_threads() < 2
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = parallelism;
        true
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the banded stage shares decode_tile's state and profiling explicitly"
)]
pub(super) fn decode_component<'a>(
    tile: &TileToDecode<'a>,
    component_index: usize,
    main_header: &MainHeader<'_>,
    tile_workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    transform: Transformation,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
) -> Result<()> {
    let stage_start = profile::profile_now(profile_enabled);
    let workspace = tier1::prepare_tier1_workspace(
        tile,
        component_index..component_index + 1,
        main_header,
        tile_workspace,
        records,
    )?;
    let mut tier1_us = 0;
    let result = decode_bands(
        tile,
        component_index,
        main_header,
        tile_workspace,
        records,
        transform,
        profile_enabled,
        &mut tier1_us,
    );
    tier1::release_tier1_workspace(tile_workspace, records, &workspace)?;
    let elapsed = profile::elapsed_us(stage_start);
    profile_timings.codeblock_us += tier1_us;
    profile_timings.idwt_us += elapsed.saturating_sub(tier1_us);
    result.map_err(|banded_error| {
        whole_window_error(
            tile,
            component_index,
            main_header,
            tile_workspace,
            records,
            banded_error,
        )
    })
}

/// Decode every component of a banded tile together and hand the region's
/// rows to `target` as they are finished: each output row of every
/// component, transformed as [`super::store::transform_streamed_rows`] transforms
/// the planes, then the bands the IDWT never reached.
pub(super) fn decode_tile_rows<'a>(
    tile: &TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    tile_workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    target: RowTarget<'_, '_>,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
) -> Result<()> {
    // `streams_rows` required serial or pool bands of every tile, and a
    // declined pool route falls back to serial bands.
    debug_assert!(records.banded_tier1, "a streamed tile must band");
    if !records.banded_tier1 {
        return Err(
            DecodingError::UnsupportedFeature("row streaming for a tile without bands").into(),
        );
    }
    let stage_start = profile::profile_now(profile_enabled);
    let components = tile.components.len();
    let workspace =
        tier1::prepare_tier1_workspace(tile, 0..components, main_header, tile_workspace, records)?;
    let mut tier1_us = 0;
    let result = stream_rows(
        tile,
        main_header,
        tile_workspace,
        records,
        target,
        profile_enabled,
        &mut tier1_us,
    );
    tier1::release_tier1_workspace(tile_workspace, records, &workspace)?;
    let elapsed = profile::elapsed_us(stage_start);
    profile_timings.codeblock_us += tier1_us;
    profile_timings.idwt_us += elapsed.saturating_sub(tier1_us);
    result.map_err(|banded_error| {
        whole_window_tile_error(tile, main_header, tile_workspace, records, banded_error)
    })?;
    record_workspace(tile_workspace, records, 0)
}

/// Reruns Tier-1 in the planes path's component order to report the error that
/// path would. Keeps the banded error if whole windows don't fit the cap or
/// the rerun succeeds.
pub(super) fn whole_window_tile_error<'a>(
    tile: &TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    banded_error: DecodeError,
) -> DecodeError {
    if matches!(
        banded_error,
        DecodeError::Decoding(DecodingError::Cancelled | DecodingError::SinkStopped)
    ) {
        return banded_error;
    }
    #[cfg(all(test, feature = "parallel"))]
    {
        let counters = &mut workspace.debug_counters;
        counters.whole_window_reruns += 1;
        counters.scratches_live_in_reruns += super::subband::BlockScratch::live();
    }
    records.coefficient_layout = build::CoefficientLayout::Component;
    if build::lay_out_whole_region_coefficients(records).is_err() {
        return banded_error;
    }
    for component_index in 0..tile.components.len() {
        records.stale_coefficients = true;
        if let Err(error) = decode_component_tile_bit_planes_budgeted(
            tile,
            component_index..component_index + 1,
            workspace,
            records,
            main_header,
            &mut None,
            CpuDecodeParallelism::Serial,
            false,
        ) {
            return error;
        }
    }
    banded_error
}

/// Retry serially to preserve whole-window error order. Cancellation and
/// sink errors are final. Keep the banded error if the retry cannot fit or
/// finds no error.
pub(super) fn whole_window_error<'a>(
    tile: &TileToDecode<'a>,
    component_index: usize,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    banded_error: DecodeError,
) -> DecodeError {
    if matches!(
        banded_error,
        DecodeError::Decoding(DecodingError::Cancelled | DecodingError::SinkStopped)
    ) {
        return banded_error;
    }
    if build::lay_out_whole_region_coefficients(records).is_err() {
        return banded_error;
    }
    records.stale_coefficients = true;
    match decode_component_tile_bit_planes_budgeted(
        tile,
        component_index..component_index + 1,
        workspace,
        records,
        main_header,
        &mut None,
        CpuDecodeParallelism::Serial,
        false,
    ) {
        Err(error) => error,
        Ok(()) => banded_error,
    }
}
