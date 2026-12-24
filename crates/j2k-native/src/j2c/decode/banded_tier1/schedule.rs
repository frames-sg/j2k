// SPDX-License-Identifier: MIT OR Apache-2.0

//! The band schedule: each band of a tile's sub-bands decodes just before
//! the streamed IDWT reads its first row, and the bands it never reads
//! decode after it.

use alloc::vec::Vec;
use core::ops::Range;

use super::{line_reconstructions, plan_tile_lines, take_line_buffer, RowOutput, RowTarget};
use crate::error::{DecodingError, ValidationError};
use crate::j2c::codestream::Transformation;
use crate::j2c::decode::subband::{
    decode_sub_band_bitplanes, tier1_code_blocks, zero_columns, BlockPlacement,
};
use crate::j2c::decode::{
    ComponentParameters, CpuDecodeParallelism, DecodeAllocationBudget, MainHeader, Result,
    TileRecords, TileToDecode, TileWorkspace,
};
use crate::j2c::idwt::{ComponentLines, LineReconstruction, SubBandRows};
use crate::profile;
use crate::tiles::Rect;

pub(super) fn stream_rows<'a>(
    tile: &TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    target: RowTarget<'_, '_>,
    profile_enabled: bool,
    tier1_us: &mut u128,
) -> Result<()> {
    let mut bands = Vec::new();
    let active_levels = (0..tile.components.len())
        .map(|component| push_component_bands(records, main_header, component, &mut bands));
    let line_plans = plan_tile_lines(tile, main_header, workspace, records, active_levels)?;
    let band_of = band_lookup(&bands)?;
    let empty = Rect::default();
    let (copy, region) = line_plans
        .first()
        .map_or((empty, empty), |plan| (plan.copy, plan.region));
    // The index first: once the ring buffer is out of `workspace`, every
    // error path below must put it back.
    let (precinct_rows, index_bytes) = index_bands(records, workspace, &bands)?;
    let (mut buffer, ring_lens) = match take_line_buffer(workspace, records, &line_plans, 0) {
        Ok(taken) => taken,
        Err(error) => {
            records.structural_workspace_bytes -= index_bytes;
            return Err(error);
        }
    };
    let mut output = RowOutput::new(tile, target, workspace, copy, region);
    let mut output_samples = 0usize;
    let result = (|| {
        let mut lines = line_reconstructions(&line_plans, &ring_lens, &mut buffer)?;
        let mut rows = BandedRows {
            header: main_header,
            component_infos: &tile.components,
            tile_workspace: &mut *workspace,
            storage: &mut *records,
            bands,
            band_of,
            precinct_rows,
            profile_enabled,
            tier1_us: 0,
        };
        let result = output
            .write(&mut lines, &mut rows)
            .and_then(|()| rows.decode_remaining_bands());
        *tier1_us = rows.tier1_us;
        output_samples = lines.iter().map(LineReconstruction::output_samples).sum();
        #[cfg(test)]
        for line in &lines {
            rows.tile_workspace
                .debug_counters
                .add_integer_line_switches(line.integer_switches());
        }
        result
    })();
    records.structural_workspace_bytes -= index_bytes;
    workspace.idwt_line_rings = buffer;
    workspace.streamed_samples = workspace.streamed_samples.saturating_add(output.streamed);
    #[cfg(test)]
    {
        workspace.debug_counters.integer_rct_rows += output.integer_rct_rows;
    }
    workspace.debug_counters.idwt_output_samples = workspace
        .debug_counters
        .idwt_output_samples
        .saturating_add(output_samples);
    result
}

#[expect(
    clippy::too_many_arguments,
    reason = "the banded stage shares decode_tile's state and profiling explicitly"
)]
pub(super) fn decode_bands<'a>(
    tile: &TileToDecode<'a>,
    component_index: usize,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'a>,
    transform: Transformation,
    profile_enabled: bool,
    tier1_us: &mut u128,
) -> Result<()> {
    let mut bands = Vec::new();
    let active_levels = push_component_bands(records, main_header, component_index, &mut bands)?;
    let band_of = band_lookup(&bands)?;
    let (precinct_rows, index_bytes) = index_bands(records, workspace, &bands)?;

    workspace.reconstructed.placement = crate::j2c::idwt::IdwtPlacement::Coefficients;
    workspace.reconstructed.samples_f32 = Vec::new();
    workspace.reconstructed.area = Rect::default();
    let mut lines = match ComponentLines::prepare(
        records,
        workspace,
        component_index,
        active_levels,
        main_header,
        transform,
        None,
    ) {
        Ok(lines) => lines,
        Err(error) => {
            records.structural_workspace_bytes -= index_bytes;
            return Err(error);
        }
    };

    let mut rows = BandedRows {
        header: main_header,
        component_infos: &tile.components,
        tile_workspace: &mut *workspace,
        storage: &mut *records,
        bands,
        band_of,
        precinct_rows,
        profile_enabled,
        tier1_us: 0,
    };
    let result = lines.as_mut().map_or(Ok(()), |lines| lines.run(&mut rows));
    let result = result.and_then(|()| rows.decode_remaining_bands());
    *tier1_us = rows.tier1_us;
    drop(rows);
    let result = lines.map_or(result, |lines| lines.finish(workspace, result));
    records.structural_workspace_bytes -= index_bytes;
    result
}

/// Add the bands of each active resolution's sub-bands of `component_index`,
/// in the order the whole-window path decodes them, and return how many
/// levels the component reconstructs.
fn push_component_bands(
    records: &TileRecords<'_>,
    main_header: &MainHeader<'_>,
    component_index: usize,
    bands: &mut Vec<SubBandBands>,
) -> Result<usize> {
    let tile_decompositions = &records.tile_components[component_index];
    let active_levels = tile_decompositions
        .decomposition_levels
        .len()
        .checked_sub(usize::from(main_header.omitted_resolutions))
        .filter(|levels| *levels > 0)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    bands
        .try_reserve(1 + 3 * active_levels)
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for resolution in 0..=active_levels {
        let resolution =
            u8::try_from(resolution).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
        for sub_band in
            tile_decompositions.sub_bands_added(resolution, &records.decomposition_levels)
        {
            let stored = records.sub_bands[sub_band].stored_area;
            bands.push(SubBandBands {
                sub_band,
                component: component_index,
                resolution,
                stored,
                slot: Rect::spanning(
                    stored.x.start()..stored.x.end(),
                    stored.y.start()..stored.y.start(),
                ),
                last_band: None,
            });
        }
    }
    Ok(active_levels)
}

/// Build the row index of `bands` and charge it to the structural
/// workspace, returning it with its bytes, which the caller releases.
fn index_bands(
    records: &mut TileRecords<'_>,
    workspace: &TileWorkspace,
    bands: &[SubBandBands],
) -> Result<(Option<Vec<Vec<PrecinctRow>>>, usize)> {
    // The row index is optional. If building it fails, use the original scans.
    // A built index stays charged while the bands decode and allocate scratch.
    let mut index_budget = DecodeAllocationBudget::for_storage(records)?;
    let baseline_bytes = index_budget.live_bytes();
    #[cfg(test)]
    let precinct_rows = if workspace.reject_band_index {
        Err(ValidationError::ImageTooLarge.into())
    } else {
        build_precinct_rows(records, bands, &mut index_budget)
    }
    .ok();
    #[cfg(not(test))]
    let precinct_rows = {
        let _ = workspace;
        build_precinct_rows(records, bands, &mut index_budget).ok()
    };
    let index_bytes = if precinct_rows.is_some() {
        index_budget.live_bytes() - baseline_bytes
    } else {
        0
    };
    records.structural_workspace_bytes = records
        .structural_workspace_bytes
        .checked_add(index_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    Ok((precinct_rows, index_bytes))
}

/// The bands of one sub-band.
struct SubBandBands {
    sub_band: usize,
    component: usize,
    resolution: u8,
    /// The sub-band's stored rectangle.
    stored: Rect,
    /// The stored rows of the band its coefficients hold.
    slot: Rect,
    /// The first row of the last band decoded.
    last_band: Option<u32>,
}

/// The [`band_lookup`] entry of a sub-band id without bands.
const NO_BAND: usize = usize::MAX;

/// For every sub-band id up to the largest in `bands`, the index of its
/// first entry there, or [`NO_BAND`]: the IDWT looks its sub-bands up
/// several times a row.
fn band_lookup(bands: &[SubBandBands]) -> Result<Vec<usize>> {
    let len = bands
        .iter()
        .map(|bands| bands.sub_band + 1)
        .max()
        .unwrap_or(0);
    let mut band_of = Vec::new();
    band_of
        .try_reserve_exact(len)
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    band_of.resize(len, NO_BAND);
    // From the last, so that the first entry of a sub-band wins.
    for (index, bands) in bands.iter().enumerate().rev() {
        band_of[bands.sub_band] = index;
    }
    Ok(band_of)
}

struct PrecinctRow {
    first_y: u32,
    last_y: u32,
    precincts: Range<usize>,
}

fn build_precinct_rows(
    records: &TileRecords<'_>,
    bands: &[SubBandBands],
    budget: &mut DecodeAllocationBudget,
) -> Result<Vec<Vec<PrecinctRow>>> {
    let mut indexed = Vec::new();
    budget.reserve_new(&mut indexed, bands.len())?;
    for band in bands {
        indexed.push(collect_precinct_rows(records, band.sub_band, budget)?);
    }
    Ok(indexed)
}

fn collect_precinct_rows(
    records: &TileRecords<'_>,
    sub_band: usize,
    budget: &mut DecodeAllocationBudget,
) -> Result<Vec<PrecinctRow>> {
    let mut rows: Vec<PrecinctRow> = Vec::new();
    for index in records.sub_bands[sub_band].precincts.clone() {
        let precinct = &records.precincts[index];
        let blocks = &records.code_blocks[precinct.code_blocks.clone()];
        let Some((first, last)) = blocks.first().zip(blocks.last()) else {
            continue;
        };
        if let Some(row) = rows
            .last_mut()
            .filter(|row| row.first_y == first.area.y.start())
        {
            row.last_y = row.last_y.max(last.area.y.start());
            row.precincts.end = index + 1;
        } else {
            budget.reserve_additional(&mut rows, 1)?;
            rows.push(PrecinctRow {
                first_y: first.area.y.start(),
                last_y: last.area.y.start(),
                precincts: index..index + 1,
            });
        }
    }
    Ok(rows)
}

/// Decodes the bands of a component's sub-bands as the streamed IDWT asks
/// for their rows.
struct BandedRows<'r, 'a> {
    header: &'r MainHeader<'r>,
    component_infos: &'r [ComponentParameters],
    tile_workspace: &'r mut TileWorkspace,
    storage: &'r mut TileRecords<'a>,
    bands: Vec<SubBandBands>,
    /// [`band_lookup`] of `bands`.
    band_of: Vec<usize>,
    precinct_rows: Option<Vec<Vec<PrecinctRow>>>,
    profile_enabled: bool,
    tier1_us: u128,
}

impl BandedRows<'_, '_> {
    fn position(&self, sub_band: usize) -> Result<usize> {
        self.band_of
            .get(sub_band)
            .copied()
            .filter(|&index| index != NO_BAND)
            .ok_or(DecodingError::CodeBlockDecodeFailure.into())
    }

    /// The precincts whose code-block rows can contain `y`. Build visits
    /// precincts from top to bottom, then left to right within a row.
    fn band_precincts(&self, index: usize, y: u32) -> Result<Range<usize>> {
        let rows = self
            .precinct_rows
            .as_ref()
            .and_then(|indexed| indexed.get(index))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let at = rows.partition_point(|row| row.last_y < y);
        rows.get(at)
            .filter(|row| row.first_y <= y)
            .map(|row| row.precincts.clone())
            .ok_or(DecodingError::CodeBlockDecodeFailure.into())
    }

    /// The rows of the sub-band's first band below `last_band`, or `None`
    /// when no code-block starts below it. A code-block row of a sub-band
    /// starts and ends on the same rows for all of its code-blocks.
    fn next_band(&self, index: usize) -> Option<Range<u32>> {
        let bands = &self.bands[index];
        let Some(indexed) = self.precinct_rows.as_ref() else {
            let sub_band = &self.storage.sub_bands[bands.sub_band];
            return self.storage.precincts[sub_band.precincts.clone()]
                .iter()
                .flat_map(|precinct| &self.storage.code_blocks[precinct.code_blocks.clone()])
                .map(|block| block.area)
                .filter(|rect| bands.last_band.is_none_or(|last| rect.y.start() > last))
                .min_by_key(|rect| rect.y.start())
                .map(|rect| rect.y.start()..rect.y.end());
        };
        let rows = &indexed[index];
        let start = bands
            .last_band
            .map_or(0, |last| rows.partition_point(|row| row.last_y <= last));
        for row in &rows[start..] {
            let mut next: Option<Rect> = None;
            for index in row.precincts.clone() {
                let precinct = &self.storage.precincts[index];
                let blocks = &self.storage.code_blocks[precinct.code_blocks.clone()];
                let at = blocks.partition_point(|block| {
                    bands
                        .last_band
                        .is_some_and(|last| block.area.y.start() <= last)
                });
                if let Some(block) = blocks.get(at) {
                    if next.is_none_or(|rect| block.area.y.start() < rect.y.start()) {
                        next = Some(block.area);
                    }
                }
            }
            if let Some(rect) = next {
                return Some(rect.y.start()..rect.y.end());
            }
        }
        None
    }

    /// Decode the code-blocks that start at `rows.start` into the
    /// sub-band's coefficients, which then hold the band's stored rows.
    fn decode_band(&mut self, index: usize, rows: Range<u32>) -> Result<()> {
        #[cfg(test)]
        if let Some(left) = self.tile_workspace.fail_band_after {
            self.tile_workspace.fail_band_after = left.checked_sub(1);
            if left == 0 {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
        }
        let start = profile::profile_now(self.profile_enabled);
        let bands = &self.bands[index];
        let (sub_band, resolution, stored) = (bands.sub_band, bands.resolution, bands.stored);
        let component = self
            .component_infos
            .get(bands.component)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let top = rows.start.clamp(stored.y.start(), stored.y.end());
        let bottom = rows.end.clamp(top, stored.y.end());
        let slot = Rect::spanning(stored.x.start()..stored.x.end(), top..bottom);
        let original_precincts = self.storage.sub_bands[sub_band].precincts.clone();
        let band_precincts = self
            .precinct_rows
            .as_ref()
            .map(|_| self.band_precincts(index, rows.start))
            .transpose()?;
        let coefficients = self.storage.sub_bands[sub_band].coefficients.clone();
        self.storage.sub_bands[sub_band].stored_area = slot;
        if let Some(precincts) = band_precincts {
            self.storage.sub_bands[sub_band].precincts = precincts;
        }
        // The band holds the previous band's samples. When every code-block
        // of the band spans all its rows, as the code-block grid makes them,
        // Tier-1 zeroes only the columns no block writes; otherwise, and on
        // targets that zero the band first anyway, the band is zeroed first.
        #[cfg(not(test))]
        let columns_only = ZERO_UNWRITTEN_COLUMNS_ONLY;
        #[cfg(test)]
        let columns_only = ZERO_UNWRITTEN_COLUMNS_ONLY || self.tile_workspace.poison_tier1_bands;
        let cover = columns_only && band_blocks_span_rows(self.storage, sub_band, rows.start, slot);
        let band = self
            .storage
            .coefficients_f32
            .get_mut(coefficients.clone())
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        #[cfg(test)]
        if self.tile_workspace.poison_tier1_bands {
            band.fill(POISON);
        }
        if !cover {
            band.fill(0.0);
            #[cfg(test)]
            {
                self.tile_workspace.debug_counters.zeroed_tier1_bands += 1;
            }
        }
        self.storage.tier1_band_columns = cover.then_some(0);
        self.storage.tier1_band = Some(rows.start);
        let result = decode_sub_band_bitplanes(
            sub_band,
            resolution,
            component,
            self.tile_workspace,
            self.storage,
            self.header,
            &mut None,
            CpuDecodeParallelism::Serial,
            self.profile_enabled,
        )
        .and_then(|()| {
            let Some(written) = self.storage.tier1_band_columns else {
                return Ok(());
            };
            let band = self
                .storage
                .coefficients_f32
                .get_mut(coefficients)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            zero_columns(
                band,
                slot.width() as usize,
                slot.height() as usize,
                written.min(slot.width()) as usize..slot.width() as usize,
            )
        });
        self.storage.tier1_band_columns = None;
        self.storage.tier1_band = None;
        self.storage.sub_bands[sub_band].stored_area = stored;
        self.storage.sub_bands[sub_band].precincts = original_precincts;
        let bands = &mut self.bands[index];
        bands.slot = slot;
        bands.last_band = Some(rows.start);
        self.tier1_us += profile::elapsed_us(start);
        result
    }

    /// Decode every band the IDWT left, so that each code-block the
    /// whole-window path decodes is decoded here too.
    fn decode_remaining_bands(&mut self) -> Result<()> {
        for index in 0..self.bands.len() {
            while let Some(rows) = self.next_band(index) {
                self.decode_band(index, rows)?;
            }
        }
        Ok(())
    }
}

/// Whether a band decode zeroes only the columns Tier-1 leaves unwritten
/// instead of the whole band first. Not on `aarch64`: on an Apple M5 Max,
/// skipping the fill made 16-bit mammograms decode 2% slower, while 512 x 512
/// CT slices decoded 1.5% faster. On x86-64 it made both faster.
const ZERO_UNWRITTEN_COLUMNS_ONLY: bool = !cfg!(target_arch = "aarch64");

/// What a test's poisoned band holds before Tier-1: far outside any
/// coefficient of its 8-bit fixtures, so a sample left in the band shows.
#[cfg(test)]
const POISON: f32 = 1.0e6;

/// Whether every code-block of `sub_band` that starts on row `band_y0`
/// covers all rows of `slot`, the band's stored rows, wherever it covers any:
/// then the serial Tier-1 can zero just the columns no block writes (see
/// [`TileRecords::tier1_band_columns`]).
fn band_blocks_span_rows(
    records: &TileRecords<'_>,
    sub_band: usize,
    band_y0: u32,
    slot: Rect,
) -> bool {
    records.sub_bands[sub_band]
        .precincts
        .clone()
        .all(|precinct| {
            records
                .precincts
                .get(precinct)
                .and_then(|precinct| records.code_blocks.get(precinct.code_blocks.clone()))
                .is_some_and(|blocks| {
                    tier1_code_blocks(blocks, Some(band_y0))
                        .iter()
                        .all(|block| {
                            let placement = BlockPlacement::new(block.area, slot);
                            placement.width == 0
                                || (placement.target_y == 0 && placement.height == slot.height())
                        })
                })
        })
}

impl SubBandRows for BandedRows<'_, '_> {
    fn prepare_row(&mut self, sub_band: usize, y: u32) -> Result<()> {
        let index = self.position(sub_band)?;
        let stored = self.bands[index].stored;
        if y < stored.y.start() || y >= stored.y.end() {
            // Outside the stored rows the sub-band reads as zero.
            return Ok(());
        }
        while self.bands[index].slot.y.end() <= y {
            match self.next_band(index) {
                Some(rows) if rows.start <= y => self.decode_band(index, rows)?,
                // No code-block covers the row, so it reads as zero.
                _ => {
                    let bands = &mut self.bands[index];
                    bands.slot = Rect::spanning(stored.x.start()..stored.x.end(), y..y);
                    break;
                }
            }
        }
        if y < self.bands[index].slot.y.start() {
            // Rows are read in order, so a band already left can't be read
            // again.
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        Ok(())
    }

    fn samples(&self, sub_band: usize) -> (&[f32], Rect, u32) {
        let Ok(index) = self.position(sub_band) else {
            return (&[], Rect::default(), 0);
        };
        let bands = &self.bands[index];
        let coefficients = self.storage.sub_bands[sub_band].coefficients.clone();
        (
            &self.storage.coefficients_f32[coefficients],
            bands.slot,
            bands.stored.width(),
        )
    }

    fn reserve_wide_samples(
        &mut self,
        wide: &mut Vec<i64>,
        count: usize,
        _captured: &mut DecodeAllocationBudget,
    ) -> Result<bool> {
        let mut budget = DecodeAllocationBudget::for_storage(self.storage)?;
        budget.reserve_new(wide, count)?;
        let bytes = wide
            .capacity()
            .checked_mul(core::mem::size_of::<i64>())
            .ok_or(ValidationError::ImageTooLarge)?;
        self.storage.structural_workspace_bytes = self
            .storage
            .structural_workspace_bytes
            .checked_add(bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(true)
    }
}
