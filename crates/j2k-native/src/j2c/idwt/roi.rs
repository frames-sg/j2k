// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;
use core::mem::size_of;

use super::super::build::{DecompositionLevelRecord, SubBandRecord};
use super::super::codestream::Transformation;
use super::super::decode::{
    DecodeAllocationBudget, DecodeDebugCounters, TileRecords, TileWorkspace, WorkspaceBytes,
};
use super::levels::{filter_window, filter_window_i64};
use super::lines::{ring_samples, LineReconstruction, StoredRows, SubBandRows};
use super::model::{CoefficientSource, IdwtPlacement};
use super::window::WindowedLinePlan;
use crate::error::{DecodingError, ValidationError};
use crate::j2c::decode::{LineCheck, StreamedSamples};
use crate::j2c::roi::output_region_rect;
use crate::j2c::MainHeader;
use crate::math::{PaddedSamples, SIMD_WIDTH};
use crate::tiles::Rect;
use crate::{
    checked_decode_usize_product2, try_resize_decode_elements, try_zero_fill_decode_elements,
    Result,
};

/// Per component, for a tile streaming from pool bands.
const STREAMED_BATCH_SAMPLES: usize = 2 * 1024 * 1024;

/// Keeps the two batches held at once to at most half of the rows' samples.
const STREAMED_MIN_BATCHES: usize = 4;

const STREAMED_DEEP_MIN_ROWS: usize = 128;

/// HTJ2K tiles pipeline two batches to overlap reconstruction while bounding
/// retained rows.
const STREAMED_PIPELINED_MAX_ROWS: usize = 256;

/// A single reader finishes rows in the IDWT ring. With a reader per component,
/// classic tiles hold one batch and HTJ2K pipelines two. Halve classic batches
/// only while each retains at least `STREAMED_DEEP_MIN_ROWS` rows.
pub(crate) fn streamed_batch_rows(width: usize, height: usize, one_batch: bool) -> usize {
    let rows = STREAMED_BATCH_SAMPLES / width.max(1);
    let rows = if !one_batch {
        rows.min(STREAMED_PIPELINED_MAX_ROWS)
    } else if rows / 2 >= STREAMED_DEEP_MIN_ROWS {
        rows / 2
    } else {
        rows
    };
    rows.min(height / STREAMED_MIN_BATCHES).clamp(1, 512)
}

/// For whole windows, count the input and output of one level together at the
/// selected sample width. The last level may reuse plane padding. Without
/// levels, only the copied LL window counts. Sequential components share the
/// peak.
///
/// Streaming needs all `f32` rings at once, budgeted at 9/7 depth. With no
/// levels LL goes straight to the plane. A row sink keeps all components live
/// together, plus one or two batches of final-width rows from pool bands (see
/// [`streamed_batch_rows`]).
pub(crate) fn roi_idwt_peak_elements(
    records: &TileRecords<'_>,
    skipped_resolution_levels: u8,
) -> Result<usize> {
    let Some(roi_plan) = records.region_plan.as_ref() else {
        return Ok(0);
    };
    let mut peak = 0usize;
    let mut lockstep = 0usize;
    for (component_idx, tile_decompositions) in records.tile_components.iter().enumerate() {
        let active_len = tile_decompositions
            .decomposition_levels
            .len()
            .saturating_sub(usize::from(skipped_resolution_levels));
        if active_len == 0 {
            if records.line_region_idwt {
                continue;
            }
            if let Some(window) = roi_plan
                .sub_band_window(tile_decompositions.ll_sub_band)
                .or_else(|| roi_plan.final_window(component_idx))
            {
                peak = peak.max(window_elements(window)?);
            }
            continue;
        }
        if records.line_region_idwt {
            let windows = tile_decompositions
                .decomposition_levels
                .clone()
                .take(active_len)
                .skip_while(|decomposition_idx| {
                    roi_plan.idwt_window(*decomposition_idx).is_none()
                        && records.decomposition_levels[*decomposition_idx]
                            .combined_area
                            .is_empty()
                })
                .map_while(|decomposition_idx| roi_plan.idwt_window(decomposition_idx));
            let rings = ring_samples(windows, Transformation::Irreversible97)?;
            if records.lockstep_lines {
                let batch_rows = roi_plan.final_window(component_idx).map_or(0, |window| {
                    let (width, height) = (window.width() as usize, window.height() as usize);
                    if records.parallel_bands && !records.one_synthesis_reader {
                        // Two batches, when each component reconstructs
                        // on its own reader, unless the band rings hold
                        // more bands instead; one reader holds none.
                        let batches = if records.deep_band_rings { 1 } else { 2 };
                        width
                            .saturating_mul(streamed_batch_rows(
                                width,
                                height,
                                records.deep_band_rings,
                            ))
                            .saturating_mul(batches)
                    } else {
                        0
                    }
                });
                lockstep = lockstep
                    .checked_add(rings)
                    .and_then(|total| total.checked_add(batch_rows))
                    .ok_or(ValidationError::ImageTooLarge)?;
            } else {
                peak = peak.max(rings);
            }
            continue;
        }
        let mut previous = 0usize;
        for (level, decomposition_idx) in tile_decompositions
            .decomposition_levels
            .clone()
            .take(active_len)
            .enumerate()
        {
            let Some(window) = roi_plan.idwt_window(decomposition_idx) else {
                break;
            };
            let current = window_elements(window)?;
            let in_channel = records.last_idwt_level_in_channels && level + 1 == active_len;
            let live = if in_channel {
                previous
            } else {
                previous
                    .checked_add(current)
                    .ok_or(ValidationError::ImageTooLarge)?
            };
            peak = peak.max(live);
            previous = current;
        }
    }
    Ok(peak.max(lockstep))
}

/// Whether every component can write its last IDWT level into the padding of
/// its `component_planes` plane.
pub(crate) fn last_level_fits_channels(
    records: &TileRecords<'_>,
    workspace: &TileWorkspace,
    main_header: &MainHeader<'_>,
) -> Result<bool> {
    let (Some(roi_plan), Some(_), Some(output_region)) = (
        records.region_plan.as_ref(),
        workspace.last_idwt_level_padding,
        workspace.wanted_output,
    ) else {
        return Ok(false);
    };
    if records.decodes_integers || records.tile_components.is_empty() {
        return Ok(false);
    }
    let region = output_region_rect(&main_header.grid, output_region);
    for (component_idx, tile_decompositions) in records.tile_components.iter().enumerate() {
        let active_len = tile_decompositions
            .decomposition_levels
            .len()
            .saturating_sub(usize::from(main_header.omitted_resolutions));
        let last_window = active_len.checked_sub(1).and_then(|last| {
            roi_plan.idwt_window(tile_decompositions.decomposition_levels.start + last)
        });
        let (Some(last_window), Some(channel)) =
            (last_window, workspace.component_planes.get(component_idx))
        else {
            return Ok(false);
        };
        if roi_plan.final_window(component_idx) != Some(region)
            || window_elements(last_window)? > channel.samples_f32.capacity()
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn window_elements(window: Rect) -> Result<usize> {
    checked_decode_usize_product2(window.width() as usize, window.height() as usize)
}

pub(super) fn apply_roi(
    records: &TileRecords<'_>,
    tile_workspace: &mut TileWorkspace,
    component_index: usize,
    main_header: &MainHeader<'_>,
    transform: Transformation,
) -> Result<()> {
    let roi_plan = records
        .region_plan
        .as_ref()
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let tile_decompositions = &records.tile_components[component_index];
    let decompositions =
        &records.decomposition_levels[tile_decompositions.decomposition_levels.clone()];
    let active_len = decompositions
        .len()
        .saturating_sub(usize::from(main_header.omitted_resolutions));
    if active_len == 0 {
        return apply_roi_without_levels(records, tile_workspace, component_index, main_header);
    }

    // The previous component's output is no longer used. Drop it before
    // sampling owners and allocating this component's level windows.
    tile_workspace.reconstructed.area = Rect::default();
    if records.decodes_integers {
        tile_workspace.reconstructed.samples_i64 = Vec::new();
        let workspace = WorkspaceBytes::sample(tile_workspace, records)?;
        let (coefficients, rect, placement) = reconstruct_window_levels(
            records,
            &records.coefficients_i64,
            (component_index, active_len),
            None,
            (
                &tile_workspace.operation_control,
                &mut tile_workspace.debug_counters,
                workspace,
            ),
            filter_window_i64,
        )?;
        tile_workspace.reconstructed.samples_i64 = coefficients;
        tile_workspace.reconstructed.area = rect;
        tile_workspace.reconstructed.placement = placement;
    } else {
        tile_workspace.reconstructed.samples_f32 = Vec::new();
        if records.line_region_idwt {
            return apply_roi_lines(
                records,
                tile_workspace,
                component_index,
                &decompositions[..active_len],
                main_header,
                transform,
            );
        }
        let workspace = WorkspaceBytes::sample(tile_workspace, records)?;
        let last_window = records
            .last_idwt_level_in_channels
            .then(|| {
                roi_plan
                    .idwt_window(tile_decompositions.decomposition_levels.start + active_len - 1)
            })
            .flatten();
        let final_target = match last_window {
            Some(window) => Some(
                tile_workspace.component_planes[component_index]
                    .samples_f32
                    .padded_scratch(window_elements(window)?)
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?,
            ),
            None => None,
        };
        let (coefficients, rect, placement) = reconstruct_window_levels(
            records,
            &records.coefficients_f32,
            (component_index, active_len),
            final_target,
            (
                &tile_workspace.operation_control,
                &mut tile_workspace.debug_counters,
                workspace,
            ),
            |target, window| {
                filter_window(
                    target,
                    window,
                    transform,
                    super::OPENJPEG_NORMALIZED_HIGH_PASS_F32,
                );
            },
        )?;
        tile_workspace.reconstructed.samples_f32 = coefficients;
        tile_workspace.reconstructed.area = rect;
        tile_workspace.reconstructed.placement = placement;
    }
    Ok(())
}

fn reconstruct_window_levels<T: Copy + Default>(
    records: &TileRecords<'_>,
    coefficients: &[T],
    (component_idx, active_len): (usize, usize),
    mut final_target: Option<&mut [T]>,
    (control, counters, workspace): (
        &crate::DecodeOperationControl,
        &mut DecodeDebugCounters,
        WorkspaceBytes,
    ),
    mut filter: impl FnMut(&mut [T], Rect),
) -> Result<(Vec<T>, Rect, IdwtPlacement)> {
    let roi_plan = records
        .region_plan
        .as_ref()
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let tile_decompositions = &records.tile_components[component_idx];
    let ll_sub_band = &records.sub_bands[tile_decompositions.ll_sub_band];
    let decompositions =
        &records.decomposition_levels[tile_decompositions.decomposition_levels.clone()];
    let mut current_coefficients = Vec::new();
    let mut current_rect = Rect::default();
    let mut have_current = false;
    for (local_idx, decomposition) in decompositions.iter().take(active_len).enumerate() {
        control.check()?;
        let decomposition_idx = tile_decompositions.decomposition_levels.start + local_idx;
        let Some(output_window) = roi_plan.idwt_window(decomposition_idx) else {
            if !have_current && decomposition.combined_area.is_empty() {
                continue;
            }
            return Ok((Vec::new(), Rect::default(), IdwtPlacement::Coefficients));
        };
        let ll_input = if have_current {
            CoefficientSource::new(&current_coefficients, current_rect, current_rect.width())
        } else {
            CoefficientSource::from_sub_band(ll_sub_band, coefficients)
        };
        if local_idx + 1 == active_len {
            if let Some(target) = final_target.take() {
                fill_level_roi(
                    ll_input,
                    target,
                    output_window,
                    decomposition,
                    (records, coefficients),
                    &mut counters.idwt_output_samples,
                    &mut filter,
                );
                counters
                    .workspace_peak
                    .record(workspace.with_idwt(current_coefficients.capacity() * size_of::<T>()));
                return Ok((Vec::new(), output_window, IdwtPlacement::ChannelPadding));
            }
        }
        let mut next = Vec::new();
        apply_level_roi(
            ll_input,
            (&mut next, current_coefficients.capacity()),
            output_window,
            decomposition,
            (records, coefficients),
            &mut counters.idwt_output_samples,
            &mut filter,
        )?;
        let window_bytes = (current_coefficients.capacity() + next.capacity()) * size_of::<T>();
        counters
            .workspace_peak
            .record(workspace.with_idwt(window_bytes));
        current_coefficients = next;
        current_rect = output_window;
        have_current = true;
    }
    Ok((
        current_coefficients,
        current_rect,
        IdwtPlacement::Coefficients,
    ))
}

/// Writes into the component's `component_planes` plane, leaving the level
/// shift to `store`.
fn apply_roi_lines(
    records: &TileRecords<'_>,
    workspace: &mut TileWorkspace,
    component_index: usize,
    decompositions: &[DecompositionLevelRecord],
    main_header: &MainHeader<'_>,
    transform: Transformation,
) -> Result<()> {
    let Some(mut lines) = ComponentLines::prepare(
        records,
        workspace,
        component_index,
        decompositions.len(),
        main_header,
        transform,
        None,
    )?
    else {
        return Ok(());
    };
    let result = lines.run(&mut StoredRows { storage: records });
    lines.finish(workspace, result)
}

/// Takes the rings and output plane from the decode context until
/// [`Self::finish`] returns them. The rows it reads may be decoded on demand
/// while it runs.
pub(crate) struct ComponentLines {
    control: crate::DecodeOperationControl,
    component_index: usize,
    plan: LinePlan,
    ring: Vec<f32>,
    ring_len: usize,
    plane: PaddedSamples<SIMD_WIDTH>,
    output_samples: usize,
    /// With the data check (see `decode::reversible_exact`), what the
    /// written rows hold.
    samples: Option<StreamedSamples>,
    #[cfg(test)]
    integer_switches: (usize, usize, usize),
}

pub(crate) struct LinePlan {
    reconstruction: WindowedLinePlan,
    /// The last level's rows the output receives.
    pub(crate) copy: Rect,
    /// The output region, in the same coordinates as `copy`.
    pub(crate) region: Rect,
}

impl LinePlan {
    /// Plan the first `active_levels` levels of the component, in `i32`
    /// lanes where `check` allows them and every window lifts in them
    /// exactly, else with the levels its header proves exact when its
    /// streamed transforms run the data check (see
    /// `decode::reversible_exact`). Returns `None` when a level has no
    /// window, so there is nothing to reconstruct, as in the whole-window
    /// path.
    pub(crate) fn new(
        records: &TileRecords<'_>,
        workspace: &TileWorkspace,
        component_index: usize,
        active_levels: usize,
        main_header: &MainHeader<'_>,
        (transform, check): (Transformation, &LineCheck),
    ) -> Result<Option<Self>> {
        let roi_plan = records
            .region_plan
            .as_ref()
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let tile_decompositions = &records.tile_components[component_index];
        let mut windows = Vec::new();
        windows
            .try_reserve_exact(active_levels)
            .map_err(|_| DecodingError::HostAllocationFailed)?;
        let mut sub_bands = Vec::new();
        sub_bands
            .try_reserve_exact(active_levels)
            .map_err(|_| DecodingError::HostAllocationFailed)?;
        // Coarse levels without samples come first; the first window is
        // that of the first level after them.
        let mut first_level = 0;
        for decomposition_idx in tile_decompositions
            .decomposition_levels
            .clone()
            .take(active_levels)
        {
            let Some(window) = roi_plan.idwt_window(decomposition_idx) else {
                if windows.is_empty()
                    && records.decomposition_levels[decomposition_idx]
                        .combined_area
                        .is_empty()
                {
                    // A coarse level with no samples: the next level's LL input is empty.
                    first_level += 1;
                    continue;
                }
                return Ok(None);
            };
            windows.push(window);
            sub_bands.push(records.decomposition_levels[decomposition_idx].sub_bands);
        }
        let (Some(last_window), Some(final_window), Some(output_region)) = (
            windows.last().copied(),
            roi_plan.final_window(component_index),
            workspace.wanted_output,
        ) else {
            return Ok(None);
        };
        let lanes = check.lanes
            && transform == Transformation::Reversible53
            && windows
                .iter()
                .all(|window| super::integer::lifts_exactly(*window));
        let checked = check.checked.as_ref().filter(|_| !lanes);
        let reconstruction = WindowedLinePlan::new(
            windows,
            sub_bands,
            tile_decompositions.ll_sub_band,
            transform,
            last_window.intersect(final_window),
            (checked.map(|levels| (levels, first_level)), lanes),
        )?;
        Ok(Some(Self {
            reconstruction,
            copy: last_window.intersect(final_window),
            region: output_region_rect(&main_header.grid, output_region),
        }))
    }

    /// Includes a checked reconstruction's extra row.
    pub(crate) fn ring_len(&self) -> Result<usize> {
        self.reconstruction.workspace_elements()
    }

    /// `ring` must hold at least [`Self::ring_len`] samples.
    pub(crate) fn reconstruction<'r>(&self, ring: &'r mut [f32]) -> Result<LineReconstruction<'r>> {
        self.reconstruction.reconstruction(ring)
    }

    pub(crate) fn checked(&self) -> bool {
        self.reconstruction.is_checked()
    }
}

impl ComponentLines {
    pub(crate) fn prepare(
        records: &TileRecords<'_>,
        workspace: &mut TileWorkspace,
        component_index: usize,
        active_levels: usize,
        main_header: &MainHeader<'_>,
        transform: Transformation,
        live_budget: Option<DecodeAllocationBudget>,
    ) -> Result<Option<Self>> {
        let check = records.line_check;
        let Some(plan) = LinePlan::new(
            records,
            workspace,
            component_index,
            active_levels,
            main_header,
            (transform, &check),
        )?
        else {
            return Ok(None);
        };
        let samples = if plan.checked() {
            let budget = match live_budget {
                Some(budget) => budget,
                None => DecodeAllocationBudget::for_storage(records)?,
            };
            Some(StreamedSamples::new(
                component_index,
                check.colour,
                plan.copy,
                budget,
            ))
        } else {
            None
        };
        let mut ring = core::mem::take(&mut workspace.idwt_line_rings);
        let ring_len = plan.ring_len()?;
        if ring.len() < ring_len {
            try_zero_fill_decode_elements(&mut ring, ring_len)?;
        }
        workspace.idwt_line_rings = ring;
        record_workspace_now(workspace, records)?;
        let ring = core::mem::take(&mut workspace.idwt_line_rings);
        let plane = core::mem::replace(
            &mut workspace.component_planes[component_index].samples_f32,
            PaddedSamples::empty(),
        );
        Ok(Some(Self {
            control: workspace.operation_control.clone(),
            component_index,
            plan,
            ring,
            ring_len,
            plane,
            output_samples: 0,
            samples,
            #[cfg(test)]
            integer_switches: (0, 0, 0),
        }))
    }

    pub(crate) fn run(&mut self, rows: &mut dyn SubBandRows) -> Result<()> {
        let plan = &self.plan;
        let (copy, region) = (plan.copy, plan.region);
        let plane = &mut self.plane;
        let plane_width = region.width() as usize;
        let samples_check = &mut self.samples;
        let mut lines = plan.reconstruction(&mut self.ring[..self.ring_len])?;
        let result = (|| -> Result<()> {
            while let Some(row) = lines.next_row_final(rows)? {
                self.control.check()?;
                let start = (row.y - region.y.start()) as usize * plane_width
                    + (copy.x.start() - region.x.start()) as usize;
                if let Some(samples) = samples_check.as_mut() {
                    samples.take_row(&row, (&plane[..], plane_width), region, rows)?;
                }
                row.copy_values_into(
                    plane
                        .get_mut(start..start + row.samples.len())
                        .ok_or(DecodingError::CodeBlockDecodeFailure)?,
                    0.0,
                );
            }
            Ok(())
        })();
        self.output_samples = self.output_samples.saturating_add(lines.output_samples());
        #[cfg(test)]
        {
            self.integer_switches = lines.integer_switches();
        }
        result?;
        if let Some(samples) = self.samples.as_mut() {
            samples.close(lines.output_bound(), (&self.plane[..], plane_width), region)?;
        }
        Ok(())
    }

    pub(crate) fn finish(self, workspace: &mut TileWorkspace, result: Result<()>) -> Result<()> {
        workspace.idwt_line_rings = self.ring;
        workspace.component_planes[self.component_index].samples_f32 = self.plane;
        workspace.debug_counters.idwt_output_samples = workspace
            .debug_counters
            .idwt_output_samples
            .saturating_add(self.output_samples);
        #[cfg(test)]
        workspace
            .debug_counters
            .add_integer_line_switches(self.integer_switches);
        workspace.checked_line_samples = self.samples;
        result?;
        workspace.reconstructed.area = self.plan.reconstruction.output_window();
        workspace.reconstructed.placement = IdwtPlacement::ChannelPlane;
        Ok(())
    }
}

fn apply_roi_without_levels(
    records: &TileRecords<'_>,
    workspace: &mut TileWorkspace,
    component_index: usize,
    main_header: &MainHeader<'_>,
) -> Result<()> {
    let roi_plan = records
        .region_plan
        .as_ref()
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let first_ll_sub_band = records.tile_components[component_index].ll_sub_band;
    let output = &mut workspace.reconstructed;
    let Some(window) = roi_plan
        .sub_band_window(first_ll_sub_band)
        .or_else(|| roi_plan.final_window(component_index))
    else {
        if records.decodes_integers {
            output.samples_i64.clear();
        } else {
            output.samples_f32.clear();
        }
        output.area = Rect::default();
        return Ok(());
    };
    if !records.decodes_integers && records.line_region_idwt {
        return copy_ll_window_into_plane(records, workspace, component_index, window, main_header);
    }
    let sub_band = &records.sub_bands[first_ll_sub_band];
    if records.decodes_integers {
        copy_sub_band_window_to_output(
            sub_band,
            (records, &records.coefficients_i64),
            window,
            &mut output.samples_i64,
            &workspace.operation_control,
        )?;
    } else {
        copy_sub_band_window_to_output(
            sub_band,
            (records, &records.coefficients_f32),
            window,
            &mut output.samples_f32,
            &workspace.operation_control,
        )?;
    }
    output.area = window;
    Ok(())
}

/// Writes straight into the `component_planes` plane so `store` doesn't copy
/// the window again.
fn copy_ll_window_into_plane(
    records: &TileRecords<'_>,
    workspace: &mut TileWorkspace,
    component_index: usize,
    window: Rect,
    main_header: &MainHeader<'_>,
) -> Result<()> {
    let roi_plan = records
        .region_plan
        .as_ref()
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let (Some(final_window), Some(output_region)) = (
        roi_plan.final_window(component_index),
        workspace.wanted_output,
    ) else {
        return Ok(());
    };
    let copy = window.intersect(final_window);
    let region = output_region_rect(&main_header.grid, output_region);
    let ll_sub_band = &records.sub_bands[records.tile_components[component_index].ll_sub_band];
    let source = CoefficientSource::from_sub_band(ll_sub_band, &records.coefficients_f32);
    let plane = &mut workspace.component_planes[component_index].samples_f32;
    let plane_width = region.width() as usize;
    for y in copy.y.start()..copy.y.end() {
        workspace.operation_control.check()?;
        let start = (y - region.y.start()) as usize * plane_width
            + (copy.x.start() - region.x.start()) as usize;
        let row = plane
            .get_mut(start..start + copy.width() as usize)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        for (sample, x) in row.iter_mut().zip(copy.x.start()..copy.x.end()) {
            *sample = source.get(x, y);
        }
    }
    let output = &mut workspace.reconstructed;
    output.samples_f32 = Vec::new();
    output.area = window;
    output.placement = IdwtPlacement::ChannelPlane;
    Ok(())
}

fn record_workspace_now(
    tile_workspace: &mut TileWorkspace,
    records: &TileRecords<'_>,
) -> Result<()> {
    let workspace = WorkspaceBytes::sample(tile_workspace, records)?;
    tile_workspace
        .debug_counters
        .workspace_peak
        .record(workspace);
    Ok(())
}

fn copy_sub_band_window_to_output<T: Copy + Default>(
    sub_band: &SubBandRecord,
    (storage, coefficients): (&TileRecords<'_>, &[T]),
    window: Rect,
    output: &mut Vec<T>,
    control: &crate::DecodeOperationControl,
) -> Result<()> {
    output.clear();
    let required_len =
        checked_decode_usize_product2(window.width() as usize, window.height() as usize)?;
    let grows = required_len > output.capacity();
    if grows {
        // Previous component samples are dead; drop them before replacement.
        *output = Vec::new();
    }
    let mut budget = DecodeAllocationBudget::for_storage(storage)?;
    try_resize_decode_elements(output, required_len, T::default())?;
    if grows {
        budget
            .include_capacity_overage::<T>(storage.roi_idwt_charge_elements, output.capacity())?;
    }
    let source = CoefficientSource::from_sub_band(sub_band, coefficients);
    for y in window.y.start()..window.y.end() {
        control.check()?;
        for x in window.x.start()..window.x.end() {
            let dst = (y - window.y.start()) as usize * window.width() as usize
                + (x - window.x.start()) as usize;
            output[dst] = source.get(x, y);
        }
    }
    Ok(())
}

fn apply_level_roi<T: Copy + Default>(
    ll: CoefficientSource<'_, T>,
    (target, previous_capacity): (&mut Vec<T>, usize),
    output_window: Rect,
    decomposition: &DecompositionLevelRecord,
    sources: (&TileRecords<'_>, &[T]),
    idwt_output_samples: &mut usize,
    filter: &mut impl FnMut(&mut [T], Rect),
) -> Result<()> {
    target.clear();
    let required_len = checked_decode_usize_product2(
        output_window.width() as usize,
        output_window.height() as usize,
    )?;
    let budget = DecodeAllocationBudget::for_storage(sources.0)?;
    let mut planned = budget;
    planned.include_capacity_overage::<T>(
        sources.0.roi_idwt_charge_elements,
        previous_capacity
            .checked_add(required_len)
            .ok_or(ValidationError::ImageTooLarge)?,
    )?;
    try_resize_decode_elements(target, required_len, T::default())?;
    let mut actual = budget;
    actual.include_capacity_overage::<T>(
        sources.0.roi_idwt_charge_elements,
        previous_capacity
            .checked_add(target.capacity())
            .ok_or(ValidationError::ImageTooLarge)?,
    )?;
    fill_level_roi(
        ll,
        target,
        output_window,
        decomposition,
        sources,
        idwt_output_samples,
        filter,
    );
    Ok(())
}

/// `target` holds exactly `output_window`.
fn fill_level_roi<T: Copy + Default>(
    ll: CoefficientSource<'_, T>,
    target: &mut [T],
    output_window: Rect,
    decomposition: &DecompositionLevelRecord,
    (storage, coefficients): (&TileRecords<'_>, &[T]),
    idwt_output_samples: &mut usize,
    filter: &mut impl FnMut(&mut [T], Rect),
) {
    let hl = CoefficientSource::from_sub_band(
        &storage.sub_bands[decomposition.sub_bands[0]],
        coefficients,
    );
    let lh = CoefficientSource::from_sub_band(
        &storage.sub_bands[decomposition.sub_bands[1]],
        coefficients,
    );
    let hh = CoefficientSource::from_sub_band(
        &storage.sub_bands[decomposition.sub_bands[2]],
        coefficients,
    );
    *idwt_output_samples = idwt_output_samples.saturating_add(target.len());

    interleave_samples_roi(ll, hl, lh, hh, target, output_window);
    if output_window.width() > 0 && output_window.height() > 0 {
        filter(target, output_window);
    }
}

pub(super) fn interleave_samples_roi<T: Copy + Default>(
    ll: CoefficientSource<'_, T>,
    hl: CoefficientSource<'_, T>,
    lh: CoefficientSource<'_, T>,
    hh: CoefficientSource<'_, T>,
    output: &mut [T],
    output_window: Rect,
) {
    // Band coordinates are absolute (Formula B-15). Each source resolves them
    // against its own rect in `get`, because the origin of a windowed
    // intermediate output can lie inside the band plane.
    let width = output_window.width() as usize;
    for y in output_window.y.start()..output_window.y.end() {
        let low_y = y % 2 == 0;
        let band_y = y / 2;
        for x in output_window.x.start()..output_window.x.end() {
            let low_x = x % 2 == 0;
            let band_x = x / 2;
            let source = match (low_x, low_y) {
                (true, true) => ll,
                (false, true) => hl,
                (true, false) => lh,
                (false, false) => hh,
            };
            let dst = (y - output_window.y.start()) as usize * width
                + (x - output_window.x.start()) as usize;
            output[dst] = source.get(band_x, band_y);
        }
    }
}
