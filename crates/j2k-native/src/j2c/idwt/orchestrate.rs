// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::super::build::{DecompositionLevelRecord, SubBandRecord};
use super::super::codestream::Transformation;
use super::super::decode::{TileRecords, TileWorkspace};
#[cfg(feature = "parallel")]
use super::banded::{filter_2d_banded_pair, filter_2d_banded_pair_lanes, pair_runs_on_pool};
use super::banded::{planned_band_scratch_elements, planned_pair_band_scratch_elements};
use super::direct::{apply_level, apply_level_into, apply_level_lanes};
use super::levels::synthesize_i64;
use super::model::{
    level_buffer_sizes, IdwtPlacement, IntegerSubBandSamples, ReconstructedLevel, SubBandSamples,
};
use super::roi::apply_roi;
use crate::error::{DecodingError, ValidationError};
use crate::j2c::mct::SampleShift;
use crate::j2c::MainHeader;
use crate::tiles::Rect;
use crate::{
    checked_decode_usize_product2, try_reserve_decode_elements, try_resize_decode_elements,
    HtCodeBlockDecoder, J2kIdwtBand, J2kRect, Result,
};

/// The levels [`apply`] reconstructs for component `component_index`, and
/// the LL band they start from. A last level left to the RGB8 pack stays in
/// its sub-bands, and a lower resolution skips the finest levels.
fn active_levels<'s>(
    records: &'s TileRecords<'_>,
    workspace: &TileWorkspace,
    component_index: usize,
    main_header: &MainHeader<'_>,
) -> (&'s [DecompositionLevelRecord], &'s SubBandRecord) {
    let tile_decompositions = &records.tile_components[component_index];
    let decompositions =
        &records.decomposition_levels[tile_decompositions.decomposition_levels.clone()];
    let skipped = main_header.omitted_resolutions as usize
        + usize::from(workspace.fused_last_level.is_some());
    (
        &decompositions[..decompositions.len().saturating_sub(skipped)],
        &records.sub_bands[tile_decompositions.ll_sub_band],
    )
}

/// Where [`apply`] writes a level.
enum LevelTarget<'t> {
    /// A buffer that grows to the size of the level.
    Buffer(&'t mut Vec<f32>),
    /// The plane of another component that has room for the level.
    Plane(&'t mut [f32]),
}

/// Two buffers are enough for all levels, because a level reads only the one
/// before it: they are written in turns. This says whether write `index` of
/// `writes` goes to the scratch buffer, so that the last one doesn't.
const fn writes_scratch(index: usize, writes: usize) -> bool {
    (writes - index).is_multiple_of(2)
}

/// Adds the samples of a level over `rect` to `total`, and returns their number.
fn count_level(total: &mut usize, rect: Rect) -> Result<usize> {
    let samples = checked_decode_usize_product2(rect.width() as usize, rect.height() as usize)?;
    *total = total.saturating_add(samples);
    Ok(samples)
}

/// Give `buffer` room for the largest level it will hold, which covers `rect`.
///
/// When fresh buffers come zeroed from the allocator, an empty one is
/// allocated zeroed here, so that `try_grow_level_buffer` doesn't zero-fill it
/// on this thread before parallel workers write it.
fn prepare_level_buffer(buffer: &mut Vec<f32>, rect: Rect) -> Result<()> {
    let (s_min, s_max) = level_buffer_sizes(rect)?;
    if buffer.len() >= s_min {
        return Ok(());
    }
    if buffer.is_empty() && buffer.capacity() < s_max && crate::fresh_decode_buffers_come_zeroed() {
        super::try_grow_level_buffer(buffer, s_max)
    } else {
        try_reserve_decode_elements(buffer, s_max)
    }
}

/// Whether [`apply`] reconstructs component `component_index` in `i32` lanes
/// when its caller allows them: a reversible whole-window transform with
/// levels to lift, none of a single sample at an odd column or row (see
/// [`super::integer::lifts_exactly`]), and neither a code-block decoder's
/// IDWT hook nor a last level the RGB8 pack fuses, which read `f32` levels.
/// The caller skips the data check only then.
pub(crate) fn lifts_in_lanes(
    records: &TileRecords<'_>,
    workspace: &TileWorkspace,
    component_index: usize,
    main_header: &MainHeader<'_>,
    (transform, has_backend): (Transformation, bool),
) -> bool {
    if transform != Transformation::Reversible53
        || has_backend
        || records.region_plan.is_some()
        || records.decodes_integers
        || workspace.fused_last_level.is_some()
    {
        return false;
    }
    let (decompositions, _) = active_levels(records, workspace, component_index, main_header);
    !decompositions.is_empty()
        && decompositions
            .iter()
            .all(|decomposition| super::integer::lifts_exactly(decomposition.combined_area))
}

/// Reconstruct a component from its sub-bands, up to the resolution that is
/// needed (T.800 Annex F). The samples go to `workspace.reconstructed`.
///
/// With `lanes`, given only where [`lifts_in_lanes`] holds, the component
/// lifts in `i32` lanes (see [`super::integer`]) and its output holds the
/// samples' bits, which [`super::ReconstructedComponent::bits`] records.
#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "the level loop keeps both ping-pong buffers, band scratch, backend hook, arithmetic and optional fused output shift in one place"
)]
pub(crate) fn apply(
    records: &TileRecords<'_>,
    workspace: &mut TileWorkspace,
    component_index: usize,
    main_header: &MainHeader<'_>,
    transform: Transformation,
    backend: &mut Option<&mut dyn HtCodeBlockDecoder>,
    parallel: bool,
    lanes: bool,
    final_shift: crate::j2c::mct::SampleShift,
) -> Result<()> {
    workspace.reconstructed.placement = IdwtPlacement::Coefficients;
    workspace.reconstructed.bits = false;
    workspace.reconstructed.shift_applied = false;
    if records.decodes_integers && transform != Transformation::Reversible53 {
        return Err(DecodingError::UnsupportedFeature(
            "integer IDWT requires reversible 5/3 coding",
        )
        .into());
    }
    if records.region_plan.is_some() {
        return apply_roi(records, workspace, component_index, main_header, transform);
    }
    if records.decodes_integers {
        return apply_full_i64(records, workspace, component_index, main_header);
    }

    // A last level left to the RGB8 pack stays in its sub-bands, like the levels
    // above the resolution that is wanted.
    let (decompositions, ll_sub_band) =
        active_levels(records, workspace, component_index, main_header);

    if lanes {
        if !lifts_in_lanes(
            records,
            workspace,
            component_index,
            main_header,
            (transform, backend.is_some()),
        ) {
            // The caller skipped the data check for the lanes.
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        return apply_lanes(
            records,
            workspace,
            (decompositions, ll_sub_band),
            parallel,
            final_shift,
        );
    }

    let (scratch_buf, output, band_scratch) = (
        &mut workspace.wavelet_scratch,
        &mut workspace.reconstructed,
        &mut workspace.idwt_band_scratch,
    );

    // Earlier components have consumed every coefficient before their
    // finest high bands. Reconstruct into that dead prefix while preserving
    // component zero's LL in `output.coefficients` until the final pack.
    let mut prefix = if workspace.fused_last_level.is_some() && component_index > 0 {
        let rect = decompositions.last().unwrap().combined_area;
        let len = checked_decode_usize_product2(rect.width() as usize, rect.height() as usize)?;
        Some(&mut workspace.component_planes[component_index - 1].samples_f32[..len])
    } else {
        None
    };

    // All components leave the final level to the same row reconstruction and
    // packing code that handles retained plans.
    if workspace.fused_last_level.is_some()
        && transform == Transformation::Reversible53
        && !decompositions.is_empty()
    {
        let operation_control = &workspace.operation_control;
        let mut levels = [super::CodestreamPyramidLevel::EMPTY; 32];
        let level_count = decompositions.len();
        let slots = levels
            .get_mut(..level_count)
            .ok_or(ValidationError::ImageTooLarge)?;
        for (slot, decomposition) in slots.iter_mut().zip(decompositions) {
            let [hl, lh, hh] = decomposition
                .sub_bands
                .map(|index| &records.sub_bands[index]);
            *slot = super::CodestreamPyramidLevel {
                rect: J2kRect::from(decomposition.combined_area),
                high: [hl, lh, hh].map(|band| J2kIdwtBand {
                    rect: J2kRect::from(band.area),
                    coefficients: &records.coefficients_f32[band.coefficients.clone()],
                }),
            };
        }
        let initial_ll = J2kIdwtBand {
            rect: J2kRect::from(ll_sub_band.area),
            coefficients: &records.coefficients_f32[ll_sub_band.coefficients.clone()],
        };
        let target = match prefix.as_deref_mut() {
            Some(samples) => super::direct::PyramidTarget::Prefix(samples),
            None => super::direct::PyramidTarget::Vector(&mut output.samples_f32),
        };
        let (rect, written) = super::direct::reconstruct_pyramid(
            initial_ll,
            slots,
            target,
            scratch_buf,
            band_scratch,
            parallel,
            || operation_control.check(),
        )?;
        output.area = Rect::spanning(rect.x0..rect.x1, rect.y0..rect.y1);
        output.shift_applied = false;
        workspace.debug_counters.idwt_output_samples = workspace
            .debug_counters
            .idwt_output_samples
            .saturating_add(written);
        return Ok(());
    }

    let Some(finest) = decompositions.last() else {
        // The LL sub-band is all there is.
        let samples = &records.coefficients_f32[ll_sub_band.coefficients.clone()];
        output.samples_f32.clear();
        try_reserve_decode_elements(&mut output.samples_f32, samples.len())?;
        output.samples_f32.extend_from_slice(samples);
        output.area = ll_sub_band.area;
        let total = &mut workspace.debug_counters.idwt_output_samples;
        *total = total.saturating_add(samples.len());
        return Ok(());
    };

    // The two finest levels may run as one pass on the pool, which writes
    // only the finer level.
    #[cfg(feature = "parallel")]
    let pair = parallel
        && backend.is_none()
        && decompositions.len() >= 2
        && pair_runs_on_pool(
            decompositions[decompositions.len() - 2].combined_area,
            decompositions[decompositions.len() - 1].combined_area,
            parallel,
        );
    #[cfg(not(feature = "parallel"))]
    let pair = false;
    let writes = decompositions.len() - usize::from(pair);

    if prefix.is_none() {
        prepare_level_buffer(&mut output.samples_f32, finest.combined_area)?;
    }
    if writes > 1 {
        // The largest level that isn't the last one written.
        prepare_level_buffer(scratch_buf, decompositions[writes - 2].combined_area)?;
    }

    // Level buffers only grow, so the level before is the first `len` samples
    // of its buffer.
    let (mut rect, mut len) = (ll_sub_band.area, 0);
    for (index, decomposition) in decompositions.iter().enumerate().take(writes) {
        workspace.operation_control.check()?;
        let samples = &mut workspace.debug_counters.idwt_output_samples;
        let to_scratch = writes_scratch(index, writes);
        let (previous, target) = match (to_scratch, prefix.as_deref_mut()) {
            (true, Some(prefix)) => (&*prefix, LevelTarget::Buffer(&mut *scratch_buf)),
            (true, None) => (
                &output.samples_f32[..],
                LevelTarget::Buffer(&mut *scratch_buf),
            ),
            (false, Some(prefix)) => (&scratch_buf[..], LevelTarget::Plane(prefix)),
            (false, None) => (
                &scratch_buf[..],
                LevelTarget::Buffer(&mut output.samples_f32),
            ),
        };
        let input = if index == 0 {
            SubBandSamples::from_sub_band(ll_sub_band, records)
        } else {
            SubBandSamples::from_output(&previous[..len], rect)
        };
        // Only the last write may shift, and only if it isn't to a plane that
        // later levels still read.
        let last = index + 1 == writes;
        let shift = match target {
            LevelTarget::Buffer(_) if last => final_shift,
            _ => SampleShift::Copy,
        };
        #[cfg(feature = "parallel")]
        if pair && last {
            len = count_level(samples, decomposition.combined_area)
                .and_then(|_| count_level(samples, finest.combined_area))?;
            let target = match target {
                LevelTarget::Plane(plane) => plane,
                LevelTarget::Buffer(buffer) => {
                    super::try_grow_level_buffer(buffer, len)?;
                    &mut buffer[..]
                }
            };
            rect = filter_2d_banded_pair(
                input,
                [decomposition, finest],
                target,
                band_scratch,
                transform,
                records,
                shift,
            )?
            .area;
            output.shift_applied = !matches!(shift, SampleShift::Copy);
            break;
        }
        let (level, shifted) = match target {
            LevelTarget::Buffer(buffer) => apply_level(
                input,
                buffer,
                band_scratch,
                decomposition,
                transform,
                records,
                backend,
                parallel,
                shift,
            )?,
            LevelTarget::Plane(plane) => (
                apply_level_into(
                    input,
                    plane,
                    band_scratch,
                    decomposition,
                    transform,
                    records,
                    parallel,
                )?,
                false,
            ),
        };
        output.shift_applied = shifted;
        rect = level.area;
        len = count_level(samples, rect)?;
    }

    // Keep the first fused LL intact when writing a prior plane. Otherwise
    // drop samples a larger earlier component left past this output rect.
    if prefix.is_none() {
        output.samples_f32.truncate(len);
    }
    output.area = rect;
    Ok(())
}

/// The `f32` IDWT workspace [`apply`] holds at most for a component whose
/// finest active level is `highest`, above `second` and `third` when it has
/// them, planned for the pool: the finest level's output, the band scratch,
/// and the intermediate buffer of the level written before the last. Level
/// by level, that is `second` with the finest level's band scratch. When
/// the two finest levels pair (see [`planned_pair_band_scratch_elements`]),
/// their one pass writes only the finest level, so the buffer holds `third`
/// and the band scratch is the pair's. A serial decode or a code-block
/// decoder hook keeps the level passes, so a component whose levels pair is
/// planned for the larger of both.
pub(crate) fn planned_workspace_elements(
    highest: Rect,
    [second, third]: [Option<Rect>; 2],
    transform: Transformation,
) -> Result<usize> {
    let padded = |rect: Option<Rect>| {
        rect.map_or(Ok(0), |rect| {
            level_buffer_sizes(rect).map(|(_, maximum)| maximum)
        })
    };
    let total = |elements: [usize; 3]| {
        elements
            .into_iter()
            .try_fold(0_usize, usize::checked_add)
            .ok_or(ValidationError::ImageTooLarge)
    };
    let output = padded(Some(highest))?;
    let band_scratch =
        planned_band_scratch_elements(highest.width() as usize, highest.height() as usize)?;
    let levels = total([output, padded(second)?, band_scratch])?;
    let pair_band_scratch = match second {
        Some(inner) => planned_pair_band_scratch_elements(inner, highest, transform)?,
        None => None,
    };
    match pair_band_scratch {
        Some(pair_band_scratch) => {
            Ok(levels.max(total([output, padded(third)?, pair_band_scratch])?))
        }
        None => Ok(levels),
    }
}

/// [`apply`] of a component that lifts in `i32` lanes, whose levels are
/// `decompositions` above the LL sub-band `ll_sub_band`. Every level keeps
/// its samples as bits. The store turns the last level's into values as it
/// copies them, with the level shift, unless the pool ran the two finest
/// levels as one pass: its workers then do both with `final_shift`.
fn apply_lanes(
    records: &TileRecords<'_>,
    workspace: &mut TileWorkspace,
    (decompositions, ll_sub_band): (&[DecompositionLevelRecord], &SubBandRecord),
    parallel: bool,
    final_shift: crate::j2c::mct::SampleShift,
) -> Result<()> {
    #[cfg(not(feature = "parallel"))]
    let _ = final_shift;
    let (scratch_buf, output, band_scratch) = (
        &mut workspace.wavelet_scratch,
        &mut workspace.reconstructed,
        &mut workspace.idwt_band_scratch,
    );
    // The two finest levels may run as one pass on the pool, as in `apply`.
    #[cfg(feature = "parallel")]
    let pair = parallel
        && decompositions.len() >= 2
        && pair_runs_on_pool(
            decompositions[decompositions.len() - 2].combined_area,
            decompositions[decompositions.len() - 1].combined_area,
            parallel,
        );
    #[cfg(not(feature = "parallel"))]
    let pair = false;
    let writes = decompositions.len() - usize::from(pair);

    let finest = decompositions
        .last()
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    prepare_level_buffer(&mut output.samples_f32, finest.combined_area)?;
    if writes > 1 {
        prepare_level_buffer(scratch_buf, decompositions[writes - 2].combined_area)?;
    }

    let (mut rect, mut len) = (ll_sub_band.area, 0);
    for (index, decomposition) in decompositions.iter().enumerate().take(writes) {
        workspace.operation_control.check()?;
        let samples = &mut workspace.debug_counters.idwt_output_samples;
        let (previous, target) = if writes_scratch(index, writes) {
            (&output.samples_f32, &mut *scratch_buf)
        } else {
            (&*scratch_buf, &mut output.samples_f32)
        };
        // The LL sub-band holds decoded coefficients; a level's output, bits.
        let ll_bits = index > 0;
        let input = if ll_bits {
            SubBandSamples::from_output(&previous[..len], rect)
        } else {
            SubBandSamples::from_sub_band(ll_sub_band, records)
        };
        #[cfg(feature = "parallel")]
        if pair && index + 1 == writes {
            len = count_level(samples, decomposition.combined_area)
                .and_then(|_| count_level(samples, finest.combined_area))?;
            super::try_grow_level_buffer(target, len)?;
            rect = filter_2d_banded_pair_lanes(
                input,
                [decomposition, finest],
                &mut target[..],
                band_scratch,
                ll_bits,
                records,
                final_shift,
            )?
            .area;
            output.shift_applied = !matches!(final_shift, SampleShift::Copy);
            break;
        }
        rect = apply_level_lanes(
            input,
            ll_bits,
            target,
            band_scratch,
            decomposition,
            records,
            parallel,
        )?
        .area;
        len = count_level(samples, rect)?;
    }
    output.samples_f32.truncate(len);
    output.area = rect;
    output.bits = !pair;
    #[cfg(test)]
    {
        workspace.debug_counters.lane_idwt_components += 1;
    }
    Ok(())
}

/// One 5/3 level on `i64` samples from `input`, its LL band, and the stored
/// others into `target`.
pub(super) fn apply_level_i64(
    input: IntegerSubBandSamples<'_>,
    target: &mut Vec<i64>,
    decomposition: &DecompositionLevelRecord,
    records: &TileRecords<'_>,
) -> Result<ReconstructedLevel> {
    let rect = decomposition.combined_area;
    let len = checked_decode_usize_product2(rect.width() as usize, rect.height() as usize)?;
    try_resize_decode_elements(target, len, 0)?;
    let [hl, lh, hh] = decomposition
        .sub_bands
        .map(|index| &records.coefficients_i64[records.sub_bands[index].coefficients.clone()]);
    synthesize_i64(rect, [input.samples, hl, lh, hh], target)?;
    Ok(ReconstructedLevel { area: rect })
}

fn apply_full_i64(
    records: &TileRecords<'_>,
    workspace: &mut TileWorkspace,
    component_index: usize,
    main_header: &MainHeader<'_>,
) -> Result<()> {
    debug_assert!(records.region_plan.is_none() && workspace.fused_last_level.is_none());
    let (levels, lowest) = active_levels(records, workspace, component_index, main_header);
    let output = &mut workspace.reconstructed;
    let scratch = &mut workspace.idwt_scratch_buffer_i64;
    let samples = &mut workspace.debug_counters.idwt_output_samples;

    let reserve = |buffer: &mut Vec<i64>, level: &DecompositionLevelRecord| {
        let (needed, padded) = level_buffer_sizes(level.combined_area)?;
        if buffer.len() < needed {
            try_reserve_decode_elements(buffer, padded)?;
        }
        Ok::<_, crate::DecodeError>(())
    };
    let Some(finest) = levels.last() else {
        let coefficients = &records.coefficients_i64[lowest.coefficients.clone()];
        output.samples_i64.clear();
        try_reserve_decode_elements(&mut output.samples_i64, coefficients.len())?;
        output.samples_i64.extend_from_slice(coefficients);
        output.area = lowest.area;
        *samples = samples.saturating_add(coefficients.len());
        return Ok(());
    };
    reserve(&mut output.samples_i64, finest)?;
    if let [.., second, _] = levels {
        reserve(scratch, second)?;
    }

    output.area = lowest.area;
    for (index, level) in levels.iter().enumerate() {
        workspace.operation_control.check()?;
        let (previous, target) = if writes_scratch(index, levels.len()) {
            (&output.samples_i64, &mut *scratch)
        } else {
            (&*scratch, &mut output.samples_i64)
        };
        let input = if index == 0 {
            IntegerSubBandSamples::from_sub_band(lowest, records)
        } else {
            IntegerSubBandSamples::from_output(previous, output.area)
        };
        output.area = apply_level_i64(input, target, level, records)?.area;
        count_level(samples, output.area)?;
    }
    Ok(())
}
