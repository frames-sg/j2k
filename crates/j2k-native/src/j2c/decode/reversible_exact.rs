// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact reversible transforms for tiles whose headers don't prove the
//! `f32` transforms exact.
//!
//! The `f32` reversible transforms are exact while every value they compute
//! is an integer of magnitude at most 2^24, so they run whenever a bound
//! shows that. Most headers do (see `reversible_range`). For a tile whose
//! header doesn't, each component's bound is computed again from its decoded
//! coefficients, after Tier-1 and before its IDWT. A component that bound
//! doesn't cover runs its IDWT in integers from the same coefficients, which
//! convert exactly, and a tile whose sample bounds don't cover its colour
//! transform runs that in integers too, at the end of the decode. Nothing is
//! decoded twice. The decodes that stream rows or pipeline levels keep the
//! `f32` transforms unchecked.

use alloc::vec::Vec;
use core::ops::Range;

use super::super::build::{self, SubBandType};
use super::super::codestream::{ComponentInfo, Header, WaveletTransform};
use super::super::idwt;
use super::super::reversible_range::{
    self, header_band_bounds, rct_fits, sample_bound, tile_applies_rct, F32_EXACT_INTEGER_LIMIT,
};
use super::super::tile::Tile;
use super::store::{mct_tile_rect, plane_rect_and_stride};
use super::{DecompositionStorage, TileDecodeContext};
use crate::error::{DecodingError, Result, ValidationError};
use crate::{try_reserve_decode_elements, HtCodeBlockDecoder};

/// Set by tests to keep the samples of every integer component that a
/// colour transform follows, and to run those tiles' transform in integers,
/// whatever the samples' bounds. Tile workers read it, so it is shared by
/// every thread; it changes no decoded sample.
#[cfg(test)]
pub(crate) static KEEP_WIDE_SAMPLES: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
fn keep_wide_samples() -> bool {
    KEEP_WIDE_SAMPLES.load(core::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(test))]
const fn keep_wide_samples() -> bool {
    false
}

/// Whether `tile` takes the `f32` reversible transforms though its header
/// doesn't prove them exact, so that its decoded coefficients are checked
/// before each component's transform.
pub(crate) fn tile_needs_data_check(tile: &Tile<'_>) -> bool {
    !tile
        .component_infos
        .iter()
        .any(ComponentInfo::requires_exact_integer_decode)
        && !reversible_range::tile_header_fits_f32(tile)
}

/// A tile whose inverse RCT runs in integers.
#[derive(Debug)]
pub(crate) struct ExactRctTile {
    pub(crate) tile: u32,
    /// For each of the first three components, its samples over the tile's
    /// MCT rectangle (see `store::mct_tile_rect`) when `f32` can't hold
    /// them, else nothing: its plane holds them.
    wide: [Vec<i64>; 3],
}

impl ExactRctTile {
    /// Row `range` of each component's wide samples, where it has them.
    pub(crate) fn wide_rows(&self, range: &Range<usize>) -> Result<[Option<&[i64]>; 3]> {
        let mut rows = [None; 3];
        for (row, wide) in rows.iter_mut().zip(&self.wide) {
            if !wide.is_empty() {
                *row = Some(
                    wide.get(range.clone())
                        .ok_or(DecodingError::CodeBlockDecodeFailure)?,
                );
            }
        }
        Ok(rows)
    }
}

/// The sample bounds of a tile's first three components as their
/// transforms finish, and their samples `f32` can't hold, for the colour
/// transform after them.
#[derive(Default)]
pub(super) struct TileSampleBounds {
    bounds: [Option<u64>; 3],
    wide: [Vec<i64>; 3],
}

impl TileSampleBounds {
    /// Records that `tile` transforms its colour in integers when its
    /// sample bounds don't show the `f32` transform exact.
    pub(super) fn finish(self, tile: &Tile<'_>, tile_ctx: &mut TileDecodeContext) -> Result<()> {
        if !tile_applies_rct(tile) {
            return Ok(());
        }
        let fits = match self.bounds {
            [Some(y), Some(cb), Some(cr)] => rct_fits([y, cb, cr]),
            _ => false,
        } && !(keep_wide_samples() && self.wide.iter().any(|wide| !wide.is_empty()));
        if !fits {
            #[cfg(test)]
            {
                tile_ctx.debug_counters.integer_rct_tiles += 1;
            }
            tile_ctx
                .exact_rct_tiles
                .try_reserve(1)
                .map_err(|_| DecodingError::HostAllocationFailed)?;
            tile_ctx.exact_rct_tiles.push(ExactRctTile {
                tile: tile.idx,
                wide: self.wide,
            });
        }
        Ok(())
    }
}

/// The IDWT of component `component_idx` of a tile that needs the data
/// check: in `f32` when the bound from its decoded coefficients shows that
/// exact, else in integers. Records the component's sample bound.
#[expect(
    clippy::too_many_arguments,
    reason = "the checked IDWT takes idwt::apply's inputs and the tile's bounds"
)]
pub(super) fn apply_idwt(
    tile: &Tile<'_>,
    component_idx: usize,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    parallel: bool,
    bounds: &mut TileSampleBounds,
) -> Result<()> {
    let info = &tile.component_infos[component_idx];
    let transform = info.wavelet_transform();
    let colour_transform_follows = tile_applies_rct(tile) && component_idx < 3;
    // A colour transform after the IDWT needs a tighter bound: the bands are
    // scanned until the samples' bound shows its sums exact too, if they do.
    let fits = |bound: u64| !colour_transform_follows || rct_fits([bound; 3]);
    let data_bound = if reversible_range::is_reversible(info) {
        data_sample_bound(storage, component_idx, info, header, fits)?
    } else {
        Some(0)
    };
    let bound = if let Some(bound) = data_bound {
        idwt::apply(
            storage,
            tile_ctx,
            component_idx,
            header,
            transform,
            ht_decoder,
            parallel,
            crate::j2c::mct::SampleShift::Copy,
        )?;
        // A bound too loose for the colour transform is replaced by the
        // samples' own largest magnitude: they are exact integers, and real
        // samples sit far below any bound that follows the coefficients.
        if fits(bound) {
            bound
        } else {
            largest_output_sample(tile_ctx).unwrap_or(bound)
        }
    } else {
        let (largest, wide) = exact_idwt(
            tile,
            storage,
            tile_ctx,
            component_idx,
            header,
            colour_transform_follows,
        )?;
        if let Some(slot) = bounds.wide.get_mut(component_idx) {
            *slot = wide;
        }
        largest
    };
    if let Some(slot) = bounds.bounds.get_mut(component_idx) {
        *slot = Some(bound);
    }
    Ok(())
}

/// The bound on component `component_idx`'s reconstructed samples from its
/// decoded coefficients, or `None` when it doesn't show the `f32` IDWT
/// exact. Bands are scanned from the coarsest level up until the bound is
/// `tight_enough`, and the header bounds stand in for the levels not scanned
/// yet: the coarse levels alone often prove the transform, and they hold
/// few coefficients.
fn data_sample_bound(
    storage: &DecompositionStorage<'_>,
    component_idx: usize,
    info: &ComponentInfo,
    header: &Header<'_>,
    tight_enough: impl Fn(u64) -> bool,
) -> Result<Option<u64>> {
    let composition = &storage.tile_decompositions[component_idx];
    let decompositions = &storage.decompositions[composition.decompositions.clone()];
    let levels = decompositions
        .len()
        .saturating_sub(usize::from(header.skipped_resolution_levels));
    let levels_u8 = u8::try_from(levels).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
    let low = band_max(storage, composition.first_ll_sub_band)?;
    let mut scanned = Vec::new();
    try_reserve_decode_elements(&mut scanned, levels)?;
    loop {
        let bound = sample_bound(low, levels_u8, |resolution| {
            match scanned.get(usize::from(resolution) - 1) {
                Some(&bands) => Ok(Some(bands)),
                None => header_band_bounds(info, resolution),
            }
        })?;
        if bound.is_some_and(&tight_enough) || scanned.len() == levels {
            return Ok(bound);
        }
        let mut bands = [0_u64; 3];
        for &index in &decompositions[scanned.len()].sub_bands {
            let slot = match storage.sub_bands[index].sub_band_type {
                SubBandType::HighLow => 0,
                SubBandType::LowHigh => 1,
                SubBandType::HighHigh => 2,
                SubBandType::LowLow => continue,
            };
            bands[slot] = band_max(storage, index)?;
        }
        scanned.push(bands);
    }
}

/// The largest coefficient magnitude of sub-band `index`. The coefficients
/// are integers of at most 24 bits (see
/// `ComponentInfo::requires_exact_integer_decode`).
fn band_max(storage: &DecompositionStorage<'_>, index: usize) -> Result<u64> {
    let range = storage.sub_bands[index].coefficients.clone();
    storage
        .coefficients
        .get(range)
        .map(largest_magnitude)
        .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}

/// The largest magnitude of the `f32` IDWT output's samples, which are
/// integers of at most 2^24 (see [`data_sample_bound`]), or `None` when a
/// region decode left the last level in the component's plane.
fn largest_output_sample(tile_ctx: &TileDecodeContext) -> Option<u64> {
    let output = &tile_ctx.idwt_output;
    (output.placement == idwt::IdwtPlacement::Coefficients)
        .then(|| largest_magnitude(&output.coefficients))
}

/// The largest magnitude of `values`, integers of at most 2^24 and never
/// NaN, whose magnitudes order as their bit patterns do.
fn largest_magnitude(values: &[f32]) -> u64 {
    let largest = values.iter().fold(0_u32, |largest, value| {
        largest.max(value.to_bits() & 0x7FFF_FFFF)
    });
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a non-negative integer of at most 24 bits"
    )]
    let largest = f32::from_bits(largest) as u64;
    largest
}

/// The IDWT of component `component_idx` in integers. Returns the largest
/// sample magnitude, and when a colour transform follows and `f32` can't
/// hold every sample, the samples over the tile's MCT rectangle. The `f32`
/// output the store reads holds every sample rounded once.
fn exact_idwt(
    tile: &Tile<'_>,
    storage: &mut DecompositionStorage<'_>,
    tile_ctx: &mut TileDecodeContext,
    component_idx: usize,
    header: &Header<'_>,
    colour_transform_follows: bool,
) -> Result<(u64, Vec<i64>)> {
    #[cfg(test)]
    {
        tile_ctx.debug_counters.integer_idwt_components += 1;
    }
    // The coefficient layout may hold every component, or only this one;
    // all of them are integers below 2^24 and convert exactly.
    build::convert_coefficients_to_integers(storage)?;
    storage.exact_integer_decode = true;
    let transformed = idwt::apply(
        storage,
        tile_ctx,
        component_idx,
        header,
        WaveletTransform::Reversible53,
        &mut None,
        false,
        crate::j2c::mct::SampleShift::Copy,
    );
    storage.exact_integer_decode = false;
    transformed?;

    let output = &mut tile_ctx.idwt_output;
    let samples = core::mem::take(&mut output.coefficients_i64);
    let largest = samples
        .iter()
        .map(|sample| sample.unsigned_abs())
        .max()
        .unwrap_or(0);
    output.coefficients.clear();
    try_reserve_decode_elements(&mut output.coefficients, samples.len())?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "samples past 2^24 round once; the wide samples keep them for the colour transform"
    )]
    output
        .coefficients
        .extend(samples.iter().map(|&sample| sample as f32));
    let wide =
        if colour_transform_follows && (largest > F32_EXACT_INTEGER_LIMIT || keep_wide_samples()) {
            wide_samples(tile, header, tile_ctx, &samples)?
        } else {
            Vec::new()
        };
    output_samples_returned(tile_ctx, samples);
    Ok((largest, wide))
}

/// Hand the integer IDWT output's buffer back for the next exact component.
fn output_samples_returned(tile_ctx: &mut TileDecodeContext, mut samples: Vec<i64>) {
    samples.clear();
    tile_ctx.idwt_output.coefficients_i64 = samples;
}

/// The samples of the IDWT output `samples`, which covers
/// `tile_ctx.idwt_output.rect`, over the tile's MCT rectangle, row by row.
fn wide_samples(
    tile: &Tile<'_>,
    header: &Header<'_>,
    tile_ctx: &TileDecodeContext,
    samples: &[i64],
) -> Result<Vec<i64>> {
    let (plane_rect, _) = plane_rect_and_stride(header, tile_ctx);
    let rect = mct_tile_rect(tile, header, plane_rect)?;
    let source = tile_ctx.idwt_output.rect;
    if rect.intersect(source) != rect {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let width = rect.width() as usize;
    let count = width
        .checked_mul(rect.height() as usize)
        .ok_or(ValidationError::ImageTooLarge)?;
    let mut wide = Vec::new();
    try_reserve_decode_elements(&mut wide, count)?;
    let source_width = source.width() as usize;
    for y in rect.y0..rect.y1 {
        let start = (y - source.y0) as usize * source_width + (rect.x0 - source.x0) as usize;
        wide.extend_from_slice(
            samples
                .get(start..start + width)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?,
        );
    }
    Ok(wide)
}
