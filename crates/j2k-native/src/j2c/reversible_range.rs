// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounds on the values the reversible transforms of a codestream compute.
//!
//! The reversible 5/3 wavelet and colour transforms run in `f32`, which is
//! exact only while every operand, sum and result is an integer of magnitude
//! at most 2^24. The quantization exponents, guard bits and ROI shift bound
//! each sub-band's coefficients whatever the code blocks hold, and the
//! bounds below follow those through each lifting step. A stream the header
//! bounds don't prove exact is bounded again from its decoded coefficients
//! before each component's transform (see `decode::reversible_exact`).
//!
//! The same bounds decide where the 5/3 transform lifts in `i32` lanes
//! instead (see `idwt::integer`): every value must stay within
//! [`I32_LIFTING_LIMIT`], whatever the code blocks hold.

use super::build::SubBandType;
use super::codestream::{ComponentInfo, Header, QuantizationStyle, WaveletTransform};
use super::tile::Tile;
use crate::error::Result;
use crate::reader::BitReader;

/// The largest magnitude up to which `f32` holds every integer.
pub(crate) const F32_EXACT_INTEGER_LIMIT: u64 = 1 << 24;

/// The largest magnitude an `i32` holds, which every operand, sum and
/// result of the `i32` 5/3 lifting must stay within.
pub(crate) const I32_LIFTING_LIMIT: u64 = (1 << 31) - 1;

/// The most coefficient bits `f32` holds exactly.
const F32_EXACT_COEFFICIENT_BITS: u32 = 24;

/// The error a decode plan's builder returns for a tile whose `f32`
/// reversible transforms [`tile_reversible_route`] doesn't prove exact.
/// Plans have no data check and no integer transforms, so their executors
/// would return other samples than the image decoder; the image decoder
/// takes such streams instead.
pub(crate) const PLAN_TRANSFORMS_NOT_EXACT: &str =
    "reversible transform values may exceed 2^24; the f32 plan transforms are not exact for this stream";

/// How the image decoder runs the reversible transforms of a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReversibleRoute {
    /// The header bounds every transform value within
    /// [`F32_EXACT_INTEGER_LIMIT`] whatever the code blocks hold: `f32`.
    ProvenF32,
    /// `f32`, after a check of the decoded coefficients that switches a
    /// component's IDWT, or the tile's colour transform, to integers where
    /// it fails (see `decode::reversible_exact`).
    DataChecked,
    /// Integers from Tier-1 on: a component's samples are too deep, or its
    /// coefficients may be integers `f32` doesn't hold (see
    /// `ComponentInfo::requires_exact_integer_decode`).
    Integer,
}

/// How the image decoder runs the reversible transforms of `tile`. Decode
/// plans, which run them in `f32` with no check, take only
/// [`ReversibleRoute::ProvenF32`] tiles (see
/// [`tile_transforms_proven_f32_exact`]).
pub(crate) fn tile_reversible_route(tile: &Tile<'_>) -> ReversibleRoute {
    if tile
        .component_infos
        .iter()
        .any(ComponentInfo::requires_exact_integer_decode)
    {
        ReversibleRoute::Integer
    } else if tile_header_fits_f32(tile) {
        ReversibleRoute::ProvenF32
    } else {
        ReversibleRoute::DataChecked
    }
}

/// Whether the `f32` reversible transforms of `tile` are exact whatever its
/// code blocks hold, as the image decoder decides for it: the condition
/// under which a decode plan, which has no data check, may take the tile.
pub(crate) fn tile_transforms_proven_f32_exact(tile: &Tile<'_>) -> bool {
    tile_reversible_route(tile) == ReversibleRoute::ProvenF32
}

/// Whether every tile of `tiles` passes [`tile_transforms_proven_f32_exact`]:
/// whether the stream's `f32` reversible transforms are proven exact, as
/// automatic GPU selection and every decode plan builder decide it.
pub(crate) fn tiles_transforms_proven_f32_exact(tiles: &[Tile<'_>]) -> bool {
    tiles.iter().all(tile_transforms_proven_f32_exact)
}

/// Whether every tile of the codestream passes
/// [`tile_transforms_proven_f32_exact`], with tile-part coding and
/// quantization overrides applied.
pub(crate) fn reversible_transforms_fit_f32(
    data: &[u8],
    header: &Header<'_>,
    retained_baseline_bytes: usize,
    control: &crate::DecodeOperationControl,
) -> Result<bool> {
    control.check()?;
    let mut reader = BitReader::with_cancellation(data, control.cancellation());
    let tiles = super::tile::parse(&mut reader, header, retained_baseline_bytes)?;
    control.check()?;
    Ok(tiles_transforms_proven_f32_exact(&tiles))
}

/// Whether the header bounds prove every reversible transform value of
/// `tile` within [`F32_EXACT_INTEGER_LIMIT`]. A header whose step sizes
/// don't cover the bands proves nothing; its decode fails on them.
pub(crate) fn tile_header_fits_f32(tile: &Tile<'_>) -> bool {
    let mut sample_bounds = [0_u64; 3];
    for (index, info) in tile.component_infos.iter().enumerate() {
        let Ok(Some(bound)) = header_sample_bound(info) else {
            return false;
        };
        if let Some(slot) = sample_bounds.get_mut(index) {
            *slot = bound;
        }
    }
    !tile_applies_rct(tile) || rct_fits(sample_bounds)
}

/// Whether `tile` applies the inverse RCT to its first three components.
pub(crate) fn tile_applies_rct(tile: &Tile<'_>) -> bool {
    tile.mct
        && tile.component_infos.len() >= 3
        && tile.component_infos[..3].iter().all(is_reversible)
}

/// Whether `info` is coded with the reversible 5/3 wavelet and no
/// quantization, so that its transform values are integers.
pub(crate) fn is_reversible(info: &ComponentInfo) -> bool {
    info.wavelet_transform() == WaveletTransform::Reversible53
        && info.quantization_info.quantization_style == QuantizationStyle::NoQuantization
}

/// Whether every decoded coefficient of reversible `info` is an integer
/// `f32` holds exactly, whatever its code blocks hold. Components coded
/// otherwise, and headers whose step sizes don't cover the bands, whose
/// decode fails on them, count as fitting.
pub(crate) fn coefficients_fit_f32(info: &ComponentInfo) -> bool {
    if !is_reversible(info) {
        return true;
    }
    let fits = |sub_band_type, resolution| {
        coefficient_bits(info, sub_band_type, resolution)
            .map_or(true, |bits| bits <= F32_EXACT_COEFFICIENT_BITS)
    };
    fits(SubBandType::LowLow, 0)
        && (1..=info.num_decomposition_levels()).all(|resolution| {
            [
                SubBandType::HighLow,
                SubBandType::LowHigh,
                SubBandType::HighHigh,
            ]
            .into_iter()
            .all(|sub_band_type| fits(sub_band_type, resolution))
        })
}

/// A bound on the magnitude of the reconstructed samples of reversible
/// `info` from its header alone, or `None` when a value of its inverse 5/3
/// transform may exceed [`F32_EXACT_INTEGER_LIMIT`]. Components coded
/// otherwise hold no such integers and bound nothing: `Some(0)`.
///
/// # Errors
/// Returns the header's missing-step-size error.
pub(crate) fn header_sample_bound(info: &ComponentInfo) -> Result<Option<u64>> {
    if !is_reversible(info) {
        return Ok(Some(0));
    }
    let Some(low) = coefficient_bound(info, SubBandType::LowLow, 0)? else {
        return Ok(None);
    };
    sample_bound(low, info.num_decomposition_levels(), |resolution| {
        header_band_bounds(info, resolution)
    })
}

/// Whether the inverse 5/3 transform of `info` may lift in `i32` lanes:
/// the component is reversible, every decoded coefficient is an integer
/// `f32` holds exactly (they arrive as `f32`), and the header bounds every
/// operand, sum and result of every level's lifting within
/// [`I32_LIFTING_LIMIT`] for any code-block data. Headers whose step sizes
/// don't cover the bands prove nothing.
pub(crate) fn header_fits_i32(info: &ComponentInfo) -> bool {
    if !is_reversible(info) || !coefficients_fit_f32(info) {
        return false;
    }
    let Ok(Some(low)) = coefficient_bound(info, SubBandType::LowLow, 0) else {
        return false;
    };
    matches!(
        sample_bound_within(
            low,
            info.num_decomposition_levels(),
            |resolution| header_band_bounds(info, resolution),
            I32_LIFTING_LIMIT,
        ),
        Ok(Some(_))
    )
}

/// What the header of reversible `info` says about its levels, from the
/// coarsest, for a decode that checks them as it reads their rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeaderLevels {
    /// The levels whose transform values the header bounds within
    /// [`F32_EXACT_INTEGER_LIMIT`]: they need no check.
    pub(crate) proven: u8,
    /// For each of those, the bound on the samples it reconstructs.
    pub(crate) bounds: [u64; 32],
    /// For each level, the header bounds on its HL, LH and HH coefficients
    /// when they keep its transform values within the limit beside an LL
    /// input of a few times the samples' range, as decoded data reconstructs
    /// it: the check then reads only its LL rows. Where the header allows
    /// wider bands, it reads them too.
    pub(crate) bands: [Option<[u64; 3]>; 32],
}

/// [`HeaderLevels`] of `info`. Components coded otherwise, and headers
/// whose step sizes don't cover the bands, prove nothing.
pub(crate) fn header_levels(info: &ComponentInfo) -> HeaderLevels {
    let mut levels = HeaderLevels {
        proven: 0,
        bounds: [0; 32],
        bands: [None; 32],
    };
    if !is_reversible(info) {
        return levels;
    }
    // An LL input of four times the samples' range: the LL band of the
    // reversible 5/3 transform keeps their range, and the RCT doubles it.
    let sampled_low = 1_u64 << (u32::from(info.size_info.precision) + 2).min(40);
    for (resolution, bands) in (1..=info.num_decomposition_levels()).zip(&mut levels.bands) {
        *bands = header_band_bounds(info, resolution)
            .ok()
            .flatten()
            .filter(|&bands| {
                sample_bound(sampled_low, 1, |_| Ok(Some(bands))).is_ok_and(|bound| bound.is_some())
            });
    }
    let Ok(Some(low)) = coefficient_bound(info, SubBandType::LowLow, 0) else {
        return levels;
    };
    for (count, slot) in (1..=info.num_decomposition_levels()).zip(&mut levels.bounds) {
        match sample_bound(low, count, |resolution| {
            header_band_bounds(info, resolution)
        }) {
            Ok(Some(bound)) => {
                *slot = bound;
                levels.proven = count;
            }
            _ => break,
        }
    }
    levels
}

/// The header bounds on the HL, LH and HH coefficients of `resolution`, or
/// `None` when one exceeds what `f32` holds exactly.
///
/// # Errors
/// Returns the header's missing-step-size error.
pub(crate) fn header_band_bounds(info: &ComponentInfo, resolution: u8) -> Result<Option<[u64; 3]>> {
    let band = |sub_band_type| coefficient_bound(info, sub_band_type, resolution);
    Ok(
        match (
            band(SubBandType::HighLow)?,
            band(SubBandType::LowHigh)?,
            band(SubBandType::HighHigh)?,
        ) {
            (Some(hl), Some(lh), Some(hh)) => Some([hl, lh, hh]),
            _ => None,
        },
    )
}

/// A bound on the reconstructed samples of `levels` levels of the inverse
/// 5/3 transform, from a bound `low` on the lowest LL band and `bands`
/// giving the HL, LH and HH bounds of each resolution from 1 up, or `None`
/// when a value of the transform may exceed [`F32_EXACT_INTEGER_LIMIT`].
pub(crate) fn sample_bound(
    low: u64,
    levels: u8,
    bands: impl FnMut(u8) -> Result<Option<[u64; 3]>>,
) -> Result<Option<u64>> {
    sample_bound_within(low, levels, bands, F32_EXACT_INTEGER_LIMIT)
}

/// [`sample_bound`] with the values bounded by `limit` instead of
/// [`F32_EXACT_INTEGER_LIMIT`].
pub(crate) fn sample_bound_within(
    mut low: u64,
    levels: u8,
    mut bands: impl FnMut(u8) -> Result<Option<[u64; 3]>>,
    limit: u64,
) -> Result<Option<u64>> {
    let mut largest = low;
    for resolution in 1..=levels {
        if largest > limit {
            return Ok(None);
        }
        let Some([hl, lh, hh]) = bands(resolution)? else {
            return Ok(None);
        };
        // A level runs horizontally then vertically, or the other way
        // round; bound both orders.
        let rows_first = lift(
            lift(low, hl, &mut largest),
            lift(lh, hh, &mut largest),
            &mut largest,
        );
        let columns_first = lift(
            lift(low, lh, &mut largest),
            lift(hl, hh, &mut largest),
            &mut largest,
        );
        low = rows_first.max(columns_first);
    }
    Ok((largest <= limit).then_some(low))
}

/// Whether the inverse RCT (T.800 G.2), `G = Y - floor((Cb + Cr) / 4)`,
/// `R = Cr + G`, `B = Cb + G`, of samples at most `[y, cb, cr]` in magnitude
/// stays within [`F32_EXACT_INTEGER_LIMIT`].
pub(crate) fn rct_fits([y, cb, cr]: [u64; 3]) -> bool {
    let chroma_sum = cb + cr;
    let green = y + chroma_sum / 4 + 1;
    [chroma_sum, green, cr + green, cb + green]
        .into_iter()
        .all(|value| value <= F32_EXACT_INTEGER_LIMIT)
}

/// The bits of one sub-band's decoded coefficient magnitudes after the
/// inverse ROI shift: below `2^max(Mb, s)`, where `Mb = G + exponent - 1`
/// (T.800 E-2) and `s` is the ROI maxshift (H.1).
///
/// # Errors
/// Returns the header's missing-step-size error.
fn coefficient_bits(
    info: &ComponentInfo,
    sub_band_type: SubBandType,
    resolution: u8,
) -> Result<u32> {
    let (exponent, _) = info.exponent_mantissa(sub_band_type, resolution)?;
    Ok(
        (u32::from(info.quantization_info.guard_bits) + u32::from(exponent))
            .saturating_sub(1)
            .max(u32::from(info.roi_shift)),
    )
}

/// [`coefficient_bits`] as a magnitude bound, or `None` beyond
/// [`F32_EXACT_COEFFICIENT_BITS`], which the transform can't take exactly.
fn coefficient_bound(
    info: &ComponentInfo,
    sub_band_type: SubBandType,
    resolution: u8,
) -> Result<Option<u64>> {
    let bits = coefficient_bits(info, sub_band_type, resolution)?;
    Ok((bits <= F32_EXACT_COEFFICIENT_BITS).then(|| (1_u64 << bits) - 1))
}

/// One 1D level of the inverse 5/3 transform (T.800 F.3.8) of low-pass
/// samples at most `low` and high-pass samples at most `high` in magnitude:
/// records in `largest` its largest operand sum or result, and returns its
/// output bound.
///
/// The even samples are `L - floor((H + H' + 2) / 4)`, so at most
/// `L + H / 2 + 2`. The odd samples are `H + floor((E + E') / 2)`; expanded,
/// their weights on the high-pass samples sum to 1 and on the low-pass ones
/// to 1, so they are at most `L + H + 2`. Symmetric extension at the edges
/// repeats samples and keeps those sums.
fn lift(low: u64, high: u64, largest: &mut u64) -> u64 {
    let even = low + high / 2 + 2;
    let output = low + high + 2;
    *largest = (*largest).max(2 * high + 2).max(2 * even).max(output);
    output
}

#[cfg(test)]
mod tests;
