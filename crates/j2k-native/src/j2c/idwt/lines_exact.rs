// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact arithmetic for the row-streamed IDWT of reversible components whose
//! header bounds don't show the `f32` transforms exact (see
//! `decode::reversible_exact`).
//!
//! The `f32` 5/3 lifting is exact while every value it computes is an
//! integer of magnitude at most 2^24. Before each row of a checked level
//! runs, the largest magnitudes the level has read so far bound everything
//! it has computed, as `reversible_range::sample_bound` bounds a level from
//! its bands. When that bound no longer holds, the level and every finer
//! one switch to integers for the rest of the tile: the rows in their rings
//! are exact integers below 2^24, so they convert in place, and no row is
//! reconstructed again. The coarse levels the header bounds alone prove
//! exact read nothing.
//!
//! An integer level keeps its rows as `i32` in the memory of its `f32` ring.
//! The coefficients a streamed component reads hold at most 24 bits (wider
//! ones take the whole-window integer path), and a level's samples are at
//! most its LL input plus its three bands' bounds plus 6, so 32 levels of
//! them stay below 2^31; the lifting sums run in `i64`.

use super::super::reversible_range::{sample_bound, F32_EXACT_INTEGER_LIMIT};
use super::filter_common::{
    floor_div_i64, periodic_symmetric_extension_left, periodic_symmetric_extension_right,
};
use super::model::CoefficientSource;
use crate::error::DecodingError;
use crate::j2c::rect::IntRect;
use crate::Result;

/// The bound on the samples of a level whose rows have read at most
/// `[ll, hl, lh, hh]` in magnitude, or `None` when a value of its `f32`
/// lifting may pass 2^24.
pub(super) fn level_bound([ll, hl, lh, hh]: [u64; 4]) -> Option<u64> {
    sample_bound(ll, 1, |_| Ok(Some([hl, lh, hh])))
        .ok()
        .flatten()
}

/// Whether a sample of magnitude `largest` is beyond what `f32` holds
/// exactly.
pub(crate) const fn past_f32(largest: u64) -> bool {
    largest > F32_EXACT_INTEGER_LIMIT
}

/// The largest magnitude of `values`, integers `f32` holds exactly and
/// never NaN, whose magnitudes order as their bit patterns do.
pub(crate) fn largest_magnitude(values: &[f32]) -> u64 {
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

/// The largest magnitude of `values`.
pub(crate) fn largest_integer_magnitude(values: &[i32]) -> u64 {
    values
        .iter()
        .map(|value| u64::from(value.unsigned_abs()))
        .max()
        .unwrap_or(0)
}

/// The largest magnitude of the `len` samples of row `band_y` of `source`
/// from band column `band_x0`, which read zero outside its rectangle.
pub(super) fn source_row_magnitude(
    source: CoefficientSource<'_>,
    band_x0: u32,
    len: usize,
    band_y: u32,
) -> u64 {
    let rect = source.rect;
    if band_y < rect.y0 || band_y >= rect.y1 {
        return 0;
    }
    let x0 = band_x0.max(rect.x0);
    let x1 = u32::try_from(u64::from(band_x0) + len as u64)
        .unwrap_or(u32::MAX)
        .min(rect.x1);
    if x0 >= x1 {
        return 0;
    }
    let start = (band_y - rect.y0) as usize * source.stride as usize + (x0 - rect.x0) as usize;
    source
        .coefficients
        .get(start..start + (x1 - x0) as usize)
        .map_or(0, largest_magnitude)
}

/// Turn a level's ring of `f32` samples, integers of at most 2^24, into the
/// same samples as `i32`, in place. Slots no row uses yet hold anything; they
/// convert to something, and are written before they are read.
pub(super) fn convert_ring(ring: &mut [f32]) {
    for sample in bytemuck::cast_slice_mut::<f32, i32>(ring) {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the f32 bits of the slot, read back as the integer they hold"
        )]
        let value = f32::from_bits(*sample as u32) as i32;
        *sample = value;
    }
}

/// The `i32` samples an integer level keeps in its ring row `row`.
pub(super) fn integers(row: &[f32]) -> &[i32] {
    bytemuck::cast_slice(row)
}

/// `integers`, rounded once to `f32` into `out`: exact up to 2^24, where an
/// integer output clamps what lies past it.
pub(super) fn round_into(integers: &[i32], out: &mut [f32]) {
    for (out, &value) in out.iter_mut().zip(integers) {
        #[expect(
            clippy::cast_precision_loss,
            reason = "samples past 2^24 round once; integer outputs clamp them"
        )]
        let value = value as f32;
        *out = value;
    }
}

/// Where an integer level's row reads its low-pass samples: a stored band,
/// or the row of the level below, in `f32` or, once that level runs in
/// integers, `i32`.
#[derive(Clone, Copy)]
pub(super) enum LowSource<'a> {
    Float(CoefficientSource<'a>),
    Integer(CoefficientSource<'a, i32>),
}

impl LowSource<'_> {
    fn get(self, x: u32, y: u32) -> i64 {
        match self {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "reversible coefficients and f32 level samples are integers of at most 24 bits"
            )]
            Self::Float(source) => source.get(x, y) as i64,
            Self::Integer(source) => i64::from(source.get(x, y)),
        }
    }
}

/// Interleave, filter horizontally and, for a level of one row, scale the
/// row `y` of a level with window `window` into `target`, its ring row as
/// `i32`: the integer form of the `f32` row feed, as the whole-window
/// integer IDWT computes it.
pub(super) fn feed_row(
    target: &mut [f32],
    window: IntRect,
    y: u32,
    (low, high): (LowSource<'_>, CoefficientSource<'_>),
) -> Result<()> {
    let target = bytemuck::cast_slice_mut::<f32, i32>(target);
    let band_y = y / 2;
    for (sample, x) in target.iter_mut().zip(window.x0..window.x1) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "reversible coefficients are integers of at most 24 bits"
        )]
        let value = if x.is_multiple_of(2) {
            low.get(x / 2, band_y)
        } else {
            high.get(x / 2, band_y) as i64
        };
        *sample = narrow(value)?;
    }
    filter_row(target, window.x0 as usize)?;
    if window.height() == 1 && !y.is_multiple_of(2) {
        for sample in target.iter_mut() {
            *sample = narrow(floor_div_i64(i64::from(*sample), 2))?;
        }
    }
    Ok(())
}

/// The 1D FILTER 5-3R procedure (F.3.8.1) on one integer row starting at
/// absolute column `x0`.
fn filter_row(row: &mut [i32], x0: usize) -> Result<()> {
    let width = row.len();
    if width == 1 {
        if !x0.is_multiple_of(2) {
            row[0] = narrow(floor_div_i64(i64::from(row[0]), 2))?;
        }
        return Ok(());
    }
    let first_even = x0 % 2;
    // Equation (F-5), then (F-6).
    lift_row_step(row, first_even, |s, left, right| {
        s - ((left + right + 2) >> 2)
    })?;
    lift_row_step(row, 1 - first_even, |s, left, right| {
        s + ((left + right) >> 1)
    })
}

/// One horizontal lifting step on the samples of `row` from index `first`
/// on, every other one, from their mirrored neighbours.
fn lift_row_step(row: &mut [i32], first: usize, step: impl Fn(i64, i64, i64) -> i64) -> Result<()> {
    let width = row.len();
    for index in (first..width).step_by(2) {
        let left = periodic_symmetric_extension_left(index, 1);
        let right = periodic_symmetric_extension_right(index, 1, width);
        row[index] = narrow(step(
            i64::from(row[index]),
            i64::from(row[left]),
            i64::from(row[right]),
        ))?;
    }
    Ok(())
}

/// The vertical 5/3 lifting steps of arrival `arrival` of an integer level
/// of `height` rows from absolute row `y0`, `width` samples wide, whose rows
/// live in `ring` as `i32`, row `n` in slot `n % (ring.len() / width)`: step
/// `k` (1-based) on row `arrival - k` when that row has the step's parity,
/// as the `f32` arrivals run them.
pub(super) fn lift_arrival(
    ring: &mut [f32],
    width: usize,
    (y0, height): (u32, usize),
    arrival: usize,
) -> Result<()> {
    let ring = bytemuck::cast_slice_mut::<f32, i32>(ring);
    let slots = ring.len().checked_div(width).unwrap_or(0);
    if slots < 3 || height < 2 {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    // Equation (F-5) on the rows of even absolute index, then (F-6) on the
    // others.
    let low = (y0 % 2) as usize;
    for (step, parity) in [(1, low), (2, 1 - low)] {
        let Some(row) = arrival.checked_sub(step) else {
            break;
        };
        if row >= height || row % 2 != parity {
            continue;
        }
        let above = periodic_symmetric_extension_left(row, 1) % slots;
        let below = periodic_symmetric_extension_right(row, 1, height) % slots;
        let current = row % slots;
        for column in 0..width {
            let (s, a, b) = (
                i64::from(ring[current * width + column]),
                i64::from(ring[above * width + column]),
                i64::from(ring[below * width + column]),
            );
            let value = if step == 1 {
                s - ((a + b + 2) >> 2)
            } else {
                s + ((a + b) >> 1)
            };
            ring[current * width + column] = narrow(value)?;
        }
    }
    Ok(())
}

/// `value` as the `i32` an integer level stores, which the bound in the
/// module docs shows it fits.
fn narrow(value: i64) -> Result<i32> {
    i32::try_from(value).map_err(|_| {
        DecodingError::UnsupportedFeature("streamed integer IDWT samples past 31 bits").into()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::j2c::idwt::horizontal::filter_horizontal_i64;

    #[test]
    fn integer_rows_filter_like_the_whole_window_integer_idwt() {
        for x0 in 0..4_u32 {
            for width in 1..20_u32 {
                let samples: Vec<i64> = (0..width)
                    .map(|index| i64::from(index * 7_919 % 1_013) - 500)
                    .collect();
                let mut expected = samples.clone();
                filter_horizontal_i64(&mut expected, IntRect::from_xywh(x0, 0, width, 1));
                let mut row: Vec<i32> = samples
                    .iter()
                    .map(|&value| i32::try_from(value).expect("small"))
                    .collect();
                filter_row(&mut row, x0 as usize).expect("filter");
                let row: Vec<i64> = row.into_iter().map(i64::from).collect();
                assert_eq!(row, expected, "x0 {x0} width {width}");
            }
        }
    }

    #[test]
    fn rings_convert_in_place_exactly() {
        let mut ring = [0.0, -1.0, 16_777_216.0, -16_777_215.0, 3.0, 2.5e7];
        convert_ring(&mut ring);
        assert_eq!(
            integers(&ring),
            &[0, -1, 16_777_216, -16_777_215, 3, 25_000_000]
        );
    }

    #[test]
    fn largest_magnitude_takes_every_sample() {
        for len in 0..40 {
            for at in 0..len {
                let mut values = vec![-3.0_f32; len];
                values[at] = -16_777_216.0;
                assert_eq!(largest_magnitude(&values), 16_777_216, "len {len} at {at}");
            }
        }
        assert_eq!(largest_magnitude(&[]), 0);
    }

    #[test]
    fn integer_overflow_is_an_error() {
        assert!(narrow(i64::from(i32::MAX)).is_ok());
        assert!(narrow(i64::from(i32::MAX) + 1).is_err());
    }
}
