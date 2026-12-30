// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reversible 5/3 coefficients coded without quantization are integers, and
//! the `f32` lifting and RCT of [`super::pack_last_level`] compute them
//! exactly, so integer arithmetic gives the same samples wherever it doesn't
//! overflow. With every coefficient of the level's four bands within
//! [`INPUT_LIMIT`], every operand sum and result of the level's lifting and
//! of the RCT, level shift included, fits `i16` (see the tests), and a
//! 128-bit vector holds eight samples instead of four. The bands are checked
//! as they are read; a level with a larger coefficient is left to the `f32`
//! path, which writes every output byte again.

use alloc::vec::Vec;

use super::super::{three_rows, Level2d};
use crate::math::{dispatch, Level, Simd};
use crate::{try_resize_decode_elements, Result};

/// The largest coefficient magnitude, in each of the level's four bands, for
/// which every value of the level's lifting and of the inverse RCT fits
/// `i16`.
pub(super) const INPUT_LIMIT: i16 = 2047;

pub(super) const ADDEND_LIMIT: u16 = 4096;

/// Rows each component's ring holds: a row pair's vertical steps read the
/// row above it, and the pair is packed before the next one arrives.
const RING_ROWS: usize = 4;

/// Returns `false` when a coefficient exceeds [`INPUT_LIMIT`], the origin is
/// odd, either dimension is one or a shift exceeds [`ADDEND_LIMIT`]. The
/// caller must then rewrite all of `output`.
pub(super) fn pack_narrow(
    levels: &[Level2d<'_>; 3],
    addends: [i16; 3],
    output: &mut [u8],
) -> Result<bool> {
    pack_narrow_at_level(levels, addends, output, Level::new())
}

fn pack_narrow_at_level(
    levels: &[Level2d<'_>; 3],
    addends: [i16; 3],
    output: &mut [u8],
    simd_level: Level,
) -> Result<bool> {
    let (width, height) = (levels[0].width, levels[0].height);
    let takes = levels.iter().all(|level| {
        level.x0.is_multiple_of(2)
            && level.y0.is_multiple_of(2)
            && (level.width, level.height) == (width, height)
    }) && width >= 2
        && height >= 2
        && addends
            .iter()
            .all(|addend| addend.unsigned_abs() <= ADDEND_LIMIT)
        && width
            .checked_mul(height)
            .and_then(|samples| samples.checked_mul(3))
            == Some(output.len());
    if !takes {
        return Ok(false);
    }
    // Three rings, then the low- and high-pass halves of a row with a ghost
    // sample on either side.
    let mut scratch = Vec::new();
    try_resize_decode_elements(&mut scratch, 3 * RING_ROWS * width + width + 4, 0_i16)?;
    Ok(dispatch!(simd_level, simd => pack_narrow_at(
        simd, levels, addends, output, &mut scratch,
    )))
}

struct Extremes {
    min: i16,
    max: i16,
}

#[expect(
    clippy::inline_always,
    reason = "the row loops are vectorized inside each SIMD dispatch target"
)]
#[inline(always)]
fn pack_narrow_at<S: Simd>(
    simd: S,
    levels: &[Level2d<'_>; 3],
    addends: [i16; 3],
    output: &mut [u8],
    scratch: &mut [i16],
) -> bool {
    let _ = simd;
    let (width, height) = (levels[0].width, levels[0].height);
    let (rings, halves) = scratch.split_at_mut(3 * RING_ROWS * width);
    let (low, high) = halves.split_at_mut(width.div_ceil(2) + 2);
    let (first, rest) = rings.split_at_mut(RING_ROWS * width);
    let (second, third) = rest.split_at_mut(RING_ROWS * width);
    let mut rings = [first, second, third];
    let mut extremes = Extremes { min: 0, max: 0 };
    for row in 0..height {
        for (level, ring) in levels.iter().zip(rings.iter_mut()) {
            let slot = &mut ring[row % RING_ROWS * width..][..width];
            if !synthesize_row(level, row, slot, low, high, &mut extremes) {
                return false;
            }
        }
        // An odd row completes the even row above it, which in turn
        // completes the odd row before that.
        if row % 2 == 1 {
            let even = row - 1;
            for ring in &mut rings {
                update_row(ring, width, height, even);
            }
            if even >= 2 {
                pack_predicted_row(&rings, width, height, even - 1, addends, output);
            }
            pack_row(&rings, width, even, addends, output);
        }
    }
    if height % 2 == 1 {
        let even = height - 1;
        for ring in &mut rings {
            update_row(ring, width, height, even);
        }
        pack_predicted_row(&rings, width, height, even - 1, addends, output);
        pack_row(&rings, width, even, addends, output);
    } else {
        pack_predicted_row(&rings, width, height, height - 1, addends, output);
    }
    -INPUT_LIMIT <= extremes.min && extremes.max <= INPUT_LIMIT
}

/// T.800 F.3.8 for an even origin.
#[expect(
    clippy::inline_always,
    reason = "the row loops are vectorized inside each SIMD dispatch target"
)]
#[inline(always)]
fn synthesize_row(
    level: &Level2d<'_>,
    row: usize,
    out: &mut [i16],
    low: &mut [i16],
    high: &mut [i16],
    extremes: &mut Extremes,
) -> bool {
    let source = if row % 2 == level.even.start_row % 2 {
        level.even.row(row)
    } else {
        level.odd.row(row)
    };
    // Lifting maps an all-zero row to zeros.
    let Some((low_source, high_source)) = source else {
        out.fill(0);
        return true;
    };
    let (low_len, high_len) = (level.width.div_ceil(2), level.width / 2);
    let (Some(low_source), Some(high_source), Some(low), Some(high)) = (
        low_source.get(..low_len),
        high_source.get(..high_len),
        low.get_mut(..low_len + 2),
        high.get_mut(..high_len + 2),
    ) else {
        return false;
    };
    convert(low_source, &mut low[1..=low_len], extremes);
    convert(high_source, &mut high[1..=high_len], extremes);
    // The high-pass sample before the first low-pass one, and after the
    // last of an odd row, mirror their neighbors.
    high[0] = high[1];
    high[high_len + 1] = high[high_len];
    for ((sample, &left), &right) in low[1..=low_len]
        .iter_mut()
        .zip(&high[..low_len])
        .zip(&high[1..=low_len])
    {
        *sample = update(*sample, left, right);
    }
    low[low_len + 1] = low[low_len];
    for ((sample, &left), &right) in high[1..=high_len]
        .iter_mut()
        .zip(&low[1..=high_len])
        .zip(&low[2..=high_len + 1])
    {
        *sample = predict(*sample, left, right);
    }
    let (pairs, last) = out.as_chunks_mut::<2>();
    for (pair, (&low, &high)) in pairs.iter_mut().zip(low[1..].iter().zip(&high[1..])) {
        *pair = [low, high];
    }
    if let Some(last) = last.first_mut() {
        *last = low[low_len];
    }
    true
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::inline_always,
    reason = "the cast saturates, and a saturated sample is past the limit; vectorized inside each SIMD dispatch target"
)]
#[inline(always)]
fn convert(source: &[f32], target: &mut [i16], extremes: &mut Extremes) {
    let (mut min, mut max) = (extremes.min, extremes.max);
    for (target, &source) in target.iter_mut().zip(source) {
        let sample = source as i16;
        *target = sample;
        min = min.min(sample);
        max = max.max(sample);
    }
    *extremes = Extremes { min, max };
}

/// Equation (F-5): a low-pass sample from its two high-pass neighbors,
/// `floor((left + right + 2) / 4)` off it.
#[expect(clippy::inline_always, reason = "per-sample lifting step")]
#[inline(always)]
fn update(sample: i16, left: i16, right: i16) -> i16 {
    sample.wrapping_sub(left.wrapping_add(right).wrapping_add(2) >> 2)
}

/// Equation (F-6): a high-pass sample from its two low-pass neighbors,
/// `floor((left + right) / 2)` onto it.
#[expect(clippy::inline_always, reason = "per-sample lifting step")]
#[inline(always)]
fn predict(sample: i16, left: i16, right: i16) -> i16 {
    sample.wrapping_add(left.wrapping_add(right) >> 1)
}

#[expect(
    clippy::inline_always,
    reason = "the row loop is vectorized inside each SIMD dispatch target"
)]
#[inline(always)]
fn update_row(ring: &mut [i16], width: usize, height: usize, row: usize) {
    let above = if row == 0 { 1 } else { row - 1 };
    let below = if row + 1 < height { row + 1 } else { row - 1 };
    let (current, above, below) = three_rows(
        ring,
        width,
        row % RING_ROWS,
        above % RING_ROWS,
        below % RING_ROWS,
    );
    for ((sample, &above), &below) in current.iter_mut().zip(above).zip(below) {
        *sample = update(*sample, above, below);
    }
}

/// Inverse RCT (T.800 G.2), level shift and RGB8 pack.
macro_rules! pack_pixel {
    ($luma:expr, $cb:expr, $cr:expr, $red_shift:expr, $green_shift:expr, $blue_shift:expr) => {{
        let green = $luma.wrapping_sub($cb.wrapping_add($cr) >> 2);
        [
            saturate_u8($cr.wrapping_add(green).wrapping_add($red_shift)),
            saturate_u8(green.wrapping_add($green_shift)),
            saturate_u8($cb.wrapping_add(green).wrapping_add($blue_shift)),
        ]
    }};
}

#[expect(
    clippy::inline_always,
    reason = "the row loop is vectorized inside each SIMD dispatch target"
)]
#[inline(always)]
fn pack_row(
    rings: &[&mut [i16]; 3],
    width: usize,
    row: usize,
    [red_shift, green_shift, blue_shift]: [i16; 3],
    output: &mut [u8],
) {
    let start = row % RING_ROWS * width;
    let [luma, cb, cr] = rings.each_ref().map(|ring| &ring[start..][..width]);
    let pixels = output[3 * width * row..][..3 * width]
        .as_chunks_mut::<3>()
        .0;
    for (pixel, ((&luma, &cb), &cr)) in pixels.iter_mut().zip(luma.iter().zip(cb).zip(cr)) {
        *pixel = pack_pixel!(luma, cb, cr, red_shift, green_shift, blue_shift);
    }
}

#[expect(
    clippy::inline_always,
    reason = "the row loop is vectorized inside each SIMD dispatch target"
)]
#[inline(always)]
fn pack_predicted_row(
    rings: &[&mut [i16]; 3],
    width: usize,
    height: usize,
    row: usize,
    [red_shift, green_shift, blue_shift]: [i16; 3],
    output: &mut [u8],
) {
    let above = row - 1;
    let below = if row + 1 < height { row + 1 } else { row - 1 };
    let samples = rings.each_ref().map(|ring| {
        let current = &ring[row % RING_ROWS * width..][..width];
        let above = &ring[above % RING_ROWS * width..][..width];
        let below = &ring[below % RING_ROWS * width..][..width];
        (current, above, below)
    });
    let [luma, cb, cr] = samples.map(|(row, above, below)| {
        row.iter()
            .zip(above)
            .zip(below)
            .map(|((&sample, &above), &below)| predict(sample, above, below))
    });
    let pixels = output[3 * width * row..][..3 * width]
        .as_chunks_mut::<3>()
        .0;
    for (pixel, ((luma, cb), cr)) in pixels.iter_mut().zip(luma.zip(cb).zip(cr)) {
        *pixel = pack_pixel!(luma, cb, cr, red_shift, green_shift, blue_shift);
    }
}

#[expect(
    clippy::cast_sign_loss,
    clippy::inline_always,
    reason = "the clamped sample is not negative; per-sample pack"
)]
#[inline(always)]
fn saturate_u8(sample: i16) -> u8 {
    sample.clamp(0, 255) as u8
}

#[cfg(test)]
mod tests;
