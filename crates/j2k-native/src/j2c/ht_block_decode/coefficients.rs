// SPDX-License-Identifier: MIT OR Apache-2.0

//! From the words of a decoded code-block to samples. A word has the sign in
//! bit 31 and the magnitude below, with the first bit-plane in bit 30.

use crate::math::pow2i;
use crate::roi::{apply_roi_maxshift_inverse_f32, apply_roi_maxshift_inverse_i32};

const SIGN: u32 = 1 << 31;
const MAGNITUDE: u32 = !SIGN;

/// How far the lowest of `bitplanes` bit-planes is from bit 0. The bits below
/// it are a fraction.
fn fraction_bits(bitplanes: u8) -> u32 {
    31_u32.saturating_sub(bitplanes.into())
}

/// The sample without its fraction.
#[expect(clippy::cast_possible_wrap, reason = "a magnitude has at most 31 bits")]
pub(crate) fn coefficient_to_i32(word: u32, bitplanes: u8) -> i32 {
    let magnitude = ((word & MAGNITUDE) >> fraction_bits(bitplanes)) as i32;
    if word & SIGN == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// The sample with its fraction. `unit` is the value of bit 0.
#[expect(
    clippy::cast_precision_loss,
    reason = "samples of irreversible transforms are f32"
)]
fn coefficient_to_f32(word: u32, unit: f32) -> f32 {
    // Setting the sign bit of a number that is not negative negates it.
    f32::from_bits(((word & MAGNITUDE) as f32 * unit).to_bits() | (word & SIGN))
}

/// Turn a row of words into samples: undo the ROI shift, if there is one, and
/// multiply by `step`. With `irreversible_midpoint` the fraction counts.
#[expect(clippy::cast_precision_loss, reason = "samples are handed on as f32")]
pub(crate) fn store_coefficient_row(
    coefficients: &[u32],
    output: &mut [f32],
    bitplanes: u8,
    roi_shift: u8,
    irreversible_midpoint: bool,
    step: f32,
) {
    let unit = pow2i(i32::from(bitplanes) - 31);
    let row = output.iter_mut().zip(coefficients.iter().copied());
    match (irreversible_midpoint, roi_shift) {
        (true, 0) => row.for_each(|(sample, word)| *sample = coefficient_to_f32(word, unit) * step),
        (true, shift) => row.for_each(|(sample, word)| {
            let value = coefficient_to_f32(word, unit);
            *sample = apply_roi_maxshift_inverse_f32(value, shift) * step;
        }),
        (false, 0) => {
            row.for_each(|(sample, word)| {
                *sample = coefficient_to_i32(word, bitplanes) as f32 * step;
            });
        }
        (false, shift) => row.for_each(|(sample, word)| {
            let value = coefficient_to_i32(word, bitplanes);
            *sample = apply_roi_maxshift_inverse_i32(value, shift) as f32 * step;
        }),
    }
}
