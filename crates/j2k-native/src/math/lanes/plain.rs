// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact rounding in plain arithmetic, for where there is neither an instruction nor the standard
//! library. A function call per lane would keep the compiler from vectorizing the loop around it.

/// From 2^23 on, every `f32` is a whole number.
const ALL_WHOLE: f32 = 8_388_608.0;

/// `x` rounded to a whole number, halves to even.
#[inline(always)]
pub(crate) fn round_ties_even(x: f32) -> f32 {
    let magnitude = x.abs();
    if magnitude < ALL_WHOLE {
        // The sum has no bits left for a fraction, so the addition does the rounding.
        ((magnitude + ALL_WHOLE) - ALL_WHOLE).copysign(x)
    } else {
        x // also infinities and NaN
    }
}

/// Like `f32::floor`.
#[inline(always)]
pub(crate) fn floor(x: f32) -> f32 {
    let nearest = round_ties_even(x);
    if nearest > x {
        nearest - 1.0
    } else {
        nearest
    }
}

/// Like `f32::round`: halves away from zero.
#[cfg(any(test, not(feature = "std")))]
#[inline(always)]
pub(crate) fn round(x: f32) -> f32 {
    let nearest = round_ties_even(x);
    // The difference is exact, and it is a half only if a half went towards zero.
    if x.abs() - nearest.abs() >= 0.5 {
        nearest + 1.0_f32.copysign(x)
    } else {
        nearest
    }
}

/// `a * b + c`, rounded once.
///
/// In `f64` the product is exact and the sum is not. Rounding the sum to `f32` as it is would round
/// twice, which goes wrong next to the middle between two `f32`s. So the sum is first rounded "to
/// odd": cut off towards zero, with the last bit set if anything was lost. That bit keeps the second
/// rounding on the right side, because `f64` has more than two bits to spare (Boldo and Melquiond,
/// "Emulation of a FMA and correctly rounded sums: proved algorithms using rounding to odd", 2008).
#[inline(always)]
pub(crate) fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    let product = f64::from(a) * f64::from(b);
    let c = f64::from(c);
    let sum = product + c;

    // What the addition lost, exactly (Knuth's two-sum). NaN if anything is infinite or NaN, and
    // then both comparisons are false and the sum stays as it is.
    let c_in_sum = sum - product;
    let lost = (product - (sum - c_in_sum)) + (c - c_in_sum);
    let too_low = lost > 0.0;
    let too_high = lost < 0.0;

    let too_far_from_zero = if sum > 0.0 { too_high } else { too_low };
    let cut_off = sum.to_bits() - u64::from(too_far_from_zero);
    let odd = f64::from_bits(cut_off | u64::from(too_low | too_high));
    #[expect(clippy::cast_possible_truncation, reason = "this is the one rounding")]
    let rounded = odd as f32;
    rounded
}
