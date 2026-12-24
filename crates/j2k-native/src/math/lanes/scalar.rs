// SPDX-License-Identifier: MIT OR Apache-2.0

//! Scalar functions that give the same bits on every CPU and with every set of features.

use crate::math::lanes::plain;

/// The method of the standard library, or the other expression in a build without it.
#[cfg(feature = "std")]
macro_rules! std_or {
    ($method:expr, $other:expr) => {
        $method
    };
}
#[cfg(not(feature = "std"))]
macro_rules! std_or {
    ($method:expr, $other:expr) => {
        $other
    };
}

/// `a * b + c`, rounded once.
#[inline(always)]
#[must_use]
pub(crate) fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    // The method is worth it only if it can become an instruction. On x86 a `dispatch!` can make it
    // one even if the target of the build has none.
    #[cfg(feature = "std")]
    if cfg!(any(
        target_arch = "aarch64",
        target_feature = "fma",
        all(
            feature = "simd",
            any(target_arch = "x86", target_arch = "x86_64")
        )
    )) {
        return a.mul_add(b, c);
    }
    plain::mul_add(a, b, c)
}

/// The largest whole number that isn't greater than `x`, like `f32::floor`.
#[inline(always)]
#[must_use]
pub(crate) fn floor_f32(x: f32) -> f32 {
    std_or!(x.floor(), plain::floor(x))
}

/// `x` rounded to a whole number, halves away from zero, like `f32::round`.
#[inline(always)]
#[must_use]
pub(crate) fn round_f32(x: f32) -> f32 {
    std_or!(x.round(), plain::round(x))
}

/// `x` rounded to a whole number, halves to even, plus `addend`.
#[inline(always)]
#[must_use]
pub(crate) fn round_ties_even_then_add(x: f32, addend: f32) -> f32 {
    std_or!(x.round_ties_even(), plain::round_ties_even(x)) + addend
}

/// The floor of half of `a + b`, where the sum is rounded to an `f32`.
///
/// The half is exact too, except for a sum of -2^-149, for which the result is -0 instead of -1.
#[expect(
    clippy::manual_midpoint,
    reason = "the sum is meant to be an `f32`, and `f32::midpoint` takes a wider one"
)]
#[inline(always)]
#[must_use]
pub(crate) fn floor_half_sum_f32(a: f32, b: f32) -> f32 {
    floor_f32((a + b) * 0.5)
}

/// The logarithm to base 2, like `f32::log2`. Without `std` the last bit may differ.
#[inline(always)]
#[must_use]
pub(crate) fn log2_f32(x: f32) -> f32 {
    std_or!(x.log2(), libm::log2f(x))
}

/// 2^`n`, exactly: 0 if that is too small for an `f32`, and infinity if it is too large.
#[inline(always)]
#[must_use]
pub(crate) fn pow2i(n: i32) -> f32 {
    f32::from_bits(match n {
        ..-149 => 0,
        -149..-126 => 1 << (n + 149), // subnormal: a single bit of the fraction
        -126..=127 => (n + 127).cast_unsigned() << 23, // only the exponent
        128.. => f32::INFINITY.to_bits(),
    })
}

/// The smaller number, or `b` if they are equal.
#[cfg(all(test, not(feature = "simd")))]
#[inline(always)]
#[must_use]
pub(crate) fn min_f32(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

/// The larger number, or `b` if they are equal.
#[cfg(all(test, not(feature = "simd")))]
#[inline(always)]
#[must_use]
pub(crate) fn max_f32(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}
