// SPDX-License-Identifier: MIT OR Apache-2.0

//! Vectors of eight lanes and scalar functions with exact rounding, for the inner loops of wavelet,
//! colour and quantization code.
//!
//! With the feature `simd` the vectors are those of `fearless_simd`, and code inside a `dispatch!`
//! uses the best instructions of the CPU. Without it they are arrays, written so that the compiler
//! can vectorize them for the target it builds for. The results are the same.

#[macro_use]
mod vector;

#[expect(
    clippy::inline_always,
    reason = "a function that isn't inlined loses the vector instructions of the `dispatch!` around it"
)]
mod float;
#[expect(
    clippy::inline_always,
    reason = "a function that isn't inlined loses the vector instructions of the `dispatch!` around it"
)]
#[cfg_attr(
    not(feature = "simd"),
    expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "`from_values` takes whole numbers that fit, and `to_f32` is meant to round"
    )
)]
mod int;
#[expect(
    clippy::inline_always,
    reason = "a function that isn't inlined loses the vector instructions of the loop around it"
)]
pub(crate) mod plain;
#[expect(
    clippy::inline_always,
    reason = "a function that isn't inlined loses the vector instructions of the `dispatch!` around it"
)]
mod scalar;
#[cfg(not(feature = "simd"))]
#[expect(
    clippy::inline_always,
    reason = "these run once per lane in the hottest loops"
)]
mod token;

#[cfg(feature = "simd")]
pub(crate) use fearless_simd::{dispatch, Level, Simd};
#[cfg(not(feature = "simd"))]
pub(crate) use token::dispatch;
#[cfg(all(test, not(feature = "simd")))]
pub(crate) use token::ScalarSimd;
#[cfg(not(feature = "simd"))]
pub(crate) use token::{Level, Simd};

pub(crate) use float::{f32x8, simd_lift_mirror, simd_lift_predict, simd_lift_update};
pub(crate) use int::i32x8;
pub(crate) use scalar::{
    floor_f32, floor_half_sum_f32, log2_f32, mul_add, pow2i, round_f32, round_ties_even_then_add,
};
#[cfg(all(test, not(feature = "simd")))]
pub(crate) use scalar::{max_f32, min_f32};

#[cfg(test)]
mod tests;

/// `dispatch!` from another module, with code that is the same with and without `simd`.
#[cfg(test)]
mod dispatch_tests {
    use crate::math::lanes::{dispatch, f32x8, Level, Simd};

    #[inline]
    fn dot<S: Simd>(simd: S, data: &[f32]) -> f32 {
        let mut sum = f32x8::splat(simd, 0.0);
        for chunk in data.as_chunks::<8>().0 {
            let x = f32x8::from_slice(simd, chunk);
            sum = x.mul_add(x, sum);
        }
        let mut lanes = [0.0; 8];
        sum.store(&mut lanes);
        lanes.iter().sum()
    }

    #[test]
    fn dispatch_gives_the_value_of_the_expression() {
        let mut evaluated = 0;
        let mut level = || {
            evaluated += 1;
            Level::new()
        };
        let sum = dispatch!(level(), simd => dot(simd, &[2.0; 32]));
        assert!((sum - 128.0).abs() < f32::EPSILON);
        assert_eq!(dispatch!(level(), _ => 6 * 7), 42);
        assert_eq!(evaluated, 2);
    }

    #[cfg(not(feature = "simd"))]
    #[test]
    fn token_computes_scalars() {
        let sum = dispatch!(Level::new(), simd => simd.mul_add(3.0, 4.0, 0.5) + simd.floor(-0.5));
        assert!((sum - 11.5).abs() < f32::EPSILON);
    }
}
