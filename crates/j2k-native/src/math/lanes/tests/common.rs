// SPDX-License-Identifier: MIT OR Apache-2.0

//! Inputs, comparisons and levels for the tests.

use std::prelude::rust_2021::*;
use std::vec;
/// Every level that this machine offers, and the fallback of `fearless_simd`.
#[cfg(feature = "simd")]
pub(crate) fn levels() -> Vec<crate::math::lanes::Level> {
    use crate::math::lanes::{Level, Simd};

    let best = Level::try_detect().unwrap_or(Level::baseline());
    let mut levels = vec![Level::fallback()];
    #[cfg(target_arch = "aarch64")]
    levels.extend(best.as_neon().map(Simd::level));
    #[cfg(target_arch = "x86_64")]
    {
        levels.extend(best.as_sse2().map(Simd::level));
        levels.extend(best.as_sse4_2().map(Simd::level));
        levels.extend(best.as_avx2().map(Simd::level));
        levels.extend(best.as_avx512().map(Simd::level));
    }
    levels
}

/// Evaluates an expression at each level: `every_level!(simd => check(simd))`.
#[cfg(feature = "simd")]
macro_rules! every_level {
    ($simd:ident => $check:expr) => {
        for level in crate::math::lanes::tests::common::levels() {
            crate::math::lanes::dispatch!(level, $simd => $check);
        }
    };
}
/// Without `simd` there is one level. `dispatch!` is private to the crate, which tests it itself.
#[cfg(not(feature = "simd"))]
macro_rules! every_level {
    ($simd:ident => $check:expr) => {{
        let $simd = crate::math::lanes::Level::new().token();
        $check;
    }};
}
pub(crate) use every_level;

/// Marsaglia's xorshift generator.
pub(crate) struct Random(u64);

impl Random {
    pub(crate) fn new() -> Self {
        Self(0x9e37_79b9_7f4a_7c15)
    }

    pub(crate) fn bits(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    /// Any `f32`, also infinities and NaNs.
    pub(crate) fn any(&mut self) -> f32 {
        f32::from_bits(self.bits())
    }

    /// A number with an exponent from `-range` to `range`.
    pub(crate) fn near_one(&mut self, range: u32) -> f32 {
        let exponent = 127 - range + self.bits() % (2 * range + 1);
        f32::from_bits(self.bits() & 0x807f_ffff | exponent << 23)
    }
}

/// Numbers next to which rounding could go wrong, with both signs.
pub(crate) fn numbers() -> Vec<f32> {
    let mut numbers = vec![0.0, f32::MIN_POSITIVE, f32::MAX, f32::INFINITY];
    numbers.extend([f32::from_bits(1), f32::from_bits(0x007f_ffff)]);
    for whole in 0..5_u8 {
        numbers.extend([f32::from(whole) + 0.5, f32::from(whole) + 1.0]);
    }
    for power in [0.25, 0.5, 1.0, 1024.0, 65536.0] {
        numbers.push(power);
    }
    for exponent in 20..34 {
        let power = 2_f32.powi(exponent);
        numbers.extend([power - 1.5, power - 0.5, power, power + 0.5, power + 1.0]);
    }
    let neighbours = |x: f32| [x.next_down(), x, x.next_up()];
    let mut numbers: Vec<f32> = numbers.into_iter().flat_map(neighbours).collect();
    numbers.retain(|x| !x.is_nan());
    numbers.extend(numbers.clone().iter().map(|x| -x));
    numbers
}

/// Quiet and signalling NaNs, with different payloads.
pub(crate) const NANS: [u32; 6] = [
    0x7fc0_0000,
    0xffc0_0000,
    0x7f80_0001,
    0xff80_0001,
    0x7fff_ffff,
    0xffa5_5aa5,
];

/// Vectors in which each of the `values` appears, next to random ones.
pub(crate) fn vectors(values: &[f32], random: usize) -> Vec<[f32; 8]> {
    let mut rng = Random::new();
    let mut lanes = values.to_vec();
    lanes.resize_with(values.len().next_multiple_of(8) + 8 * random, || rng.any());
    lanes.as_chunks().0.to_vec()
}

/// The same bits, or two NaNs.
pub(crate) fn same(actual: f32, expected: f32) -> bool {
    actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan()
}

#[track_caller]
pub(crate) fn assert_same(actual: [f32; 8], expected: [f32; 8]) {
    let all = actual.iter().zip(&expected).all(|(a, e)| same(*a, *e));
    assert!(all, "{actual:?} instead of {expected:?}");
}

#[track_caller]
pub(crate) fn assert_bits(actual: [f32; 8], expected: [f32; 8]) {
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
}

/// Whether the function panics.
pub(crate) fn panics<T>(function: impl FnOnce() -> T) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(function)).is_err()
}

/// `a`, `b` and `c` for which rounding `a * b + c` twice gives another result than rounding once.
pub(crate) fn hard_sums() -> Vec<[f32; 3]> {
    let mut sums = Vec::new();
    for bits in 1..200_u16 {
        let step = f32::from(bits) * f32::EPSILON;
        for c in [1.0, 1.0 + f32::EPSILON, 1.5, 2.0 - f32::EPSILON] {
            for scale in [-149, -140, -127, -126, -125, -30, 0, 60, 100] {
                // The product is just beside half of the last place of `c`.
                let (scale, half_place) = (2_f32.powi(scale), 2_f32.powi(-24));
                for (a, b) in [(1.0 + step, 1.0 - step), (1.0 + step, 1.0), (1.0, 1.0)] {
                    sums.push([a * half_place, b * scale, c * scale]);
                    sums.push([-a * half_place, b * scale, c * scale]);
                    sums.push([-a, b * scale, c * scale]);
                    sums.push([a * half_place, b * scale, -c * scale]);
                }
            }
        }
    }
    sums
}
