// SPDX-License-Identifier: MIT OR Apache-2.0

//! What the test files share: random numbers, awkward samples, and all tokens of this machine.

use std::prelude::rust_2021::*;

/// The nearest `f32`.
#[expect(
    clippy::cast_precision_loss,
    reason = "the formulas are defined with this rounding"
)]
pub(crate) fn real(integer: u64) -> f32 {
    integer as f32
}

/// The generator `SplitMix64`.
pub(crate) struct Random(pub u64);

impl Random {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// An index into something with `n` elements.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % n as u64).unwrap()
    }

    /// A number from 1 to 38, but at least `least`.
    pub(crate) fn precision(&mut self, least: u8) -> u8 {
        least + u8::try_from(self.below(39 - usize::from(least))).unwrap()
    }

    /// A sample for an image with values up to about `top`, and all that can go wrong.
    pub(crate) fn sample(&mut self, top: f32) -> f32 {
        const SPECIAL: [f32; 16] = [
            0.5_f32.next_down(),
            0.5,
            -0.5,
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            // Signaling NaNs, which some instructions treat differently.
            f32::from_bits(0x7F80_0001),
            f32::from_bits(0xFFA0_0000),
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            4_294_967_296.0,
            2_147_483_648.0,
            -2_147_483_648.0,
        ];
        let fraction = real(self.next() >> 44) / real(1 << 20);
        let level = (fraction * top).floor();
        match self.below(16) {
            0..=4 => (fraction * 1.25 - 0.125) * top,
            5 | 6 => level,
            7 | 8 => level + 0.5,
            9 => (level + 0.5).next_down(),
            10 => (level + 0.5).next_up(),
            11 => -level,
            12 => (fraction - 0.5) * 1e12,
            13 => f32::from_bits(u32::try_from(self.next() >> 32).unwrap()),
            _ => SPECIAL[self.below(SPECIAL.len())],
        }
    }

    pub(crate) fn plane(&mut self, len: usize, top: f32) -> Vec<f32> {
        (0..len).map(|_| self.sample(top)).collect()
    }
}

/// Runs code with the best token that this build and machine have.
macro_rules! on_best_level {
    ($simd:ident => $body:expr) => {{
        #[cfg(feature = "simd")]
        {
            fearless_simd::dispatch!(fearless_simd::Level::new(), $simd => $body)
        }
        #[cfg(not(feature = "simd"))]
        {
            let $simd = $crate::math::ScalarSimd;
            $body
        }
    }};
}

/// Runs code with every token that this build and machine have, one after the other.
#[cfg(feature = "simd")]
macro_rules! on_every_level {
    (|$simd:ident| $body:expr) => {
        for level in $crate::color::convert::tests::support::levels() {
            fearless_simd::dispatch!(level, $simd => $body);
        }
    };
}

#[cfg(feature = "simd")]
pub(crate) fn levels() -> Vec<fearless_simd::Level> {
    use fearless_simd::Level;
    let best = Level::new();
    #[cfg(target_arch = "x86_64")]
    let others = [
        best.as_sse2().map(Level::Sse2),
        best.as_sse4_2().map(Level::Sse4_2),
        best.as_avx2().map(Level::Avx2),
    ];
    #[cfg(not(target_arch = "x86_64"))]
    let others: [Option<Level>; 0] = [];
    [best, Level::fallback()]
        .into_iter()
        .chain(others.into_iter().flatten())
        .collect()
}

/// Runs code with the token that builds without vectors have.
#[cfg(not(feature = "simd"))]
macro_rules! on_every_level {
    (|$simd:ident| $body:expr) => {{
        let $simd = crate::math::ScalarSimd;
        $body
    }};
}
pub(crate) use {on_best_level, on_every_level};
