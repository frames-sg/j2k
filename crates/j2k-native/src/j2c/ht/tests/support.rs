// SPDX-License-Identifier: MIT OR Apache-2.0

use std::prelude::rust_2021::*;
#[expect(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "a transcription, with the names and the order of the standard"
)]
pub(crate) mod annex_f;
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "random numbers are cut to size, and magnitudes rounded as the crate does it"
)]
pub(crate) mod blocks;
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "a transcription, with the names, the types and the order of the standard"
)]
pub(crate) mod reference;

pub(crate) use crate::j2c::ht::annex_c;

/// xorshift64* with a mixed seed: small, seeded, and good enough for test data.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self((seed ^ 0x5851_F42D_4C95_7F2D).wrapping_mul(0x2545_F491_4F6C_DD1D) | 1)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number below `n`.
    pub(crate) fn below(&mut self, n: u64) -> u64 {
        u64::try_from((u128::from(self.next()) * u128::from(n)) >> 64).unwrap()
    }
}

/// `count` rounds, or that many times `HT_ROUNDS` if this environment variable is set. The seed
/// for the rounds is `seed`, unless `HT_SEED` is set.
pub(crate) fn rounds(count: usize, seed: u64) -> (usize, Rng) {
    let number = |name| std::env::var(name).ok().and_then(|n| n.parse::<u64>().ok());
    let times = usize::try_from(number("HT_ROUNDS").unwrap_or(1)).unwrap();
    (
        count * times,
        Rng::new(number("HT_SEED").map_or(seed, |n| n << 8 | seed)),
    )
}
