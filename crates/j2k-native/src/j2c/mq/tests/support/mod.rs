// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared by the tests and the benchmark.

pub(crate) mod designs;
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "generated test data stays in range"
)]
pub(crate) mod reference;

/// Small seeded generator (a 64-bit counter passed through a mixing function),
/// so that every run sees the same data.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..bound`, up to a negligible bias.
    pub(crate) fn below(&mut self, bound: u32) -> u32 {
        (((self.next() >> 32) * u64::from(bound)) >> 32) as u32
    }

    pub(crate) fn chance(&mut self, numerator: u32, denominator: u32) -> bool {
        self.below(denominator) < numerator
    }

    pub(crate) fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }

    /// Bytes in which 0xFF, the values around the marker limit, and small
    /// values after 0xFF are common.
    pub(crate) fn stuffing_heavy_bytes(&mut self, len: usize) -> Vec<u8> {
        const EDGES: [u8; 10] = [0x00, 0x01, 0x7F, 0x80, 0x81, 0x8E, 0x8F, 0x90, 0xFE, 0xFF];
        (0..len)
            .map(|_| match self.below(8) {
                0..=3 => 0xFF,
                4..=6 => EDGES[self.below(10) as usize],
                _ => self.next() as u8,
            })
            .collect()
    }

    /// Like `stuffing_heavy_bytes`, but without markers, so that long inputs
    /// are used to the end.
    pub(crate) fn stuffing_heavy_bytes_without_markers(&mut self, len: usize) -> Vec<u8> {
        let mut out = self.stuffing_heavy_bytes(len);
        for i in 1..out.len() {
            if out[i - 1] == 0xFF && out[i] > 0x8F {
                out[i] = 0x80 | (out[i] & 0x0F);
            }
        }
        out
    }
}
