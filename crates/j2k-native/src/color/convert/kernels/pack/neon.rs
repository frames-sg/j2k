// SPDX-License-Identifier: MIT OR Apache-2.0

//! The one step for 64-bit ARM that is not left to the compiler.

use core::arch::aarch64::{uint8x16_t, uint8x16x2_t, vqtbl2q_u8};
use fearless_simd::{prelude::*, u16x8, u8x16, Neon, Simd};

fearless_simd::kernel!(
    /// The bytes of `first` and `second` at the places in `index`. Version 1.0 of `fearless_simd`
    /// has no function for this.
    #[inline(always)]
    fn look_up(neon: Neon, first: uint8x16_t, second: uint8x16_t, index: uint8x16_t) -> uint8x16_t {
        vqtbl2q_u8(uint8x16x2_t(first, second), index)
    }
);

/// Interleaves the upper bytes of the numbers.
///
/// Left to itself, the compiler needs three or four shuffles for the last step instead of two. It
/// also does if the upper bytes are taken with shifts and not like this.
#[inline(always)]
pub(crate) fn interleave<S: Simd>(neon: Neon, [r, g, b]: [u16x8<S>; 3], out: &mut [u8; 24]) {
    let red_green = r.bitcast::<u8x16<S>>().unzip_high(g.bitcast::<u8x16<S>>());
    let first = u8x16::load_array(neon, red_green.to_array()).into();
    let second = u8x16::load_array(neon, b.bitcast::<u8x16<S>>().to_array()).into();
    // Where byte `i` of the output is in the two vectors.
    let index = |i: usize| {
        let pixel = i / 3;
        [pixel, 8 + pixel, 16 + 2 * pixel + 1][i % 3].to_le_bytes()[0]
    };
    let start = u8x16::from_fn(neon, index);
    let end = u8x16::from_fn(neon, |i| index(16 + i % 8));
    let (to_start, to_end) = out.split_at_mut(16);
    u8x16::simd_from(neon, look_up(neon, first, second, start.into())).store_slice(to_start);
    let end = u8x16::simd_from(neon, look_up(neon, first, second, end.into()));
    to_end.copy_from_slice(&end.as_slice()[..8]);
}
