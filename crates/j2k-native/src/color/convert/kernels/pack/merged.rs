// SPDX-License-Identifier: MIT OR Apache-2.0

//! Blocks of eight pixels for x86.
//!
//! Limits are cheap there before the conversion and expensive after it. The bytes of a pixel are
//! merged in a 32-bit number with shifts, which compete less for execution units than shuffles.
//!
//! With debug assertions these functions are not inlined. Their many temporary vectors would add
//! up to more than the stack of a thread.

use crate::color::convert::kernels::bytes::BELOW_HALF;
use fearless_simd::{f32x8, i32x8, prelude::*, u32x8, u8x16, u8x32, Simd};

/// The bytes of `x`, then those of `y`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn pair<S: Simd>(x: f32x8<S>, y: f32x8<S>) -> u8x16<S> {
    let ((x0, x1), (y0, y1)) = (levels(x).split(), levels(y).split());
    x0.relaxed_narrow(x1).relaxed_narrow(y0.relaxed_narrow(y1))
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn two<S: Simd>([x, y]: [f32x8<S>; 2], out: &mut [u8; 16]) {
    let (first, second) = (levels(x) | levels(y) << 8).split();
    first
        .relaxed_narrow(second)
        .bitcast::<u8x16<S>>()
        .store_slice(out);
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn three<S: Simd>(simd: S, [r, g, b]: [f32x8<S>; 3], out: &mut [u8; 24]) {
    // In each half, the twelve bytes that are used: in the first half they end at the end, in the
    // second half they start at the start. That makes the halves neighbours.
    let order = u8x32::from_fn(simd, |i| {
        let byte = if i < 16 {
            i.saturating_sub(4)
        } else {
            (i - 16).min(11)
        };
        (byte / 3 * 4 + byte % 3).to_le_bytes()[0]
    });
    let pixels: u8x32<S> = (levels(r) | levels(g) << 8 | levels(b) << 16).bitcast();
    let (first, second) = pixels.swizzle_dyn_within_blocks(order).split();
    let (to_start, to_end) = out.split_at_mut(16);
    first.slide::<4>(second).store_slice(to_start);
    to_end.copy_from_slice(&second.slide::<4>(second).as_slice()[..8]);
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn four<S: Simd>([r, g, b, a]: [f32x8<S>; 4], out: &mut [u8; 32]) {
    let pixels = levels(r) | levels(g) << 8 | levels(b) << 16 | levels(a) << 24;
    pixels.bitcast::<u8x32<S>>().store_slice(out);
}

/// The results as numbers from 0 to 255.
#[inline(always)]
fn levels<S: Simd>(x: f32x8<S>) -> u32x8<S> {
    // `max_precise` would need fewer words, but it checks whether the zero is NaN. No NaN is
    // greater than 0, so the mask removes all of them. It goes through an array because a
    // selection would look at the sign of every lane again.
    let sum = x + BELOW_HALF;
    let mut positive = [0; 8];
    sum.simd_gt(0.0).store_slice(&mut positive);
    let positive = i32x8::load_array(sum.token(), positive);
    let limited: f32x8<S> = (sum.bitcast::<i32x8<S>>() & positive).bitcast();
    limited.min(255.0).to_int::<i32x8<S>>().bitcast()
}
