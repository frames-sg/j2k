// SPDX-License-Identifier: MIT OR Apache-2.0

//! Eight pixels after the other for x86, one after the other elsewhere.

use super::{merged, pixels::every_pixel};
use crate::color::convert::kernels::bytes::{FIXED_POINT, X86};
use fearless_simd::{f32x8, prelude::*, u16x8, u32x8, Simd};

/// Sixteen pixels after the other, because the shortest vector has room for sixteen bytes.
#[inline(always)]
pub(crate) fn one<S: Simd>(simd: S, [plane]: [&[f32]; 1], out: &mut [u8]) {
    if !X86 {
        return every_pixel(simd, [plane], out);
    }
    let (blocks, rest) = plane.as_chunks::<16>();
    let (to_blocks, to_rest) = out.as_chunks_mut::<16>();
    for (samples, to) in blocks.iter().zip(to_blocks) {
        let (first, second) = samples.split_at(8);
        let bytes = merged::pair(
            f32x8::from_slice(simd, first),
            f32x8::from_slice(simd, second),
        );
        bytes.store_slice(to);
    }
    every_block(
        simd,
        [rest],
        to_rest,
        #[inline(always)]
        |[x], to: &mut [u8; 8]| to.copy_from_slice(&merged::pair(x, x).as_slice()[..8]),
    );
}

#[inline(always)]
pub(crate) fn two<S: Simd>(simd: S, planes: [&[f32]; 2], out: &mut [u8]) {
    if X86 {
        every_block(
            simd,
            planes,
            out,
            #[inline(always)]
            |planes, out| merged::two(planes, out),
        );
    } else {
        every_pixel(simd, planes, out);
    }
}

#[inline(always)]
pub(crate) fn three<S: Simd>(simd: S, planes: [&[f32]; 3], out: &mut [u8]) {
    if X86 {
        every_block(
            simd,
            planes,
            out,
            #[inline(always)]
            |planes, out| merged::three(simd, planes, out),
        );
    } else {
        every_pixel(simd, planes, out);
    }
}

#[inline(always)]
pub(crate) fn four<S: Simd>(simd: S, planes: [&[f32]; 4], out: &mut [u8]) {
    if X86 {
        every_block(
            simd,
            planes,
            out,
            #[inline(always)]
            |planes, out| merged::four(planes, out),
        );
    } else {
        every_pixel(simd, planes, out);
    }
}

/// Eight pixels of [`pack_3`](crate::color::convert::pack_3), for a loop that computes them.
#[cfg_attr(
    not(any(test, target_arch = "aarch64", target_arch = "x86_64")),
    expect(dead_code, reason = "only these targets have such a loop")
)]
#[inline(always)]
pub(crate) fn pack_3_block<S: Simd>(simd: S, planes: [f32x8<S>; 3], out: &mut [u8; 24]) {
    if X86 {
        return merged::three(simd, planes, out);
    }
    let [r, g, b] = planes;
    let (r, g, b) = (words(r), words(g), words(b));
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(neon) = simd.level().as_neon() {
        return super::neon::interleave(neon, [r, g, b], out);
    }
    let red_green = (r >> 8).relaxed_narrow(g >> 8).to_array();
    let blue = (b >> 8).relaxed_narrow(b >> 8).to_array();
    for (i, pixel) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        *pixel = [red_green[i], red_green[8 + i], blue[i]];
    }
}

/// `to_byte` before the last shift: the upper bytes of the numbers are the results.
#[inline(always)]
fn words<S: Simd>(x: f32x8<S>) -> u16x8<S> {
    let (first, second) = ((x * FIXED_POINT).to_int_precise::<u32x8<S>>() >> 16).split();
    first.relaxed_narrow(second).saturating_add(0x80)
}

/// `block` converts eight pixels to `M` = 8 `N` bytes. `out` has `N` bytes for every sample of a
/// plane.
///
/// If some pixels are left, the last eight are converted, some of them for the second time.
///
/// `block` has to be a closure that is always inlined. The compiler calls a plain function through
/// a small function of its own, which has not got the instructions of the token.
#[cfg_attr(not(debug_assertions), inline(always))]
fn every_block<S: Simd, const N: usize, const M: usize>(
    simd: S,
    planes: [&[f32]; N],
    out: &mut [u8],
    block: impl Fn([f32x8<S>; N], &mut [u8; M]),
) {
    const { assert!(M == 8 * N) };
    let len = planes[0].len();
    let count = len / 8;
    let full = planes.map(|plane| &plane.as_chunks::<8>().0[..count]);
    for (i, to) in (0..count).zip(out.as_chunks_mut::<M>().0) {
        block(load(simd, |plane| &full[plane][i]), to);
    }
    if len.is_multiple_of(8) {
        return;
    }
    if let Some(to) = out.last_chunk_mut::<M>() {
        block(load(simd, |plane| &planes[plane][len - 8..]), to);
    } else {
        // Too few pixels for a block. A loop over them would get large and slow on x86.
        let mut samples = [[0.0; 8]; N];
        for (samples, plane) in samples.iter_mut().zip(planes) {
            samples[..len].copy_from_slice(plane);
        }
        let mut bytes = [0; M];
        block(load(simd, |plane| &samples[plane]), &mut bytes);
        out.copy_from_slice(&bytes[..N * len]);
    }
}

/// One vector of every plane. `samples` returns the eight samples of a plane.
///
/// `array::map` would be shorter, but the compiler does not always inline it, and then it is
/// compiled without the instructions of the token.
#[inline(always)]
fn load<'a, S: Simd, const N: usize>(
    simd: S,
    samples: impl Fn(usize) -> &'a [f32],
) -> [f32x8<S>; N] {
    let mut vectors = [f32x8::splat(simd, 0.0); N];
    for (plane, vector) in vectors.iter_mut().enumerate() {
        *vector = f32x8::from_slice(simd, samples(plane));
    }
    vectors
}
