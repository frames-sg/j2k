// SPDX-License-Identifier: MIT OR Apache-2.0

//! One pixel after the other, for the compiler to vectorize.

use crate::color::convert::kernels::bytes::to_byte;
use crate::math::Simd;

/// `out` has `N` bytes for every sample of a plane. The token is only there to give this the
/// form of the other functions.
#[inline(always)]
pub(crate) fn every_pixel<S: Simd, const N: usize>(_: S, planes: [&[f32]; N], out: &mut [u8]) {
    let pixels = out.as_chunks_mut::<N>().0;
    let planes = planes.map(|plane| &plane[..pixels.len()]);
    for (i, pixel) in pixels.iter_mut().enumerate() {
        for (to, plane) in pixel.iter_mut().zip(&planes) {
            *to = to_byte(plane[i]);
        }
    }
}

/// Eight pixels of [`pack_3`](crate::color::convert::pack_3), for a loop that computes them.
#[cfg(all(test, not(feature = "simd")))]
#[inline(always)]
pub(crate) fn pack_3_block<S: Simd>(simd: S, planes: [[f32; 8]; 3], out: &mut [u8; 24]) {
    every_pixel(simd, planes.each_ref().map(|plane| &plane[..]), out);
}
