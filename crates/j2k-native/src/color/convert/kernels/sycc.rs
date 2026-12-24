// SPDX-License-Identifier: MIT OR Apache-2.0

//! From sYCC to RGB.
//!
//! Luminance and the two colour differences are unsigned samples (Rec. ITU-T T.800, Table I.10),
//! so the differences are relative to the middle of their range.

use crate::color::convert::kernels::planes::{largest, real, replace};
use crate::color::convert::kernels::vector::Reals;
use crate::color::convert::Error;
use crate::math::Simd;

/// Converts Y, Cb and Cr to red, green and blue in place.
///
/// `depth` is the bit depth of the image. The result is limited to its range. If a colour is not
/// a number, it becomes the largest value.
///
/// # Errors
///
/// [`Error::BitDepth`] if `depth` is not in 1 to 38, [`Error::LengthMismatch`] if the planes are
/// not equally long. The planes are unchanged then.
#[inline(always)]
pub(crate) fn rgb_from_sycc<S: Simd>(
    simd: S,
    planes: [&mut [f32]; 3],
    depth: u8,
) -> Result<(), Error> {
    let top = Reals::splat(simd, largest(depth, Error::BitDepth)?);
    let half = Reals::splat(simd, real(1 << (depth - 1)));
    let zero = Reals::splat(simd, 0.0);
    let splat = |factor| Reals::splat(simd, factor);
    let (cr_in_red, cr_and_cb_in_green) = (splat(1.402), [splat(-0.714_136), splat(-0.344_136)]);
    let cb_in_blue = splat(1.772);
    replace(
        simd,
        planes,
        #[inline(always)]
        |[y, cb, cr]| {
            let (cb, cr) = (cb.minus(half), cr.minus(half));
            let red = cr.times_plus(cr_in_red, y);
            let green = cr.times_plus(
                cr_and_cb_in_green[0],
                cb.times_plus(cr_and_cb_in_green[1], y),
            );
            let blue = cb.times_plus(cb_in_blue, y);
            [
                red.limited(zero, top),
                green.limited(zero, top),
                blue.limited(zero, top),
            ]
        },
    )
}
