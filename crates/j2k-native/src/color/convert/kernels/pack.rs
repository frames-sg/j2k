// SPDX-License-Identifier: MIT OR Apache-2.0

//! Interleaved bytes from whole planes of 8 bits.
//!
//! The compiler makes good vector code out of a loop over the pixels, except for x86. There, and
//! only with the `simd` feature, blocks of eight pixels are converted at a time.

#[cfg(feature = "simd")]
mod blocks;
#[cfg(feature = "simd")]
mod merged;
#[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
mod neon;
mod pixels;

#[cfg(feature = "simd")]
use blocks as kernels;
#[cfg(not(feature = "simd"))]
mod kernels {
    #[cfg(test)]
    pub(crate) use super::pixels::pack_3_block;
    pub(crate) use super::pixels::{
        every_pixel as one, every_pixel as two, every_pixel as three, every_pixel as four,
    };
}

use crate::color::convert::Error;
use crate::math::Simd;
#[cfg(any(
    test,
    all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))
))]
pub(crate) use kernels::pack_3_block;

/// Rounds a plane of 8 bits to bytes.
///
/// Halves are rounded away from zero, the result is limited to 0 to 255, and NaN becomes 0.
/// Bytes of `out` beyond the needed ones are left as they are.
///
/// # Errors
///
/// [`Error::OutputTooShort`]. Nothing is written then.
#[inline(always)]
pub(crate) fn pack_1<S: Simd>(simd: S, plane: &[f32], out: &mut [u8]) -> Result<(), Error> {
    let out = needed([plane], out)?;
    kernels::one(simd, [plane], out);
    Ok(())
}

/// Like [`pack_1`] for two planes, whose bytes alternate.
///
/// # Errors
///
/// [`Error::LengthMismatch`] if the planes are not equally long, [`Error::OutputTooShort`].
/// Nothing is written then.
#[inline(always)]
pub(crate) fn pack_2<S: Simd>(simd: S, planes: [&[f32]; 2], out: &mut [u8]) -> Result<(), Error> {
    let out = needed(planes, out)?;
    kernels::two(simd, planes, out);
    Ok(())
}

/// Like [`pack_2`] for three planes.
///
/// # Errors
///
/// Those of [`pack_2`].
#[inline(always)]
pub(crate) fn pack_3<S: Simd>(simd: S, planes: [&[f32]; 3], out: &mut [u8]) -> Result<(), Error> {
    let out = needed(planes, out)?;
    kernels::three(simd, planes, out);
    Ok(())
}

/// Like [`pack_2`] for four planes.
///
/// # Errors
///
/// Those of [`pack_2`].
#[inline(always)]
pub(crate) fn pack_4<S: Simd>(simd: S, planes: [&[f32]; 4], out: &mut [u8]) -> Result<(), Error> {
    let out = needed(planes, out)?;
    kernels::four(simd, planes, out);
    Ok(())
}

/// The part of the output that will be written.
#[inline(always)]
fn needed<'a, const N: usize>(
    planes: [&[f32]; N],
    out: &'a mut [u8],
) -> Result<&'a mut [u8], Error> {
    let len = planes[0].len();
    if planes.iter().any(|plane| plane.len() != len) {
        return Err(Error::LengthMismatch);
    }
    // No overflow: a slice of `f32` has at most a quarter of the addresses.
    out.get_mut(..N * len).ok_or(Error::OutputTooShort)
}
