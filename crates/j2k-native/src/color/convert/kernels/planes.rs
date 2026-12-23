// SPDX-License-Identifier: MIT OR Apache-2.0

//! What the functions on whole planes share.

use crate::color::convert::kernels::vector::Reals;
use crate::color::convert::Error;
use crate::math::Simd;
use core::slice::ChunksExactMut;

/// Most lanes that a vector can have.
const MOST_LANES: usize = 16;

/// `2^bits - 1` as `f32`, or `error` if `bits` is not a precision that JPEG 2000 has.
#[inline(always)]
pub(crate) fn largest(bits: u8, error: Error) -> Result<f32, Error> {
    match bits {
        1..=38 => Ok(real((1 << bits) - 1)),
        _ => Err(error),
    }
}

/// The nearest `f32`.
#[expect(
    clippy::cast_precision_loss,
    reason = "the conversions are defined with this rounding"
)]
#[inline(always)]
pub(crate) const fn real(integer: u64) -> f32 {
    integer as f32
}

/// Replaces the samples of three planes by a function of them.
#[inline(always)]
pub(crate) fn replace<S: Simd>(
    simd: S,
    planes: [&mut [f32]; 3],
    f: impl Fn([Reals<S>; 3]) -> [Reals<S>; 3],
) -> Result<(), Error> {
    let len = planes[0].len();
    if planes.iter().any(|plane| plane.len() != len) {
        return Err(Error::LengthMismatch);
    }
    let [mut a, mut b, mut c] = planes.map(|plane| plane.chunks_exact_mut(Reals::<S>::LEN));
    for ((a, b), c) in (&mut a).zip(&mut b).zip(&mut c) {
        replace_vectors(simd, [a, b, c], &f);
    }
    let mut rest = [a, b, c].map(ChunksExactMut::into_remainder);
    if !rest[0].is_empty() {
        // A last vector that is filled up with zeros.
        let mut last = [[0.0; MOST_LANES]; 3];
        for (last, rest) in last.iter_mut().zip(&rest) {
            last[..rest.len()].copy_from_slice(rest);
        }
        replace_vectors(
            simd,
            last.each_mut().map(|last| &mut last[..Reals::<S>::LEN]),
            &f,
        );
        for (last, rest) in last.iter().zip(&mut rest) {
            rest.copy_from_slice(&last[..rest.len()]);
        }
    }
    Ok(())
}

/// [`replace`] for one vector of every plane.
#[inline(always)]
fn replace_vectors<S: Simd>(
    simd: S,
    [first, second, third]: [&mut [f32]; 3],
    f: &impl Fn([Reals<S>; 3]) -> [Reals<S>; 3],
) {
    let old = [
        Reals::load(simd, first),
        Reals::load(simd, second),
        Reals::load(simd, third),
    ];
    let new = f(old);
    new[0].store(first);
    new[1].store(second);
    new[2].store(third);
}
