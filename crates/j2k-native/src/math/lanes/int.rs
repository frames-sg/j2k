// SPDX-License-Identifier: MIT OR Apache-2.0

//! Eight `i32` lanes. A codec keeps whole numbers in buffers of `f32`, as bits.

use core::ops::{Add, Sub};

#[cfg(feature = "simd")]
use fearless_simd::{i32x8 as Raw, prelude::*};

use crate::math::lanes::f32x8;
#[cfg(not(feature = "simd"))]
use crate::math::lanes::vector::{pick, Array};
use crate::math::lanes::Simd;

#[cfg(not(feature = "simd"))]
type Raw<S> = Array<i32, S>;

vector! {
    /// Eight `i32` lanes, of which lane 0 comes first in memory.
    i32x8, i32
}

/// The first eight places of a slice.
#[inline(always)]
fn first_eight(slice: &[f32]) -> &[f32; 8] {
    slice.first_chunk().expect("the slice has eight places")
}

impl<S: Simd> i32x8<S> {
    /// The integers whose bits are in the first eight places of a slice.
    ///
    /// # Panics
    ///
    /// If the slice has fewer than eight places.
    #[inline(always)]
    pub(crate) fn from_bits(simd: S, slice: &[f32]) -> Self {
        let bits = first_eight(slice);
        either!(simd, fearless_simd::f32x8::simd_from(simd, *bits).bitcast(),
            i => bits[i].to_bits().cast_signed())
    }

    /// Writes the bits of the lanes into the first eight places of a slice.
    ///
    /// # Panics
    ///
    /// If the slice has fewer than eight places.
    #[inline(always)]
    pub(crate) fn store_bits(self, slice: &mut [f32]) {
        #[cfg(feature = "simd")]
        let bits = f32x8(self.0.bitcast());
        #[cfg(not(feature = "simd"))]
        let bits = f32x8::from_array(
            self.0.simd,
            lanes!(i => f32::from_bits(self.0[i].cast_unsigned())),
        );
        bits.store(slice);
    }

    /// Converts the first eight places of a slice, which have to be whole numbers of at most 2^24
    /// in magnitude.
    ///
    /// # Panics
    ///
    /// If the slice has fewer than eight places.
    #[inline(always)]
    pub(crate) fn from_values(simd: S, slice: &[f32]) -> Self {
        let values = first_eight(slice);
        either!(simd, fearless_simd::f32x8::simd_from(simd, *values).to_int(),
            i => values[i] as i32)
    }

    /// Converts each lane. Numbers that don't fit are rounded to the nearest, ties to even.
    #[inline(always)]
    pub(crate) fn to_f32(self) -> f32x8<S> {
        #[cfg(feature = "simd")]
        let floats = f32x8(self.0.to_float());
        #[cfg(not(feature = "simd"))]
        let floats = f32x8::from_array(self.0.simd, lanes!(i => self.0[i] as f32));
        floats
    }

    /// Shifts each lane right by `N` bits and fills up with its sign.
    #[inline(always)]
    pub(crate) fn shr<const N: u32>(self) -> Self {
        either!(self.0.simd, self.0 >> N, i => self.0[i] >> N)
    }
}

operators! { i32x8:
    Add::add(a, b: Self) => either!(a.0.simd, a.0 + b.0, i => a.0[i].wrapping_add(b.0[i]));
    Sub::sub(a, b: Self) => either!(a.0.simd, a.0 - b.0, i => a.0[i].wrapping_sub(b.0[i]));
}
