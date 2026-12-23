// SPDX-License-Identifier: MIT OR Apache-2.0

//! Eight `f32` lanes, and three steps of a lifting filter on them.

use core::ops::{Add, AddAssign, DivAssign, Mul, MulAssign, Sub, SubAssign};

#[cfg(feature = "simd")]
use fearless_simd::{f32x8 as Raw, prelude::*};

#[cfg(feature = "simd")]
use crate::math::lanes::plain;
#[cfg(not(feature = "simd"))]
use crate::math::lanes::vector::{pick, Array};
use crate::math::lanes::Simd;
#[cfg(all(test, not(feature = "simd")))]
use crate::math::lanes::{max_f32, min_f32};

#[cfg(not(feature = "simd"))]
type Raw<S> = Array<f32, S>;

vector! {
    /// Eight `f32` lanes, of which lane 0 comes first in memory.
    f32x8, f32
}

/// Whether the level can round. If not, some versions of `fearless_simd` call a function per lane.
#[cfg(feature = "simd")]
#[inline(always)]
fn can_round<S: Simd>(simd: S) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    return simd.level().as_sse4_2().is_some();
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    return !simd.level().is_fallback();
}

impl<S: Simd> f32x8<S> {
    /// The eight elements of a slice.
    ///
    /// # Panics
    ///
    /// If the slice has more or fewer than eight elements.
    #[inline(always)]
    pub(crate) fn from_slice(simd: S, slice: &[f32]) -> Self {
        let lanes: &[f32; 8] = slice.as_array().expect("the slice has eight elements");
        either!(simd, Raw::simd_from(simd, *lanes), i => lanes[i])
    }

    /// Writes the lanes into the first eight places of a slice.
    ///
    /// # Panics
    ///
    /// If the slice has fewer than eight places.
    #[inline(always)]
    pub(crate) fn store(self, slice: &mut [f32]) {
        let places = slice.first_chunk_mut().expect("the slice has eight places");
        *places = *self.0;
    }

    /// `self * factor + addend`, rounded once in each lane.
    #[inline(always)]
    pub(crate) fn mul_add(self, factor: Self, addend: Self) -> Self {
        either!(self.0.simd, self.0.mul_add_precise(factor.0, addend.0),
            i => self.0.simd.mul_add(self.0[i], factor.0[i], addend.0[i]))
    }

    /// The largest whole number that isn't greater, in each lane.
    #[inline(always)]
    pub(crate) fn floor(self) -> Self {
        #[cfg(feature = "simd")]
        if !can_round(self.0.simd) {
            let lanes = lanes!(i => plain::floor(self.0[i]));
            return Self(Raw::simd_from(self.0.simd, lanes));
        }
        either!(self.0.simd, self.0.floor(), i => self.0.simd.floor(self.0[i]))
    }

    /// The smaller number in each lane. If one of the two is NaN, the result may be either.
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn min(self, other: Self) -> Self {
        either!(self.0.simd, self.0.min(other.0), i => min_f32(self.0[i], other.0[i]))
    }

    /// The larger number in each lane. If one of the two is NaN, the result may be either.
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn max(self, other: Self) -> Self {
        either!(self.0.simd, self.0.max(other.0), i => max_f32(self.0[i], other.0[i]))
    }

    /// The even lanes of `self` and then of `next`, and the odd ones.
    #[inline(always)]
    pub(crate) fn deinterleave(self, next: Self) -> (Self, Self) {
        (
            either!(self.0.simd, self.0.unzip_low(next.0), i => pick(&self.0, &next.0, 2 * i)),
            either!(self.0.simd, self.0.unzip_high(next.0), i => pick(&self.0, &next.0, 2 * i + 1)),
        )
    }
}

operators! { f32x8:
    Add::add(a, b: Self) => either!(a.0.simd, a.0 + b.0, i => a.0[i] + b.0[i]);
    Sub::sub(a, b: Self) => either!(a.0.simd, a.0 - b.0, i => a.0[i] - b.0[i]);
    Mul::mul(a, b: Self) => either!(a.0.simd, a.0 * b.0, i => a.0[i] * b.0[i]);
    Add::add(a, b: f32) => either!(a.0.simd, a.0 + b, i => a.0[i] + b);
    Mul::mul(a, b: f32) => either!(a.0.simd, a.0 * b, i => a.0[i] * b);
}

assigning_operators! { f32x8:
    AddAssign::add_assign(a, b: Self) => a + b;
    SubAssign::sub_assign(a, b: Self) => a - b;
    MulAssign::mul_assign(a, b: f32) => a * b;
    DivAssign::div_assign(a, b: f32) => either!(a.0.simd, a.0 / b, i => a.0[i] / b);
}

/// Adds `k` times the two neighbours in the low band to each sample of the high band. The right
/// neighbour of lane 7 is lane 0 of `next`.
#[inline(always)]
pub(crate) fn simd_lift_predict<S: Simd>(
    low: f32x8<S>,
    next: f32x8<S>,
    high: f32x8<S>,
    k: f32x8<S>,
) -> f32x8<S> {
    (low + low.slide::<1>(next)).mul_add(k, high)
}

/// Adds `k` times the two neighbours in the high band to each sample of the low band. The left
/// neighbour of lane 0 is lane 7 of `previous`.
#[inline(always)]
pub(crate) fn simd_lift_update<S: Simd>(
    previous: f32x8<S>,
    high: f32x8<S>,
    low: f32x8<S>,
    k: f32x8<S>,
) -> f32x8<S> {
    (previous.slide::<7>(high) + high).mul_add(k, low)
}

/// Lanes 1 to 7 and then lane 0 of `high`.
#[inline(always)]
pub(crate) fn simd_lift_mirror<S: Simd>(high: f32x8<S>) -> f32x8<S> {
    high.slide::<1>(high)
}
