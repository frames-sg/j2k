// SPDX-License-Identifier: MIT OR Apache-2.0

//! Vectors of samples for the conversions of whole planes.
//!
//! With the `simd` feature they are the native vectors of `fearless_simd`. Without it they have
//! a single lane, and the compiler makes vectors out of the loop.

#[cfg(feature = "simd")]
mod lanes {
    use crate::math::Simd;
    use fearless_simd::{SimdBase, SimdFloat};

    #[derive(Clone, Copy)]
    pub(crate) struct Reals<S: Simd>(S::f32s);

    impl<S: Simd> Reals<S> {
        pub(crate) const LEN: usize = <S::f32s as SimdBase<S>>::LEN;

        #[inline(always)]
        pub(crate) fn splat(simd: S, value: f32) -> Self {
            Self(S::f32s::splat(simd, value))
        }
        /// `from` has `LEN` samples.
        #[inline(always)]
        pub(crate) fn load(simd: S, from: &[f32]) -> Self {
            Self(S::f32s::from_slice(simd, from))
        }
        /// `to` has `LEN` samples.
        #[inline(always)]
        pub(crate) fn store(self, to: &mut [f32]) {
            self.0.store_slice(to);
        }
        #[inline(always)]
        pub(crate) fn minus(self, other: Self) -> Self {
            Self(self.0 - other.0)
        }
        /// `self * factor + addend` with one rounding.
        #[inline(always)]
        pub(crate) fn times_plus(self, factor: Self, addend: Self) -> Self {
            Self(self.0.mul_add_precise(factor.0, addend.0))
        }
        /// At most `top`, then at least `bottom`. NaN becomes `top`.
        #[inline(always)]
        pub(crate) fn limited(self, bottom: Self, top: Self) -> Self {
            let below = self.0.min_precise(top.0);
            // No NaN is left, so the two functions agree. The first one needs a second
            // instruction on x86-64, the other one is slower on an Apple M5.
            Self(if cfg!(target_arch = "aarch64") {
                below.max_precise(bottom.0)
            } else {
                below.max(bottom.0)
            })
        }
    }
}

#[cfg(not(feature = "simd"))]
mod lanes {
    use crate::math::Simd;

    #[derive(Clone, Copy)]
    pub(crate) struct Reals<S: Simd>(S, f32);

    impl<S: Simd> Reals<S> {
        pub(crate) const LEN: usize = 1;

        #[inline(always)]
        pub(crate) fn splat(simd: S, value: f32) -> Self {
            Self(simd, value)
        }
        /// `from` has one sample.
        #[inline(always)]
        pub(crate) fn load(simd: S, from: &[f32]) -> Self {
            Self(simd, from[0])
        }
        /// `to` has one sample.
        #[inline(always)]
        pub(crate) fn store(self, to: &mut [f32]) {
            to[0] = self.1;
        }
        #[inline(always)]
        pub(crate) fn minus(self, other: Self) -> Self {
            Self(self.0, self.1 - other.1)
        }
        /// `self * factor + addend` with one rounding.
        #[inline(always)]
        pub(crate) fn times_plus(self, factor: Self, addend: Self) -> Self {
            Self(self.0, self.0.mul_add(self.1, factor.1, addend.1))
        }
        /// At most `top`, then at least `bottom`. NaN becomes `top`.
        #[inline(always)]
        pub(crate) fn limited(self, bottom: Self, top: Self) -> Self {
            Self(self.0, self.1.min(top.1).max(bottom.1))
        }
    }
}

pub(crate) use lanes::Reals;
