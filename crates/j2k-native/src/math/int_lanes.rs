// SPDX-License-Identifier: MIT OR Apache-2.0

//! Eight `i32` lanes for the integer reversible transforms.
//!
//! The integer 5/3 lifting keeps its samples as `i32` bits in the `f32`
//! buffers the decoder already sizes and charges, so a vector loads and
//! stores those buffers as bits ([`i32x8::from_bits`], [`i32x8::store_bits`]).
//! Decoded coefficients arrive as `f32` integers and convert on load
//! ([`i32x8::from_values`]). Lane arithmetic wraps, as the instructions do;
//! the callers prove that no value leaves the `i32` range.

#[cfg(feature = "simd")]
mod lanes {
    use super::super::{f32x8, Simd, SIMD_WIDTH};
    use core::ops::{Add, Sub};
    use fearless_simd::{Bytes, SimdBase, SimdCvtFloat, SimdCvtTruncate};

    #[derive(Copy, Clone)]
    #[repr(C, align(32))]
    pub(crate) struct i32x8<S: Simd> {
        inner: fearless_simd::i32x8<S>,
    }

    impl<S: Simd> i32x8<S> {
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn splat(simd: S, value: i32) -> Self {
            Self {
                inner: fearless_simd::i32x8::splat(simd, value),
            }
        }

        /// The first eight slots of `slice`, which hold `i32` bits.
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn from_bits(simd: S, slice: &[f32]) -> Self {
            Self {
                inner: fearless_simd::f32x8::from_slice(simd, &slice[..SIMD_WIDTH]).bitcast(),
            }
        }

        /// The first eight samples of `slice`, integers of at most 2^24 in
        /// magnitude, as `i32`.
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn from_values(simd: S, slice: &[f32]) -> Self {
            Self {
                inner: fearless_simd::i32x8::truncate_from(fearless_simd::f32x8::from_slice(
                    simd,
                    &slice[..SIMD_WIDTH],
                )),
            }
        }

        /// Store the lanes as bits in the first eight slots of `slice`.
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn store_bits(self, slice: &mut [f32]) {
            let bits: fearless_simd::f32x8<S> = self.inner.bitcast();
            bits.store_slice(&mut slice[..SIMD_WIDTH]);
        }

        /// The lanes converted to `f32`, rounded to nearest past 2^24.
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn to_f32(self) -> f32x8<S> {
            f32x8 {
                inner: fearless_simd::f32x8::float_from(self.inner),
            }
        }

        /// Arithmetic shift right by `SHIFT`: the floor of the division by
        /// `2^SHIFT`.
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn shr<const SHIFT: u32>(self) -> Self {
            Self {
                inner: self.inner >> SHIFT,
            }
        }

        /// Lanes `SHIFT..` of `self` followed by the first `SHIFT` lanes of `next`.
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn slide<const SHIFT: usize>(self, next: Self) -> Self {
            Self {
                inner: self.inner.slide::<SHIFT>(next.inner),
            }
        }

        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn zip_low(self, other: Self) -> Self {
            Self {
                inner: self.inner.zip_low(other.inner),
            }
        }

        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn zip_high(self, other: Self) -> Self {
            Self {
                inner: self.inner.zip_high(other.inner),
            }
        }
    }

    impl<S: Simd> Add for i32x8<S> {
        type Output = Self;
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            Self {
                inner: self.inner + rhs.inner,
            }
        }
    }

    impl<S: Simd> Sub for i32x8<S> {
        type Output = Self;
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Self {
                inner: self.inner - rhs.inner,
            }
        }
    }
}

#[cfg(not(feature = "simd"))]
mod lanes {
    use super::super::{f32x8, Simd, SIMD_WIDTH};
    use core::marker::PhantomData;
    use core::ops::{Add, Sub};

    #[derive(Copy, Clone)]
    #[repr(C, align(32))]
    pub(crate) struct i32x8<S: Simd> {
        val: [i32; SIMD_WIDTH],
        _marker: PhantomData<S>,
    }

    impl<S: Simd> i32x8<S> {
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        fn lanes(val: [i32; SIMD_WIDTH]) -> Self {
            Self {
                val,
                _marker: PhantomData,
            }
        }

        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        fn map(self, f: impl Fn(i32) -> i32) -> Self {
            Self::lanes(self.val.map(f))
        }

        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        fn zip_with(self, other: Self, f: impl Fn(i32, i32) -> i32) -> Self {
            Self::lanes(core::array::from_fn(|lane| {
                f(self.val[lane], other.val[lane])
            }))
        }

        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn splat(_simd: S, value: i32) -> Self {
            Self::lanes([value; SIMD_WIDTH])
        }

        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn from_bits(_simd: S, slice: &[f32]) -> Self {
            Self::lanes(core::array::from_fn(|lane| {
                slice[lane].to_bits().cast_signed()
            }))
        }

        #[expect(
            clippy::inline_always,
            clippy::cast_possible_truncation,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops; the samples are integers of at most 2^24"
        )]
        #[inline(always)]
        pub(crate) fn from_values(_simd: S, slice: &[f32]) -> Self {
            Self::lanes(core::array::from_fn(|lane| slice[lane] as i32))
        }

        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn store_bits(self, slice: &mut [f32]) {
            for (slot, value) in slice[..SIMD_WIDTH].iter_mut().zip(self.val) {
                *slot = f32::from_bits(value.cast_unsigned());
            }
        }

        #[expect(
            clippy::inline_always,
            clippy::cast_precision_loss,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops; values past 2^24 round once"
        )]
        #[inline(always)]
        pub(crate) fn to_f32(self) -> f32x8<S> {
            f32x8 {
                val: self.val.map(|value| value as f32),
                _marker: PhantomData,
            }
        }

        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn shr<const SHIFT: u32>(self) -> Self {
            self.map(|value| value >> SHIFT)
        }

        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn slide<const SHIFT: usize>(self, next: Self) -> Self {
            Self::lanes(core::array::from_fn(|lane| {
                let index = lane + SHIFT;
                if index < SIMD_WIDTH {
                    self.val[index]
                } else {
                    next.val[index - SIMD_WIDTH]
                }
            }))
        }

        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn zip_low(self, other: Self) -> Self {
            Self::lanes(core::array::from_fn(|lane| {
                if lane % 2 == 0 {
                    self.val[lane / 2]
                } else {
                    other.val[lane / 2]
                }
            }))
        }

        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn zip_high(self, other: Self) -> Self {
            Self::lanes(core::array::from_fn(|lane| {
                if lane % 2 == 0 {
                    self.val[SIMD_WIDTH / 2 + lane / 2]
                } else {
                    other.val[SIMD_WIDTH / 2 + lane / 2]
                }
            }))
        }
    }

    impl<S: Simd> Add for i32x8<S> {
        type Output = Self;
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            self.zip_with(rhs, i32::wrapping_add)
        }
    }

    impl<S: Simd> Sub for i32x8<S> {
        type Output = Self;
        #[expect(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            self.zip_with(rhs, i32::wrapping_sub)
        }
    }
}

pub(crate) use lanes::i32x8;
