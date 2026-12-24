// SPDX-License-Identifier: MIT OR Apache-2.0

//! The few vector operations that the transformations need.
//!
//! The filters are written once, against the traits here. With the `simd` feature a
//! vector is one of the native vectors of `fearless_simd`; without it, it is a small
//! array.

/// A vector of consecutive samples.
pub(crate) trait Lanes: Copy {
    type Token: Copy;
    type Sample: Copy + Default;
    /// Number of samples. A power of two, at least 4 for `f32` and 2 for `i64`.
    const LEN: usize;

    fn load(token: Self::Token, from: &[Self::Sample]) -> Self;
    fn splat(token: Self::Token, value: Self::Sample) -> Self;
    fn store(self, to: &mut [Self::Sample]);
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    /// The last sample first.
    fn reversed(self) -> Self;
    /// What [`Lanes::successors`] of this vector needs from it. The purpose is to do a part
    /// of that work only once for every vector.
    fn ahead(self) -> Self;
    /// What [`Lanes::predecessors`] of the next vector needs from this one.
    fn behind(self) -> Self;
    /// Every sample's successor in a vector `x`, where `ahead` is `x.ahead()` and `next`
    /// the vector after `x`.
    fn successors(ahead: Self, next: Self) -> Self;
    /// Every sample's predecessor, where `behind` is `x.behind()` of the vector `x` before
    /// this one.
    fn predecessors(self, behind: Self) -> Self;
    /// Alternates samples of `self` and `other`, starting with `self`.
    fn alternate(self, other: Self) -> (Self, Self);
    /// Undoes [`Lanes::alternate`].
    fn separate(self, other: Self) -> (Self, Self);
}

/// The rounding of the reversible transformations.
pub(crate) trait Reversible: Lanes {
    /// `floor(self / 2)`, in Equations (F-6) and (F-9).
    fn half(self) -> Self;
    /// `floor(self / 4)`, in Equations (G-3) and (G-6).
    fn quarter(self) -> Self;
    /// `floor((self + 2) / 4)`, in Equations (F-5) and (F-10).
    ///
    /// In `f32` there are three ways to round it: `(x + 2) * 0.25`, `x * 0.25 + 0.5` and
    /// the latter as a fused operation. They always agree. A multiplication by 0.25 is
    /// exact unless the result is subnormal, so each of them is the exact `x / 4 + 1 / 2`
    /// rounded once. If `x` is so small that `x * 0.25` is not exact, the sum is 1 / 2 in
    /// any case, and `x + 2` is either 0 or at least 2^-23 in magnitude.
    fn rounded_quarter(self) -> Self;
    /// `floor(self / 2)` after dropping any fraction, for lines of one sample (F.3.6).
    fn half_of_integer(self) -> Self;
}

/// What the irreversible transformations need on top.
pub(crate) trait Real: Reversible<Sample = f32> {
    fn mul(self, other: Self) -> Self;
    /// `self * factor + addend` with one rounding.
    fn mul_add(self, factor: Self, addend: Self) -> Self;
}

#[cfg(feature = "simd")]
mod native {
    //! Vectors of the native length.

    use super::{Lanes, Real, Reversible};
    use fearless_simd::{Select, Simd, SimdBase, SimdFloat, SimdMask};

    type Reals<S> = <S as Simd>::f32s;
    type Integers<S> = <S as Simd>::i64s;

    type Mask<S, V> = <V as SimdBase<S>>::Mask;

    #[derive(Clone, Copy)]
    pub(crate) struct F32s<S: Simd>(S, Reals<S>);

    #[derive(Clone, Copy)]
    pub(crate) struct I64s<S: Simd>(S, Integers<S>);

    macro_rules! lanes {
        ($name:ident, $vector:ident, $sample:ty) => {
            impl<S: Simd> $name<S> {
                /// Vectors of 256 bits are made of two halves. Shifting across them takes
                /// two or three shuffles, a rotation takes one. A shift is therefore done
                /// as a rotation and a blend with the vector before or after, which has
                /// been rotated already.
                const ROTATE: bool = size_of::<$sample>() * Self::LEN == 32;
            }

            impl<S: Simd> Lanes for $name<S> {
                type Token = S;
                type Sample = $sample;
                const LEN: usize = <$vector<S> as SimdBase<S>>::LEN;

                #[inline(always)]
                fn load(token: S, from: &[$sample]) -> Self {
                    Self(token, SimdBase::from_slice(token, from))
                }
                #[inline(always)]
                fn splat(token: S, value: $sample) -> Self {
                    Self(token, SimdBase::splat(token, value))
                }
                #[inline(always)]
                fn store(self, to: &mut [$sample]) {
                    self.1.store_slice(to);
                }
                #[inline(always)]
                fn add(self, other: Self) -> Self {
                    Self(self.0, self.1 + other.1)
                }
                #[inline(always)]
                fn sub(self, other: Self) -> Self {
                    Self(self.0, self.1 - other.1)
                }
                #[inline(always)]
                fn reversed(self) -> Self {
                    Self(self.0, self.1.reverse())
                }
                #[inline(always)]
                fn ahead(self) -> Self {
                    if Self::ROTATE {
                        Self(self.0, self.1.rotate_elements_left::<1>())
                    } else {
                        self
                    }
                }
                #[inline(always)]
                fn behind(self) -> Self {
                    if Self::ROTATE {
                        Self(self.0, self.1.rotate_elements_right::<1>())
                    } else {
                        self
                    }
                }
                #[inline(always)]
                fn successors(ahead: Self, next: Self) -> Self {
                    let token = next.0;
                    if Self::ROTATE {
                        let last = 1 << (Self::LEN - 1);
                        let last = Mask::<S, $vector<S>>::from_bitmask(token, last);
                        Self(token, last.select(next.ahead().1, ahead.1))
                    } else {
                        Self(token, ahead.1.slide::<1>(next.1))
                    }
                }
                #[inline(always)]
                fn predecessors(self, behind: Self) -> Self {
                    const { assert!(matches!(Self::LEN, 2 | 4 | 8 | 16)) };
                    if Self::ROTATE {
                        let first = Mask::<S, $vector<S>>::from_bitmask(self.0, 1);
                        return Self(self.0, first.select(behind.1, self.behind().1));
                    }
                    // The shift must be a constant, so every vector length needs its own.
                    let shifted = match Self::LEN {
                        2 => behind.1.slide::<1>(self.1),
                        4 => behind.1.slide::<3>(self.1),
                        8 => behind.1.slide::<7>(self.1),
                        _ => behind.1.slide::<15>(self.1),
                    };
                    Self(self.0, shifted)
                }
                #[inline(always)]
                fn alternate(self, other: Self) -> (Self, Self) {
                    let (first, second) = self.1.interleave(other.1);
                    (Self(self.0, first), Self(self.0, second))
                }
                #[inline(always)]
                fn separate(self, other: Self) -> (Self, Self) {
                    let (first, second) = self.1.deinterleave(other.1);
                    (Self(self.0, first), Self(self.0, second))
                }
            }
        };
    }

    lanes!(F32s, Reals, f32);
    lanes!(I64s, Integers, i64);

    impl<S: Simd> Reversible for F32s<S> {
        #[inline(always)]
        fn half(self) -> Self {
            Self(self.0, (self.1 * 0.5).floor())
        }
        #[inline(always)]
        fn quarter(self) -> Self {
            Self(self.0, (self.1 * 0.25).floor())
        }
        #[inline(always)]
        fn rounded_quarter(self) -> Self {
            // `mul_add` is fused only where that is fast.
            Self(self.0, self.1.mul_add(0.25, 0.5).floor())
        }
        #[inline(always)]
        fn half_of_integer(self) -> Self {
            // An integer has no negative zero. Adding zero removes it.
            Self(self.0, (self.1.trunc() * 0.5).floor() + 0.0)
        }
    }

    impl<S: Simd> Reversible for I64s<S> {
        #[inline(always)]
        fn half(self) -> Self {
            Self(self.0, self.1 >> 1)
        }
        #[inline(always)]
        fn quarter(self) -> Self {
            Self(self.0, self.1 >> 2)
        }
        #[inline(always)]
        fn rounded_quarter(self) -> Self {
            Self(self.0, (self.1 + 2) >> 2)
        }
        #[inline(always)]
        fn half_of_integer(self) -> Self {
            self.half()
        }
    }

    impl<S: Simd> Real for F32s<S> {
        #[inline(always)]
        fn mul(self, other: Self) -> Self {
            Self(self.0, self.1 * other.1)
        }
        #[inline(always)]
        fn mul_add(self, factor: Self, addend: Self) -> Self {
            Self(self.0, self.1.mul_add_precise(factor.1, addend.1))
        }
    }
}

#[cfg(feature = "simd")]
pub(crate) use native::{F32s, I64s};

#[cfg(not(feature = "simd"))]
mod plain {
    use super::{Lanes, Real, Reversible};
    use crate::math::Simd;
    use core::array::from_fn;

    /// These lengths suit the smallest vectors.
    const REALS: usize = 4;
    const INTEGERS: usize = 4;

    #[derive(Clone, Copy)]
    pub(crate) struct F32s<S: Simd>(S, [f32; REALS]);

    #[derive(Clone, Copy)]
    pub(crate) struct I64s<S: Simd>(S, [i64; INTEGERS]);

    macro_rules! lanes {
        ($name:ident, $len:ident, $sample:ty, $add:expr, $sub:expr) => {
            impl<S: Simd> Lanes for $name<S> {
                type Token = S;
                type Sample = $sample;
                const LEN: usize = $len;

                #[inline(always)]
                fn load(token: S, from: &[$sample]) -> Self {
                    let mut lanes = [<$sample>::default(); $len];
                    lanes.copy_from_slice(from);
                    Self(token, lanes)
                }
                #[inline(always)]
                fn splat(token: S, value: $sample) -> Self {
                    Self(token, [value; $len])
                }
                #[inline(always)]
                fn store(self, to: &mut [$sample]) {
                    to.copy_from_slice(&self.1);
                }
                #[inline(always)]
                fn add(self, other: Self) -> Self {
                    Self(self.0, from_fn(|i| $add(self.1[i], other.1[i])))
                }
                #[inline(always)]
                fn sub(self, other: Self) -> Self {
                    Self(self.0, from_fn(|i| $sub(self.1[i], other.1[i])))
                }
                #[inline(always)]
                fn reversed(self) -> Self {
                    Self(self.0, from_fn(|i| self.1[$len - 1 - i]))
                }
                #[inline(always)]
                fn ahead(self) -> Self {
                    self
                }
                #[inline(always)]
                fn behind(self) -> Self {
                    self
                }
                #[inline(always)]
                fn successors(ahead: Self, next: Self) -> Self {
                    let pick = |i| {
                        if i + 1 < $len {
                            ahead.1[i + 1]
                        } else {
                            next.1[0]
                        }
                    };
                    Self(next.0, from_fn(pick))
                }
                #[inline(always)]
                fn predecessors(self, behind: Self) -> Self {
                    let pick = |i| {
                        if i > 0 {
                            self.1[i - 1]
                        } else {
                            behind.1[$len - 1]
                        }
                    };
                    Self(self.0, from_fn(pick))
                }
                #[inline(always)]
                fn alternate(self, other: Self) -> (Self, Self) {
                    let pick = |i: usize| {
                        if i % 2 == 0 {
                            self.1[i / 2]
                        } else {
                            other.1[i / 2]
                        }
                    };
                    (
                        Self(self.0, from_fn(pick)),
                        Self(self.0, from_fn(|i| pick(i + $len))),
                    )
                }
                #[inline(always)]
                fn separate(self, other: Self) -> (Self, Self) {
                    let pick = |i: usize| {
                        if i < $len {
                            self.1[i]
                        } else {
                            other.1[i - $len]
                        }
                    };
                    (
                        Self(self.0, from_fn(|i| pick(2 * i))),
                        Self(self.0, from_fn(|i| pick(2 * i + 1))),
                    )
                }
            }
        };
    }

    lanes!(
        F32s,
        REALS,
        f32,
        |a: f32, b: f32| a + b,
        |a: f32, b: f32| a - b
    );
    lanes!(I64s, INTEGERS, i64, i64::wrapping_add, i64::wrapping_sub);

    impl<S: Simd> Reversible for F32s<S> {
        #[inline(always)]
        fn half(self) -> Self {
            Self(self.0, self.1.map(|x| self.0.floor(x * 0.5)))
        }
        #[inline(always)]
        fn quarter(self) -> Self {
            Self(self.0, self.1.map(|x| self.0.floor(x * 0.25)))
        }
        #[inline(always)]
        fn rounded_quarter(self) -> Self {
            Self(self.0, self.1.map(|x| self.0.floor(x * 0.25 + 0.5)))
        }
        #[inline(always)]
        fn half_of_integer(self) -> Self {
            // An integer has no negative zero. Adding zero removes it.
            let truncated = |x: f32| self.0.floor(x.abs()).copysign(x);
            Self(
                self.0,
                self.1.map(|x| self.0.floor(truncated(x) * 0.5) + 0.0),
            )
        }
    }

    impl<S: Simd> Reversible for I64s<S> {
        #[inline(always)]
        fn half(self) -> Self {
            Self(self.0, self.1.map(|x| x >> 1))
        }
        #[inline(always)]
        fn quarter(self) -> Self {
            Self(self.0, self.1.map(|x| x >> 2))
        }
        #[inline(always)]
        fn rounded_quarter(self) -> Self {
            Self(self.0, self.1.map(|x| x.wrapping_add(2) >> 2))
        }
        #[inline(always)]
        fn half_of_integer(self) -> Self {
            self.half()
        }
    }

    impl<S: Simd> Real for F32s<S> {
        #[inline(always)]
        fn mul(self, other: Self) -> Self {
            Self(self.0, from_fn(|i| self.1[i] * other.1[i]))
        }
        #[inline(always)]
        fn mul_add(self, factor: Self, addend: Self) -> Self {
            Self(
                self.0,
                from_fn(|i| self.0.mul_add(self.1[i], factor.1[i], addend.1[i])),
            )
        }
    }
}

#[cfg(not(feature = "simd"))]
pub(crate) use plain::{F32s, I64s};
