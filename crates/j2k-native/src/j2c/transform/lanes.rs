// SPDX-License-Identifier: MIT OR Apache-2.0

pub(crate) trait Lanes: Copy {
    type Token: Copy;
    type Sample: Copy + Default;
    /// A power of two, at least 4 for `f32` and 2 for `i64`.
    const LEN: usize;

    fn load(token: Self::Token, from: &[Self::Sample]) -> Self;
    fn splat(token: Self::Token, value: Self::Sample) -> Self;
    fn store(self, to: &mut [Self::Sample]);
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn reversed(self) -> Self;
    /// The part of [`Lanes::successors`] that can be computed once per vector.
    fn ahead(self) -> Self;
    fn behind(self) -> Self;
    /// Every sample's successor in a vector `x`, where `ahead` is `x.ahead()` and `next`
    /// the vector after `x`.
    fn successors(ahead: Self, next: Self) -> Self;
    /// Every sample's predecessor, where `behind` is `x.behind()` of the vector `x` before
    /// this one.
    fn predecessors(self, behind: Self) -> Self;
    fn alternate(self, other: Self) -> (Self, Self);
    fn separate(self, other: Self) -> (Self, Self);
}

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

pub(crate) trait Real: Reversible<Sample = f32> {
    fn mul(self, other: Self) -> Self;
    /// `self * factor + addend` with one rounding.
    fn mul_add(self, factor: Self, addend: Self) -> Self;
}

#[cfg(feature = "simd")]
mod native {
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
                /// Shifting across the halves of a 256-bit vector takes two or
                /// three shuffles and a rotation takes one, so shift by
                /// rotating and blending with the already rotated neighbour.
                const ROTATE: bool = size_of::<$sample>() * Self::LEN == 32;
            }

            impl<S: Simd> Lanes for $name<S> {
                type Token = S;
                type Sample = $sample;
                const LEN: usize = <$vector<S> as SimdBase<S>>::LEN;

                #[cfg_attr(inline_wavelet, inline(always))]
                fn load(token: S, from: &[$sample]) -> Self {
                    Self(token, SimdBase::from_slice(token, from))
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn splat(token: S, value: $sample) -> Self {
                    Self(token, SimdBase::splat(token, value))
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn store(self, to: &mut [$sample]) {
                    self.1.store_slice(to);
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn add(self, other: Self) -> Self {
                    Self(self.0, self.1 + other.1)
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn sub(self, other: Self) -> Self {
                    Self(self.0, self.1 - other.1)
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn reversed(self) -> Self {
                    Self(self.0, self.1.reverse())
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn ahead(self) -> Self {
                    if Self::ROTATE {
                        Self(self.0, self.1.rotate_elements_left::<1>())
                    } else {
                        self
                    }
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn behind(self) -> Self {
                    if Self::ROTATE {
                        Self(self.0, self.1.rotate_elements_right::<1>())
                    } else {
                        self
                    }
                }
                #[cfg_attr(inline_wavelet, inline(always))]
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
                #[cfg_attr(inline_wavelet, inline(always))]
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
                #[cfg_attr(inline_wavelet, inline(always))]
                fn alternate(self, other: Self) -> (Self, Self) {
                    let (first, second) = self.1.interleave(other.1);
                    (Self(self.0, first), Self(self.0, second))
                }
                #[cfg_attr(inline_wavelet, inline(always))]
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
        #[cfg_attr(inline_wavelet, inline(always))]
        fn half(self) -> Self {
            Self(self.0, (self.1 * 0.5).floor())
        }
        #[cfg_attr(inline_wavelet, inline(always))]
        fn quarter(self) -> Self {
            Self(self.0, (self.1 * 0.25).floor())
        }
        #[cfg_attr(inline_wavelet, inline(always))]
        fn rounded_quarter(self) -> Self {
            // `mul_add` is fused only where that is fast.
            Self(self.0, self.1.mul_add(0.25, 0.5).floor())
        }
        #[cfg_attr(inline_wavelet, inline(always))]
        fn half_of_integer(self) -> Self {
            // An integer has no negative zero. Adding zero removes it.
            Self(self.0, (self.1.trunc() * 0.5).floor() + 0.0)
        }
    }

    impl<S: Simd> Reversible for I64s<S> {
        #[cfg_attr(inline_wavelet, inline(always))]
        fn half(self) -> Self {
            Self(self.0, self.1 >> 1)
        }
        #[cfg_attr(inline_wavelet, inline(always))]
        fn quarter(self) -> Self {
            Self(self.0, self.1 >> 2)
        }
        #[cfg_attr(inline_wavelet, inline(always))]
        fn rounded_quarter(self) -> Self {
            Self(self.0, (self.1 + 2) >> 2)
        }
        #[cfg_attr(inline_wavelet, inline(always))]
        fn half_of_integer(self) -> Self {
            self.half()
        }
    }

    impl<S: Simd> Real for F32s<S> {
        #[cfg_attr(inline_wavelet, inline(always))]
        fn mul(self, other: Self) -> Self {
            Self(self.0, self.1 * other.1)
        }
        #[cfg_attr(inline_wavelet, inline(always))]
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

                #[cfg_attr(inline_wavelet, inline(always))]
                fn load(token: S, from: &[$sample]) -> Self {
                    let mut lanes = [<$sample>::default(); $len];
                    lanes.copy_from_slice(from);
                    Self(token, lanes)
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn splat(token: S, value: $sample) -> Self {
                    Self(token, [value; $len])
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn store(self, to: &mut [$sample]) {
                    to.copy_from_slice(&self.1);
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn add(self, other: Self) -> Self {
                    Self(self.0, from_fn(|i| $add(self.1[i], other.1[i])))
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn sub(self, other: Self) -> Self {
                    Self(self.0, from_fn(|i| $sub(self.1[i], other.1[i])))
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn reversed(self) -> Self {
                    Self(self.0, from_fn(|i| self.1[$len - 1 - i]))
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn ahead(self) -> Self {
                    self
                }
                #[cfg_attr(inline_wavelet, inline(always))]
                fn behind(self) -> Self {
                    self
                }
                #[cfg_attr(inline_wavelet, inline(always))]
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
                #[cfg_attr(inline_wavelet, inline(always))]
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
                #[cfg_attr(inline_wavelet, inline(always))]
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
                #[cfg_attr(inline_wavelet, inline(always))]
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
        #[cfg_attr(inline_wavelet, inline(always))]
        fn half(self) -> Self {
            Self(self.0, self.1.map(|x| self.0.floor(x * 0.5)))
        }
        #[cfg_attr(inline_wavelet, inline(always))]
        fn quarter(self) -> Self {
            Self(self.0, self.1.map(|x| self.0.floor(x * 0.25)))
        }
        #[cfg_attr(inline_wavelet, inline(always))]
        fn rounded_quarter(self) -> Self {
            Self(self.0, self.1.map(|x| self.0.floor(x * 0.25 + 0.5)))
        }
        #[cfg_attr(inline_wavelet, inline(always))]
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
        #[cfg_attr(inline_wavelet, inline(always))]
        fn half(self) -> Self {
            Self(self.0, self.1.map(|x| x >> 1))
        }
        #[cfg_attr(inline_wavelet, inline(always))]
        fn quarter(self) -> Self {
            Self(self.0, self.1.map(|x| x >> 2))
        }
        #[cfg_attr(inline_wavelet, inline(always))]
        fn rounded_quarter(self) -> Self {
            Self(self.0, self.1.map(|x| x.wrapping_add(2) >> 2))
        }
        #[cfg_attr(inline_wavelet, inline(always))]
        fn half_of_integer(self) -> Self {
            self.half()
        }
    }

    impl<S: Simd> Real for F32s<S> {
        #[cfg_attr(inline_wavelet, inline(always))]
        fn mul(self, other: Self) -> Self {
            Self(self.0, from_fn(|i| self.1[i] * other.1[i]))
        }
        #[cfg_attr(inline_wavelet, inline(always))]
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
