// SPDX-License-Identifier: MIT OR Apache-2.0

//! What `f32x8` and `i32x8` share: the type itself, the moves between lanes, and the operators.
//!
//! Each operation is written once, by `either!`, with an expression on the vectors of
//! `fearless_simd` next to one for a single lane.

/// What a vector is made of without `fearless_simd`, with the same alignment and field `simd`.
#[cfg(not(feature = "simd"))]
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub(crate) struct Array<T, S> {
    pub(crate) lanes: [T; 8],
    pub(crate) simd: S,
}

#[cfg(not(feature = "simd"))]
impl<T, S> core::ops::Deref for Array<T, S> {
    type Target = [T; 8];

    #[expect(clippy::inline_always, reason = "this runs for each lane")]
    #[inline(always)]
    fn deref(&self) -> &[T; 8] {
        &self.lanes
    }
}

/// `lanes!(i => f(i))` is `[f(0), f(1), .., f(7)]`, without a closure that might not be inlined.
macro_rules! lanes {
    ($i:ident => $lane:expr) => {
        lanes!($i => $lane; 0 1 2 3 4 5 6 7)
    };
    ($i:ident => $lane:expr; $($index:literal)*) => {
        [$({ let $i: usize = $index; $lane }),*]
    };
}

/// `either!(simd, vector, i => lane)` is a `Self` made from a vector of `fearless_simd` or, in a
/// build without it, from the expression for each lane `i`.
#[cfg(feature = "simd")]
macro_rules! either {
    ($simd:expr, $vector:expr, $i:ident => $lane:expr) => {
        Self($vector)
    };
}
#[cfg(not(feature = "simd"))]
macro_rules! either {
    ($simd:expr, $vector:expr, $i:ident => $lane:expr) => {
        Self::from_array($simd, lanes!($i => $lane))
    };
}

/// Lane `i` of the sixteen lanes of `low` and `high`.
#[cfg(not(feature = "simd"))]
#[expect(clippy::inline_always, reason = "this runs for each lane")]
#[inline(always)]
pub(crate) fn pick<T: Copy>(low: &[T; 8], high: &[T; 8], i: usize) -> T {
    if i < 8 {
        low[i]
    } else {
        high[i - 8]
    }
}

/// Declares a vector type around `Raw`, with everything that is the same for all kinds of numbers.
macro_rules! vector {
    ($(#[$doc:meta])* $vector:ident, $lane:ty) => {
        $(#[$doc])*
        #[expect(non_camel_case_types, reason = "named like the types of `fearless_simd`")]
        #[derive(Clone, Copy)]
        #[must_use]
        pub(crate) struct $vector<S: Simd>(pub(crate) Raw<S>);

        impl<S: Simd> $vector<S> {
            #[cfg(not(feature = "simd"))]
            #[inline(always)]
            pub(crate) fn from_array(simd: S, lanes: [$lane; 8]) -> Self {
                Self(Raw { lanes, simd })
            }

            /// All lanes `value`.
            #[inline(always)]
            pub(crate) fn splat(simd: S, value: $lane) -> Self {
                either!(simd, Raw::splat(simd, value), _i => value)
            }

            /// Lanes `N` to 7 of `self`, then lanes 0 to `N - 1` of `next`.
            #[inline(always)]
            pub(crate) fn slide<const N: usize>(self, next: Self) -> Self {
                either!(self.0.simd, self.0.slide::<N>(next.0), i => pick(&self.0, &next.0, i + N))
            }

            /// Lanes 0 to 3 of both, in turns: `s0 o0 s1 o1 s2 o2 s3 o3`.
            #[inline(always)]
            pub(crate) fn zip_low(self, other: Self) -> Self {
                either!(self.0.simd, self.0.zip_low(other.0),
                    i => pick(&self.0, &other.0, i / 2 + i % 2 * 8))
            }

            /// Lanes 4 to 7 of both, in turns: `s4 o4 s5 o5 s6 o6 s7 o7`.
            #[inline(always)]
            pub(crate) fn zip_high(self, other: Self) -> Self {
                either!(self.0.simd, self.0.zip_high(other.0),
                    i => pick(&self.0, &other.0, 4 + i / 2 + i % 2 * 8))
            }
        }
    };
}

/// Implements operators, each given as `Trait::method(a, b: Type) => value`.
macro_rules! operators {
    ($vector:ident: $($trait:ident::$method:ident($a:ident, $b:ident: $other:ty) => $value:expr;)*) => {$(
        impl<S: Simd> $trait<$other> for $vector<S> {
            type Output = Self;

            #[inline(always)]
            fn $method(self, $b: $other) -> Self {
                let $a = self;
                $value
            }
        }
    )*};
}

/// Implements assigning operators, each given as `Trait::method(a, b: Type) => new value of a`.
macro_rules! assigning_operators {
    ($vector:ident: $($trait:ident::$method:ident($a:ident, $b:ident: $other:ty) => $value:expr;)*) => {$(
        impl<S: Simd> $trait<$other> for $vector<S> {
            #[inline(always)]
            fn $method(&mut self, $b: $other) {
                let $a = *self;
                *self = $value;
            }
        }
    )*};
}
