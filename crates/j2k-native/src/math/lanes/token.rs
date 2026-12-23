// SPDX-License-Identifier: MIT OR Apache-2.0

//! The token for builds without `simd`: the names of `fearless_simd` with a single level, for which
//! the compiler may use the instructions of its target and no others.

use crate::math::lanes::{floor_f32, mul_add, plain};

/// A level of vector instructions. Here there is only [`ScalarSimd`].
pub(crate) trait Simd: Copy + Send + Sync + 'static {
    /// `a * b + c`, rounded once.
    #[must_use]
    fn mul_add(self, a: f32, b: f32, c: f32) -> f32;

    /// The largest whole number that isn't greater than `x`.
    #[must_use]
    fn floor(self, x: f32) -> f32;
}

/// The only level without the feature `simd`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ScalarSimd;

impl Simd for ScalarSimd {
    #[inline(always)]
    fn mul_add(self, a: f32, b: f32, c: f32) -> f32 {
        mul_add(a, b, c)
    }

    #[inline(always)]
    fn floor(self, x: f32) -> f32 {
        // x86 can round only since SSE4.1. Before that, the method of the standard library is a call.
        if cfg!(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            not(target_feature = "sse4.1")
        )) {
            plain::floor(x)
        } else {
            floor_f32(x)
        }
    }
}

/// Stands for what the CPU can do, which without the feature `simd` nobody asks.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Level(ScalarSimd);

impl Level {
    /// The only level there is.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self(ScalarSimd)
    }

    /// The token that `dispatch!` hands out.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn token(self) -> ScalarSimd {
        self.0
    }
}

/// `dispatch!(level, name => expression)`: the value of the expression, in which `name` is the token.
macro_rules! dispatch {
    ($level:expr, $simd:pat => $value:expr) => {{
        let $simd = $level.token();
        $value
    }};
}
pub(crate) use dispatch;
