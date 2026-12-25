// SPDX-License-Identifier: MIT OR Apache-2.0

//! The token for builds without `simd`: the names of `fearless_simd` with a single level, for which
//! the compiler may use the instructions of its target and no others.

use crate::math::lanes::{floor_f32, mul_add, plain};

/// A level of vector instructions. Here there is only [`ScalarSimd`].
pub(crate) trait Simd: Copy + Send + Sync + 'static {
    /// `a * b + c`, rounded once.
    #[must_use]
    fn mul_add(self, a: f32, b: f32, c: f32) -> f32;

    #[must_use]
    fn floor(self, x: f32) -> f32;
}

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

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Level(ScalarSimd);

impl Level {
    #[inline(always)]
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self(ScalarSimd)
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn token(self) -> ScalarSimd {
        self.0
    }
}

macro_rules! dispatch {
    ($level:expr, $simd:pat => $value:expr) => {{
        let $simd = $level.token();
        $value
    }};
}
pub(crate) use dispatch;
