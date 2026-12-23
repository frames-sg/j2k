// SPDX-License-Identifier: MIT OR Apache-2.0

//! The wavelet and the multiple component transformations of T.800 Annexes F
//! and G, as kernels on lines, rows and whole levels.
//!
//! Lines and rows are filtered several samples and several lifting steps at a
//! time. All functions give the same bits as the equations evaluated one
//! sample at a time in `f32` or `i64`, which the GPU kernels follow too.
//!
//! No function chooses an instruction set. They take the token of a runtime
//! dispatch (see `crate::math`) and are inlined into its closure; a closure
//! or function in between has to be `#[inline(always)]` as well.

#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
#[expect(
    clippy::similar_names,
    reason = "names follow T.800 and the pairs they belong to"
)]
mod color;
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
mod lanes;
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
mod level;
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
mod lifting;
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
mod line;
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "one letter per row, in the order of the rows"
)]
mod rows;
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
mod track;

pub(crate) use color::{
    forward_ict, forward_rct, inverse_ict, inverse_rct, ForwardIct, InverseIct,
};
pub(crate) use level::{inverse_level_53, inverse_level_97, Area, Band, Bands};
pub(crate) use line::{forward_line_53, interleave, inverse_line_53, inverse_line_97};
pub(crate) use rows::{
    forward_high_row_53, forward_low_row_53, inverse_high_row_53, inverse_low_row_53, lift_row_97,
    scale_row,
};

use j2k_codec_math::dwt;

/// Lifting parameter alpha of Table F.4.
const ALPHA: f32 = dwt::DWT97_ALPHA_F32;
/// Lifting parameter beta of Table F.4.
const BETA: f32 = dwt::DWT97_BETA_F32;
/// Lifting parameter gamma of Table F.4.
const GAMMA: f32 = dwt::DWT97_GAMMA_F32;
/// Lifting parameter delta of Table F.4.
const DELTA: f32 = dwt::DWT97_DELTA_F32;
/// Scaling parameter K of Table F.4.
const KAPPA: f32 = dwt::DWT97_KAPPA_F32;

/// A kind of sample: `f32`, or `i64` for the reversible transformations.
pub(crate) trait Sample: sealed::Vectors {}

impl Sample for f32 {}
impl Sample for i64 {}

mod sealed {
    use super::lanes::{F32s, I64s, Reversible};
    use crate::math::Simd;

    pub(crate) trait Vectors: Copy + Default {
        type Lanes<S: Simd>: Reversible<Token = S, Sample = Self>;
    }

    impl Vectors for f32 {
        type Lanes<S: Simd> = F32s<S>;
    }

    impl Vectors for i64 {
        type Lanes<S: Simd> = I64s<S>;
    }
}

/// Whether a coordinate is even or odd. Low-pass samples are at even coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Parity {
    /// An even coordinate.
    Even,
    /// An odd coordinate.
    Odd,
}

impl Parity {
    /// The parity of `coordinate`.
    #[inline]
    pub(crate) const fn of(coordinate: u32) -> Self {
        if coordinate.is_multiple_of(2) {
            Self::Even
        } else {
            Self::Odd
        }
    }

    /// The parity `distance` coordinates further on.
    #[inline]
    const fn after(self, distance: usize) -> Self {
        match (self, distance % 2) {
            (_, 0) => self,
            (Self::Even, _) => Self::Odd,
            (Self::Odd, _) => Self::Even,
        }
    }
}

/// Why nothing was done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Error {
    /// Slices that belong together have lengths that do not fit.
    LengthMismatch,
    /// An area ends before it starts.
    InvalidArea,
    /// A stride is smaller than the width of its rows.
    InvalidStride,
    /// A buffer does not hold all its rows.
    BufferTooSmall,
}

#[inline]
fn same_length(len: usize, others: &[usize]) -> Result<(), Error> {
    if others.iter().all(|&other| other == len) {
        Ok(())
    } else {
        Err(Error::LengthMismatch)
    }
}
