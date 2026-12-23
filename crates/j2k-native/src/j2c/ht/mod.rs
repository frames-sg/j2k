// SPDX-License-Identifier: MIT OR Apache-2.0

//! Coding of HTJ2K (High-Throughput JPEG 2000) code-blocks, written from ITU-T T.814 (06/2019).
//!
//! [`Decoder`] turns the segments of a code-block into samples, [`Encoder`] does the reverse.
//! Damaged data never makes a function panic or read outside its input.
//!
//! With the feature `simd`, vector instructions are used on targets where every CPU has them.
//! For more than that, call the functions whose names end with `_with` from a function that
//! `fearless_simd` dispatches to.

pub(crate) mod annex_c;
#[expect(
    clippy::inline_always,
    reason = "it has to be compiled for the instructions of its caller"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "fields are taken out of larger words"
)]
mod cleanup;
#[expect(
    clippy::inline_always,
    reason = "it has to be compiled for the instructions of its caller"
)]
mod decode;
#[expect(
    clippy::inline_always,
    reason = "it has to be compiled for the instructions of its caller"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "fields are taken out of larger words"
)]
mod encode;
#[expect(
    clippy::inline_always,
    reason = "it has to be compiled for the instructions of its caller"
)]
#[expect(clippy::cast_possible_truncation, reason = "words are taken apart")]
mod lanes;
mod mel;
#[expect(
    clippy::inline_always,
    reason = "it has to be compiled for the instructions of its caller"
)]
mod memory;
#[expect(
    clippy::inline_always,
    reason = "it has to be compiled for the instructions of its caller"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "bytes are taken out of words"
)]
mod pack;
#[expect(
    clippy::cast_possible_truncation,
    reason = "all of these numbers are less than 64"
)]
mod quads;
#[expect(
    clippy::inline_always,
    reason = "it has to be compiled for the instructions of its caller"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "sets of four samples are taken out of words"
)]
mod refine;
#[expect(
    clippy::cast_possible_truncation,
    reason = "const functions have no other conversion, and all numbers are small"
)]
mod tables;
#[expect(
    clippy::inline_always,
    reason = "it has to be compiled for the instructions of its caller"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "bytes are taken out of words"
)]
mod unstuff;

pub(crate) use decode::{Block, Decoder};
pub(crate) use encode::{Encoded, Encoder, Parameters};
pub(crate) use quads::{visit_quads, Quad};

/// Runs the first expression with the best vectors that every CPU of the target has, or the
/// second one if none can be relied on.
///
/// On x86-64 that would be SSE2, which is not worth a copy of the code. A caller who knows
/// more about the CPU has the functions that end with `_with`.
#[cfg(any(test, not(feature = "simd")))]
macro_rules! with_lanes {
    ($l:ident => $run:expr, $plain:expr) => {{
        #[cfg(all(feature = "simd", not(any(target_arch = "x86", target_arch = "x86_64"))))]
        {
            fearless_simd::dispatch!(fearless_simd::Level::baseline(), simd => {
                let $l = crate::j2c::ht::lanes::Vector(simd);
                $run
            })
        }
        #[cfg(not(all(feature = "simd", not(any(target_arch = "x86", target_arch = "x86_64")))))]
        {
            $plain
        }
    }};
}
#[cfg(any(test, not(feature = "simd")))]
pub(crate) use with_lanes;

/// Why a block could not be decoded or encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Error {
    /// A side is not in the range from 1 to 1024, or there are more than 4096 samples.
    Size,
    /// The slice with the samples is too short, or the stride is less than the width.
    Buffer,
    /// The number of bit-planes is not in the range from 1 to 31, there are more than 30 missing
    /// ones, or an encoder is asked for bit-planes that do not exist.
    Bitplanes,
    /// More than three passes.
    Passes,
    /// The workspace could not be allocated.
    OutOfMemory,
    /// The cleanup segment is shorter than 2 bytes.
    CleanupLength,
    /// The suffix length Scup is not in the range that 7.1.1 permits.
    SuffixLength,
    /// The exponent bound of a quad is too large for the bit-planes there are. For an encoder: a
    /// magnitude is.
    Exponent,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Size => "invalid block size",
            Self::Buffer => "sample buffer too small",
            Self::Bitplanes => "invalid number of bit-planes",
            Self::Passes => "invalid number of coding passes",
            Self::OutOfMemory => "out of memory",
            Self::CleanupLength => "cleanup segment too short",
            Self::SuffixLength => "invalid suffix length in the cleanup segment",
            Self::Exponent => "magnitude exceeds the coded bit-planes",
        })
    }
}

impl core::error::Error for Error {}

#[cfg(test)]
mod tests;
