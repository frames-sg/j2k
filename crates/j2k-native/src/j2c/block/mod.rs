// SPDX-License-Identifier: MIT OR Apache-2.0

//! Code-block coding of JPEG 2000 Part 1 (EBCOT Tier-1), from T.800 Annex D.
//!
//! [`BlockDecoder`] turns the codeword segments of a code-block into signs and
//! magnitudes, and [`BlockEncoder`] does the reverse. Both keep their buffers
//! from block to block and allocate only through fallible reservations. The
//! decoder never panics, whatever the data, and its work is bounded by the
//! size of the block and the number of coding passes.

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "values are masked or bounded by the block size and bit-plane count"
)]
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
mod contexts;
#[expect(
    clippy::cast_possible_truncation,
    reason = "values are masked or bounded by the block size and bit-plane count"
)]
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
mod decoder;
#[expect(
    clippy::cast_possible_truncation,
    reason = "values are masked or bounded by the block size and bit-plane count"
)]
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
mod encoder;
mod error;
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
#[expect(clippy::many_single_char_names, reason = "names follow T.800")]
mod grid;
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
mod passes;
#[expect(
    clippy::cast_possible_truncation,
    reason = "values are masked or bounded by the block size and bit-plane count"
)]
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
#[expect(
    clippy::similar_names,
    reason = "names follow T.800 and the pairs they belong to"
)]
mod planes;
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
mod raw_bits;
mod style;

pub(crate) use decoder::{Block, BlockDecoder, Coded, Mode, PassObserver, Segment};
pub(crate) use encoder::{BlockEncoder, Encoded};
pub(crate) use error::Error;
pub(crate) use planes::Coefficient;
#[cfg(test)]
pub(crate) use planes::Sample;
pub(crate) use style::{Orientation, PassKind, Style};

#[cfg(test)]
pub(crate) mod tests;
