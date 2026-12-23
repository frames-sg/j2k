// SPDX-License-Identifier: MIT OR Apache-2.0

//! The MQ arithmetic coder of T.800 Annex C.

#[expect(
    clippy::cast_possible_truncation,
    reason = "values are masked or bounded by the block size and bit-plane count"
)]
#[expect(
    clippy::inline_always,
    reason = "chosen by measurement; on x86-64 hot code must inline into the runtime dispatch"
)]
mod context;
#[expect(
    clippy::cast_possible_wrap,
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
mod decoder;
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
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
mod encoder;

pub(crate) use context::MqContext;
pub(crate) use decoder::MqDecoder;
pub(crate) use encoder::MqEncoder;

/// The interval register is kept at or above this value (0.75 in the
/// convention of C.1.2).
const INTERVAL_MIN: u32 = 0x8000;

/// Why encoding failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Error {
    /// The output could not be grown.
    OutOfMemory,
}

impl From<alloc::collections::TryReserveError> for Error {
    fn from(_: alloc::collections::TryReserveError) -> Self {
        Self::OutOfMemory
    }
}

#[cfg(test)]
mod tests;
