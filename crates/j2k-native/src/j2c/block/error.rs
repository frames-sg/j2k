// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::collections::TryReserveError;
use core::fmt;

/// Why a code-block could not be coded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Error {
    /// The width or height is zero or above 1024, or the area is above 4096.
    InvalidSize,
    /// More magnitude bit-planes than the sample type holds.
    TooManyBitplanes,
    /// More coding passes than the bit-planes have: one for the first bit-plane
    /// and three for each other one.
    TooManyPasses,
    /// The segments do not end where the code-block style terminates the coder,
    /// or hold fewer passes than requested.
    SegmentMismatch,
    /// The sample buffer is too small for the block, or the stride is smaller
    /// than the width.
    BufferTooSmall,
    /// A buffer could not be allocated.
    OutOfMemory,
    /// The segmentation symbol after this coding pass (counted from 0) was not
    /// 1010. Only reported in strict mode.
    SegmentationSymbol {
        /// The cleanup pass that the symbol belongs to.
        pass: u8,
    },
    /// A 0xFF byte in a raw segment is not followed by a byte with its top bit
    /// clear, and all its bits have been read. Only reported in strict mode.
    RawStuffing {
        /// The first pass of the segment, counted from 0.
        pass: u8,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSize => f.write_str("invalid code-block size"),
            Self::TooManyBitplanes => f.write_str("too many magnitude bit-planes"),
            Self::TooManyPasses => f.write_str("too many coding passes for the bit-planes"),
            Self::SegmentMismatch => {
                f.write_str("codeword segments do not match the code-block style")
            }
            Self::BufferTooSmall => f.write_str("sample buffer is too small for the code-block"),
            Self::OutOfMemory => f.write_str("memory allocation failed"),
            Self::SegmentationSymbol { pass } => {
                write!(f, "wrong segmentation symbol after coding pass {pass}")
            }
            Self::RawStuffing { pass } => {
                write!(
                    f,
                    "invalid bit stuffing in the raw segment of coding pass {pass}"
                )
            }
        }
    }
}

impl core::error::Error for Error {}

impl From<TryReserveError> for Error {
    fn from(_: TryReserveError) -> Self {
        Self::OutOfMemory
    }
}

impl From<crate::j2c::mq::Error> for Error {
    fn from(_: crate::j2c::mq::Error) -> Self {
        // Running out of memory is the only way the arithmetic encoder fails.
        Self::OutOfMemory
    }
}
