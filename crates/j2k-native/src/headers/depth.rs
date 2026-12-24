// SPDX-License-Identifier: MIT OR Apache-2.0

//! The one-byte description of a sample format that SIZ and the boxes share.

use crate::headers::view::View;

/// The depth and sign of samples: `Ssiz` (Table A.11), `BPC` (Tables I.6 and
/// I.8) and the palette's `B` (Table I.13).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BitDepth {
    /// Bits per sample with the sign bit, 1 to 38.
    pub(crate) bits: u8,
    /// Whether the samples are signed.
    pub(crate) signed: bool,
}

impl BitDepth {
    /// The deepest samples that T.800 allows.
    pub(crate) const MAX_BITS: u8 = 38;

    /// Decodes the byte: the low seven bits hold the depth less one, the top
    /// bit is set for signed samples. `None` if the depth is above 38.
    #[must_use]
    pub(crate) const fn from_byte(byte: u8) -> Option<Self> {
        let bits = (byte & 0x7F) + 1;
        if bits > Self::MAX_BITS {
            return None;
        }
        Some(Self {
            bits,
            signed: byte & 0x80 != 0,
        })
    }

    /// The whole bytes that a stored value of this depth takes (I.5.3.4).
    pub(crate) fn stored_bytes(self) -> usize {
        usize::from(self.bits.div_ceil(8))
    }
}

/// A list of [`BitDepth`]s, one byte each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BitDepths<'a> {
    bytes: &'a [u8],
}

impl<'a> BitDepths<'a> {
    /// `None` if one of the bytes is not a valid description.
    pub(crate) fn new(bytes: &'a [u8]) -> Option<Self> {
        bytes
            .iter()
            .all(|&byte| BitDepth::from_byte(byte).is_some())
            .then_some(Self { bytes })
    }
}

impl View for BitDepths<'_> {
    type Item = BitDepth;

    fn len(&self) -> usize {
        self.bytes.len()
    }

    fn get(&self, index: usize) -> Option<BitDepth> {
        self.bytes.get(index).copied().and_then(BitDepth::from_byte)
    }
}
