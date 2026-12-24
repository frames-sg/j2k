// SPDX-License-Identifier: MIT OR Apache-2.0

//! Writes bits as packet headers have them: after a byte of 0xFF, the next one
//! starts with a 0 (T.800 B.10.1).

use alloc::vec::Vec;

use crate::j2c::encode::allocation::{
    try_reserve_untracked_bounded, try_untracked_vec, BudgetedVec, EncodeAllocationLedger,
};
use crate::{EncodeError, EncodeResult};

/// Fallible bit sink used by checked packet-header encoders.
pub(crate) trait FallibleBitSink {
    fn try_put_bit(&mut self, bit: u32) -> EncodeResult<()>;
    fn try_put_bits(&mut self, value: u32, count: u8) -> EncodeResult<()>;
}

/// The byte under construction: bits go in most significant first, and the
/// byte after a 0xFF byte starts with a stuffed zero (T.800 B.10.1).
#[derive(Debug, Clone, Copy, Default)]
struct PartialByte {
    bits: u8,
    /// Bits in the byte so far, a stuffed zero included. Always below 8.
    filled: u32,
}

impl PartialByte {
    /// Bits that still fit.
    #[inline]
    const fn room(self) -> u32 {
        8 - self.filled
    }

    /// Add the `count` low bits of `bits`, at most [`Self::room`]. Returns the
    /// byte if that completes it.
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the byte has at most eight bits, and the masked bits fit in its room"
    )]
    fn add(&mut self, bits: u32, count: u32) -> Option<u8> {
        debug_assert!(count <= self.room());
        let byte = (u32::from(self.bits) << count | bits & ((1 << count) - 1)) as u8;
        self.filled += count;
        if self.filled < 8 {
            self.bits = byte;
            return None;
        }
        *self = Self {
            bits: 0,
            filled: u32::from(byte == 0xFF),
        };
        Some(byte)
    }

    /// The last byte, filled up with zeros. After a 0xFF byte that is a zero
    /// byte, because a header must not end in 0xFF.
    fn finish(&mut self) -> Option<u8> {
        if self.filled == 0 {
            return None;
        }
        self.add(0, self.room())
    }
}

/// Writes bits with the bit stuffing of B.10.1 into a growing buffer.
#[derive(Debug)]
pub(crate) struct StuffedBitWriter {
    bytes: Vec<u8>,
    bits: PartialByte,
    byte_limit: Option<usize>,
    allocation_error: Option<EncodeError>,
}

impl StuffedBitWriter {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::with_capacity(0).expect("test bit-writer allocation")
    }

    pub(crate) fn with_capacity(capacity: usize) -> EncodeResult<Self> {
        Ok(Self {
            bytes: try_untracked_vec(capacity, "raw Tier-1 segment output")?,
            bits: PartialByte::default(),
            byte_limit: None,
            allocation_error: None,
        })
    }

    pub(crate) fn with_byte_limit(payload_bytes: usize) -> EncodeResult<Self> {
        let mut writer = Self::with_capacity(payload_bytes.min(256))?;
        writer.byte_limit = Some(payload_bytes);
        Ok(writer)
    }

    /// Add the lowest bit of `bit`.
    #[inline]
    pub(crate) fn push_bit(&mut self, bit: u32) {
        if self.allocation_error.is_some() {
            return;
        }
        if let Some(byte) = self.bits.add(bit, 1) {
            self.try_push(byte);
        }
    }

    /// Add the lowest `count` bits of `value`, the highest of them first.
    #[cfg(test)]
    #[inline]
    pub(crate) fn push_bits(&mut self, value: u32, count: u8) {
        for position in (0..count).rev() {
            self.push_bit(value >> position);
        }
    }

    /// Start a new byte if one is begun, and add `value`, high byte first.
    #[cfg(test)]
    pub(crate) fn push_u16(&mut self, value: u16) {
        self.fill_last_byte();
        self.bytes.extend_from_slice(&value.to_be_bytes());
        self.bits = PartialByte::default();
    }

    /// Start a new byte if one is begun, and add 0xFF and `marker`.
    #[cfg(test)]
    pub(crate) fn push_marker(&mut self, marker: u8) {
        self.fill_last_byte();
        self.bytes.push(0xFF);
        self.bytes.push(marker);
        self.bits = PartialByte::default();
    }

    /// Fill the byte that is begun with zeros.
    pub(crate) fn fill_last_byte(&mut self) {
        if self.allocation_error.is_some() {
            return;
        }
        if let Some(byte) = self.bits.finish() {
            self.try_push(byte);
        }
    }

    /// Fill the last byte with zeros and return all bytes.
    #[cfg(test)]
    pub(crate) fn finish(self) -> Vec<u8> {
        self.finish_checked().expect("legacy bit-writer output")
    }

    pub(crate) fn finish_checked(mut self) -> EncodeResult<Vec<u8>> {
        self.fill_last_byte();
        if let Some(error) = self.allocation_error.take() {
            return Err(error);
        }
        Ok(self.bytes)
    }

    fn try_push(&mut self, byte: u8) {
        if self
            .byte_limit
            .is_some_and(|limit| self.bytes.len() >= limit)
        {
            self.allocation_error = Some(EncodeError::InternalInvariant {
                what: "raw Tier-1 writer exceeded its checked payload plan",
            });
            return;
        }
        let byte_limit = self.byte_limit.unwrap_or(usize::MAX);
        if let Err(error) = try_reserve_untracked_bounded(
            &mut self.bytes,
            1,
            byte_limit,
            "raw Tier-1 segment output",
        ) {
            self.allocation_error = Some(error);
            return;
        }
        self.bytes.push(byte);
    }
}

#[cfg(test)]
impl FallibleBitSink for StuffedBitWriter {
    #[inline]
    fn try_put_bit(&mut self, bit: u32) -> EncodeResult<()> {
        self.push_bit(bit);
        Ok(())
    }

    #[inline]
    fn try_put_bits(&mut self, value: u32, count: u8) -> EncodeResult<()> {
        self.push_bits(value, count);
        Ok(())
    }
}

/// Packet-header writer backed by one preplanned, fallibly allocated buffer.
///
/// Unlike [`StuffedBitWriter`], this type never grows its vector. Every write returns
/// a typed error if the packet header exceeds its checked plan.
#[derive(Debug)]
pub(crate) struct CheckedBitWriter<'a> {
    data: BudgetedVec<'a, u8>,
    bits: PartialByte,
    planned_bytes: usize,
}

impl<'a> CheckedBitWriter<'a> {
    pub(crate) fn try_with_capacity(
        allocations: &'a EncodeAllocationLedger,
        planned_bytes: usize,
        what: &'static str,
    ) -> EncodeResult<Self> {
        let data = allocations.try_vec_with_capacity(planned_bytes, what)?;
        Ok(Self {
            data,
            bits: PartialByte::default(),
            planned_bytes,
        })
    }

    #[inline]
    pub(crate) fn try_write_bit(&mut self, bit: u32) -> EncodeResult<()> {
        if let Some(byte) = self.bits.add(bit, 1) {
            self.try_push(byte)?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn try_write_bits(&mut self, value: u32, count: u8) -> EncodeResult<()> {
        let mut missing = u32::from(count);
        while missing > 0 {
            let step = missing.min(self.bits.room());
            missing -= step;
            // Bits above the 32 of `value` are zero.
            if let Some(byte) = self.bits.add(value.checked_shr(missing).unwrap_or(0), step) {
                self.try_push(byte)?;
            }
        }
        Ok(())
    }

    pub(crate) fn try_finish(mut self) -> EncodeResult<BudgetedVec<'a, u8>> {
        if let Some(byte) = self.bits.finish() {
            self.try_push(byte)?;
        }
        Ok(self.data)
    }

    fn try_push(&mut self, byte: u8) -> EncodeResult<()> {
        if self.data.len() >= self.planned_bytes || self.data.len() >= self.data.capacity() {
            return Err(EncodeError::InternalInvariant {
                what: "packet header exceeded its checked bit-writer plan",
            });
        }
        self.data.try_push(byte)
    }
}

impl FallibleBitSink for CheckedBitWriter<'_> {
    #[inline]
    fn try_put_bit(&mut self, bit: u32) -> EncodeResult<()> {
        Self::try_write_bit(self, bit)
    }

    #[inline]
    fn try_put_bits(&mut self, value: u32, count: u8) -> EncodeResult<()> {
        Self::try_write_bits(self, value, count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn bits_fill_bytes_from_the_top() {
        for (fields, bytes) in [
            (&[(0b1011_0011, 8)][..], &[0b1011_0011][..]),
            (&[(0b101, 3), (0b1_1001, 5)], &[0b1011_1001]),
            (&[(1, 1), (0, 1), (0b11, 2)], &[0b1011_0000]),
            // The byte after 0xFF starts with a stuffed 0.
            (&[(0xFF, 8), (0b101_0101, 7)], &[0xFF, 0b0101_0101]),
            (
                &[(0x1FF, 9), (0, 6), (1, 1)],
                &[0xFF, 0b0100_0000, 0b1000_0000],
            ),
        ] {
            let mut writer = StuffedBitWriter::new();
            for &(value, count) in fields {
                writer.push_bits(value, count);
            }
            assert_eq!(writer.finish(), bytes, "{fields:?}");
        }
    }

    #[test]
    fn test_trailing_ff_is_followed_by_stuffed_zero_byte() {
        let mut w = StuffedBitWriter::new();
        w.push_bits(0xFF, 8);

        assert_eq!(w.finish(), vec![0xFF, 0x00]);
    }

    #[test]
    fn markers_and_words_start_a_new_byte() {
        let mut writer = StuffedBitWriter::new();
        writer.push_marker(0x51);
        writer.push_u16(0x1234);
        writer.push_bit(1);
        writer.push_u16(0x5678);
        assert_eq!(writer.finish(), [0xFF, 0x51, 0x12, 0x34, 0x80, 0x56, 0x78]);
    }
}
