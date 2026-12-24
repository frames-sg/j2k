// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cursor over codestream bytes that also reads the bits of packet headers.

use crate::error::{MarkerError, Result};
use alloc::sync::Arc;
use core::fmt::Debug;
use core::sync::atomic::{AtomicBool, Ordering};

/// Reads whole bytes of the codestream, and between them the bits of
/// packet headers with bit stuffing (B.10.1).
#[derive(Debug, Clone)]
pub(crate) struct BitCursor<'a> {
    bytes: &'a [u8],
    /// How many of them were read.
    taken: usize,
    /// The byte that bits are being read from.
    held: u8,
    /// Bits of `held` still unread.
    left: u32,
    stop_flag: Option<Arc<AtomicBool>>,
}

impl<'a> BitCursor<'a> {
    #[inline]
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self::with_stop_flag(bytes, None)
    }

    pub(crate) fn with_stop_flag(bytes: &'a [u8], stop_flag: Option<Arc<AtomicBool>>) -> Self {
        Self {
            bytes,
            taken: 0,
            held: 0,
            left: 0,
            stop_flag,
        }
    }

    /// A reader over other bytes that stops with this one.
    pub(crate) fn over_other_bytes(&self, bytes: &'a [u8]) -> Self {
        Self::with_stop_flag(bytes, self.stop_flag.clone())
    }

    /// Fails if the stop flag is set.
    pub(crate) fn check_stop_flag(&self) -> Result<()> {
        match &self.stop_flag {
            Some(cancelled) if cancelled.load(Ordering::Relaxed) => {
                Err(crate::DecodingError::Cancelled.into())
            }
            _ => Ok(()),
        }
    }

    /// Leave a byte whose bits were read in part. After a 0xFF byte that is
    /// the byte with the stuffed bit, so a packet header ends behind it.
    #[inline]
    pub(crate) fn leave_partial_byte(&mut self) {
        self.left = 0;
    }

    /// The byte the cursor stands on, counted from the start of the data.
    #[inline]
    pub(crate) fn byte_position(&self) -> usize {
        self.taken - usize::from(self.left != 0)
    }

    #[inline]
    pub(crate) fn all_read(&self) -> bool {
        self.byte_position() == self.bytes.len()
    }

    /// Everything from the cursor on.
    #[inline]
    pub(crate) fn remaining_bytes(&self) -> Option<&'a [u8]> {
        self.bytes.get(self.byte_position()..)
    }

    /// The next `count` bytes without taking them.
    #[inline]
    pub(crate) fn peek_bytes(&self, count: usize) -> Option<&'a [u8]> {
        self.remaining_bytes()?.get(..count)
    }

    /// The next `count` bytes. `None`, taking nothing, if there are fewer.
    #[inline]
    pub(crate) fn take_bytes(&mut self, count: usize) -> Option<&'a [u8]> {
        debug_assert_eq!(self.left, 0, "byte read inside a byte");
        let bytes = self.peek_bytes(count)?;
        self.taken += count;
        Some(bytes)
    }

    #[inline]
    pub(crate) fn pass_over(&mut self, count: usize) -> Option<()> {
        self.take_bytes(count)?;
        Some(())
    }

    #[inline]
    fn read_array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take_bytes(N)?.try_into().ok()
    }

    #[inline]
    pub(crate) fn take_u16(&mut self) -> Option<u16> {
        self.read_array().map(u16::from_be_bytes)
    }

    /// The code of the marker at the cursor, which moves behind it.
    #[inline]
    pub(crate) fn take_marker(&mut self) -> Result<u8> {
        self.check_stop_flag()?;
        let Some(&[0xFF, code]) = self.peek_bytes(2) else {
            return Err(MarkerError::Invalid.into());
        };
        self.taken += 2;
        Ok(code)
    }

    /// The code of the marker that comes next, if one does.
    #[inline]
    pub(crate) fn peek_marker(&self) -> Option<u8> {
        match self.peek_bytes(2) {
            Some(&[0xFF, code]) => Some(code),
            _ => None,
        }
    }

    /// Read `count` packet-header bits as a number, of which the low 32 bits
    /// are kept. `None` if the data ends or a stuffed bit is not zero.
    ///
    /// The zero bit stuffed after a 0xFF byte is taken together with that
    /// byte's last bit, so a header that ends there has consumed it.
    #[inline]
    pub(crate) fn take_header_bits(&mut self, count: u8) -> Option<u32> {
        let mut value = 0_u32;
        let mut missing = u32::from(count);
        while missing > 0 {
            if self.left == 0 {
                self.held = self.next_byte()?;
                self.left = 8;
            }
            let step = missing.min(self.left);
            missing -= step;
            self.left -= step;
            let bits = (u32::from(self.held) >> self.left) & ((1 << step) - 1);
            value = (value << step) | bits;
            if self.left == 0 && self.held == 0xFF {
                self.held = self.next_byte().filter(|&byte| byte <= 0x7F)?;
                self.left = 7;
            }
        }
        Some(value)
    }

    #[inline]
    fn next_byte(&mut self) -> Option<u8> {
        let byte = *self.bytes.get(self.taken)?;
        self.taken += 1;
        Some(byte)
    }

    #[cfg(test)]
    pub(crate) fn peek_header_bits(&self, count: u8) -> Option<u32> {
        self.clone().take_header_bits(count)
    }
}

#[cfg(test)]
mod tests {
    use super::BitCursor;
    use crate::{DecodeError, MarkerError};

    #[test]
    fn stuffing_check_at_eof_returns_none_instead_of_panicking() {
        assert_eq!(BitCursor::new(&[]).take_header_bits(1), None);

        let mut reader = BitCursor::new(&[0xff]);
        assert_eq!(reader.take_header_bits(7), Some(0x7f));
        assert_eq!(reader.take_header_bits(1), None);
        assert_eq!(reader.take_header_bits(1), None);
    }

    /// Packet-header bits one at a time, straight from B.10.1.
    struct OneBitAtATime<'a> {
        data: &'a [u8],
        position: usize,
    }

    impl OneBitAtATime<'_> {
        fn raw_bit(&mut self) -> Option<u32> {
            let byte = *self.data.get(self.position / 8)?;
            let bit = byte >> (7 - self.position % 8) & 1;
            self.position += 1;
            Some(u32::from(bit))
        }

        fn read(&mut self, count: u8) -> Option<u32> {
            let mut value = 0_u32;
            for _ in 0..count {
                let ends_ff = self.position % 8 == 7 && self.data[self.position / 8] == 0xff;
                value = value << 1 | self.raw_bit()?;
                if ends_ff && self.raw_bit()? != 0 {
                    return None;
                }
            }
            Some(value)
        }
    }

    #[test]
    fn stuffed_reads_match_one_bit_at_a_time_reads() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2000 {
            let len = usize::try_from(next() % 24).expect("small length");
            let data: alloc::vec::Vec<u8> = (0..len)
                .map(|_| match next() % 4 {
                    0 => 0xff,
                    1 => 0x7f,
                    _ => u8::try_from(next() >> 56).expect("top byte"),
                })
                .collect();
            let mut fast = BitCursor::new(&data);
            let mut reference = OneBitAtATime {
                data: &data,
                position: 0,
            };
            loop {
                let bits = u8::try_from(next() % 40).expect("small width");
                let (a, b) = (fast.take_header_bits(bits), reference.read(bits));
                assert_eq!(a, b, "{data:02x?} width {bits}");
                if a.is_none() {
                    break;
                }
                assert_eq!(fast.byte_position(), reference.position / 8);
                assert_eq!((8 - fast.left as usize) % 8, reference.position % 8);
            }
        }
    }

    #[test]
    fn truncated_marker_returns_error_instead_of_panicking() {
        let mut reader = BitCursor::new(&[0xff]);

        assert_eq!(
            reader.take_marker(),
            Err(DecodeError::Marker(MarkerError::Invalid))
        );
    }
}
