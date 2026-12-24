// SPDX-License-Identifier: MIT OR Apache-2.0

//! Raw bits of the selective arithmetic coding bypass, D.6.

use alloc::vec::Vec;

use crate::j2c::block::Error;

/// Finds the first 0xFF byte that the bit stuffing of D.6 cannot have written:
/// the next byte has its top bit set, or there is none. Returns how many bits a
/// reader has taken when it has taken the last one of that byte.
fn bits_to_invalid_stuffing(data: &[u8]) -> Option<u64> {
    let mut bits = 0;
    let mut width = 8;
    for (at, &byte) in data.iter().enumerate() {
        bits += width;
        width = 8;
        if byte == 0xFF {
            if data.get(at + 1).is_none_or(|&next| next > 0x7F) {
                return Some(bits);
            }
            width = 7;
        }
    }
    None
}

/// Reads bits and skips the one after every 0xFF byte. After the end of the data
/// it supplies the 0xFF bytes of D.4.1, all of whose bits are 1.
pub(crate) struct RawReader<'a> {
    data: &'a [u8],
    next: usize,
    /// Bits read ahead, the next one at the top.
    ahead: u64,
    count: u32,
    /// All bits read ahead so far, including those taken since.
    total: u64,
}

impl<'a> RawReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            next: 0,
            ahead: 0,
            count: 0,
            total: 0,
        }
    }

    /// Whether the last bit of a 0xFF byte has been taken that is not followed by
    /// a stuffed zero bit.
    pub(crate) fn passed_invalid_stuffing(&self) -> bool {
        let taken = self.total - u64::from(self.count);
        bits_to_invalid_stuffing(self.data).is_some_and(|bits| bits <= taken)
    }

    #[inline(always)]
    pub(crate) fn bit(&mut self) -> u64 {
        if self.count == 0 {
            (self.ahead, self.count, self.next) = read_ahead(self.data, self.next);
            self.total += u64::from(self.count);
        }
        let bit = self.ahead >> 63;
        self.ahead <<= 1;
        self.count -= 1;
        bit
    }
}

/// Reads whole bytes as long as they fit into 64 bits. Returns the bits, their
/// number, which is not 0, and the position of the next byte.
#[cold]
#[inline(never)]
fn read_ahead(data: &[u8], mut next: usize) -> (u64, u32, usize) {
    let mut bits = 0;
    let mut count = 0;
    let mut after_ff = next
        .checked_sub(1)
        .and_then(|last| data.get(last))
        .is_some_and(|&byte| byte == 0xFF);
    while count + 8 <= u64::BITS {
        let Some(&byte) = data.get(next) else {
            // Only 1 bits follow.
            return (bits | u64::MAX >> count, u64::BITS, next);
        };
        // The bit after 0xFF is shifted out at the top.
        let (aligned, width) = if after_ff { (byte << 1, 7) } else { (byte, 8) };
        bits |= u64::from(aligned) << 56 >> count;
        count += width;
        after_ff = byte == 0xFF;
        next += 1;
    }
    (bits, count, next)
}

/// Packs bits into bytes and stuffs a zero bit after every 0xFF byte. Appends to
/// a buffer that is passed to each call.
#[derive(Default)]
pub(crate) struct RawWriter {
    byte: u8,
    /// Bits in `byte`, below 8.
    count: u32,
}

impl RawWriter {
    #[inline]
    pub(crate) fn push(&mut self, bit: u64, out: &mut Vec<u8>) -> Result<(), Error> {
        self.byte = self.byte << 1 | (bit & 1) as u8;
        self.count += 1;
        if self.count == 8 {
            out.try_reserve(1)?;
            out.push(self.byte);
            // The stuffed zero bit after 0xFF.
            self.count = u32::from(self.byte == 0xFF);
            self.byte = 0;
        }
        Ok(())
    }

    /// Completes the last byte. Unused bits are filled with 0, 1, 0, ... if
    /// `predictable`, else with zeros. After a final 0xFF, one more byte follows
    /// that has only the stuffed bit and the fill (D.6, NOTE 2).
    pub(crate) fn finish(mut self, predictable: bool, out: &mut Vec<u8>) -> Result<(), Error> {
        let mut fill = 0;
        while self.count != 0 {
            self.push(fill, out)?;
            fill ^= u64::from(predictable);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{RawReader, RawWriter};

    fn pack(bits: &[u64], predictable: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let mut writer = RawWriter::default();
        for &bit in bits {
            writer.push(bit, &mut out).unwrap();
        }
        writer.finish(predictable, &mut out).unwrap();
        out
    }

    #[test]
    fn padding_follows_d6() {
        assert_eq!(pack(&[], true), [0_u8; 0]);
        assert_eq!(pack(&[1, 1, 1], false), [0b1110_0000]);
        assert_eq!(
            pack(&[1, 1, 1], true),
            [0b1110_1010 & 0b1110_0000 | 0b0_1010]
        );
        assert_eq!(pack(&[1, 1, 1, 1], true), [0b1111_0101]);
        // A final 0xFF is followed by the stuffed bit and the fill.
        assert_eq!(pack(&[1; 8], false), [0xFF, 0x00]);
        assert_eq!(pack(&[1; 8], true), [0xFF, 0b0010_1010]);
        // Seven more bits fit after 0xFF.
        assert_eq!(pack(&[1; 15], false), [0xFF, 0x7F]);
        assert_eq!(pack(&[1; 15], true), [0xFF, 0x7F]);
        assert_eq!(pack(&[1; 16], false), [0xFF, 0x7F, 0x80]);
    }

    #[test]
    fn reader_undoes_the_stuffing() {
        for len in 0..200 {
            for pattern in 0..16u64 {
                let bits: Vec<u64> = (0..len).map(|at| u64::from(at % 16 != pattern)).collect();
                for predictable in [false, true] {
                    let data = pack(&bits, predictable);
                    assert_ne!(data.last(), Some(&0xFF));
                    let mut reader = RawReader::new(&data);
                    for (at, &bit) in bits.iter().enumerate() {
                        assert_eq!(reader.bit(), bit, "{len} {pattern} {at}");
                    }
                    // Also after more bits than there are.
                    assert!(!reader.passed_invalid_stuffing());
                    (0..200).for_each(|_| _ = reader.bit());
                    assert!(!reader.passed_invalid_stuffing());
                }
            }
        }
    }

    #[test]
    fn bits_after_the_end_are_ones() {
        let mut reader = RawReader::new(&[0x00]);
        assert_eq!((0..8).map(|_| reader.bit()).sum::<u64>(), 0);
        assert_eq!((0..300).map(|_| reader.bit()).sum::<u64>(), 300);
    }

    /// Takes bits until invalid stuffing is reported and returns their number.
    fn bits_until_invalid(data: &[u8]) -> Option<usize> {
        let mut reader = RawReader::new(data);
        assert!(!reader.passed_invalid_stuffing());
        (1..=8 * data.len() + 200).find(|_| {
            reader.bit();
            reader.passed_invalid_stuffing()
        })
    }

    #[test]
    fn invalid_stuffing_counts_from_the_last_bit_of_ff() {
        assert_eq!(bits_until_invalid(&[]), None);
        assert_eq!(bits_until_invalid(&[0x80, 0xFE, 0x90]), None);
        assert_eq!(bits_until_invalid(&[0xFF, 0x7F, 0xFF, 0x00]), None);
        assert_eq!(bits_until_invalid(&[0xFF]), Some(8));
        assert_eq!(bits_until_invalid(&[0x00, 0xFF]), Some(16));
        assert_eq!(bits_until_invalid(&[0x00, 0xFF, 0x80]), Some(16));
        assert_eq!(bits_until_invalid(&[0xFF, 0xFF, 0x00]), Some(8));
        // The byte after a valid 0xFF has seven bits.
        assert_eq!(
            bits_until_invalid(&[0xFF, 0x00, 0xFF, 0x90]),
            Some(8 + 7 + 8)
        );
        assert_eq!(
            bits_until_invalid(&[0xFF, 0x00, 0xFF, 0x10, 0xFF]),
            Some(38)
        );
        // Across several reads, and only the first one counts.
        let mut long = [0x55; 40];
        long[30..33].copy_from_slice(&[0xFF, 0x81, 0xFF]);
        assert_eq!(bits_until_invalid(&long), Some(31 * 8));
    }
}
