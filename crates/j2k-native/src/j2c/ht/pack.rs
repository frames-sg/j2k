// SPDX-License-Identifier: MIT OR Apache-2.0

//! Writing bit-streams, and turning them into byte-streams with stuffed bits (F.4).
//!
//! The coder writes plain bit-streams first, and the bits are stuffed in bulk afterwards. That
//! is the reverse of `unstuff`.

use crate::j2c::ht::lanes::Lanes;
use crate::j2c::ht::memory::Bits;
use crate::j2c::ht::unstuff::first_ff_byte;

/// Appends to a bit-stream, first bit lowest.
#[derive(Clone, Copy, Default)]
pub(crate) struct Writer {
    /// Bits that do not fill a byte yet.
    word: u64,
    count: u32,
    at: usize,
}

impl Writer {
    /// Appends up to 56 bits. There must not be others above them.
    #[inline(always)]
    pub(crate) fn append<B: Bits + ?Sized>(&mut self, buffer: &mut B, bits: u64, length: u32) {
        self.word |= bits << (self.count & 0x3F);
        buffer.store(self.at, self.word);
        let count = self.count + length;
        self.at += (count >> 3) as usize;
        // By whole bytes.
        self.word >>= count & 0x38;
        self.count = count & 7;
    }

    /// Writes what is left, with zeros after it, and returns the number of bits.
    pub(crate) fn finish<B: Bits + ?Sized>(self, buffer: &mut B) -> usize {
        let at = buffer.place(self.at);
        let buffer = buffer.as_mut();
        buffer[at..at + 48].fill(0);
        buffer[at] = self.word as u8;
        8 * at + self.count as usize
    }
}

/// The end of a byte-stream: bits that do not fill a byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rest {
    pub(crate) bits: u8,
    pub(crate) count: u32,
    /// How many bits the byte takes: 7 or 8.
    pub(crate) most: u32,
}

/// Bits from any place, at least 57.
#[inline(always)]
fn bits_at(buffer: &[u8], at: usize) -> u64 {
    let mut word = [0; 8];
    word.copy_from_slice(&buffer[at / 8..at / 8 + 8]);
    u64::from_le_bytes(word) >> (at % 8)
}

/// Stuffs a bit-stream that is read forward: a byte after 0xFF takes only seven bits
/// (emitMagSgnBits and emitSPBit). Returns the number of whole bytes, and the rest.
#[inline(always)]
pub(crate) fn stuff_forward<L: Lanes>(
    l: L,
    buffer: &[u8],
    length: usize,
    out: &mut [u8],
) -> (usize, Rest) {
    let mut from = 0;
    let mut to = 0;
    let mut most = 8;
    while length - from >= most {
        if most == 7 {
            out[to] = bits_at(buffer, from) as u8 & 0x7F;
            to += 1;
            from += 7;
            most = 8;
            continue;
        }
        // Up to the next 0xFF everything is shifted by the same distance.
        let whole = (length - from) / 8;
        let block = buffer[from / 8..].first_chunk::<33>();
        let target = out[to..].first_chunk_mut::<32>();
        let (Some(block), Some(target)) = (block, target) else {
            break;
        };
        let mut count = 32;
        if l.unaligned_block(block, (from % 8) as u32, target) {
            count = first_ff_byte(target) + 1;
        }
        let count = count.min(whole);
        to += count;
        from += 8 * count;
        most = if out[to - 1] == 0xFF { 7 } else { 8 };
    }
    let count = length - from;
    let bits = bits_at(buffer, from) as u8 & ((1u32 << count) - 1) as u8;
    (
        to,
        Rest {
            bits,
            count: count as u32,
            most: most as u32,
        },
    )
}

/// Stuffs a bit-stream that is read backward (emitVLCBits and emitMRBit): a byte whose
/// lower seven bits are all 1 takes no more if the one before is greater than 0x8F, which the
/// byte before the first one is taken to be. The bytes are in the order in which they are
/// read. Returns the number of whole bytes, and the rest.
#[inline(always)]
pub(crate) fn stuff_backward(buffer: &[u8], length: usize, out: &mut [u8]) -> (usize, Rest) {
    const LOW_7: u64 = 0x7F_7F7F_7F7F_7F7F;
    const ONES: u64 = 0x01_0101_0101_0101;
    let mut from = 0;
    let mut to = 0;
    let mut last = 0xFFu8;
    while from < length {
        let bits = bits_at(buffer, from);
        // Seven bytes at a time, unless one of them has its lower seven bits set.
        if length - from >= 56 && ((bits & LOW_7) + ONES) & (ONES << 7) == 0 {
            let Some(target) = out[to..].first_chunk_mut() else {
                break;
            };
            *target = bits.to_le_bytes();
            to += 7;
            from += 56;
            last = (bits >> 48) as u8;
            continue;
        }
        let most = if last > 0x8F && bits as u8 & 0x7F == 0x7F {
            7
        } else {
            8
        };
        if length - from < most {
            break;
        }
        last = bits as u8 & (0xFF >> (8 - most));
        out[to] = last;
        to += 1;
        from += most;
    }
    let count = length - from;
    let bits = bits_at(buffer, from) as u8 & ((1u32 << count) - 1) as u8;
    (
        to,
        Rest {
            bits,
            count: count as u32,
            most: 8,
        },
    )
}

/// Collects the MEL byte-stream.
#[derive(Clone, Copy)]
pub(crate) struct MelWriter {
    /// Bits that do not fill a byte yet, the last one lowest.
    bits: u32,
    count: u32,
    most: u32,
    pub(crate) length: usize,
    /// `MEL_k` and `MEL_run` of encodeMEL.
    k: usize,
    run: u32,
}

/// Room for the MEL byte-stream.
pub(crate) const MEL_BYTES: usize = 512;

/// The most MEL symbols of a block: 1230 quads and the 205 pairs in the first row, for 819 by 5
/// samples.
#[cfg(test)]
const MOST_SYMBOLS: usize = 1435;

// Two bytes for each 15 bits are enough with stuffing, and `join` adds one byte.
#[cfg(test)]
const _: () = assert!(most_mel_bits(MOST_SYMBOLS).div_ceil(15) * 2 + 1 < MEL_BYTES);

/// The length of the longest code for so many MEL symbols.
#[cfg(test)]
const fn most_mel_bits(symbols: usize) -> usize {
    // For the symbols so far and `MEL_k`: 1 more than the most bits, or 0 if that can not be. No
    // code is for more than 32 symbols, so 64 rows can be used again and again.
    let mut most = [[0; 13]; 64];
    most[0][0] = 1;
    let mut longest = 0;
    let mut at = 0;
    while at <= symbols {
        let mut k = 0;
        while k < 13 {
            let e = crate::j2c::ht::tables::MEL_E[k] as usize;
            let bits = most[at % 64][k];
            most[at % 64][k] = 0;
            if bits > longest {
                longest = bits;
            }
            if bits > 0 {
                // Either `run` symbols 0 and a symbol 1, or a whole run of symbols 0.
                let mut run = 0;
                while run <= 1 << e {
                    let whole = run == 1 << e;
                    let to = if whole { at + run } else { at + run + 1 };
                    let after = if whole { k + 1 } else { k.saturating_sub(1) };
                    let after = if after > 12 { 12 } else { after };
                    let bits = if whole { bits + 1 } else { bits + 1 + e };
                    if to <= symbols && most[to % 64][after] < bits {
                        most[to % 64][after] = bits;
                    }
                    run += 1;
                }
            }
            k += 1;
        }
        at += 1;
    }
    // `longest` is 1 too much, which is the bit for a last run that is not whole.
    longest
}

impl MelWriter {
    pub(crate) const fn new() -> Self {
        Self {
            bits: 0,
            count: 0,
            most: 8,
            length: 0,
            k: 0,
            run: 0,
        }
    }

    /// emitMELBit for up to six bits, the first one on top.
    #[inline(always)]
    fn put(&mut self, out: &mut [u8; MEL_BYTES], bits: u32, count: u32) {
        self.bits = self.bits << count | bits;
        self.count += count;
        if self.count >= self.most {
            self.count -= self.most;
            let byte = (self.bits >> self.count) as u8;
            self.bits &= (1 << self.count) - 1;
            out[self.length % MEL_BYTES] = byte;
            self.length += 1;
            self.most = if byte == 0xFF { 7 } else { 8 };
        }
    }

    /// encodeMEL for `count` symbols, the first one lowest. There must not be 1 bits above
    /// them.
    #[inline(never)]
    pub(crate) fn encode(&mut self, out: &mut [u8; MEL_BYTES], mut symbols: u64, mut count: u32) {
        loop {
            let zeros = symbols.trailing_zeros().min(count);
            self.run += zeros;
            let mut e = u32::from(crate::j2c::ht::tables::MEL_E[self.k]);
            while self.run >= 1 << e {
                self.put(out, 1, 1);
                self.run -= 1 << e;
                self.k = (self.k + 1).min(12);
                e = u32::from(crate::j2c::ht::tables::MEL_E[self.k]);
            }
            if zeros == count {
                return;
            }
            // A 0, then the length of the run.
            self.put(out, self.run, 1 + e);
            self.run = 0;
            self.k = self.k.saturating_sub(1);
            symbols >>= zeros;
            symbols >>= 1;
            count -= zeros + 1;
        }
    }

    /// termMEL. The rest has its first bit on top of the byte.
    pub(crate) fn finish(&mut self, out: &mut [u8; MEL_BYTES]) -> Rest {
        if self.run > 0 {
            self.put(out, 1, 1);
        }
        let empty = self.most - self.count;
        Rest {
            bits: (self.bits << empty) as u8,
            count: self.count,
            most: self.most,
        }
    }
}
