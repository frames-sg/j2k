// SPDX-License-Identifier: MIT OR Apache-2.0

//! Turning the byte-streams of 7.1 into plain bit-streams, first bit lowest, in bulk.
//!
//! Afterwards any number of bits can be read from any place with one unaligned load. The top
//! bit of a byte after 0xFF is dropped without a look at it.

use crate::j2c::ht::lanes::Lanes;
use crate::j2c::ht::memory::MARGIN;

/// Room for a backward bit-stream. The VLC bits of a quad are 15 at most, which makes 2307 bytes
/// for the 1230 quads that a block can have.
pub(crate) const BACKWARD_BYTES: usize = 1 << 12;
pub(crate) type BackwardBuffer = [u8; BACKWARD_BYTES + 32];

/// So many bytes of a backward byte-stream have more bits than any block needs.
const MOST_BACKWARD: usize = 3072;

/// Finds bytes of 0xFF: the lowest bit that is set is the top bit of the first one.
#[inline(always)]
fn ff_bytes(word: u64) -> u64 {
    (!word).wrapping_sub(0x0101_0101_0101_0101) & word & 0x8080_8080_8080_8080
}

#[inline(always)]
fn word_at(bytes: &[u8], at: usize) -> u64 {
    let mut word = [0; 8];
    word.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(word)
}

/// The bit-stream of a byte-stream that is read forward: `MagSgn` (7.1.2) or `SigProp` (7.1.5).
/// The bit in the most significant position after a byte 0xFF is stuffed.
#[derive(Clone, Copy)]
pub(crate) struct Forward {
    /// Number of bits written.
    pub(crate) bits: usize,
    /// The bits below `bits` in the byte that is not complete.
    pending: u8,
    last: u8,
}

impl Forward {
    #[inline(always)]
    pub(crate) fn new<L: Lanes>(l: L, data: &[u8], out: &mut [u8]) -> Self {
        let mut f = Self {
            bits: 0,
            pending: 0,
            last: 0,
        };
        // Blocks of 33 bytes, so all but the last 32 bytes can be taken from `data` itself.
        let done = f.append(l, data, data.len().saturating_sub(32), data.len(), out);
        let rest = &data[done..];
        if rest.len() <= 32 {
            let mut padded = [0; 65];
            padded[..rest.len()].copy_from_slice(rest);
            f.append(l, &padded, rest.len(), rest.len(), out);
        }
        f
    }

    /// Fills up the buffer with `byte`, which has to be 0 or 0xFF, after the last bit: all of
    /// it, or 16 bytes, which is more than a proper bit-stream needs. Returns the number of bits
    /// that are right then.
    #[inline(always)]
    pub(crate) fn fill(self, byte: u8, all: bool, out: &mut [u8]) -> usize {
        let at = self.bits / 8;
        out[at] = self.pending | byte << (self.bits % 8);
        if all {
            out[at + 1..].fill(byte);
            return usize::MAX;
        }
        out[at + 1..][..16].fill(byte);
        8 * (at + 17)
    }

    /// Appends the bytes of `data` up to `end`, or some more, but none from `stop` on.
    /// Returns how many. There have to be 32 bytes after `end`.
    #[inline(always)]
    fn append<L: Lanes>(
        &mut self,
        l: L,
        data: &[u8],
        end: usize,
        stop: usize,
        out: &mut [u8],
    ) -> usize {
        let most = out.len() - MARGIN;
        let mut i = 0;
        while i < end && self.bits < 8 * most {
            let shift = (self.bits % 8) as u32;
            let at = self.bits / 8;
            if self.last == 0xFF {
                self.last = data[i];
                let both = u32::from(self.pending) | u32::from(self.last & 0x7F) << shift;
                out[at] = both as u8;
                self.pending = (if shift == 0 { both } else { both >> 8 }) as u8;
                self.bits += 7;
                i += 1;
                continue;
            }
            // From here to the next 0xFF all bytes are shifted by the same distance.
            out[at] = self.pending | data[i] << shift;
            let start = i;
            let mut to = &mut out[at + 1..most + 64];
            while i < end {
                let from = data[i..].first_chunk::<33>();
                let block = core::mem::take(&mut to).split_first_chunk_mut::<32>();
                let (Some(from), Some((block, rest))) = (from, block) else {
                    break;
                };
                if l.shift_block(from, shift, block) {
                    i += first_ff_byte(from) + 1;
                    break;
                }
                i += 32;
                to = rest;
            }
            i = i.min(stop);
            self.bits += 8 * (i - start);
            self.last = data[i - 1];
            self.pending = (u32::from(self.last) << shift >> 8) as u8;
        }
        i
    }
}

/// Place of the first 0xFF among the first 32 bytes, which have one.
#[inline(always)]
pub(crate) fn first_ff_byte(bytes: &[u8]) -> usize {
    for k in 0..4 {
        let found = ff_bytes(word_at(bytes, 8 * k));
        if found != 0 {
            return 8 * k + found.trailing_zeros() as usize / 8;
        }
    }
    31
}

/// The bit-stream of a byte-stream that is read backward: VLC (7.1.4) or `MagRef` (7.1.6). A
/// byte has a stuffed bit at the top if its other bits are all 1 and the byte read before it
/// is greater than 0x8F.
pub(crate) struct Backward {
    /// Up to seven bits that do not fill a byte yet, and their number.
    pending: u64,
    count: u32,
    last: u8,
    /// Number of bytes written.
    at: usize,
}

impl Backward {
    /// `start` has the first bits and their number, `last` the byte they come from. After the
    /// last bit there are zeros: in all of the buffer, or in 16 bytes. Returns the number of bits
    /// that are right then.
    #[inline(always)]
    pub(crate) fn bits(
        start: (u8, u32),
        last: u8,
        data: &[u8],
        all: bool,
        out: &mut BackwardBuffer,
    ) -> usize {
        let mut b = Self {
            pending: u64::from(start.0),
            count: start.1,
            last,
            at: 0,
        };
        let data = &data[data.len().saturating_sub(MOST_BACKWARD)..];
        let (head, words) = data.as_rchunks::<8>();
        for bytes in words.iter().rev() {
            let word = u64::from_be_bytes(*bytes);
            // Does one of the bytes have its lower seven bits set?
            let carries = (word & 0x7F7F_7F7F_7F7F_7F7F) + 0x0101_0101_0101_0101;
            if carries & 0x8080_8080_8080_8080 != 0 {
                b.append(bytes, out);
            } else {
                b.pending |= word << b.count;
                out[b.at..b.at + 8].copy_from_slice(&b.pending.to_le_bytes());
                b.at += 8;
                b.pending = word >> 1 >> (63 - b.count);
                b.last = bytes[0];
            }
        }
        b.append(head, out);
        out[b.at] = b.pending as u8;
        if all {
            out[b.at + 1..].fill(0);
            return usize::MAX;
        }
        out[b.at + 1..][..16].fill(0);
        8 * (b.at + 17)
    }

    #[inline(always)]
    fn append(&mut self, bytes: &[u8], out: &mut BackwardBuffer) {
        for &byte in bytes.iter().rev() {
            let new = if self.last > 0x8F && byte & 0x7F == 0x7F {
                7
            } else {
                8
            };
            self.pending |= u64::from(byte & (0xFF >> (8 - new))) << self.count;
            self.count += new;
            self.last = byte;
            if self.count >= 8 {
                out[self.at] = self.pending as u8;
                self.at += 1;
                self.pending >>= 8;
                self.count -= 8;
            }
        }
    }
}
