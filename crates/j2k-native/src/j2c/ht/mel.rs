// SPDX-License-Identifier: MIT OR Apache-2.0

//! The MEL decoder of 7.1.3 and 7.3.3, many symbols at a time.

use crate::j2c::ht::tables::{
    MEL_BITS, MEL_COUNT_SHIFT, MEL_NEXT_SHIFT, MEL_STEPS, MEL_USED_SHIFT,
};

pub(crate) struct Mel<'a> {
    /// The suffix of the cleanup segment, as far as it has not been read.
    data: &'a [u8],
    /// Bits of the bit-stream, the next one on top.
    bits: u64,
    count: u32,
    last: u8,
    /// Where the entries for `MEL_k` begin.
    state: usize,
}

impl<'a> Mel<'a> {
    pub(crate) fn new(suffix: &'a [u8]) -> Self {
        Mel {
            data: suffix,
            bits: 0,
            count: 0,
            last: 0,
            state: 0,
        }
    }

    /// importMELBit, whole bytes at a time. After the last byte it delivers 0xFF.
    fn read(&mut self) {
        while self.count <= 56 {
            // The last twelve bits hold the suffix length and count as ones (modDcup).
            let byte = match *self.data {
                [byte, _, _, ..] => byte,
                [byte, _] => byte | 0x0F,
                _ => 0xFF,
            };
            self.data = self.data.get(1..).unwrap_or(&[]);
            let new = if self.last == 0xFF { 7 } else { 8 };
            self.count += new;
            self.bits |= u64::from(byte & (0xFF >> (8 - new))) << (64 - self.count);
            self.last = byte;
        }
    }

    /// Adds symbols to `symbols`, which has the next one in the lowest bit and a 1 above the
    /// last one. There are 32 to 63 afterwards.
    ///
    /// This is not inlined, because it would take registers away from the loop it is used in.
    #[inline(never)]
    pub(crate) fn fill(&mut self, symbols: u64) -> u64 {
        let mut count = (symbols | 1).ilog2();
        let mut symbols = symbols & !(1 << count);
        while count < 32 {
            if self.count < MEL_BITS {
                self.read();
            }
            // `state` is a multiple of 64 and at most 12 * 64.
            let index = self.state | (self.bits >> (64 - MEL_BITS)) as usize;
            let step = MEL_STEPS[index % MEL_STEPS.len()];
            symbols |= (step & 0xFFFF_FFFF) << count;
            count += (step >> MEL_COUNT_SHIFT) as u32 & 63;
            let used = (step >> MEL_USED_SHIFT) as u32 & 7;
            self.bits <<= used;
            self.count -= used;
            self.state = (step >> MEL_NEXT_SHIFT) as usize;
        }
        symbols | 1 << count
    }
}
