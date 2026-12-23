// SPDX-License-Identifier: MIT OR Apache-2.0

//! How much memory a coder needs, and the buffers for bit-streams.
//!
//! Many coders live for one or two blocks only. So memory is allocated when a block needs it, and
//! as much as blocks of that size can need, but not more. It stays for later blocks.

use alloc::vec::Vec;

use crate::j2c::ht::Error;

/// Bytes after the ones that count in a buffer for bits, so that whole words and blocks can be
/// read and written at any place.
pub(crate) const MARGIN: usize = 128;

/// Bytes for the `MagSgn` bits of a block, for most blocks: 1024 quads of 64 bits.
pub(crate) const SMALL: usize = 1 << 13;
pub(crate) type Small = [u8; SMALL + MARGIN];
/// The same for 1170 quads with 27 bit-planes. More are rare.
pub(crate) const LARGE: usize = 1 << 14;
pub(crate) type Large = [u8; LARGE + MARGIN];

/// A buffer for bits. No place is out of its range, because damaged data can lead anywhere: the
/// decoder notices that at the end of a block.
pub(crate) trait Bits: AsRef<[u8]> + AsMut<[u8]> {
    /// The start of a longer buffer. `None` if that is too short.
    fn of(bytes: &mut [u8]) -> Option<&mut Self>;
    /// `byte`, or another place if there are less than `MARGIN` bytes from there on.
    fn place(&self, byte: usize) -> usize;
    /// Eight bytes from a place.
    fn load(&self, byte: usize) -> u64;
    fn store(&mut self, byte: usize, word: u64);
}

/// A length known at compile time, a power of two and the margin, makes checks unnecessary.
impl<const N: usize> Bits for [u8; N] {
    #[inline(always)]
    fn of(bytes: &mut [u8]) -> Option<&mut Self> {
        bytes.first_chunk_mut()
    }

    #[inline(always)]
    fn place(&self, byte: usize) -> usize {
        #[cfg(test)]
        {
            const { assert!((N - MARGIN).is_power_of_two()) };
        }
        byte % (N - MARGIN)
    }

    #[inline(always)]
    fn load(&self, byte: usize) -> u64 {
        let at = self.place(byte);
        let mut word = [0; 8];
        word.copy_from_slice(&self[at..at + 8]);
        u64::from_le_bytes(word)
    }

    #[inline(always)]
    fn store(&mut self, byte: usize, word: u64) {
        let at = self.place(byte);
        self[at..at + 8].copy_from_slice(&word.to_le_bytes());
    }
}

/// Any length, for blocks that are rare.
impl Bits for [u8] {
    #[inline(always)]
    fn of(bytes: &mut [u8]) -> Option<&mut Self> {
        (bytes.len() > MARGIN).then_some(bytes)
    }

    #[inline(always)]
    fn place(&self, byte: usize) -> usize {
        byte.min(self.len() - MARGIN)
    }

    #[inline(always)]
    fn load(&self, byte: usize) -> u64 {
        let at = self.place(byte);
        let mut word = [0; 8];
        word.copy_from_slice(&self[at..at + 8]);
        u64::from_le_bytes(word)
    }

    #[inline(always)]
    fn store(&mut self, byte: usize, word: u64) {
        let at = self.place(byte);
        self[at..at + 8].copy_from_slice(&word.to_le_bytes());
    }
}

pub(crate) fn quads(width: usize, height: usize) -> usize {
    width.div_ceil(2) * height.div_ceil(2)
}

/// Bytes for the `MagSgn` bits of a block. A quad has four fields, and none has more than
/// `planes` + 1 bits, because that is the largest `U_q`.
pub(crate) fn field_bytes(quads: usize, planes: u32) -> usize {
    (quads * (planes as usize + 1)).div_ceil(2)
}

/// The length of a buffer for that many bytes of bits. There are only three or four different
/// ones, so that a buffer does not have to grow often.
pub(crate) fn buffer_length(bytes: usize) -> usize {
    bytes.max(SMALL).next_power_of_two() + MARGIN
}

/// The length of a buffer with an entry for each column.
pub(crate) fn line_length(width: usize) -> usize {
    width.max(64).next_power_of_two()
}

/// Makes `v` at least `length` long. Either all of it stays as it is, or all of it is `value`.
pub(crate) fn extend<T: Clone>(v: &mut Vec<T>, length: usize, value: T) -> Result<(), Error> {
    if v.len() < length {
        // The old memory goes first, and nothing is copied.
        *v = Vec::new();
        v.try_reserve_exact(length)
            .map_err(|_| Error::OutOfMemory)?;
        v.resize(length, value);
    }
    Ok(())
}
