// SPDX-License-Identifier: MIT OR Apache-2.0

//! Conversion between coefficients and bit-planes.
//!
//! A bit-plane is stored as one word for each 16 columns of a stripe, like the
//! state in `grid`. Coding a symbol then costs one bit operation, whatever the
//! size of the samples.

use alloc::vec::Vec;

use crate::j2c::block::contexts::TOP_ROW;
use crate::j2c::block::grid::{Grid, Shape, COLUMNS, ROWS};
use crate::j2c::block::Error;

mod sealed {
    /// An unsigned number that holds a sample or a magnitude.
    pub(crate) trait Bits: Copy + Default + Into<u64> {
        /// The number with `bits` added from bit `shift` up.
        #[must_use]
        fn with_bits(self, bits: u8, shift: u32) -> Self;

        /// Bits `8 * index` to `8 * index + 7`.
        #[must_use]
        fn byte(self, index: u32) -> u8;

        /// All bits that are set in either number.
        #[must_use]
        fn union(self, other: Self) -> Self;
    }

    pub(crate) trait Signed {
        type Magnitude: Bits;

        /// The magnitude, and whether the value is below zero.
        #[must_use]
        fn split(self) -> (Self::Magnitude, bool);
    }
}

pub(crate) use sealed::{Bits, Signed};

macro_rules! implement {
    ($unsigned:ty, $signed:ty) => {
        impl Bits for $unsigned {
            #[inline(always)]
            fn with_bits(self, bits: u8, shift: u32) -> Self {
                self | Self::from(bits) << (shift % Self::BITS)
            }

            #[inline(always)]
            fn byte(self, index: u32) -> u8 {
                (self >> (8 * index % Self::BITS)) as u8
            }

            #[inline(always)]
            fn union(self, other: Self) -> Self {
                self | other
            }
        }

        impl Signed for $unsigned {
            type Magnitude = Self;

            #[inline(always)]
            fn split(self) -> (Self, bool) {
                const SIGN: $unsigned = 1 << (<$unsigned>::BITS - 1);
                (self & !SIGN, self > SIGN)
            }
        }

        impl Signed for $signed {
            type Magnitude = $unsigned;

            #[inline(always)]
            fn split(self) -> ($unsigned, bool) {
                (self.unsigned_abs(), self < 0)
            }
        }

        impl Coefficient for $unsigned {}
        impl Coefficient for $signed {}

        impl Sample for $unsigned {
            const MAX_BITPLANES: u8 = <$unsigned>::BITS as u8 - 1;

            #[inline(always)]
            #[cfg(test)]
            fn new(negative: bool, magnitude: u64) -> Self {
                Self::from(negative) << (Self::BITS - 1) | magnitude as Self & (Self::MAX >> 1)
            }
        }
    };
}

implement!(u32, i32);
implement!(u64, i64);

/// A coefficient to encode: a plain signed number (`i32`, `i64`), of which the
/// whole range can be used, or a [`Sample`] (`u32`, `u64`).
pub(crate) trait Coefficient: Signed + Copy + Default {}

/// Storage for one coefficient: the sign in the top bit, 1 for negative, and the
/// magnitude in the others. `u32` holds up to 31 magnitude bits, `u64` up to 63.
pub(crate) trait Sample: Bits + Coefficient {
    /// Magnitude bits that fit.
    const MAX_BITPLANES: u8;

    /// Joins a sign and a magnitude. Magnitude bits that do not fit are lost.
    #[must_use]
    #[cfg(test)]
    fn new(negative: bool, magnitude: u64) -> Self;
}

/// Bit-planes that are converted together.
const GROUP: usize = 8;
const LOW_NIBBLES: u64 = 0x0F0F_0F0F_0F0F_0F0F;

/// Turns 8 bit-planes of a word, lowest first, into one byte for each
/// coefficient of a row.
#[inline(always)]
fn row_bytes(planes: &[u64; GROUP], row: usize) -> [u8; COLUMNS] {
    // Each nibble of these collects four planes of one column.
    let mut nibbles = [0; 2];
    for (step, word) in planes.iter().enumerate() {
        nibbles[step / 4] |= (word >> row & TOP_ROW) << (step % 4);
    }
    let [low, high] = nibbles;
    let even = (low & LOW_NIBBLES | (high & LOW_NIBBLES) << 4).to_le_bytes();
    let odd = (low >> 4 & LOW_NIBBLES | high & !LOW_NIBBLES).to_le_bytes();
    let mut bytes = [0; COLUMNS];
    for at in 0..COLUMNS / 2 {
        bytes[2 * at] = even[at];
        bytes[2 * at + 1] = odd[at];
    }
    bytes
}

/// The reverse of [`row_bytes`]: the bits of one row, in the place of row 0, for 8
/// bit-planes, lowest first.
#[inline(always)]
fn row_words(bytes: [u8; COLUMNS]) -> [u64; GROUP] {
    let (mut even, mut odd) = ([0; COLUMNS / 2], [0; COLUMNS / 2]);
    for at in 0..COLUMNS / 2 {
        even[at] = bytes[2 * at];
        odd[at] = bytes[2 * at + 1];
    }
    let (even, odd) = (u64::from_le_bytes(even), u64::from_le_bytes(odd));
    // Each nibble of these holds four planes of one column.
    let low = even & LOW_NIBBLES | (odd & LOW_NIBBLES) << 4;
    let high = even >> 4 & LOW_NIBBLES | odd & !LOW_NIBBLES;
    core::array::from_fn(|step| (if step < 4 { low } else { high }) >> (step % 4) & TOP_ROW)
}

/// Writes the coefficients of one stripe of a block, whose signs are in `grid`,
/// to the start of `out`. `planes` holds all words of the highest bit-plane, then
/// those of the next one, and so on down to number `lowest`.
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
pub(crate) fn assemble<T: Sample>(
    grid: &Grid,
    planes: &[u64],
    lowest: u32,
    stripe: usize,
    out: &mut [T],
    stride: usize,
) {
    let shape = grid.shape;
    let words = shape.words();
    let count = planes.len() / words;
    let height = ROWS.min(shape.height - stripe * ROWS);
    for column in 0..shape.columns() {
        let index = stripe * shape.columns() + column;
        let mut rows = [[T::default(); COLUMNS]; ROWS];
        for first in (0..count).step_by(GROUP) {
            let mut group = [0; GROUP];
            for (step, word) in group.iter_mut().enumerate().take(count - first) {
                let plane = count - 1 - first - step;
                *word = planes.get(plane * words + index).copied().unwrap_or(0);
            }
            for (row, samples) in rows.iter_mut().enumerate() {
                let bytes = row_bytes(&group, row);
                for (sample, byte) in samples.iter_mut().zip(bytes) {
                    *sample = sample.with_bits(byte, lowest + first as u32);
                }
            }
        }
        // The sign is one more bit-plane, directly above the largest magnitude.
        let negative = grid.cell(index).map_or(0, |cell| cell.signs.negative);
        let signs = [negative, 0, 0, 0, 0, 0, 0, 0];
        let width = COLUMNS.min(shape.width - column * COLUMNS);
        for (row, samples) in rows.iter_mut().enumerate().take(height) {
            for (sample, byte) in samples.iter_mut().zip(row_bytes(&signs, row)) {
                *sample = sample.with_bits(byte, T::MAX_BITPLANES.into());
            }
            let start = row * stride + column * COLUMNS;
            let (Some(target), Some(samples)) =
                (out.get_mut(start..start + width), samples.get(..width))
            else {
                return;
            };
            target.copy_from_slice(samples);
        }
    }
}

/// The reverse of [`assemble`]: fills `planes` with the `count` lowest
/// bit-planes and `negative` with the signs. Zeros count as positive.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub(crate) fn disassemble<T: Coefficient>(
    shape: Shape,
    samples: &[T],
    stride: usize,
    count: u32,
    planes: &mut Vec<u64>,
    negative: &mut Vec<u64>,
) -> Result<(), Error> {
    let words = shape.words();
    let count = count as usize;
    for (buffer, len) in [(&mut *planes, words * count), (&mut *negative, words)] {
        buffer.clear();
        buffer.try_reserve_exact(len)?;
        buffer.resize(len, 0);
    }
    for (index, negative) in negative.iter_mut().enumerate() {
        let (stripe, column) = (index / shape.columns(), index % shape.columns());
        let width = COLUMNS.min(shape.width - column * COLUMNS);
        // The word in all bit-planes, lowest first.
        let mut groups = [[0; GROUP]; 64 / GROUP];
        for row in 0..ROWS.min(shape.height - stripe * ROWS) {
            let start = (stripe * ROWS + row) * stride + column * COLUMNS;
            let mut values = [T::default(); COLUMNS];
            if let Some(samples) = samples.get(start..start + width) {
                values[..width].copy_from_slice(samples);
            }
            // Separate arrays, which the compiler can fill with vector operations.
            let magnitudes = values.map(|value| value.split().0);
            let [signs, ..] = row_words(values.map(|value| value.split().1.into()));
            *negative |= signs << row;
            for (at, group) in groups.iter_mut().enumerate().take(count.div_ceil(GROUP)) {
                let bytes = magnitudes.map(|magnitude| magnitude.byte(at as u32));
                for (word, bits) in group.iter_mut().zip(row_words(bytes)) {
                    *word |= bits << row;
                }
            }
        }
        for (step, plane) in planes.chunks_exact_mut(words).enumerate() {
            let plane_number = count - 1 - step;
            plane[index] = groups[plane_number / GROUP][plane_number % GROUP];
        }
    }
    Ok(())
}
