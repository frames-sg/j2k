// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Palette box (T.800 clause I.5.3.4).

use core::iter::FusedIterator;

use super::BoxError;
use crate::headers::depth::{BitDepth, BitDepths};
use crate::headers::reader::Reader;
use crate::headers::view::{Items, View};

/// Palette box (Table I.12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Palette<'a> {
    /// `B` of each column. There is at least one.
    pub(crate) columns: BitDepths<'a>,
    /// The entries, `NE` of them. There is at least one, and there can be more
    /// than the 1024 of the standard.
    pub(crate) entries: PaletteEntries<'a>,
}

impl<'a> Palette<'a> {
    /// Reads the contents of the box. Bytes after the last entry are ignored.
    ///
    /// # Errors
    ///
    /// [`BoxError::Palette`] if there are no entries or no columns, a depth is
    /// above 38 bits, or the data end early.
    pub(crate) fn parse(contents: &'a [u8]) -> Result<Self, BoxError> {
        Self::read(&mut Reader::new(contents)).ok_or(BoxError::Palette)
    }

    fn read(reader: &mut Reader<'a>) -> Option<Self> {
        let count = usize::from(reader.u16()?);
        let column_count = usize::from(reader.u8()?);
        if count == 0 || column_count == 0 {
            return None;
        }
        let columns = BitDepths::new(reader.take(column_count)?)?;
        let entry_size = columns.iter().map(BitDepth::stored_bytes).sum();
        let bytes = reader.take(count.checked_mul(entry_size)?)?;
        Some(Self {
            columns,
            entries: PaletteEntries {
                columns,
                bytes,
                entry_size,
                count,
            },
        })
    }
}

/// The entries of a [`Palette`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PaletteEntries<'a> {
    columns: BitDepths<'a>,
    /// `count` entries of `entry_size` bytes.
    bytes: &'a [u8],
    entry_size: usize,
    count: usize,
}

impl<'a> View for PaletteEntries<'a> {
    type Item = PaletteEntry<'a>;

    fn len(&self) -> usize {
        self.count
    }

    fn get(&self, index: usize) -> Option<PaletteEntry<'a>> {
        let start = index.checked_mul(self.entry_size)?;
        Some(PaletteEntry {
            columns: self.columns,
            bytes: self.bytes.get(start..)?.get(..self.entry_size)?,
        })
    }
}

/// One entry of a palette: a value for each column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PaletteEntry<'a> {
    columns: BitDepths<'a>,
    bytes: &'a [u8],
}

impl<'a> PaletteEntry<'a> {
    /// `C` for each column in order.
    #[must_use]
    pub(crate) fn values(&self) -> PaletteValues<'a> {
        PaletteValues {
            columns: self.columns.iter(),
            bytes: self.bytes,
        }
    }
}

/// The iterator of [`PaletteEntry::values`]: the stored bytes of each value as
/// a number. The bits above the depth are not cleared, and the sign of a
/// signed value is not extended.
#[derive(Clone, Debug)]
pub(crate) struct PaletteValues<'a> {
    columns: Items<BitDepths<'a>>,
    bytes: &'a [u8],
}

impl Iterator for PaletteValues<'_> {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        let size = self.columns.next()?.stored_bytes();
        let (value, rest) = self.bytes.split_at_checked(size)?;
        self.bytes = rest;
        let append = |number, &byte| (number << 8) | u64::from(byte);
        Some(value.iter().fold(0, append))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.columns.size_hint()
    }
}

impl ExactSizeIterator for PaletteValues<'_> {}

impl FusedIterator for PaletteValues<'_> {}
