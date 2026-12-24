// SPDX-License-Identifier: MIT OR Apache-2.0

//! The binary structure of boxes (T.800 clause I.4, Table I.1).

use super::{BoxError, BoxPart};
use crate::headers::reader::Reader;

/// `TBox`, four characters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BoxType(pub [u8; 4]);

impl BoxType {
    /// JPEG 2000 Signature box.
    pub(crate) const SIGNATURE: Self = Self(*b"jP  ");
    /// File Type box.
    pub(crate) const FILE_TYPE: Self = Self(*b"ftyp");
    /// JP2 Header box, a superbox.
    pub(crate) const JP2_HEADER: Self = Self(*b"jp2h");
    /// Image Header box.
    pub(crate) const IMAGE_HEADER: Self = Self(*b"ihdr");
    /// Bits Per Component box.
    pub(crate) const BITS_PER_COMPONENT: Self = Self(*b"bpcc");
    /// Colour Specification box.
    pub(crate) const COLOUR_SPECIFICATION: Self = Self(*b"colr");
    /// Palette box.
    pub(crate) const PALETTE: Self = Self(*b"pclr");
    /// Component Mapping box.
    pub(crate) const COMPONENT_MAPPING: Self = Self(*b"cmap");
    /// Channel Definition box.
    pub(crate) const CHANNEL_DEFINITION: Self = Self(*b"cdef");
    /// Contiguous Codestream box.
    pub(crate) const CODESTREAM: Self = Self(*b"jp2c");
}

/// A box. Offsets count from the start of the data of the [`BoxReader`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Jp2Box<'a> {
    /// `TBox`.
    pub(crate) kind: BoxType,
    /// `DBox`.
    pub(crate) contents: &'a [u8],
    /// Where the contents start.
    pub(crate) contents_offset: usize,
    /// Where the box ends and the next one starts.
    pub(crate) end: usize,
}

/// The fields before the contents.
#[derive(Clone, Copy)]
struct Header<'a> {
    kind: BoxType,
    /// The bytes that the fields take, 8 or 16.
    size: u8,
    /// The length of the box with the header, at least `size`. `None` if the
    /// box goes to the end of the data.
    length: Option<u64>,
    /// All data after the header.
    after: &'a [u8],
}

/// Reads one box after another.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoxReader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> BoxReader<'a> {
    /// Starts at the first byte of `data`, which is a file or the contents of
    /// a superbox.
    #[must_use]
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self::at(data, 0)
    }

    /// Starts at `position`, for example where an earlier reader stopped.
    #[must_use]
    pub(crate) const fn at(data: &'a [u8], position: usize) -> Self {
        Self { data, position }
    }

    /// Where the next box starts.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn position(&self) -> usize {
        self.position
    }

    /// Whether there are no more bytes.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn is_at_end(&self) -> bool {
        self.position >= self.data.len()
    }

    /// Reads the box at the position and goes to the next one.
    ///
    /// # Errors
    ///
    /// [`CutOff`](BoxError::CutOff), [`ReservedLength`](BoxError::ReservedLength),
    /// [`ExtendedLength`](BoxError::ExtendedLength) or
    /// [`LengthTooLarge`](BoxError::LengthTooLarge); the position then stays at
    /// the start of the box. At the end of the data `LBox` is cut off, so ask
    /// `is_at_end` first.
    pub(crate) fn next_box(&mut self) -> Result<Jp2Box<'a>, BoxError> {
        let header = self.header()?;
        let Some(length) = header.length else {
            return Ok(self.finish(header, header.after));
        };
        let length = usize::try_from(length).map_err(|_| BoxError::LengthTooLarge)?;
        let contents_length = length.saturating_sub(usize::from(header.size));
        let contents = header
            .after
            .get(..contents_length)
            .ok_or(BoxError::CutOff {
                part: BoxPart::Contents,
                offset: self.offset_of(header.after),
            })?;
        Ok(self.finish(header, contents))
    }

    /// Reads a Contiguous Codestream box whose length goes beyond the data, as
    /// in a file that was not stored completely. Its contents are all the
    /// bytes that there are.
    ///
    /// `None` for every other box, also for one that is complete, and for a
    /// header that is cut off or not valid; the position then stays.
    pub(crate) fn next_cut_off_codestream(&mut self) -> Option<Jp2Box<'a>> {
        let header = self.header().ok()?;
        let contents_length = header.length?.saturating_sub(u64::from(header.size));
        let is_complete =
            usize::try_from(contents_length).is_ok_and(|length| length <= header.after.len());
        if is_complete || header.kind != BoxType::CODESTREAM {
            return None;
        }
        Some(self.finish(header, header.after))
    }

    /// Reads the fields before the contents.
    fn header(&self) -> Result<Header<'a>, BoxError> {
        let cut_off = |part, offset| BoxError::CutOff { part, offset };
        let start = self.position;
        let mut reader = Reader::new(self.data.get(start..).unwrap_or_default());
        let short_length = reader.u32().ok_or(cut_off(BoxPart::Length, start))?;
        let kind = BoxType(reader.array().ok_or(cut_off(BoxPart::Type, start))?);
        let (size, length) = match short_length {
            0 => (8, None),
            1 => {
                let offset = self.offset_of(reader.rest());
                let length = reader
                    .u64()
                    .ok_or(cut_off(BoxPart::ExtendedLength, offset))?;
                if length < 16 {
                    return Err(BoxError::ExtendedLength);
                }
                (16, Some(length))
            }
            2..=7 => return Err(BoxError::ReservedLength),
            _ => (8, Some(u64::from(short_length))),
        };
        Ok(Header {
            kind,
            size,
            length,
            after: reader.rest(),
        })
    }

    /// Where `tail`, the last bytes of the data, starts.
    const fn offset_of(&self, tail: &[u8]) -> usize {
        self.data.len().saturating_sub(tail.len())
    }

    /// Moves behind `contents`, which come right after `header`.
    fn finish(&mut self, header: Header<'a>, contents: &'a [u8]) -> Jp2Box<'a> {
        let contents_offset = self.offset_of(header.after);
        self.position = contents_offset.saturating_add(contents.len());
        Jp2Box {
            kind: header.kind,
            contents,
            contents_offset,
            end: self.position,
        }
    }
}
