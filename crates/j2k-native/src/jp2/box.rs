// SPDX-License-Identifier: MIT OR Apache-2.0

//! Runs [`crate::headers::boxes`] on a [`BitCursor`], which knows where in the
//! file it is and whether the operation was cancelled.

use crate::error::{DecodeError, FormatError, Result};
use crate::headers::boxes::{BoxError, BoxPart, BoxReader};
use crate::reader::BitCursor;

pub(crate) use crate::headers::boxes::{BoxType, Jp2Box};

/// Read the box at `reader`. Its offsets count from the start of the data of
/// `reader`. On an error `reader` stays at the start of the box.
pub(crate) fn read_checked<'a>(reader: &mut BitCursor<'a>) -> Result<Jp2Box<'a>> {
    let start = reader.byte_position();
    let read = BoxReader::new(reader.remaining_bytes().unwrap_or_default())
        .next_box()
        .map_err(|error| match error {
            BoxError::CutOff { part, offset } => cut_off(part, start + offset),
            other => other.into(),
        })?;
    pass(reader, start, read)
}

/// In a file that may be cut off, read a codestream box whose length goes past
/// the end of the data: its contents are every byte present. `None`, and
/// nothing consumed, for any other box.
pub(crate) fn read_partial_codestream<'a>(
    reader: &mut BitCursor<'a>,
) -> Result<Option<Jp2Box<'a>>> {
    let start = reader.byte_position();
    BoxReader::new(reader.remaining_bytes().unwrap_or_default())
        .next_cut_off_codestream()
        .map(|read| pass(reader, start, read))
        .transpose()
}

/// Move `reader` behind `read`, which was found at `start`.
fn pass<'a>(reader: &mut BitCursor<'a>, start: usize, read: Jp2Box<'a>) -> Result<Jp2Box<'a>> {
    reader.pass_over(read.end).ok_or(FormatError::InvalidBox)?;
    Ok(Jp2Box {
        contents_offset: start + read.contents_offset,
        end: start + read.end,
        ..read
    })
}

fn cut_off(part: BoxPart, offset: usize) -> DecodeError {
    let segment = match part {
        BoxPart::Length if offset == 0 => return FormatError::TooShort { need: 8, have: 0 }.into(),
        BoxPart::Length | BoxPart::Type => "box header",
        BoxPart::ExtendedLength => "extended box header",
        BoxPart::Contents => "box payload",
    };
    FormatError::TruncatedAt { offset, segment }.into()
}

impl From<BoxError> for DecodeError {
    fn from(error: BoxError) -> Self {
        match error {
            BoxError::CutOff { part, offset } => cut_off(part, offset),
            BoxError::Signature => FormatError::InvalidSignature.into(),
            BoxError::FileType => FormatError::InvalidFileType.into(),
            _ => FormatError::InvalidBox.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use crate::reader::BitCursor;

    use super::{read_checked, BoxType};

    #[test]
    fn read_extended_length_box() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&BoxType::FILE_TYPE.0);
        bytes.extend_from_slice(&18u64.to_be_bytes());
        bytes.extend_from_slice(b"jp");

        let mut reader = BitCursor::new(&bytes);
        let parsed = read_checked(&mut reader).expect("extended-length box parses");

        assert_eq!(parsed.kind, BoxType::FILE_TYPE);
        assert_eq!(parsed.contents, b"jp");
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn read_rejects_extended_length_that_does_not_fit_usize() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&BoxType::FILE_TYPE.0);
        bytes.extend_from_slice(&(u64::from(u32::MAX) + 17).to_be_bytes());

        let mut reader = BitCursor::new(&bytes);

        assert!(read_checked(&mut reader).is_err());
    }
}
