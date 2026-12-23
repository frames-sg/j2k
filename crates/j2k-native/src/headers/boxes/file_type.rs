// SPDX-License-Identifier: MIT OR Apache-2.0

//! The JPEG 2000 Signature box and the File Type box (T.800 clauses I.5.1 and
//! I.5.2).

use super::BoxError;
use crate::headers::reader::Reader;

/// Checks the contents of a JPEG 2000 Signature box: CR, LF, 87, LF.
///
/// # Errors
///
/// [`BoxError::Signature`] for anything else.
pub(crate) fn check_signature(contents: &[u8]) -> Result<(), BoxError> {
    if contents == [0x0D, 0x0A, 0x87, 0x0A] {
        Ok(())
    } else {
        Err(BoxError::Signature)
    }
}

/// What the File Type box says about the file (Table I.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FileFormat {
    /// A JP2 file, or any other without `jph `.
    Jp2,
    /// A JPH file: the brand or an entry of the compatibility list is `jph `.
    Jph,
}

impl FileFormat {
    /// Reads the contents of a File Type box.
    ///
    /// # Errors
    ///
    /// [`BoxError::FileType`] if the brand or the minor version is not there.
    /// Bytes after the last whole entry of the compatibility list are ignored.
    pub(crate) fn parse(contents: &[u8]) -> Result<Self, BoxError> {
        let mut reader = Reader::new(contents);
        let brand: [u8; 4] = reader.array().ok_or(BoxError::FileType)?;
        let _minor_version = reader.u32().ok_or(BoxError::FileType)?;
        let (compatible, _) = reader.rest().as_chunks();
        if brand == *b"jph " || compatible.contains(b"jph ") {
            Ok(Self::Jph)
        } else {
            Ok(Self::Jp2)
        }
    }
}
