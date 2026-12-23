// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Image Header box and the Bits Per Component box (T.800 clauses I.5.3.1
//! and I.5.3.2).

use super::BoxError;
use crate::headers::depth::{BitDepth, BitDepths};
use crate::headers::reader::Reader;

/// The compression type of JPEG 2000, the only one there is.
const JPEG_2000: u8 = 7;

/// The `BPC` of an image whose components have different depths.
const VARIES: u8 = 255;

/// Image Header box (Table I.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImageHeader {
    /// `HEIGHT` of the image area, not checked.
    pub(crate) height: u32,
    /// `WIDTH` of the image area, not checked.
    pub(crate) width: u32,
    /// `NC`: the number of components, not checked.
    pub(crate) component_count: u16,
    /// `BPC`: the format of all components. `None` if they are different and
    /// a Bits Per Component box describes them.
    pub(crate) depth: Option<BitDepth>,
}

impl ImageHeader {
    /// Reads the contents of the box. `UnkC`, `IPR` and further bytes are
    /// ignored.
    ///
    /// # Errors
    ///
    /// [`BoxError::ImageHeader`] if there are less than 14 bytes, the
    /// compression type is not 7 or the depth is above 38 bits.
    pub(crate) fn parse(contents: &[u8]) -> Result<Self, BoxError> {
        Self::read(&mut Reader::new(contents)).ok_or(BoxError::ImageHeader)
    }

    fn read(reader: &mut Reader<'_>) -> Option<Self> {
        let height = reader.u32()?;
        let width = reader.u32()?;
        let component_count = reader.u16()?;
        let [depth, compression, _colour_unknown, _property_rights] = reader.array()?;
        if compression != JPEG_2000 {
            return None;
        }
        let depth = match depth {
            VARIES => None,
            byte => Some(BitDepth::from_byte(byte)?),
        };
        Some(Self {
            height,
            width,
            component_count,
            depth,
        })
    }
}

/// Bits Per Component box (Table I.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BitsPerComponent<'a> {
    /// `BPC` of each component. There is at least one.
    pub(crate) depths: BitDepths<'a>,
}

impl<'a> BitsPerComponent<'a> {
    /// Reads the contents of the box.
    ///
    /// # Errors
    ///
    /// [`BoxError::BitsPerComponent`] if the box is empty or a depth is above
    /// 38 bits.
    pub(crate) fn parse(contents: &'a [u8]) -> Result<Self, BoxError> {
        if contents.is_empty() {
            return Err(BoxError::BitsPerComponent);
        }
        let depths = BitDepths::new(contents).ok_or(BoxError::BitsPerComponent)?;
        Ok(Self { depths })
    }
}
