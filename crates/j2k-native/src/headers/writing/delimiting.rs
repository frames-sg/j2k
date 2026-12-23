// SPDX-License-Identifier: MIT OR Apache-2.0

//! The delimiting markers and SOT (T.800 clause A.4), and TLM (clause A.7.1),
//! which repeats what SOT says.

use super::{Contents, Fields, Segment, WriteError};
use crate::headers::segments::Sot;

/// A marker that stands alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Delimiter {
    /// SOC, start of codestream (Table A.4).
    StartOfCodestream = 0xFF4F,
    /// SOD, start of data (Table A.7).
    StartOfData = 0xFF93,
    /// EOC, end of codestream (Table A.8).
    EndOfCodestream = 0xFFD9,
}

impl Delimiter {
    const fn code(self) -> [u8; 2] {
        (self as u16).to_be_bytes()
    }
}

impl Segment for Delimiter {
    #[cfg(test)]
    fn size(&self) -> Result<usize, WriteError> {
        Ok(self.code().len())
    }

    fn write(&self, mut out: impl FnMut(&[u8])) -> Result<(), WriteError> {
        out(&self.code());
        Ok(())
    }
}

/// Table A.5.
impl Contents for Sot {
    const MARKER: [u8; 2] = [0xFF, 0x90];

    fn parameters(&self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError> {
        out.u16(self.tile)?;
        out.u32(self.length)?;
        out.u8(self.part)?;
        out.u8(self.part_count)
    }
}

/// Tile-part lengths (Table A.33) of a codestream with one tile-part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tlm {
    /// `Ttlm`: the tile.
    pub(crate) tile: u16,
    /// `Ptlm`: the length of the tile-part, the same as in its
    /// [`Sot`].
    pub(crate) length: u32,
}

impl Tlm {
    /// `Ztlm` of the first and only TLM segment.
    const INDEX: u8 = 0;

    /// `Stlm` for 16-bit tile indices and 32-bit lengths (Table A.34).
    const FIELD_SIZES: u8 = 0x60;
}

impl Contents for Tlm {
    const MARKER: [u8; 2] = [0xFF, 0x55];

    fn parameters(&self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError> {
        out.u8(Self::INDEX)?;
        out.u8(Self::FIELD_SIZES)?;
        out.u16(self.tile)?;
        out.u32(self.length)
    }
}
