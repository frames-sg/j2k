// SPDX-License-Identifier: MIT OR Apache-2.0

//! COD, coding style default (T.800 clause A.6.1).

use super::{Contents, Fields, WriteError};
use crate::headers::segments::{
    CodeBlockStyle, CodingStyle, Precinct, ProgressionOrder, Transformation,
};

/// Coding style default (Table A.12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cod<I> {
    /// `Scod`. Bit 0 is not looked at: it is written as 1 if there are
    /// [`precincts`](Self::precincts) and as 0 if not.
    pub(crate) style: CodingStyle,
    /// The progression order.
    pub(crate) progression: ProgressionOrder,
    /// The number of layers.
    pub(crate) layers: u16,
    /// Whether components 0 to 2 went through the component transformation.
    pub(crate) component_transformation: bool,
    /// The number of decomposition levels.
    pub(crate) levels: u8,
    /// `xcb`, at least 2.
    pub(crate) code_block_width_exponent: u8,
    /// `ycb`, at least 2.
    pub(crate) code_block_height_exponent: u8,
    /// How the code-blocks are coded.
    pub(crate) code_block_style: CodeBlockStyle,
    /// The wavelet transformation.
    pub(crate) transformation: Transformation,
    /// The precinct sizes from resolution level 0 up, or nothing for the
    /// largest size everywhere. Readers expect one for each resolution level;
    /// this is not checked.
    pub(crate) precincts: I,
}

impl<I: IntoIterator<Item = Precinct> + Clone> Contents for Cod<I> {
    const MARKER: [u8; 2] = [0xFF, 0x52];

    fn parameters(&self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError> {
        let has_precincts = self.precincts.clone().into_iter().next().is_some();
        out.u8(self.style.0 & 0xFE | u8::from(has_precincts))?;
        out.u8(self.progression as u8)?;
        out.u16(self.layers)?;
        out.u8(u8::from(self.component_transformation))?;
        out.u8(self.levels)?;
        out.u8(code_block_byte(self.code_block_width_exponent)?)?;
        out.u8(code_block_byte(self.code_block_height_exponent)?)?;
        out.u8(self.code_block_style.0)?;
        out.u8(self.transformation as u8)?;
        for precinct in self.precincts.clone() {
            out.u8(precinct_byte(precinct)?)?;
        }
        Ok(())
    }
}

/// Table A.18.
fn code_block_byte(exponent: u8) -> Result<u8, WriteError> {
    exponent.checked_sub(2).ok_or(WriteError::CodeBlockExponent)
}

/// Table A.21.
fn precinct_byte(precinct: Precinct) -> Result<u8, WriteError> {
    match (precinct.width_exponent, precinct.height_exponent) {
        (x @ 0..=15, y @ 0..=15) => Ok(y << 4 | x),
        _ => Err(WriteError::PrecinctExponent),
    }
}
