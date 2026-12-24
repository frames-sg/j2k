// SPDX-License-Identifier: MIT OR Apache-2.0

//! RGN, region of interest (T.800 clause A.6.3), and the component index that
//! it has in common with QCC.

use super::{Contents, Fields, WriteError};
use crate::headers::segments::IndexSize;

/// A component of an image. `Csiz` decides how many bytes the index takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ComponentIndex {
    /// The component, below `component_count`.
    pub(crate) index: u16,
    /// `Csiz`: the number of components of the image.
    pub(crate) component_count: u16,
}

impl ComponentIndex {
    pub(super) fn put(self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError> {
        if self.index >= self.component_count {
            return Err(WriteError::ComponentIndex);
        }
        let [high, low] = self.index.to_be_bytes();
        match IndexSize::of(self.component_count) {
            IndexSize::One => out.put([low]),
            IndexSize::Two => out.put([high, low]),
        }
    }
}

/// Region of interest (Table A.24) in the implicit style, the only one that
/// Table A.25 defines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rgn {
    /// `Crgn`.
    pub(crate) component: ComponentIndex,
    /// `SPrgn`: how far the region is shifted up.
    pub(crate) shift: u8,
}

impl Rgn {
    /// `Srgn` (Table A.25).
    const IMPLICIT: u8 = 0;
}

impl Contents for Rgn {
    const MARKER: [u8; 2] = [0xFF, 0x5E];

    fn parameters(&self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError> {
        self.component.put(out)?;
        out.u8(Self::IMPLICIT)?;
        out.u8(self.shift)
    }
}
