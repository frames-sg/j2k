// SPDX-License-Identifier: MIT OR Apache-2.0

//! SIZ and CAP, the fixed information segments (T.800 clause A.5).

use core::num::NonZeroU32;

use super::{Contents, Fields, WriteError};
use crate::headers::depth::BitDepth;
use crate::headers::segments::{Component, Rect, MAX_COMPONENTS};

/// Image and tile size (Table A.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Siz<I> {
    /// `Rsiz` (Table A.10).
    pub(crate) capabilities: u16,
    /// The image area on the reference grid: `XOsiz`, `YOsiz`, `Xsiz`, `Ysiz`.
    pub(crate) image_area: Rect,
    /// Width and height of a whole tile: `XTsiz`, `YTsiz`.
    pub(crate) tile_size: (NonZeroU32, NonZeroU32),
    /// The corner of the first tile: `XTOsiz`, `YTOsiz`.
    pub(crate) tile_origin: (u32, u32),
    /// The components, at most 16384.
    pub(crate) components: I,
}

impl<I: IntoIterator<Item = Component> + Clone> Siz<I> {
    /// `Csiz`.
    fn component_count(&self) -> Result<u16, WriteError> {
        // One more than allowed is enough to see that there are too many.
        let limit = usize::from(MAX_COMPONENTS) + 1;
        let count = self.components.clone().into_iter().take(limit).count();
        u16::try_from(count)
            .ok()
            .filter(|&count| count <= MAX_COMPONENTS)
            .ok_or(WriteError::TooManyComponents)
    }
}

impl<I: IntoIterator<Item = Component> + Clone> Contents for Siz<I> {
    const MARKER: [u8; 2] = [0xFF, 0x51];

    fn parameters(&self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError> {
        let area = self.image_area;
        out.u16(self.capabilities)?;
        for (x, y) in [
            (area.x1, area.y1),
            (area.x0, area.y0),
            (self.tile_size.0.get(), self.tile_size.1.get()),
            self.tile_origin,
        ] {
            out.u32(x)?;
            out.u32(y)?;
        }
        out.u16(self.component_count()?)?;
        for component in self.components.clone() {
            out.u8(depth_byte(component.depth)?)?;
            out.u8(component.separation_x.get())?;
            out.u8(component.separation_y.get())?;
        }
        Ok(())
    }
}

/// `Ssiz` (Table A.11).
fn depth_byte(depth: BitDepth) -> Result<u8, WriteError> {
    match depth.bits {
        bits @ 1..=BitDepth::MAX_BITS => Ok(u8::from(depth.signed) << 7 | (bits - 1)),
        _ => Err(WriteError::Depth),
    }
}

/// Extended capabilities (Table A.11bis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cap<I> {
    /// `Pcap`. The highest bit stands for Part 1 and the lowest for Part 32,
    /// so Part 15 is bit 17 (T.814 clause A.3.1).
    pub(crate) parts: u32,
    /// `Ccap`: a word for each part whose bit is set, in the order of the
    /// parts, that is, from the highest bit down.
    pub(crate) words: I,
}

impl<I: IntoIterator<Item = u16> + Clone> Contents for Cap<I> {
    const MARKER: [u8; 2] = [0xFF, 0x50];

    fn parameters(&self, out: &mut Fields<impl FnMut(&[u8])>) -> Result<(), WriteError> {
        out.u32(self.parts)?;
        let mut missing = self.parts.count_ones();
        for word in self.words.clone() {
            missing = missing.checked_sub(1).ok_or(WriteError::CapabilityWords)?;
            out.u16(word)?;
        }
        if missing > 0 {
            return Err(WriteError::CapabilityWords);
        }
        Ok(())
    }
}
