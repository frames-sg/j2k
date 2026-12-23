// SPDX-License-Identifier: MIT OR Apache-2.0

//! SIZ, image and tile size (T.800 clause A.5.1).

use core::num::{NonZeroU32, NonZeroU8};

use super::geometry::{Axis, Rect};
use super::{Parsed, SegmentError, MAX_COMPONENTS};
use crate::headers::depth::BitDepth;
use crate::headers::reader::Reader;
use crate::headers::view::View;

/// The most tiles that are accepted.
const MAX_TILES: u64 = 65_536;

/// The part of SIZ before the components.
///
/// `Siz::parse` reads the whole segment. This type is for a caller that
/// wants to check the image area and the number of components against its own
/// limits before the components are read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SizStart<'a> {
    capabilities: u16,
    image_area: Rect,
    tile_size: (u32, u32),
    tile_origin: (u32, u32),
    component_count: u16,
    after: Reader<'a>,
}

impl<'a> SizStart<'a> {
    /// Reads the fields from `Lsiz` to `Csiz`. `Lsiz` is not looked at.
    ///
    /// # Errors
    ///
    /// The first of: [`Truncated`](SegmentError::Truncated),
    /// [`Dimensions`](SegmentError::Dimensions) for an empty image area,
    /// [`Components`](SegmentError::Components) for no components,
    /// [`TooManyComponents`](SegmentError::TooManyComponents).
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Self, SegmentError> {
        let start = Self::read(bytes).ok_or(SegmentError::Truncated)?;
        let area = start.image_area;
        if area.width() == 0 || area.height() == 0 {
            return Err(SegmentError::Dimensions);
        }
        match start.component_count {
            0 => Err(SegmentError::Components),
            1..=MAX_COMPONENTS => Ok(start),
            _ => Err(SegmentError::TooManyComponents),
        }
    }

    fn read(bytes: &'a [u8]) -> Option<Self> {
        let mut reader = Reader::new(bytes);
        let _length = reader.u16()?;
        let capabilities = reader.u16()?;
        let (x1, y1) = (reader.u32()?, reader.u32()?);
        let (x0, y0) = (reader.u32()?, reader.u32()?);
        let tile_size = (reader.u32()?, reader.u32()?);
        let tile_origin = (reader.u32()?, reader.u32()?);
        let component_count = reader.u16()?;
        Some(Self {
            capabilities,
            image_area: Rect { x0, y0, x1, y1 },
            tile_size,
            tile_origin,
            component_count,
            after: reader,
        })
    }

    /// `Csiz`, 1 to 16384.
    #[must_use]
    pub(crate) const fn component_count(&self) -> u16 {
        self.component_count
    }

    /// The image area on the reference grid: `XOsiz`, `YOsiz`, `Xsiz`, `Ysiz`.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn image_area(&self) -> Rect {
        self.image_area
    }

    /// Reads the components and checks the tiles.
    ///
    /// # Errors
    ///
    /// The first of: [`Truncated`](SegmentError::Truncated) or
    /// [`Components`](SegmentError::Components) for the first component that
    /// is cut off or too deep, [`Dimensions`](SegmentError::Dimensions),
    /// [`TileOffsets`](SegmentError::TileOffsets),
    /// [`Components`](SegmentError::Components) for a separation of 0,
    /// [`TooManyTiles`](SegmentError::TooManyTiles).
    pub(crate) fn finish(self) -> Result<Parsed<Siz<'a>>, SegmentError> {
        let mut reader = self.after;
        let components = Components::read(&mut reader, self.component_count)?;
        let area = self.image_area;
        let x = Axis::new((area.x0, area.x1), self.tile_origin.0, self.tile_size.0)?;
        let y = Axis::new((area.y0, area.y1), self.tile_origin.1, self.tile_size.1)?;
        if !(x.first_tile_meets_image() && y.first_tile_meets_image()) {
            return Err(SegmentError::TileOffsets);
        }
        if !components.all_separated() {
            return Err(SegmentError::Components);
        }
        if u64::from(x.tiles()) * u64::from(y.tiles()) > MAX_TILES {
            return Err(SegmentError::TooManyTiles);
        }
        let segment = Siz {
            capabilities: self.capabilities,
            x,
            y,
            components,
        };
        Ok(Parsed {
            segment,
            used: reader.used(),
        })
    }
}

/// Image and tile size (Table A.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Siz<'a> {
    capabilities: u16,
    x: Axis,
    y: Axis,
    components: Components<'a>,
}

impl<'a> Siz<'a> {
    /// Reads the segment. `Lsiz` is not looked at.
    ///
    /// # Errors
    ///
    /// Those of [`SizStart::parse`], then those of [`SizStart::finish`].
    #[cfg(test)]
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Parsed<Self>, SegmentError> {
        SizStart::parse(bytes)?.finish()
    }

    /// `Rsiz` (Table A.10), not checked.
    #[must_use]
    pub(crate) const fn capabilities(&self) -> u16 {
        self.capabilities
    }

    /// The image area on the reference grid: `XOsiz`, `YOsiz`, `Xsiz`, `Ysiz`.
    #[must_use]
    pub(crate) const fn image_area(&self) -> Rect {
        Rect {
            x0: self.x.image_start,
            y0: self.y.image_start,
            x1: self.x.image_end,
            y1: self.y.image_end,
        }
    }

    /// Width and height of a whole tile: `XTsiz`, `YTsiz`.
    #[must_use]
    pub(crate) const fn tile_size(&self) -> (NonZeroU32, NonZeroU32) {
        (self.x.tile_size, self.y.tile_size)
    }

    /// The corner of the first tile: `XTOsiz`, `YTOsiz`.
    #[must_use]
    pub(crate) const fn tile_origin(&self) -> (u32, u32) {
        (self.x.tile_start, self.y.tile_start)
    }

    /// `numXtiles` of Equation (B-5).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn tiles_across(&self) -> u32 {
        self.x.tiles()
    }

    /// `numYtiles` of Equation (B-5).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn tiles_down(&self) -> u32 {
        self.y.tiles()
    }

    /// The number of tiles, 1 to 65536.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn tile_count(&self) -> u32 {
        self.tiles_across().saturating_mul(self.tiles_down())
    }

    /// The part of the image area that tile `index` covers on the reference
    /// grid: Equations (B-6) to (B-10). `None` if there is no such tile.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn tile(&self, index: u32) -> Option<Rect> {
        let across = NonZeroU32::new(self.tiles_across())?;
        let (x0, x1) = self.x.tile(index % across)?;
        let (y0, y1) = self.y.tile(index / across)?;
        Some(Rect { x0, y0, x1, y1 })
    }

    /// The components in codestream order.
    #[must_use]
    pub(crate) const fn components(&self) -> Components<'a> {
        self.components
    }
}

/// One component: `Ssiz`, `XRsiz` and `YRsiz`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Component {
    /// Depth and sign of the samples (Table A.11).
    pub(crate) depth: BitDepth,
    /// `XRsiz`: grid columns from one sample to the next.
    pub(crate) separation_x: NonZeroU8,
    /// `YRsiz`: grid rows from one sample to the next.
    pub(crate) separation_y: NonZeroU8,
}

impl Component {
    /// A component as a test needs it.
    #[cfg(test)]
    pub(crate) fn of(bits: u8, signed: bool, separation: (u8, u8)) -> Self {
        let separated = |by| NonZeroU8::new(by).expect("a component keeps some samples");
        Self {
            depth: BitDepth { bits, signed },
            separation_x: separated(separation.0),
            separation_y: separated(separation.1),
        }
    }

    fn from_record([depth, x, y]: [u8; 3]) -> Option<Self> {
        Some(Self {
            depth: BitDepth::from_byte(depth)?,
            separation_x: NonZeroU8::new(x)?,
            separation_y: NonZeroU8::new(y)?,
        })
    }

    /// The samples of this component that lie in `area` of the reference grid:
    /// Equation (B-12) for a tile, (B-1) for the image area. The result is
    /// empty if no sample lies there.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn samples(self, area: Rect) -> Rect {
        let x = u32::from(self.separation_x.get());
        let y = u32::from(self.separation_y.get());
        Rect {
            x0: area.x0.div_ceil(x),
            y0: area.y0.div_ceil(y),
            x1: area.x1.div_ceil(x),
            y1: area.y1.div_ceil(y),
        }
    }
}

/// The components of a [`Siz`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Components<'a> {
    records: &'a [[u8; 3]],
}

impl<'a> Components<'a> {
    /// Takes `count` records, whose depths must be valid. The first record
    /// with a fault decides which error it is. Separations are not checked.
    fn read(reader: &mut Reader<'a>, count: u16) -> Result<Self, SegmentError> {
        let (present, _) = reader.rest().as_chunks();
        let wanted = usize::from(count);
        let records = present.get(..wanted).unwrap_or(present);
        let too_deep = |&[depth, _, _]: &[u8; 3]| BitDepth::from_byte(depth).is_none();
        if records.iter().any(too_deep) {
            return Err(SegmentError::Components);
        }
        if records.len() < wanted {
            return Err(SegmentError::Truncated);
        }
        reader
            .take(records.as_flattened().len())
            .ok_or(SegmentError::Truncated)?;
        Ok(Self { records })
    }

    fn all_separated(self) -> bool {
        self.records
            .iter()
            .all(|&record| Component::from_record(record).is_some())
    }
}

impl View for Components<'_> {
    type Item = Component;

    fn len(&self) -> usize {
        self.records.len()
    }

    fn get(&self, index: usize) -> Option<Component> {
        self.records
            .get(index)
            .copied()
            .and_then(Component::from_record)
    }
}
