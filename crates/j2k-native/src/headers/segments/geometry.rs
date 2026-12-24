// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tiles on the reference grid (T.800 clause B.3).

use core::num::NonZeroU32;

use super::SegmentError;

/// A rectangle of grid points or samples. The ends are exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Rect {
    /// The leftmost column.
    pub x0: u32,
    /// The top row.
    pub y0: u32,
    /// The column after the rightmost one.
    pub x1: u32,
    /// The row after the bottom one.
    pub y1: u32,
}

impl Rect {
    /// The number of columns.
    #[must_use]
    pub(crate) const fn width(&self) -> u32 {
        self.x1.saturating_sub(self.x0)
    }

    /// The number of rows.
    #[must_use]
    pub(crate) const fn height(&self) -> u32 {
        self.y1.saturating_sub(self.y0)
    }
}

/// The image area and the tiles in one direction of the reference grid. The
/// standard gives every rule twice, for X and for Y; here it is written once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Axis {
    /// `XOsiz` or `YOsiz`.
    pub(crate) image_start: u32,
    /// `Xsiz` or `Ysiz`, above `image_start`.
    pub(crate) image_end: u32,
    /// `XTOsiz` or `YTOsiz`, below `image_end`.
    pub(crate) tile_start: u32,
    /// `XTsiz` or `YTsiz`.
    pub(crate) tile_size: NonZeroU32,
}

impl Axis {
    /// Checks that tiles have a size and that they start before the image ends.
    pub(crate) fn new(
        (image_start, image_end): (u32, u32),
        tile_start: u32,
        tile_size: u32,
    ) -> Result<Self, SegmentError> {
        let tile_size = NonZeroU32::new(tile_size).ok_or(SegmentError::Dimensions)?;
        if tile_start >= image_end {
            return Err(SegmentError::Dimensions);
        }
        Ok(Self {
            image_start,
            image_end,
            tile_start,
            tile_size,
        })
    }

    /// Whether the first tile holds the first point of the image area:
    /// Equations (B-3) and (B-4).
    pub(crate) fn first_tile_meets_image(self) -> bool {
        // An end that does not fit 32 bits is past every point of the grid.
        let first_end = self.tile_start.checked_add(self.tile_size.get());
        self.tile_start <= self.image_start && first_end.is_none_or(|end| end > self.image_start)
    }

    /// The number of tiles, Equation (B-5).
    pub(crate) const fn tiles(self) -> u32 {
        let covered = self.image_end.saturating_sub(self.tile_start);
        covered.div_ceil(self.tile_size.get())
    }

    /// Start and end of the tile in column or row `index`: Equations (B-7) and
    /// (B-9), or (B-8) and (B-10).
    ///
    /// A tile starts before the image ends, so only its end can saturate, and
    /// the image area cuts that off anyway.
    pub(crate) fn tile(self, index: u32) -> Option<(u32, u32)> {
        if index >= self.tiles() {
            return None;
        }
        let size = self.tile_size.get();
        let start = self.tile_start.saturating_add(index.saturating_mul(size));
        let end = start.saturating_add(size);
        Some((start.max(self.image_start), end.min(self.image_end)))
    }
}
