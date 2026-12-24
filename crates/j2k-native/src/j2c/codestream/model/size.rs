// SPDX-License-Identifier: MIT OR Apache-2.0

//! The image, its tiles and its components, as SIZ gives them (T.800 A.5.1).

use alloc::vec::Vec;

use crate::error::{Result, ValidationError};
use crate::headers::segments::Axis;
pub(crate) use crate::headers::segments::Component as SizComponent;
use crate::measures::{Dimensions, GridDivisor, Position};
use crate::tiles::Rect;

/// The image and tile grid from SIZ, and how much smaller the output is.
#[derive(Debug)]
pub(crate) struct ImageAndTileGrid {
    /// Decoder capabilities/profile word (`Rsiz`).
    pub(crate) capabilities: u16,
    /// `Xsiz`, `Ysiz`: extent of the reference grid, from its origin.
    pub(crate) reference_grid: Dimensions,
    /// `XOsiz`, `YOsiz`: upper left corner of the image area.
    pub(crate) image_offset: Position,
    /// `XTsiz`, `YTsiz`: nominal size of a tile.
    pub(crate) tile_size: Dimensions,
    /// `XTOsiz`, `YTOsiz`: upper left corner of the first tile.
    pub(crate) first_tile_offset: Position,
    /// Component information (SSiz/XRSiz/YRSiz).
    pub(crate) components: Vec<SizComponent>,
    /// Sample separation that all components share; 1 if they differ.
    pub(crate) shared_separation: GridDivisor,
    /// What the chosen lower resolution divides the columns and rows by.
    pub(crate) resolution_divisor: GridDivisor,
}

impl ImageAndTileGrid {
    /// The image and its tiles across. `None` for sizes that SIZ can't have.
    fn across(&self) -> Option<Axis> {
        let image = (self.image_offset.x, self.reference_grid.width);
        Axis::new(image, self.first_tile_offset.x, self.tile_size.width).ok()
    }

    /// The image and its tiles down.
    fn down(&self) -> Option<Axis> {
        let image = (self.image_offset.y, self.reference_grid.height);
        Axis::new(image, self.first_tile_offset.y, self.tile_size.height).ok()
    }

    /// Tiles in a row.
    pub(crate) fn tiles_across(&self) -> u32 {
        self.across().map_or(0, Axis::tiles)
    }

    /// Tiles in a column.
    pub(crate) fn tiles_down(&self) -> u32 {
        self.down().map_or(0, Axis::tiles)
    }

    /// The total number of tiles, at most 65,536 in a header that was read.
    pub(crate) fn tile_count(&self) -> u32 {
        self.tiles_across().saturating_mul(self.tiles_down())
    }

    /// The part of the image that the tile in `column` and `row` covers on the
    /// reference grid. `None` if there is no such tile.
    pub(crate) fn tile_area(&self, column: u32, row: u32) -> Option<Rect> {
        let (x0, x1) = self.across()?.tile(column)?;
        let (y0, y1) = self.down()?.tile(row)?;
        Some(Rect::spanning(x0..x1, y0..y1))
    }

    /// Size of the output. Both divisors must have been checked before, as
    /// reading the header does.
    pub(crate) fn output_size(&self) -> Dimensions {
        self.checked_output_size()
            .expect("the header's divisors were checked")
    }

    /// Size of the output, or an error if a divisor is impossible.
    pub(crate) fn checked_output_size(&self) -> Result<Dimensions> {
        self.output_size_at(self.resolution_divisor)
    }

    /// Size of the output if `resolution` were the resolution divisor.
    pub(crate) fn output_size_at(&self, resolution: GridDivisor) -> Result<Dimensions> {
        let divisor = self.divisor_at(resolution)?;
        // Both ends are divided and rounded up, so an image that starts at an
        // odd place can be a sample smaller than its size divided by itself.
        let across = |start: u32, end: u32, by: u32| end.div_ceil(by) - start.div_ceil(by);
        Ok(Dimensions {
            width: across(
                self.image_offset.x,
                self.reference_grid.width,
                divisor.columns,
            ),
            height: across(
                self.image_offset.y,
                self.reference_grid.height,
                divisor.rows,
            ),
        })
    }

    /// Shared separation times resolution divisor. An error if one of the
    /// products is 0 or overflows.
    pub(crate) fn output_divisor(&self) -> Result<GridDivisor> {
        self.divisor_at(self.resolution_divisor)
    }

    fn divisor_at(&self, resolution: GridDivisor) -> Result<GridDivisor> {
        let product = |separation: u32, resolution: u32| match separation.checked_mul(resolution) {
            None | Some(0) => Err(ValidationError::InvalidDimensions),
            Some(product) => Ok(product),
        };
        let separation = self.shared_separation;
        Ok(GridDivisor {
            columns: product(separation.columns, resolution.columns)?,
            rows: product(separation.rows, resolution.rows)?,
        })
    }

    /// The image area's size on the reference grid.
    pub(crate) fn image_area_size(&self) -> Dimensions {
        Dimensions {
            width: self.reference_grid.width - self.image_offset.x,
            height: self.reference_grid.height - self.image_offset.y,
        }
    }
}
