// SPDX-License-Identifier: MIT OR Apache-2.0

//! Code-blocks of a precinct in one sub-band (B.7).

use crate::tiles::cells::{cells_up_to, CellSize, Cells};
use crate::tiles::component::GeometryError;
use crate::tiles::rect::{Rect, Span};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CodeBlockGrid {
    sub_band: Rect,
    across: Cells,
    down: Cells,
}

impl CodeBlockGrid {
    /// Use the sub-band, precinct and code-block size from one resolution.
    /// Count rows and columns independently. A zero-width sub-band can still
    /// have rows.
    ///
    /// # Errors
    ///
    /// [`GeometryError::PrecinctOutsideSubBand`] indicates a code-block
    /// boundary separates the precinct and sub-band.
    pub(crate) fn new(
        sub_band: Rect,
        precinct: Rect,
        size: CellSize,
    ) -> Result<Self, GeometryError> {
        Ok(Self {
            sub_band,
            across: common_cells(sub_band.x, precinct.x, size.x_exponent())?,
            down: common_cells(sub_band.y, precinct.y, size.y_exponent())?,
        })
    }

    #[must_use]
    pub(crate) const fn columns(&self) -> u32 {
        self.across.count()
    }

    #[must_use]
    pub(crate) const fn rows(&self) -> u32 {
        self.down.count()
    }

    #[must_use]
    pub(crate) fn count(&self) -> u64 {
        u64::from(self.columns()) * u64::from(self.rows())
    }

    /// The upper left corner (x, y) of the first code-block before it is
    /// clipped: multiples of the code-block width and height.
    #[must_use]
    pub(crate) const fn corner(&self) -> (u32, u32) {
        (self.across.corner(), self.down.corner())
    }

    /// The samples of the code-block in `column` and `row`: its cell of the
    /// partition, clipped to the sub-band. `None` outside the grid.
    #[must_use]
    pub(crate) fn code_block(&self, column: u32, row: u32) -> Option<Rect> {
        Some(Rect {
            x: clip(self.across.get(column)?, self.sub_band.x)?,
            y: clip(self.down.get(row)?, self.sub_band.y)?,
        })
    }
}

fn clip(a: Span, b: Span) -> Option<Span> {
    Span::new(a.start().max(b.start()), a.end().min(b.end()))
}

fn common_cells(sub_band: Span, precinct: Span, exponent: u8) -> Result<Cells, GeometryError> {
    if let Some(common) = clip(sub_band, precinct) {
        return Ok(Cells::meeting(common, exponent));
    }
    let start = sub_band.start().max(precinct.start());
    let end = sub_band.end().min(precinct.end());
    let within_rounding = start >> exponent <= cells_up_to(end, exponent);
    if within_rounding || sub_band.is_empty() {
        let nothing = Span::new(start, start).unwrap_or_default();
        Ok(Cells::meeting(nothing, exponent))
    } else {
        Err(GeometryError::PrecinctOutsideSubBand)
    }
}
