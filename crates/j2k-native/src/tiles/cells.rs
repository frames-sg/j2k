// SPDX-License-Identifier: MIT OR Apache-2.0

//! Partitions of the plane into cells anchored at (0, 0): precincts (B.6) and
//! code-blocks (B.7).

use crate::tiles::rect::{saturate, Span};

/// The size of the cells of a partition, as powers of two: 2^x by 2^y.
///
/// Used for precincts, (`PPx`, `PPy`), and for code-blocks, (xcb', ycb'). An
/// exponent is at most 15.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct CellSize {
    x: u8,
    y: u8,
}

impl CellSize {
    /// Cells of 2^`x_exponent` by 2^`y_exponent`, or `None` if an exponent is
    /// over 15.
    #[must_use]
    pub(crate) const fn new(x_exponent: u8, y_exponent: u8) -> Option<Self> {
        if x_exponent <= 15 && y_exponent <= 15 {
            Some(Self {
                x: x_exponent,
                y: y_exponent,
            })
        } else {
            None
        }
    }

    /// The exponent of the width.
    #[must_use]
    pub(crate) const fn x_exponent(self) -> u8 {
        self.x
    }

    /// The exponent of the height.
    #[must_use]
    pub(crate) const fn y_exponent(self) -> u8 {
        self.y
    }

    /// The width, 2^x.
    #[must_use]
    pub(crate) const fn width(self) -> u32 {
        1 << self.x
    }

    /// The height, 2^y.
    #[must_use]
    pub(crate) const fn height(self) -> u32 {
        1 << self.y
    }

    /// Cells of half the width and height: a precinct of resolution level
    /// r >= 1 as its sub-bands see it (B.7). There the exponents are at least 1.
    pub(crate) const fn halved(self) -> Self {
        Self {
            x: self.x.saturating_sub(1),
            y: self.y.saturating_sub(1),
        }
    }

    /// The smaller of both sizes on each axis.
    pub(crate) fn min(self, other: Self) -> Self {
        Self {
            x: self.x.min(other.x),
            y: self.y.min(other.y),
        }
    }
}

/// On one axis, the cells of size 2^`exponent` that meet a span.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Cells {
    exponent: u8,
    /// Number of the first cell, counted from coordinate 0.
    first: u32,
    count: u32,
}

impl Cells {
    /// The cells that meet `span`: none if it is empty, otherwise the
    /// difference in Equation (B-16).
    pub(crate) fn meeting(span: Span, exponent: u8) -> Self {
        let first = span.start() >> exponent;
        let count = if span.is_empty() {
            0
        } else {
            cells_up_to(span.end(), exponent) - first
        };
        Self {
            exponent,
            first,
            count,
        }
    }

    pub(crate) const fn count(self) -> u32 {
        self.count
    }

    /// Where the first cell starts, even if there is none.
    pub(crate) const fn corner(self) -> u32 {
        self.first << self.exponent
    }

    /// The same cells in units of a different size, 2^`exponent`.
    pub(crate) const fn with_exponent(self, exponent: u8) -> Self {
        Self { exponent, ..self }
    }

    /// Cell `index`, counted from the first one here. A cell that ends at 2^32
    /// is made one shorter, which loses nothing: no sample has the coordinate
    /// 2^32 - 1, because the end of a rectangle fits in 32 bits.
    pub(crate) fn get(self, index: u32) -> Option<Span> {
        if index >= self.count {
            return None;
        }
        let number = u64::from(self.first) + u64::from(index);
        let start = saturate(number << self.exponent);
        let end = saturate((number + 1) << self.exponent);
        Span::new(start, end)
    }
}

/// How many cells of 2^`exponent` it takes from 0 to `end`, a partial last one
/// included.
pub(crate) fn cells_up_to(end: u32, exponent: u8) -> u32 {
    end.div_ceil(1 << exponent)
}
