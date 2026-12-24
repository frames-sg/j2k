// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rectangles as pairs of intervals.
//!
//! Every equation of B.3 to B.7 treats x and y alike, so the arithmetic is
//! written once, for a [`Span`] on one axis.

use core::ops::Range;

/// The coordinates from `start` to `end` on one axis, `end` not included.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Span {
    start: u32,
    end: u32,
}

impl Span {
    /// The span from `start` to `end`, or `None` if `start` is behind `end`.
    #[must_use]
    pub(crate) const fn new(start: u32, end: u32) -> Option<Self> {
        if start <= end {
            Some(Self { start, end })
        } else {
            None
        }
    }

    /// The first coordinate.
    #[must_use]
    pub(crate) const fn start(self) -> u32 {
        self.start
    }

    /// The coordinate behind the last one.
    #[must_use]
    pub(crate) const fn end(self) -> u32 {
        self.end
    }

    /// How many coordinates there are.
    #[must_use]
    pub(crate) const fn len(self) -> u32 {
        self.end - self.start
    }

    /// Whether there are none.
    #[must_use]
    pub(crate) const fn is_empty(self) -> bool {
        self.start == self.end
    }

    /// The coordinates of `range`. If it runs backwards, an empty span at its
    /// start.
    fn covering(range: Range<u32>) -> Self {
        Self {
            start: range.start,
            end: range.end.max(range.start),
        }
    }

    /// The coordinates in both spans. `None` if they don't even touch.
    fn common(self, other: Self) -> Option<Self> {
        Self::new(self.start.max(other.start), self.end.min(other.end))
    }

    const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }

    /// From the start of the first of two spans to the end of the last.
    fn hull(self, other: Self) -> Self {
        Self {
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }

    /// The samples of this span that are kept when only every `spacing`-th one
    /// is, counted from coordinate 0: both ends divided by `spacing` and
    /// rounded up, as in Equations (B-12) and (B-14).
    pub(crate) fn thinned(self, spacing: u64) -> Self {
        self.map(|v| v.div_ceil(spacing))
    }

    /// The low-pass (`high` false) or high-pass samples of decomposition level
    /// `level` >= 1, Equation (B-15).
    ///
    /// The equation subtracts 2^(nb - 1) before it divides by 2^nb. Where that
    /// gives a negative number it is above -1 after the division and rounds up
    /// to 0, which is also what subtracting down to 0 gives.
    pub(crate) fn sub_band(self, level: u8, high: bool) -> Self {
        let spacing = 1_u64 << level;
        let offset = if high { spacing / 2 } else { 0 };
        self.map(|v| v.saturating_sub(offset).div_ceil(spacing))
    }

    /// Applies a function that keeps the order and never increases a value.
    fn map(self, f: impl Fn(u64) -> u64) -> Self {
        Self {
            start: saturate(f(u64::from(self.start))),
            end: saturate(f(u64::from(self.end))),
        }
    }
}

/// `value`, or the largest coordinate if it is larger.
pub(crate) fn saturate(value: u64) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// A rectangle: the points with their x in one span and their y in another.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Rect {
    /// The columns.
    pub(crate) x: Span,
    /// The rows.
    pub(crate) y: Span,
}

impl Rect {
    /// The rectangle with the upper left corner (`x0`, `y0`) and the lower
    /// right corner (`x1`, `y1`), the latter not included. `None` if a start is
    /// behind its end.
    #[must_use]
    pub(crate) const fn new(x0: u32, y0: u32, x1: u32, y1: u32) -> Option<Self> {
        match (Span::new(x0, x1), Span::new(y0, y1)) {
            (Some(x), Some(y)) => Some(Self { x, y }),
            _ => None,
        }
    }

    /// The rectangle of these columns and rows. A range that runs backwards
    /// leaves it empty.
    pub(crate) fn spanning(columns: Range<u32>, rows: Range<u32>) -> Self {
        Self {
            x: Span::covering(columns),
            y: Span::covering(rows),
        }
    }

    /// The rectangle of `width` columns from `x` on and `height` rows from `y`
    /// on.
    pub(crate) fn with_size(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self::spanning(x..x + width, y..y + height)
    }

    /// The number of columns.
    pub(crate) const fn width(self) -> u32 {
        self.x.len()
    }

    /// The number of rows.
    pub(crate) const fn height(self) -> u32 {
        self.y.len()
    }

    /// What both rectangles cover. For two that don't even touch that is the
    /// empty rectangle at the origin.
    pub(crate) fn intersect(self, other: Self) -> Self {
        match (self.x.common(other.x), self.y.common(other.y)) {
            (Some(x), Some(y)) => Self { x, y },
            _ => Self::default(),
        }
    }

    /// The smallest rectangle around both. An empty one adds nothing.
    pub(crate) fn union(self, other: Self) -> Self {
        match (self.is_empty(), other.is_empty()) {
            (true, _) => other,
            (false, true) => self,
            (false, false) => Self {
                x: self.x.hull(other.x),
                y: self.y.hull(other.y),
            },
        }
    }

    /// This rectangle with `margin` more points on every side, as far as
    /// `bounds` go.
    pub(crate) fn expanded_within(self, margin: u32, bounds: Self) -> Self {
        let grow = |span: Span, limit: Span| {
            let start = span.start.saturating_sub(margin).max(limit.start);
            start..span.end.saturating_add(margin).min(limit.end)
        };
        Self::spanning(grow(self.x, bounds.x), grow(self.y, bounds.y))
    }

    /// Whether the rectangles overlap. An empty one does if it lies between
    /// the points of the other.
    pub(crate) fn intersects(self, other: Self) -> bool {
        self.x.overlaps(other.x) && self.y.overlaps(other.y)
    }

    /// Whether the rectangle has no points.
    #[must_use]
    pub(crate) const fn is_empty(self) -> bool {
        self.x.is_empty() || self.y.is_empty()
    }
}
