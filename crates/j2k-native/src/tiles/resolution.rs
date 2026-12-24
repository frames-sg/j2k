// SPDX-License-Identifier: MIT OR Apache-2.0

//! Resolution levels, their sub-bands (B.5) and precincts (B.6).

use crate::tiles::cells::{CellSize, Cells};
use crate::tiles::rect::Rect;

/// Which filters made a sub-band (Table B.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Orientation {
    /// Low-pass in both directions.
    Ll,
    /// High-pass horizontally.
    Hl,
    /// High-pass vertically.
    Lh,
    /// High-pass in both directions.
    Hh,
}

impl Orientation {
    /// (xob, yob) of Table B.1.
    const fn high_pass(self) -> (bool, bool) {
        match self {
            Self::Ll => (false, false),
            Self::Hl => (true, false),
            Self::Lh => (false, true),
            Self::Hh => (true, true),
        }
    }
}

/// One resolution level of a tile-component. Made by
/// [`Component::resolution`](crate::tiles::Component::resolution).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Resolution {
    /// The tile-component, (B-12).
    component_area: Rect,
    area: Rect,
    r: u8,
    /// nb, see `Resolution::decomposition_level`.
    level: u8,
    /// Precincts across and down, in the coordinates of this resolution level.
    across: Cells,
    down: Cells,
    precinct: CellSize,
    code_block: CellSize,
}

impl Resolution {
    /// Resolution level `r` = NL - `n` of a tile-component; `precinct` is
    /// (`PPx`, `PPy`) and `code_block` (xcb, ycb).
    pub(crate) fn new(
        component_area: Rect,
        n: u8,
        r: u8,
        precinct: CellSize,
        code_block: CellSize,
    ) -> Self {
        let area = Rect {
            x: component_area.x.thinned(1 << n),
            y: component_area.y.thinned(1 << n),
        };
        // Size of a precinct in the sub-bands: they have half the samples of
        // the resolution level, except for the only sub-band of level 0.
        let (level, in_sub_bands) = if r == 0 {
            (n, precinct)
        } else {
            (n + 1, precinct.halved())
        };
        Self {
            component_area,
            area,
            r,
            level,
            across: Cells::meeting(area.x, precinct.x_exponent()),
            down: Cells::meeting(area.y, precinct.y_exponent()),
            precinct: in_sub_bands,
            code_block: code_block.min(in_sub_bands),
        }
    }

    /// The samples of this resolution level, Equation (B-14).
    #[must_use]
    pub(crate) const fn area(&self) -> Rect {
        self.area
    }

    /// nb, the decomposition level that the sub-bands belong to: NL for
    /// resolution level 0, otherwise NL + 1 - r.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn decomposition_level(&self) -> u8 {
        self.level
    }

    /// The sub-bands of this resolution level in the order in which a packet
    /// has them (B.9).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn orientations(&self) -> &'static [Orientation] {
        if self.r == 0 {
            &[Orientation::Ll]
        } else {
            &[Orientation::Hl, Orientation::Lh, Orientation::Hh]
        }
    }

    /// The samples of a sub-band, Equation (B-15). `None` if it belongs to
    /// another resolution level: LL is at level 0, the others are above it.
    #[must_use]
    pub(crate) fn sub_band(&self, orientation: Orientation) -> Option<Rect> {
        if (orientation == Orientation::Ll) != (self.r == 0) {
            return None;
        }
        let (x_high, y_high) = orientation.high_pass();
        Some(Rect {
            x: self.component_area.x.sub_band(self.level, x_high),
            y: self.component_area.y.sub_band(self.level, y_high),
        })
    }

    /// numprecinctswide of Equation (B-16).
    #[must_use]
    pub(crate) const fn precincts_wide(&self) -> u32 {
        self.across.count()
    }

    /// numprecinctshigh of Equation (B-16).
    #[must_use]
    pub(crate) const fn precincts_high(&self) -> u32 {
        self.down.count()
    }

    /// numprecincts, the product of both. It is below 2^64, because each factor
    /// is below 2^32.
    #[must_use]
    pub(crate) fn precinct_count(&self) -> u64 {
        u64::from(self.precincts_wide()) * u64::from(self.precincts_high())
    }

    /// Precinct `k`, counted in raster order, in the coordinates of the
    /// sub-bands of this resolution level (B.7). It is a whole cell of the
    /// partition, not clipped to any sub-band; only an end at 2^32 is given as
    /// 2^32 - 1. `None` if there is no such precinct.
    #[must_use]
    pub(crate) fn precinct(&self, k: u64) -> Option<Rect> {
        let wide = u64::from(self.precincts_wide());
        let row = u32::try_from(k.checked_div(wide)?).ok()?;
        let column = u32::try_from(k % wide).ok()?;
        let x = self.across.with_exponent(self.precinct.x_exponent());
        let y = self.down.with_exponent(self.precinct.y_exponent());
        Some(Rect {
            x: x.get(column)?,
            y: y.get(row)?,
        })
    }

    /// The size of the code-blocks, (xcb', ycb') of Equations (B-17) and
    /// (B-18).
    #[must_use]
    pub(crate) const fn code_block_size(&self) -> CellSize {
        self.code_block
    }
}
