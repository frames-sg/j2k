// SPDX-License-Identifier: MIT OR Apache-2.0

//! The parameters of one component and its place in a tile (B.3).

use crate::tiles::cells::CellSize;
use crate::tiles::rect::Rect;
use crate::tiles::resolution::Resolution;

/// The largest number of decomposition levels, NL (Table A.15).
pub(crate) const MAX_LEVELS: u8 = 32;

/// Why parameters or rectangles do not describe a valid geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GeometryError {
    /// `XRsiz` or `YRsiz` is 0.
    Subsampling,
    /// NL is over 32.
    Levels,
    /// xcb or ycb is not in 2 to 10, or their sum is over 12.
    CodeBlockSize,
    /// The number of precinct sizes is not NL + 1.
    PrecinctCount,
    /// `PPx` or `PPy` is over 15, or is 0 at a resolution level other than 0.
    PrecinctSize {
        /// The resolution level.
        resolution: u8,
    },
    /// The precinct cannot belong to the sub-band.
    PrecinctOutsideSubBand,
}

/// The parameters of a component as they stand in the SIZ marker segment
/// (A.5.1) and in COD or COC (A.6.1, A.6.2), not checked yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ComponentParameters<'a> {
    /// `XRsiz`, the horizontal distance of samples on the reference grid.
    pub(crate) xrsiz: u8,
    /// `YRsiz`, the vertical distance.
    pub(crate) yrsiz: u8,
    /// NL, the number of decomposition levels.
    pub(crate) levels: u8,
    /// xcb, the exponent of the code-block width.
    pub(crate) xcb: u8,
    /// ycb, the exponent of the code-block height.
    pub(crate) ycb: u8,
    /// (`PPx`, `PPy`) for the resolution levels 0 to NL. Without precinct sizes
    /// in the marker segment both are 15 (Table A.13).
    pub(crate) precincts: &'a [(u8, u8)],
}

/// The checked parameters of a component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Component {
    xrsiz: u8,
    yrsiz: u8,
    levels: u8,
    code_block: CellSize,
    /// Those behind the last resolution level are not used.
    precincts: [CellSize; MAX_LEVELS as usize + 1],
}

impl Component {
    /// Checks the parameters.
    ///
    /// # Errors
    ///
    /// The first parameter that is out of its range, see [`GeometryError`].
    pub(crate) fn new(parameters: &ComponentParameters) -> Result<Self, GeometryError> {
        if parameters.xrsiz == 0 || parameters.yrsiz == 0 {
            return Err(GeometryError::Subsampling);
        }
        if parameters.levels > MAX_LEVELS {
            return Err(GeometryError::Levels);
        }
        Ok(Self {
            xrsiz: parameters.xrsiz,
            yrsiz: parameters.yrsiz,
            levels: parameters.levels,
            code_block: code_block_size(parameters.xcb, parameters.ycb)?,
            precincts: precinct_sizes(parameters.levels, parameters.precincts)?,
        })
    }

    /// (`XRsiz`, `YRsiz`).
    #[must_use]
    pub(crate) const fn subsampling(&self) -> (u8, u8) {
        (self.xrsiz, self.yrsiz)
    }

    /// NL, the number of decomposition levels.
    #[must_use]
    pub(crate) const fn levels(&self) -> u8 {
        self.levels
    }

    /// The number of resolution levels, NL + 1.
    #[must_use]
    pub(crate) const fn resolutions(&self) -> u8 {
        self.levels + 1
    }

    /// The tile-component, Equation (B-12). `tile` is the tile's rectangle on
    /// the reference grid.
    #[must_use]
    pub(crate) fn area(&self, tile: Rect) -> Rect {
        Rect {
            x: tile.x.thinned(self.xrsiz.into()),
            y: tile.y.thinned(self.yrsiz.into()),
        }
    }

    /// Resolution level `r` of the tile-component, `None` if `r` is over NL.
    #[must_use]
    pub(crate) fn resolution(&self, tile: Rect, r: u8) -> Option<Resolution> {
        let precinct = self.precinct_size(r)?;
        let area = self.area(tile);
        Some(Resolution::new(
            area,
            self.levels - r,
            r,
            precinct,
            self.code_block,
        ))
    }

    /// The precinct size at resolution level `r`, (`PPx`, `PPy`).
    #[must_use]
    pub(crate) fn precinct_size(&self, r: u8) -> Option<CellSize> {
        if r > self.levels {
            return None;
        }
        self.precincts.get(usize::from(r)).copied()
    }
}

/// xcb and ycb within the limits of Table A.18.
fn code_block_size(xcb: u8, ycb: u8) -> Result<CellSize, GeometryError> {
    let allowed = 2..=10;
    if !allowed.contains(&xcb) || !allowed.contains(&ycb) || xcb + ycb > 12 {
        return Err(GeometryError::CodeBlockSize);
    }
    CellSize::new(xcb, ycb).ok_or(GeometryError::CodeBlockSize)
}

/// `PPx` and `PPy` of all resolution levels within the limits of B.6 and
/// Table A.21.
fn precinct_sizes(
    levels: u8,
    exponents: &[(u8, u8)],
) -> Result<[CellSize; MAX_LEVELS as usize + 1], GeometryError> {
    if exponents.len() != usize::from(levels) + 1 {
        return Err(GeometryError::PrecinctCount);
    }
    let mut sizes = [CellSize::default(); MAX_LEVELS as usize + 1];
    for (resolution, (size, &(ppx, ppy))) in (0..).zip(sizes.iter_mut().zip(exponents)) {
        let error = GeometryError::PrecinctSize { resolution };
        if resolution > 0 && (ppx == 0 || ppy == 0) {
            return Err(error);
        }
        *size = CellSize::new(ppx, ppy).ok_or(error)?;
    }
    Ok(sizes)
}
