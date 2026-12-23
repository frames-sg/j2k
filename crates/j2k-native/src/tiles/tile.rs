// SPDX-License-Identifier: MIT OR Apache-2.0

//! A tile with all its components, as the packet orders need it.

use crate::tiles::component::Component;
use crate::tiles::rect::Rect;

/// The largest number of components, Csiz (Table A.9).
pub(crate) const MAX_COMPONENTS: u16 = 16_384;

/// Why a tile cannot have packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TileError {
    /// The rectangle has no points.
    EmptyArea,
    /// There are no components.
    NoComponents,
    /// There are more than [`MAX_COMPONENTS`].
    TooManyComponents,
    /// The number of layers is 0.
    NoLayers,
}

/// A tile: its rectangle on the reference grid, its components and its layers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tile<'a> {
    area: Rect,
    components: &'a [Component],
    component_count: u16,
    layers: u8,
    resolutions: u8,
}

impl<'a> Tile<'a> {
    /// A tile with the rectangle `area` on the reference grid, already clipped
    /// to the image area, Equations (B-7) to (B-10).
    ///
    /// # Errors
    ///
    /// See [`TileError`].
    pub(crate) fn new(
        area: Rect,
        components: &'a [Component],
        layers: u8,
    ) -> Result<Self, TileError> {
        if area.is_empty() {
            return Err(TileError::EmptyArea);
        }
        if layers == 0 {
            return Err(TileError::NoLayers);
        }
        let component_count = u16::try_from(components.len())
            .ok()
            .filter(|&count| count <= MAX_COMPONENTS)
            .ok_or(TileError::TooManyComponents)?;
        let resolutions = components
            .iter()
            .map(Component::resolutions)
            .max()
            .ok_or(TileError::NoComponents)?;
        Ok(Self {
            area,
            components,
            component_count,
            layers,
            resolutions,
        })
    }

    /// The rectangle on the reference grid.
    #[must_use]
    pub(crate) const fn area(&self) -> Rect {
        self.area
    }

    /// The number of components, Csiz.
    #[must_use]
    pub(crate) const fn component_count(&self) -> u16 {
        self.component_count
    }

    /// The number of layers, L.
    #[must_use]
    pub(crate) const fn layers(&self) -> u8 {
        self.layers
    }

    /// The largest number of resolution levels of any component, Nmax + 1 in
    /// B.12.1.1.
    #[must_use]
    pub(crate) const fn resolutions(&self) -> u8 {
        self.resolutions
    }

    /// The number of precincts of all components and resolution levels, one
    /// step for each pair of them. Times the layers it is the number of packets
    /// of the tile. Both products fit in 128 bits by far.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn precinct_count(&self) -> u128 {
        self.components
            .iter()
            .flat_map(|component| {
                (0..component.resolutions()).filter_map(|r| component.resolution(self.area, r))
            })
            .map(|resolution| u128::from(resolution.precinct_count()))
            .sum()
    }

    /// The number of precincts of one component and resolution level, 0 if the
    /// component does not have that level.
    pub(crate) fn precincts_of(&self, component: u16, resolution: u8) -> u64 {
        self.component(component)
            .and_then(|component| component.resolution(self.area, resolution))
            .map_or(0, |resolution| resolution.precinct_count())
    }

    pub(crate) fn component(&self, index: u16) -> Option<&'a Component> {
        self.components.get(usize::from(index))
    }
}
