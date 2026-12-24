// SPDX-License-Identifier: MIT OR Apache-2.0

//! Progression order volumes (B.12.2).

use super::Progression;
use crate::tiles::tile::Tile;

/// Why packets cannot be put in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum OrderError {
    /// No layer, no resolution level or no component is within the bounds and
    /// in the tile.
    EmptyVolume,
    /// The slice of cursors is too short.
    TooFewCursors,
    /// The slice for the number of layers sent is too short.
    TooFewSent,
}

/// The bounds of the loops of B.12.1, Equation (B-21). Starts are included, ends
/// are not. An end may be more than the tile has, and then means all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Volume {
    /// First layer.
    pub(crate) layer_start: u16,
    /// Layer behind the last one, `LYEpoc`.
    pub(crate) layer_end: u16,
    /// First resolution level, `RSpoc`.
    pub(crate) resolution_start: u8,
    /// Resolution level behind the last one, `REpoc`.
    pub(crate) resolution_end: u8,
    /// First component, `CSpoc`.
    pub(crate) component_start: u16,
    /// Component behind the last one, `CEpoc`.
    pub(crate) component_end: u16,
}

impl Volume {
    /// All packets of a tile.
    pub(crate) const ALL: Self = Self {
        layer_start: 0,
        layer_end: u16::MAX,
        resolution_start: 0,
        resolution_end: u8::MAX,
        component_start: 0,
        component_end: u16::MAX,
    };

    /// Lowers the ends to what the tile has.
    pub(super) fn within(self, tile: &Tile) -> Result<Limits, OrderError> {
        let layer_end = self.layer_end.min(tile.layers().into());
        let limits = Limits {
            layer_start: narrow(self.layer_start),
            layer_end: narrow(layer_end),
            resolution_start: self.resolution_start,
            resolution_end: self.resolution_end.min(tile.resolutions()),
            component_start: self.component_start,
            component_end: self.component_end.min(tile.component_count()),
        };
        if limits.are_empty() {
            Err(OrderError::EmptyVolume)
        } else {
            Ok(limits)
        }
    }
}

/// A layer as `u8`. Those that do not fit become 255, which is behind the last
/// layer of any tile.
fn narrow(layer: u16) -> u8 {
    u8::try_from(layer).unwrap_or(u8::MAX)
}

/// A volume that lies within the tile.
#[derive(Clone, Copy, Debug)]
pub(super) struct Limits {
    pub(super) layer_start: u8,
    pub(super) layer_end: u8,
    pub(super) resolution_start: u8,
    pub(super) resolution_end: u8,
    pub(super) component_start: u16,
    pub(super) component_end: u16,
}

impl Limits {
    pub(super) fn are_empty(self) -> bool {
        self.layer_start >= self.layer_end
            || self.resolution_start >= self.resolution_end
            || self.component_start >= self.component_end
    }

    /// The pairs of a component and a resolution level: all components of the
    /// first level, then all of the next.
    pub(super) fn pairs(self) -> impl Iterator<Item = (u16, u8)> {
        let components = self.component_start..self.component_end;
        (self.resolution_start..self.resolution_end)
            .flat_map(move |r| components.clone().map(move |component| (component, r)))
    }

    /// At most how often a walk looks at a pair without giving a packet: LRCP
    /// and RLCP once for each layer, the others once. One more time records
    /// what has been sent.
    pub(super) fn empty_steps(self, progression: Progression) -> u64 {
        let resolutions = u64::from(self.resolution_end - self.resolution_start);
        let components = u64::from(self.component_end - self.component_start);
        let turns = match progression {
            Progression::Lrcp | Progression::Rlcp => {
                u64::from(self.layer_end - self.layer_start) + 1
            }
            Progression::Rpcl | Progression::Pcrl | Progression::Cprl => 2,
        };
        resolutions * components * turns
    }

    /// The number of pairs that are merged at the same time: RPCL finishes one
    /// resolution level before the next, CPRL one component before the next.
    pub(super) fn cursors_needed(self, progression: Progression) -> usize {
        let resolutions = usize::from(self.resolution_end - self.resolution_start);
        let components = usize::from(self.component_end - self.component_start);
        match progression {
            Progression::Lrcp | Progression::Rlcp => 0,
            Progression::Rpcl => components,
            Progression::Pcrl => components * resolutions,
            Progression::Cprl => resolutions,
        }
    }
}
