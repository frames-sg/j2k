// SPDX-License-Identifier: MIT OR Apache-2.0

//! The order of the packets of a tile (B.12).
//!
//! - `bounds`: progression order volumes and the checks on them (B.12.2),
//! - `by_index`: LRCP and RLCP, which count through the indices,
//! - `by_position`: RPCL, PCRL and CPRL, which merge the precincts of several
//!   components and resolution levels by their position,
//! - `position`: where the precincts are on the reference grid,
//! - `heap`: the priority queue for the merge,
//! - `changes`: progression order changes (A.6.6).

mod bounds;
mod by_index;
mod by_position;
mod changes;
mod heap;
mod position;

pub(crate) use bounds::{OrderError, Volume};
pub(crate) use by_position::Cursor;
pub(crate) use changes::{ChangeMemory, ChangedOrder, ProgressionChange};

use crate::tiles::tile::Tile;
use bounds::Limits;
use by_index::IndexWalk;
use by_position::PositionWalk;
use changes::Sent;
use core::iter::FusedIterator;

/// The five progression orders (Table A.16). L is for layer, R for resolution
/// level, C for component and P for the position of the precinct.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Progression {
    /// B.12.1.1
    Lrcp,
    /// B.12.1.2
    Rlcp,
    /// B.12.1.3
    Rpcl,
    /// B.12.1.4
    Pcrl,
    /// B.12.1.5
    Cprl,
}

/// The place of a packet: the four indices that B.12 loops over.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Packet {
    /// Layer, l.
    pub(crate) layer: u8,
    /// Resolution level, r.
    pub(crate) resolution: u8,
    /// Component, i.
    pub(crate) component: u16,
    /// Precinct in raster order, k.
    pub(crate) precinct: u64,
}

/// The packets of a tile, or of a part of it, in one progression order.
#[derive(Debug)]
pub(crate) struct PacketOrder<'t, 'm> {
    tile: Tile<'t>,
    cursors: &'m mut [Cursor],
    walk: Walk,
}

impl<'t, 'm> PacketOrder<'t, 'm> {
    /// How many [`Cursor`]s an order needs: none for LRCP and RLCP; for the
    /// others at most one for each pair of a component and a resolution level
    /// in `volume`. Takes constant time.
    ///
    /// # Errors
    ///
    /// [`OrderError::EmptyVolume`].
    pub(crate) fn cursors_needed(
        tile: &Tile,
        progression: Progression,
        volume: Volume,
    ) -> Result<usize, OrderError> {
        Ok(volume.within(tile)?.cursors_needed(progression))
    }

    /// At most how many steps the order takes that give no packet, because a
    /// component has no precincts at a resolution level.
    ///
    /// # Errors
    ///
    /// [`OrderError::EmptyVolume`].
    pub(crate) fn empty_steps(
        tile: &Tile,
        progression: Progression,
        volume: Volume,
    ) -> Result<u64, OrderError> {
        Ok(volume.within(tile)?.empty_steps(progression))
    }

    /// The packets of `volume` in the given order. `cursors` may be longer than
    /// needed, and what it contains does not matter.
    ///
    /// # Errors
    ///
    /// [`OrderError::EmptyVolume`] or [`OrderError::TooFewCursors`].
    pub(crate) fn new(
        tile: &Tile<'t>,
        progression: Progression,
        volume: Volume,
        cursors: &'m mut [Cursor],
    ) -> Result<Self, OrderError> {
        let limits = volume.within(tile)?;
        if cursors.len() < limits.cursors_needed(progression) {
            return Err(OrderError::TooFewCursors);
        }
        Ok(Self {
            tile: *tile,
            cursors,
            walk: Walk::new(progression, limits),
        })
    }

    /// How many of the next packets are further layers of the precinct of the
    /// last one. Always 0 for LRCP and RLCP, where layers of a precinct do not
    /// follow each other.
    #[must_use]
    pub(crate) fn layers_left(&self) -> u8 {
        self.walk.layers_left()
    }

    /// Passes over the next `count` layers of the precinct of the last packet,
    /// or over all that are left if there are fewer. Returns how many.
    pub(crate) fn skip_layers(&mut self, count: u8) -> u8 {
        self.walk.skip_layers(count)
    }
}

impl Iterator for PacketOrder<'_, '_> {
    type Item = Packet;

    fn next(&mut self) -> Option<Packet> {
        self.walk.next(&self.tile, self.cursors, Sent::NOTHING)
    }
}

impl FusedIterator for PacketOrder<'_, '_> {}

/// How far one progression has come. The memory it works on is passed to it
/// each time, so that it can be used again for the next progression.
#[derive(Clone, Copy, Debug)]
enum Walk {
    Index(IndexWalk),
    Position(PositionWalk),
}

impl Walk {
    fn new(progression: Progression, limits: Limits) -> Self {
        match progression {
            Progression::Lrcp | Progression::Rlcp => {
                Self::Index(IndexWalk::new(progression == Progression::Lrcp, limits))
            }
            Progression::Rpcl | Progression::Pcrl | Progression::Cprl => {
                Self::Position(PositionWalk::new(progression, limits))
            }
        }
    }

    fn next(&mut self, tile: &Tile, cursors: &mut [Cursor], sent: Sent) -> Option<Packet> {
        match self {
            Self::Index(walk) => walk.next(tile, sent),
            Self::Position(walk) => walk.next(tile, cursors, sent),
        }
    }

    fn layers_left(&self) -> u8 {
        match self {
            Self::Index(_) => 0,
            Self::Position(walk) => walk.layers_left(),
        }
    }

    fn skip_layers(&mut self, count: u8) -> u8 {
        match self {
            Self::Index(_) => 0,
            Self::Position(walk) => walk.skip_layers(count),
        }
    }
}
