// SPDX-License-Identifier: MIT OR Apache-2.0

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

/// Progression orders (Table A.16).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Progression {
    Lrcp,
    Rlcp,
    Rpcl,
    Pcrl,
    Cprl,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Packet {
    pub(crate) layer: u8,
    pub(crate) resolution: u8,
    pub(crate) component: u16,
    /// Precinct in raster order, k.
    pub(crate) precinct: u64,
}

#[derive(Debug)]
pub(crate) struct PacketOrder<'t, 'm> {
    tile: Tile<'t>,
    cursors: &'m mut [Cursor],
    walk: Walk,
}

impl<'t, 'm> PacketOrder<'t, 'm> {
    pub(crate) fn cursors_needed(
        tile: &Tile,
        progression: Progression,
        volume: Volume,
    ) -> Result<usize, OrderError> {
        Ok(volume.within(tile)?.cursors_needed(progression))
    }

    pub(crate) fn empty_steps(
        tile: &Tile,
        progression: Progression,
        volume: Volume,
    ) -> Result<u64, OrderError> {
        Ok(volume.within(tile)?.empty_steps(progression))
    }

    /// `cursors` may be longer than needed, and what it contains does not
    /// matter.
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

    /// Always 0 for LRCP and RLCP, whose layers are not consecutive.
    #[must_use]
    pub(crate) fn layers_left(&self) -> u8 {
        self.walk.layers_left()
    }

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

/// Scratch is passed per call so the next progression can reuse it.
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
