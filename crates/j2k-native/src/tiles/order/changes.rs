// SPDX-License-Identifier: MIT OR Apache-2.0

//! Progression order changes (A.6.6, B.12.2).
//!
//! A packet that is in the volumes of several changes is sent with the first of
//! them. All packets of a change come before the next change, and each change
//! starts with layer 0. So of every precinct of a component and resolution
//! level the same first layers have been sent, up to the largest `LYEpoc` of the
//! changes before that had this pair in their bounds. One number for each pair
//! records everything; a mark for each packet is not needed.

use super::bounds::Limits;
use super::{Cursor, OrderError, Packet, Progression, Volume, Walk};
use crate::tiles::tile::Tile;
use core::iter::FusedIterator;

/// One progression order change with the names of Table A.32. Layers always
/// start with 0.
///
/// Where the marker segment has `CEpoc` = 0, meaning 256, the caller puts in
/// 256 or any larger number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProgressionChange {
    /// The order, `Ppoc`.
    pub(crate) progression: Progression,
    /// First resolution level, `RSpoc`.
    pub(crate) resolution_start: u8,
    /// Resolution level behind the last one, `REpoc`.
    pub(crate) resolution_end: u8,
    /// First component, `CSpoc`.
    pub(crate) component_start: u16,
    /// Component behind the last one, `CEpoc`.
    pub(crate) component_end: u16,
    /// Layer behind the last one, `LYEpoc`.
    pub(crate) layer_end: u16,
}

impl ProgressionChange {
    fn within(&self, tile: &Tile) -> Result<Limits, OrderError> {
        let volume = Volume {
            layer_start: 0,
            layer_end: self.layer_end,
            resolution_start: self.resolution_start,
            resolution_end: self.resolution_end,
            component_start: self.component_start,
            component_end: self.component_end,
        };
        volume.within(tile)
    }
}

/// The lengths of the slices that [`ChangedOrder`] needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct ChangeMemory {
    /// Number of [`Cursor`]s.
    pub(crate) cursors: usize,
    /// Number of bytes that record the layers sent: one for each component and
    /// resolution level of the tile.
    pub(crate) sent: usize,
    /// At most how many steps the changes take that give no packet, because it
    /// was sent before or there is none.
    pub(crate) empty_steps: u64,
}

impl ChangeMemory {
    /// What a list of changes needs, found in one step for each change.
    ///
    /// # Errors
    ///
    /// [`OrderError::EmptyVolume`] if that is true of any of the changes.
    pub(crate) fn needed(tile: &Tile, changes: &[ProgressionChange]) -> Result<Self, OrderError> {
        let mut cursors = 0;
        let mut empty_steps = 0_u64;
        for change in changes {
            let limits = change.within(tile)?;
            empty_steps = empty_steps.saturating_add(limits.empty_steps(change.progression));
            cursors = limits.cursors_needed(change.progression).max(cursors);
        }
        Ok(Self {
            cursors,
            sent: usize::from(tile.component_count()) * usize::from(tile.resolutions()),
            empty_steps,
        })
    }
}

/// The packets of a tile with progression order changes: those of each change
/// in turn, without the packets that have come before. The sequence ends after
/// the last change, also if that leaves out packets of the tile.
///
/// The time to pass over what has been sent before is not bounded by the number
/// of packets: LRCP and RLCP look at each pair of a component and a resolution
/// level in the bounds of a change once for each layer, the other orders once.
/// So there can be up to (changes) * (layers) * (components) * (resolution
/// levels) steps, and a caller with untrusted data should limit
/// [`ChangeMemory::empty_steps`].
#[derive(Debug)]
pub(crate) struct ChangedOrder<'t, 'm> {
    tile: Tile<'t>,
    /// The changes behind the present one.
    changes: &'t [ProgressionChange],
    present: Option<(Limits, Walk)>,
    cursors: &'m mut [Cursor],
    sent: &'m mut [u8],
}

impl<'t, 'm> ChangedOrder<'t, 'm> {
    /// The packets of all `changes`. The slices may be longer than
    /// [`ChangeMemory::needed`] says, and what they contain does not matter.
    ///
    /// # Errors
    ///
    /// [`OrderError::EmptyVolume`] if that is true of any of the changes,
    /// [`OrderError::TooFewCursors`] or [`OrderError::TooFewSent`].
    pub(crate) fn new(
        tile: &Tile<'t>,
        changes: &'t [ProgressionChange],
        cursors: &'m mut [Cursor],
        sent: &'m mut [u8],
    ) -> Result<Self, OrderError> {
        let needed = ChangeMemory::needed(tile, changes)?;
        if cursors.len() < needed.cursors {
            return Err(OrderError::TooFewCursors);
        }
        let sent = sent.get_mut(..needed.sent).ok_or(OrderError::TooFewSent)?;
        sent.fill(0);
        Ok(Self {
            tile: *tile,
            changes,
            present: None,
            cursors,
            sent,
        })
    }

    /// How many of the next packets are further layers of the precinct of the
    /// last one, as [`PacketOrder::layers_left`](super::PacketOrder::layers_left).
    #[must_use]
    pub(crate) fn layers_left(&self) -> u8 {
        self.present.map_or(0, |(_, walk)| walk.layers_left())
    }

    /// Passes over the next `count` layers of the precinct of the last packet,
    /// as [`PacketOrder::skip_layers`](super::PacketOrder::skip_layers). They
    /// count as sent.
    pub(crate) fn skip_layers(&mut self, count: u8) -> u8 {
        self.present
            .as_mut()
            .map_or(0, |(_, walk)| walk.skip_layers(count))
    }

    /// Starts with the next change. `None` after the last one.
    fn open_next(&mut self) -> Option<(Limits, Walk)> {
        let (change, rest) = self.changes.split_first()?;
        self.changes = rest;
        // `new` has seen that no change is empty.
        let limits = change.within(&self.tile).ok()?;
        Some((limits, Walk::new(change.progression, limits)))
    }

    /// Records that all layers within `limits` have been sent.
    fn close(&mut self, limits: Limits) {
        for (component, r) in limits.pairs() {
            let place = place(component, r, self.tile.resolutions());
            if let Some(sent) = self.sent.get_mut(place) {
                *sent = limits.layer_end.max(*sent);
            }
        }
    }
}

impl Iterator for ChangedOrder<'_, '_> {
    type Item = Packet;

    fn next(&mut self) -> Option<Packet> {
        loop {
            if let Some((limits, walk)) = &mut self.present {
                let sent = Sent::new(self.sent, &self.tile);
                if let Some(packet) = walk.next(&self.tile, self.cursors, sent) {
                    return Some(packet);
                }
                let finished = *limits;
                self.close(finished);
            }
            self.present = self.open_next();
            self.present?;
        }
    }
}

impl FusedIterator for ChangedOrder<'_, '_> {}

/// How many layers have been sent for each component and resolution level.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sent<'a> {
    layers: &'a [u8],
    resolutions: u8,
}

impl<'a> Sent<'a> {
    /// For a progression without changes.
    pub(super) const NOTHING: Self = Self {
        layers: &[],
        resolutions: 0,
    };

    fn new(layers: &'a [u8], tile: &Tile) -> Self {
        Self {
            layers,
            resolutions: tile.resolutions(),
        }
    }

    pub(super) fn layers(self, component: u16, resolution: u8) -> u8 {
        let place = place(component, resolution, self.resolutions);
        self.layers.get(place).copied().unwrap_or(0)
    }
}

/// The place of a pair in the record: all resolution levels of component 0
/// first, `resolutions` of them for each component.
fn place(component: u16, resolution: u8, resolutions: u8) -> usize {
    usize::from(component) * usize::from(resolutions) + usize::from(resolution)
}
