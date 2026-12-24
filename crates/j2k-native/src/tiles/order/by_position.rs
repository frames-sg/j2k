// SPDX-License-Identifier: MIT OR Apache-2.0

//! RPCL, PCRL and CPRL (B.12.1.3 to B.12.1.5).
//!
//! The standard loops over every point of the tile and takes the next precinct
//! of a component and resolution level where the conditions for x and y hold.
//! The positions found that way strictly increase across and down (see
//! [`Steps::next`]), so the precincts come in raster order. Each pair of a
//! component and a resolution level is therefore a sorted list whose next entry
//! follows from the present one, and the progression is the merge of these
//! lists. That takes one [`Cursor`] for each pair and no memory for each
//! precinct.
//!
//! Neighbouring components with the same parameters have their precincts at the
//! same positions and share a cursor. Most images have few different
//! components, so that the merge has few lists.

use super::bounds::Limits;
use super::changes::Sent;
use super::position::Steps;
use super::{heap, Packet, Progression};
use crate::tiles::tile::Tile;

/// Memory for [`PacketOrder`](super::PacketOrder) and
/// [`ChangedOrder`](super::ChangedOrder), 24 bytes. The caller lends a slice of
/// default values.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Cursor {
    // The next precinct and its position on the reference grid.
    precinct: u64,
    y: u32,
    x: u32,
    // It is the next one of `component`, and behind that of all others up to
    // `run_end`. Those from `run_start` on have had it.
    component: u16,
    run_start: u16,
    run_end: u16,
    resolution: u8,
}

const _: () = assert!(size_of::<Cursor>() == 24);

impl Cursor {
    /// The first precinct of a component and resolution level, if any.
    fn first(tile: &Tile, component: u16, resolution: u8) -> Option<Self> {
        if tile.precincts_of(component, resolution) == 0 {
            return None;
        }
        let (across, down) = Steps::of(tile.component(component)?, resolution)?;
        Some(Self {
            precinct: 0,
            y: down.first(tile.area().y)?,
            x: across.first(tile.area().x)?,
            component,
            run_start: component,
            run_end: component + 1,
            resolution,
        })
    }

    /// Takes in one more component. `false` if it is not the next one or
    /// differs from the others.
    fn extend(&mut self, tile: &Tile, component: u16, resolution: u8) -> bool {
        let fits = (self.run_end, self.resolution) == (component, resolution)
            && tile.component(self.run_start) == tile.component(component);
        self.run_end += u16::from(fits);
        fits
    }

    /// The same precinct of the next component, or the next precinct in raster
    /// order of the first one. `None` at the end.
    fn next(self, tile: &Tile) -> Option<Self> {
        if self.component + 1 < self.run_end {
            return Some(Self {
                component: self.component + 1,
                ..self
            });
        }
        let (across, down) = Steps::of(tile.component(self.component)?, self.resolution)?;
        let (y, x) = match across.next(tile.area().x, self.x) {
            Some(x) => (self.y, x),
            None => (
                down.next(tile.area().y, self.y)?,
                across.first(tile.area().x)?,
            ),
        };
        Some(Self {
            precinct: self.precinct + 1,
            y,
            x,
            component: self.run_start,
            ..self
        })
    }

    /// What decides the order, from the highest bits down: y, x, component and
    /// resolution level. RPCL merges one resolution level at a time and CPRL one
    /// component, so the same key is right for all three.
    fn key(&self) -> u128 {
        (u128::from(self.y) << 56)
            | (u128::from(self.x) << 24)
            | (u128::from(self.component) << 8)
            | u128::from(self.resolution)
    }
}

/// The state of one position progression. The first `live` cursors are a heap
/// with the pairs that still have precincts.
#[derive(Clone, Copy, Debug)]
pub(super) struct PositionWalk {
    progression: Progression,
    /// What has not been put into the heap yet.
    waiting: Limits,
    live: usize,
    /// The next packet of the present precinct, unless its layer is the end of
    /// the layers.
    at: Packet,
}

impl PositionWalk {
    pub(super) fn new(progression: Progression, limits: Limits) -> Self {
        Self {
            progression,
            waiting: limits,
            live: 0,
            at: Packet {
                layer: limits.layer_end,
                ..Packet::default()
            },
        }
    }

    pub(super) fn layers_left(&self) -> u8 {
        self.waiting.layer_end - self.at.layer
    }

    pub(super) fn skip_layers(&mut self, count: u8) -> u8 {
        let skipped = count.min(self.layers_left());
        self.at.layer += skipped;
        skipped
    }

    pub(super) fn next(
        &mut self,
        tile: &Tile,
        cursors: &mut [Cursor],
        sent: Sent,
    ) -> Option<Packet> {
        if self.layers_left() == 0 {
            self.at = self.next_precinct(tile, cursors, sent)?;
        }
        let packet = self.at;
        self.at.layer += 1;
        Some(packet)
    }

    /// Takes the first precinct from the heap, as the packet of its first layer
    /// that is to come.
    fn next_precinct(&mut self, tile: &Tile, cursors: &mut [Cursor], sent: Sent) -> Option<Packet> {
        while self.live == 0 {
            let group = self.next_group()?;
            self.live = fill(cursors, group, tile, sent);
        }
        let heap = cursors.get_mut(..self.live)?;
        let first = *heap.first()?;
        if let Some(next) = first.next(tile) {
            heap[0] = next;
        } else {
            self.live -= 1;
            heap.swap(0, self.live);
        }
        heap::sift_down(&mut heap[..self.live], 0, Cursor::key);
        let layers_sent = sent.layers(first.component, first.resolution);
        Some(Packet {
            layer: layers_sent.max(self.waiting.layer_start),
            resolution: first.resolution,
            component: first.component,
            precinct: first.precinct,
        })
    }

    /// Splits off the part that is merged next: one resolution level, one
    /// component, or everything.
    fn next_group(&mut self) -> Option<Limits> {
        let waiting = &mut self.waiting;
        if waiting.are_empty() {
            return None;
        }
        let mut group = *waiting;
        match self.progression {
            Progression::Rpcl => {
                waiting.resolution_start += 1;
                group.resolution_end = waiting.resolution_start;
            }
            Progression::Cprl => {
                waiting.component_start += 1;
                group.component_end = waiting.component_start;
            }
            _ => waiting.component_start = waiting.component_end,
        }
        Some(group)
    }
}

/// Puts the first precinct of every pair in `group` that still has layers to
/// send into a heap at the start of `cursors`. Returns its length.
fn fill(cursors: &mut [Cursor], group: Limits, tile: &Tile, sent: Sent) -> usize {
    let mut live = 0;
    for (component, r) in group.pairs() {
        if sent.layers(component, r) >= group.layer_end {
            continue;
        }
        if let Some(last) = cursors[..live].last_mut() {
            if last.extend(tile, component, r) {
                continue;
            }
        }
        if let Some(cursor) = Cursor::first(tile, component, r) {
            cursors[live] = cursor;
            live += 1;
        }
    }
    heap::build(&mut cursors[..live], Cursor::key);
    live
}
