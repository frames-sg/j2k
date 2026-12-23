// SPDX-License-Identifier: MIT OR Apache-2.0

//! LRCP and RLCP (B.12.1.1, B.12.1.2).

use super::bounds::Limits;
use super::changes::Sent;
use super::Packet;
use crate::tiles::tile::Tile;

/// The state of the four nested loops.
#[derive(Clone, Copy, Debug)]
pub(super) struct IndexWalk {
    limits: Limits,
    /// Whether the outer loop is the one over layers (LRCP).
    layer_first: bool,
    /// The next packet, if its precinct is less than `precincts`.
    at: Packet,
    /// Precincts of the present component and resolution level; `None` before
    /// they have been counted.
    precincts: Option<u64>,
}

impl IndexWalk {
    pub(super) fn new(layer_first: bool, limits: Limits) -> Self {
        Self {
            limits,
            layer_first,
            at: Packet {
                layer: limits.layer_start,
                resolution: limits.resolution_start,
                component: limits.component_start,
                precinct: 0,
            },
            precincts: None,
        }
    }

    pub(super) fn next(&mut self, tile: &Tile, sent: Sent) -> Option<Packet> {
        loop {
            let precincts = match self.precincts {
                Some(count) => count,
                None => *self.precincts.insert(self.count(tile, sent)),
            };
            if self.at.precinct < precincts {
                let packet = self.at;
                self.at.precinct += 1;
                return Some(packet);
            }
            self.at = self.next_loop()?;
            self.precincts = None;
        }
    }

    /// How many packets the innermost loop gives: none if this layer has been
    /// sent before.
    fn count(&self, tile: &Tile, sent: Sent) -> u64 {
        let Packet {
            layer,
            resolution,
            component,
            ..
        } = self.at;
        if layer < sent.layers(component, resolution) {
            0
        } else {
            tile.precincts_of(component, resolution)
        }
    }

    /// The first precinct of the next component, or of the next turn of an
    /// outer loop. `None` at the end of the outermost.
    fn next_loop(&self) -> Option<Packet> {
        let Limits {
            layer_start,
            layer_end,
            resolution_start,
            resolution_end,
            component_start,
            component_end,
        } = self.limits;
        let mut next = Packet {
            precinct: 0,
            component: self.at.component + 1,
            ..self.at
        };
        if next.component < component_end {
            return Some(next);
        }
        next.component = component_start;
        let more_layers = next.layer + 1 < layer_end;
        let more_resolutions = next.resolution + 1 < resolution_end;
        match (self.layer_first, more_layers, more_resolutions) {
            (true, _, true) => next.resolution += 1,
            (true, true, false) => {
                next.resolution = resolution_start;
                next.layer += 1;
            }
            (false, true, _) => next.layer += 1,
            (false, false, true) => {
                next.layer = layer_start;
                next.resolution += 1;
            }
            (_, false, false) => return None,
        }
        Some(next)
    }
}
