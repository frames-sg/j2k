// SPDX-License-Identifier: MIT OR Apache-2.0

//! The order in which the packets of a tile follow each other (T.800 B.12),
//! with the memory for it charged to the decode.

use alloc::vec::Vec;

use super::tile::TileToDecode;
use crate::error::{DecodeError, DecodingError, Result, ValidationError};
use crate::headers::segments::{self, ProgressionOrder};
use crate::j2c::decode::DecodeAllocationBudget;
use crate::j2c::work::StructureWork;
use crate::tiles::{
    self, ChangeMemory, ChangedOrder, Component, Cursor, OrderError, PacketOrder, Progression,
    ProgressionChange, Rect, TileError, Volume,
};

pub(crate) use crate::tiles::Packet;

/// What it takes to list the packets of one tile.
pub(crate) struct PacketPlan {
    area: Rect,
    layers: u8,
    order: Progression,
    components: Vec<Component>,
    /// Progression order changes. If there are any, they replace `order`.
    changes: Vec<ProgressionChange>,
    cursors: Vec<Cursor>,
    sent: Vec<u8>,
    owned_bytes: usize,
}

impl PacketPlan {
    /// Reserve the memory, beside `retained_live_bytes` that are in use, and
    /// count the steps of the walk as `work`.
    pub(crate) fn new(
        tile: &TileToDecode<'_>,
        retained_live_bytes: usize,
        work: &StructureWork,
    ) -> Result<Self> {
        let mut budget = DecodeAllocationBudget::from_live_bytes(retained_live_bytes)?;
        let mut components = Vec::new();
        budget.reserve_new(&mut components, tile.components.len())?;
        for component in tile.component_tiles() {
            components.push(component?.geometry);
        }
        let mut changes = Vec::new();
        budget.reserve_new(&mut changes, tile.progression_changes.len())?;
        changes.extend(tile.progression_changes.iter().map(ProgressionChange::from));

        let area = tile.area;
        let order = tile.progression_order.into();
        let geometry = tiles::Tile::new(area, &components, tile.layer_count)?;
        let needed = if changes.is_empty() {
            ChangeMemory {
                cursors: PacketOrder::cursors_needed(&geometry, order, Volume::ALL)?,
                sent: 0,
                empty_steps: PacketOrder::empty_steps(&geometry, order, Volume::ALL)?,
            }
        } else {
            ChangeMemory::needed(&geometry, &changes)?
        };
        work.charge_steps(needed.empty_steps)?;
        let (mut cursors, mut sent) = (Vec::new(), Vec::new());
        budget.resize_new(&mut cursors, needed.cursors, Cursor::default())?;
        budget.resize_new(&mut sent, needed.sent, 0)?;
        Ok(Self {
            area,
            layers: tile.layer_count,
            order,
            components,
            changes,
            cursors,
            sent,
            owned_bytes: budget
                .live_bytes()
                .checked_sub(retained_live_bytes)
                .ok_or(ValidationError::ImageTooLarge)?,
        })
    }

    pub(crate) const fn owned_bytes(&self) -> usize {
        self.owned_bytes
    }

    /// The packets from the first one on.
    pub(crate) fn packets(&mut self) -> Result<Packets<'_>> {
        let tile = tiles::Tile::new(self.area, &self.components, self.layers)?;
        Ok(if self.changes.is_empty() {
            let order = PacketOrder::new(&tile, self.order, Volume::ALL, &mut self.cursors)?;
            Packets::Plain(order)
        } else {
            let order = ChangedOrder::new(&tile, &self.changes, &mut self.cursors, &mut self.sent)?;
            Packets::Changed(order)
        })
    }
}

/// The packets of a tile that are still to come.
pub(crate) enum Packets<'a> {
    Plain(PacketOrder<'a, 'a>),
    Changed(ChangedOrder<'a, 'a>),
}

impl Packets<'_> {
    /// How many of the next packets are further layers of the precinct of the
    /// last one.
    pub(crate) fn layers_left(&self) -> usize {
        usize::from(match self {
            Self::Plain(order) => order.layers_left(),
            Self::Changed(order) => order.layers_left(),
        })
    }

    /// Pass over the next `count` packets, at most [`Self::layers_left`].
    pub(crate) fn skip_layers(&mut self, count: usize) {
        let count = u8::try_from(count).unwrap_or(u8::MAX);
        match self {
            Self::Plain(order) => order.skip_layers(count),
            Self::Changed(order) => order.skip_layers(count),
        };
    }
}

impl Iterator for Packets<'_> {
    type Item = Packet;

    #[inline]
    fn next(&mut self) -> Option<Packet> {
        match self {
            Self::Plain(order) => order.next(),
            Self::Changed(order) => order.next(),
        }
    }
}

impl From<ProgressionOrder> for Progression {
    fn from(order: ProgressionOrder) -> Self {
        match order {
            ProgressionOrder::Lrcp => Self::Lrcp,
            ProgressionOrder::Rlcp => Self::Rlcp,
            ProgressionOrder::Rpcl => Self::Rpcl,
            ProgressionOrder::Pcrl => Self::Pcrl,
            ProgressionOrder::Cprl => Self::Cprl,
        }
    }
}

impl From<&segments::ProgressionChange> for ProgressionChange {
    fn from(change: &segments::ProgressionChange) -> Self {
        Self {
            progression: change.order.into(),
            resolution_start: change.resolution_start,
            resolution_end: change.resolution_end,
            component_start: change.component_start,
            component_end: change.component_end,
            layer_end: change.layer_end.into(),
        }
    }
}

impl From<TileError> for DecodeError {
    fn from(_: TileError) -> Self {
        DecodingError::InvalidProgressionIterator.into()
    }
}

impl From<OrderError> for DecodeError {
    fn from(_: OrderError) -> Self {
        DecodingError::InvalidProgressionIterator.into()
    }
}

#[cfg(test)]
mod tests {
    use crate::measures::SizeExponents;
    use alloc::vec;
    use core::num::NonZeroU8;

    use super::*;
    use crate::headers::segments::CodingStyle;
    use crate::j2c::codestream::{
        CodeBlockStyle, ComponentCoding, ComponentParameters, ComponentQuantization,
        ProgressionChange, ProgressionOrder, QuantizationStyle, SizComponent, Transformation,
        WaveletAndBlockParameters,
    };
    use crate::tiles::Rect;

    fn progression_tile(
        progression_order: ProgressionOrder,
        progression_changes: Vec<ProgressionChange>,
    ) -> TileToDecode<'static> {
        TileToDecode {
            #[cfg(feature = "std")]
            packet_index: None,
            index: 0,
            tile_parts: vec![],
            components: vec![ComponentParameters {
                siz: SizComponent::of(8, false, (1, 1)),
                coding: ComponentCoding {
                    style: CodingStyle::default(),
                    parameters: WaveletAndBlockParameters {
                        decomposition_levels: 1,
                        code_block_exponents: SizeExponents {
                            width: 6,
                            height: 6,
                        },
                        code_block_style: CodeBlockStyle::default(),
                        transformation: Transformation::Reversible53,
                        precinct_exponents: vec![(15, 15), (15, 15)],
                    },
                },
                quantization: ComponentQuantization {
                    style: QuantizationStyle::None,
                    guard_bits: 2,
                    step_sizes: vec![],
                },
                roi_shift: 0,
            }],
            area: Rect::spanning(0..8, 0..8),
            progression_order,
            progression_changes,
            layer_count: 2,
            multiple_component_transformation: false,
            end_marker_missing: false,
            last_part_truncated: false,
        }
    }

    fn packets(tile: &TileToDecode<'_>) -> Vec<Packet> {
        let mut plan =
            PacketPlan::new(tile, 0, &StructureWork::default()).expect("valid progression");
        plan.packets().expect("valid progression").collect()
    }

    #[test]
    fn overlapping_progression_changes_emit_each_packet_once() {
        let tile = progression_tile(
            ProgressionOrder::Lrcp,
            vec![
                ProgressionChange {
                    resolution_start: 0,
                    component_start: 0,
                    layer_end: 2,
                    resolution_end: 1,
                    component_end: 1,
                    order: ProgressionOrder::Lrcp,
                },
                ProgressionChange {
                    resolution_start: 0,
                    component_start: 0,
                    layer_end: 2,
                    resolution_end: 2,
                    component_end: 1,
                    order: ProgressionOrder::Lrcp,
                },
            ],
        );

        assert_eq!(
            packets(&tile),
            [
                Packet {
                    layer: 0,
                    resolution: 0,
                    component: 0,
                    precinct: 0,
                },
                Packet {
                    layer: 1,
                    resolution: 0,
                    component: 0,
                    precinct: 0,
                },
                Packet {
                    layer: 0,
                    resolution: 1,
                    component: 0,
                    precinct: 0,
                },
                Packet {
                    layer: 1,
                    resolution: 1,
                    component: 0,
                    precinct: 0,
                },
            ]
        );
    }

    #[test]
    fn position_major_workspace_is_rejected_against_the_live_decode_baseline() {
        let tile = progression_tile(ProgressionOrder::Rpcl, vec![]);

        let Err(error) = PacketPlan::new(
            &tile,
            crate::DEFAULT_MAX_DECODE_BYTES,
            &StructureWork::default(),
        ) else {
            panic!("position-major workspace has no headroom");
        };

        assert_eq!(
            error,
            crate::DecodeError::Validation(ValidationError::ImageTooLarge)
        );
    }

    #[test]
    fn poc_iterator_owners_are_rejected_against_the_live_decode_baseline() {
        let tile = progression_tile(
            ProgressionOrder::Lrcp,
            vec![ProgressionChange {
                resolution_start: 0,
                component_start: 0,
                layer_end: 2,
                resolution_end: 2,
                component_end: 1,
                order: ProgressionOrder::Lrcp,
            }],
        );

        let Err(error) = PacketPlan::new(
            &tile,
            crate::DEFAULT_MAX_DECODE_BYTES,
            &StructureWork::default(),
        ) else {
            panic!("POC iterator ownership has no headroom");
        };

        assert_eq!(
            error,
            crate::DecodeError::Validation(ValidationError::ImageTooLarge)
        );
    }

    #[test]
    fn position_major_poc_uses_the_budgeted_inline_iterator() {
        let tile = progression_tile(
            ProgressionOrder::Lrcp,
            vec![ProgressionChange {
                resolution_start: 0,
                component_start: 0,
                layer_end: 2,
                resolution_end: 2,
                component_end: 1,
                order: ProgressionOrder::Rpcl,
            }],
        );

        let plan =
            PacketPlan::new(&tile, 0, &StructureWork::default()).expect("position-major POC");
        assert!(plan.owned_bytes() > 0, "POC workspace is charged");
        assert_eq!(packets(&tile).len(), 4);
    }

    #[test]
    fn empty_component_set_is_an_invalid_progression_iterator() {
        let tile = TileToDecode {
            #[cfg(feature = "std")]
            packet_index: None,
            index: 0,
            tile_parts: vec![],
            components: vec![],
            area: Rect::spanning(0..1, 0..1),
            progression_order: ProgressionOrder::Lrcp,
            progression_changes: vec![],
            layer_count: 1,
            multiple_component_transformation: false,
            end_marker_missing: false,
            last_part_truncated: false,
        };

        assert!(matches!(
            PacketPlan::new(&tile, 0, &StructureWork::default()),
            Err(crate::error::DecodeError::Decoding(
                DecodingError::InvalidProgressionIterator
            ))
        ));
    }

    /// A component with its own number of decomposition levels, as a COC
    /// marker gives it, and one precinct per resolution level.
    fn component_with_levels(levels: u8) -> ComponentParameters {
        ComponentParameters {
            siz: SizComponent::of(8, false, (1, 1)),
            coding: ComponentCoding {
                style: CodingStyle::default(),
                parameters: WaveletAndBlockParameters {
                    decomposition_levels: levels,
                    code_block_exponents: SizeExponents {
                        width: 6,
                        height: 6,
                    },
                    code_block_style: CodeBlockStyle::default(),
                    transformation: Transformation::Reversible53,
                    precinct_exponents: vec![(15, 15); usize::from(levels) + 1],
                },
            },
            quantization: ComponentQuantization {
                style: QuantizationStyle::None,
                guard_bits: 2,
                step_sizes: vec![],
            },
            roi_shift: 0,
        }
    }

    fn component_with_precincts(
        levels: u8,
        exponent: u8,
        sampling: (u8, u8),
    ) -> ComponentParameters {
        let mut component = component_with_levels(levels);
        component.siz.separation_x = NonZeroU8::new(sampling.0).unwrap();
        component.siz.separation_y = NonZeroU8::new(sampling.1).unwrap();
        component.coding.parameters.code_block_exponents.width = 2;
        component.coding.parameters.code_block_exponents.height = 2;
        component.coding.parameters.precinct_exponents = (0..=levels)
            .map(|resolution| {
                let exponent = exponent + u8::from(resolution > 0);
                (exponent, exponent + u8::from(resolution % 2 == 1))
            })
            .collect();
        component
    }

    /// The packets of a position-major order, found as B.12.1.3 to B.12.1.5
    /// describe it: every point of the reference grid is checked against every
    /// precinct.
    fn packets_by_definition(tile: &TileToDecode<'_>) -> Vec<Packet> {
        let mut found = Vec::new();
        for (component, info) in (0_u16..).zip(&tile.components) {
            let levels = info.decomposition_levels();
            for resolution in 0..=levels {
                let (ppx, ppy) = info.coding.parameters.precinct_exponents[usize::from(resolution)];
                let n = levels - resolution;
                let axis = |start: u32, end: u32, separation: u8, exponent: u8| {
                    let sample = u32::from(separation) << n;
                    let first = start.div_ceil(sample);
                    let starts: Vec<_> = (start..end)
                        .filter(|&at| {
                            at.is_multiple_of(sample << exponent)
                                || (at == start && !first.is_multiple_of(1 << exponent))
                        })
                        .map(|at| (at, (at.div_ceil(sample) >> exponent) - (first >> exponent)))
                        .collect();
                    let wide = end.div_ceil(sample).div_ceil(1 << exponent) - (first >> exponent);
                    (starts, wide)
                };
                let size = &info.siz;
                let (columns, wide) = axis(
                    tile.area.x.start(),
                    tile.area.x.end(),
                    size.separation_x.get(),
                    ppx,
                );
                let (rows, _) = axis(
                    tile.area.y.start(),
                    tile.area.y.end(),
                    size.separation_y.get(),
                    ppy,
                );
                for &(y, row) in &rows {
                    for &(x, column) in &columns {
                        let precinct = u64::from(row) * u64::from(wide) + u64::from(column);
                        found.push((y, x, component, resolution, precinct));
                    }
                }
            }
        }
        match tile.progression_order {
            ProgressionOrder::Rpcl => found.sort_by_key(|&(y, x, c, r, k)| (r, 0, y, x, c, k)),
            ProgressionOrder::Pcrl => {
                found.sort_by_key(|&(y, x, c, r, k)| (0, 0, y, x, c, k + (u64::from(r) << 32)));
            }
            ProgressionOrder::Cprl => {
                found.sort_by_key(|&(y, x, c, r, k)| (0, c, y, x, 0, k + (u64::from(r) << 32)));
            }
            ProgressionOrder::Lrcp | ProgressionOrder::Rlcp => unreachable!("not position-major"),
        }
        let layers = 0..tile.layer_count;
        found
            .into_iter()
            .flat_map(|(_, _, component, resolution, precinct)| {
                layers.clone().map(move |layer| Packet {
                    layer,
                    resolution,
                    component,
                    precinct,
                })
            })
            .collect()
    }

    #[test]
    fn position_progressions_match_their_definition() {
        for (components, rect) in [
            (
                vec![
                    component_with_precincts(3, 3, (1, 1)),
                    component_with_precincts(3, 3, (1, 1)),
                    component_with_precincts(3, 3, (1, 1)),
                ],
                Rect::spanning(0..203, 0..157),
            ),
            (
                vec![
                    component_with_precincts(4, 2, (1, 1)),
                    component_with_precincts(2, 3, (2, 1)),
                    component_with_precincts(3, 2, (2, 2)),
                    component_with_precincts(1, 4, (1, 3)),
                ],
                Rect::spanning(37..290, 21..199),
            ),
        ] {
            let mut tile = TileToDecode {
                #[cfg(feature = "std")]
                packet_index: None,
                index: 0,
                tile_parts: vec![],
                components,
                area: rect,
                progression_order: ProgressionOrder::Rpcl,
                progression_changes: vec![],
                layer_count: 2,
                multiple_component_transformation: false,
                end_marker_missing: false,
                last_part_truncated: false,
            };
            for order in [
                ProgressionOrder::Rpcl,
                ProgressionOrder::Pcrl,
                ProgressionOrder::Cprl,
            ] {
                tile.progression_order = order;
                let expected = packets_by_definition(&tile);
                assert!(expected.len() > 100);
                assert_eq!(packets(&tile), expected, "{order:?}");
            }
        }
    }

    /// B.12.1.3: a precinct of a component that is sampled more coarsely than
    /// the tile's corner allows takes the position of its first sample.
    #[test]
    fn first_subsampled_precinct_uses_the_next_reference_grid_position_when_aligned() {
        let sampled_at = |separation| {
            let mut component = component_with_levels(1);
            component.siz.separation_x = NonZeroU8::new(separation).unwrap();
            component.coding.parameters.precinct_exponents = vec![(0, 0), (1, 1)];
            component
        };
        let mut tile = progression_tile(ProgressionOrder::Rpcl, vec![]);
        tile.layer_count = 1;
        tile.area = Rect::spanning(4..12, 0..12);
        tile.components = vec![sampled_at(4), sampled_at(1)];

        // Precincts of the first row lie at 8 in the coarse component, and at
        // 4, 6, 8 and 10 in the fine one.
        let first: Vec<_> = packets(&tile)
            .iter()
            .take(5)
            .map(|packet| (packet.component, packet.precinct))
            .collect();
        assert_eq!(first, [(1, 0), (1, 1), (0, 0), (1, 2), (1, 3)]);
    }

    /// The distance between precincts can go past 32 bits, though the tile's
    /// only precinct lies at zero.
    #[test]
    fn precinct_reference_steps_may_exceed_u32() {
        for levels in [20, 31] {
            let mut tile = progression_tile(ProgressionOrder::Rpcl, vec![]);
            tile.layer_count = 1;
            tile.area = Rect::spanning(0..u32::MAX, 0..u32::MAX);
            tile.components = vec![component_with_levels(levels)];

            let mut plan =
                PacketPlan::new(&tile, 0, &StructureWork::default()).expect("valid progression");
            let mut order = plan.packets().expect("valid progression");
            assert_eq!(order.next(), Some(Packet::default()));
            assert_eq!(order.next().map(|packet| packet.resolution), Some(1));
        }
    }

    /// The (resolution, component) of each packet, for a one-layer tile.
    fn packet_order(
        levels: &[u8],
        order: ProgressionOrder,
        progression_changes: Vec<ProgressionChange>,
    ) -> Vec<(u8, u16)> {
        let tile = TileToDecode {
            #[cfg(feature = "std")]
            packet_index: None,
            index: 0,
            tile_parts: vec![],
            components: levels.iter().map(|&l| component_with_levels(l)).collect(),
            area: Rect::spanning(0..16, 0..16),
            progression_order: order,
            progression_changes,
            layer_count: 1,
            multiple_component_transformation: false,
            end_marker_missing: false,
            last_part_truncated: false,
        };
        packets(&tile)
            .iter()
            .map(|packet| {
                assert_eq!((packet.layer, packet.precinct), (0, 0));
                (packet.resolution, packet.component)
            })
            .collect()
    }

    #[test]
    fn lrcp_skips_resolution_levels_a_component_does_not_have() {
        // B.12.1.1: a component without resolution level r has no packets
        // there. Component 1 has 2 resolution levels, component 0 has 4.
        assert_eq!(
            packet_order(&[3, 1], ProgressionOrder::Lrcp, vec![]),
            [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (3, 0)]
        );
        // With the levels swapped, the iterator must not stop after
        // component 0's last resolution level.
        assert_eq!(
            packet_order(&[1, 3], ProgressionOrder::Lrcp, vec![]),
            [(0, 0), (0, 1), (1, 0), (1, 1), (2, 1), (3, 1)]
        );
    }

    #[test]
    fn layer_major_progression_changes_respect_component_and_resolution_starts() {
        // Begin at the selected component, or skip it when it lacks the
        // starting resolution level. An excluded component must not affect this.
        for order in [ProgressionOrder::Lrcp, ProgressionOrder::Rlcp] {
            for (levels, component_start, expected_component) in [
                (&[1, 3][..], 0, 1),
                (&[1, 3, 1][..], 1, 1),
                (&[3, 1, 3][..], 1, 2),
            ] {
                let change = ProgressionChange {
                    resolution_start: 2,
                    component_start,
                    layer_end: 1,
                    resolution_end: 4,
                    component_end: component_start + 2,
                    order,
                };
                assert_eq!(
                    packet_order(levels, order, vec![change]),
                    [(2, expected_component), (3, expected_component)],
                    "{order:?}, component_start={component_start}"
                );
            }
        }
    }
}
