// SPDX-License-Identifier: MIT OR Apache-2.0

//! The packet orders against the loops of B.12.1.1 to B.12.1.5, written as they
//! stand in the standard, over every y and x.

use crate::tiles::tests::common::{OwnedTile, Parameters, Random};
use crate::tiles::{
    ChangeMemory, ChangedOrder, Cursor, OrderError, Packet, PacketOrder, Progression,
    ProgressionChange, Rect, Volume,
};
use std::collections::BTreeSet;
use std::prelude::rust_2021::*;
use std::vec;

const ORDERS: [Progression; 5] = [
    Progression::Lrcp,
    Progression::Rlcp,
    Progression::Rpcl,
    Progression::Pcrl,
    Progression::Cprl,
];

/// What the loops know about a component and resolution level.
struct Level {
    /// The denominators in the conditions: subsampling * 2^(PP + NL - r).
    distance: (u32, u32),
    /// trx0 and try0 are not divisible by 2^PPx and 2^PPy.
    begins_inside: (bool, bool),
    wide: u32,
    precincts: u64,
    /// For (B-20): subsampling * 2^(NL - r), `PPx`, `PPy` and the first cells.
    spacing: (u32, u32),
    exponents: (u8, u8),
    first: (u32, u32),
}

/// The loops of B.12 for one tile, with the packets found so far.
struct Loops<'a> {
    tile: &'a OwnedTile,
    levels: Vec<Vec<Level>>,
    /// The next precinct for each component and resolution level.
    next: Vec<Vec<u64>>,
    volume: Volume,
    packets: Vec<Packet>,
}

impl<'a> Loops<'a> {
    fn new(tile: &'a OwnedTile, volume: Volume) -> Self {
        let levels: Vec<Vec<_>> = tile
            .parameters
            .iter()
            .map(|p| (0..=p.levels).map(|r| level(tile, p, r)).collect())
            .collect();
        let next = levels.iter().map(|l| vec![0; l.len()]).collect();
        let packets = Vec::new();
        Self {
            tile,
            levels,
            next,
            volume,
            packets,
        }
    }

    fn layers(&self) -> std::ops::Range<u16> {
        self.volume.layer_start..self.volume.layer_end.min(self.tile.layers.into())
    }

    fn resolutions(&self) -> std::ops::Range<u8> {
        self.volume.resolution_start..self.volume.resolution_end.min(40)
    }

    fn components(&self) -> std::ops::Range<usize> {
        let end = usize::from(self.volume.component_end);
        self.volume.component_start.into()..end.min(self.tile.parameters.len())
    }

    /// Every (x, y) of the tile in the order of the loops.
    fn points(&self) -> impl Iterator<Item = (u32, u32)> {
        let Rect { x, y } = self.tile.area;
        (y.start()..y.end()).flat_map(move |y| (x.start()..x.end()).map(move |x| (x, y)))
    }

    fn run(mut self, progression: Progression) -> Vec<Packet> {
        match progression {
            Progression::Lrcp => {
                for l in self.layers() {
                    for r in self.resolutions() {
                        self.all_precincts(l, r);
                    }
                }
            }
            Progression::Rlcp => {
                for r in self.resolutions() {
                    for l in self.layers() {
                        self.all_precincts(l, r);
                    }
                }
            }
            Progression::Rpcl => {
                for r in self.resolutions() {
                    for (x, y) in self.points() {
                        for i in self.components() {
                            self.precinct_at(x, y, i, r);
                        }
                    }
                }
            }
            Progression::Pcrl => {
                for (x, y) in self.points() {
                    for i in self.components() {
                        for r in self.resolutions() {
                            self.precinct_at(x, y, i, r);
                        }
                    }
                }
            }
            Progression::Cprl => {
                for i in self.components() {
                    for (x, y) in self.points() {
                        for r in self.resolutions() {
                            self.precinct_at(x, y, i, r);
                        }
                    }
                }
            }
        }
        self.packets
    }

    /// The two inner loops of LRCP and RLCP.
    fn all_precincts(&mut self, l: u16, r: u8) {
        for i in self.components() {
            let count = self.levels[i]
                .get(usize::from(r))
                .map_or(0, |l| l.precincts);
            for k in 0..count {
                self.push(l, r, i, k);
            }
        }
    }

    /// The conditions for a point, and "for the next precinct, k, if one
    /// exists", which must be the one of Equation (B-20).
    fn precinct_at(&mut self, x: u32, y: u32, component: usize, r: u8) {
        let Some(level) = self.levels[component].get(usize::from(r)) else {
            return;
        };
        let start = self.tile.area;
        let row =
            y.is_multiple_of(level.distance.1) || (y == start.y.start() && level.begins_inside.1);
        let column =
            x.is_multiple_of(level.distance.0) || (x == start.x.start() && level.begins_inside.0);
        let k = self.next[component][usize::from(r)];
        if !row || !column || k >= level.precincts {
            return;
        }
        let across = (x.div_ceil(level.spacing.0) >> level.exponents.0) - level.first.0;
        let down = (y.div_ceil(level.spacing.1) >> level.exponents.1) - level.first.1;
        assert_eq!(k, u64::from(across + level.wide * down), "(B-20)");
        self.next[component][usize::from(r)] += 1;
        for l in self.layers() {
            self.push(l, r, component, k);
        }
    }

    fn push(&mut self, l: u16, resolution: u8, i: usize, precinct: u64) {
        self.packets.push(Packet {
            layer: u8::try_from(l).unwrap(),
            resolution,
            component: u16::try_from(i).unwrap(),
            precinct,
        });
    }
}

fn level(tile: &OwnedTile, parameters: &Parameters, r: u8) -> Level {
    let resolution = parameters.component().resolution(tile.area, r).unwrap();
    let (ppx, ppy) = parameters.precincts[usize::from(r)];
    let n = parameters.levels - r;
    let spacing = (
        u32::from(parameters.xrsiz) << n,
        u32::from(parameters.yrsiz) << n,
    );
    let start = (resolution.area().x.start(), resolution.area().y.start());
    Level {
        distance: (spacing.0 << ppx, spacing.1 << ppy),
        begins_inside: (
            !start.0.is_multiple_of(1 << ppx),
            !start.1.is_multiple_of(1 << ppy),
        ),
        wide: resolution.precincts_wide(),
        precincts: resolution.precinct_count(),
        spacing,
        exponents: (ppx, ppy),
        first: (start.0 >> ppx, start.1 >> ppy),
    }
}

fn ordered(
    tile: &OwnedTile,
    order: Progression,
    volume: Volume,
) -> Result<Vec<Packet>, OrderError> {
    let tile = tile.tile();
    let needed = PacketOrder::cursors_needed(&tile, order, volume)?;
    let mut cursors = vec![Cursor::default(); needed];
    if needed > 0 {
        let short = PacketOrder::new(&tile, order, volume, &mut cursors[1..]);
        assert_eq!(short.err(), Some(OrderError::TooFewCursors));
    }
    let mut packets = PacketOrder::new(&tile, order, volume, &mut cursors)?;
    let list: Vec<_> = packets.by_ref().collect();
    assert_eq!((packets.next(), packets.next()), (None, None));
    assert_eq!(packets.layers_left(), 0);
    Ok(list)
}

#[test]
fn whole_tiles() {
    let mut random = Random(2);
    for _ in 0..1500 {
        let tile = OwnedTile::random(&mut random, 40);
        let packets = tile.tile().precinct_count() * u128::from(tile.layers);
        for order in ORDERS {
            let expected = Loops::new(&tile, Volume::ALL).run(order);
            let found = ordered(&tile, order, Volume::ALL).unwrap();
            assert_eq!(found, expected, "{order:?} {tile:?}");
            let different: BTreeSet<_> = found.iter().collect();
            assert_eq!(different.len() as u128, packets, "each packet once");
            assert_eq!(found.len() as u128, packets, "no packet twice");
        }
    }
}

fn random_volume(random: &mut Random) -> Volume {
    Volume {
        layer_start: random.between(0, 2).try_into().unwrap(),
        layer_end: random.between(1, 5).try_into().unwrap(),
        resolution_start: random.small(0, 3),
        resolution_end: random.small(1, 6),
        component_start: random.between(0, 2).try_into().unwrap(),
        component_end: random.between(1, 5).try_into().unwrap(),
    }
}

/// Whether a range of the volume has nothing in the tile.
fn is_empty(tile: &OwnedTile, volume: Volume) -> bool {
    let levels = tile.parameters.iter().map(|p| p.levels).max().unwrap();
    volume.layer_start >= volume.layer_end.min(tile.layers.into())
        || volume.resolution_start >= volume.resolution_end.min(levels + 1)
        || usize::from(volume.component_start)
            >= usize::from(volume.component_end).min(tile.parameters.len())
}

#[test]
fn parts_of_tiles() {
    let mut random = Random(3);
    let mut empty = 0;
    for _ in 0..3000 {
        let tile = OwnedTile::random(&mut random, 24);
        let volume = random_volume(&mut random);
        for order in ORDERS {
            let found = ordered(&tile, order, volume);
            if is_empty(&tile, volume) {
                assert_eq!(found, Err(OrderError::EmptyVolume));
                empty += 1;
            } else {
                let expected = Loops::new(&tile, volume).run(order);
                assert_eq!(found.unwrap(), expected, "{order:?} {volume:?} {tile:?}");
            }
        }
    }
    assert!((1000..14_000).contains(&empty), "both cases occur: {empty}");
}

/// After each packet, `layers_left` layers of its precinct follow, and any
/// number of them can be skipped.
#[test]
fn skipping_layers() {
    let mut random = Random(4);
    for _ in 0..600 {
        let tile = OwnedTile::random(&mut random, 24);
        for order in ORDERS {
            let all = ordered(&tile, order, Volume::ALL).unwrap();
            let by_position = !matches!(order, Progression::Lrcp | Progression::Rlcp);
            let mut cursors = vec![Cursor::default(); 25];
            let mut packets =
                PacketOrder::new(&tile.tile(), order, Volume::ALL, &mut cursors).unwrap();
            let mut at = 0;
            assert_eq!(packets.layers_left(), 0);
            while let Some(packet) = packets.next() {
                assert_eq!(packet, all[at]);
                let left = if by_position {
                    tile.layers - 1 - packet.layer
                } else {
                    0
                };
                assert_eq!(packets.layers_left(), left);
                let count = random.small(0, 5);
                let skipped = packets.skip_layers(count);
                assert_eq!(skipped, count.min(left));
                assert_eq!(packets.layers_left(), left - skipped);
                at += 1 + usize::from(skipped);
            }
            assert_eq!(at, all.len());
        }
    }
}

fn as_volume(change: &ProgressionChange) -> Volume {
    Volume {
        layer_start: 0,
        layer_end: change.layer_end,
        resolution_start: change.resolution_start,
        resolution_end: change.resolution_end,
        component_start: change.component_start,
        component_end: change.component_end,
    }
}

fn random_change(random: &mut Random) -> ProgressionChange {
    let volume = random_volume(random);
    ProgressionChange {
        progression: ORDERS[random.between(0, 4) as usize],
        resolution_start: volume.resolution_start,
        resolution_end: volume.resolution_end,
        component_start: volume.component_start,
        component_end: volume.component_end,
        layer_end: volume.layer_end,
    }
}

/// The slices for a list of changes, filled with what an earlier use could have
/// left there.
fn memory(tile: &OwnedTile, changes: &[ProgressionChange]) -> (Vec<Cursor>, Vec<u8>) {
    let needed = ChangeMemory::needed(&tile.tile(), changes).unwrap();
    (
        vec![Cursor::default(); needed.cursors],
        vec![0xA5; needed.sent],
    )
}

/// The loops for each change, without the packets that are in a set of those
/// that have come before.
#[test]
fn progression_changes() {
    let mut random = Random(5);
    let mut repeated = 0;
    for _ in 0..10_000 {
        let tile = OwnedTile::random(&mut random, 20);
        let mut changes: Vec<_> = (0..random.between(1, 6))
            .map(|_| random_change(&mut random))
            .collect();
        changes.retain(|change| !is_empty(&tile, as_volume(change)));

        let mut before = BTreeSet::new();
        let mut expected = Vec::new();
        for change in &changes {
            let packets = Loops::new(&tile, as_volume(change)).run(change.progression);
            repeated += packets.iter().filter(|p| before.contains(*p)).count();
            expected.extend(packets.into_iter().filter(|&p| before.insert(p)));
        }

        let (mut cursors, mut sent) = memory(&tile, &changes);
        let tile = tile.tile();
        let mut packets = ChangedOrder::new(&tile, &changes, &mut cursors, &mut sent).unwrap();
        let found: Vec<_> = packets.by_ref().collect();
        assert_eq!(found, expected, "{changes:?} {tile:?}");
        assert_eq!((packets.next(), packets.layers_left()), (None, 0));
    }
    assert!(repeated > 10_000, "changes overlap: {repeated}");
}

#[test]
fn skipped_layers_count_as_sent() {
    let area = Rect::new(0, 0, 64, 64).unwrap();
    let tile = OwnedTile::new(area, vec![Parameters::plain(1, (5, 5)); 2], 4);
    let first = ProgressionChange {
        progression: Progression::Rpcl,
        resolution_start: 0,
        resolution_end: 1,
        component_start: 0,
        component_end: 2,
        layer_end: 3,
    };
    let second = ProgressionChange {
        progression: Progression::Lrcp,
        resolution_end: 33,
        layer_end: 9,
        ..first
    };
    let changes = [first, second];
    let (mut cursors, mut sent) = memory(&tile, &changes);
    let tile = tile.tile();
    let all: Vec<_> = ChangedOrder::new(&tile, &changes, &mut cursors, &mut sent)
        .unwrap()
        .collect();
    let mut packets = ChangedOrder::new(&tile, &changes, &mut cursors, &mut sent).unwrap();
    // One precinct for each component at level 0: layers 0 to 2 of both.
    assert_eq!(packets.next(), Some(all[0]));
    assert_eq!((packets.layers_left(), packets.skip_layers(9)), (2, 2));
    assert_eq!(packets.next(), Some(all[3]));
    assert_eq!((packets.skip_layers(1), packets.skip_layers(9)), (1, 1));
    assert!(packets.eq(all[6..].iter().copied()));
    // Level 0 has 1 precinct and level 1 has 4, of 2 components, in 4 layers.
    assert_eq!(all.len(), (1 + 4) * 2 * 4);
}

#[test]
fn errors_of_changes() {
    let area = Rect::new(0, 0, 9, 9).unwrap();
    let tile = OwnedTile::new(area, vec![Parameters::plain(2, (15, 15)); 3], 2);
    let whole = ProgressionChange {
        progression: Progression::Pcrl,
        resolution_start: 0,
        resolution_end: 33,
        component_start: 0,
        component_end: 256,
        layer_end: 65_535,
    };
    let changes = [whole];
    let needed = ChangeMemory::needed(&tile.tile(), &changes);
    let expected = ChangeMemory {
        cursors: 9,
        sent: 9,
        // 3 resolution levels of 3 components, walked once and recorded once.
        empty_steps: 18,
    };
    assert_eq!(needed, Ok(expected));

    let run = |changes: &[ProgressionChange], cursors: usize, sent: usize| {
        let (mut cursors, mut sent) = (vec![Cursor::default(); cursors], vec![0; sent]);
        ChangedOrder::new(&tile.tile(), changes, &mut cursors, &mut sent).map(Iterator::count)
    };
    assert_eq!(run(&changes, 9, 9), Ok(3 * 3 * 2));
    assert_eq!(run(&changes, 8, 9), Err(OrderError::TooFewCursors));
    assert_eq!(run(&changes, 9, 8), Err(OrderError::TooFewSent));
    assert_eq!(run(&[], 0, 9), Ok(0));
    let empty = [
        ProgressionChange {
            layer_end: 0,
            ..whole
        },
        ProgressionChange {
            resolution_start: 3,
            ..whole
        },
        ProgressionChange {
            component_start: 3,
            ..whole
        },
        ProgressionChange {
            component_end: 0,
            ..whole
        },
    ];
    for change in empty {
        assert_eq!(run(&[whole, change], 9, 9), Err(OrderError::EmptyVolume));
    }
}
