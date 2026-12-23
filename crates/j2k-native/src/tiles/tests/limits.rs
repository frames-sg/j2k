// SPDX-License-Identifier: MIT OR Apache-2.0

//! Coordinates up to 2^32 - 1 and up to 32 levels, against the equations in
//! 128-bit arithmetic.

use crate::tiles::tests::common::{OwnedTile, Parameters, Random};
use crate::tiles::{
    ChangeMemory, ChangedOrder, CodeBlockGrid, Cursor, Orientation, Packet, PacketOrder,
    Progression, ProgressionChange, Rect, Span, Volume,
};
use std::prelude::rust_2021::*;
use std::vec;

const END: u32 = u32::MAX;

fn ceil(a: i128, b: i128) -> i128 {
    -(-a).div_euclid(b)
}

/// Both ends of a span, each put through the same equation.
fn ends(span: Span, equation: impl Fn(i128) -> i128) -> (i128, i128) {
    (equation(span.start().into()), equation(span.end().into()))
}

fn wide(span: Span) -> (i128, i128) {
    ends(span, |v| v)
}

/// One axis of a component.
#[derive(Clone, Copy)]
struct Axis {
    tile: Span,
    subsampling: i128,
    levels: u32,
    /// `PPx` or `PPy`, and xcb or ycb.
    precinct: u32,
    code_block: u32,
}

impl Axis {
    /// (B-12) and (B-14).
    fn resolution(self, r: u32) -> (i128, i128) {
        ends(self.tile, |v| {
            ceil(ceil(v, self.subsampling), 1 << (self.levels - r))
        })
    }

    /// (B-12) and (B-15).
    fn sub_band(self, level: u32, high: bool) -> (i128, i128) {
        let offset = if high { (1 << level) / 2 } else { 0 };
        ends(self.tile, |v| {
            ceil(ceil(v, self.subsampling) - offset, 1 << level)
        })
    }

    /// The first cell and the number of cells, (B-16).
    fn precincts(self, r: u32) -> (i128, i128) {
        let (start, end) = self.resolution(r);
        let first = start.div_euclid(1 << self.precinct);
        let count = ceil(end, 1 << self.precinct) - first;
        (first, if end > start { count } else { 0 })
    }

    /// The position of precinct `index` by the rule in the description.
    fn position(self, r: u32, index: i128) -> i128 {
        let step = self.subsampling << (self.precinct + self.levels - r);
        let start = i128::from(self.tile.start());
        let on_boundary = self.resolution(r).0 % (1 << self.precinct) == 0;
        let next = (start.div_euclid(step) + 1) * step;
        let first = if start % step != 0 && on_boundary {
            next
        } else {
            start
        };
        if index == 0 {
            first
        } else {
            (first.div_euclid(step) + index) * step
        }
    }

    /// Checks precinct `index` and its code-blocks in one sub-band.
    fn check(self, r: u32, index: i128, high: bool, precinct: Span, blocks: (u32, u32, &Blocks)) {
        let half = u32::from(r > 0);
        let size = 1 << (self.precinct - half);
        let start = (self.precincts(r).0 + index) * size;
        let last = i128::from(END);
        assert_eq!(wide(precinct), (start.min(last), (start + size).min(last)));

        let level = self.levels + half - r;
        let band = self.sub_band(level, high);
        let block = 1_i128 << self.code_block.min(self.precinct - half);
        let (from, to) = (start.max(band.0), (start + size).min(band.1));
        let (count, corner, get) = blocks;
        let first = from.div_euclid(block);
        assert_eq!(i128::from(corner), first * block);
        let expected = if to > from {
            ceil(to, block) - first
        } else {
            0
        };
        assert_eq!(i128::from(count), expected);
        for index in [0, expected / 2, expected - 1] {
            if (0..expected).contains(&index) {
                let cell = (first + index) * block;
                let expected = (cell.max(band.0), (cell + block).min(band.1));
                assert_eq!(wide(get(u32::try_from(index).unwrap())), expected);
            }
        }
    }
}

type Blocks<'a> = dyn Fn(u32) -> Span + 'a;

fn axes(tile: Rect, p: &Parameters, r: u8) -> [Axis; 2] {
    let (ppx, ppy) = p.precincts[usize::from(r)];
    let axis = |tile, subsampling: u8, precinct: u8, code_block: u8| Axis {
        tile,
        subsampling: subsampling.into(),
        levels: p.levels.into(),
        precinct: precinct.into(),
        code_block: code_block.into(),
    };
    [
        axis(tile.x, p.xrsiz, ppx, p.xcb),
        axis(tile.y, p.yrsiz, ppy, p.ycb),
    ]
}

fn check_resolution(tile: Rect, parameters: &Parameters, r: u8) {
    let resolution = parameters.component().resolution(tile, r).unwrap();
    let [x, y] = axes(tile, parameters, r);
    let level = u32::from(resolution.decomposition_level());
    let r = u32::from(r);
    assert_eq!(wide(resolution.area().x), x.resolution(r));
    assert_eq!(wide(resolution.area().y), y.resolution(r));
    assert_eq!(level, x.levels + u32::from(r > 0) - r);
    let (across, down) = (x.precincts(r).1, y.precincts(r).1);
    assert_eq!(i128::from(resolution.precincts_wide()), across);
    assert_eq!(i128::from(resolution.precincts_high()), down);
    assert_eq!(i128::from(resolution.precinct_count()), across * down);
    assert_eq!(resolution.precinct(resolution.precinct_count()), None);
    assert_eq!(resolution.precinct(u64::MAX), None);

    for &orientation in resolution.orientations() {
        let band = resolution.sub_band(orientation).unwrap();
        let x_high = matches!(orientation, Orientation::Hl | Orientation::Hh);
        let y_high = matches!(orientation, Orientation::Lh | Orientation::Hh);
        assert_eq!(wide(band.x), x.sub_band(level, x_high));
        assert_eq!(wide(band.y), y.sub_band(level, y_high));
        let picks = [
            (0, 0),
            (across - 1, 0),
            (0, down - 1),
            (across / 2, down / 2),
            (across - 1, down - 1),
        ];
        for (column, row) in picks {
            if across * down == 0 {
                continue;
            }
            let k = u64::try_from(row * across + column).unwrap();
            let precinct = resolution.precinct(k).unwrap();
            let grid = CodeBlockGrid::new(band, precinct, resolution.code_block_size()).unwrap();
            let (left, top) = grid.corner();
            let block_x = |i| grid.code_block(i, 0).map_or(Span::default(), |b| b.x);
            let block_y = |i| grid.code_block(0, i).map_or(Span::default(), |b| b.y);
            if grid.count() > 0 {
                x.check(
                    r,
                    column,
                    x_high,
                    precinct.x,
                    (grid.columns(), left, &block_x),
                );
                y.check(r, row, y_high, precinct.y, (grid.rows(), top, &block_y));
            }
        }
    }
}

/// A span with its ends near 0, near 2^32 or near a power of two between.
fn span(random: &mut Random) -> Span {
    let mut end = || {
        let near = match random.between(0, 3) {
            0 => 0,
            1 => END,
            _ => 1 << random.between(0, 31),
        };
        let distance = random.between(0, 5);
        if random.between(0, 1) == 0 {
            near.saturating_add(distance)
        } else {
            near.saturating_sub(distance)
        }
    };
    let (a, b) = (end(), end());
    let (start, end) = (a.min(b), a.max(b));
    Span::new(start.min(END - 1), end.max(start.min(END - 1) + 1)).unwrap()
}

/// With 0, 1, 31, 32 or any number of levels.
fn extreme_parameters(random: &mut Random) -> Parameters {
    let levels = match random.between(0, 5) {
        0 => 0,
        1 => 1,
        2 => 31,
        3 => 32,
        _ => random.small(0, 32),
    };
    let mut parameters = Parameters::random(random, levels, 15);
    let mut subsampling = || match random.between(0, 3) {
        0 => 1,
        1 => 255,
        2 => 128,
        _ => random.small(1, 255),
    };
    (parameters.xrsiz, parameters.yrsiz) = (subsampling(), subsampling());
    (parameters.xcb, parameters.ycb) = (random.small(2, 6), random.small(2, 6));
    parameters
}

#[test]
fn geometry_at_the_limits() {
    let mut random = Random(8);
    for _ in 0..20_000 {
        let tile = Rect {
            x: span(&mut random),
            y: span(&mut random),
        };
        let parameters = extreme_parameters(&mut random);
        for r in 0..=parameters.levels {
            check_resolution(tile, &parameters, r);
        }
    }
}

/// Counts that fill 32 and 64 bits, with the last cell not whole.
#[test]
fn largest_counts() {
    let tile = Rect::new(0, 0, END, END).unwrap();
    let mut parameters = Parameters::plain(0, (0, 0));
    let count = |parameters: &Parameters| {
        let resolution = parameters.component().resolution(tile, 0).unwrap();
        (resolution.precincts_wide(), resolution.precinct_count())
    };
    let end = u64::from(END);
    assert_eq!(count(&parameters), (END, end * end));
    let resolution = parameters.component().resolution(tile, 0).unwrap();
    let last = Rect::new(END - 1, END - 1, END, END);
    assert_eq!(resolution.precinct(end * end - 1), last);

    parameters.precincts = vec![(15, 15)];
    assert_eq!(count(&parameters), (1 << 17, 1 << 34));
    let resolution = parameters.component().resolution(tile, 0).unwrap();
    let start = END - 0x7FFF;
    let last = Rect::new(start, start, END, END);
    assert_eq!(resolution.precinct((1 << 34) - 1), last);

    // 2^84 precincts in all.
    let tile = OwnedTile::new(tile, vec![Parameters::plain(0, (0, 0)); 16_384], 255);
    let precincts = tile.tile().precinct_count();
    assert_eq!(precincts, 16_384 * u128::from(end * end));
}

/// All precincts of a tile sorted by their positions, which must be inside.
fn sorted(tile: &OwnedTile, order: Progression) -> Vec<(u8, u16, u64)> {
    let mut list = Vec::new();
    for (i, parameters) in (0_u16..).zip(&tile.parameters) {
        for r in 0..=parameters.levels {
            let [x, y] = axes(tile.area, parameters, r);
            let level = u32::from(r);
            let (across, down) = (x.precincts(level).1, y.precincts(level).1);
            for k in 0..across * down {
                let position = (y.position(level, k / across), x.position(level, k % across));
                assert!(position.0 < tile.area.y.end().into());
                assert!(position.1 < tile.area.x.end().into());
                let outer = match order {
                    Progression::Rpcl => r.into(),
                    Progression::Cprl => i,
                    _ => 0,
                };
                list.push((outer, position, i, r, u64::try_from(k).unwrap()));
            }
        }
    }
    list.sort_unstable();
    list.into_iter().map(|(_, _, i, r, k)| (r, i, k)).collect()
}

fn check_orders(tile: &OwnedTile) {
    for order in [Progression::Rpcl, Progression::Pcrl, Progression::Cprl] {
        let expected = sorted(tile, order);
        let mut cursors = vec![Cursor::default(); 33 * tile.components.len()];
        let packets = PacketOrder::new(&tile.tile(), order, Volume::ALL, &mut cursors).unwrap();
        let layers = usize::from(tile.layers);
        let found: Vec<_> = packets.collect();
        assert_eq!(found.len(), expected.len() * layers);
        for (packets, &(r, i, k)) in found.chunks_exact(layers).zip(&expected) {
            for (layer, &packet) in (0..).zip(packets) {
                let expected = Packet {
                    layer,
                    resolution: r,
                    component: i,
                    precinct: k,
                };
                assert_eq!(packet, expected);
            }
        }
    }
}

/// Four components each, two of them equal, where that gives not more than 2000 precincts.
#[test]
fn positions_at_the_limits() {
    let mut random = Random(9);
    let mut checked = 0;
    while checked < 3000 {
        let area = Rect {
            x: span(&mut random),
            y: span(&mut random),
        };
        let mut parameters: Vec<_> = (0..3).map(|_| extreme_parameters(&mut random)).collect();
        parameters.insert(1, parameters[1].clone());
        let tile = OwnedTile::new(area, parameters, random.small(1, 2));
        if (1..=2000).contains(&tile.tile().precinct_count()) {
            check_orders(&tile);
            checked += 1;
        }
    }
}

/// A step across of 255 * 2^47 with the tile at the end of the grid.
#[test]
fn largest_step() {
    for (x0, y0) in [(0, 0), (1, END - 1), (END - 1, 1), (END - 1, END - 1)] {
        let mut parameters = Parameters::plain(32, (15, 15));
        (parameters.xrsiz, parameters.yrsiz) = (255, 255);
        let area = Rect::new(x0, y0, END, END).unwrap();
        let full = OwnedTile::new(area, vec![Parameters::plain(32, (15, 15)), parameters], 1);
        if x0 > 0 && y0 > 0 {
            check_orders(&full);
        } else {
            let precincts = full.tile().precinct_count();
            assert!(precincts > 1 << 17, "{precincts}");
        }
    }
}

/// The first packets of a tile with over 2^69 precincts come at once: this test
/// would not end if anything went through all precincts.
#[test]
fn huge_tiles_start_quickly() {
    let area = Rect::new(0, 0, END, END).unwrap();
    let mut parameters = Parameters::plain(32, (1, 1));
    parameters.precincts[0] = (0, 0);
    let owned = OwnedTile::new(area, vec![parameters; 200], 255);
    let tile = owned.tile();
    assert!(tile.precinct_count() > 1 << 69);
    for progression in [
        Progression::Lrcp,
        Progression::Rlcp,
        Progression::Rpcl,
        Progression::Pcrl,
        Progression::Cprl,
    ] {
        let change = ProgressionChange {
            progression,
            resolution_start: 0,
            resolution_end: 33,
            component_start: 0,
            component_end: 16_384,
            layer_end: 65_535,
        };
        let changes = [change; 2];
        let needed = ChangeMemory::needed(&tile, &changes).unwrap();
        assert!(needed.cursors <= 200 * 33 && needed.sent == 200 * 33);
        let mut cursors = vec![Cursor::default(); needed.cursors];
        let mut sent = vec![0; needed.sent];
        let packets = ChangedOrder::new(&tile, &changes, &mut cursors, &mut sent).unwrap();
        let first: Vec<_> = packets.take(10_000).collect();
        let packets = PacketOrder::new(&tile, progression, Volume::ALL, &mut cursors).unwrap();
        assert!(packets.take(10_000).eq(first));
    }
}
