// SPDX-License-Identifier: MIT OR Apache-2.0

//! SIZ: Table A.9, the limits and the order of the faults.

use crate::headers::segments::{SegmentError, Siz, SizStart};
use crate::headers::View;
use std::prelude::rust_2021::*;
use std::vec;

use crate::headers::tests::support::{hex, whole};

/// The fields of a segment that is valid until a test changes it. `x` and `y`
/// hold the end and the start of the image, the size and the start of a tile.
#[derive(Clone)]
struct Fields {
    x: [u32; 4],
    y: [u32; 4],
    component_count: u16,
    components: Vec<[u8; 3]>,
    cut_to: usize,
}

const END: usize = 0;
const START: usize = 1;
const TILE: usize = 2;
const ORIGIN: usize = 3;

impl Fields {
    fn valid() -> Self {
        Self {
            x: [1000, 100, 300, 50],
            y: [1000, 100, 300, 50],
            component_count: 3,
            components: vec![[7, 1, 1], [7, 2, 2], [7, 2, 2]],
            cut_to: usize::MAX,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0, 0, 0, 0];
        for (x, y) in self.x.iter().zip(&self.y) {
            bytes.extend(x.to_be_bytes());
            bytes.extend(y.to_be_bytes());
        }
        bytes.extend(self.component_count.to_be_bytes());
        bytes.extend(self.components.as_flattened());
        bytes.truncate(self.cut_to);
        bytes
    }

    fn with(change: impl FnOnce(&mut Self)) -> Self {
        let mut fields = Self::valid();
        change(&mut fields);
        fields
    }

    fn error(&self) -> Option<SegmentError> {
        Siz::parse(&self.bytes()).err()
    }
}

#[test]
fn reads_every_field() {
    let mut bytes = hex("002F 4001 \
         00000200 00000100 00000010 00000008 \
         00000080 00000040 0000000C 00000004 \
         0003 07 01 01  87 02 02  25 FF 03");
    let siz = whole(&mut bytes, SegmentError::Truncated, Siz::parse);
    assert_eq!(siz.capabilities(), 0x4001);
    let area = siz.image_area();
    assert_eq!((area.x0, area.y0, area.x1, area.y1), (16, 8, 512, 256));
    assert_eq!((area.width(), area.height()), (496, 248));
    let (width, height) = siz.tile_size();
    assert_eq!((width.get(), height.get()), (128, 64));
    assert_eq!(siz.tile_origin(), (12, 4));
    assert_eq!((siz.tiles_across(), siz.tiles_down()), (4, 4));
    assert_eq!(siz.tile_count(), 16);
    let components: Vec<_> = siz
        .components()
        .iter()
        .map(|c| {
            let separation = (c.separation_x.get(), c.separation_y.get());
            (c.depth.bits, c.depth.signed, separation)
        })
        .collect();
    assert_eq!(
        components,
        [(8, false, (1, 1)), (8, true, (2, 2)), (38, false, (255, 3))]
    );
}

#[test]
fn length_is_ignored() {
    let mut bytes = Fields::valid().bytes();
    let expected = Siz::parse(&bytes).unwrap().used;
    for length in [0_u16, 1, 46, 48, 0xFFFF] {
        bytes[..2].copy_from_slice(&length.to_be_bytes());
        assert_eq!(Siz::parse(&bytes).unwrap().used, expected);
    }
}

#[test]
fn stops_before_the_components() {
    let mut fields = Fields::valid();
    fields.component_count = 16_384;
    fields.cut_to = 38;
    let bytes = fields.bytes();
    let start = SizStart::parse(&bytes).unwrap();
    assert_eq!(start.component_count(), 16_384);
    assert_eq!(start.image_area().width(), 900);
    assert_eq!(start.finish(), Err(SegmentError::Truncated));

    let bytes = Fields::valid().bytes();
    let finished = SizStart::parse(&bytes).unwrap().finish();
    assert_eq!(finished, Siz::parse(&bytes));
}

#[test]
fn component_count_limits() {
    for (count, error) in [
        (0, Some(SegmentError::Components)),
        (1, None),
        (16_384, None),
        (16_385, Some(SegmentError::TooManyComponents)),
        (65_535, Some(SegmentError::TooManyComponents)),
    ] {
        let fields = Fields::with(|f| {
            f.component_count = count;
            f.components = vec![[7, 1, 1]; usize::from(count)];
        });
        assert_eq!(fields.error(), error, "{count} components");
    }
}

#[test]
fn depth_limits() {
    for byte in 0..=255_u8 {
        let fields = Fields::with(|f| f.components[1][0] = byte);
        let expected = (byte % 128 > 37).then_some(SegmentError::Components);
        assert_eq!(fields.error(), expected, "Ssiz {byte}");
    }
}

/// Runs a check in both directions of the grid.
fn both_directions(values: [u32; 4], error: Option<SegmentError>) {
    let x = Fields::with(|f| f.x = values);
    let y = Fields::with(|f| f.y = values);
    assert_eq!(x.error(), error, "X {values:?}");
    assert_eq!(y.error(), error, "Y {values:?}");
}

#[test]
fn image_and_tile_limits() {
    use SegmentError::{Dimensions, TileOffsets};
    const MAX: u32 = u32::MAX;
    for (values, error) in [
        // Image end, image start, tile size, tile start.
        ([0, 0, 1, 0], Some(Dimensions)),
        ([1, 0, 1, 0], None),
        ([5, 4, 5, 0], None),
        ([5, 5, 6, 0], Some(Dimensions)),
        ([5, 6, 7, 0], Some(Dimensions)),
        ([5, 0, 0, 0], Some(Dimensions)),
        ([5, 4, 1, 4], None),
        ([5, 4, 1, 5], Some(Dimensions)),
        ([9, 4, 1, 5], Some(TileOffsets)),
        ([9, 4, 5, 0], None),
        ([9, 4, 4, 0], Some(TileOffsets)),
        ([9, 4, 2, 3], None),
        ([9, 4, 1, 3], Some(TileOffsets)),
        // The end of the first tile does not fit 32 bits.
        ([MAX, MAX - 1, MAX, 0], None),
        ([MAX, MAX - 1, 1, MAX - 1], None),
        ([MAX, MAX - 1, 2, MAX - 2], None),
        ([MAX, MAX - 1, MAX, MAX - 1], None),
        ([MAX, MAX - 1, MAX, 1], None),
        ([MAX, MAX - 1, MAX - 1, 0], Some(TileOffsets)),
    ] {
        both_directions(values, error);
    }
}

#[test]
fn separation_limits() {
    for (record, error) in [
        ([7, 1, 1], None),
        ([7, 255, 255], None),
        ([7, 0, 1], Some(SegmentError::Components)),
        ([7, 1, 0], Some(SegmentError::Components)),
    ] {
        for index in 0..3 {
            let fields = Fields::with(|f| f.components[index] = record);
            assert_eq!(fields.error(), error, "{record:?} at {index}");
        }
    }
}

#[test]
fn tile_count_limits() {
    let tiles = |across, down| {
        Fields::with(|f| {
            f.x = [across, 0, 1, 0];
            f.y = [down * 10 - 9, 0, 10, 0];
        })
    };
    let too_many = Some(SegmentError::TooManyTiles);
    for (across, down, error) in [
        (65_536, 1, None),
        (1, 65_536, None),
        (256, 256, None),
        (65_537, 1, too_many),
        (1, 65_537, too_many),
        (257, 256, too_many),
        (65_536, 65_536, too_many),
        (u32::MAX, 400_000_000, too_many),
    ] {
        let fields = tiles(across, down);
        assert_eq!(fields.error(), error, "{across} by {down}");
        if error.is_none() {
            let bytes = fields.bytes();
            let siz = Siz::parse(&bytes).unwrap().segment;
            assert_eq!((siz.tiles_across(), siz.tiles_down()), (across, down));
            assert_eq!(siz.tile_count(), across * down);
        }
    }
}

/// Breaks rule `rule` of the description, where the rule has directions along
/// X or along Y. Gives the error that belongs to it.
fn break_rule(fields: &mut Fields, rule: u32, along_x: bool) -> SegmentError {
    let axis = if along_x {
        &mut fields.x
    } else {
        &mut fields.y
    };
    match rule {
        1 => {
            fields.cut_to = 37;
            SegmentError::Truncated
        }
        2 => {
            axis[START] = axis[END];
            SegmentError::Dimensions
        }
        3 if along_x => {
            fields.component_count = 0;
            SegmentError::Components
        }
        3 => {
            fields.component_count = 16_385;
            SegmentError::TooManyComponents
        }
        4 if along_x => {
            fields.components[1][0] = 38;
            SegmentError::Components
        }
        4 => {
            fields.cut_to = 38 + 8;
            SegmentError::Truncated
        }
        5 => {
            axis[TILE] = 0;
            SegmentError::Dimensions
        }
        6 => {
            axis[ORIGIN] = axis[END];
            SegmentError::Dimensions
        }
        7 => {
            axis[ORIGIN] = axis[START] + 1;
            SegmentError::TileOffsets
        }
        8 => {
            axis[TILE] = axis[START] - axis[ORIGIN];
            SegmentError::TileOffsets
        }
        9 => {
            fields.components[0][if along_x { 1 } else { 2 }] = 0;
            SegmentError::Components
        }
        _ => {
            axis[END] = 100_000;
            axis[START] = 50;
            axis[TILE] = 1;
            SegmentError::TooManyTiles
        }
    }
}

#[test]
fn the_first_broken_rule_counts() {
    for first in 1..=10 {
        for second in first + 1..=10 {
            for along_x in [true, false] {
                let mut fields = Fields::valid();
                break_rule(&mut fields, second, !along_x);
                let expected = break_rule(&mut fields, first, along_x);
                assert_eq!(
                    fields.error(),
                    Some(expected),
                    "rules {first} and {second}, first along x: {along_x}"
                );
            }
        }
    }
}

#[test]
fn components_are_checked_in_turn() {
    // Component 1 is too deep and component 2 is cut off, and the reverse.
    let deep_first = Fields::with(|f| {
        f.components[1][0] = 38;
        f.cut_to = 38 + 7;
    });
    assert_eq!(deep_first.error(), Some(SegmentError::Components));
    let cut_first = Fields::with(|f| {
        f.components[1][0] = 38;
        f.cut_to = 38 + 5;
    });
    assert_eq!(cut_first.error(), Some(SegmentError::Truncated));
}
