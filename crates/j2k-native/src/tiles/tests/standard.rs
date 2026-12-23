// SPDX-License-Identifier: MIT OR Apache-2.0

//! The worked examples of the standard.

use crate::tiles::tests::common::{OwnedTile, Parameters};
use crate::tiles::tests::header::{TestBits, TestTree};
use crate::tiles::{
    read_code_block, read_length, CodeBlockPlace, CodeBlockState, HeaderBits, LBLOCK_START,
};
use crate::tiles::{Cursor, Packet, PacketOrder, Progression, Rect, Volume};
use std::num::NonZeroU8;
use std::prelude::rust_2021::*;
use std::vec;

/// B.4 with Figures B.6 and B.7: four by four tiles, two components.
#[test]
fn mapping_of_components() {
    // tx0, tx1 and ty0, ty1 as the text gives them, then the same in the
    // coordinates of component 1 with the sizes, from Figure B.7.
    let columns = [(152, 396), (396, 792), (792, 1188), (1188, 1432)];
    let rows = [(234, 297), (297, 594), (594, 891), (891, 954)];
    let half_columns = [
        (76, 198, 122),
        (198, 396, 198),
        (396, 594, 198),
        (594, 716, 122),
    ];
    let half_rows = [
        (117, 149, 32),
        (149, 297, 148),
        (297, 446, 149),
        (446, 477, 31),
    ];
    let widths = [244, 396, 396, 244];
    // Figure B.6 prints 244 x 297 for the last tile, but its corners (1188, 891)
    // and (1432, 954) and the other tiles of the row say 63.
    let heights = [63, 297, 297, 63];

    let full = Parameters::plain(0, (15, 15));
    let half = Parameters {
        xrsiz: 2,
        yrsiz: 2,
        ..full.clone()
    };
    for (p, q) in (0..4).flat_map(|p| (0..4).map(move |q| (p, q))) {
        let (x, y) = (columns[p], rows[q]);
        let tile = Rect::new(x.0, y.0, x.1, y.1).unwrap();
        let area = full.component().area(tile);
        assert_eq!(area, tile);
        assert_eq!((area.x.len(), area.y.len()), (widths[p], heights[q]));

        let area = half.component().area(tile);
        let (x, y) = (half_columns[p], half_rows[q]);
        assert_eq!(area, Rect::new(x.0, y.0, x.1, y.1).unwrap());
        assert_eq!((area.x.len(), area.y.len()), (x.2, y.2));
    }
}

/// The note in B.12: two components with 7 and 3 resolution levels in RPCL.
#[test]
fn different_numbers_of_levels() {
    let area = Rect::new(0, 0, 100, 100).unwrap();
    let parameters = [6, 2].map(|levels| Parameters::plain(levels, (15, 15)));
    let tile = OwnedTile::new(area, parameters.to_vec(), 1);
    let mut cursors = [Cursor::default(); 2];
    let packets =
        PacketOrder::new(&tile.tile(), Progression::Rpcl, Volume::ALL, &mut cursors).unwrap();
    let found: Vec<_> = packets.map(|p| (p.resolution, p.component)).collect();
    let both = (0..3).flat_map(|r| [(r, 0), (r, 1)]);
    let expected: Vec<_> = both.chain((3..7).map(|r| (r, 0))).collect();
    assert_eq!(found, expected);
}

/// As in the note to Figure B.14, with other numbers: first RLCP for some layers
/// and resolution levels, then LRCP for the rest.
#[test]
fn two_volumes() {
    let area = Rect::new(0, 0, 8, 8).unwrap();
    let tile = OwnedTile::new(area, vec![Parameters::plain(2, (15, 15))], 3);
    let first = crate::tiles::ProgressionChange {
        progression: Progression::Rlcp,
        resolution_start: 0,
        resolution_end: 2,
        component_start: 0,
        component_end: 1,
        layer_end: 2,
    };
    let second = crate::tiles::ProgressionChange {
        progression: Progression::Lrcp,
        resolution_end: 3,
        layer_end: 3,
        ..first
    };
    let changes = [first, second];
    let mut sent = [0; 3];
    let tile = tile.tile();
    let packets = crate::tiles::ChangedOrder::new(&tile, &changes, &mut [], &mut sent).unwrap();
    let found: Vec<_> = packets
        .map(
            |Packet {
                 layer, resolution, ..
             }| (layer, resolution),
        )
        .collect();
    let expected = [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1), // first volume
        (0, 2),
        (1, 2),
        (2, 0),
        (2, 1),
        (2, 2),
    ];
    assert_eq!(found, expected);
}

fn passes(count: u8) -> NonZeroU8 {
    NonZeroU8::new(count).unwrap()
}

/// Note 1 in B.10.7.1: a code-block in four layers.
#[test]
fn one_codeword_segment() {
    let mut bits = TestBits::new("0110 0011111 110101100 1010000110");
    let mut lblock = LBLOCK_START;
    for (count, length) in [(1, 6), (9, 31), (2, 44), (5, 134)] {
        lblock = crate::tiles::header::read_lblock(lblock, &mut bits).unwrap();
        assert_eq!(read_length(lblock, passes(count), &mut bits), Ok(length));
    }
    assert_eq!((lblock, bits.left()), (6, 0));
}

/// The note in B.10.7.2: four segments after one increase of Lblock. The
/// standard prints "11 1110 (Lblock increased to 8)".
#[test]
fn several_codeword_segments() {
    let mut bits = TestBits::new("111110 00000110 001001011 10000110 11000000");
    let lblock = crate::tiles::header::read_lblock(LBLOCK_START, &mut bits).unwrap();
    assert_eq!(lblock, 8);
    for (count, length) in [(1, 6), (2, 75), (1, 134), (1, 192)] {
        assert_eq!(read_length(lblock, passes(count), &mut bits), Ok(length));
    }
    assert_eq!(bits.left(), 0);
}

/// Table B.5: a precinct with three by two code-blocks in two layers.
#[test]
fn example_packet_headers() {
    let layers = [
        "1 111 000111 1100 0 0100  1 01 10 10 00100  0 0 0",
        "1 1 1100 0 1010  0 10 0  1 1 0 0 001  1 00011 0 0 010",
    ];
    // Zero bit-planes, passes and bytes in raster order.
    let expected = [
        [Some((3, 3, 4)), Some((4, 2, 4)), None, None, None, None],
        [
            Some((3, 3, 10)),
            None,
            None,
            None,
            Some((3, 1, 1)),
            Some((6, 1, 2)),
        ],
    ];
    let (mut inclusion, mut planes) = (TestTree::new(3, 2), TestTree::new(3, 2));
    let mut states = [CodeBlockState::default(); 6];
    for (layer, (header, expected)) in (0..).zip(layers.iter().zip(expected)) {
        let mut bits = TestBits::new(header);
        assert_eq!(bits.bits(1), Some(1), "not a zero length packet");
        let mut found = [None; 6];
        for (index, (state, found)) in (0..).zip(states.iter_mut().zip(&mut found)) {
            let (column, row) = (index % 3, index / 3);
            let place = CodeBlockPlace { layer, column, row };
            let count =
                read_code_block(state, place, &mut inclusion, &mut planes, &mut bits).unwrap();
            *found = count.map(|count| {
                let length = read_length(state.lblock, count, &mut bits).unwrap();
                (state.zero_bit_planes.unwrap(), count.get(), length)
            });
        }
        assert_eq!(found, expected);
        assert_eq!(bits.left(), 0);
    }
}
