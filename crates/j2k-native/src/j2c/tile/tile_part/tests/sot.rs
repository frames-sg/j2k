// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::parse_tile_part;
use super::{header, inherited_tile_state, tile_part_bytes};
use crate::error::{DecodeError, MarkerError, TileError};
use crate::headers::segments::Sot;
use crate::j2c::codestream::read_segment;
use crate::reader::BitCursor;

#[test]
fn sot_marker_rejects_noncanonical_segment_length() {
    for length in [9_u16, 11] {
        let mut bytes = [
            0x00, 0x00, // Lsot
            0x00, 0x00, // Isot
            0x00, 0x00, 0x00, 0x0e, // Psot
            0x00, 0x01, // TPsot, TNsot
        ];
        bytes[..2].copy_from_slice(&length.to_be_bytes());
        let mut reader = BitCursor::new(&bytes);

        assert!(read_segment(&mut reader, Sot::parse).is_err());
        assert_eq!(reader.byte_position(), 0, "an invalid SOT is not consumed");
    }
}

#[test]
fn sot_marker_accepts_only_a_complete_canonical_header() {
    let bytes = [
        0x00, 0x0a, // Lsot
        0x00, 0x02, // Isot
        0x00, 0x00, 0x00, 0x20, // Psot
        0x03, 0x04, // TPsot, TNsot
    ];
    let mut reader = BitCursor::new(&bytes);
    let parsed = read_segment(&mut reader, Sot::parse).expect("canonical SOT header");

    assert_eq!(parsed.tile, 2);
    assert_eq!(parsed.length, 32);
    assert_eq!(parsed.part, 3);
    assert_eq!(parsed.part_count, 4);
    assert_eq!(reader.byte_position(), bytes.len());

    for truncated_len in 0..bytes.len() {
        let mut reader = BitCursor::new(&bytes[..truncated_len]);
        assert!(read_segment(&mut reader, Sot::parse).is_err());
        assert!(reader.byte_position() <= truncated_len);
    }
}

#[test]
fn invalid_sot_length_is_typed_and_preserves_tile_owner_state() {
    let main_header = header();
    let (mut tiles, mut budget, retained_before) = inherited_tile_state(&main_header);
    let bytes = [
        0xff, 0x90, // SOT
        0x00, 0x09, // invalid Lsot
        0x00, 0x00, // Isot
        0x00, 0x00, 0x00, 0x0e, // Psot
        0x00, 0x01, // TPsot, TNsot
        0xff, 0x93, // SOD
    ];
    let mut reader = BitCursor::new(&bytes);
    let mut ppm_packet_idx = 0;

    let error = parse_tile_part(
        &mut reader,
        &main_header,
        &mut tiles,
        &mut ppm_packet_idx,
        &mut budget,
    )
    .expect_err("invalid Lsot must reject");

    assert_eq!(error, DecodeError::Marker(MarkerError::ParseFailure("SOT")));
    assert_eq!(reader.byte_position(), 2, "only the marker is consumed");
    assert_eq!(ppm_packet_idx, 0);
    assert!(tiles[0].tile_parts.is_empty());
    assert_eq!(budget.retained_bytes(), retained_before);
    budget
        .validate_owner_graph(&tiles)
        .expect("failed SOT parsing leaves the owner graph unchanged");
}

#[test]
fn invalid_tile_index_and_short_psot_preserve_tile_owner_state() {
    let main_header = header();
    for (bytes, expected) in [
        (
            tile_part_bytes(1, 14, true),
            DecodeError::Tile(TileError::InvalidIndex),
        ),
        (
            tile_part_bytes(0, 11, true),
            DecodeError::Tile(TileError::Invalid),
        ),
    ] {
        let (mut tiles, mut budget, retained_before) = inherited_tile_state(&main_header);
        let mut reader = BitCursor::new(&bytes);
        let mut ppm_packet_idx = 0;

        let error = parse_tile_part(
            &mut reader,
            &main_header,
            &mut tiles,
            &mut ppm_packet_idx,
            &mut budget,
        )
        .expect_err("invalid SOT semantics must reject");

        assert_eq!(error, expected);
        assert_eq!(ppm_packet_idx, 0);
        assert!(tiles[0].tile_parts.is_empty());
        assert_eq!(budget.retained_bytes(), retained_before);
        budget
            .validate_owner_graph(&tiles)
            .expect("invalid SOT semantics leave owners unchanged");
    }
}
