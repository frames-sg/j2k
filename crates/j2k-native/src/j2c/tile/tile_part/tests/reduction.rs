// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::parse_tile_part;
use super::{header, inherited_tile_state};
use crate::reader::BitCursor;
use crate::{DecodeError, DecodingError};

#[test]
fn tile_part_coc_cannot_shorten_the_requested_reduction_ladder() {
    let mut main_header = header();
    main_header.omitted_resolutions = 1;
    main_header.grid.resolution_divisor.columns = 2;
    main_header.grid.resolution_divisor.rows = 2;
    for component in &mut main_header.components {
        component.coding.parameters.decomposition_levels = 1;
        component
            .coding
            .parameters
            .precinct_exponents
            .push((15, 15));
    }
    main_header
        .coding_defaults
        .component_coding
        .parameters
        .decomposition_levels = 1;
    main_header
        .coding_defaults
        .component_coding
        .parameters
        .precinct_exponents
        .push((15, 15));

    let (mut tiles, mut budget, _) = inherited_tile_state(&main_header);
    let mut bytes = vec![
        0xff, 0x90, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x19, 0x00, 0x01,
    ];
    // COC for component zero with no decomposition levels, followed by SOD.
    bytes.extend_from_slice(&[
        0xff, 0x53, 0x00, 0x09, 0x00, 0x00, 0x00, 0x04, 0x04, 0x00, 0x01, 0xff, 0x93,
    ]);
    let mut ppm_packet_idx = 0;

    let error = parse_tile_part(
        &mut BitCursor::new(&bytes),
        &main_header,
        &mut tiles,
        &mut ppm_packet_idx,
        &mut budget,
    )
    .expect_err("tile COC must not undercut the requested reduction");

    assert!(matches!(
        error,
        DecodeError::Decoding(DecodingError::UnsupportedFeature(
            "tile coding style has fewer levels than the requested reduction"
        ))
    ));
}
