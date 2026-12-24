// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::{vec, vec::Vec};

use super::auxiliary::rgn_marker;
use super::coding::cod_marker;
use super::model::{CodeBlockStyle, ImageAndTileGrid, MainHeader};
use super::progression::poc_marker;
use super::quantization::qcd_marker;
use super::size::size_marker;
use super::{
    coc_marker, decode_packet_lengths, plt_marker, qcc_marker, read_header, read_segment,
    skip_marker_segment, CodingDefaults, ComponentCoding, ComponentQuantization,
    PacketLengthSegment, ProgressionChange, ProgressionOrder, Transformation,
};
use crate::error::{DecodeError, MarkerError, Result, ValidationError};
use crate::headers::segments::{Crg, Rgn};
use crate::measures::{Dimensions, GridDivisor, Position};
use crate::reader::BitCursor;
use crate::{DecodeSettings, J2kWaveletTransform};

#[test]
fn wavelet_transform_converts_to_external_selector() {
    assert_eq!(
        J2kWaveletTransform::from(Transformation::Reversible53),
        J2kWaveletTransform::Reversible53
    );
    assert_eq!(
        J2kWaveletTransform::from(Transformation::Irreversible97),
        J2kWaveletTransform::Irreversible97
    );
}

#[test]
fn code_block_style_preserves_ht_and_mixed_bits() {
    let style = CodeBlockStyle(0xc0);

    assert!(style.high_throughput());
    assert!(style.mixed());
}

#[test]
fn poc_marker_preserves_wide_component_bounds() {
    let mut marker = Vec::new();
    marker.extend_from_slice(&11_u16.to_be_bytes());
    marker.push(0); // RSpoc
    marker.extend_from_slice(&300_u16.to_be_bytes()); // CSpoc
    marker.extend_from_slice(&1_u16.to_be_bytes()); // LYEpoc
    marker.push(1); // REpoc
    marker.extend_from_slice(&512_u16.to_be_bytes()); // CEpoc
    marker.push(0); // LRCP

    let changes = poc_marker(&mut BitCursor::new(&marker), 600, usize::MAX).expect("POC parses");

    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].component_start, 300);
    assert_eq!(changes[0].component_end, 512);
    assert!(matches!(changes[0].order, ProgressionOrder::Lrcp));
}

#[test]
fn poc_marker_accepts_wide_all_components_sentinel() {
    let mut marker = Vec::new();
    marker.extend_from_slice(&11_u16.to_be_bytes());
    marker.push(0); // RSpoc
    marker.extend_from_slice(&0_u16.to_be_bytes()); // CSpoc
    marker.extend_from_slice(&1_u16.to_be_bytes()); // LYEpoc
    marker.push(1); // REpoc
    marker.extend_from_slice(&u16::MAX.to_be_bytes()); // CEpoc sentinel
    marker.push(4); // CPRL

    let changes = poc_marker(&mut BitCursor::new(&marker), 600, usize::MAX).expect("POC parses");

    assert_eq!(changes[0].component_end, u16::MAX);
    assert!(matches!(changes[0].order, ProgressionOrder::Cprl));
}

#[test]
fn checked_image_dimensions_reject_shrink_factor_overflow() {
    let mut grid = ImageAndTileGrid {
        capabilities: 0,
        reference_grid: Dimensions {
            width: 1024,
            height: 1024,
        },
        image_offset: Position { x: 0, y: 0 },
        tile_size: Dimensions {
            width: 1024,
            height: 1024,
        },
        first_tile_offset: Position { x: 0, y: 0 },
        components: Vec::new(),
        shared_separation: GridDivisor {
            columns: u32::MAX,
            rows: 1,
        },
        resolution_divisor: GridDivisor {
            columns: 2,
            rows: 1,
        },
    };

    assert!(matches!(
        grid.checked_output_size(),
        Err(DecodeError::Validation(ValidationError::InvalidDimensions))
    ));
    (grid.shared_separation.columns, grid.shared_separation.rows) = (1, u32::MAX);
    grid.resolution_divisor.rows = 2;
    assert!(matches!(
        grid.checked_output_size(),
        Err(DecodeError::Validation(ValidationError::InvalidDimensions))
    ));

    grid.shared_separation.rows = 1;
    assert_eq!(
        grid.checked_output_size().expect("divisors of 2"),
        Dimensions {
            width: 512,
            height: 512,
        }
    );
}

#[test]
fn truncated_siz_is_not_consumed() {
    let data = [0, 4, 0, 0, 0xA5];
    let mut reader = BitCursor::new(&data);

    assert!(matches!(
        size_marker(&mut reader, usize::MAX),
        Err(DecodeError::Marker(MarkerError::ParseFailure("SIZ")))
    ));
    assert_eq!(reader.byte_position(), 0);
}

#[test]
fn cod_with_an_invalid_layer_count_is_not_consumed() {
    let data = [0, 12, 0, 0, 0, 0, 0xA5];
    let mut reader = BitCursor::new(&data);

    assert!(cod_marker(&mut reader).is_err());
    assert_eq!(reader.byte_position(), 0);
}

/// A COD segment body: LRCP, one layer, no MCT, one decomposition level, the
/// given code-block exponent offsets and, when given, precinct sizes.
fn cod_body(xcb: u8, ycb: u8, precincts: &[u8]) -> Vec<u8> {
    let mut body = u16::try_from(12 + precincts.len())
        .expect("COD length")
        .to_be_bytes()
        .to_vec();
    body.extend_from_slice(&[
        u8::from(!precincts.is_empty()),
        0,
        0,
        1,
        0,
        1,
        xcb,
        ycb,
        0,
        1,
    ]);
    body.extend_from_slice(precincts);
    body
}

fn parses_cod(body: &[u8]) -> bool {
    match cod_marker(&mut BitCursor::new(body)) {
        Ok(_) => true,
        Err(DecodeError::Marker(MarkerError::ParseFailure("COD"))) => false,
        Err(other) => panic!("unexpected COD error: {other}"),
    }
}

#[test]
fn cod_code_block_sizes_follow_table_a18() {
    // Exponent offsets 0-8 (4 to 1024 samples), at most 4096 samples a block.
    for (xcb, ycb) in [(0, 0), (4, 4), (8, 0), (0, 8), (5, 3)] {
        assert!(parses_cod(&cod_body(xcb, ycb, &[])), "xcb {xcb} ycb {ycb}");
    }
    for (xcb, ycb) in [(9, 0), (0, 9), (5, 4), (8, 1), (57, 4)] {
        assert!(!parses_cod(&cod_body(xcb, ycb, &[])), "xcb {xcb} ycb {ycb}");
    }
}

#[test]
fn cod_precinct_exponents_are_zero_only_at_the_lowest_resolution() {
    // Table A.21. Above resolution 0, B-17 and B-18 use PPx - 1 and PPy - 1.
    assert!(parses_cod(&cod_body(4, 4, &[0x00, 0x11])));
    for above in [0x10, 0x01, 0x00] {
        assert!(!parses_cod(&cod_body(4, 4, &[0x00, above])), "{above:#04x}");
    }
}

#[test]
fn fuzzed_precinct_and_code_block_sizes_fail_to_parse() {
    // From region_scaled_fuzz: PPx = 0 at resolution 1 made PPx - 1
    // underflow, and with an out-of-range code-block exponent the code-block
    // width then wrapped to 0 and decode planning divided by it.
    let options = crate::EncodeOptions {
        num_decomposition_levels: 1,
        precinct_exponents: vec![(15, 15), (15, 15)],
        ..crate::EncodeOptions::default()
    };
    let pixels = (0..64).collect::<Vec<u8>>();
    let mut codestream = crate::encode(&pixels, 8, 8, 1, 8, false, &options).expect("encode");
    let cod = codestream
        .windows(2)
        .position(|marker| marker == [0xff, 0x52])
        .expect("COD marker");
    // After FF52: Lcod, Scod, SGcod (4 bytes), decomposition levels, xcb.
    codestream[cod + 10] = 30;
    // Then ycb, style, transform and one precinct byte per resolution.
    codestream[cod + 15] &= 0xf0;

    assert!(matches!(
        crate::Image::new(&codestream, &DecodeSettings::default()),
        Err(DecodeError::Marker(MarkerError::ParseFailure("COD")))
    ));
}

#[test]
fn undersized_qcd_is_not_consumed() {
    let data = [0, 2, 0, 0xA5];
    let mut reader = BitCursor::new(&data);

    assert!(qcd_marker(&mut reader).is_err());
    assert_eq!(reader.byte_position(), 0);
}

#[test]
fn poc_with_an_invalid_change_is_not_consumed() {
    let data = [0, 9, 1, 0, 0, 1, 1, 2, 0, 0xA5];
    let mut reader = BitCursor::new(&data);

    assert!(poc_marker(&mut reader, 3, usize::MAX).is_err());
    assert_eq!(reader.byte_position(), 0);
}

#[test]
fn rgn_with_an_invalid_length_is_not_consumed() {
    let data = [0, 4, 1, 0, 3, 0xA5];
    let mut reader = BitCursor::new(&data);

    assert!(rgn_marker(&mut reader, 3).is_err());
    assert_eq!(reader.byte_position(), 0);
}

#[test]
fn crg_marker_requires_one_registration_pair_per_component() {
    let crg = |reader: &mut BitCursor<'_>| read_segment(reader, |bytes| Crg::parse(bytes, 2));
    let valid = [0, 10, 0, 1, 0, 2, 0, 3, 0, 4];
    let mut reader = BitCursor::new(&valid);
    assert_eq!(crg(&mut reader), Ok(Crg));
    assert_eq!(reader.byte_position(), valid.len());

    let invalid_length = [0, 9, 0, 1, 0, 2, 0, 3, 0, 4];
    let mut reader = BitCursor::new(&invalid_length);
    assert!(crg(&mut reader).is_err());
    assert_eq!(reader.byte_position(), 0);

    let truncated = [0, 10, 0, 1, 0, 2, 0, 3];
    let mut reader = BitCursor::new(&truncated);
    assert!(crg(&mut reader).is_err());
}

#[test]
fn packet_lengths_must_fit_u32() {
    let maximum = [0x8f, 0xff, 0xff, 0xff, 0x7f];
    assert_eq!(decode_packet_lengths(&maximum), Ok(vec![u32::MAX]));
    let too_large = [0x90, 0x80, 0x80, 0x80, 0x00];
    assert!(matches!(
        decode_packet_lengths(&too_large),
        Err(DecodeError::Marker(MarkerError::ParseFailure(
            "packet lengths"
        )))
    ));
}

#[test]
fn incomplete_packet_length_varint_is_rejected() {
    assert_eq!(
        decode_packet_lengths(&[0x81]),
        Err(crate::DecodeError::Marker(MarkerError::ParseFailure(
            "packet lengths"
        )))
    );
    assert_eq!(decode_packet_lengths(&[0x81, 0x01]), Ok(vec![129]));
}

#[test]
fn public_marker_function_signatures_stay_stable() {
    let _: for<'a> fn(
        &mut BitCursor<'a>,
        &DecodeSettings,
        usize,
        Option<u8>,
    ) -> Result<MainHeader<'a>> = read_header;
    let _: fn(&mut BitCursor<'_>) -> Result<CodingDefaults> = cod_marker;
    let _: fn(&mut BitCursor<'_>, u16) -> Result<(u16, ComponentCoding)> = coc_marker;
    let _: fn(&mut BitCursor<'_>) -> Result<ComponentQuantization> = qcd_marker;
    let _: fn(&mut BitCursor<'_>, u16) -> Result<(u16, ComponentQuantization)> = qcc_marker;
    let _: fn(&mut BitCursor<'_>, u16, usize) -> Result<Vec<ProgressionChange>> = poc_marker;
    let _: fn(&mut BitCursor<'_>, usize) -> Result<PacketLengthSegment> = plt_marker;
    let _: fn(&mut BitCursor<'_>, u16) -> Result<Rgn> = rgn_marker;
    let _: fn(&mut BitCursor<'_>, u8) -> Result<()> = skip_marker_segment;
    let _: fn(&[u8]) -> Result<Vec<u32>> = decode_packet_lengths;
}

#[test]
fn marker_owned_vectors_require_fallible_reservation() {
    const OWNERS: &[(&str, &str)] = &[
        ("coding", include_str!("coding.rs")),
        ("progression", include_str!("progression.rs")),
        ("quantization", include_str!("quantization.rs")),
        ("size", include_str!("size.rs")),
    ];

    for &(name, source) in OWNERS {
        assert!(
            source.contains("try_reserve_decode_elements"),
            "{name} must reserve untrusted marker-owned vectors fallibly"
        );
        assert!(
            !source.contains("Vec::with_capacity"),
            "{name} must not allocate marker-owned vectors infallibly"
        );
    }
}
