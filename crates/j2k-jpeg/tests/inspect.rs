// SPDX-License-Identifier: MIT OR Apache-2.0

//! Integration tests for `Decoder::inspect`.

use j2k_jpeg::{
    find_scan_ranges, is_sof_marker, iter_segments, parse_dri, parse_sof_info,
    prepare_tiff_jpeg_tile, rewrite_sof_dimensions, ColorSpace, ColorTransform, DecodeOptions,
    Decoder, DuplicateTablePolicy, Info, JpegError, JpegTilePrepareOptions, JpegView, McuGeometry,
    PreparedJpeg, RestartSegment, SofKind, UnsupportedReason,
};
use j2k_jpeg::{
    CompressedPayloadKind, CompressedTransferSyntax, PassthroughDecision, PassthroughRequirements,
};

use fixtures::{
    progressive_12bit_grayscale_8x8_jpeg, progressive_12bit_rgb_8x8_jpeg, progressive_8x8_jpeg,
};
use j2k_test_support as fixtures;
use j2k_test_support::{
    minimal_baseline_jpeg, minimal_baseline_jpeg_with_restart_interval,
    restart_coded_grayscale_jpeg,
};

fn minimal_jpeg_with_sof_marker(marker: u8) -> Vec<u8> {
    let mut bytes = minimal_baseline_jpeg();
    let pos = bytes
        .windows(2)
        .position(|window| window == [0xff, 0xc0])
        .expect("minimal fixture has SOF0 marker");
    bytes[pos + 1] = marker;
    bytes
}

fn scan_data_offset(bytes: &[u8]) -> usize {
    let sos_pos = bytes
        .windows(2)
        .position(|window| window == [0xff, 0xda])
        .expect("SOS marker");
    let len = u16::from_be_bytes([bytes[sos_pos + 2], bytes[sos_pos + 3]]) as usize;
    sos_pos + 2 + len
}

fn restart_marker_offsets(bytes: &[u8]) -> Vec<usize> {
    bytes
        .windows(2)
        .enumerate()
        .filter_map(|(offset, window)| {
            (window[0] == 0xff && (0xd0..=0xd7).contains(&window[1])).then_some(offset)
        })
        .collect()
}

fn prepare_options() -> JpegTilePrepareOptions {
    JpegTilePrepareOptions {
        expected_dimensions: None,
        duplicate_table_policy: DuplicateTablePolicy::RejectConflicting,
        repair_zero_sof_dimensions: false,
        validate_restart_markers: false,
    }
}

fn zero_sof_jpeg() -> Vec<u8> {
    let mut bytes = minimal_baseline_jpeg();
    let sof = bytes
        .windows(2)
        .position(|window| window == [0xff, 0xc0])
        .expect("SOF");
    bytes[sof + 5] = 0;
    bytes[sof + 6] = 0;
    bytes[sof + 7] = 0;
    bytes[sof + 8] = 0;
    bytes
}

fn split_tables_and_scan(bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let ranges = find_scan_ranges(bytes).expect("scan ranges");
    let mut tables = Vec::new();
    tables.extend_from_slice(&[0xff, 0xd8]);
    tables.extend_from_slice(&bytes[2..ranges.sos_marker_offset]);
    tables.extend_from_slice(&[0xff, 0xd9]);

    let mut tile = Vec::new();
    tile.extend_from_slice(&bytes[ranges.sos_marker_offset..]);
    (tables, tile)
}

fn jpeg_tables_only(bytes: &[u8]) -> Vec<u8> {
    let mut tables = vec![0xff, 0xd8];
    for segment in iter_segments(bytes) {
        let segment = segment.expect("fixture segment parses");
        if matches!(segment.marker, 0xdb | 0xc4) {
            let end = segment.payload_offset + segment.payload.len();
            tables.extend_from_slice(&bytes[segment.marker_offset..end]);
        }
    }
    tables.extend_from_slice(&[0xff, 0xd9]);
    tables
}

fn without_coding_tables(bytes: &[u8]) -> Vec<u8> {
    let ranges = iter_segments(bytes)
        .filter_map(|segment| {
            let segment = segment.expect("fixture segment parses");
            matches!(segment.marker, 0xdb | 0xc4)
                .then_some(segment.marker_offset..segment.payload_offset + segment.payload.len())
        })
        .collect::<Vec<_>>();
    let mut tile = bytes.to_vec();
    for range in ranges.into_iter().rev() {
        tile.drain(range);
    }
    tile
}

fn mutate_first_dqt_value(tables: &[u8]) -> Vec<u8> {
    let mut out = tables.to_vec();
    let dqt = out
        .windows(2)
        .position(|window| window == [0xff, 0xdb])
        .expect("DQT");
    out[dqt + 5] ^= 0x7f;
    out
}

fn restart_jpeg() -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[0xff, 0xd8]);
    bytes.extend_from_slice(&[0xff, 0xdb, 0x00, 67, 0x00]);
    bytes.extend(std::iter::repeat_n(16u8, 64));
    bytes.extend_from_slice(&[0xff, 0xc0, 0x00, 11, 8, 0, 8, 0, 16, 1, 1, 0x11, 0]);
    bytes.extend_from_slice(&[0xff, 0xdd, 0x00, 0x04, 0x00, 0x01]);
    bytes.extend_from_slice(&[
        0xff, 0xc4, 0x00, 20, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    bytes.extend_from_slice(&[
        0xff, 0xc4, 0x00, 20, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    bytes.extend_from_slice(&[0xff, 0xda, 0x00, 0x08, 1, 1, 0x00, 0, 63, 0]);
    bytes.extend_from_slice(&[0x00, 0xff, 0xd0, 0x00, 0xff, 0xd9]);
    bytes
}

fn segment_payload(bytes: &[u8], marker: u8) -> &[u8] {
    iter_segments(bytes)
        .find_map(|segment| {
            let segment = segment.expect("segment parses");
            (segment.marker == marker).then_some(segment.payload)
        })
        .expect("marker present")
}

#[test]
fn public_segment_iterator_reports_header_markers_without_stuffed_entropy_markers() {
    let mut bytes = minimal_baseline_jpeg();
    let eoi = bytes.len() - 2;
    bytes.splice(eoi..eoi, [0xff, 0x00, 0x7f]);
    let markers = iter_segments(&bytes)
        .map(|segment| segment.expect("segment parses").marker)
        .collect::<Vec<_>>();

    assert_eq!(markers, vec![0xd8, 0xdb, 0xc0, 0xc4, 0xc4, 0xda, 0xd9]);
}

#[test]
fn public_sof_and_dri_helpers_report_marker_facts() {
    for marker in [
        0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf,
    ] {
        assert!(is_sof_marker(marker), "FF{marker:02X}");
    }
    for marker in [0xc4, 0xd8, 0xd9, 0xda, 0xdb, 0xdd, 0xee] {
        assert!(!is_sof_marker(marker), "FF{marker:02X}");
    }

    let bytes = minimal_baseline_jpeg();
    let sof = parse_sof_info(0xc0, segment_payload(&bytes, 0xc0)).expect("SOF parses");
    assert_eq!(sof.sof_kind, SofKind::Baseline8);
    assert_eq!(sof.dimensions, (16, 16));
    assert_eq!(sof.sampling.components(), &[(2, 2), (1, 1), (1, 1)]);
    assert_eq!(sof.component_ids, vec![1, 2, 3]);
    assert_eq!(sof.quant_table_ids, vec![0, 0, 0]);

    assert_eq!(parse_dri(&[0x00, 0x00]).expect("zero DRI"), None);
    assert_eq!(parse_dri(&[0x00, 0x08]).expect("nonzero DRI"), Some(8));
}

#[test]
fn public_scan_ranges_and_sof_rewrite_helpers_use_absolute_offsets() {
    let bytes = minimal_baseline_jpeg();
    let ranges = find_scan_ranges(&bytes).expect("scan ranges");
    let sos = bytes
        .windows(2)
        .position(|window| window == [0xff, 0xda])
        .expect("SOS");
    assert_eq!(ranges.sos_marker_offset, sos);
    assert_eq!(ranges.sos_payload_range, sos + 4..sos + 14);
    assert_eq!(ranges.entropy_range, sos + 14..bytes.len() - 2);
    assert_eq!(ranges.eoi_marker_offset, Some(bytes.len() - 2));

    let rewritten = rewrite_sof_dimensions(&bytes, (32, 24)).expect("rewrite");
    let sof = parse_sof_info(0xc0, segment_payload(&rewritten, 0xc0)).expect("SOF parses");
    assert_eq!(sof.dimensions, (32, 24));
    assert_eq!(rewritten.len(), bytes.len());
}

#[test]
fn public_scan_ranges_accepts_multiscan_progressive_entropy_boundaries() {
    let bytes = progressive_8x8_jpeg();
    let ranges = find_scan_ranges(&bytes).expect("progressive scan ranges");

    assert_eq!(ranges.sos_marker_offset, 223);
    assert_eq!(ranges.entropy_range, 237..241);
    assert_eq!(ranges.eoi_marker_offset, None);
}

#[test]
fn complete_tiff_jpeg_tile_preparation_returns_borrowed_bytes() {
    let bytes = minimal_baseline_jpeg();
    let prepared = prepare_tiff_jpeg_tile(&bytes, None, prepare_options()).expect("prepared");

    match prepared {
        PreparedJpeg::Borrowed(slice) => assert!(std::ptr::eq(slice.as_ptr(), bytes.as_ptr())),
        PreparedJpeg::Owned(_) => panic!("complete JPEG tile should stay borrowed"),
    }
}

#[test]
fn prepared_jpeg_try_clone_borrows_or_copies_without_changing_bytes() {
    let bytes = [0xff, 0xd8, 0xff, 0xd9];
    let borrowed = PreparedJpeg::Borrowed(&bytes);
    let borrowed_clone = borrowed.try_clone().expect("clone borrowed JPEG");
    let PreparedJpeg::Borrowed(borrowed_bytes) = borrowed_clone else {
        panic!("borrowed JPEG must stay borrowed");
    };
    assert!(std::ptr::eq(borrowed_bytes.as_ptr(), bytes.as_ptr()));

    let owned = PreparedJpeg::Owned(bytes.to_vec());
    let owned_clone = owned.try_clone().expect("clone owned JPEG");
    assert_eq!(owned_clone.as_bytes(), bytes);
    let PreparedJpeg::Owned(owned_bytes) = owned_clone else {
        panic!("owned JPEG must stay owned");
    };
    assert_ne!(owned_bytes.as_ptr(), owned.as_bytes().as_ptr());
}

#[test]
fn prepared_tiff_jpeg_bytes_decode_complete_tile() {
    let bytes = minimal_baseline_jpeg();
    let prepared = prepare_tiff_jpeg_tile(&bytes, None, prepare_options()).expect("prepared");
    let info = Decoder::inspect(prepared.as_bytes()).expect("inspect prepared");

    assert_eq!(info.dimensions, (16, 16));
}

#[test]
fn prepared_tiff_jpeg_bytes_accept_multiscan_progressive_complete_tile() {
    let bytes = progressive_8x8_jpeg();
    let prepared = prepare_tiff_jpeg_tile(&bytes, None, prepare_options()).expect("prepared");
    let info = Decoder::inspect(prepared.as_bytes()).expect("progressive inspect");

    assert_eq!(info.sof_kind, SofKind::Progressive8);
    assert_eq!(info.scan_count, 10);
    assert!(matches!(prepared, PreparedJpeg::Borrowed(_)));
}

#[test]
fn zero_sof_tiff_jpeg_dimensions_without_expected_dimensions_are_rejected() {
    let err = prepare_tiff_jpeg_tile(&zero_sof_jpeg(), None, prepare_options()).unwrap_err();

    assert!(matches!(
        err,
        JpegError::ZeroDimension {
            width: 0,
            height: 0
        } | JpegError::ExpectedDimensionsRequired { .. }
    ));
}

#[test]
fn tiff_jpeg_preparation_rejects_scan_without_sof() {
    let tile = [
        0xff, 0xd8, 0xff, 0xda, 0x00, 0x08, 1, 1, 0, 0, 63, 0, 0, 0xff, 0xd9,
    ];
    let err = prepare_tiff_jpeg_tile(&tile, None, prepare_options()).unwrap_err();

    assert!(matches!(
        err,
        JpegError::MissingMarker { .. } | JpegError::InvalidJpegAssembly { .. }
    ));
}

#[test]
fn abbreviated_tiff_jpeg_tile_with_jpeg_tables_assembles_decode_ready_stream() {
    let full = minimal_baseline_jpeg();
    let (tables, tile) = split_tables_and_scan(&full);
    let prepared =
        prepare_tiff_jpeg_tile(&tile, Some(&tables), prepare_options()).expect("prepared");

    assert!(matches!(prepared, PreparedJpeg::Owned(_)));
    let info = Decoder::inspect(prepared.as_bytes()).expect("assembled inspect");
    assert_eq!(info.dimensions, (16, 16));
    assert!(prepared.as_bytes().starts_with(&[0xff, 0xd8]));
    assert!(prepared.as_bytes().ends_with(&[0xff, 0xd9]));
    assert_eq!(prepared.as_bytes(), full.as_slice());
}

#[test]
fn abbreviated_tiff_jpeg_with_soi_and_eoi_imports_supplied_coding_tables() {
    let full = minimal_baseline_jpeg();
    let tables = jpeg_tables_only(&full);
    let tile = without_coding_tables(&full);
    assert!(tile.starts_with(&[0xff, 0xd8]));
    assert!(tile.ends_with(&[0xff, 0xd9]));
    assert!(matches!(
        Decoder::new(&tile),
        Err(JpegError::MissingQuantTable { .. } | JpegError::MissingHuffmanTable { .. })
    ));

    let prepared = prepare_tiff_jpeg_tile(&tile, Some(&tables), prepare_options())
        .expect("supplied TIFF JPEGTables should complete the abbreviated stream");
    let decoder = Decoder::new(prepared.as_bytes()).expect("prepared stream should decode");

    assert!(matches!(prepared, PreparedJpeg::Owned(_)));
    assert_eq!(decoder.info().dimensions, (16, 16));
}

#[test]
fn complete_tiff_jpeg_missing_only_eoi_stays_borrowed_and_decodable() {
    let mut bytes = minimal_baseline_jpeg();
    bytes.truncate(bytes.len() - 2);
    let prepared = prepare_tiff_jpeg_tile(&bytes, None, prepare_options())
        .expect("missing EOI remains a decodable complete stream");

    let PreparedJpeg::Borrowed(prepared_bytes) = prepared else {
        panic!("missing EOI should not force TIFF table assembly");
    };
    assert!(std::ptr::eq(prepared_bytes.as_ptr(), bytes.as_ptr()));
    Decoder::new(prepared_bytes).expect("decoder accepts otherwise complete missing-EOI JPEG");
}

#[test]
fn tiff_jpeg_tables_do_not_override_tile_restart_or_arithmetic_state() {
    let full = minimal_baseline_jpeg();
    let mut tables = jpeg_tables_only(&full);
    tables.splice(
        2..2,
        [
            0xff, 0xdd, 0x00, 0x04, 0x00, 0x01, // DRI from table stream
            0xff, 0xcc, 0x00, 0x04, 0x00, 0x00, // DAC from table stream
        ],
    );
    let tile = without_coding_tables(&full);

    let prepared = prepare_tiff_jpeg_tile(&tile, Some(&tables), prepare_options())
        .expect("non-coding table-stream state should be ignored");
    let markers = iter_segments(prepared.as_bytes())
        .map(|segment| segment.expect("prepared marker parses").marker)
        .collect::<Vec<_>>();
    let decoder = Decoder::new(prepared.as_bytes()).expect("prepared stream should decode");

    assert!(
        !markers.contains(&0xdd),
        "JPEGTables DRI must not leak into tile state"
    );
    assert!(
        !markers.contains(&0xcc),
        "JPEGTables DAC must not leak into tile state"
    );
    assert_eq!(decoder.info().restart_interval, None);
}

#[test]
fn abbreviated_tiff_jpeg_rejects_supplied_tables_without_required_coding_tables() {
    let full = minimal_baseline_jpeg();
    let tile = without_coding_tables(&full);
    let tables = [
        0xff, 0xd8, // SOI
        0xff, 0xdd, 0x00, 0x04, 0x00, 0x01, // ignored DRI
        0xff, 0xd9, // EOI
    ];

    let error = prepare_tiff_jpeg_tile(&tile, Some(&tables), prepare_options())
        .expect_err("non-coding JPEGTables cannot complete an abbreviated JPEG");

    assert!(matches!(
        error,
        JpegError::InvalidJpegAssembly {
            reason: "supplied JPEGTables does not define every coding table required by the tile",
            ..
        }
    ));
}

#[test]
fn jpeg_tables_soi_and_eoi_are_normalized_to_one_interchange_stream() {
    let full = minimal_baseline_jpeg();
    let (tables, tile) = split_tables_and_scan(&full);
    let prepared =
        prepare_tiff_jpeg_tile(&tile, Some(&tables), prepare_options()).expect("prepared");
    let soi_count = prepared
        .as_bytes()
        .windows(2)
        .filter(|window| *window == [0xff, 0xd8])
        .count();
    let eoi_count = prepared
        .as_bytes()
        .windows(2)
        .filter(|window| *window == [0xff, 0xd9])
        .count();

    assert_eq!(soi_count, 1);
    assert_eq!(eoi_count, 1);
}

#[test]
fn identical_duplicate_jpeg_tables_are_deduplicated_under_allow_identical() {
    let full = minimal_baseline_jpeg();
    let (mut tables, tile) = split_tables_and_scan(&full);
    let dqt = tables
        .windows(2)
        .position(|window| window == [0xff, 0xdb])
        .expect("DQT");
    let dqt_len = u16::from_be_bytes([tables[dqt + 2], tables[dqt + 3]]) as usize + 2;
    let duplicate = tables[dqt..dqt + dqt_len].to_vec();
    tables.splice(dqt..dqt, duplicate);
    let mut opts = prepare_options();
    opts.duplicate_table_policy = DuplicateTablePolicy::AllowIdentical;

    let prepared = prepare_tiff_jpeg_tile(&tile, Some(&tables), opts).expect("prepared");
    let dqt_count = prepared
        .as_bytes()
        .windows(2)
        .filter(|window| *window == [0xff, 0xdb])
        .count();

    assert_eq!(dqt_count, 1);
}

#[test]
fn reject_conflicting_preserves_identical_table_redefinitions() {
    let full = minimal_baseline_jpeg();
    let (mut tables, tile) = split_tables_and_scan(&full);
    let dqt = tables
        .windows(2)
        .position(|window| window == [0xff, 0xdb])
        .expect("DQT");
    let dqt_len = u16::from_be_bytes([tables[dqt + 2], tables[dqt + 3]]) as usize + 2;
    let duplicate = tables[dqt..dqt + dqt_len].to_vec();
    tables.splice(dqt..dqt, duplicate);

    let prepared = prepare_tiff_jpeg_tile(&tile, Some(&tables), prepare_options())
        .expect("identical definitions are non-conflicting");
    let dqt_count = prepared
        .as_bytes()
        .windows(2)
        .filter(|window| *window == [0xff, 0xdb])
        .count();

    assert_eq!(dqt_count, 2);
}

#[test]
fn conflicting_duplicate_jpeg_tables_are_rejected() {
    let full = minimal_baseline_jpeg();
    let (tables, tile) = split_tables_and_scan(&full);
    let mut conflicting = mutate_first_dqt_value(&tables);
    let dqt = tables
        .windows(2)
        .position(|window| window == [0xff, 0xdb])
        .expect("DQT");
    let dqt_len = u16::from_be_bytes([tables[dqt + 2], tables[dqt + 3]]) as usize + 2;
    conflicting.splice(2..2, tables[dqt..dqt + dqt_len].iter().copied());

    let err = prepare_tiff_jpeg_tile(&tile, Some(&conflicting), prepare_options()).unwrap_err();
    assert!(matches!(err, JpegError::ConflictingDuplicateTable { .. }));
}

#[test]
fn zero_sof_dimensions_are_repaired_with_expected_dimensions() {
    let bytes = zero_sof_jpeg();
    let mut opts = prepare_options();
    opts.expected_dimensions = Some((16, 16));
    opts.repair_zero_sof_dimensions = true;
    let tables = jpeg_tables_only(&bytes);
    let abbreviated = without_coding_tables(&bytes);
    for (tile, shared) in [
        (bytes.as_slice(), None),
        (abbreviated.as_slice(), Some(tables.as_slice())),
    ] {
        let prepared = prepare_tiff_jpeg_tile(tile, shared, opts).expect("prepared");
        let info = Decoder::inspect(prepared.as_bytes()).expect("inspect repaired");
        assert_eq!(info.dimensions, (16, 16));
        assert!(matches!(prepared, PreparedJpeg::Owned(_)));
    }
}

#[test]
fn nonzero_sof_dimensions_conflicting_with_expected_dimensions_are_rejected() {
    let bytes = minimal_baseline_jpeg();
    let mut opts = prepare_options();
    opts.expected_dimensions = Some((32, 16));

    let err = prepare_tiff_jpeg_tile(&bytes, None, opts).unwrap_err();
    assert!(matches!(
        err,
        JpegError::ConflictingExpectedDimensions { .. }
    ));
}

#[test]
fn dri_survives_preparation_and_restart_validation_accepts_ordered_rst_markers() {
    let bytes = restart_jpeg();
    let mut opts = prepare_options();
    opts.validate_restart_markers = true;
    let prepared = prepare_tiff_jpeg_tile(&bytes, None, opts).expect("prepared");
    let info = Decoder::inspect(prepared.as_bytes()).expect("inspect");

    assert_eq!(info.restart_interval, Some(1));
}

#[test]
fn restart_validation_rejects_out_of_order_rst_marker() {
    let mut bytes = restart_jpeg();
    let rst = bytes
        .windows(2)
        .position(|window| window == [0xff, 0xd0])
        .expect("RST0");
    bytes[rst + 1] = 0xd3;
    let mut opts = prepare_options();
    opts.validate_restart_markers = true;

    let err = prepare_tiff_jpeg_tile(&bytes, None, opts).unwrap_err();
    assert!(matches!(err, JpegError::RestartMismatch { .. }));
}

#[test]
fn inspect_returns_info_for_valid_baseline_jpeg() {
    let info = Decoder::inspect(&minimal_baseline_jpeg()).unwrap();
    assert_eq!(info.dimensions, (16, 16));
    assert_eq!(info.sof_kind, SofKind::Baseline8);
    assert_eq!(info.color_space, ColorSpace::YCbCr);
    assert_eq!(info.bit_depth, 8);
    assert!(info.restart_interval.is_none());
    assert_eq!(
        info.mcu_geometry,
        McuGeometry {
            width: 16,
            height: 16,
            columns: 1,
            rows: 1,
            count: 1,
        }
    );
    assert_eq!(info.scan_count, 1, "single SOS → scan_count must be 1");
}

#[test]
fn decode_options_color_transform_setter_round_trips() {
    let mut options = DecodeOptions::default();
    options.set_color_transform(ColorTransform::ForceRgb);
    assert!(matches!(
        options.color_transform(),
        ColorTransform::ForceRgb
    ));
}

#[test]
fn jpeg_view_parse_with_options_forces_three_component_color_space() {
    let bytes = minimal_baseline_jpeg();
    let auto = Decoder::inspect(&bytes).unwrap();
    assert_eq!(auto.color_space, ColorSpace::YCbCr);

    let force_rgb = JpegView::parse_with_options(
        &bytes,
        DecodeOptions::default().with_color_transform(ColorTransform::ForceRgb),
    )
    .unwrap();
    assert_eq!(force_rgb.info().color_space, ColorSpace::Rgb);

    let force_ycbcr = JpegView::parse_with_options(
        &bytes,
        DecodeOptions::default().with_color_transform(ColorTransform::ForceYCbCr),
    )
    .unwrap();
    assert_eq!(force_ycbcr.info().color_space, ColorSpace::YCbCr);
}

#[test]
fn inspect_returns_typed_error_for_empty_input() {
    let err = Decoder::inspect(&[]).unwrap_err();
    assert!(matches!(err, JpegError::Truncated { .. }));
}

#[test]
fn inspect_returns_typed_error_for_missing_sof() {
    // SOI + EOI, nothing between
    let bytes = &[0xFF, 0xD8, 0xFF, 0xD9];
    let err = Decoder::inspect(bytes).unwrap_err();
    assert!(matches!(err, JpegError::MissingMarker { .. }));
}

#[test]
fn inspect_returns_typed_error_for_future_sof_classes() {
    for (marker, expected_reason) in [
        (0xc9, UnsupportedReason::ArithmeticCoding),
        (0xc5, UnsupportedReason::DifferentialBaseline),
        (0xc6, UnsupportedReason::Hierarchical),
        (0xcd, UnsupportedReason::ArithmeticAndHierarchical),
    ] {
        let bytes = minimal_jpeg_with_sof_marker(marker);
        let err = Decoder::inspect(&bytes).unwrap_err();
        assert!(matches!(
            err,
            JpegError::UnsupportedSof { marker: got_marker, reason }
                if got_marker == marker && reason == expected_reason
        ));
        assert!(err.is_unsupported());
    }
}

#[test]
fn inspect_is_api_misuse_predicate_negative_for_all_parse_errors() {
    // Parse errors are never API misuse.
    let err = Decoder::inspect(&[]).unwrap_err();
    assert!(!err.is_api_misuse());
}

#[test]
fn inspect_reports_all_progressive_scans() {
    let info = Decoder::inspect(&progressive_8x8_jpeg()).unwrap();
    assert_eq!(info.sof_kind, SofKind::Progressive8);
    assert_eq!(info.scan_count, 10);
}

#[test]
fn inspect_and_decoder_info_agree_for_progressive_fixtures() {
    for (label, bytes) in [
        ("8-bit RGB", progressive_8x8_jpeg()),
        ("12-bit grayscale", progressive_12bit_grayscale_8x8_jpeg()),
        ("12-bit APP14 RGB", progressive_12bit_rgb_8x8_jpeg()),
    ] {
        let inspected = Decoder::inspect(&bytes)
            .unwrap_or_else(|err| panic!("{label} inspect should succeed: {err}"));
        let decoder = Decoder::new(&bytes)
            .unwrap_or_else(|err| panic!("{label} decoder construction should succeed: {err}"));

        assert_eq!(decoder.info(), &inspected, "{label}");
    }
}

/// `bytes` with one more `0xFF` fill byte (T.81 B.1.1.2) before every marker
/// that ends a scan's entropy-coded data, restart markers aside.
fn with_fill_before_post_scan_markers(bytes: &[u8]) -> Vec<u8> {
    let mut out = bytes[..2].to_vec();
    let mut at = 2;
    while at < bytes.len() {
        while bytes[at + 1] == 0xff {
            out.push(0xff);
            at += 1;
        }
        let marker = bytes[at + 1];
        if marker == 0xd9 {
            out.extend_from_slice(&bytes[at..]);
            break;
        }
        let end = at + 2 + usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
        out.extend_from_slice(&bytes[at..end]);
        at = end;
        if marker == 0xda {
            let mut next = at;
            while bytes[next] != 0xff || matches!(bytes[next + 1], 0x00 | 0xd0..=0xd7) {
                next += 1;
            }
            out.extend_from_slice(&bytes[at..next]);
            out.push(0xff);
            at = next;
        }
    }
    out
}

/// One or more `0xFF` fill bytes may precede any marker (T.81 B.1.1.2). The
/// inspection scan count used to read a post-scan segment's length from its
/// first fill byte, so a fill byte there cut `scan_count` short while the
/// full header parse counted every scan.
#[test]
fn inspect_counts_every_scan_with_fill_bytes_before_post_scan_markers() {
    let bytes = with_fill_before_post_scan_markers(&progressive_8x8_jpeg());
    assert!(bytes.len() > progressive_8x8_jpeg().len() + 8);

    let inspected = Decoder::inspect(&bytes).expect("inspect");
    let parsed = JpegView::parse(&bytes).expect("full header parse");
    assert_eq!(inspected.scan_count, 10);
    assert_eq!(&inspected, parsed.info());
    assert_eq!(&inspected, Decoder::new(&bytes).expect("decoder").info());
}

/// Offsets of every SOS marker, found by walking the header segments and
/// skipping each scan's entropy-coded data.
fn sos_offsets(bytes: &[u8]) -> Vec<usize> {
    scan_bounds(bytes).into_iter().map(|(sos, _)| sos).collect()
}

/// `bytes` with `segment` inserted straight after the `scan`th scan's
/// entropy-coded data.
fn after_scan_data(bytes: &[u8], scan: usize, segment: &[u8]) -> Vec<u8> {
    let at = scan_bounds(bytes)[scan].1;
    let mut out = bytes.to_vec();
    out.splice(at..at, segment.iter().copied());
    out
}

/// For every scan, the offset of its SOS marker and where its entropy-coded
/// data ends.
fn scan_bounds(bytes: &[u8]) -> Vec<(usize, usize)> {
    let mut offsets = Vec::new();
    let mut at = 2;
    while at + 1 < bytes.len() && bytes[at + 1] != 0xd9 {
        if bytes[at + 1] == 0xff {
            at += 1;
            continue;
        }
        let end = at + 2 + usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
        if bytes[at + 1] != 0xda {
            at = end;
            continue;
        }
        let sos = at;
        at = end;
        while at + 1 < bytes.len()
            && (bytes[at] != 0xff || matches!(bytes[at + 1], 0x00 | 0xd0..=0xd7 | 0xff))
        {
            at += 1;
        }
        offsets.push((sos, at));
    }
    offsets
}

/// `bytes` with `segment` inserted before the `scan`th SOS marker.
fn before_scan(bytes: &[u8], scan: usize, segment: &[u8]) -> Vec<u8> {
    let at = sos_offsets(bytes)[scan];
    let mut out = bytes.to_vec();
    out.splice(at..at, segment.iter().copied());
    out
}

fn dri(interval: u16) -> Vec<u8> {
    let mut segment = vec![0xff, 0xdd, 0x00, 0x04];
    segment.extend_from_slice(&interval.to_be_bytes());
    segment
}

/// `Decoder::inspect` and the full header parse (`JpegView::parse`, which
/// `Decoder::new` runs) agree as far as inspect reads: they run the same code
/// through the first scan header, so an error there is the same error, and
/// where both succeed they report the same `Info`. Only the full parse reads
/// on, so only it can fail after that. Returns the full parse's result.
fn inspect_and_parse(name: &str, bytes: &[u8]) -> Result<j2k_jpeg::Info, JpegError> {
    let inspected = Decoder::inspect(bytes);
    let parsed = JpegView::parse(bytes).map(|view| view.info().clone());
    match (&inspected, &parsed) {
        (Ok(inspected), Ok(parsed)) => assert_eq!(inspected, parsed, "{name}"),
        (Ok(_), Err(_)) => {}
        (Err(_), _) => assert_eq!(&inspected, &parsed, "{name}"),
    }
    parsed
}

/// The error the full header parse finds after the first scan header,
/// where inspection, which stops there, succeeds.
fn error_after_the_first_scan_header(name: &str, bytes: &[u8]) -> JpegError {
    Decoder::inspect(bytes).unwrap_or_else(|error| panic!("{name}: inspect: {error}"));
    inspect_and_parse(name, bytes).expect_err(name)
}

/// The error both `Decoder::inspect` and the full header parse find up to
/// and including the first scan header: the same error from both.
fn error_up_to_the_first_scan_header(name: &str, bytes: &[u8]) -> JpegError {
    let inspected = Decoder::inspect(bytes).expect_err(name);
    let parsed = JpegView::parse(bytes).expect_err(name);
    assert_eq!(inspected, parsed, "{name}");
    inspected
}

/// The end of the first scan header: what `Decoder::inspect` needs.
fn first_scan_header_end(bytes: &[u8]) -> usize {
    let sos = sos_offsets(bytes)[0];
    sos + 2 + usize::from(u16::from_be_bytes([bytes[sos + 2], bytes[sos + 3]]))
}

/// Fixtures of every frame kind, intact.
fn frame_kind_cases() -> Vec<(&'static str, Vec<u8>)> {
    let mut cases = vec![
        ("minimal baseline", minimal_baseline_jpeg()),
        ("progressive", progressive_8x8_jpeg()),
        ("12-bit progressive", progressive_12bit_grayscale_8x8_jpeg()),
        ("12-bit progressive rgb", progressive_12bit_rgb_8x8_jpeg()),
        ("restart", restart_coded_grayscale_jpeg(24, 8)),
        (
            "lossless",
            fixtures::lossless_restart_predictor_rgb_3x3_jpeg(1),
        ),
    ];
    cases.extend(
        fixtures::scaled_matrix_cases()
            .into_iter()
            .map(|case| (case.name, case.jpeg.to_vec())),
    );
    cases.extend(
        fixtures::lossless_matrix_cases()
            .into_iter()
            .map(|case| (case.name, case.jpeg.to_vec())),
    );
    cases
}

/// `Decoder::inspect` reads the header walk of `Decoder::new` through the
/// first scan header only, so they report the same `Info` and the same
/// errors up to there. Inspect used to read on: it failed on a later scan,
/// and on prefixes cut inside or after the first scan.
#[test]
fn inspect_and_the_full_header_parse_agree() {
    let progressive = progressive_8x8_jpeg();
    let first_scan = sos_offsets(&progressive)[0];
    assert_eq!(progressive[first_scan + 4], 3, "interleaved DC scan");

    // The restart interval in force for the first scan, whatever later
    // scans use; each scan keeps its own for decoding.
    let changed = before_scan(&before_scan(&progressive, 1, &dri(0)), 0, &dri(4));
    let info = inspect_and_parse("DRI 4 then 0", &changed).expect("DRI 4 then 0");
    assert_eq!(info.restart_interval, Some(4));
    assert_eq!(Decoder::new(&changed).expect("decoder").info(), &info);
    let changed = before_scan(&before_scan(&progressive, 1, &dri(8)), 0, &dri(0));
    let info = inspect_and_parse("DRI 0 then 8", &changed).expect("DRI 0 then 8");
    assert_eq!(info.restart_interval, None);
    assert_eq!(Decoder::new(&changed).expect("decoder").info(), &info);

    // A sequential frame whose first scan codes every component has one
    // scan, so inspect reads no further. The full parse counts a second
    // full scan, and the decoder rejects the file.
    let mut two_scans = minimal_baseline_jpeg();
    let eoi = two_scans.len() - 2;
    let sos = sos_offsets(&two_scans)[0];
    let second = two_scans[sos..eoi].to_vec();
    two_scans.splice(eoi..eoi, second);
    let inspected = Decoder::inspect(&two_scans).expect("inspect two scans");
    assert_eq!(inspected.scan_count, 1);
    let parsed = JpegView::parse(&two_scans).expect("parse two scans");
    assert_eq!(parsed.info().scan_count, 2);
    assert_eq!(
        Info {
            scan_count: 2,
            ..inspected
        },
        *parsed.info()
    );
    assert!(matches!(
        Decoder::new(&two_scans),
        Err(JpegError::InvalidSequentialScanCount { count: 2, .. })
    ));

    // A first progressive scan the decoder rejects, which inspect rejects
    // alike: its parameters, its components, and its place in the scan
    // script.
    let mut full_spectrum_dc = progressive.clone();
    full_spectrum_dc[first_scan + 12] = 63;
    assert!(matches!(
        error_up_to_the_first_scan_header("DC scan with Se=63", &full_spectrum_dc),
        JpegError::InvalidScanParameters { se: 63, .. }
    ));
    let mut named_twice = progressive.clone();
    named_twice[first_scan + 7] = named_twice[first_scan + 5];
    assert!(matches!(
        error_up_to_the_first_scan_header("DC scan naming a component twice", &named_twice),
        JpegError::DuplicateScanComponent { .. }
    ));
    let mut refinement_first = progressive.clone();
    assert_eq!(refinement_first[first_scan + 13], 0x01, "Ah=0, Al=1");
    refinement_first[first_scan + 13] = 0x21;
    assert!(matches!(
        error_up_to_the_first_scan_header("DC refinement first", &refinement_first),
        JpegError::InvalidProgressiveScanState {
            marker: 0xda,
            state: j2k_jpeg::ProgressiveScanStateError::RefinementBeforeInitial { ah: 2, al: 1 },
            ..
        }
    ));
    assert_eq!(
        Decoder::new(&refinement_first).err(),
        Decoder::inspect(&refinement_first).err(),
        "DC refinement first"
    );

    // A later scan or a segment between scans the decoder rejects, which
    // inspect doesn't read.
    let mut bad_later_scan = progressive.clone();
    let third = sos_offsets(&progressive)[2];
    bad_later_scan[third + 5] = 9;
    error_after_the_first_scan_header("unknown component in scan 3", &bad_later_scan);
    let reserved = before_scan(&progressive, 3, &[0xff, 0xc8, 0x00, 0x02]);
    assert!(matches!(
        error_after_the_first_scan_header("JPG marker between scans", &reserved),
        JpegError::InvalidMarker { marker: 0xc8, .. }
    ));

    // Table segments the decoder rejects, which inspect validates alike.
    let bad_table = before_scan(&progressive, 0, &[0xff, 0xc4, 0x00, 0x05, 0x24, 0, 0]);
    assert!(matches!(
        error_up_to_the_first_scan_header("short DHT", &bad_table),
        JpegError::Truncated { expected: 14, .. }
    ));
    let bad_class = before_scan(&progressive, 0, &table_segment(0xc4, &[0x24; 17]));
    assert!(matches!(
        error_up_to_the_first_scan_header("DHT of class 2", &bad_class),
        JpegError::InvalidSegmentLength { marker: 0xc4, .. }
    ));
    let zero_quantizer = before_scan(&progressive, 0, &table_segment(0xdb, &[0; 65]));
    assert!(matches!(
        error_up_to_the_first_scan_header("zero quantizer", &zero_quantizer),
        JpegError::InvalidQuantizationValue { .. }
    ));

    for (name, bytes) in frame_kind_cases() {
        let parsed =
            inspect_and_parse(name, &bytes).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(Decoder::inspect(&bytes), Ok(parsed), "{name}: intact");
    }
}

/// `Decoder::inspect` needs only the bytes through the first scan header.
/// Cut anywhere after it, a file reports the `Info` of the whole file, but
/// for the scan count of a progressive or split frame: the SOS markers the
/// prefix holds. Cut before it, inspect fails as the full parse does. It
/// used to read every scan, and failed on most such prefixes.
#[test]
fn inspect_reads_any_prefix_holding_the_first_scan_header() {
    for (name, bytes) in frame_kind_cases() {
        let whole = Decoder::inspect(&bytes).unwrap_or_else(|error| panic!("{name}: {error}"));
        let header_end = first_scan_header_end(&bytes);
        let sos = sos_offsets(&bytes);
        let first_sos = sos[0];
        let counted = matches!(
            whole.sof_kind,
            SofKind::Progressive8 | SofKind::Progressive12
        ) || usize::from(bytes[first_sos + 4]) < whole.sampling.components().len();
        // Every cut of a small file; a sample of a larger one, with every
        // cut around its scan headers.
        let stride = bytes.len() / 1024 + 1;
        let near_a_scan_header = |cut: usize| {
            sos.iter()
                .any(|&sos| (sos.saturating_sub(1)..=sos + 4).contains(&cut))
                || cut.abs_diff(header_end) <= 1
        };
        let mut counts_seen = Vec::new();
        for cut in (2..bytes.len()).filter(|&cut| cut % stride == 0 || near_a_scan_header(cut)) {
            let prefix = &bytes[..cut];
            let name = format!("{name} cut at {cut}");
            let inspected = Decoder::inspect(prefix);
            // The full parse reads every scan: compare it at some cuts.
            if cut % (bytes.len() / 97 + 1) == 0 {
                inspect_and_parse(&name, prefix).ok();
            }
            if cut < header_end {
                assert!(inspected.is_err(), "{name}: {inspected:?}");
                continue;
            }
            let scan_count = if counted {
                u16::try_from(sos.iter().filter(|&&sos| sos + 2 <= cut).count())
                    .expect("scan count")
            } else {
                1
            };
            assert_eq!(
                inspected,
                Ok(Info {
                    scan_count,
                    ..whole.clone()
                }),
                "{name}"
            );
            if counts_seen.last() != Some(&scan_count) {
                counts_seen.push(scan_count);
            }
        }
        if counted {
            assert_eq!(
                counts_seen,
                (1..=whole.scan_count).collect::<Vec<_>>(),
                "{name}: every later scan is counted as the prefix reaches it"
            );
        }
    }
}

/// Decode the whole image as `fmt` under the strict or lenient policy.
fn decode_full(
    bytes: &[u8],
    strict: bool,
    fmt: j2k_jpeg::PixelFormat,
) -> Result<(Vec<u8>, j2k_jpeg::DecodeOutcome), JpegError> {
    let options = DecodeOptions::default().with_strict(strict);
    Decoder::from_view(JpegView::parse_with_options(bytes, options)?)?
        .decode_request(j2k_jpeg::DecodeRequest::full(fmt))
}

/// `bytes` with `segment` inserted before its final EOI.
fn before_eoi(bytes: &[u8], segment: &[u8]) -> Vec<u8> {
    let body = bytes.strip_suffix(&[0xff, 0xd9]).expect("ends with EOI");
    [body, segment, &[0xff, 0xd9]].concat()
}

/// Which markers stand alone (T.81 B.1.1.3) and which may appear where is
/// one table that every marker walk reads: the header walk, the walk between
/// scans, the public segment iterator, and TIFF tile preparation. They used
/// to disagree on a second SOI.
#[test]
fn every_marker_walk_classifies_markers_alike() {
    use j2k_jpeg::MarkerKind;
    let baseline = minimal_baseline_jpeg();
    let progressive = progressive_8x8_jpeg();
    let prepare =
        |bytes: &[u8]| prepare_tiff_jpeg_tile(bytes, None, JpegTilePrepareOptions::default()).err();

    // A second SOI is a duplicate wherever it appears.
    let is_duplicate_soi = |error: Option<JpegError>| {
        matches!(
            error,
            Some(JpegError::DuplicateMarker {
                marker: MarkerKind::Soi,
                ..
            })
        )
    };
    let mut doubled = baseline.clone();
    doubled.splice(2..2, [0xff, 0xd8]);
    assert!(is_duplicate_soi(Some(error_up_to_the_first_scan_header(
        "doubled SOI",
        &doubled
    ))));
    assert!(is_duplicate_soi(
        iter_segments(&doubled).find_map(Result::err)
    ));
    assert!(is_duplicate_soi(prepare(&doubled)));
    let soi_between = before_scan(&progressive, 2, &[0xff, 0xd8]);
    assert!(is_duplicate_soi(Some(error_after_the_first_scan_header(
        "SOI between scans",
        &soi_between
    ))));

    // Markers with no place in the header, and those with none between
    // scans either.
    for (name, segment, between) in [
        ("RST0", &[0xff, 0xd0][..], false),
        ("DNL", &[0xff, 0xdc, 0x00, 0x04, 0x00, 0x08], false),
        ("DAC", &[0xff, 0xcc, 0x00, 0x04, 0x00, 0x00], true),
        ("JPG", &[0xff, 0xc8, 0x00, 0x02], true),
        ("reserved", &[0xff, 0x02, 0x00, 0x02], true),
    ] {
        let invalid = |error: Option<JpegError>| matches!(error, Some(JpegError::InvalidMarker { marker, .. }) if marker == segment[1]);
        let mut header = baseline.clone();
        header.splice(2..2, segment.iter().copied());
        let error = Some(error_up_to_the_first_scan_header(name, &header));
        assert!(invalid(error.clone()), "{name} in the header: {error:?}");
        let error = prepare(&header);
        assert!(invalid(error.clone()), "{name} in a tile header: {error:?}");
        if between {
            let bytes = before_scan(&progressive, 2, segment);
            let error = Some(error_after_the_first_scan_header(name, &bytes));
            assert!(invalid(error.clone()), "{name} between scans: {error:?}");
        }
    }
}

/// An 8-bit sequential frame that codes its components in separate scans.
fn split_sequential_jpeg() -> Vec<u8> {
    fixtures::scaled_matrix_cases()
        .into_iter()
        .find(|case| case.coding == "multiscan" && case.precision == 8)
        .expect("split sequential case")
        .jpeg
        .to_vec()
}

/// A lossless frame of at most 8 bits that codes its components in
/// separate scans.
fn split_lossless_jpeg() -> Vec<u8> {
    fixtures::lossless_matrix_cases()
        .into_iter()
        .find(|case| case.scans.is_some() && case.precision <= 8)
        .expect("split lossless case")
        .jpeg
        .to_vec()
}

/// TEM, a standalone marker T.81 reserves for arithmetic coding, is skipped
/// wherever the marker table places markers, as libjpeg-turbo skips it: in
/// the header, between scans, and straight after the data of a scan another
/// scan or EOI follows in a progressive or split frame. Inspect, decoding
/// under either policy, the segment iterator, and TIFF tile preparation all
/// read past it. The header walk used to reject it, and the walk between
/// scans briefly did.
///
/// After the last MCU of a sequential or lossless frame, what may stand in
/// place of EOI is judged by the scan-tail rules, which leave TEM there an
/// error, as before.
#[test]
fn tem_is_skipped_wherever_a_marker_may_appear() {
    use j2k_jpeg::PixelFormat;
    let tem = [0xff, 0x01];
    let gray = fixtures::grayscale_8x8_jpeg();
    let progressive = progressive_8x8_jpeg();
    let split = split_sequential_jpeg();
    let split_lossless = split_lossless_jpeg();
    let after_soi = |bytes: &[u8]| [&bytes[..2], &tem, &bytes[2..]].concat();
    let (rgb, gray8) = (PixelFormat::Rgb8, PixelFormat::Gray8);
    for (name, clean, bytes, fmt) in [
        ("header", &gray, after_soi(&gray), gray8),
        ("before the scan", &gray, before_scan(&gray, 0, &tem), gray8),
        (
            "progressive header",
            &progressive,
            after_soi(&progressive),
            rgb,
        ),
        (
            "progressive between",
            &progressive,
            before_scan(&progressive, 2, &tem),
            rgb,
        ),
        (
            "progressive after data",
            &progressive,
            after_scan_data(&progressive, 1, &tem),
            rgb,
        ),
        (
            "progressive end",
            &progressive,
            before_eoi(&progressive, &tem),
            rgb,
        ),
        (
            "split between",
            &split,
            after_scan_data(&split, 0, &tem),
            rgb,
        ),
        ("split end", &split, before_eoi(&split, &tem), rgb),
        (
            "lossless between",
            &split_lossless,
            after_scan_data(&split_lossless, 0, &tem),
            rgb,
        ),
        (
            "lossless before a scan",
            &split_lossless,
            before_scan(&split_lossless, 1, &tem),
            rgb,
        ),
    ] {
        assert_eq!(
            inspect_and_parse(name, &bytes),
            Decoder::inspect(clean),
            "{name}: inspect"
        );
        for strict in [true, false] {
            let expected = decode_full(clean, strict, fmt)
                .unwrap_or_else(|error| panic!("{name} clean: {error}"));
            let decoded = decode_full(&bytes, strict, fmt)
                .unwrap_or_else(|error| panic!("{name} strict={strict}: {error}"));
            assert!(decoded.0 == expected.0, "{name} strict={strict}: pixels");
            assert_eq!(decoded.1, expected.1, "{name} strict={strict}: outcome");
        }
        // The progressive fixture has a stray byte between two segments,
        // which the segment iterator and tile preparation refuse; the
        // others read every TEM.
        if iter_segments(clean).all(|segment| segment.is_ok()) {
            let segments: Result<Vec<_>, _> = iter_segments(&bytes).collect();
            let segments = segments.unwrap_or_else(|error| panic!("{name} segments: {error}"));
            assert!(
                segments.iter().any(|segment| segment.marker == 0x01),
                "{name}: TEM is a standalone segment"
            );
            prepare_tiff_jpeg_tile(&bytes, None, JpegTilePrepareOptions::default())
                .unwrap_or_else(|error| panic!("{name} tile: {error}"));
        }
    }

    // In place of EOI after the last MCU of a one-scan or split lossless
    // frame, TEM stays an unexpected marker.
    for (name, bytes, fmt) in [
        ("one scan end", before_eoi(&gray, &tem), gray8),
        ("lossless end", before_eoi(&split_lossless, &tem), rgb),
    ] {
        for strict in [true, false] {
            let error = decode_full(&bytes, strict, fmt).err();
            assert!(
                matches!(error, Some(JpegError::UnexpectedMarker { found: 0x01, .. })),
                "{name} strict={strict}: {error:?}"
            );
        }
    }
}

/// What follows a TEM between the scans of a multi-scan frame is judged
/// exactly as if the TEM were not there, under both policies, for lossless
/// and DCT frames alike, except a restart marker after it in a DCT frame. A
/// TEM straight after a lossless scan's data used to hide what came after
/// it, so a DNL there decoded strictly without a warning.
#[test]
fn a_tem_between_scans_hides_nothing_after_it() {
    use j2k_jpeg::{PixelFormat, Warning};
    let tem: &[u8] = &[0xff, 0x01];
    let dnl: &[u8] = &[0xff, 0xdc, 0x00, 0x04, 0x00, 0x08];
    let com: &[u8] = &[0xff, 0xfe, 0x00, 0x04, b'h', b'i'];
    let junk: &[u8] = &[0x12];
    let rst0: &[u8] = &[0xff, 0xd0];
    for (name, clean) in [
        ("split lossless", split_lossless_jpeg()),
        ("split sequential", split_sequential_jpeg()),
    ] {
        let fmt = PixelFormat::Rgb8;
        let dnl_alone = after_scan_data(&clean, 0, dnl);
        assert_eq!(
            decode_full(&dnl_alone, true, fmt).err(),
            Some(JpegError::RecoveryRequired {
                warning: Warning::ExtraneousData {
                    bytes: 0,
                    marker: Some(0xdc),
                },
            }),
            "{name}: DNL alone"
        );
        for (label, without, with) in [
            ("TEM", Vec::new(), [tem].concat()),
            ("TEM DNL", [dnl].concat(), [tem, dnl].concat()),
            ("TEM TEM DNL", [dnl].concat(), [tem, tem, dnl].concat()),
            ("TEM COM DNL", [com, dnl].concat(), [tem, com, dnl].concat()),
            ("COM TEM DNL", [com, dnl].concat(), [com, tem, dnl].concat()),
            (
                "junk TEM DNL",
                [junk, dnl].concat(),
                [junk, tem, dnl].concat(),
            ),
            (
                "junk TEM COM",
                [junk, com].concat(),
                [junk, tem, com].concat(),
            ),
            ("TEM RST0", [rst0].concat(), [tem, rst0].concat()),
        ] {
            // The terminal of a DCT scan is the marker its data ends at, the
            // TEM here; a restart marker after it, like one after a table
            // segment, belongs to no scan and is skipped, as at HEAD.
            if name == "split sequential" && label == "TEM RST0" {
                continue;
            }
            let without = after_scan_data(&clean, 0, &without);
            let with = after_scan_data(&clean, 0, &with);
            assert_eq!(
                Decoder::inspect(&with),
                Decoder::inspect(&without),
                "{name} {label}: inspect"
            );
            for strict in [true, false] {
                let label = format!("{name} {label} strict={strict}");
                match (
                    decode_full(&with, strict, fmt),
                    decode_full(&without, strict, fmt),
                ) {
                    (Ok((pixels, outcome)), Ok((expected_pixels, expected))) => {
                        assert!(pixels == expected_pixels, "{label}: pixels");
                        assert_eq!(outcome, expected, "{label}");
                    }
                    (decoded, expected) => assert_eq!(decoded.err(), expected.err(), "{label}"),
                }
            }
        }
    }
}

/// DNL straight after a scan's data (T.81 B.2.5), or after `APPn` and COM
/// segments there, is ignored with a recovery, after the scan of a one-scan
/// frame as after any scan of a progressive or split frame; after a table
/// segment between scans it is invalid. Progressive and split frames used
/// to reject it wherever it appeared.
#[test]
fn dnl_after_any_scan_is_judged_as_after_a_one_scan_frame() {
    use j2k_jpeg::{PixelFormat, Warning};
    let progressive = progressive_8x8_jpeg();
    let dnl = [0xff, 0xdc, 0x00, 0x04, 0x00, 0x08];
    let after_table = before_scan(&progressive, 3, &dnl);
    assert!(
        matches!(
            error_after_the_first_scan_header("DNL after a table", &after_table),
            JpegError::InvalidMarker { marker: 0xdc, .. }
        ),
        "the fixture has a table segment before its fourth scan"
    );
    let com = [0xff, 0xfe, 0x00, 0x04, b'h', b'i'];
    let gray = fixtures::grayscale_8x8_jpeg();
    let split = split_sequential_jpeg();
    let split_lossless = split_lossless_jpeg();
    let (rgb, gray8) = (PixelFormat::Rgb8, PixelFormat::Gray8);
    let com_dnl = [&com[..], &dnl].concat();
    for (name, clean, bytes, fmt) in [
        ("one scan", &gray, before_eoi(&gray, &dnl), gray8),
        (
            "one scan after COM",
            &gray,
            before_eoi(&gray, &com_dnl),
            gray8,
        ),
        (
            "progressive end",
            &progressive,
            before_eoi(&progressive, &dnl),
            rgb,
        ),
        (
            "progressive between",
            &progressive,
            after_scan_data(&progressive, 2, &dnl),
            rgb,
        ),
        (
            "progressive after COM",
            &progressive,
            after_scan_data(&progressive, 2, &com_dnl),
            rgb,
        ),
        ("split end", &split, before_eoi(&split, &dnl), rgb),
        (
            "split between",
            &split,
            after_scan_data(&split, 0, &dnl),
            rgb,
        ),
        (
            "lossless end",
            &split_lossless,
            before_eoi(&split_lossless, &dnl),
            rgb,
        ),
        (
            "lossless between",
            &split_lossless,
            after_scan_data(&split_lossless, 0, &dnl),
            rgb,
        ),
        (
            "lossless after COM",
            &split_lossless,
            after_scan_data(&split_lossless, 1, &com_dnl),
            rgb,
        ),
    ] {
        inspect_and_parse(name, &bytes).unwrap_or_else(|error| panic!("{name}: {error}"));
        let expected = decode_full(clean, true, fmt)
            .unwrap_or_else(|error| panic!("{name} clean: {error}"))
            .0;
        let warning = Warning::ExtraneousData {
            bytes: 0,
            marker: Some(0xdc),
        };
        let (pixels, outcome) =
            decode_full(&bytes, false, fmt).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(pixels == expected, "{name}: pixels");
        assert_eq!(outcome.warnings, core::slice::from_ref(&warning), "{name}");
        assert!(outcome.recovered, "{name}");
        let strict = decode_full(&bytes, true, fmt).err();
        assert_eq!(
            strict,
            Some(JpegError::RecoveryRequired { warning }),
            "{name}: strict"
        );
    }
}

/// One DQT or DHT marker segment holding `payload`.
fn table_segment(marker: u8, payload: &[u8]) -> Vec<u8> {
    let mut segment = vec![0xff, marker];
    let length = u16::try_from(payload.len() + 2).expect("segment length");
    segment.extend_from_slice(&length.to_be_bytes());
    segment.extend_from_slice(payload);
    segment
}

/// DQT and DHT payloads, valid and malformed, for every check made on them.
fn table_payload_cases() -> Vec<(&'static str, u8, Vec<u8>)> {
    let dqt8 = |id: u8, value: u8| {
        let mut definition = vec![id];
        definition.extend(std::iter::repeat_n(value, 64));
        definition
    };
    let dqt16 = |id: u8, value: u16| {
        let mut definition = vec![0x10 | id];
        for _ in 0..64 {
            definition.extend_from_slice(&value.to_be_bytes());
        }
        definition
    };
    let dht = |selector: u8, counts: [u8; 16], values: &[u8]| {
        let mut definition = vec![selector];
        definition.extend_from_slice(&counts);
        definition.extend_from_slice(values);
        definition
    };
    let one_code = {
        let mut counts = [0; 16];
        counts[0] = 1;
        counts
    };
    let mut zero_last_8 = dqt8(1, 9);
    zero_last_8[64] = 0;
    let mut zero_first_16 = dqt16(2, 300);
    zero_first_16[1..3].fill(0);
    let mut zero_in_second = dqt8(0, 1);
    zero_in_second.extend_from_slice(&dqt8(3, 0));
    let mut two_dqt = dqt8(0, 1);
    two_dqt.extend_from_slice(&dqt16(3, 1000));
    let mut second_truncated = dqt8(0, 1);
    second_truncated.extend_from_slice(&dqt8(1, 1)[..40]);
    let mut two_dht = dht(0x01, one_code, &[3]);
    two_dht.extend_from_slice(&dht(0x13, one_code, &[0]));
    vec![
        ("empty DQT", 0xdb, Vec::new()),
        ("8-bit DQT", 0xdb, dqt8(0, 1)),
        ("16-bit DQT", 0xdb, dqt16(1, 0xffff)),
        ("zero high byte", 0xdb, dqt16(1, 0x0001)),
        ("zero low byte", 0xdb, dqt16(1, 0x0100)),
        ("two DQT", 0xdb, two_dqt),
        ("zero last 8-bit quantizer", 0xdb, zero_last_8),
        ("zero first 16-bit quantizer", 0xdb, zero_first_16),
        ("zero in second DQT", 0xdb, zero_in_second),
        ("DQT id 4", 0xdb, dqt8(4, 1)),
        ("DQT precision 2", 0xdb, {
            let mut definition = dqt8(0, 1);
            definition[0] = 0x20;
            definition
        }),
        ("truncated DQT", 0xdb, dqt8(0, 1)[..64].to_vec()),
        ("truncated second DQT", 0xdb, second_truncated),
        ("empty DHT", 0xc4, Vec::new()),
        ("DC DHT", 0xc4, dht(0x00, one_code, &[5])),
        ("two DHT", 0xc4, two_dht),
        ("DHT class 2", 0xc4, dht(0x20, one_code, &[0])),
        ("DHT id 4", 0xc4, dht(0x04, one_code, &[0])),
        ("DHT over 256 values", 0xc4, dht(0x10, [17; 16], &[0; 272])),
        (
            "truncated DHT counts",
            0xc4,
            dht(0x10, one_code, &[])[..10].to_vec(),
        ),
        ("truncated DHT values", 0xc4, dht(0x10, [2; 16], &[0; 31])),
    ]
}

#[test]
fn decoder_and_tile_preparation_parse_tables_alike() {
    let full = minimal_baseline_jpeg();
    // The fixture's quantization table precedes SOF. Leave its Huffman
    // tables in the tile, so only the injected segment and DQT are shared.
    let sof = full
        .windows(2)
        .position(|window| window == [0xff, 0xc0])
        .expect("SOF0");
    let mut abbreviated = vec![0xff, 0xd8];
    abbreviated.extend_from_slice(&full[sof..]);
    for (name, marker, payload) in table_payload_cases() {
        let extra = table_segment(marker, &payload);
        let mut tile = full.clone();
        tile.splice(2..2, extra.iter().copied());
        let mut tables = tile[..sof + extra.len()].to_vec();
        tables.extend_from_slice(&[0xff, 0xd9]);

        let expected = JpegView::parse(&tile).err();
        for (kind, input, shared) in [
            ("complete", tile.as_slice(), None),
            (
                "abbreviated",
                abbreviated.as_slice(),
                Some(tables.as_slice()),
            ),
        ] {
            let result = prepare_tiff_jpeg_tile(input, shared, prepare_options());
            match (&expected, result) {
                (None, Ok(prepared)) => assert_eq!(prepared.as_bytes(), tile, "{name}: {kind}"),
                (Some(error), Err(actual)) => assert_eq!(error, &actual, "{name}: {kind}"),
                (error, result) => panic!("{name}: {kind}: {error:?} vs {result:?}"),
            }
        }
    }
}

/// The public segment helpers and the decoder's header walk read DRI, SOI
/// and the SOF marker class with the same code, and both give the expected
/// answer.
#[test]
fn public_segment_helpers_agree_with_the_decoder_header_walk() {
    // DRI: exactly two bytes, zero meaning no restart markers. `Err` holds
    // the length the error reports.
    type DriCase = (&'static [u8], Result<Option<u16>, u16>);
    let dri_cases: [DriCase; 6] = [
        (&[], Err(2)),
        (&[0], Err(3)),
        (&[0, 0], Ok(None)),
        (&[0, 4], Ok(Some(4))),
        (&[0xff, 0xff], Ok(Some(0xffff))),
        (&[0, 0, 4], Err(5)),
    ];
    for (payload, expected) in dri_cases {
        let mut bytes = minimal_baseline_jpeg();
        let sos = bytes
            .windows(2)
            .position(|window| window == [0xff, 0xda])
            .expect("SOS");
        let length = u16::try_from(payload.len() + 2).expect("length");
        let mut dri = vec![0xff, 0xdd];
        dri.extend_from_slice(&length.to_be_bytes());
        dri.extend_from_slice(payload);
        bytes.splice(sos..sos, dri);
        let error_at = |offset| {
            expected.map_err(|length| JpegError::InvalidSegmentLength {
                offset,
                marker: 0xdd,
                length,
            })
        };
        assert_eq!(parse_dri(payload), error_at(0), "{payload:?} public");
        for (route, decoded) in [
            ("inspect", Decoder::inspect(&bytes)),
            (
                "parse",
                JpegView::parse(&bytes).map(|view| view.info().clone()),
            ),
        ] {
            assert_eq!(
                decoded.map(|info| info.restart_interval),
                error_at(sos),
                "{payload:?} {route}"
            );
        }
    }

    // SOI: the stream must open with FF D8.
    let unexpected = |found| JpegError::UnexpectedMarker {
        offset: 0,
        expected: j2k_jpeg::MarkerKind::Soi,
        found,
    };
    let truncated = |expected| JpegError::Truncated {
        offset: 0,
        expected,
    };
    for (bytes, expected) in [
        (&[][..], truncated(2)),
        (&[0xff], truncated(1)),
        (&[0xff, 0xd9], unexpected(0xd9)),
        (&[0x00, 0xd8], unexpected(0xd8)),
        (&[0xff, 0xff, 0xd8], unexpected(0xff)),
    ] {
        let expected = Some(expected);
        let public = iter_segments(bytes).next().expect("first item").err();
        assert_eq!(public, expected, "{bytes:?} public");
        assert_eq!(Decoder::inspect(bytes).err(), expected, "{bytes:?} inspect");
        assert_eq!(JpegView::parse(bytes).err(), expected, "{bytes:?} parse");
    }

    // SOF class: a two-component frame is rejected by the SOF parser alone.
    for marker in 0xc0..=0xcf {
        let mut bytes = minimal_baseline_jpeg();
        let sof = bytes
            .windows(2)
            .position(|window| window == [0xff, 0xc0])
            .expect("SOF0");
        bytes[sof + 1] = marker;
        bytes[sof + 9] = 2;
        for (route, error) in [
            ("inspect", Decoder::inspect(&bytes).err()),
            ("parse", JpegView::parse(&bytes).err()),
        ] {
            let parsed_as_sof = matches!(
                error,
                Some(
                    JpegError::UnsupportedComponentCount { count: 2 }
                        | JpegError::UnsupportedSof { .. }
                )
            );
            assert_eq!(
                parsed_as_sof,
                is_sof_marker(marker),
                "{marker:#04x} {route}: {error:?}"
            );
        }
    }
}

/// `Info::mcu_geometry` is the grid `restart_interval` counts in, so a
/// planner can combine them: a single-scan stream holds
/// `(count - 1) / restart_interval` restart markers. A lossless (SOF3) MCU
/// is `max_h x max_v` samples, one sample per data unit, where the grid used
/// to be reported in 8x8 blocks as for DCT frames.
#[test]
fn mcu_geometry_is_the_grid_restart_intervals_count() {
    let cases = [
        (
            "baseline 4:2:0",
            fixtures::baseline_420_restart_32x16_jpeg(),
        ),
        ("baseline gray", restart_coded_grayscale_jpeg(24, 8)),
        (
            "extended12 4:2:2",
            fixtures::extended_12bit_ycbcr_422_restart_32x8_jpeg(),
        ),
        (
            "lossless gray",
            fixtures::lossless_restart_predictor_grayscale_3x3_jpeg(1),
        ),
        (
            "lossless rgb",
            fixtures::lossless_restart_predictor_rgb_3x3_jpeg(2),
        ),
        (
            "lossless 4:2:2",
            fixtures::lossless_rgb_8bit_422_restart_4x2_jpeg(1),
        ),
        (
            "lossless 4:2:0",
            fixtures::lossless_ycbcr_8bit_420_restart_4x4_jpeg(1),
        ),
    ];
    for (name, bytes) in cases {
        let info = Decoder::inspect(&bytes).expect("inspect");
        assert_eq!(
            &info,
            Decoder::new(&bytes).expect("decoder").info(),
            "{name}"
        );
        let interval = u32::from(info.restart_interval.expect("restart interval"));
        let markers = bytes[scan_data_offset(&bytes)..]
            .windows(2)
            .filter(|pair| pair[0] == 0xff && (0xd0..=0xd7).contains(&pair[1]))
            .count();
        let geometry = info.mcu_geometry;
        let layout = info.to_core_info().coded_unit_layout.expect("coded units");
        assert_eq!(
            (
                layout.unit_width,
                layout.unit_height,
                layout.units_x,
                layout.units_y
            ),
            (
                geometry.width,
                geometry.height,
                geometry.columns,
                geometry.rows
            ),
            "{name}"
        );
        assert_eq!(
            u32::try_from(markers).expect("count"),
            (geometry.count - 1) / interval,
            "{name}: {geometry:?}"
        );
        let unit = if info.sof_kind == SofKind::Lossless {
            1
        } else {
            8
        };
        assert_eq!(
            (geometry.width, geometry.height),
            (
                u32::from(info.sampling.max_h) * unit,
                u32::from(info.sampling.max_v) * unit
            ),
            "{name}"
        );
        assert_eq!(
            (geometry.columns, geometry.rows),
            (
                info.dimensions.0.div_ceil(geometry.width),
                info.dimensions.1.div_ceil(geometry.height)
            ),
            "{name}"
        );
    }
    let info = Decoder::inspect(&fixtures::lossless_predictor_rgb_3x3_jpeg(1)).expect("inspect");
    assert_eq!(
        info.mcu_geometry,
        McuGeometry {
            width: 1,
            height: 1,
            columns: 3,
            rows: 3,
            count: 9,
        }
    );
}

#[test]
fn inspect_treats_dri_zero_as_no_restart_interval() {
    let info = Decoder::inspect(&minimal_baseline_jpeg_with_restart_interval(0)).unwrap();
    assert!(info.restart_interval.is_none());
}

#[test]
fn inspect_reports_restart_interval_and_mcu_geometry_for_wsi_planning() {
    let info = Decoder::inspect(&fixtures::baseline_420_restart_32x16_jpeg()).unwrap();

    assert_eq!(info.dimensions, (32, 16));
    assert_eq!(info.restart_interval, Some(2));
    assert_eq!(
        info.mcu_geometry,
        McuGeometry {
            width: 16,
            height: 16,
            columns: 2,
            rows: 1,
            count: 2,
        }
    );
}

#[test]
fn jpeg_view_restart_index_reports_original_byte_offsets() {
    let bytes = restart_coded_grayscale_jpeg(24, 8);
    let view = JpegView::parse(&bytes).expect("view");
    let index = view
        .restart_index()
        .expect("restart index")
        .expect("DRI should produce an index");
    let scan_data_offset = scan_data_offset(&bytes);
    let rst_offsets = restart_marker_offsets(&bytes);

    assert_eq!(index.scan_data_offset, scan_data_offset);
    assert_eq!(index.interval_mcus, 1);
    assert_eq!(
        index.segments,
        vec![
            RestartSegment {
                start_mcu: 0,
                entropy_offset: scan_data_offset,
                marker_offset: None,
                marker: None,
            },
            RestartSegment {
                start_mcu: 1,
                entropy_offset: rst_offsets[0] + 2,
                marker_offset: Some(rst_offsets[0]),
                marker: Some(0xd0),
            },
            RestartSegment {
                start_mcu: 2,
                entropy_offset: rst_offsets[1] + 2,
                marker_offset: Some(rst_offsets[1]),
                marker: Some(0xd1),
            },
        ]
    );

    assert_eq!(view.info().restart_interval, Some(1));
}

#[test]
fn restart_index_counts_fill_bytes_when_restart_numbers_wrap() {
    let mut bytes = fixtures::JPEG_BASELINE_444_RESTART_67X45.to_vec();
    // The ninth marker starts the second RST0–RST7 cycle. Insert a fill
    // byte so the marker prefix is the second 0xff in the run.
    let wrap = restart_marker_offsets(&bytes)[8];
    bytes.insert(wrap, 0xff);
    let marker_offset = wrap + 1;
    let index = JpegView::parse(&bytes)
        .and_then(|view| view.restart_index())
        .expect("valid restart sequence")
        .expect("restart interval");
    assert_eq!(
        index.segments[9],
        RestartSegment {
            start_mcu: 9 * 3,
            entropy_offset: marker_offset + 2,
            marker_offset: Some(marker_offset),
            marker: Some(0xd0),
        }
    );

    bytes[marker_offset + 1] = 0xd1;
    assert_eq!(
        JpegView::parse(&bytes).and_then(|view| view.restart_index()),
        Err(JpegError::RestartMismatch {
            offset: marker_offset,
            expected: 0,
            found: 0xd1,
        })
    );
}

#[test]
fn restart_index_is_none_without_dri() {
    let bytes = minimal_baseline_jpeg();
    let view = JpegView::parse(&bytes).expect("view");
    assert_eq!(view.restart_index().expect("restart index"), None);
}

#[test]
fn jpeg_view_exposes_baseline_passthrough_candidate_with_original_bytes() {
    let bytes = minimal_baseline_jpeg();
    let view = JpegView::parse(&bytes).expect("view");
    let candidate = view
        .passthrough_candidate()
        .expect("baseline JPEG passthrough candidate");
    let requirements = PassthroughRequirements::new(
        CompressedTransferSyntax::JpegBaseline8,
        CompressedPayloadKind::JpegInterchange,
    )
    .with_dimensions((16, 16))
    .with_components(3)
    .with_bit_depth(8);

    assert_eq!(view.bytes(), bytes.as_slice());
    assert_eq!(
        candidate.transfer_syntax(),
        CompressedTransferSyntax::JpegBaseline8
    );
    assert_eq!(
        candidate.payload_kind(),
        CompressedPayloadKind::JpegInterchange
    );
    assert_eq!(
        candidate.evaluate(&requirements),
        PassthroughDecision::Copy {
            bytes: bytes.as_slice()
        }
    );
}

#[test]
fn jpeg_progressive_is_offered_as_matching_passthrough_candidate() {
    let bytes = progressive_8x8_jpeg();
    let view = JpegView::parse(&bytes).expect("progressive view");
    let candidate = view
        .passthrough_candidate()
        .expect("progressive JPEG passthrough candidate");
    let requirements = PassthroughRequirements::new(
        CompressedTransferSyntax::JpegProgressive,
        CompressedPayloadKind::JpegInterchange,
    );

    assert_eq!(
        candidate.evaluate(&requirements),
        PassthroughDecision::Copy {
            bytes: bytes.as_slice()
        }
    );
}

#[test]
fn jpeg_lossless_sv1_is_offered_as_matching_passthrough_candidate() {
    let bytes = fixtures::lossless_predictor_rgb_3x3_jpeg(1);
    let view = JpegView::parse(&bytes).expect("lossless view");
    let candidate = view
        .passthrough_candidate()
        .expect("lossless JPEG passthrough candidate");
    let requirements = PassthroughRequirements::new(
        CompressedTransferSyntax::JpegLosslessSv1,
        CompressedPayloadKind::JpegInterchange,
    );

    assert!(candidate.transfer_syntax().is_lossless());
    assert_eq!(
        candidate.evaluate(&requirements),
        PassthroughDecision::Copy {
            bytes: bytes.as_slice()
        }
    );
}

#[test]
fn jpeg_lossless_other_predictors_use_general_lossless_syntax() {
    let bytes = fixtures::lossless_predictor_rgb_3x3_jpeg(2);
    let view = JpegView::parse(&bytes).expect("lossless view");
    assert_eq!(view.lossless_predictor(), Some(2));
    assert_eq!(
        view.passthrough_candidate()
            .expect("lossless JPEG passthrough candidate")
            .transfer_syntax(),
        CompressedTransferSyntax::JpegLossless
    );
}

#[test]
fn malformed_dri_reports_the_marker_offset_before_and_between_scans() {
    let jpeg = progressive_8x8_jpeg();
    let offsets = sos_offsets(&jpeg);
    let invalid = |offset| JpegError::InvalidSegmentLength {
        offset,
        marker: 0xdd,
        length: 3,
    };
    let short = [0xff, 0xdd, 0, 3, 1];
    assert_eq!(parse_dri(&short[4..]), Err(invalid(0)));
    let first = before_scan(&jpeg, 0, &short);
    assert_eq!(
        error_up_to_the_first_scan_header("short DRI", &first),
        invalid(offsets[0])
    );
    let later = before_scan(&jpeg, 1, &short);
    assert_eq!(
        error_after_the_first_scan_header("later short DRI", &later),
        invalid(offsets[1])
    );
}

#[test]
fn inspect_and_decode_report_the_first_restart_interval() {
    let progressive = progressive_8x8_jpeg();
    // The restart interval in force for the first scan, whatever later
    // scans use; each scan keeps its own for decoding.
    let changed = before_scan(&before_scan(&progressive, 1, &dri(0)), 0, &dri(4));
    let info = inspect_and_parse("DRI 4 then 0", &changed).expect("DRI 4 then 0");
    assert_eq!(info.restart_interval, Some(4));
    assert_eq!(Decoder::new(&changed).expect("decoder").info(), &info);
    let changed = before_scan(&before_scan(&progressive, 1, &dri(8)), 0, &dri(0));
    let info = inspect_and_parse("DRI 0 then 8", &changed).expect("DRI 0 then 8");
    assert_eq!(info.restart_interval, None);
    assert_eq!(Decoder::new(&changed).expect("decoder").info(), &info);
}

#[test]
fn inspect_stops_validating_after_the_first_scan_header() {
    let progressive = progressive_8x8_jpeg();
    // A sequential frame whose first scan codes every component has one
    // scan, so inspect reads no further. The full parse counts a second
    // full scan, and the decoder rejects the file.
    let mut two_scans = minimal_baseline_jpeg();
    let eoi = two_scans.len() - 2;
    let sos = sos_offsets(&two_scans)[0];
    let second = two_scans[sos..eoi].to_vec();
    two_scans.splice(eoi..eoi, second);
    let inspected = Decoder::inspect(&two_scans).expect("inspect two scans");
    assert_eq!(inspected.scan_count, 1);
    let parsed = JpegView::parse(&two_scans).expect("parse two scans");
    assert_eq!(parsed.info().scan_count, 2);
    assert_eq!(
        Info {
            scan_count: 2,
            ..inspected
        },
        *parsed.info()
    );
    assert!(matches!(
        Decoder::new(&two_scans),
        Err(JpegError::InvalidSequentialScanCount { count: 2, .. })
    ));

    // A later scan or a segment between scans the decoder rejects, which
    // inspect doesn't read.
    let mut bad_later_scan = progressive.clone();
    let third = sos_offsets(&progressive)[2];
    bad_later_scan[third + 5] = 9;
    error_after_the_first_scan_header("unknown component in scan 3", &bad_later_scan);
    let reserved = before_scan(&progressive, 3, &[0xff, 0xc8, 0x00, 0x02]);
    assert!(matches!(
        error_after_the_first_scan_header("JPG marker between scans", &reserved),
        JpegError::InvalidMarker { marker: 0xc8, .. }
    ));
}

#[test]
fn inspect_rejects_invalid_first_progressive_scans() {
    let progressive = progressive_8x8_jpeg();
    let first_scan = sos_offsets(&progressive)[0];
    assert_eq!(progressive[first_scan + 4], 3, "interleaved DC scan");
    let mut full_spectrum_dc = progressive.clone();
    full_spectrum_dc[first_scan + 12] = 63;
    assert!(matches!(
        error_up_to_the_first_scan_header("DC scan with Se=63", &full_spectrum_dc),
        JpegError::InvalidScanParameters { se: 63, .. }
    ));
    let mut named_twice = progressive.clone();
    named_twice[first_scan + 7] = named_twice[first_scan + 5];
    assert!(matches!(
        error_up_to_the_first_scan_header("DC scan naming a component twice", &named_twice),
        JpegError::DuplicateScanComponent { .. }
    ));
    let mut refinement_first = progressive.clone();
    assert_eq!(refinement_first[first_scan + 13], 0x01, "Ah=0, Al=1");
    refinement_first[first_scan + 13] = 0x21;
    assert!(matches!(
        error_up_to_the_first_scan_header("DC refinement first", &refinement_first),
        JpegError::InvalidProgressiveScanState {
            marker: 0xda,
            state: j2k_jpeg::ProgressiveScanStateError::RefinementBeforeInitial { ah: 2, al: 1 },
            ..
        }
    ));
    assert_eq!(
        Decoder::new(&refinement_first).err(),
        Decoder::inspect(&refinement_first).err(),
        "DC refinement first"
    );
}

#[test]
fn inspect_rejects_invalid_tables_before_the_first_scan() {
    let progressive = progressive_8x8_jpeg();
    let bad_table = before_scan(&progressive, 0, &[0xff, 0xc4, 0x00, 0x05, 0x24, 0, 0]);
    assert!(matches!(
        error_up_to_the_first_scan_header("short DHT", &bad_table),
        JpegError::Truncated { expected: 14, .. }
    ));
    let bad_class = before_scan(&progressive, 0, &table_segment(0xc4, &[0x24; 17]));
    assert!(matches!(
        error_up_to_the_first_scan_header("DHT of class 2", &bad_class),
        JpegError::InvalidSegmentLength { marker: 0xc4, .. }
    ));
    let zero_quantizer = before_scan(&progressive, 0, &table_segment(0xdb, &[0; 65]));
    assert!(matches!(
        error_up_to_the_first_scan_header("zero quantizer", &zero_quantizer),
        JpegError::InvalidQuantizationValue { .. }
    ));
}

#[test]
fn duplicate_soi_is_rejected_at_the_marker_in_each_header_reader() {
    let mut bytes = minimal_baseline_jpeg();
    bytes.splice(2..2, [0xff, 0xff, 0xd8]);
    let expected = JpegError::DuplicateMarker {
        offset: 3,
        marker: j2k_jpeg::MarkerKind::Soi,
    };
    assert_eq!(
        error_up_to_the_first_scan_header("second SOI", &bytes),
        expected
    );
    assert_eq!(
        iter_segments(&bytes).find_map(Result::err),
        Some(expected.clone())
    );
    assert_eq!(
        prepare_tiff_jpeg_tile(&bytes, None, prepare_options()).expect_err("second SOI"),
        expected
    );
}

#[test]
fn tem_before_the_first_scan_preserves_header_and_pixels() {
    use j2k_jpeg::{DecodeRequest, PixelFormat};

    for image in [
        fixtures::minimal_baseline_420_jpeg(),
        progressive_8x8_jpeg(),
    ] {
        let with_tem = before_scan(&image, 0, &[0xff, 0x01]);
        assert_eq!(
            Decoder::inspect(&with_tem).expect("TEM"),
            Decoder::inspect(&image).expect("original")
        );
        let decode = |bytes: &[u8]| {
            Decoder::new(bytes)
                .expect("header")
                .decode_request(DecodeRequest::full(PixelFormat::Rgb8))
                .expect("RGB pixels")
                .0
        };
        let expected = decode(&image);
        assert_eq!(decode(&with_tem), expected);
    }
}
