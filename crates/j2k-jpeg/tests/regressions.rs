// SPDX-License-Identifier: MIT OR Apache-2.0

//! Regression coverage for structural decode bugs and allocation guardrails.

use j2k_jpeg::{Decoder, Downscale, JpegError, PixelFormat, RowSink};
use j2k_test_support::{minimal_grayscale_jpeg_with_dimensions, restart_coded_grayscale_jpeg};

use fixtures::minimal_baseline_420_jpeg;
use j2k_test_support as fixtures;

const R_ID: u8 = 0x52;
const G_ID: u8 = 0x47;
const B_ID: u8 = 0x42;

#[test]
fn decoder_new_rejects_unknown_scan_component_id() {
    let mut bytes = minimal_baseline_420_jpeg();
    let sos = bytes
        .windows(2)
        .position(|w| w == [0xff, 0xda])
        .expect("fixture SOS");
    bytes[sos + 9] = 9;

    let err = Decoder::new(&bytes).expect_err("unknown Cs_i must be rejected");
    assert!(matches!(
        err,
        JpegError::UnknownScanComponent { component: 9, .. }
    ));
}

#[test]
fn decoder_new_rejects_duplicate_scan_component_id() {
    let mut bytes = minimal_baseline_420_jpeg();
    let sos = bytes
        .windows(2)
        .position(|w| w == [0xff, 0xda])
        .expect("fixture SOS");
    bytes[sos + 9] = 2;

    let err = Decoder::new(&bytes).expect_err("duplicate Cs_i must be rejected");
    assert!(matches!(
        err,
        JpegError::DuplicateScanComponent { component: 2, .. }
    ));
}

#[test]
fn decoder_new_rejects_missing_scan_component_in_sequential_scan() {
    let bytes = minimal_two_component_scan_jpeg();

    let err = Decoder::new(&bytes).expect_err("baseline Ns != Nf must be rejected");
    assert!(matches!(
        err,
        JpegError::InvalidSequentialComponentSet {
            expected: 3,
            found: 2,
            ..
        }
    ));
}

#[test]
fn decode_into_matches_when_scan_order_differs_from_sof_order() {
    let canonical = rgb_app14_constant_jpeg([R_ID, G_ID, B_ID]);
    let reordered = rgb_app14_constant_jpeg([B_ID, G_ID, R_ID]);

    let canonical_rgb = decode_rgb(&canonical);
    let reordered_rgb = decode_rgb(&reordered);

    assert_ne!(
        canonical_rgb[0], canonical_rgb[1],
        "fixture must produce distinct RGB channels"
    );
    assert_eq!(
        canonical_rgb, reordered_rgb,
        "scan-order permutation must not change logical RGB output"
    );
}

#[test]
fn decoder_new_rejects_extra_sequential_scan() {
    let mut bytes = minimal_baseline_420_jpeg();
    let eoi = bytes
        .windows(2)
        .rposition(|w| w == [0xff, 0xd9])
        .expect("fixture EOI");
    let second_scan = [
        0xff, 0xda, 0x00, 0x0c, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0, 0x00,
    ];
    bytes.splice(eoi..eoi, second_scan);

    let err = Decoder::new(&bytes).expect_err("extra SOS must be rejected");
    assert!(matches!(
        err,
        JpegError::InvalidSequentialScanCount { count: 2, .. }
    ));
}

#[test]
fn maximum_frame_dimensions_preserve_the_output_memory_cap() {
    use j2k_jpeg::{prepare_tiff_jpeg_tile, DecodeRequest, JpegTilePrepareOptions};

    let bytes = minimal_baseline_jpeg((u16::MAX, u16::MAX));
    let tile = prepare_tiff_jpeg_tile(&bytes, None, JpegTilePrepareOptions::default())
        .expect("maximum TIFF JPEG header");
    assert_eq!(tile.as_bytes(), bytes);
    let info = Decoder::inspect(&bytes).expect("maximum JPEG header");
    assert_eq!(info.dimensions, (65_535, 65_535));
    // Each padded axis reaches 65,536 pixels.
    assert_eq!(
        (info.mcu_geometry.columns, info.mcu_geometry.rows),
        (8192, 8192)
    );
    let decoder = Decoder::new(&bytes).expect("maximum frame geometry");
    let err = decoder
        .decode_request(DecodeRequest::full(PixelFormat::Rgb8))
        .expect_err("full output exceeds the memory cap");
    assert!(matches!(err, JpegError::MemoryCapExceeded { requested, cap } if requested > cap));
}

#[test]
fn jpeg_frame_dimensions_use_the_full_16_bit_range() {
    use j2k_jpeg::{
        encode_jpeg_baseline, encode_jpeg_baseline_optimized, encode_jpeg_extended12,
        encode_jpeg_lossless, DecodeRequest, EncodedJpeg, JpegEncodeError, JpegEncodeOptions,
        JpegLosslessEncodeOptions, JpegLosslessSamples, JpegSamples, JpegSamples12,
        JpegSubsampling,
    };

    let options = JpegEncodeOptions {
        subsampling: JpegSubsampling::Gray,
        ..JpegEncodeOptions::default()
    };
    for (width, height) in [
        (65_500_u32, 8_u32),
        (65_501, 8),
        (8, 65_501),
        (65_535, 8),
        (8, 65_535),
        (65_536, 8),
        (8, 65_536),
    ] {
        // Neutral gray round-trips exactly at both precisions.
        let gray8 = vec![128_u8; (width * height) as usize];
        let gray12 = vec![2048_u16; (width * height) as usize];
        let check = |name: &str, format, result: Result<EncodedJpeg, JpegEncodeError>| {
            if width.max(height) > u32::from(u16::MAX) {
                assert!(
                    matches!(result, Err(JpegEncodeError::DimensionsTooLarge { width: w, height: h })
                        if (w, h) == (width, height)),
                    "{name} {width}x{height}"
                );
                return;
            }
            let jpeg = result.unwrap_or_else(|e| panic!("{name} {width}x{height}: {e}"));
            let decoder = Decoder::new(&jpeg.data).expect("read encoded header");
            assert_eq!(decoder.info().dimensions, (width, height), "{name}");
            let (pixels, _) = decoder
                .decode_request(DecodeRequest::full(format))
                .unwrap_or_else(|e| panic!("{name} {width}x{height}: {e}"));
            if format == PixelFormat::Gray16 {
                assert_eq!(pixels.len(), std::mem::size_of_val(gray12.as_slice()));
                let (words, _) = pixels.as_chunks::<2>();
                assert!(words
                    .iter()
                    .map(|&w| u16::from_ne_bytes(w))
                    .eq(gray12.iter().copied()));
            } else {
                assert!(pixels == gray8, "{name} {width}x{height}");
            }
        };
        let samples = JpegSamples::Gray8 {
            data: &gray8,
            width,
            height,
        };
        check(
            "baseline",
            PixelFormat::Gray8,
            encode_jpeg_baseline(samples, options),
        );
        check(
            "optimized",
            PixelFormat::Gray8,
            encode_jpeg_baseline_optimized(samples, options),
        );
        let samples = JpegSamples12::Gray {
            data: &gray12,
            width,
            height,
        };
        check(
            "extended",
            PixelFormat::Gray16,
            encode_jpeg_extended12(samples, options),
        );
        let samples = JpegLosslessSamples::Gray8 {
            data: &gray8,
            width,
            height,
        };
        check(
            "lossless",
            PixelFormat::Gray8,
            encode_jpeg_lossless(samples, JpegLosslessEncodeOptions::new(8)),
        );
    }
}

#[test]
fn dct_frame_dimensions_cannot_wrap_to_16_bits() {
    use j2k_jpeg::transcode::{
        encode_baseline_dct_image, extract_dct_blocks, DctExtractOptions, JpegDctImageError,
    };
    use j2k_jpeg::JpegEncodeError;
    let mut image = extract_dct_blocks(
        &fixtures::grayscale_8x8_jpeg(),
        DctExtractOptions::default(),
    )
    .expect("grayscale DCT image");
    for (width, height) in [(65_536, 8), (8, 65_536)] {
        image.width = width;
        image.height = height;
        assert!(matches!(
            encode_baseline_dct_image(&image),
            Err(JpegEncodeError::InvalidDctImage {
                reason: JpegDctImageError::DimensionsTooLarge { .. }
            })
        ));
    }
}

#[test]
fn progressive_jpeg_decodes_the_last_block_on_a_maximum_side() {
    use j2k_jpeg::{find_scan_ranges, iter_segments, rewrite_sof_dimensions, DecodeRequest};

    // The fixture has one-bit Huffman codes for zero DC difference and AC EOB.
    // Split the coefficients into two scans. Each has 8,192 blocks, so the
    // entropy data ends on a byte boundary even with a partial final block.
    let seed = fixtures::extended_12bit_grayscale_8x8_jpeg();
    let sof = iter_segments(&seed)
        .map(|segment| segment.expect("fixture segment"))
        .find(|segment| segment.marker == 0xc1)
        .expect("SOF1");
    let sos = find_scan_ranges(&seed)
        .expect("fixture scan")
        .sos_marker_offset;
    for (width, height) in [(u16::MAX, 8), (8, u16::MAX)] {
        for (precision, format) in [(8, PixelFormat::Gray8), (12, PixelFormat::Gray16)] {
            let mut bytes = rewrite_sof_dimensions(&seed, (width, height)).expect("dimensions");
            bytes[sof.marker_offset + 1] = 0xc2;
            bytes[sof.payload_offset] = precision;
            bytes.truncate(sos);
            for (first, last) in [(0, 0), (1, 63)] {
                bytes.extend_from_slice(&[0xff, 0xda, 0, 8, 1, 1, 0, first, last, 0]);
                bytes.extend(std::iter::repeat_n(0, 1024));
            }
            bytes.extend_from_slice(&[0xff, 0xd9]);
            let decoder = Decoder::new(&bytes).expect("progressive frame");
            assert_eq!(decoder.info().scan_count, 2);
            let (pixels, _) = decoder
                .decode_request(DecodeRequest::full(format))
                .expect("progressive pixels");
            let count = usize::from(width) * usize::from(height);
            if precision == 8 {
                assert_eq!(pixels.len(), count);
                assert!(pixels.iter().all(|&sample| sample == 128));
            } else {
                assert_eq!(pixels.len(), count * 2);
                let (words, _) = pixels.as_chunks::<2>();
                assert!(words.iter().all(|&w| u16::from_ne_bytes(w) == 2048));
            }
        }
    }
}

#[test]
fn decode_into_large_streaming_decode_hits_output_validation() {
    let bytes = minimal_baseline_jpeg((50_000, 50_000));
    let dec = Decoder::new(&bytes).expect("header must parse before cap check");

    let err = dec
        .decode_scaled_into(&mut [], 50_000, PixelFormat::Gray8, Downscale::None)
        .expect_err("undersized caller buffer must be rejected");
    assert!(matches!(err, JpegError::OutputBufferTooSmall { .. }));
}

#[derive(Default)]
struct NullSink;

impl RowSink<u8> for NullSink {
    type Error = JpegError;

    fn write_row(&mut self, _y: u32, _row: &[u8]) -> Result<(), JpegError> {
        Ok(())
    }
}

#[test]
fn decode_rows_does_not_use_full_image_scratch_cap() {
    let bytes = minimal_grayscale_jpeg_with_dimensions(65_000, 65_000);
    let dec = Decoder::new(&bytes).expect("header must parse before row decode");

    let err = dec
        .decode_rows(&mut NullSink)
        .expect_err("synthetic scan is intentionally truncated");
    assert!(
        !matches!(err, JpegError::MemoryCapExceeded { .. }),
        "row-streaming decode should not preflight full-image scratch"
    );
}

#[test]
fn decode_into_handles_restart_marker_after_partial_entropy_byte() {
    let bytes = restart_coded_grayscale_jpeg(16, 8);
    let dec = Decoder::new(&bytes).expect("restart fixture must parse");
    let (width, height) = dec.info().dimensions;
    let stride = width as usize;
    let mut out = vec![0u8; stride * height as usize];

    dec.decode_scaled_into(&mut out, stride, PixelFormat::Gray8, Downscale::None)
        .expect("restart-coded baseline stream must decode");
    assert!(out.iter().all(|&sample| sample == 128));
}

fn decode_rgb(bytes: &[u8]) -> Vec<u8> {
    let dec = Decoder::new(bytes).expect("fixture must construct");
    let (w, h) = dec.info().dimensions;
    let mut out = vec![0u8; (w * h * 3) as usize];
    dec.decode_scaled_into(
        &mut out,
        (w * 3) as usize,
        PixelFormat::Rgb8,
        Downscale::None,
    )
    .expect("fixture decode must succeed");
    out
}

fn minimal_two_component_scan_jpeg() -> Vec<u8> {
    let mut bytes = minimal_baseline_jpeg((16, 16));
    let sos = bytes
        .windows(2)
        .position(|w| w == [0xff, 0xda])
        .expect("synthetic SOS");
    let eoi = bytes
        .windows(2)
        .rposition(|w| w == [0xff, 0xd9])
        .expect("synthetic EOI");
    bytes.splice(
        sos..eoi,
        [0xff, 0xda, 0x00, 0x0a, 2, 1, 0x00, 2, 0x00, 0, 63, 0, 0x00],
    );
    bytes
}

fn minimal_baseline_jpeg((width, height): (u16, u16)) -> Vec<u8> {
    let [height_hi, height_lo] = height.to_be_bytes();
    let [width_hi, width_lo] = width.to_be_bytes();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[0xff, 0xd8]);
    bytes.extend_from_slice(&[0xff, 0xdb, 0x00, 67, 0x00]);
    bytes.extend(std::iter::repeat_n(16u8, 64));
    bytes.extend_from_slice(&[
        0xff, 0xc0, 0x00, 17, 8, height_hi, height_lo, width_hi, width_lo, 3, 1, 0x11, 0, 2, 0x11,
        0, 3, 0x11, 0,
    ]);
    bytes.extend_from_slice(&[
        0xff, 0xc4, 0x00, 20, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9,
    ]);
    bytes.extend_from_slice(&[
        0xff, 0xc4, 0x00, 20, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    bytes.extend_from_slice(&[
        0xff, 0xda, 0x00, 0x0c, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0,
    ]);
    bytes.extend_from_slice(&[0x00, 0xff, 0xd9]);
    bytes
}

fn rgb_app14_constant_jpeg(scan_order: [u8; 3]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[0xff, 0xd8]);
    bytes.extend_from_slice(&[
        0xff, 0xee, 0x00, 0x0e, b'A', b'd', b'o', b'b', b'e', 0x00, 0x00, 0x64, 0x00, 0x00, 0x00,
        0x00,
    ]);
    bytes.extend_from_slice(&[0xff, 0xdb, 0x00, 67, 0x00]);
    bytes.extend(std::iter::repeat_n(16u8, 64));
    bytes.extend_from_slice(&[
        0xff, 0xc0, 0x00, 17, 8, 0, 8, 0, 8, 3, R_ID, 0x11, 0, G_ID, 0x11, 0, B_ID, 0x11, 0,
    ]);
    bytes.extend_from_slice(&[
        0xff, 0xc4, 0x00, 20, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9,
    ]);
    bytes.extend_from_slice(&[
        0xff, 0xc4, 0x00, 20, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    bytes.extend_from_slice(&[
        0xff,
        0xda,
        0x00,
        0x0c,
        3,
        scan_order[0],
        0x00,
        scan_order[1],
        0x00,
        scan_order[2],
        0x00,
        0,
        63,
        0,
    ]);
    bytes.extend(pack_entropy_bytes(scan_order));
    bytes.extend_from_slice(&[0xff, 0xd9]);
    bytes
}

fn pack_entropy_bytes(scan_order: [u8; 3]) -> Vec<u8> {
    let mut bits = Vec::new();
    for component in scan_order {
        let dc = match component {
            R_ID => 288u16,
            G_ID => 79u16,
            B_ID => 39u16,
            other => panic!("unexpected component {other:02x}"),
        };
        push_bits(&mut bits, 0, 1);
        push_bits(&mut bits, u32::from(dc), 9);
        push_bits(&mut bits, 0, 1);
    }

    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bits.len() {
        let mut byte = 0u8;
        for bit in 0..8 {
            byte <<= 1;
            let set = bits.get(i + bit).copied().unwrap_or(true);
            if set {
                byte |= 1;
            }
        }
        out.push(byte);
        if byte == 0xff {
            out.push(0x00);
        }
        i += 8;
    }
    out
}

fn push_bits(bits: &mut Vec<bool>, value: u32, width: u8) {
    for shift in (0..width).rev() {
        bits.push(((value >> shift) & 1) != 0);
    }
}

/// A split (multi-scan) sequential frame must code each component once.
#[test]
fn decoder_new_rejects_a_component_coded_in_two_split_scans() {
    let case = j2k_test_support::scaled_matrix_cases()
        .into_iter()
        .find(|case| case.coding == "multiscan" && case.layout == "444" && case.precision == 8)
        .expect("8-bit 4:4:4 multi-scan case");
    let mut bytes = case.jpeg.to_vec();
    let sos: Vec<usize> = bytes
        .windows(2)
        .enumerate()
        .filter(|(_, marker)| *marker == [0xff, 0xda])
        .map(|(offset, _)| offset)
        .collect();
    assert!(sos.len() >= 2, "multi-scan case has several scans");
    let first_id = bytes[sos[0] + 5];
    // Recode the second scan's first component as the first scan's.
    bytes[sos[1] + 5] = first_id;

    let err = Decoder::new(&bytes).expect_err("a component coded twice must be rejected");
    assert!(
        matches!(err, JpegError::DuplicateScanComponent { component, .. } if component == first_id),
        "{err:?}"
    );
}

/// A 12-bit or lossless scan that names one component twice leaves another
/// uncoded. libjpeg-turbo rejects it, as baseline scans already were.
#[test]
fn decoder_new_rejects_a_component_named_twice_in_12bit_and_lossless_scans() {
    let lossless = j2k_test_support::lossless_matrix_cases()
        .into_iter()
        .find(|case| {
            case.layout == "ycbcr422"
                && case
                    .jpeg
                    .windows(2)
                    .filter(|marker| *marker == [0xff, 0xda])
                    .count()
                    == 1
        })
        .expect("single-scan lossless 4:2:2 case");
    for (name, jpeg) in [
        (
            "extended12",
            fixtures::extended_12bit_ycbcr_420_restart_32x32_jpeg(),
        ),
        ("lossless", lossless.jpeg.to_vec()),
    ] {
        let mut bytes = jpeg;
        let sos = bytes
            .windows(2)
            .position(|marker| marker == [0xff, 0xda])
            .expect("fixture SOS");
        assert_eq!(bytes[sos + 4], 3, "{name}: one scan codes three components");
        let third_id = bytes[sos + 9];
        // Name the third component in the second slot too.
        bytes[sos + 7] = third_id;

        let err = Decoder::new(&bytes).expect_err("a component named twice must be rejected");
        assert!(
            matches!(err, JpegError::DuplicateScanComponent { component, .. } if component == third_id),
            "{name}: {err:?}"
        );
        assert!(
            matches!(
                Decoder::inspect(&bytes),
                Err(JpegError::DuplicateScanComponent { .. })
            ),
            "{name}: inspect must reject it too"
        );
    }
}

/// `bytes` with the first frame component's SOF sampling byte set to
/// `sampling`, found by walking the marker segments.
fn with_first_component_sampling(bytes: &[u8], sampling: u8) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let mut at = 2;
    loop {
        let marker = out[at + 1];
        let length = usize::from(u16::from_be_bytes([out[at + 2], out[at + 3]]));
        if matches!(marker, 0xc0..=0xc3) {
            out[at + 11] = sampling;
            return out;
        }
        at += 2 + length;
    }
}

/// A single-component frame codes one block per MCU, and its component
/// spans the whole image, whatever sampling factors the SOF declares (T.81
/// A.1.1 and A.2.2). libjpeg-turbo decodes every such variant to the same
/// pixels, so CPU decode, its routes, and the device coefficient decode must
/// too.
#[test]
fn single_component_frames_decode_alike_whatever_their_sampling_factors() {
    use j2k_jpeg::{
        adapter, encode_jpeg_baseline, encode_jpeg_extended12, DecodeRequest, JpegBackend,
        JpegEncodeOptions, JpegSamples, JpegSamples12, JpegSubsampling, Rect,
    };
    let (width, height) = (41_u32, 23_u32);
    let gray8: Vec<u8> = (0..width * height)
        .map(|i| u8::try_from((i * 7 + i / width * 13) % 251).expect("byte"))
        .collect();
    let gray12: Vec<u16> = gray8.iter().map(|&v| u16::from(v) * 16 + 3).collect();
    let encode8 = |restart_interval| {
        encode_jpeg_baseline(
            JpegSamples::Gray8 {
                data: &gray8,
                width,
                height,
            },
            JpegEncodeOptions {
                quality: 85,
                subsampling: JpegSubsampling::Gray,
                restart_interval,
                backend: JpegBackend::Cpu,
            },
        )
        .expect("encode 8-bit gray")
        .data
    };
    let extended12 = encode_jpeg_extended12(
        JpegSamples12::Gray {
            data: &gray12,
            width,
            height,
        },
        JpegEncodeOptions {
            quality: 85,
            subsampling: JpegSubsampling::Gray,
            restart_interval: Some(2),
            backend: JpegBackend::Cpu,
        },
    )
    .expect("encode 12-bit gray")
    .data;
    let region = Rect {
        x: 9,
        y: 5,
        w: 20,
        h: 12,
    };
    let cases = [
        ("gray8", encode8(None), PixelFormat::Gray8),
        ("gray8_restart", encode8(Some(3)), PixelFormat::Gray8),
        ("gray12_restart", extended12, PixelFormat::Gray16),
    ];
    for (name, jpeg, fmt) in cases {
        let requests = [
            DecodeRequest::full(fmt),
            DecodeRequest::region(fmt, region),
            DecodeRequest::scaled(fmt, Downscale::Half),
        ];
        let reference = Decoder::new(&jpeg).expect("1x1 decoder");
        let expected: Vec<Vec<u8>> = requests
            .iter()
            .map(|&request| reference.decode_request(request).expect("1x1 decode").0)
            .collect();
        let expected_layout = adapter::device_dct_layout(&reference).expect("1x1 layout");
        let mut expected_blocks =
            vec![[0_i16; 64]; expected_layout.total_blocks().expect("1x1 blocks")];
        adapter::decode_device_dct_blocks_into(&reference, &mut expected_blocks)
            .expect("1x1 device coefficients");
        for sampling in [0x12_u8, 0x21, 0x22, 0x13, 0x41, 0x44] {
            let bytes = with_first_component_sampling(&jpeg, sampling);
            let decoder = Decoder::new(&bytes)
                .unwrap_or_else(|error| panic!("{name} {sampling:#x}: {error}"));
            assert_eq!(
                decoder.info().sampling.components(),
                [(1, 1)],
                "{name} {sampling:#x}"
            );
            for (request, expected) in requests.iter().zip(&expected) {
                let decoded = decoder
                    .decode_request(*request)
                    .unwrap_or_else(|error| panic!("{name} {sampling:#x} {request:?}: {error}"));
                assert!(&decoded.0 == expected, "{name} {sampling:#x} {request:?}");
            }
            let layout = adapter::device_dct_layout(&decoder).expect("layout");
            assert_eq!(layout, expected_layout, "{name} {sampling:#x}");
            let mut blocks = vec![[0_i16; 64]; expected_blocks.len()];
            adapter::decode_device_dct_blocks_into(&decoder, &mut blocks)
                .unwrap_or_else(|error| panic!("{name} {sampling:#x} device: {error}"));
            assert!(blocks == expected_blocks, "{name} {sampling:#x} device");
        }
    }
}

/// `parse_sof_info` reports the sampling factors a frame declares, while the
/// decoder decodes a lone component as 1x1 on the 8x8 grid (T.81 A.2.2), so
/// a grayscale frame decodes the same whatever factors it declares. Both
/// come from one SOF parser; only the decoder applies the lone-component rule.
#[test]
fn a_lone_component_reports_declared_sampling_and_decodes_on_the_8x8_grid() {
    use j2k_jpeg::{
        encode_jpeg_baseline, iter_segments, parse_sof_info, DecodeRequest, JpegBackend,
        JpegEncodeOptions, JpegSamples, JpegSubsampling, McuGeometry,
    };
    let (width, height) = (32_u32, 16_u32);
    let gray: Vec<u8> = (0..width * height)
        .map(|i| u8::try_from((i * 11 + i / width * 5) % 253).expect("byte"))
        .collect();
    let jpeg = encode_jpeg_baseline(
        JpegSamples::Gray8 {
            data: &gray,
            width,
            height,
        },
        JpegEncodeOptions {
            quality: 90,
            subsampling: JpegSubsampling::Gray,
            restart_interval: None,
            backend: JpegBackend::Cpu,
        },
    )
    .expect("encode 32x16 gray")
    .data;
    let request = DecodeRequest::full(PixelFormat::Gray8);
    let reference = with_first_component_sampling(&jpeg, 0x11);
    let expected = Decoder::new(&reference)
        .expect("1x1 decoder")
        .decode_request(request)
        .expect("1x1 decode")
        .0;
    let grid = McuGeometry {
        width: 8,
        height: 8,
        columns: 4,
        rows: 2,
        count: 8,
    };
    for (sampling, declared) in [(0x22_u8, (2, 2)), (0x41, (4, 1)), (0x14, (1, 4))] {
        let bytes = with_first_component_sampling(&jpeg, sampling);
        let sof = iter_segments(&bytes)
            .map(|segment| segment.expect("segment"))
            .find(|segment| segment.marker == 0xc0)
            .expect("SOF0");
        let info = parse_sof_info(sof.marker, sof.payload).expect("parse_sof_info");
        assert_eq!(info.sampling.components(), [declared], "{sampling:#04x}");
        assert_eq!(
            (info.sampling.max_h, info.sampling.max_v),
            declared,
            "{sampling:#04x}"
        );

        let inspected = Decoder::inspect(&bytes).expect("inspect");
        let decoder = Decoder::new(&bytes).expect("decoder");
        for (route, decoded) in [("inspect", &inspected), ("new", decoder.info())] {
            assert_eq!(
                decoded.sampling.components(),
                [(1, 1)],
                "{sampling:#04x} {route}"
            );
            assert_eq!(decoded.mcu_geometry, grid, "{sampling:#04x} {route}");
        }
        let pixels = decoder.decode_request(request).expect("decode").0;
        assert!(
            pixels == expected,
            "{sampling:#04x}: pixels differ from 0x11"
        );
    }
}

/// What follows a scan's last MCU is judged wherever it lies. Before, a
/// bogus marker beyond the bit reader's prefetch went unseen: full decode
/// reported a missing EOI and returned the image, while the same marker a
/// byte later was an error (and libjpeg-turbo rejects it either way). Bytes
/// before EOI are extraneous data, which strict decoding rejects; a reserved
/// marker is an error under either policy. Regions that end above the last
/// MCU row never read the end of the scan and still decode. The full table
/// of tails is in `tests/scan_end.rs`.
#[test]
fn the_marker_after_the_last_mcu_must_be_eoi_however_far_it_lies() {
    use j2k_jpeg::{DecodeRequest, Rect, Warning};
    use j2k_test_support::malformed::{jpeg_case_by_id, JpegSeed};
    let (width, height) = (64_u32, 48_u32);
    let rgb = j2k_test_support::gpu_bench_rgb8(width, height);
    let clean = j2k_jpeg::encode_jpeg_baseline(
        j2k_jpeg::JpegSamples::Rgb8 {
            data: &rgb,
            width,
            height,
        },
        j2k_jpeg::JpegEncodeOptions {
            quality: 85,
            subsampling: j2k_jpeg::JpegSubsampling::Ybr420,
            restart_interval: None,
            backend: j2k_jpeg::JpegBackend::Cpu,
        },
    )
    .expect("encode")
    .data;
    assert_eq!(&clean[clean.len() - 2..], [0xff, 0xd9]);
    let full = DecodeRequest::full(PixelFormat::Rgb8);
    let top = DecodeRequest::region(
        PixelFormat::Rgb8,
        Rect {
            x: 8,
            y: 4,
            w: 40,
            h: 12,
        },
    );
    let decode = |bytes: &[u8], request| {
        Decoder::new(bytes)
            .expect("decoder")
            .decode_request(request)
    };
    let lenient = |bytes: &[u8], request| {
        let options = j2k_jpeg::DecodeOptions::default().with_strict(false);
        Decoder::from_view(j2k_jpeg::JpegView::parse_with_options(bytes, options).expect("view"))
            .expect("lenient decoder")
            .decode_request(request)
    };
    let (expected_full, _) = decode(&clean, full).expect("clean decode");
    let (expected_top, _) = decode(&clean, top).expect("clean region");
    let before_eoi = |inserted: &[u8]| {
        let mut bytes = clean[..clean.len() - 2].to_vec();
        bytes.extend_from_slice(inserted);
        bytes.extend_from_slice(&[0xff, 0xd9]);
        bytes
    };
    for gap in [1_usize, 20, 200] {
        let padding = vec![0_u8; gap];
        let extraneous = Warning::ExtraneousData {
            bytes: gap,
            marker: Some(0xd9),
        };
        let error = decode(&before_eoi(&padding), full).expect_err("strict needs a recovery");
        assert!(
            matches!(&error, JpegError::RecoveryRequired { warning } if *warning == extraneous),
            "{gap}: {error:?}"
        );
        let (pixels, outcome) = lenient(&before_eoi(&padding), full)
            .unwrap_or_else(|error| panic!("{gap} bytes before EOI: {error}"));
        assert!(pixels == expected_full, "{gap} bytes before EOI");
        assert!(outcome.recovered, "{gap}");
        assert_eq!(outcome.warnings, [extraneous], "{gap}");
        for marker in [0x2b_u8, 0x02] {
            let mut inserted = padding.clone();
            inserted.extend_from_slice(&[0xff, marker]);
            let bytes = before_eoi(&inserted);
            for error in [
                decode(&bytes, full).expect_err("a reserved marker before EOI"),
                lenient(&bytes, full).expect_err("a reserved marker before EOI, lenient"),
            ] {
                assert!(
                    matches!(error, JpegError::UnexpectedMarker { found, .. } if found == marker),
                    "{gap} {marker:#x}: {error:?}"
                );
            }
            let (pixels, _) = decode(&bytes, top).expect("a region above the last row");
            assert!(pixels == expected_top, "{gap} {marker:#x} region");
        }
    }

    // The malformed-input harness case: bit flips leave a bogus FF2B 13
    // bytes before EOI, after the last MCU.
    let seeds = [JpegSeed::new("gen-420-64x48", clean)];
    let case = jpeg_case_by_id(&seeds, "jpeg/gen-420-64x48/file-bitflip/10654").expect("case");
    let error = decode(&case.bytes, full).expect_err("harness case 10654");
    assert!(
        matches!(error, JpegError::UnexpectedMarker { found: 0x2b, .. }),
        "{error:?}"
    );
}

/// Offset of the first `marker` segment before the first scan, found by
/// walking the header segments.
fn header_segment_offset(bytes: &[u8], marker: u8) -> usize {
    let mut at = 2;
    loop {
        assert_eq!(bytes[at], 0xff, "segment at {at}");
        if bytes[at + 1] == marker {
            return at;
        }
        assert_ne!(
            bytes[at + 1],
            0xda,
            "no {marker:#04x} before the first scan"
        );
        at += 2 + usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
    }
}

/// T.81 B.2.3: a sequential DCT scan codes the whole spectrum with no
/// successive approximation (Ss=0, Se=63, Ah=Al=0), at 8 and 12 bits alike.
/// A one-scan 12-bit SOF1 frame used to skip the check and decode Se=0 as a
/// full-spectrum scan, while the same scan at 8 bits was rejected.
#[test]
fn sequential_scans_code_the_full_spectrum_at_every_precision() {
    let cases = [
        ("baseline gray", fixtures::grayscale_8x8_jpeg()),
        (
            "extended12 gray",
            fixtures::extended_12bit_grayscale_8x8_jpeg(),
        ),
        (
            "extended12 ycbcr",
            fixtures::extended_12bit_ycbcr_8x8_jpeg(),
        ),
    ];
    for (name, jpeg) in cases {
        Decoder::new(&jpeg).unwrap_or_else(|error| panic!("{name}: {error}"));
        let sos = header_segment_offset(&jpeg, 0xda);
        let ss = sos + 5 + 2 * usize::from(jpeg[sos + 4]);
        for (field, value) in [(0, 1_u8), (1, 0), (1, 62), (2, 0x10), (2, 0x01)] {
            let mut bytes = jpeg.clone();
            bytes[ss + field] = value;
            let case = format!("{name}: byte {field} of Ss/Se/AhAl set to {value:#04x}");
            for (route, result) in [
                (
                    "new",
                    Decoder::new(&bytes).map(|decoder| decoder.info().clone()),
                ),
                ("inspect", Decoder::inspect(&bytes)),
            ] {
                assert!(
                    matches!(result, Err(JpegError::InvalidScanParameters { .. })),
                    "{case} via {route}: {result:?}"
                );
            }
        }
    }
}

/// A split sequential frame reports every scan, from `inspect` and from the
/// parsed decoder alike.
#[test]
fn split_sequential_scan_count_is_consistent() {
    for case in j2k_test_support::scaled_matrix_cases()
        .into_iter()
        .filter(|case| case.coding == "multiscan")
    {
        let scans = case
            .jpeg
            .windows(2)
            .filter(|marker| *marker == [0xff, 0xda])
            .count();
        let inspected = Decoder::inspect(case.jpeg).expect("inspect");
        let decoder = Decoder::new(case.jpeg).expect("decoder");
        assert_eq!(usize::from(inspected.scan_count), scans, "{}", case.name);
        assert_eq!(
            usize::from(decoder.info().scan_count),
            scans,
            "{}",
            case.name
        );
        assert_eq!(
            inspected.color_space,
            decoder.info().color_space,
            "{}",
            case.name
        );
    }
}
