// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k::{
    encode_j2k_lossless, wrap_j2k_codestream, DecodeSettings, J2kBlockCodingMode, J2kDecoder,
    J2kError, J2kFileWrapOptions, J2kLosslessEncodeOptions, J2kLosslessSamples, J2kMarkerSegment,
    J2kProgressionOrder, J2kScratchPool,
};
use j2k_core::{CodecError, PixelFormat, Rect};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 72;
const LEVELS: u8 = 4;

struct Source {
    bytes: Vec<u8>,
    components: u16,
    bit_depth: u8,
    format: PixelFormat,
}

fn gray12() -> Source {
    let mut bytes = Vec::with_capacity((WIDTH * HEIGHT * 2) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let value = ((x * 37 + y * 11) ^ (x * y)) % 4096;
            bytes.extend_from_slice(&(value as u16).to_le_bytes());
        }
    }
    Source {
        bytes,
        components: 1,
        bit_depth: 12,
        format: PixelFormat::Gray16,
    }
}

fn rgb8() -> Source {
    let bytes = (0..HEIGHT)
        .flat_map(|y| {
            (0..WIDTH).flat_map(move |x| {
                [
                    ((x * 3 + y) & 0xff) as u8,
                    (((x ^ y) * 5) & 0xff) as u8,
                    ((x * y) % 251) as u8,
                ]
            })
        })
        .collect();
    Source {
        bytes,
        components: 3,
        bit_depth: 8,
        format: PixelFormat::Rgb8,
    }
}

fn encode(source: &Source, options: &J2kLosslessEncodeOptions) -> Vec<u8> {
    let samples = J2kLosslessSamples::new(
        &source.bytes,
        WIDTH,
        HEIGHT,
        source.components,
        source.bit_depth,
        false,
    )
    .expect("samples");
    encode_j2k_lossless(samples, options)
        .expect("encode")
        .codestream
}

fn options(mode: J2kBlockCodingMode, progression: J2kProgressionOrder) -> J2kLosslessEncodeOptions {
    J2kLosslessEncodeOptions::default()
        .with_block_coding_mode(mode)
        .with_progression(progression)
        .with_max_decomposition_levels(Some(LEVELS))
}

fn partial() -> DecodeSettings {
    DecodeSettings::strict().with_partial_codestream(true)
}

fn whole_image() -> Rect {
    Rect {
        x: 0,
        y: 0,
        w: WIDTH,
        h: HEIGHT,
    }
}

fn decode_at(
    decoder: &mut J2kDecoder<'_>,
    format: PixelFormat,
    area: Rect,
    reduction: u8,
) -> Result<Vec<u8>, J2kError> {
    let plan = decoder.region_decode_plan(format, area, reduction)?;
    let mut out = vec![0_u8; plan.buffer_bytes];
    decoder.decode_region_scaled_pow2_into(
        &mut J2kScratchPool::new(),
        &mut out,
        plan.row_bytes,
        format,
        area,
        reduction,
    )?;
    Ok(out)
}

fn references(codestream: &[u8], format: PixelFormat) -> Vec<Vec<u8>> {
    let mut decoder = J2kDecoder::new(codestream).expect("complete codestream");
    (0..=LEVELS)
        .map(|reduction| decode_at(&mut decoder, format, whole_image(), reduction).expect("decode"))
        .collect()
}

fn prefix_lengths(len: usize) -> Vec<usize> {
    let step = (len / 240).max(1);
    let mut lengths: Vec<usize> = (1..len).step_by(step).collect();
    lengths.extend([len.saturating_sub(2), len.saturating_sub(1), len]);
    lengths.sort_unstable();
    lengths.dedup();
    lengths
}

fn check_prefixes(file: &[u8], source: &Source, references: &[Vec<u8>]) -> Vec<u8> {
    let mut previous: Option<u8> = None;
    let mut opened = false;
    let mut seen = Vec::new();
    for len in prefix_lengths(file.len()) {
        let prefix = &file[..len];
        let mut decoder = match J2kDecoder::new_with_settings(prefix, partial()) {
            Ok(decoder) => decoder,
            Err(error) => {
                assert!(
                    !opened,
                    "prefix {len} failed after a shorter one opened: {error}"
                );
                assert!(error.is_truncated(), "prefix {len}: {error}");
                continue;
            }
        };
        opened = true;
        let completeness = decoder
            .codestream_completeness()
            .unwrap_or_else(|error| panic!("prefix {len}: completeness: {error}"));
        let reduction = completeness.min_exact_reduction();
        if let (Some(before), current) = (previous, reduction) {
            assert!(
                current.is_some_and(|current| current <= before),
                "prefix {len}: reduction went from {before} to {current:?}"
            );
        }
        if len < file.len() && !seen.contains(&reduction.unwrap_or(u8::MAX)) {
            seen.push(reduction.unwrap_or(u8::MAX));
        }
        if let Some(reduction) = reduction {
            let samples = decode_at(&mut decoder, source.format, whole_image(), reduction)
                .unwrap_or_else(|error| panic!("prefix {len} at {reduction}: {error}"));
            assert_eq!(
                samples,
                references[usize::from(reduction)],
                "prefix {len} at reduction {reduction}"
            );
            if reduction > 0 {
                let refused = decode_at(&mut decoder, source.format, whole_image(), reduction - 1);
                assert!(
                    matches!(refused, Err(J2kError::IncompleteCodestream)),
                    "prefix {len} at {}: {refused:?}",
                    reduction - 1
                );
            }
            previous = Some(reduction);
        } else {
            let refused = decode_at(&mut decoder, source.format, whole_image(), LEVELS);
            let error = refused.expect_err("nothing complete yet");
            assert!(error.is_truncated(), "prefix {len}: {error}");
        }
        if len == file.len() {
            assert!(completeness.is_complete());
            assert_eq!(reduction, Some(0));
        }
    }
    assert!(opened, "no prefix opened");
    seen
}

#[test]
fn htj2k_rpcl_gray_prefixes_decode_progressively() {
    let source = gray12();
    let codestream = encode(
        &source,
        &options(
            J2kBlockCodingMode::HighThroughput,
            J2kProgressionOrder::Rpcl,
        ),
    );
    let references = references(&codestream, source.format);
    let seen = check_prefixes(&codestream, &source, &references);
    // Resolution-major order makes each level usable as soon as it arrives.
    for reduction in 1..=LEVELS {
        assert!(
            seen.contains(&reduction),
            "reduction {reduction} never usable: {seen:?}"
        );
    }
}

#[test]
fn htj2k_rpcl_with_packet_markers_and_lengths() {
    let source = gray12();
    let codestream = encode(
        &source,
        &options(
            J2kBlockCodingMode::HighThroughput,
            J2kProgressionOrder::Rpcl,
        )
        .with_marker_segments(&[
            J2kMarkerSegment::Sop,
            J2kMarkerSegment::Eph,
            J2kMarkerSegment::Plt,
            J2kMarkerSegment::Tlm,
        ]),
    );
    let references = references(&codestream, source.format);
    let seen = check_prefixes(&codestream, &source, &references);
    assert!(seen.contains(&LEVELS), "{seen:?}");
}

/// A cut that falls exactly between two packets of a codestream with PLT
/// markers leaves the next packet missing. Every prefix length is tried so
/// that each packet boundary is one of the cuts.
#[test]
fn cuts_between_packets_with_lengths_count_the_next_packet_as_missing() {
    let source = gray12();
    for (mode, layers) in [
        (J2kBlockCodingMode::HighThroughput, 1),
        (J2kBlockCodingMode::Classic, 3),
    ] {
        let codestream = encode(
            &source,
            &options(mode, J2kProgressionOrder::Rpcl)
                .with_quality_layers(layers)
                .with_marker_segments(&[J2kMarkerSegment::Plt]),
        );
        let references = references(&codestream, source.format);
        let mut previous = None;
        for len in 1..=codestream.len() {
            let Ok(mut decoder) = J2kDecoder::new_with_settings(&codestream[..len], partial())
            else {
                continue;
            };
            let completeness = decoder
                .codestream_completeness()
                .unwrap_or_else(|error| panic!("{mode:?}: prefix {len}: completeness: {error}"));
            let reduction = completeness.min_exact_reduction();
            if reduction == previous {
                continue;
            }
            previous = reduction;
            let Some(reduction) = reduction else {
                continue;
            };
            let samples = decode_at(&mut decoder, source.format, whole_image(), reduction)
                .unwrap_or_else(|error| panic!("{mode:?}: prefix {len} at {reduction}: {error}"));
            assert_eq!(
                samples,
                references[usize::from(reduction)],
                "{mode:?}: prefix {len} at reduction {reduction}"
            );
            if completeness.is_complete() {
                let mut out = vec![0_u8; (WIDTH * HEIGHT * 2) as usize];
                J2kDecoder::new_with_settings(&codestream[..len], partial())
                    .expect("decoder")
                    .decode_into(&mut out, WIDTH as usize * 2, PixelFormat::Gray16)
                    .unwrap_or_else(|error| panic!("{mode:?}: prefix {len}: decode_into: {error}"));
                assert_eq!(out, references[0], "{mode:?}: prefix {len}: decode_into");
            }
        }
        assert_eq!(previous, Some(0), "{mode:?}: the complete codestream");
    }
}

#[test]
fn classic_rpcl_rgb_with_layers_and_packed_headers() {
    let source = rgb8();
    for markers in [[J2kMarkerSegment::Ppt], [J2kMarkerSegment::Ppm]] {
        let codestream = encode(
            &source,
            &options(J2kBlockCodingMode::Classic, J2kProgressionOrder::Rpcl)
                .with_quality_layers(2)
                .with_marker_segments(&markers),
        );
        let references = references(&codestream, source.format);
        let seen = check_prefixes(&codestream, &source, &references);
        assert!(seen.len() > 1, "{markers:?}: {seen:?}");
    }
}

#[test]
fn layer_progressive_codestream_reports_what_it_holds() {
    let source = gray12();
    let codestream = encode(
        &source,
        &options(J2kBlockCodingMode::Classic, J2kProgressionOrder::Lrcp).with_quality_layers(3),
    );
    let references = references(&codestream, source.format);
    check_prefixes(&codestream, &source, &references);
}

#[test]
fn jph_file_cut_inside_its_codestream_box() {
    let source = gray12();
    let codestream = encode(
        &source,
        &options(
            J2kBlockCodingMode::HighThroughput,
            J2kProgressionOrder::Rpcl,
        ),
    );
    let file = wrap_j2k_codestream(&codestream, J2kFileWrapOptions::jph()).expect("wrap");
    let references = references(&codestream, source.format);
    let seen = check_prefixes(&file, &source, &references);
    assert!(seen.contains(&LEVELS), "{seen:?}");
}

#[test]
fn tiles_that_arrived_decode_while_later_tiles_are_missing() {
    let source = gray12();
    let (tile_w, tile_h) = (48, 36);
    let codestream = encode(
        &source,
        &options(
            J2kBlockCodingMode::HighThroughput,
            J2kProgressionOrder::Rpcl,
        )
        .with_max_decomposition_levels(Some(3))
        .with_tile_size(Some((tile_w, tile_h)))
        .with_tile_part_packet_limit(Some(4))
        .with_marker_segments(&[J2kMarkerSegment::Tlm]),
    );
    let first_tile = Rect {
        x: 0,
        y: 0,
        w: tile_w,
        h: tile_h,
    };
    let last_tile = Rect {
        x: tile_w,
        y: tile_h,
        w: WIDTH - tile_w,
        h: HEIGHT - tile_h,
    };
    let mut full = J2kDecoder::new(&codestream).expect("complete");
    let first_reference = decode_at(&mut full, source.format, first_tile, 0).expect("tile");

    let mut checked = false;
    for len in prefix_lengths(codestream.len()) {
        let Ok(mut decoder) = J2kDecoder::new_with_settings(&codestream[..len], partial()) else {
            continue;
        };
        let completeness = decoder.codestream_completeness().expect("completeness");
        let tiles = completeness.tile_min_exact_reduction();
        assert_eq!(tiles.len(), 4);
        if tiles[0] == Some(0) && tiles[3] != Some(0) {
            assert_ne!(completeness.min_exact_reduction(), Some(0));
            let samples = decode_at(&mut decoder, source.format, first_tile, 0)
                .unwrap_or_else(|error| panic!("prefix {len}: first tile: {error}"));
            assert_eq!(samples, first_reference, "prefix {len}");
            let refused = decode_at(&mut decoder, source.format, last_tile, 0);
            assert!(
                matches!(refused, Err(J2kError::IncompleteCodestream)),
                "prefix {len}: last tile: {refused:?}"
            );
            checked = true;
        }
    }
    assert!(checked, "no prefix held the first tile without the last");
}

#[test]
fn strict_decoding_still_rejects_a_cut_off_codestream() {
    let source = gray12();
    let codestream = encode(
        &source,
        &options(
            J2kBlockCodingMode::HighThroughput,
            J2kProgressionOrder::Rpcl,
        ),
    );
    let prefix = &codestream[..codestream.len() * 2 / 3];
    if let Ok(mut decoder) = J2kDecoder::new(prefix) {
        assert!(decode_at(&mut decoder, source.format, whole_image(), LEVELS).is_err());
        assert!(decoder.codestream_completeness().is_err());
    }
}

#[test]
fn partial_input_is_never_a_passthrough_candidate() {
    let source = gray12();
    let codestream = encode(
        &source,
        &options(
            J2kBlockCodingMode::HighThroughput,
            J2kProgressionOrder::Rpcl,
        ),
    );
    let view = j2k::J2kView::parse_with_settings(&codestream, partial()).expect("view");
    assert!(view.passthrough_candidate().is_none());
    let view = j2k::J2kView::parse(&codestream).expect("view");
    assert!(view.passthrough_candidate().is_some());
}

#[derive(Default)]
struct CollectRows {
    rows: Vec<u16>,
}

impl j2k_core::RowSink<u16> for CollectRows {
    type Error = J2kError;

    fn write_row(&mut self, _y: u32, row: &[u16]) -> Result<(), Self::Error> {
        self.rows.extend_from_slice(row);
        Ok(())
    }
}

#[test]
fn every_full_resolution_decode_refuses_missing_packets() {
    let source = gray12();
    let codestream = encode(
        &source,
        &options(
            J2kBlockCodingMode::HighThroughput,
            J2kProgressionOrder::Rpcl,
        ),
    );
    let references = references(&codestream, source.format);
    let (len, reduction) = prefix_lengths(codestream.len())
        .into_iter()
        .find_map(|len| {
            let mut decoder = J2kDecoder::new_with_settings(&codestream[..len], partial()).ok()?;
            let reduction = decoder
                .codestream_completeness()
                .ok()?
                .min_exact_reduction()?;
            (reduction == 2).then_some((len, reduction))
        })
        .expect("a prefix that decodes at reduction 2");
    let prefix = &codestream[..len];
    let open = || J2kDecoder::new_with_settings(prefix, partial()).expect("decoder");
    let incomplete = |result: Result<(), J2kError>, what: &str| {
        assert!(
            matches!(result, Err(J2kError::IncompleteCodestream)),
            "{what}: {result:?}"
        );
    };

    let mut out = vec![0_u8; (WIDTH * HEIGHT * 2) as usize];
    incomplete(
        open()
            .decode_into(&mut out, WIDTH as usize * 2, PixelFormat::Gray16)
            .map(drop),
        "decode_into",
    );
    incomplete(open().decode_components().map(drop), "decode_components");
    incomplete(
        open().decode_native_components().map(drop),
        "decode_native_components",
    );
    incomplete(open().decode_srgb8().map(drop), "decode_srgb8");
    let rows = open().decode_rows_u16_bounded(
        &mut CollectRows::default(),
        j2k::J2kRowDecodeOptions::new(8),
    );
    assert!(
        matches!(
            rows,
            Err(j2k_core::DecodeRowsError::Decode(
                J2kError::IncompleteCodestream
            ))
        ),
        "decode_rows_u16_bounded: {rows:?}"
    );
    incomplete(
        open()
            .decode_native_components_at_reduction(reduction - 1)
            .map(drop),
        "decode_native_components_at_reduction",
    );

    let native = open()
        .decode_native_components_at_reduction(reduction)
        .expect("native components at the reported reduction");
    assert_eq!(native.planes()[0].bytes_per_sample(), 2);
    assert_eq!(
        native.planes()[0].data(),
        references[usize::from(reduction)]
    );
}

#[test]
fn partial_batch_preparation_preserves_the_available_codestream_range() {
    use j2k::{prepare_batch, BatchDecodeOptions, EncodedImage};
    use std::sync::Arc;

    for (mode, wrap) in [
        (J2kBlockCodingMode::Classic, J2kFileWrapOptions::jp2()),
        (
            J2kBlockCodingMode::HighThroughput,
            J2kFileWrapOptions::jph(),
        ),
    ] {
        let stream = encode(&gray12(), &options(mode, J2kProgressionOrder::Rpcl));
        let file = wrap_j2k_codestream(&stream, wrap).expect("wrapped image");
        let cut = Arc::<[u8]>::from(&file[..file.len() - 3]);
        let mut batch = BatchDecodeOptions::default();
        batch.settings = DecodeSettings::strict().with_partial_codestream(true);
        let prepared = prepare_batch(
            vec![EncodedImage::operation_source(Arc::clone(&cut))],
            batch,
        )
        .unwrap();
        assert_eq!(prepared.errors(), []);
        let range = prepared.groups()[0].images()[0].codestream_range();
        assert_eq!(
            &cut[range.offset..range.offset + range.length],
            &stream[..stream.len() - 3]
        );
        let strict = prepare_batch(
            vec![EncodedImage::operation_source(cut)],
            BatchDecodeOptions::default(),
        )
        .unwrap();
        assert_eq!(strict.errors().len(), 1);
    }
}

macro_rules! missing_tiles_fixture {
    ($name:literal) => {
        include_bytes!(concat!(
            "../../j2k-test-support/fixtures/missing_tiles/",
            $name
        ))
    };
}

const TWELVE_TILES: &[u8] = missing_tiles_fixture!("sound.j2k");

fn decode_rgb8(codestream: &[u8], settings: DecodeSettings) -> Result<Vec<u8>, J2kError> {
    let mut decoder = J2kDecoder::new_with_settings(codestream, settings)?;
    let (width, height) = decoder.info().dimensions;
    let row = width as usize * 3;
    let mut out = vec![0_u8; row * height as usize];
    decoder.decode_into(&mut out, row, PixelFormat::Rgb8)?;
    Ok(out)
}

/// The tiles that lack packets, which every decoder reports alike.
fn incomplete_tiles(codestream: &[u8]) -> Vec<(usize, Option<u8>)> {
    j2k::J2kView::parse(codestream).expect("the main header is sound");
    let reports = [
        DecodeSettings::strict(),
        DecodeSettings::lenient(),
        partial(),
    ]
    .map(|settings| {
        J2kDecoder::new_with_settings(codestream, settings)
            .and_then(|mut decoder| decoder.codestream_completeness())
            .expect("completeness")
    });
    let [report, ..] = &reports;
    assert!(reports.iter().all(|other| other == report));
    let tiles: Vec<_> = report
        .tile_min_exact_reduction()
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, reduction)| reduction != Some(0))
        .collect();
    assert_eq!(report.is_complete(), tiles.is_empty());
    assert_eq!(report.min_exact_reduction() == Some(0), tiles.is_empty());
    tiles
}

fn assert_refused_for_missing_packets(codestream: &[u8], what: &str) {
    for settings in [DecodeSettings::strict(), DecodeSettings::lenient()] {
        let refused = decode_rgb8(codestream, settings);
        assert!(
            matches!(refused, Err(J2kError::NativeDecode { .. })),
            "{what}: {refused:?}"
        );
    }
    let refused = decode_rgb8(codestream, partial());
    assert!(
        matches!(refused, Err(J2kError::IncompleteCodestream)),
        "{what}: {refused:?}"
    );
}

/// A codestream that ends with EOC used to count as complete, and its missing
/// tiles decoded to mid-gray (issue #502).
#[test]
fn tiles_without_packets_are_reported_and_refused() {
    let whole = decode_rgb8(TWELVE_TILES, DecodeSettings::strict()).expect("sound");
    assert_eq!(incomplete_tiles(TWELVE_TILES), []);
    assert_eq!(decode_rgb8(TWELVE_TILES, partial()).expect("sound"), whole);

    let first_tile = Rect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let sample = |codestream| {
        let mut decoder = J2kDecoder::new_with_settings(codestream, partial()).expect("decoder");
        decode_at(&mut decoder, PixelFormat::Rgb8, first_tile, 0)
    };
    for (name, codestream, missing) in [
        (
            "one absent",
            &missing_tiles_fixture!("one_absent.j2k")[..],
            &[5][..],
        ),
        (
            "six absent",
            missing_tiles_fixture!("six_absent.j2k"),
            &[1, 3, 5, 7, 9, 11],
        ),
        (
            "one emptied",
            missing_tiles_fixture!("one_emptied.j2k"),
            &[5],
        ),
        (
            "one without packets in PPM",
            missing_tiles_fixture!("ppm_one_without_packets.j2k"),
            &[5],
        ),
    ] {
        let expected: Vec<_> = missing.iter().map(|&tile| (tile, None)).collect();
        assert_eq!(incomplete_tiles(codestream), expected, "{name}");
        assert_refused_for_missing_packets(codestream, name);
        sample(codestream).unwrap_or_else(|error| panic!("{name}: the first tile: {error}"));
    }
    assert_eq!(
        sample(missing_tiles_fixture!("six_absent.j2k")).expect("first tile"),
        sample(TWELVE_TILES).expect("first tile")
    );
}

#[test]
fn a_thousand_tiles_without_packets_are_reported_and_refused() {
    let codestream = include_bytes!("../fuzz/corpus/decode_fuzz/empty_tiles_1024_thumbnail.j2c");
    let tiles = incomplete_tiles(codestream);
    assert_eq!(tiles.len(), 1024);
    assert_eq!(tiles[0], (0, None));
    // This tile has no samples at the lowest resolution, so it lacks none.
    assert_eq!(tiles[1], (1, Some(12)));

    let corner = Rect {
        x: 0,
        y: 0,
        w: 64,
        h: 64,
    };
    let mut decoder = J2kDecoder::new(codestream).expect("decoder");
    let refused = decode_at(&mut decoder, PixelFormat::Gray8, corner, 0);
    assert!(
        matches!(refused, Err(J2kError::NativeDecode { .. })),
        "{refused:?}"
    );
}

/// With PPM an empty packet leaves nothing in the tile-part, not even a header.
#[test]
fn empty_packets_are_not_missing() {
    for codestream in [
        &missing_tiles_fixture!("empty_packets.j2k")[..],
        missing_tiles_fixture!("ppm_empty_packets.j2k"),
    ] {
        assert_eq!(incomplete_tiles(codestream), []);
        for settings in [DecodeSettings::strict(), partial()] {
            let samples = decode_rgb8(codestream, settings).expect("empty packets");
            assert!(samples.iter().all(|&sample| sample == 128));
        }
    }
}

struct TilePart {
    tile: u16,
    bytes: Vec<u8>,
}

fn split_tile_parts(codestream: &[u8]) -> (Vec<u8>, Vec<TilePart>) {
    let be16 = |at: usize| u16::from_be_bytes([codestream[at], codestream[at + 1]]);
    let mut at = 2;
    while be16(at) != 0xff90 {
        at += 2 + usize::from(be16(at + 2));
    }
    let header = codestream[..at].to_vec();
    let mut parts = Vec::new();
    while be16(at) == 0xff90 {
        let length = u32::from_be_bytes(codestream[at + 6..at + 10].try_into().unwrap());
        let end = at + length as usize;
        parts.push(TilePart {
            tile: be16(at + 4),
            bytes: codestream[at..end].to_vec(),
        });
        at = end;
    }
    assert_eq!(be16(at), 0xffd9);
    (header, parts)
}

fn join_tile_parts(header: &[u8], parts: &[TilePart]) -> Vec<u8> {
    let parts = parts.iter().flat_map(|part| part.bytes.iter().copied());
    let header = header.iter().copied();
    header.chain(parts).chain([0xff, 0xd9]).collect()
}

fn encode_tiles(options: &J2kLosslessEncodeOptions) -> Vec<u8> {
    let options = options
        .with_max_decomposition_levels(Some(2))
        .with_tile_size(Some((48, 36)));
    encode(&rgb8(), &options)
}

/// The packet headers in PPM or the lengths in PLT say that the tile has data.
#[test]
fn an_emptied_tile_part_is_reported_when_its_packets_are_listed_elsewhere() {
    let base = options(J2kBlockCodingMode::Classic, J2kProgressionOrder::Lrcp);
    for marker in [
        J2kMarkerSegment::Ppm,
        J2kMarkerSegment::Ppt,
        J2kMarkerSegment::Plt,
    ] {
        let codestream = encode_tiles(&base.with_marker_segments(&[marker]));
        assert_eq!(incomplete_tiles(&codestream), [], "{marker:?}");
        let (header, mut parts) = split_tile_parts(&codestream);
        let part = &mut parts[2];
        assert_eq!(part.tile, 2);
        let sod = part
            .bytes
            .windows(2)
            .position(|bytes| bytes == [0xff, 0x93])
            .expect("SOD");
        part.bytes.truncate(sod + 2);
        let length = u32::try_from(sod + 2).unwrap();
        part.bytes[6..10].copy_from_slice(&length.to_be_bytes());

        let emptied = join_tile_parts(&header, &parts);
        assert_eq!(incomplete_tiles(&emptied), [(2, None)], "{marker:?}");
        assert_refused_for_missing_packets(&emptied, &format!("{marker:?}"));
    }
}

#[test]
fn a_missing_final_tile_part_is_reported_and_a_declared_count_is_enforced() {
    // LRCP with one layer: each tile-part holds one resolution.
    let codestream = encode_tiles(
        &options(J2kBlockCodingMode::Classic, J2kProgressionOrder::Lrcp)
            .with_tile_part_packet_limit(Some(3)),
    );
    let (header, mut parts) = split_tile_parts(&codestream);
    assert_eq!(parts.len(), 12);
    let last = parts
        .iter()
        .rposition(|part| part.tile == 1)
        .expect("tile 1");
    parts.remove(last);
    parts.iter_mut().find(|part| part.tile == 1).unwrap().bytes[11] = 0;
    let cut = join_tile_parts(&header, &parts);

    assert_eq!(incomplete_tiles(&cut), [(1, Some(1))]);
    assert_refused_for_missing_packets(&cut, "missing declared last tile-part");
    let half_size = |codestream| {
        let mut decoder = J2kDecoder::new_with_settings(codestream, partial()).expect("decoder");
        decode_at(&mut decoder, PixelFormat::Rgb8, whole_image(), 1).expect("half size")
    };
    assert_eq!(half_size(&cut), half_size(&codestream));

    for part in parts.iter_mut().filter(|part| part.tile == 1) {
        part.bytes[11] = 0;
    }
    let unknown = join_tile_parts(&header, &parts);
    assert_eq!(incomplete_tiles(&unknown), [(1, Some(1))]);
    decode_rgb8(&unknown, DecodeSettings::strict()).expect("no declared count");
}

#[test]
fn only_consecutive_tile_parts_can_supply_packets() {
    let codestream = encode_tiles(
        &options(J2kBlockCodingMode::Classic, J2kProgressionOrder::Lrcp)
            .with_tile_part_packet_limit(Some(3)),
    );
    let (header, mut parts) = split_tile_parts(&codestream);
    parts.sort_by_key(|part| part.bytes[10]);
    for part in &mut parts {
        part.bytes[11] = 0;
    }
    let interleaved = join_tile_parts(&header, &parts);
    assert_eq!(incomplete_tiles(&interleaved), []);
    assert_eq!(
        decode_rgb8(&interleaved, DecodeSettings::strict()).unwrap(),
        rgb8().bytes
    );
    let mut repeated = interleaved[..interleaved.len() - 2].to_vec();
    repeated.extend_from_slice(&parts.last().unwrap().bytes);
    repeated.extend([0xff, 0xd9]);
    for settings in [DecodeSettings::strict(), DecodeSettings::lenient()] {
        assert!(matches!(
            decode_rgb8(&repeated, settings),
            Err(J2kError::NativeDecode { .. })
        ));
    }

    let reduced = |bytes: &[u8], reduction| {
        let mut decoder = J2kDecoder::new_with_settings(bytes, partial())?;
        decode_at(&mut decoder, PixelFormat::Rgb8, whole_image(), reduction)
    };
    let quarter = reduced(&codestream, 2).unwrap();
    let (first, others): (Vec<_>, Vec<_>) = parts.into_iter().partition(|part| part.tile == 0);
    let tail = join_tile_parts(&[], &others);
    for (case, order, bound) in [
        ("missing first", &[1_usize, 2][..], None),
        ("gap", &[0, 2], Some(2)),
        ("swapped", &[0, 2, 1], Some(2)),
        ("repeated", &[0, 0, 1, 2], Some(2)),
    ] {
        let mut edited = header.clone();
        for &index in order {
            edited.extend_from_slice(&first[index].bytes);
        }
        edited.extend_from_slice(&tail);
        assert_eq!(incomplete_tiles(&edited), [(0, bound)], "{case}");
        assert_refused_for_missing_packets(&edited, case);
        for bytes in [&edited[..], &edited[..edited.len() - 2]] {
            assert!(
                matches!(reduced(bytes, 1), Err(J2kError::IncompleteCodestream)),
                "{case}"
            );
            if bound.is_some() {
                assert_eq!(reduced(bytes, 2).unwrap(), quarter, "{case}");
            }
        }
    }
}

#[test]
fn a_ppm_gap_can_invalidate_an_interleaved_tile_already_read() {
    let mut source = rgb8();
    for row in source.bytes.as_chunks_mut::<{ WIDTH as usize * 3 }>().0 {
        let (left, right) = row.split_at_mut(WIDTH as usize * 3 / 2);
        left.fill(29);
        right.fill(91);
    }
    let opts = options(J2kBlockCodingMode::Classic, J2kProgressionOrder::Lrcp)
        .with_max_decomposition_levels(Some(2))
        .with_tile_size(Some((WIDTH / 2, HEIGHT)))
        .with_tile_part_packet_limit(Some(3))
        .with_marker_segments(&[J2kMarkerSegment::Ppm]);
    let (mut header, mut parts) = split_tile_parts(&encode(&source, &opts));

    // WHY: In A0 A1 B0 A2 B1 B2, dropping A1 pairs B0 with A1's empty
    // packet headers before A2 reveals the gap.
    let mut at = header.windows(2).position(|m| m == [0xff, 0x60]).unwrap() + 5;
    let [_, _, a2, b0] = std::array::from_fn(|_| {
        let start = at;
        at += 4 + u32::from_be_bytes(header[at..at + 4].try_into().unwrap()) as usize;
        start..at
    });
    header[a2.start..b0.end].rotate_left(a2.len());
    parts.swap(2, 3);
    let intact = join_tile_parts(&header, &parts);
    assert_eq!(
        decode_rgb8(&intact, DecodeSettings::strict()).unwrap(),
        source.bytes
    );

    let right = Rect {
        x: WIDTH / 2,
        y: 0,
        w: WIDTH / 2,
        h: HEIGHT,
    };
    let reduced = |bytes: &[u8]| {
        let mut decoder = J2kDecoder::new_with_settings(bytes, partial())?;
        decode_at(&mut decoder, PixelFormat::Rgb8, right, 2)
    };
    let pixels = (right.w >> 2) * (right.h >> 2);
    assert_eq!(reduced(&intact).unwrap(), vec![91; pixels as usize * 3]);

    let short = join_tile_parts(&header, &parts[..parts.len() - 1]);
    assert_eq!(incomplete_tiles(&short), [(0, None), (1, None)]);
    assert_refused_for_missing_packets(&short, "missing final PPM tile-part");

    parts.remove(1);
    let cut = join_tile_parts(&header, &parts);
    for bytes in [&cut[..], &cut[..cut.len() - 2]] {
        assert!(matches!(
            reduced(bytes),
            Err(J2kError::IncompleteCodestream)
        ));
    }
    assert_eq!(incomplete_tiles(&cut), [(0, None), (1, None)]);
    assert_refused_for_missing_packets(&cut, "interleaved PPM gap");
}

#[test]
fn a_gap_invalidates_main_header_packets_for_every_tile() {
    let (header, mut parts) = split_tile_parts(missing_tiles_fixture!("ppm_empty_packets.j2k"));
    parts[10].bytes[10] = 1;
    let cut = join_tile_parts(&header, &parts);
    let expected: Vec<_> = (0..parts.len()).map(|tile| (tile, None)).collect();
    assert_eq!(incomplete_tiles(&cut), expected);
    assert_refused_for_missing_packets(&cut, "PPM after a gap");
}

/// Every other column has a sample, so the tile at x = 1 has none and needs no
/// packet.
#[test]
fn a_tile_without_samples_lacks_nothing() {
    let mut header = vec![0xff, 0x4f, 0xff, 0x51, 0, 41, 0, 0];
    for field in [3_u32, 1, 0, 0, 1, 1, 0, 0] {
        header.extend(field.to_be_bytes());
    }
    header.extend([0, 1, 7, 2, 1]);
    header.extend([0xff, 0x52, 0, 12, 0, 0, 0, 1, 0, 0, 4, 4, 0, 1]);
    header.extend([0xff, 0x5c, 0, 4, 0x40, 0x40]);
    let part = |tile: u8| TilePart {
        tile: u16::from(tile),
        bytes: vec![0xff, 0x90, 0, 10, 0, tile, 0, 0, 0, 15, 0, 1, 0xff, 0x93, 0],
    };
    let codestream = join_tile_parts(&header, &[part(0), part(2)]);
    assert_eq!(incomplete_tiles(&codestream), []);
    let mut decoder = J2kDecoder::new(&codestream).expect("decoder");
    let samples = decoder.decode_native_components().expect("two samples");
    assert_eq!(samples.planes()[0].data(), [128, 128]);

    let codestream = join_tile_parts(&header, &[part(0)]);
    assert_eq!(incomplete_tiles(&codestream), [(2, None)]);
}
