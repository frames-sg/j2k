// SPDX-License-Identifier: MIT OR Apache-2.0

//! What reading a header costs in memory does not grow with how many
//! segments it repeats. Main-header inspection holds the component table, a
//! 32-byte entry for each PLM and PPM segment (at most 256 of each, so under
//! 16 KiB of entries each) and little else; a tile-part header's COC and QCC
//! segments take one slot per component however many there are.
//! Allocations are counted by the process-wide allocator of
//! `j2k_alloc_probe`; the tests here take one lock, so nothing else in this
//! binary runs while one measures.

use std::sync::{Mutex, PoisonError};

use j2k_native::{encode, inspect_j2k_codestream_header, DecodeSettings, EncodeOptions, Image};

static MEASURING: Mutex<()> = Mutex::new(());

fn segment(marker: u8, payload: &[u8]) -> Vec<u8> {
    let length = u16::try_from(payload.len() + 2).expect("segment length");
    let mut bytes = vec![0xFF, marker];
    bytes.extend_from_slice(&length.to_be_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

/// SOC, SIZ for a 128x64 image in one tile with three 8-bit components, a
/// two-level reversible COD and its QCD, then `extra`, then a tile part with
/// no packets and EOC.
fn main_header(extra: &[Vec<u8>]) -> Vec<u8> {
    let mut siz = 0_u16.to_be_bytes().to_vec();
    for value in [128_u32, 64, 0, 0, 128, 64, 0, 0] {
        siz.extend_from_slice(&value.to_be_bytes());
    }
    siz.extend_from_slice(&3_u16.to_be_bytes());
    for _ in 0..3 {
        siz.extend_from_slice(&[0x07, 1, 1]);
    }
    let mut bytes = vec![0xFF, 0x4F];
    bytes.extend(segment(0x51, &siz));
    bytes.extend(segment(0x52, &[0, 0, 0, 1, 1, 2, 4, 4, 0, 1]));
    bytes.extend(segment(
        0x5C,
        &[0x40, 0x48, 0x50, 0x50, 0x58, 0x50, 0x50, 0x58],
    ));
    for segment in extra {
        bytes.extend_from_slice(segment);
    }
    bytes.extend_from_slice(&[
        0xFF, 0x90, 0x00, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0E, 0x00, 0x01, 0xFF, 0x93, 0xFF,
        0xD9,
    ]);
    bytes
}

/// Main-header segments near their largest: four POC segments of 9361
/// progression changes, eight PLM segments of 255 tile-parts with 255
/// one-byte packet lengths each, and sixteen PPM segments of 16,000 empty
/// packet headers each.
fn large_segments() -> Vec<Vec<u8>> {
    let mut segments = Vec::new();
    for _ in 0..4 {
        let payload: Vec<u8> = [0, 0, 0, 1, 3, 3, 0].repeat(9361);
        segments.push(segment(0x5F, &payload));
    }
    for index in 0..8 {
        let mut payload = vec![index];
        for _ in 0..255 {
            payload.push(255);
            payload.extend(std::iter::repeat_n(1, 255));
        }
        segments.push(segment(0x57, &payload));
    }
    for index in 0..16 {
        let mut payload = vec![index];
        payload.extend(std::iter::repeat_n(0, 4 * 16_000));
        segments.push(segment(0x60, &payload));
    }
    segments
}

#[test]
fn inspection_memory_does_not_grow_with_poc_plm_and_ppm_segments() {
    let _measuring = MEASURING.lock().unwrap_or_else(PoisonError::into_inner);
    let small = main_header(&[]);
    let large = main_header(&large_segments());

    let (small_header, small_stats) =
        j2k_alloc_probe::measure(|| inspect_j2k_codestream_header(&small));
    let (large_header, large_stats) =
        j2k_alloc_probe::measure(|| inspect_j2k_codestream_header(&large));

    assert_eq!(
        small_header.expect("small header inspects"),
        large_header.expect("large header inspects")
    );
    // All the large header adds is an entry for each of its 8 PLM and 16 PPM
    // segments, under 2 KiB with the lists' doubling.
    assert!(
        large_stats.requested_bytes <= small_stats.requested_bytes + 4096,
        "without the segments: {small_stats:?}; with them: {large_stats:?}"
    );
}

#[test]
fn inspection_memory_is_bounded_with_256_minimal_plm_segments() {
    let _measuring = MEASURING.lock().unwrap_or_else(PoisonError::into_inner);
    let small = main_header(&[]);
    let plm: Vec<Vec<u8>> = (0..=255).map(|index| segment(0x57, &[index])).collect();
    let many = main_header(&plm);

    let (_, small_stats) = j2k_alloc_probe::measure(|| inspect_j2k_codestream_header(&small));
    let (many_header, many_stats) =
        j2k_alloc_probe::measure(|| inspect_j2k_codestream_header(&many));

    many_header.expect("256 PLM segments inspect");
    // 256 entries of 32 bytes in a list that doubles as it grows: about
    // 16 KiB requested in all. Twice that leaves room for what optional
    // features add, and is far below what a list without the cap would ask
    // for.
    assert!(
        many_stats.requested_bytes <= small_stats.requested_bytes + 32 * 1024,
        "without PLM: {small_stats:?}; with 256: {many_stats:?}"
    );
}

/// The offset and length of the main-header segment with `marker`.
fn main_header_segment(codestream: &[u8], marker: u8) -> &[u8] {
    let mut at = 2;
    while codestream[at + 1] != 0x90 {
        let end =
            at + 2 + usize::from(u16::from_be_bytes([codestream[at + 2], codestream[at + 3]]));
        if codestream[at + 1] == marker {
            return &codestream[at..end];
        }
        at = end;
    }
    panic!("missing main-header marker FF{marker:02X}");
}

/// A 64x64 three-component 9/7 codestream whose one tile-part header holds
/// `repeats` COC and QCC segments for component 1 that restate the main
/// header's coding style and quantization.
fn repeated_coc_and_qcc(repeats: usize) -> Vec<u8> {
    let pixels: Vec<u8> = (0..64 * 64 * 3_u32)
        .map(|index| u8::try_from(index * 7 % 251).expect("sample fits u8"))
        .collect();
    let options = EncodeOptions {
        reversible: false,
        use_mct: false,
        num_decomposition_levels: 2,
        ..EncodeOptions::default()
    };
    let mut codestream = encode(&pixels, 64, 64, 3, 8, false, &options).expect("encode");
    let cod = main_header_segment(&codestream, 0x52);
    let mut coc = vec![1, cod[4] & 1];
    coc.extend_from_slice(&cod[9..]);
    let coc = segment(0x53, &coc);
    let mut qcc = vec![1];
    qcc.extend_from_slice(&main_header_segment(&codestream, 0x5C)[4..]);
    let qcc = segment(0x5D, &qcc);
    let segments = [coc, qcc].concat().repeat(repeats);

    let sot = codestream
        .windows(2)
        .position(|window| window == [0xFF, 0x90])
        .expect("SOT");
    codestream.splice(sot + 12..sot + 12, segments.iter().copied());
    let psot = u32::from_be_bytes(codestream[sot + 6..sot + 10].try_into().expect("Psot"));
    let grown = psot + u32::try_from(segments.len()).expect("segments fit Psot");
    codestream[sot + 6..sot + 10].copy_from_slice(&grown.to_be_bytes());
    codestream
}

/// The most bytes live at once while `operation` runs, beyond those live
/// before it.
fn peak_during<R>(operation: impl FnOnce() -> R) -> (R, usize) {
    let before = j2k_alloc_probe::reset_peak();
    let result = operation();
    (result, j2k_alloc_probe::peak_bytes() - before)
}

#[test]
fn tile_part_header_memory_does_not_grow_with_repeated_coc_and_qcc() {
    let _measuring = MEASURING.lock().unwrap_or_else(PoisonError::into_inner);
    let few = repeated_coc_and_qcc(10);
    let many = repeated_coc_and_qcc(20_000);
    let few_image = Image::new(&few, &DecodeSettings::default()).expect("few repeats open");
    let many_image = Image::new(&many, &DecodeSettings::default()).expect("many repeats open");

    // Checking completeness parses every tile-part header.
    let (few_complete, few_peak) = peak_during(|| few_image.codestream_completeness());
    let (many_complete, many_peak) = peak_during(|| many_image.codestream_completeness());

    assert_eq!(
        few_complete.expect("few repeats parse"),
        many_complete.expect("many repeats parse")
    );
    assert!(
        many_peak <= few_peak + 4096,
        "peak with 10 repeats: {few_peak} bytes; with 20,000: {many_peak}"
    );
}

#[test]
fn main_header_bounds_packet_marker_storage() {
    let _measuring = MEASURING.lock().unwrap_or_else(PoisonError::into_inner);
    let small = main_header(&[]);
    let mut segments = Vec::new();
    for index in 0..=u8::MAX {
        segments.push(segment(0x57, &[index]));
        segments.push(segment(0x60, &[index]));
    }
    let full = main_header(&segments);
    let open = |bytes| Image::new(bytes, &DecodeSettings::default());
    let (small_image, baseline) = j2k_alloc_probe::measure(|| open(&small));
    small_image.expect("minimal header opens");
    let (image, full_stats) = j2k_alloc_probe::measure(|| open(&full));
    image.expect("all 256 PLM and PPM indexes fit");

    segments.push(segment(0x60, &[0]));
    let excess = main_header(&segments);
    assert!(matches!(
        open(&excess),
        Err(j2k_native::DecodeError::Marker(
            j2k_native::MarkerError::ParseFailure("PPM")
        ))
    ));

    // Two tables of 256 borrowed segments take about 16 KiB on 64-bit
    // platforms. Leave room for table growth and optional features.
    assert!(
        full_stats.requested_bytes <= baseline.requested_bytes + 64 * 1024,
        "minimal header {baseline:?}, full header {full_stats:?}"
    );
}
