// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_native::{DecodeSettings, Image};

fn segment(marker: u8, payload: &[u8]) -> Vec<u8> {
    let length = u16::try_from(payload.len() + 2).expect("segment length");
    let mut bytes = Vec::new();
    bytes.extend([0xFF, marker]);
    bytes.extend_from_slice(&length.to_be_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

/// SOC, SIZ for a 128x64 image in one tile with three 8-bit components, a
/// two-level reversible COD and its QCD, then `extra`, then a tile part with
/// no packets and EOC.
fn main_header(extra: &[Vec<u8>]) -> Vec<u8> {
    let mut siz = Vec::new();
    siz.extend(0_u16.to_be_bytes());
    for value in [128_u32, 64, 0, 0, 128, 64, 0, 0] {
        siz.extend_from_slice(&value.to_be_bytes());
    }
    siz.extend_from_slice(&3_u16.to_be_bytes());
    for _ in 0..3 {
        siz.extend_from_slice(&[0x07, 1, 1]);
    }
    let mut bytes = Vec::new();
    bytes.extend([0xFF, 0x4F]);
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

#[test]
fn main_header_bounds_packet_marker_storage() {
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
