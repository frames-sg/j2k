// SPDX-License-Identifier: MIT OR Apache-2.0

//! Each malformed main header gets the inspection error that names its
//! fault, at the offset of the segment at fault.

use alloc::{format, string::String, vec, vec::Vec};

use super::agreement_tests::{
    cap, cod, cod_with, codestream, many_plm_segments, many_ppm_segments, poc, qcc, qcd, segment,
    siz, siz_with, valid,
};
use super::{inspect_j2k_codestream_header, resource_error, J2kCodestreamHeaderError as E};
use crate::error::{DecodeError, DecodingError, MarkerError, ValidationError};

/// The offset of segment `index` of `segments` in `codestream(segments)`.
fn marker_at(segments: &[Vec<u8>], index: usize) -> usize {
    2 + segments[..index].iter().map(Vec::len).sum::<usize>()
}

/// The offset of the length field of segment `index`.
fn length_at(segments: &[Vec<u8>], index: usize) -> usize {
    marker_at(segments, index) + 2
}

const MALFORMED: &str = "marker segment is malformed";
const STEPS: &str = "QCD or QCC lacks step sizes for the decomposition levels";
const PLM: &str = "PLM segments do not list whole packet lengths for each tile-part";
const PPM: &str = "PPM segments are out of sequence, or a packet header runs past them";

/// Headers whose fault is a misplaced, unknown or unsupported marker, or a
/// missing one.
fn marker_cases() -> Vec<(&'static str, Vec<u8>, E)> {
    let second_siz = vec![siz(), cod(), siz(), qcd()];
    let plt = vec![siz(), cod(), qcd(), segment(0x58, &[0, 5])];
    let mut zero_byte = codestream(&[siz(), cod(), qcd()]);
    let after_siz = marker_at(&[siz()], 1);
    zero_byte.insert(after_siz, 0);
    let mut eoc = codestream(&[siz(), cod(), qcd()]);
    let sot = eoc.len() - 16;
    eoc.truncate(sot);
    eoc.extend_from_slice(&[0xFF, 0xD9]);
    let mut ffff = codestream(&[siz(), cod(), qcd()]);
    ffff.splice(after_siz..after_siz, [0xFF, 0xFF]);
    let mut ff10 = codestream(&[siz(), cod(), qcd()]);
    ff10.splice(after_siz..after_siz, [0xFF, 0x10, 0x00, 0x02]);
    vec![
        (
            "a first byte that is not 0xFF",
            [&[0x00, 0x4F][..], &valid()[2..]].concat(),
            E::InvalidMarker {
                offset: 0,
                marker: 0x00,
            },
        ),
        (
            "SIZ where SOC must be",
            valid()[2..].to_vec(),
            E::InvalidMarker {
                offset: 0,
                marker: 0x51,
            },
        ),
        (
            "FFFF in the main header",
            ffff,
            E::InvalidMarker {
                offset: after_siz,
                marker: 0xFF,
            },
        ),
        (
            "FF10 in the main header",
            ff10,
            E::InvalidMarker {
                offset: after_siz,
                marker: 0x10,
            },
        ),
        (
            "second SIZ",
            codestream(&second_siz),
            E::InvalidMarker {
                offset: marker_at(&second_siz, 2),
                marker: 0x51,
            },
        ),
        (
            "PLT in the main header",
            codestream(&plt),
            E::InvalidMarker {
                offset: marker_at(&plt, 3),
                marker: 0x58,
            },
        ),
        (
            "Part 2 MCT marker",
            codestream(&[siz(), cod(), qcd(), segment(0x74, &[0, 0])]),
            E::Unsupported {
                what: "main header holds a marker outside ITU-T T.800 and T.814",
            },
        ),
        (
            "explicit ROI",
            codestream(&[siz(), cod(), qcd(), segment(0x5E, &[0, 1, 3])]),
            E::Unsupported {
                what: "explicit ROI coding",
            },
        ),
        (
            "a byte that starts no marker",
            zero_byte,
            E::InvalidMarker {
                offset: after_siz,
                marker: 0,
            },
        ),
        (
            "missing COD",
            codestream(&[siz(), qcd()]),
            E::MissingRequiredMarker { marker: "COD" },
        ),
        (
            "SOC then COD",
            codestream(&[cod(), siz(), qcd()]),
            E::MissingRequiredMarker { marker: "SIZ" },
        ),
        (
            "EOC ends the main header",
            eoc,
            E::MissingRequiredMarker { marker: "SOT" },
        ),
    ]
}

/// Headers with a malformed segment, reported at that segment.
fn segment_cases() -> Vec<(&'static str, Vec<u8>, E)> {
    let short_poc = vec![siz(), cod(), qcd(), segment(0x5F, &[0, 0, 0, 1, 3, 3])];
    let bad_qcc = vec![siz(), cod(), qcd(), qcc(5, 7)];
    let short_rgn = vec![siz(), cod(), qcd(), segment(0x5E, &[0, 0])];
    let short_crg = vec![siz(), cod(), qcd(), segment(0x63, &[0; 4])];
    let ppm_257 = many_ppm_segments(257);
    let plm_257_segments = many_plm_segments(257);
    let mut siz_tile_zero = siz();
    siz_tile_zero[4 + 18..4 + 22].fill(0);
    let mut siz_only = vec![0xFF, 0x4F];
    siz_only.extend_from_slice(&siz_tile_zero);
    vec![
        (
            "POC length not a whole number of changes",
            codestream(&short_poc),
            E::InvalidSegment {
                offset: length_at(&short_poc, 3),
                what: MALFORMED,
            },
        ),
        (
            "QCC for a missing component",
            codestream(&bad_qcc),
            E::InvalidSegment {
                offset: length_at(&bad_qcc, 3),
                what: MALFORMED,
            },
        ),
        (
            "RGN too short",
            codestream(&short_rgn),
            E::InvalidSegment {
                offset: length_at(&short_rgn, 3),
                what: MALFORMED,
            },
        ),
        (
            "CRG for one component of three",
            codestream(&short_crg),
            E::InvalidSegment {
                offset: length_at(&short_crg, 3),
                what: MALFORMED,
            },
        ),
        (
            "a 257th PPM segment",
            codestream(&ppm_257),
            E::InvalidSegment {
                offset: length_at(&ppm_257, 3 + 256),
                what: MALFORMED,
            },
        ),
        (
            "a 257th PLM segment",
            codestream(&plm_257_segments),
            E::InvalidSegment {
                offset: length_at(&plm_257_segments, 3 + 256),
                what: MALFORMED,
            },
        ),
        (
            "COD outside the tables",
            codestream(&[siz(), cod_with(1, 5), qcd()]),
            E::InvalidCod {
                what: "COD segment is outside ITU-T T.800 Tables A.12 to A.21",
            },
        ),
        (
            "a complete SIZ with no tile size, then the end of the input",
            siz_only,
            E::InvalidSiz {
                what: "image or tile geometry is outside the reference grid, or the image has no samples",
            },
        ),
        (
            "reserved CAP mode",
            codestream(&[siz(), cap(0x4000), cod(), qcd()]),
            E::InvalidCap {
                what: "CAP reserved HT mode",
            },
        ),
        (
            "Rsiz Part 15 bit without CAP",
            codestream(&[siz_with(0x4000, &[(0x07, 1, 1); 3]), cod(), qcd()]),
            E::InvalidCap {
                what: "SIZ advertises Part 15 without Pcap15",
            },
        ),
        (
            "CPF without CAP",
            codestream(&[siz(), cod(), qcd(), segment(0x59, &[0, 1])]),
            E::InvalidCpf {
                what: "CPF is present without Part 15 capabilities",
            },
        ),
    ]
}

/// Headers whose segments disagree with each other, reported at the segment
/// the check stopped in.
fn series_cases() -> Vec<(&'static str, Vec<u8>, E)> {
    let thin_qcd = vec![siz(), cod(), segment(0x5C, &[0x40, 0x48, 0x50]), poc()];
    let short_component_qcc = vec![siz(), qcc(1, 3), cod(), qcd()];
    let ppm_gap = vec![
        siz(),
        cod(),
        qcd(),
        segment(0x60, &[0, 0, 0, 0, 0]),
        segment(0x60, &[2, 0, 0, 0, 0]),
    ];
    let ppm_past = vec![
        siz(),
        cod(),
        qcd(),
        segment(0x60, &[1, 1, 2]),
        segment(0x60, &[0, 0, 0, 0, 9]),
    ];
    let plm_open = vec![
        siz(),
        cod(),
        qcd(),
        segment(0x57, &[1, 0x06]),
        segment(0x57, &[0, 3, 0x05]),
    ];
    let plm_split = vec![
        siz(),
        cod(),
        qcd(),
        segment(0x57, &[0, 2, 0x85]),
        segment(0x57, &[1, 0x06]),
    ];
    vec![
        (
            "QCD too short for COD's levels",
            codestream(&thin_qcd),
            E::InvalidSegment {
                offset: length_at(&thin_qcd, 2),
                what: STEPS,
            },
        ),
        (
            "QCC too short for its component's levels",
            codestream(&short_component_qcc),
            E::InvalidSegment {
                offset: length_at(&short_component_qcc, 1),
                what: STEPS,
            },
        ),
        (
            "PPM without Zppm 1",
            codestream(&ppm_gap),
            E::InvalidSegment {
                offset: length_at(&ppm_gap, 4),
                what: PPM,
            },
        ),
        (
            "PPM packet header past the last segment",
            codestream(&ppm_past),
            E::InvalidSegment {
                offset: length_at(&ppm_past, 3),
                what: PPM,
            },
        ),
        (
            "PLM ending inside a tile-part",
            codestream(&plm_open),
            E::InvalidSegment {
                offset: length_at(&plm_open, 3),
                what: PLM,
            },
        ),
        (
            "PLM segment ending inside a packet length",
            codestream(&plm_split),
            E::InvalidSegment {
                offset: length_at(&plm_split, 3),
                what: PLM,
            },
        ),
    ]
}

/// Inputs that end too soon.
fn truncation_cases() -> Vec<(&'static str, Vec<u8>, E)> {
    let segments = [siz(), cod(), qcd()];
    let full = valid();
    let cod_at = marker_at(&segments, 1);
    let qcd_at = marker_at(&segments, 2);
    vec![
        ("one byte", vec![0xFF], E::TooShort { need: 2, have: 1 }),
        (
            "inside SIZ",
            full[..20].to_vec(),
            E::TruncatedAt {
                offset: 4,
                segment: "SIZ",
            },
        ),
        (
            "inside COD",
            full[..cod_at + 7].to_vec(),
            E::TruncatedAt {
                offset: cod_at + 2,
                segment: "COD",
            },
        ),
        (
            "after COD's marker",
            full[..cod_at + 2].to_vec(),
            E::TruncatedAt {
                offset: cod_at + 2,
                segment: "COD",
            },
        ),
        (
            "after a complete segment",
            full[..qcd_at].to_vec(),
            E::TruncatedAt {
                offset: qcd_at,
                segment: "marker",
            },
        ),
    ]
}

#[test]
fn malformed_main_headers_get_the_error_for_their_fault() {
    let mismatches: Vec<String> = marker_cases()
        .into_iter()
        .chain(segment_cases())
        .chain(series_cases())
        .chain(truncation_cases())
        .filter_map(|(label, bytes, expected)| {
            let inspected = inspect_j2k_codestream_header(&bytes);
            (inspected != Err(expected))
                .then(|| format!("{label}: {inspected:?}, expected {expected:?}"))
        })
        .collect();
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}

#[test]
fn memory_limits_and_allocation_failures_are_allocation_errors() {
    for (error, bytes) in [
        (
            DecodeError::AllocationTooLarge {
                what: "header",
                requested: 7,
                cap: 4,
            },
            Some(7),
        ),
        (
            DecodeError::HostAllocationFailed {
                what: "header",
                bytes: 9,
            },
            Some(9),
        ),
        (ValidationError::ImageTooLarge.into(), Some(0)),
        (DecodingError::HostAllocationFailed.into(), Some(0)),
        (MarkerError::ParseFailure("QCD").into(), None),
    ] {
        assert_eq!(
            resource_error(error),
            bytes.map(|bytes| E::HostAllocationFailed { bytes }),
            "{error:?}"
        );
    }
}
