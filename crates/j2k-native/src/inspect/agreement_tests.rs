// SPDX-License-Identifier: MIT OR Apache-2.0

//! Inspection answers as decoding does for the same main header.
//!
//! Each case goes through the inspection functions and [`Image::new`].
//! Either all of them reject it, or they all accept it and inspection reports
//! what the opened image reports: the reference grid, tile grid and count,
//! sampling, first component's precision and resolution levels; and whether
//! it is HTJ2K, by whether `Image::new` opens it in a JPH file.

use alloc::{format, string::String, vec, vec::Vec};

use super::{
    inspect_htj2k_capabilities, inspect_j2k_codestream_header, inspect_j2k_coding_style,
    inspect_j2k_reference_grid, looks_like_j2k_codestream, J2kCodestreamHeaderError,
    J2kCodestreamHeaderMetadata,
};
use crate::{DecodeError, DecodeSettings, FormatError, Image};

pub(super) const SOT_SOD_EOC: [u8; 16] = [
    0xFF, 0x90, 0x00, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0E, 0x00, 0x01, 0xFF, 0x93, 0xFF, 0xD9,
];

/// A marker segment: `marker`, then a length covering `payload`.
pub(super) fn segment(marker: u8, payload: &[u8]) -> Vec<u8> {
    let length = u16::try_from(payload.len() + 2).expect("fixture segment length");
    let mut bytes = vec![0xFF, marker];
    bytes.extend_from_slice(&length.to_be_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

/// A SIZ segment for a 128x64 image in 64x64 tiles with one `(Ssiz, XRsiz,
/// YRsiz)` descriptor per component.
pub(super) fn siz_with(rsiz: u16, components: &[(u8, u8, u8)]) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&rsiz.to_be_bytes());
    for value in [128_u32, 64, 0, 0, 64, 64, 0, 0] {
        payload.extend_from_slice(&value.to_be_bytes());
    }
    let count = u16::try_from(components.len()).expect("fixture component count");
    payload.extend_from_slice(&count.to_be_bytes());
    for &component in components {
        payload.extend_from_slice(&<[u8; 3]>::from(component));
    }
    segment(0x51, &payload)
}

pub(super) fn siz() -> Vec<u8> {
    siz_with(0, &[(0x07, 1, 1); 3])
}

/// The COD payload of a reversible, one-layer, MCT, two-level image with
/// 64x64 classic code-blocks and no precincts.
pub(super) fn cod_payload() -> Vec<u8> {
    vec![0x00, 0x00, 0x00, 0x01, 0x01, 0x02, 0x04, 0x04, 0x00, 0x01]
}

pub(super) fn cod() -> Vec<u8> {
    segment(0x52, &cod_payload())
}

pub(super) fn cod_with(index: usize, value: u8) -> Vec<u8> {
    let mut payload = cod_payload();
    payload[index] = value;
    segment(0x52, &payload)
}

/// A COC for `component` with the given code-block style and transform, two
/// levels and 64x64 code-blocks.
pub(super) fn coc(component: u8, style: u8, transform: u8) -> Vec<u8> {
    segment(0x53, &[component, 0x00, 0x02, 0x04, 0x04, style, transform])
}

/// A QCD without quantization that covers two decomposition levels.
pub(super) fn qcd() -> Vec<u8> {
    segment(0x5C, &[0x40, 0x48, 0x50, 0x50, 0x58, 0x50, 0x50, 0x58])
}

/// A CAP declaring Part 15 with the given `Ccap15`.
pub(super) fn cap(ccap15: u16) -> Vec<u8> {
    let mut payload = 0x0002_0000_u32.to_be_bytes().to_vec();
    payload.extend_from_slice(&ccap15.to_be_bytes());
    segment(0x50, &payload)
}

/// SOC, then `segments`, then a tile part with no packets and EOC.
pub(super) fn codestream(segments: &[Vec<u8>]) -> Vec<u8> {
    let mut bytes = vec![0xFF, 0x4F];
    for segment in segments {
        bytes.extend_from_slice(segment);
    }
    bytes.extend_from_slice(&SOT_SOD_EOC);
    bytes
}

pub(super) fn valid() -> Vec<u8> {
    codestream(&[siz(), cod(), qcd()])
}

/// Main headers both paths accept, and whether each is HTJ2K.
fn accepted_cases() -> Vec<(&'static str, Vec<u8>, bool)> {
    // Lcod 12 where Scod declares precincts: the decoder reads the three
    // precinct bytes that follow the fixed fields.
    let mut understated = segment(0x52, &[0x01, 0, 0, 1, 1, 2, 4, 4, 0, 1, 0x55, 0x55, 0x55]);
    understated[2..4].copy_from_slice(&12_u16.to_be_bytes());
    vec![
        ("valid", valid(), false),
        (
            "gray",
            codestream(&[siz_with(0, &[(0x0B, 1, 1)]), cod_with(4, 0), qcd()]),
            false,
        ),
        (
            "mixed precision",
            codestream(&[siz_with(0, &[(0x07, 1, 1), (0x8B, 1, 1)]), cod(), qcd()]),
            false,
        ),
        (
            "maximum precision",
            codestream(&[siz_with(0, &[(0x25, 1, 1); 3]), cod(), qcd()]),
            false,
        ),
        (
            "MCT byte 2",
            codestream(&[siz(), cod_with(4, 2), qcd()]),
            false,
        ),
        (
            "9/7 COD",
            codestream(&[siz(), cod_with(9, 0), qcd()]),
            false,
        ),
        (
            "9/7 COC on component 2",
            codestream(&[siz(), cod(), coc(2, 0x00, 0), qcd()]),
            false,
        ),
        (
            "HT COC on component 0",
            codestream(&[siz(), cod(), coc(0, 0x40, 1), qcd()]),
            true,
        ),
        (
            "HT COD",
            codestream(&[siz(), cod_with(8, 0x40), qcd()]),
            true,
        ),
        (
            "CAP HtDeclared over classic code-blocks",
            codestream(&[siz(), cap(0x8000), cod(), qcd()]),
            true,
        ),
        (
            "two CODs, the last wins",
            codestream(&[siz(), cod(), cod_with(5, 1), qcd_for_one_level()]),
            false,
        ),
        (
            "reserved FF30 marker before COD",
            codestream(&[siz(), vec![0xFF, 0x30], cod(), qcd()]),
            false,
        ),
        (
            "COM before COD",
            codestream(&[siz(), segment(0x64, &[0, 1, b'x']), cod(), qcd()]),
            false,
        ),
        (
            "Lcod understated over precinct bytes",
            codestream(&[siz(), understated, qcd()]),
            false,
        ),
        (
            "RPCL, three layers, 32x16 code-blocks",
            codestream(&[siz(), segment(0x52, &[0, 2, 0, 3, 1, 2, 3, 2, 0, 1]), qcd()]),
            false,
        ),
    ]
}

/// Main headers both paths accept with a POC, PLM, PPM, TLM, CRG, RGN or QCC
/// segment, none of them HTJ2K.
fn accepted_auxiliary_cases() -> Vec<(&'static str, Vec<u8>, bool)> {
    vec![
        ("POC", codestream(&[siz(), cod(), qcd(), poc()]), false),
        (
            "POC before COD",
            codestream(&[siz(), poc(), cod(), qcd()]),
            false,
        ),
        (
            "PLM",
            codestream(&[siz(), cod(), qcd(), segment(0x57, &[0, 1, 0x05])]),
            false,
        ),
        (
            "PLM continued into the next segment",
            codestream(&[
                siz(),
                cod(),
                qcd(),
                segment(0x57, &[1, 0x06]),
                segment(0x57, &[0, 2, 0x05]),
            ]),
            false,
        ),
        (
            "PPM",
            codestream(&[siz(), cod(), qcd(), segment(0x60, &[0, 0, 0, 0, 0])]),
            false,
        ),
        (
            "TLM",
            codestream(&[
                siz(),
                cod(),
                qcd(),
                segment(0x55, &[0, 0x50, 0, 0, 0, 0, 14]),
            ]),
            false,
        ),
        (
            "CRG",
            codestream(&[siz(), cod(), qcd(), segment(0x63, &[0; 12])]),
            false,
        ),
        (
            "RGN with implicit ROI",
            codestream(&[siz(), cod(), qcd(), segment(0x5E, &[0, 0, 3])]),
            false,
        ),
        ("QCC", codestream(&[siz(), cod(), qcd(), qcc(1, 7)]), false),
        (
            "QCC before QCD",
            codestream(&[siz(), qcc(2, 7), cod(), qcd()]),
            false,
        ),
        (
            "256 PLM segments",
            codestream(&many_plm_segments(256)),
            false,
        ),
    ]
}

/// A POC for three components: resolutions 0 to 3, layer 1, LRCP.
pub(super) fn poc() -> Vec<u8> {
    segment(0x5F, &[0, 0, 0, 1, 3, 3, 0])
}

/// A QCC without quantization for `component`, with `steps` step sizes.
pub(super) fn qcc(component: u8, steps: usize) -> Vec<u8> {
    let mut payload = vec![component, 0x40];
    payload.extend(core::iter::repeat_n(0x48, steps));
    segment(0x5D, &payload)
}

pub(super) fn qcd_for_one_level() -> Vec<u8> {
    segment(0x5C, &[0x40, 0x48, 0x50, 0x50, 0x58])
}

/// Main headers both paths reject.
fn rejected_cases() -> Vec<(&'static str, Vec<u8>)> {
    let mut padded_cod = cod_payload();
    padded_cod.push(0);
    vec![
        (
            "39-bit component",
            codestream(&[siz_with(0, &[(0x26, 1, 1), (0x07, 1, 1)]), cod(), qcd()]),
        ),
        (
            "128-bit component",
            codestream(&[siz_with(0, &[(0x7F, 1, 1)]), cod(), qcd()]),
        ),
        (
            "zero sampling",
            codestream(&[siz_with(0, &[(0x07, 0, 1)]), cod(), qcd()]),
        ),
        (
            "transform byte 2",
            codestream(&[siz(), cod_with(9, 2), qcd()]),
        ),
        (
            "33 decomposition levels",
            codestream(&[siz(), cod_with(5, 33), qcd()]),
        ),
        (
            "255 decomposition levels",
            codestream(&[siz(), cod_with(5, 255), qcd()]),
        ),
        (
            "progression order 5",
            codestream(&[siz(), cod_with(1, 5), qcd()]),
        ),
        (
            "512x128 code-blocks",
            codestream(&[siz(), cod_with(6, 7), qcd()]),
        ),
        ("zero layers", codestream(&[siz(), cod_with(3, 0), qcd()])),
        (
            "Lcod 13 with a pad byte",
            codestream(&[siz(), segment(0x52, &padded_cod), qcd()]),
        ),
        (
            "COM between SOC and SIZ",
            codestream(&[segment(0x64, &[0, 1, b'x']), siz(), cod(), qcd()]),
        ),
        ("second SIZ", codestream(&[siz(), cod(), siz(), qcd()])),
        (
            "unsupported PRF marker",
            codestream(&[siz(), segment(0x56, &[0, 0]), cod(), qcd()]),
        ),
        ("missing COD", codestream(&[siz(), qcd()])),
        (
            "COC for a missing component",
            codestream(&[siz(), cod(), coc(3, 0x00, 1), qcd()]),
        ),
        (
            "QCD too short for the levels",
            codestream(&[siz(), cod(), segment(0x5C, &[0x40, 0x48, 0x50])]),
        ),
        (
            "reserved CAP mode",
            codestream(&[siz(), cap(0x4000), cod(), qcd()]),
        ),
        (
            "Rsiz Part 15 bit without CAP",
            codestream(&[siz_with(0x4000, &[(0x07, 1, 1); 3]), cod(), qcd()]),
        ),
    ]
}

/// Main headers both paths reject for a POC, PLM, PPM, TLM, CRG, RGN or QCC
/// segment.
fn rejected_auxiliary_cases() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        (
            "POC ending before it starts",
            codestream(&[siz(), cod(), qcd(), segment(0x5F, &[0, 0, 0, 1, 3, 0, 0])]),
        ),
        (
            "PLM ending inside a tile-part",
            codestream(&[siz(), cod(), qcd(), segment(0x57, &[0, 3, 0x05])]),
        ),
        (
            "PLM ending inside a packet length",
            codestream(&[siz(), cod(), qcd(), segment(0x57, &[0, 1, 0x85])]),
        ),
        (
            "PPM without Zppm 0",
            codestream(&[siz(), cod(), qcd(), segment(0x60, &[1, 0, 0, 0, 0])]),
        ),
        (
            "PPM packet header past its data",
            codestream(&[siz(), cod(), qcd(), segment(0x60, &[0, 0, 0, 0, 9, 1])]),
        ),
        ("257 PPM segments", codestream(&many_ppm_segments(257))),
        ("257 PLM segments", codestream(&many_plm_segments(257))),
        (
            "TLM with Ltlm 1",
            codestream(&[siz(), cod(), qcd(), vec![0xFF, 0x55, 0x00, 0x01]]),
        ),
        (
            "CRG for one component of three",
            codestream(&[siz(), cod(), qcd(), segment(0x63, &[0; 4])]),
        ),
        (
            "RGN with explicit ROI",
            codestream(&[siz(), cod(), qcd(), segment(0x5E, &[0, 1, 3])]),
        ),
        (
            "QCC for a missing component",
            codestream(&[siz(), cod(), qcd(), qcc(3, 7)]),
        ),
        (
            "QCC too short for the levels",
            codestream(&[siz(), cod(), qcd(), qcc(1, 3)]),
        ),
    ]
}

/// SIZ, COD, QCD and `count` PLM segments, numbered from 0 and wrapping,
/// that list nothing.
pub(super) fn many_plm_segments(count: usize) -> Vec<Vec<u8>> {
    let mut segments = vec![siz(), cod(), qcd()];
    for index in 0..count {
        let zplm = u8::try_from(index % 256).expect("Zplm byte");
        segments.push(segment(0x57, &[zplm]));
    }
    segments
}

/// SIZ, COD, QCD and `count` PPM segments, numbered from 0, of one empty
/// packet header each.
pub(super) fn many_ppm_segments(count: usize) -> Vec<Vec<u8>> {
    let mut segments = vec![siz(), cod(), qcd()];
    for index in 0..count {
        let zppm = u8::try_from(index % 256).expect("Zppm byte");
        segments.push(segment(0x60, &[zppm, 0, 0, 0, 0]));
    }
    segments
}

/// A JPH file holding `codestream`, with the image header that
/// `inspected` gives it.
fn jph_file(codestream: &[u8], inspected: &J2kCodestreamHeaderMetadata) -> Vec<u8> {
    fn push_box(out: &mut Vec<u8>, kind: [u8; 4], payload: &[u8]) {
        let len = u32::try_from(payload.len() + 8).expect("fixture box length");
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&kind);
        out.extend_from_slice(payload);
    }
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&inspected.dimensions.1.to_be_bytes());
    ihdr.extend_from_slice(&inspected.dimensions.0.to_be_bytes());
    ihdr.extend_from_slice(&inspected.components.to_be_bytes());
    ihdr.extend_from_slice(&[0xFF, 7, 0, 0]);
    let bpcc: Vec<u8> = inspected
        .component_info
        .iter()
        .map(|component| (component.bit_depth - 1) | (u8::from(component.signed) << 7))
        .collect();
    let mut main_header = Vec::new();
    push_box(&mut main_header, *b"ihdr", &ihdr);
    push_box(&mut main_header, *b"bpcc", &bpcc);
    let mut file = Vec::new();
    push_box(&mut file, *b"jP  ", &[0x0D, 0x0A, 0x87, 0x0A]);
    push_box(&mut file, *b"ftyp", b"jph \0\0\0\0jph ");
    push_box(&mut file, *b"jp2h", &main_header);
    push_box(&mut file, *b"jp2c", codestream);
    file
}

/// Inspection accepts `bytes` when [`Image::new`] does, and then reports
/// what the opened image reports. Returns whether they accepted it.
fn assert_same_answer(label: &str, bytes: &[u8]) -> bool {
    let opened = Image::new(bytes, &DecodeSettings::default());
    let inspected = inspect_j2k_codestream_header(bytes);
    let grid = inspect_j2k_reference_grid(bytes);
    let style = inspect_j2k_coding_style(bytes);
    let capabilities = inspect_htj2k_capabilities(bytes);
    let image = match opened {
        Err(error) => {
            assert!(
                inspected.is_err(),
                "{label}: Image::new rejects ({error:?}) but inspection accepts"
            );
            assert!(grid.is_err(), "{label}: reference-grid inspection accepts");
            assert!(style.is_err(), "{label}: coding-style inspection accepts");
            assert!(capabilities.is_err(), "{label}: CAP inspection accepts");
            return false;
        }
        Ok(image) => image,
    };
    let inspected = inspected.unwrap_or_else(|error| {
        panic!("{label}: Image::new accepts but inspection rejects: {error}")
    });
    let grid = grid.unwrap_or_else(|error| {
        panic!("{label}: Image::new accepts but reference-grid inspection rejects: {error}")
    });
    style.unwrap_or_else(|error| {
        panic!("{label}: Image::new accepts but coding-style inspection rejects: {error}")
    });
    capabilities.unwrap_or_else(|error| {
        panic!("{label}: Image::new accepts but CAP inspection rejects: {error}")
    });
    assert_opened_image(label, &image, &inspected, grid);
    assert_eq!(
        open_as_jph(bytes, &inspected),
        inspected.high_throughput,
        "{label}: HTJ2K"
    );
    true
}

/// `inspected` and `grid` hold what `image` reports.
fn assert_opened_image(
    label: &str,
    image: &Image<'_>,
    inspected: &J2kCodestreamHeaderMetadata,
    grid: super::J2kCodestreamReferenceGrid,
) {
    assert_eq!(
        grid.image_size,
        image.image_area_size(),
        "{label}: image size"
    );
    assert_eq!(inspected.dimensions, grid.image_size, "{label}: dimensions");
    assert_eq!(grid.image_origin, image.image_origin(), "{label}: origin");
    assert_eq!(
        (grid.tile_origin, grid.tile_size),
        image.tile_grid(),
        "{label}: tile grid"
    );
    assert_eq!(inspected.tile_size, grid.tile_size, "{label}: tile size");
    assert_eq!(
        inspected.tile_count.0 * inspected.tile_count.1,
        image.tile_count(),
        "{label}: tile count"
    );
    assert_eq!(
        grid.output_sampling,
        image.output_sampling(),
        "{label}: sampling"
    );
    assert_eq!(
        inspected.component_info[0].bit_depth,
        image.original_bit_depth(),
        "{label}: first component's precision"
    );
}

/// Whether [`Image::new`] opens `codestream` in a JPH file. A JPH file holds
/// an HTJ2K codestream; any other refusal fails the test.
fn open_as_jph(codestream: &[u8], inspected: &J2kCodestreamHeaderMetadata) -> bool {
    match Image::new(&jph_file(codestream, inspected), &DecodeSettings::default()) {
        Ok(_) => true,
        Err(DecodeError::Format(FormatError::InvalidFileType)) => false,
        Err(error) => panic!("JPH file refused for another reason: {error:?}"),
    }
}

#[test]
fn inspection_and_decoder_accept_the_same_main_headers() {
    for (label, bytes, htj2k) in accepted_cases()
        .into_iter()
        .chain(accepted_auxiliary_cases())
    {
        assert!(assert_same_answer(label, &bytes), "{label}: rejected");
        let inspected = inspect_j2k_codestream_header(&bytes).expect("inspects");
        assert_eq!(inspected.high_throughput, htj2k, "{label}: inspected HTJ2K");
        assert_eq!(
            open_as_jph(&bytes, &inspected),
            htj2k,
            "{label}: opens in a JPH file"
        );
        // Inspection reports COD's levels; these cases' COCs keep them, so
        // they are every component's.
        let image = Image::new(&bytes, &DecodeSettings::default()).expect("opens");
        assert_eq!(
            image.max_reduction_levels().ok(),
            inspected.resolution_levels.checked_sub(1),
            "{label}: resolution levels"
        );
    }
}

#[test]
fn inspection_and_decoder_reject_the_same_main_headers() {
    for (label, bytes) in rejected_cases()
        .into_iter()
        .chain(rejected_auxiliary_cases())
    {
        assert!(!assert_same_answer(label, &bytes), "{label}: accepted");
    }
}

#[test]
#[cfg_attr(miri, ignore = "opens every prefix; the cases above cover each path")]
fn every_truncation_of_a_main_header_gets_the_same_answer() {
    let bytes = codestream(&[siz(), cap(0x8000), cod(), coc(1, 0x40, 1), qcd(), poc()]);
    let main_header = bytes.len() - SOT_SOD_EOC.len();
    for len in 0..=main_header {
        assert_same_answer(&format!("first {len} bytes"), &bytes[..len]);
    }
}

#[test]
#[cfg_attr(miri, ignore = "opens every change; the cases above cover each path")]
fn every_one_byte_change_to_a_main_header_gets_the_same_answer() {
    let bytes = codestream(&[
        siz(),
        cod(),
        coc(2, 0x40, 0),
        qcd(),
        qcc(1, 7),
        segment(0x57, &[0, 2, 0x05, 0x06]),
        segment(0x60, &[0, 0, 0, 0, 0]),
    ]);
    let main_header = bytes.len() - SOT_SOD_EOC.len();
    for at in 2..main_header {
        for value in [0x00, 0x01, 0x02, 0x26, 0x40, 0x7F, 0xFF] {
            let mut changed = bytes.clone();
            changed[at] = value;
            let label: String = format!("byte {at} = {value:#04X}");
            assert_same_answer(&label, &changed);
        }
    }
}

/// Zplm and Zppm are one byte: decoding rejects a 257th PLM or PPM segment
/// as it rejects a malformed one.
#[test]
fn a_main_header_holds_at_most_256_plm_and_256_ppm_segments() {
    for (label, segments) in [
        ("PLM", many_plm_segments(257)),
        ("PPM", many_ppm_segments(257)),
    ] {
        assert!(
            matches!(
                Image::new(&codestream(&segments), &DecodeSettings::default()),
                Err(DecodeError::Marker(crate::MarkerError::ParseFailure(marker))) if marker == label
            ),
            "{label}"
        );
    }
    assert!(Image::new(
        &codestream(&many_plm_segments(256)),
        &DecodeSettings::default()
    )
    .is_ok());
}

#[test]
fn inspection_rejects_component_precision_the_decoder_rejects() {
    // T.800 Table A.11: Ssiz 0x25 is 38 bits, the most a component holds.
    for ssiz in [0x26, 0x7F, 0xA6, 0xFF] {
        let bytes = codestream(&[siz_with(0, &[(ssiz, 1, 1)]), cod(), qcd()]);
        assert!(
            matches!(
                inspect_j2k_codestream_header(&bytes),
                Err(J2kCodestreamHeaderError::InvalidSiz { .. })
            ),
            "Ssiz {ssiz:#04X}"
        );
    }
}

#[test]
fn inspection_reads_cod_fields_as_the_decoder_does() {
    // MCT values other than 1 are reserved; the decoder applies no MCT.
    let main_header = inspect_j2k_codestream_header(&codestream(&[siz(), cod_with(4, 2), qcd()]))
        .expect("MCT byte 2");
    assert!(!main_header.has_mct);

    for (index, value, what) in [
        (9, 2, "transform byte 2"),
        (5, 33, "33 decomposition levels"),
        (5, 255, "255 decomposition levels"),
    ] {
        let bytes = codestream(&[siz(), cod_with(index, value), qcd()]);
        assert!(
            matches!(
                inspect_j2k_codestream_header(&bytes),
                Err(J2kCodestreamHeaderError::InvalidCod { .. })
            ),
            "{what}"
        );
        assert!(inspect_j2k_coding_style(&bytes).is_err(), "{what}");
    }

    let style = inspect_j2k_coding_style(&codestream(&[siz(), cod_with(5, 32), qcd_32()]))
        .expect("32 decomposition levels");
    assert_eq!(style.decomposition_levels, 32);
}

/// A QCD without quantization that covers 32 decomposition levels.
pub(super) fn qcd_32() -> Vec<u8> {
    let mut payload = vec![0x40];
    payload.extend(core::iter::repeat_n(0x48, 1 + 3 * 32));
    segment(0x5C, &payload)
}

/// A codestream is HTJ2K when its main header declares Part 15 in CAP, or
/// when its COD or a COC selects HT block coding.
#[test]
fn inspection_reports_htj2k_from_cap_or_a_main_header_coding_style() {
    let ht = |segments: &[Vec<u8>]| {
        inspect_j2k_codestream_header(&codestream(segments))
            .expect("inspect")
            .high_throughput
    };
    // A CAP that declares Part 15 does, over classic code-blocks too.
    assert!(ht(&[siz(), cap(0x8000), cod(), qcd()]));
    assert!(ht(&[siz(), cap(0x0000), cod_with(8, 0x40), qcd()]));
    // Without CAP, a COC that selects HT for one component does.
    assert!(ht(&[siz(), cod(), coc(0, 0x40, 1), qcd()]));
    // So does a COD that selects HT, even with every component overridden.
    assert!(ht(&[
        siz(),
        cod_with(8, 0x40),
        coc(0, 0, 1),
        coc(1, 0, 1),
        coc(2, 0, 1),
        qcd()
    ]));
    // A Part 1 codestream does not.
    assert!(!ht(&[siz(), cod(), qcd()]));
    assert!(!ht(&[siz(), cod(), coc(0, 0, 0), qcd()]));
}

#[test]
fn inspection_reports_reversible_only_when_every_component_is() {
    let reversible = |segments: &[Vec<u8>]| {
        inspect_j2k_codestream_header(&codestream(segments))
            .expect("inspect")
            .reversible
    };
    assert!(reversible(&[siz(), cod(), qcd()]));
    assert!(!reversible(&[siz(), cod(), coc(2, 0, 0), qcd()]));
    assert!(reversible(&[
        siz(),
        cod_with(9, 0),
        coc(0, 0, 1),
        coc(1, 0, 1),
        coc(2, 0, 1),
        qcd()
    ]));
}

#[test]
fn inspection_requires_siz_right_after_soc() {
    let bytes = codestream(&[segment(0x64, &[0, 1, b'x']), siz(), cod(), qcd()]);
    assert_eq!(
        inspect_j2k_codestream_header(&bytes),
        Err(J2kCodestreamHeaderError::MissingRequiredMarker { marker: "SIZ" })
    );
}

#[test]
fn a_main_header_without_qcd_stays_inspectable() {
    // Inspection does not need QCD, which only decoding uses; the step sizes
    // are checked only when it is there.
    let bytes = codestream(&[siz(), cod()]);
    assert!(Image::new(&bytes, &DecodeSettings::default()).is_err());
    let main_header = inspect_j2k_codestream_header(&bytes).expect("header without QCD");
    assert_eq!(main_header.resolution_levels, 3);

    let bytes = codestream(&[siz(), cod_with(9, 2)]);
    assert!(inspect_j2k_codestream_header(&bytes).is_err());
}

#[test]
fn a_codestream_is_recognized_as_the_decoder_recognizes_it() {
    let com_first = codestream(&[segment(0x64, &[0, 1, b'x']), siz(), cod(), qcd()]);
    for (label, bytes, codestream) in [
        ("SOC then SIZ", valid(), true),
        ("SOC then COM", com_first, false),
        ("SOC alone", vec![0xFF, 0x4F], false),
        ("JPEG SOI", vec![0xFF, 0xD8, 0xFF, 0xE0], false),
    ] {
        assert_eq!(looks_like_j2k_codestream(&bytes), codestream, "{label}");
        let image = crate::Image::new(&bytes, &DecodeSettings::default());
        assert_eq!(
            !matches!(
                image,
                Err(crate::DecodeError::Format(
                    crate::FormatError::InvalidSignature
                ))
            ),
            codestream,
            "{label}: Image::new recognizes it"
        );
    }
}
