// SPDX-License-Identifier: MIT OR Apache-2.0

//! Header inspection and decoding answer the same for the same bytes: each
//! input either inspects and decodes, or is rejected by both, and what
//! inspection reports is what the decoder uses.

use j2k::{wrap_j2k_codestream, J2kDecoder, J2kFileWrapOptions, J2kView, PixelFormat};
use j2k_core::{Colorspace, CompressedPayloadKind, CompressedTransferSyntax};
use j2k_native::{encode, encode_htj2k, EncodeOptions};
use j2k_test_support::wrap_jp2_codestream;

const SIZ: u8 = 0x51;
const COD: u8 = 0x52;
const COC: u8 = 0x53;
const CAP: u8 = 0x50;
const QCD: u8 = 0x5C;
const QCC: u8 = 0x5D;
const SOT: u8 = 0x90;

fn marker_offset(bytes: &[u8], marker: u8) -> usize {
    bytes
        .windows(2)
        .position(|window| window == [0xFF, marker])
        .unwrap_or_else(|| panic!("missing marker FF{marker:02X}"))
}

/// The offset just past the marker segment at `at`.
fn segment_end(bytes: &[u8], at: usize) -> usize {
    at + 2 + usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]))
}

fn insert_after(bytes: &mut Vec<u8>, marker: u8, segment: &[u8]) {
    let end = segment_end(bytes, marker_offset(bytes, marker));
    bytes.splice(end..end, segment.iter().copied());
}

fn pixels(len: usize) -> Vec<u8> {
    (0..len)
        .map(|index| u8::try_from(index * 37 % 251).expect("pixel fits u8"))
        .collect()
}

fn reversible_options() -> EncodeOptions {
    EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        ..EncodeOptions::default()
    }
}

fn decode(bytes: &[u8], components: usize) -> Vec<u8> {
    let mut decoder = J2kDecoder::new(bytes).expect("decoder");
    let (width, height) = decoder.info().dimensions;
    let format = if components == 1 {
        PixelFormat::Gray8
    } else {
        PixelFormat::Rgb8
    };
    let stride = width as usize * components;
    let mut out = vec![0; stride * height as usize];
    decoder
        .decode_into(&mut out, stride, format)
        .expect("decode");
    out
}

/// Inspection and decoder construction accept or reject `bytes` together,
/// and agree on the image summary when they accept it.
fn assert_same_answer(label: &str, bytes: &[u8]) -> bool {
    let support = J2kDecoder::inspect_support(bytes);
    let info = J2kDecoder::inspect(bytes);
    let grid = J2kDecoder::inspect_reference_grid(bytes);
    match J2kDecoder::new(bytes) {
        Ok(decoder) => {
            let support = support.unwrap_or_else(|error| {
                panic!("{label}: the decoder accepts but inspect_support rejects: {error}")
            });
            let info = info.unwrap_or_else(|error| panic!("{label}: inspect rejects: {error}"));
            let grid = grid
                .unwrap_or_else(|error| panic!("{label}: inspect_reference_grid rejects: {error}"));
            let view = J2kView::parse(bytes).expect("view of accepted image");
            assert_eq!(view.support_info(), Some(&support), "{label}: view support");
            assert_eq!(&info, decoder.info(), "{label}: inspect info");
            assert_eq!(&support.info, decoder.info(), "{label}: support info");
            assert_eq!(grid, decoder.reference_grid(), "{label}: reference grid");
            true
        }
        Err(error) => {
            assert!(
                support.is_err(),
                "{label}: the decoder rejects ({error}) but inspect_support accepts"
            );
            assert!(
                info.is_err(),
                "{label}: the decoder rejects but inspect accepts"
            );
            false
        }
    }
}

/// A classic codestream with a CAP that declares Part 15 (`Ccap15` mode
/// `HtDeclared`), whose code-blocks are all classic.
fn cap_over_classic() -> (Vec<u8>, Vec<u8>) {
    let source = pixels(16 * 16);
    let mut codestream =
        encode(&source, 16, 16, 1, 8, false, &reversible_options()).expect("encode classic");
    insert_after(
        &mut codestream,
        SIZ,
        &[0xFF, CAP, 0x00, 0x08, 0x00, 0x02, 0x00, 0x00, 0x80, 0x00],
    );
    (source, codestream)
}

/// An HT codestream with no CAP, Rsiz 0 and a classic main COD, whose one
/// component takes HT code-blocks from a main-header COC.
fn ht_by_coc() -> (Vec<u8>, Vec<u8>) {
    let source = pixels(16 * 16);
    let mut codestream =
        encode_htj2k(&source, 16, 16, 1, 8, false, &reversible_options()).expect("encode HT");
    let cap = marker_offset(&codestream, CAP);
    let cap_end = segment_end(&codestream, cap);
    codestream.drain(cap..cap_end);
    let siz = marker_offset(&codestream, SIZ);
    codestream[siz + 4] &= !0x40;
    let cod = marker_offset(&codestream, COD);
    let cod_end = segment_end(&codestream, cod);
    assert_ne!(codestream[cod + 12] & 0x40, 0, "HT code-block style");
    let mut coc = vec![0xFF, COC, 0, 0, 0, codestream[cod + 4] & 1];
    coc.extend_from_slice(&codestream[cod + 9..cod_end]);
    let coc_len = u16::try_from(coc.len() - 2).expect("COC length");
    coc[2..4].copy_from_slice(&coc_len.to_be_bytes());
    codestream[cod + 12] &= !0x40;
    codestream.splice(cod_end..cod_end, coc);
    (source, codestream)
}

fn with_brand(file: &[u8], brand: [u8; 4]) -> Vec<u8> {
    let mut file = file.to_vec();
    file[20..24].copy_from_slice(&brand);
    file[28..32].copy_from_slice(&brand);
    file
}

/// An HT codestream whose main COD is classic and whose tile-part COD selects
/// HT, with the CAP that declares Part 15 as the encoder wrote it.
fn ht_by_tile_part_cod() -> (Vec<u8>, Vec<u8>) {
    let source = pixels(16 * 16);
    let mut codestream =
        encode_htj2k(&source, 16, 16, 1, 8, false, &reversible_options()).expect("encode HT");
    let cod = marker_offset(&codestream, COD);
    let tile_part_cod = codestream[cod..segment_end(&codestream, cod)].to_vec();
    assert_ne!(tile_part_cod[12] & 0x40, 0, "HT code-block style");
    codestream[cod + 12] &= !0x40;
    let sot = marker_offset(&codestream, SOT);
    codestream.splice(sot + 12..sot + 12, tile_part_cod.iter().copied());
    let psot = u32::from_be_bytes(codestream[sot + 6..sot + 10].try_into().expect("Psot"));
    assert_ne!(psot, 0, "the encoder writes Psot");
    let grown = psot + u32::try_from(tile_part_cod.len()).expect("COD length");
    codestream[sot + 6..sot + 10].copy_from_slice(&grown.to_be_bytes());
    (source, codestream)
}

/// A codestream whose CAP declares Part 15 is HTJ2K whatever its main-header
/// coding styles: inspection says so, it wraps as JPH and opens there, and it
/// does not belong in a JP2 file.
#[test]
fn a_cap_that_declares_part_15_makes_the_codestream_htj2k() {
    for (label, (source, codestream)) in [
        ("classic code-blocks", cap_over_classic()),
        ("HT by tile-part COD", ht_by_tile_part_cod()),
    ] {
        assert!(assert_same_answer(label, &codestream));
        assert_eq!(decode(&codestream, 1), source, "{label}");
        let support = J2kDecoder::inspect_support(&codestream).expect("inspect");
        assert_eq!(
            support.transfer_syntax,
            CompressedTransferSyntax::HtJpeg2000Lossless,
            "{label}"
        );

        assert!(
            wrap_j2k_codestream(&codestream, J2kFileWrapOptions::jp2()).is_err(),
            "{label}: JP2 holds Part 1 codestreams"
        );
        let jph = wrap_j2k_codestream(&codestream, J2kFileWrapOptions::jph()).expect("wrap JPH");
        assert!(assert_same_answer(label, &jph));
        assert_eq!(decode(&jph, 1), source, "{label}");
        let jp2 = wrap_jp2_codestream(&codestream, 16, 16, 1, 8, 17);
        assert!(!assert_same_answer(label, &jp2), "{label}: JP2 file");
    }
}

#[test]
fn a_part_1_codestream_is_not_htj2k() {
    let source = pixels(16 * 16);
    let codestream = encode(&source, 16, 16, 1, 8, false, &reversible_options()).expect("encode");
    assert!(assert_same_answer("raw", &codestream));
    let support = J2kDecoder::inspect_support(&codestream).expect("inspect");
    assert_eq!(
        support.transfer_syntax,
        CompressedTransferSyntax::Jpeg2000Lossless
    );
    assert!(wrap_j2k_codestream(&codestream, J2kFileWrapOptions::jph()).is_err());
    let jp2 = wrap_j2k_codestream(&codestream, J2kFileWrapOptions::jp2()).expect("wrap JP2");
    assert!(assert_same_answer("JP2", &jp2));
    assert_eq!(decode(&jp2, 1), source);
    assert!(!assert_same_answer("JPH", &with_brand(&jp2, *b"jph ")));
}

/// Recoding an HTJ2K codestream to a raw HTJ2K codestream keeps it as it is,
/// whatever its code-block styles.
#[test]
fn recoding_a_cap_declared_codestream_passes_it_through() {
    let (source, codestream) = cap_over_classic();
    let recoded = j2k::recode_j2k_to_htj2k_lossless(&codestream, j2k::J2kToHtj2kOptions::default())
        .expect("recode");
    assert_eq!(
        recoded.report.input_transfer_syntax,
        CompressedTransferSyntax::HtJpeg2000Lossless
    );
    assert_eq!(recoded.report.mode, j2k::J2kToHtj2kMode::Passthrough);
    assert_eq!(recoded.bytes, codestream);
    assert_eq!(decode(&recoded.bytes, 1), source);
}

#[test]
fn a_coc_that_selects_ht_makes_the_codestream_htj2k() {
    let (source, codestream) = ht_by_coc();
    assert!(assert_same_answer("raw", &codestream));
    assert_eq!(decode(&codestream, 1), source);
    let support = J2kDecoder::inspect_support(&codestream).expect("inspect");
    assert_eq!(
        support.transfer_syntax,
        CompressedTransferSyntax::HtJpeg2000Lossless
    );

    let jp2 = wrap_jp2_codestream(&codestream, 16, 16, 1, 8, 17);
    assert!(!assert_same_answer("JP2", &jp2));
    assert!(wrap_j2k_codestream(&codestream, J2kFileWrapOptions::jp2()).is_err());
    let jph = wrap_j2k_codestream(&codestream, J2kFileWrapOptions::jph()).expect("wrap JPH");
    assert!(assert_same_answer("JPH", &jph));
    assert_eq!(decode(&jph, 1), source);
}

#[test]
fn a_coc_with_the_9_7_wavelet_makes_the_codestream_lossy() {
    let source = pixels(16 * 16 * 3);
    let options = EncodeOptions {
        use_mct: false,
        ..reversible_options()
    };
    let mut codestream = encode(&source, 16, 16, 3, 8, false, &options).expect("encode");
    let cod = marker_offset(&codestream, COD);
    let cod_end = segment_end(&codestream, cod);
    // Component 2 takes COD's parameters with the 9/7 wavelet.
    let mut coc = vec![0xFF, COC, 0, 0, 2, codestream[cod + 4] & 1];
    coc.extend_from_slice(&codestream[cod + 9..cod_end]);
    coc[10] = 0;
    let coc_len = u16::try_from(coc.len() - 2).expect("COC length");
    coc[2..4].copy_from_slice(&coc_len.to_be_bytes());
    codestream.splice(cod_end..cod_end, coc);

    assert!(assert_same_answer("raw", &codestream));
    let support = J2kDecoder::inspect_support(&codestream).expect("inspect");
    assert_eq!(
        support.transfer_syntax,
        CompressedTransferSyntax::Jpeg2000Lossy
    );
    let view = J2kView::parse(&codestream).expect("view");
    assert_eq!(
        view.passthrough_candidate()
            .expect("passthrough candidate")
            .transfer_syntax(),
        CompressedTransferSyntax::Jpeg2000Lossy
    );
}

#[test]
fn a_codestream_must_open_with_soc_then_siz() {
    let source = pixels(16 * 16);
    let codestream = encode(&source, 16, 16, 1, 8, false, &reversible_options()).expect("encode");
    // A COM segment between SOC and SIZ.
    let mut com_first = codestream[..2].to_vec();
    com_first.extend_from_slice(&[0xFF, 0x64, 0x00, 0x04, 0xAA, 0xBB]);
    com_first.extend_from_slice(&codestream[2..]);

    assert!(!assert_same_answer("raw", &com_first));
    assert!(J2kDecoder::inspect_reference_grid(&com_first).is_err());
    let jp2 = wrap_jp2_codestream(&com_first, 16, 16, 1, 8, 17);
    assert!(!assert_same_answer("JP2", &jp2));
}

/// Lcod understates COD by its precinct bytes, which the decoder reads.
fn understated_lcod() -> (Vec<u8>, Vec<u8>) {
    let source = pixels(32 * 32 * 3);
    let options = EncodeOptions {
        code_block_width_exp: 2,
        code_block_height_exp: 2,
        precinct_exponents: vec![(5, 5); 3],
        ..reversible_options()
    };
    let mut codestream = encode(&source, 32, 32, 3, 8, false, &options).expect("encode");
    let cod = marker_offset(&codestream, COD);
    assert_eq!(codestream[cod + 4] & 1, 1, "COD declares precincts");
    assert_eq!(codestream[cod + 14..cod + 17], [0x55; 3]);
    codestream[cod + 2..cod + 4].copy_from_slice(&12_u16.to_be_bytes());
    (source, codestream)
}

#[test]
fn inspection_reads_cod_by_its_fields_as_the_decoder_does() {
    let (source, codestream) = understated_lcod();
    assert!(assert_same_answer("raw", &codestream));
    assert_eq!(decode(&codestream, 3), source);

    let info = J2kDecoder::inspect(&codestream).expect("inspect");
    assert_eq!(info.resolution_levels, 3);
    assert_eq!(info.colorspace, Colorspace::Rct);
    assert!(info.tile_layout.is_some());
    let view = J2kView::parse(&codestream).expect("view");
    assert!(
        view.support_info().is_some(),
        "header inspection classified it"
    );
    assert_eq!(
        view.passthrough_candidate()
            .expect("passthrough candidate")
            .payload_kind(),
        CompressedPayloadKind::Jpeg2000Codestream
    );
}

#[test]
fn inspection_rejects_a_cod_with_a_trailing_pad_byte_as_the_decoder_does() {
    let source = pixels(16 * 16);
    let mut codestream =
        encode(&source, 16, 16, 1, 8, false, &reversible_options()).expect("encode");
    let cod = marker_offset(&codestream, COD);
    let cod_end = segment_end(&codestream, cod);
    let lcod = u16::from_be_bytes([codestream[cod + 2], codestream[cod + 3]]) + 1;
    codestream[cod + 2..cod + 4].copy_from_slice(&lcod.to_be_bytes());
    codestream.insert(cod_end, 0);

    assert!(!assert_same_answer("raw", &codestream));
}

#[test]
fn inspection_rejects_precision_the_decoder_rejects() {
    let source = pixels(16 * 16);
    let mut codestream =
        encode(&source, 16, 16, 1, 8, false, &reversible_options()).expect("encode");
    let siz = marker_offset(&codestream, SIZ);
    codestream[siz + 40] = 0x26; // 39 bits
    assert!(!assert_same_answer("raw", &codestream));
}

/// `codestream` with `segment` placed right after its SIZ.
fn after_siz(codestream: &[u8], segment: &[u8]) -> Vec<u8> {
    let mut codestream = codestream.to_vec();
    insert_after(&mut codestream, SIZ, segment);
    codestream
}

/// Main headers with POC, PLM, PPM, TLM, CRG, RGN and QCC segments inspect
/// as the decoder opens them, and decode to the source.
#[test]
fn main_header_segments_inspect_and_decode_alike() {
    let source = pixels(16 * 16 * 3);
    let encoded =
        |options: EncodeOptions| encode(&source, 16, 16, 3, 8, false, &options).expect("encode");
    let plain = encoded(reversible_options());
    let qcd = marker_offset(&plain, QCD);
    let qcd_payload = &plain[qcd + 4..segment_end(&plain, qcd)];
    let mut qcc = vec![0xFF, QCC];
    let qcc_len = u16::try_from(qcd_payload.len() + 3).expect("QCC length");
    qcc.extend_from_slice(&qcc_len.to_be_bytes());
    qcc.push(1);
    qcc.extend_from_slice(qcd_payload);
    let mut crg = vec![0xFF, 0x63, 0x00, 0x0E];
    crg.extend_from_slice(&[0; 12]);

    let cases = [
        (
            "TLM",
            encoded(EncodeOptions {
                write_tlm: true,
                ..reversible_options()
            }),
            0x55,
        ),
        (
            "PLM",
            encoded(EncodeOptions {
                write_plm: true,
                ..reversible_options()
            }),
            0x57,
        ),
        (
            "PPM",
            encoded(EncodeOptions {
                write_ppm: true,
                ..reversible_options()
            }),
            0x60,
        ),
        (
            // LRCP over every resolution, component and the one layer, as
            // COD orders the packets.
            "POC before COD",
            after_siz(&plain, &[0xFF, 0x5F, 0x00, 0x09, 0, 0, 0, 1, 33, 3, 0]),
            0x5F,
        ),
        ("CRG", after_siz(&plain, &crg), 0x63),
        (
            "RGN with no shift",
            after_siz(&plain, &[0xFF, 0x5E, 0x00, 0x05, 1, 0, 0]),
            0x5E,
        ),
        ("QCC before QCD", after_siz(&plain, &qcc), QCC),
    ];
    for (label, codestream, marker) in cases {
        assert!(
            marker_offset(&codestream, marker) < marker_offset(&codestream, SOT),
            "{label}: in the main header"
        );
        assert!(assert_same_answer(label, &codestream));
        assert_eq!(decode(&codestream, 3), source, "{label}");
    }
}
