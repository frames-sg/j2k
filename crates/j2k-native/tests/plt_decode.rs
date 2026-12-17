// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_native::{encode, DecodeSettings, EncodeOptions, Image};

fn marker_offset(codestream: &[u8], marker: u8) -> usize {
    codestream
        .windows(2)
        .position(|window| window == [0xFF, marker])
        .unwrap_or_else(|| panic!("missing marker FF{marker:02X}"))
}

fn packet_length_bytes(mut length: usize) -> Vec<u8> {
    let mut groups = vec![u8::try_from(length & 0x7F).expect("7-bit group fits u8")];
    length >>= 7;

    while length > 0 {
        groups.push(u8::try_from(length & 0x7F).expect("7-bit group fits u8"));
        length >>= 7;
    }

    groups
        .iter()
        .rev()
        .enumerate()
        .map(|(idx, group)| {
            if idx + 1 == groups.len() {
                *group
            } else {
                *group | 0x80
            }
        })
        .collect()
}

fn insert_plt(mut codestream: Vec<u8>, packet_length: usize) -> Vec<u8> {
    let sod_offset = marker_offset(&codestream, 0x93);
    let mut plt = vec![0xFF, 0x58];
    let packet_length_bytes = packet_length_bytes(packet_length);
    let marker_len = u16::try_from(3 + packet_length_bytes.len()).expect("PLT marker length");
    plt.extend_from_slice(&marker_len.to_be_bytes());
    plt.push(0);
    plt.extend_from_slice(&packet_length_bytes);

    codestream.splice(sod_offset..sod_offset, plt.iter().copied());

    let sot_offset = marker_offset(&codestream, 0x90);
    let psot = u32::from_be_bytes([
        codestream[sot_offset + 6],
        codestream[sot_offset + 7],
        codestream[sot_offset + 8],
        codestream[sot_offset + 9],
    ]);
    codestream[sot_offset + 6..sot_offset + 10]
        .copy_from_slice(&(psot + u32::try_from(plt.len()).unwrap()).to_be_bytes());

    codestream
}

fn insert_plm(mut codestream: Vec<u8>, packet_length: usize) -> Vec<u8> {
    let sot_offset = marker_offset(&codestream, 0x90);
    let mut plm = vec![0xFF, 0x57];
    let packet_length_bytes = packet_length_bytes(packet_length);
    // Lplm, Zplm, then Nplm and the packet lengths of the one tile-part.
    let marker_len = u16::try_from(4 + packet_length_bytes.len()).expect("PLM marker length");
    plm.extend_from_slice(&marker_len.to_be_bytes());
    plm.push(0);
    plm.push(u8::try_from(packet_length_bytes.len()).expect("Nplm fits one byte"));
    plm.extend_from_slice(&packet_length_bytes);

    codestream.splice(sot_offset..sot_offset, plm);
    codestream
}

fn insert_ppt(mut codestream: Vec<u8>, header_len: usize) -> Vec<u8> {
    let sod_offset = marker_offset(&codestream, 0x93);
    let body_start = sod_offset + 2;
    let header = codestream[body_start..body_start + header_len].to_vec();
    codestream.drain(body_start..body_start + header_len);

    let mut ppt = vec![0xFF, 0x61];
    let marker_len = u16::try_from(3 + header.len()).expect("PPT marker length");
    ppt.extend_from_slice(&marker_len.to_be_bytes());
    ppt.push(0);
    ppt.extend_from_slice(&header);
    codestream.splice(sod_offset..sod_offset, ppt.iter().copied());

    let sot_offset = marker_offset(&codestream, 0x90);
    let psot = u32::from_be_bytes([
        codestream[sot_offset + 6],
        codestream[sot_offset + 7],
        codestream[sot_offset + 8],
        codestream[sot_offset + 9],
    ]);
    let adjusted = psot
        .checked_add(u32::try_from(ppt.len()).unwrap())
        .and_then(|len| len.checked_sub(u32::try_from(header_len).unwrap()))
        .expect("adjusted Psot fits");
    codestream[sot_offset + 6..sot_offset + 10].copy_from_slice(&adjusted.to_be_bytes());

    codestream
}

fn insert_ppm(mut codestream: Vec<u8>, header_len: usize) -> Vec<u8> {
    let sot_offset = marker_offset(&codestream, 0x90);
    let sod_offset = marker_offset(&codestream, 0x93);
    let body_start = sod_offset + 2;
    let header = codestream[body_start..body_start + header_len].to_vec();
    codestream.drain(body_start..body_start + header_len);

    let mut ppm = vec![0xFF, 0x60];
    let marker_len = u16::try_from(7 + header.len()).expect("PPM marker length");
    ppm.extend_from_slice(&marker_len.to_be_bytes());
    ppm.push(0);
    ppm.extend_from_slice(&u32::try_from(header.len()).unwrap().to_be_bytes());
    ppm.extend_from_slice(&header);
    codestream.splice(sot_offset..sot_offset, ppm);

    let sot_offset = marker_offset(&codestream, 0x90);
    let psot = u32::from_be_bytes([
        codestream[sot_offset + 6],
        codestream[sot_offset + 7],
        codestream[sot_offset + 8],
        codestream[sot_offset + 9],
    ]);
    let adjusted = psot
        .checked_sub(u32::try_from(header_len).unwrap())
        .expect("adjusted Psot fits");
    codestream[sot_offset + 6..sot_offset + 10].copy_from_slice(&adjusted.to_be_bytes());

    codestream
}

fn fixture_pixels() -> Vec<u8> {
    (0..64u8)
        .flat_map(|y| (0..64u8).map(move |x| x.wrapping_mul(3).wrapping_add(y)))
        .collect::<Vec<_>>()
}

fn one_packet_fixture() -> Vec<u8> {
    let pixels = fixture_pixels();
    encode(
        &pixels,
        64,
        64,
        1,
        8,
        false,
        &EncodeOptions {
            num_decomposition_levels: 0,
            ..EncodeOptions::default()
        },
    )
    .expect("one-packet fixture encode")
}

fn tile_body_len(codestream: &[u8]) -> usize {
    let sod_offset = marker_offset(codestream, 0x93);
    let eoc_offset = marker_offset(codestream, 0xD9);
    eoc_offset - (sod_offset + 2)
}

fn strict_decode(codestream: &[u8]) -> j2k_native::Result<j2k_native::RawBitmap> {
    Image::new(
        codestream,
        &DecodeSettings {
            strict: true,
            ..DecodeSettings::default()
        },
    )?
    .decode_native()
}

fn find_separated_packet_header_len(
    codestream: &[u8],
    transform: impl Fn(Vec<u8>, usize) -> Vec<u8>,
) -> usize {
    let expected = fixture_pixels();
    let body_len = tile_body_len(codestream);
    for header_len in 1..body_len {
        let candidate = transform(codestream.to_vec(), header_len);
        let Ok(decoded) = strict_decode(&candidate) else {
            continue;
        };
        if decoded.data == expected {
            return header_len;
        }
    }
    panic!("could not find valid separated packet header length");
}

#[test]
fn strict_decode_accepts_matching_plt_packet_length() {
    let codestream = one_packet_fixture();
    let packet_length = tile_body_len(&codestream);
    let with_plt = insert_plt(codestream, packet_length);

    let decoded = strict_decode(&with_plt).expect("matching PLT packet length decodes");

    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 64);
    assert_eq!(decoded.num_components, 1);
    assert_eq!(decoded.data, fixture_pixels());
}

#[test]
fn strict_decode_rejects_wrong_plt_packet_length() {
    let codestream = one_packet_fixture();
    let wrong_packet_length = tile_body_len(&codestream) + 1;
    let with_plt = insert_plt(codestream, wrong_packet_length);

    assert!(
        strict_decode(&with_plt).is_err(),
        "strict decode must reject PLT packet lengths that do not match consumed packet bytes"
    );
}

#[test]
fn strict_decode_accepts_matching_plm_packet_length() {
    let codestream = one_packet_fixture();
    let packet_length = tile_body_len(&codestream);
    let with_plm = insert_plm(codestream, packet_length);

    let decoded = strict_decode(&with_plm).expect("matching PLM packet length decodes");

    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 64);
    assert_eq!(decoded.num_components, 1);
    assert_eq!(decoded.data, fixture_pixels());
}

#[test]
fn strict_decode_accepts_ppt_separated_packet_header() {
    let codestream = one_packet_fixture();
    let header_len = find_separated_packet_header_len(&codestream, insert_ppt);
    let with_ppt = insert_ppt(codestream, header_len);

    let decoded = strict_decode(&with_ppt).expect("PPT separated packet header decodes");

    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 64);
    assert_eq!(decoded.num_components, 1);
    assert_eq!(decoded.data, fixture_pixels());
}

#[test]
fn strict_decode_accepts_ppm_separated_packet_header() {
    let codestream = one_packet_fixture();
    let header_len = find_separated_packet_header_len(&codestream, insert_ppm);
    let with_ppm = insert_ppm(codestream, header_len);

    let decoded = strict_decode(&with_ppm).expect("PPM separated packet header decodes");

    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 64);
    assert_eq!(decoded.num_components, 1);
    assert_eq!(decoded.data, fixture_pixels());
}

#[test]
fn strict_decode_rejects_wrong_plm_packet_length() {
    let codestream = one_packet_fixture();
    let wrong_packet_length = tile_body_len(&codestream) + 1;
    let with_plm = insert_plm(codestream, wrong_packet_length);

    assert!(
        strict_decode(&with_plm).is_err(),
        "strict decode must reject PLM packet lengths that do not match consumed packet bytes"
    );
}

/// A one-tile, one-tile-part, three-component codestream with `layers`
/// quality layers, whose tile-part header lists its packet lengths in PLM
/// segments made by `plm` from the bytes of those lengths, in place of the
/// PLT segments the encoder wrote; and a strict decode of the encoder's
/// codestream.
fn with_plm_from_plt(
    layers: u8,
    plm: impl FnOnce(&[u8]) -> Vec<u8>,
) -> (Vec<u8>, j2k_native::RawBitmap) {
    let pixels: Vec<u8> = (0..64 * 64 * 3_u32)
        .map(|index| u8::try_from(index * 7 % 251).expect("sample fits u8"))
        .collect();
    let encoded = encode(
        &pixels,
        64,
        64,
        3,
        8,
        false,
        &EncodeOptions {
            num_decomposition_levels: 5,
            num_layers: layers,
            write_plt: true,
            ..EncodeOptions::default()
        },
    )
    .expect("PLT fixture encode");
    let expected = strict_decode(&encoded).expect("PLT fixture decodes");

    let sot = marker_offset(&encoded, 0x90);
    let sod = marker_offset(&encoded, 0x93);
    let mut lengths = Vec::new();
    let mut tile_part_header = encoded[sot..sot + 12].to_vec();
    let mut at = sot + 12;
    while at < sod {
        let end = at + 2 + usize::from(u16::from_be_bytes([encoded[at + 2], encoded[at + 3]]));
        if encoded[at + 1] == 0x58 {
            lengths.extend_from_slice(&encoded[at + 5..end]);
        } else {
            tile_part_header.extend_from_slice(&encoded[at..end]);
        }
        at = end;
    }
    let psot = u32::try_from(tile_part_header.len() + encoded.len() - sod - 2).expect("Psot");
    tile_part_header[6..10].copy_from_slice(&psot.to_be_bytes());

    let mut codestream = encoded[..sot].to_vec();
    codestream.extend(plm(&lengths));
    codestream.extend(tile_part_header);
    codestream.extend_from_slice(&encoded[sod..]);
    (codestream, expected)
}

/// A PLM segment with index `sequence_idx` and `payload` after it.
fn plm_segment(sequence_idx: u8, payload: &[u8]) -> Vec<u8> {
    let mut segment = vec![0xFF, 0x57];
    let segment_len = u16::try_from(3 + payload.len()).expect("PLM length");
    segment.extend_from_slice(&segment_len.to_be_bytes());
    segment.push(sequence_idx);
    segment.extend_from_slice(payload);
    segment
}

#[test]
fn main_header_limits_plm_segments_to_the_index_range() {
    let mut image = one_packet_fixture();
    let sot = marker_offset(&image, 0x90);
    let segments = (0..=u8::MAX).flat_map(|index| plm_segment(index, &[0]));
    image.splice(sot..sot, segments);
    strict_decode(&image).expect("all 256 PLM indexes fit");
    image.splice(sot..sot, plm_segment(0, &[0]));
    assert!(matches!(
        strict_decode(&image),
        Err(j2k_native::DecodeError::Marker(
            j2k_native::MarkerError::ParseFailure("PLM")
        ))
    ));
}

/// The tile-part's packet lengths split over two PLM segments (T.800 A.7.2):
/// the first holds Nplm and the lengths up to a packet boundary, the second
/// continues them without an Nplm of its own.
#[test]
fn strict_decode_reads_plm_lengths_continued_into_the_next_segment() {
    let (codestream, expected) = with_plm_from_plt(4, |lengths| {
        let nplm = u8::try_from(lengths.len()).expect("one entry holds these lengths");
        let split = lengths[..lengths.len() / 2]
            .iter()
            .rposition(|byte| byte & 0x80 == 0)
            .expect("a length ends in the first half")
            + 1;
        let mut first = vec![nplm];
        first.extend_from_slice(&lengths[..split]);
        [plm_segment(0, &first), plm_segment(1, &lengths[split..])].concat()
    });

    let decoded = strict_decode(&codestream).expect("continued PLM decodes");

    assert_eq!(decoded.data, expected.data);
}

/// Releases 0.13 to 0.15.0 wrote each PLM segment as Zplm, a four-byte byte
/// count, then that many bytes of lengths for all tile-parts.
#[test]
fn strict_decode_reads_plm_as_releases_0_13_to_0_15_wrote_it() {
    let (codestream, expected) = with_plm_from_plt(16, |lengths| {
        assert!(lengths.len() >= 256, "{} bytes of lengths", lengths.len());
        let count = u32::try_from(lengths.len()).expect("count");
        plm_segment(0, &[&count.to_be_bytes()[..], lengths].concat())
    });

    let decoded = strict_decode(&codestream).expect("legacy PLM decodes");

    assert_eq!(decoded.data, expected.data);

    // The decoder uses these lengths: one more byte in the last packet's is
    // an error.
    let (wrong_last_length, _) = with_plm_from_plt(16, |lengths| {
        let mut lengths = lengths.to_vec();
        let last = lengths.last_mut().expect("lengths");
        assert!(*last < 0x7F, "one more stays a one-byte group");
        *last += 1;
        let count = u32::try_from(lengths.len()).expect("count");
        plm_segment(0, &[&count.to_be_bytes()[..], &lengths].concat())
    });
    assert!(strict_decode(&wrong_last_length).is_err());
}

/// The packet lengths in `bytes`, each in 7-bit groups that end on a byte
/// with a clear high bit (T.800 A.7.3).
fn read_packet_lengths(bytes: &[u8]) -> Vec<usize> {
    let mut lengths = Vec::new();
    let mut value = 0;
    for &byte in bytes {
        value = (value << 7) | usize::from(byte & 0x7F);
        if byte & 0x80 == 0 {
            lengths.push(value);
            value = 0;
        }
    }
    lengths
}

/// Reduced-resolution and region decodes skip packets they do not need by
/// the PLM lengths of a one-tile, one-tile-part codestream without PLT, and
/// decode as the same codestream without PLM does.
#[test]
fn reduced_and_region_decodes_skip_packets_by_plm_lengths() {
    let plm_of = |lengths: &[u8]| {
        let nplm = u8::try_from(lengths.len()).expect("one entry holds these lengths");
        plm_segment(0, &[&[nplm][..], lengths].concat())
    };
    let (with_plm, _) = with_plm_from_plt(4, plm_of);
    let (without_plm, _) = with_plm_from_plt(4, |_| Vec::new());
    // Every length one byte longer: skipping by them lands mid-packet.
    let (wrong_plm, _) = with_plm_from_plt(4, |lengths| {
        let longer: Vec<u8> = read_packet_lengths(lengths)
            .into_iter()
            .flat_map(|length| packet_length_bytes(length + 1))
            .collect();
        plm_of(&longer)
    });

    let reduced = DecodeSettings {
        target_resolution: Some((16, 16)),
        ..DecodeSettings::default()
    };
    let decode_reduced = |codestream: &[u8]| {
        Image::new(codestream, &reduced).and_then(|image| image.decode_native())
    };
    let decode_region = |codestream: &[u8]| {
        Image::new(codestream, &DecodeSettings::default())
            .and_then(|image| image.decode_native_region((40, 8, 16, 24)))
    };

    let expected = decode_reduced(&without_plm).expect("reduced decode without PLM");
    assert_eq!((expected.width, expected.height), (16, 16));
    let decoded = decode_reduced(&with_plm).expect("reduced decode with PLM");
    assert_eq!(decoded.data, expected.data);
    assert!(
        decode_reduced(&wrong_plm).is_ok_and(|wrong| wrong.data != expected.data)
            || decode_reduced(&wrong_plm).is_err(),
        "the reduced decode uses the PLM lengths"
    );

    let expected = decode_region(&without_plm).expect("region decode without PLM");
    let decoded = decode_region(&with_plm).expect("region decode with PLM");
    assert_eq!(decoded.data, expected.data);
}
