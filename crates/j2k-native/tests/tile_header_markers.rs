// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use j2k_native::{
    encode, encode_with_roi_regions, ComponentPlane, ComponentRowSink, CpuDecodeParallelism,
    DecodeSettings, DecoderContext, EncodeError, EncodeOptions, EncodeProgressionOrder,
    EncodeRoiRegion, Image, RawBitmap,
};

fn marker_offset(codestream: &[u8], marker: u8) -> usize {
    codestream
        .windows(2)
        .position(|window| window == [0xFF, marker])
        .unwrap_or_else(|| panic!("missing marker FF{marker:02X}"))
}

fn patterned_pixels(len: usize) -> Vec<u8> {
    (0..len)
        .map(|index| u8::try_from(index % 251).expect("pattern value fits u8"))
        .collect()
}

fn cod_marker_end(codestream: &[u8]) -> usize {
    let cod_offset = marker_offset(codestream, 0x52);
    let lcod = u16::from_be_bytes([codestream[cod_offset + 2], codestream[cod_offset + 3]]);
    cod_offset + 2 + usize::from(lcod)
}

fn insert_main_header_rgn(mut codestream: Vec<u8>, roi_shift: u8, style: u8) -> Vec<u8> {
    let rgn = [
        0xFF, 0x5E, // RGN
        0x00, 0x05,      // Lrgn
        0x00,      // Crgn
        style,     // Srgn
        roi_shift, // SPrgn
    ];
    codestream.splice(
        cod_marker_end(&codestream)..cod_marker_end(&codestream),
        rgn,
    );
    codestream
}

fn insert_tile_header_rgn(mut codestream: Vec<u8>, roi_shift: u8, style: u8) -> Vec<u8> {
    let sod_offset = marker_offset(&codestream, 0x93);
    let rgn = [
        0xFF, 0x5E, // RGN
        0x00, 0x05,      // Lrgn
        0x00,      // Crgn
        style,     // Srgn
        roi_shift, // SPrgn
    ];
    codestream.splice(sod_offset..sod_offset, rgn);

    let sot_offset = marker_offset(&codestream, 0x90);
    let psot = u32::from_be_bytes([
        codestream[sot_offset + 6],
        codestream[sot_offset + 7],
        codestream[sot_offset + 8],
        codestream[sot_offset + 9],
    ]);
    codestream[sot_offset + 6..sot_offset + 10]
        .copy_from_slice(&(psot + u32::try_from(rgn.len()).unwrap()).to_be_bytes());

    codestream
}

#[test]
fn open_ended_final_tile_part_stops_at_eoc() {
    let pixels = patterned_pixels(64 * 64);
    let mut stream = encode(&pixels, 64, 64, 1, 8, false, &EncodeOptions::default()).unwrap();
    let sot = marker_offset(&stream, 0x90);
    stream[sot + 6..sot + 10].fill(0);
    // An encapsulated DICOM frame may also have a trailing pad after EOC.
    for tail in [false, true] {
        if tail {
            stream.push(0);
        }
        let decoded = Image::new(&stream, &DecodeSettings::default())
            .unwrap()
            .decode_native()
            .unwrap();
        assert_eq!(decoded.data, pixels);
    }
}

#[test]
fn tile_header_rgn_marker_with_zero_shift_is_a_noop() {
    let pixels = patterned_pixels(64 * 64);
    let codestream = encode(&pixels, 64, 64, 1, 8, false, &EncodeOptions::default())
        .expect("lossless fixture encode");
    let with_rgn = insert_tile_header_rgn(codestream, 0, 0);

    let decoded = Image::new(&with_rgn, &DecodeSettings::default())
        .expect("tile-header RGN codestream parses")
        .decode_native()
        .expect("tile-header RGN codestream decodes");

    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 64);
    assert_eq!(decoded.num_components, 1);
    assert_eq!(decoded.data, pixels);
}

#[test]
fn encode_whole_component_roi_maxshift_roundtrips_and_writes_rgn() {
    let pixels = patterned_pixels(64 * 64);
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 1,
        roi_component_shifts: vec![3],
        ..EncodeOptions::default()
    };

    let codestream =
        encode(&pixels, 64, 64, 1, 8, false, &options).expect("whole-component ROI fixture encode");
    let rgn = marker_offset(&codestream, 0x5E);

    assert_eq!(
        &codestream[rgn + 2..rgn + 7],
        &[0x00, 0x05, 0x00, 0x00, 0x03]
    );

    let decoded = Image::new(&codestream, &DecodeSettings::default())
        .expect("encoded RGN codestream parses")
        .decode_native()
        .expect("encoded RGN codestream decodes");

    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 64);
    assert_eq!(decoded.num_components, 1);
    assert_eq!(decoded.data, pixels);
}

#[test]
fn encode_rectangular_roi_maxshift_roundtrips_and_writes_rgn() {
    let pixels = patterned_pixels(64 * 64);
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 1,
        ..EncodeOptions::default()
    };
    let roi = [EncodeRoiRegion {
        component: 0,
        x: 8,
        y: 12,
        width: 24,
        height: 20,
        shift: 12,
    }];

    let codestream = encode_with_roi_regions(&pixels, 64, 64, 1, 8, false, &options, &roi)
        .expect("rectangular ROI fixture encode");
    let rgn = marker_offset(&codestream, 0x5E);

    assert_eq!(
        &codestream[rgn + 2..rgn + 7],
        &[0x00, 0x05, 0x00, 0x00, 0x0C]
    );

    let decoded = Image::new(&codestream, &DecodeSettings::default())
        .expect("encoded rectangular RGN codestream parses")
        .decode_native()
        .expect("encoded rectangular RGN codestream decodes");

    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 64);
    assert_eq!(decoded.num_components, 1);
    assert_eq!(decoded.data, pixels);
}

#[test]
fn encode_rejects_ambiguous_whole_component_and_rectangular_roi() {
    let pixels = patterned_pixels(16 * 16);
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 1,
        roi_component_shifts: vec![4],
        ..EncodeOptions::default()
    };
    let roi = [EncodeRoiRegion {
        component: 0,
        x: 0,
        y: 0,
        width: 8,
        height: 8,
        shift: 4,
    }];

    let err = encode_with_roi_regions(&pixels, 16, 16, 1, 8, false, &options, &roi)
        .expect_err("ambiguous ROI request must fail");

    assert_eq!(
        err,
        EncodeError::InvalidInput {
            what: "ROI region cannot be combined with whole-component ROI shift"
        }
    );
}

#[test]
fn tile_header_rgn_with_explicit_style_is_rejected() {
    let pixels = patterned_pixels(64 * 64);
    let codestream = encode(&pixels, 64, 64, 1, 8, false, &EncodeOptions::default())
        .expect("lossless fixture encode");
    let with_rgn = insert_tile_header_rgn(codestream, 7, 1);

    let err = Image::new(&with_rgn, &DecodeSettings::default())
        .expect("tile-header RGN codestream parses")
        .decode_native()
        .err()
        .expect("explicit ROI coding style is unsupported");

    assert_eq!(
        err.to_string(),
        "unsupported decoding feature: explicit ROI coding"
    );
}

#[test]
fn main_header_rgn_with_explicit_style_is_rejected() {
    let pixels = patterned_pixels(64 * 64);
    let codestream = encode(&pixels, 64, 64, 1, 8, false, &EncodeOptions::default())
        .expect("lossless fixture encode");
    let with_rgn = insert_main_header_rgn(codestream, 7, 1);

    let err = Image::new(&with_rgn, &DecodeSettings::default())
        .err()
        .expect("explicit ROI coding style is unsupported");

    assert_eq!(
        err.to_string(),
        "unsupported decoding feature: explicit ROI coding"
    );
}

#[test]
fn crafted_siz_with_absurd_tile_grid_is_rejected_without_allocating() {
    let pixels = patterned_pixels(16 * 16);
    let mut codestream = encode(&pixels, 16, 16, 1, 8, false, &EncodeOptions::default())
        .expect("lossless fixture encode");

    // Rewrite SIZ to a 15,300,000² reference grid of 1×1 tiles. The component
    // resolutions go to 255 so image_width stays at the 60,000 dimension cap,
    // but the tile grid implies ~2.3e14 tiles — overflowing num_tiles() and
    // driving the eager per-tile allocation in tile parsing.
    let siz = codestream
        .windows(2)
        .position(|w| w == [0xFF, 0x51])
        .expect("SIZ marker");
    codestream[siz + 6..siz + 10].copy_from_slice(&15_300_000u32.to_be_bytes()); // Xsiz
    codestream[siz + 10..siz + 14].copy_from_slice(&15_300_000u32.to_be_bytes()); // Ysiz
    codestream[siz + 22..siz + 26].copy_from_slice(&1u32.to_be_bytes()); // XTsiz
    codestream[siz + 26..siz + 30].copy_from_slice(&1u32.to_be_bytes()); // YTsiz
    codestream[siz + 41] = 255; // XRsiz (component 0)
    codestream[siz + 42] = 255; // YRsiz (component 0)

    let result =
        Image::new(&codestream, &DecodeSettings::default()).and_then(|image| image.decode_native());
    let err = result.err().expect("absurd tile grid must be rejected");
    assert_eq!(err.to_string(), "image has too many tiles");
}

#[test]
fn iso_p0_03_tile_header_roi_maxshift_matches_reference_when_available() {
    let Some(root) = std::env::var_os("J2K_ISO_CONFORMANCE_DIR") else {
        return;
    };
    let root = Path::new(&root);
    let codestream =
        std::fs::read(root.join("codestreams_profile0/p0_03.j2k")).expect("read p0_03 codestream");
    let reference = read_pgx(
        root.join("reference_class1_profile0/c1p0_03-0.pgx")
            .as_path(),
    );

    let decoded = Image::new(&codestream, &DecodeSettings::default())
        .expect("p0_03 parses")
        .decode_native()
        .expect("p0_03 decodes");

    assert_eq!(decoded.width, reference.width);
    assert_eq!(decoded.height, reference.height);
    assert_eq!(decoded.bit_depth, reference.bit_depth);
    assert_eq!(decoded.num_components, 1);
    assert_eq!(decoded.bytes_per_sample, 1);

    let sign_shift = if reference.signed {
        1_i32 << (reference.bit_depth - 1)
    } else {
        0
    };
    let expected = reference
        .samples
        .iter()
        .map(|sample| u8::try_from(sample + sign_shift).expect("4-bit reference sample fits u8"))
        .collect::<Vec<_>>();
    assert_eq!(decoded.data, expected);
}

struct PgxImage {
    signed: bool,
    bit_depth: u8,
    width: u32,
    height: u32,
    samples: Vec<i32>,
}

fn read_pgx(path: &Path) -> PgxImage {
    let bytes = std::fs::read(path).expect("read PGX reference");
    let header_end = bytes
        .iter()
        .position(|byte| *byte == b'\n')
        .expect("PGX header terminator");
    let header = std::str::from_utf8(&bytes[..header_end]).expect("PGX header is UTF-8");
    let parts = header.split_whitespace().collect::<Vec<_>>();
    assert_eq!(parts.len(), 5);
    assert_eq!(parts[0], "PG");

    let big_endian = match parts[1] {
        "ML" => true,
        "LM" => false,
        endian => panic!("unsupported PGX byte order {endian}"),
    };
    let signed = parts[2].starts_with('-');
    let bit_depth = parts[2]
        .trim_start_matches(['+', '-'])
        .parse::<u8>()
        .expect("PGX bit depth");
    let width = parts[3].parse::<u32>().expect("PGX width");
    let height = parts[4].parse::<u32>().expect("PGX height");
    let bytes_per_sample = if bit_depth <= 8 { 1 } else { 2 };
    let payload = &bytes[header_end + 1..];
    assert_eq!(
        payload.len(),
        width as usize * height as usize * bytes_per_sample
    );

    let samples = if bytes_per_sample == 1 {
        payload
            .iter()
            .map(|byte| {
                if signed {
                    i32::from((*byte).cast_signed())
                } else {
                    i32::from(*byte)
                }
            })
            .collect()
    } else {
        payload
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| {
                let raw = if big_endian {
                    u16::from_be_bytes([chunk[0], chunk[1]])
                } else {
                    u16::from_le_bytes([chunk[0], chunk[1]])
                };
                if signed {
                    i32::from(raw.cast_signed())
                } else {
                    i32::from(raw)
                }
            })
            .collect()
    };

    PgxImage {
        signed,
        bit_depth,
        width,
        height,
        samples,
    }
}

// Coding style and quantization set in tile-part headers. A tile-part COC
// takes precedence over a tile-part COD, which takes precedence over a
// main-header COC, then the main-header COD; QCC and QCD likewise (T.800
// Annex A). Each test edits encoder output so that the precedence alone
// decides whether a decode reproduces the original image.

const COD: u8 = 0x52;
const COC: u8 = 0x53;
const QCD: u8 = 0x5C;
const QCC: u8 = 0x5D;
const SOT: u8 = 0x90;
const SOP: u8 = 0x91;

#[derive(Clone, Copy, Debug)]
struct Style {
    reversible: bool,
    mct: bool,
    levels: u8,
}

const REVERSIBLE: Style = Style {
    reversible: true,
    mct: true,
    levels: 5,
};
const IRREVERSIBLE: Style = Style {
    reversible: false,
    mct: true,
    levels: 5,
};

fn textured_pixels(width: u32, height: u32, components: u16) -> Vec<u8> {
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for c in 0..u32::from(components) {
                let wave = (x * 7 + y * 3 + c * 61) % 256;
                let noise = (x * y + c * 17).wrapping_mul(2_654_435_761) >> 27;
                pixels.push(u8::try_from((wave + noise) % 256).expect("masked sample"));
            }
        }
    }
    pixels
}

fn encode_fixture(
    (width, height): (u32, u32),
    components: u16,
    style: Style,
    tile_size: Option<(u32, u32)>,
) -> Vec<u8> {
    let options = EncodeOptions {
        reversible: style.reversible,
        use_mct: style.mct,
        num_decomposition_levels: style.levels,
        tile_size,
        ..EncodeOptions::default()
    };
    let pixels = textured_pixels(width, height, components);
    encode(&pixels, width, height, components, 8, false, &options)
        .unwrap_or_else(|error| panic!("encode {components} components {style:?}: {error}"))
}

/// The length of the marker segment at `at`, marker included.
fn segment_len(codestream: &[u8], at: usize) -> usize {
    2 + usize::from(u16::from_be_bytes([codestream[at + 2], codestream[at + 3]]))
}

/// The offset and marker of each main-header segment after SOC.
fn main_header_segments(codestream: &[u8]) -> Vec<(usize, u8)> {
    let mut segments = Vec::new();
    let mut at = 2;
    while codestream[at + 1] != SOT {
        segments.push((at, codestream[at + 1]));
        at += segment_len(codestream, at);
    }
    segments
}

fn main_header_segment_offset(codestream: &[u8], marker: u8) -> usize {
    main_header_segments(codestream)
        .into_iter()
        .find_map(|(at, found)| (found == marker).then_some(at))
        .unwrap_or_else(|| panic!("missing main-header marker FF{marker:02X}"))
}

fn main_header_segment(codestream: &[u8], marker: u8) -> Vec<u8> {
    let at = main_header_segment_offset(codestream, marker);
    codestream[at..at + segment_len(codestream, at)].to_vec()
}

/// Every main-header COD, COC, QCD and QCC segment, in order.
fn main_header_coding_segments(codestream: &[u8]) -> Vec<u8> {
    main_header_segments(codestream)
        .into_iter()
        .filter(|&(_, marker)| matches!(marker, COD | COC | QCD | QCC))
        .flat_map(|(at, _)| codestream[at..at + segment_len(codestream, at)].to_vec())
        .collect()
}

fn insert_after_main_header_segment(codestream: &mut Vec<u8>, marker: u8, segment: &[u8]) {
    let at = main_header_segment_offset(codestream, marker);
    let end = at + segment_len(codestream, at);
    codestream.splice(end..end, segment.iter().copied());
}

/// The offset of each tile-part's SOT, following the Psot lengths.
fn tile_part_offsets(codestream: &[u8]) -> Vec<usize> {
    let &(last, _) = main_header_segments(codestream).last().expect("SIZ");
    let mut at = last + segment_len(codestream, last);
    let mut offsets = Vec::new();
    while codestream[at..at + 2] == [0xFF, SOT] {
        offsets.push(at);
        let psot = u32::from_be_bytes(codestream[at + 6..at + 10].try_into().expect("Psot"));
        assert_ne!(psot, 0, "fixture tile-parts carry their lengths");
        at += usize::try_from(psot).expect("Psot fits usize");
    }
    offsets
}

/// Insert `segments` into tile-part `index`'s header, right after its SOT.
fn insert_tile_part_segments(codestream: &mut Vec<u8>, index: usize, segments: &[u8]) {
    let sot = tile_part_offsets(codestream)[index];
    codestream.splice(sot + 12..sot + 12, segments.iter().copied());
    let psot = u32::from_be_bytes(codestream[sot + 6..sot + 10].try_into().expect("Psot"));
    let grown = psot + u32::try_from(segments.len()).expect("segments fit Psot");
    codestream[sot + 6..sot + 10].copy_from_slice(&grown.to_be_bytes());
}

/// Swap the `SPcod` or `SPcoc` wavelet of a COD or COC segment between 9/7 and
/// 5/3. COC components are one byte, as for fewer than 257 components.
fn swap_wavelet(segment: &mut [u8]) {
    let at = match segment[1] {
        COD => 13,
        COC => 10,
        marker => panic!("FF{marker:02X} has no wavelet"),
    };
    assert!(segment[at] <= 1, "fixture wavelets are 9/7 or 5/3");
    segment[at] ^= 1;
}

fn swap_main_header_wavelet(codestream: &mut [u8]) {
    let at = main_header_segment_offset(codestream, COD);
    swap_wavelet(&mut codestream[at..]);
}

/// A COC giving `component` the coding style of `cod`.
fn coc_from_cod(cod: &[u8], component: u8) -> Vec<u8> {
    let parameters = &cod[9..];
    let len = u16::try_from(4 + parameters.len()).expect("COC length");
    let mut coc = vec![0xFF, COC];
    coc.extend(len.to_be_bytes());
    coc.extend([component, cod[4] & 1]);
    coc.extend(parameters);
    coc
}

/// `qcd`, a scalar expounded QCD, with the top mantissa bit of every step
/// flipped. The exponents, and so the code-blocks' bit-planes, stay as they
/// were, so the codestream still decodes, to other samples.
fn with_other_mantissas(qcd: &[u8]) -> Vec<u8> {
    assert_eq!(qcd[4] & 0x1F, 2, "scalar expounded quantization");
    let mut other = qcd.to_vec();
    for step in other[5..].as_chunks_mut::<2>().0 {
        step[0] ^= 0x04;
    }
    other
}

/// A QCC giving `component` the quantization of `qcd`.
fn qcc_from_qcd(qcd: &[u8], component: u8) -> Vec<u8> {
    let len = u16::from_be_bytes([qcd[2], qcd[3]]) + 1;
    let mut qcc = vec![0xFF, QCC];
    qcc.extend(len.to_be_bytes());
    qcc.push(component);
    qcc.extend(&qcd[4..]);
    qcc
}

#[derive(Clone, Copy, Debug)]
struct DecodeMode {
    parallelism: CpuDecodeParallelism,
    half_resolution: bool,
    region: Option<(u32, u32, u32, u32)>,
    /// In a JP2 file with channel definitions, whose region decodes keep
    /// IDWT levels in windows rather than stream them a row at a time.
    jp2: bool,
}

/// Whole-image and region decodes, serial and parallel, at full and half
/// resolution, of the codestream and of a JP2 file holding it. The first
/// region crosses the vertical midline, the second lies right of it and the
/// third spans the image's width.
fn decode_modes(width: u32, height: u32) -> Vec<DecodeMode> {
    let mut modes = Vec::new();
    for parallelism in [CpuDecodeParallelism::Serial, CpuDecodeParallelism::Auto] {
        for half_resolution in [false, true] {
            let (w, h) = if half_resolution {
                (width.div_ceil(2), height.div_ceil(2))
            } else {
                (width, height)
            };
            for region in [
                None,
                Some((w / 4, h / 4, w / 2, h / 2)),
                Some((w / 2 + 3, 1, w / 2 - 3, h / 3)),
                Some((0, h - 5, w, 5)),
            ] {
                for jp2 in [false, true] {
                    modes.push(DecodeMode {
                        parallelism,
                        half_resolution,
                        region,
                        jp2,
                    });
                }
            }
        }
    }
    modes
}

/// `codestream`, of 8-bit unsigned samples, in a JP2 file that defines its
/// channels in codestream order.
fn jp2_with_channel_definitions(codestream: &[u8]) -> Vec<u8> {
    let jp2_box = |box_type: &[u8; 4], payload: &[u8]| {
        let len = u32::try_from(payload.len() + 8).expect("box length");
        [&len.to_be_bytes()[..], box_type, payload].concat()
    };
    let siz = main_header_segment(codestream, 0x51);
    let field = |at: usize| u32::from_be_bytes(siz[at..at + 4].try_into().expect("SIZ field"));
    let (width, height) = (field(6) - field(14), field(10) - field(18));
    let components = u16::from_be_bytes([siz[38], siz[39]]);
    let mut ihdr = [height.to_be_bytes(), width.to_be_bytes()].concat();
    ihdr.extend(components.to_be_bytes());
    ihdr.extend([7, 7, 0, 0]);
    let colour_space = if components == 3 { 16 } else { 17 };
    let mut cdef = components.to_be_bytes().to_vec();
    for channel in 0..components {
        cdef.extend(channel.to_be_bytes());
        cdef.extend(0_u16.to_be_bytes());
        cdef.extend((channel + 1).to_be_bytes());
    }
    let header = [
        jp2_box(b"ihdr", &ihdr),
        jp2_box(b"colr", &[1, 0, 0, 0, 0, 0, colour_space]),
        jp2_box(b"cdef", &cdef),
    ]
    .concat();
    [
        jp2_box(b"jP  ", &[0x0D, 0x0A, 0x87, 0x0A]),
        jp2_box(b"ftyp", b"jp2 \0\0\0\0jp2 "),
        jp2_box(b"jp2h", &header),
        jp2_box(b"jp2c", codestream),
    ]
    .concat()
}

fn decode_with_mode(codestream: &[u8], mode: DecodeMode) -> RawBitmap {
    let jp2;
    let codestream = if mode.jp2 {
        jp2 = jp2_with_channel_definitions(codestream);
        &jp2[..]
    } else {
        codestream
    };
    let full = Image::new(codestream, &DecodeSettings::default()).expect("parse codestream");
    let settings = DecodeSettings {
        target_resolution: mode
            .half_resolution
            .then(|| (full.width().div_ceil(2), full.height().div_ceil(2))),
        ..DecodeSettings::default()
    };
    let image = Image::new(codestream, &settings).expect("parse codestream");
    let mut context = DecoderContext::default();
    context.set_cpu_decode_parallelism(mode.parallelism);
    match mode.region {
        None => image.decode_native_with_context(&mut context),
        Some(region) => image.decode_native_region_with_context(region, &mut context),
    }
    .unwrap_or_else(|error| panic!("decode {mode:?}: {error}"))
}

/// Gathers the rectangles a row sink receives into region-sized planes of
/// sample bits.
struct SinkPlanes {
    width: usize,
    samples: usize,
    planes: Vec<Vec<u32>>,
}

impl ComponentRowSink for SinkPlanes {
    fn write_rows(&mut self, x: u32, y: u32, planes: &[ComponentPlane<'_>]) {
        if self.planes.is_empty() {
            self.planes = vec![vec![u32::MAX; self.samples]; planes.len()];
        }
        for (target, plane) in self.planes.iter_mut().zip(planes) {
            let (width, height) = plane.dimensions();
            for row in 0..height as usize {
                let start = (y as usize + row) * self.width + x as usize;
                let samples = &plane.samples()[row * width as usize..][..width as usize];
                for (sample, value) in target[start..start + width as usize]
                    .iter_mut()
                    .zip(samples)
                {
                    *sample = value.to_bits();
                }
            }
        }
    }
}

/// Each serial region decode of `codestream` hands a row sink the samples
/// its component planes hold. Those are the decodes that can stream.
fn assert_rows_match_planes(codestream: &[u8], case: &str) {
    let full = Image::new(codestream, &DecodeSettings::default()).expect("parse codestream");
    for mode in decode_modes(full.width(), full.height()) {
        let (CpuDecodeParallelism::Serial, Some(region), false) =
            (mode.parallelism, mode.region, mode.jp2)
        else {
            continue;
        };
        let settings = DecodeSettings {
            target_resolution: mode
                .half_resolution
                .then(|| (full.width().div_ceil(2), full.height().div_ceil(2))),
            ..DecodeSettings::default()
        };
        let image = Image::new(codestream, &settings).expect("parse codestream");
        let samples = (region.2 * region.3) as usize;
        let mut context = DecoderContext::default();
        context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
        let components = image
            .decode_region_components_for_integer_output_with_context(region, &mut context)
            .unwrap_or_else(|error| panic!("{case} {mode:?} planes: {error}"));
        let planes: Vec<Vec<u32>> = components
            .planes()
            .iter()
            .map(|plane| {
                plane.samples()[..samples]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .collect();
        drop(components);
        let mut sink = SinkPlanes {
            width: region.2 as usize,
            samples,
            planes: Vec::new(),
        };
        let mut context = DecoderContext::default();
        context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
        image
            .decode_region_rows_for_integer_output_with_context(region, &mut context, &mut sink)
            .unwrap_or_else(|error| panic!("{case} {mode:?} rows: {error}"));
        assert!(
            sink.planes == planes,
            "{case} {mode:?}: rows differ from planes"
        );
    }
}

fn assert_decodes_match(patched: &[u8], original: &[u8], case: &str) {
    assert_rows_match_planes(patched, case);
    let image = Image::new(original, &DecodeSettings::default()).expect("parse original");
    for mode in decode_modes(image.width(), image.height()) {
        let expected = decode_with_mode(original, mode);
        let decoded = decode_with_mode(patched, mode);
        assert_eq!(
            (decoded.width, decoded.height, decoded.num_components),
            (expected.width, expected.height, expected.num_components),
            "{case} {mode:?}"
        );
        assert!(decoded.data == expected.data, "{case} {mode:?}");
    }
}

fn assert_decode_differs(patched: &[u8], original: &[u8], case: &str) {
    let mode = DecodeMode {
        parallelism: CpuDecodeParallelism::Serial,
        half_resolution: false,
        region: None,
        jp2: false,
    };
    assert!(
        decode_with_mode(patched, mode).data != decode_with_mode(original, mode).data,
        "{case}: the edit must change the image unless overridden"
    );
}

const SINGLE_TILE: (u32, u32) = (96, 64);

fn sop_offsets(codestream: &[u8]) -> Vec<usize> {
    codestream
        .windows(2)
        .enumerate()
        .filter_map(|(at, marker)| (marker == [0xff, SOP]).then_some(at))
        .collect()
}

fn with_sop_fields(codestream: &[u8], packet: usize, length: u16, sequence: u16) -> Vec<u8> {
    let at = sop_offsets(codestream)[packet];
    let mut edited = codestream.to_vec();
    edited[at + 2..at + 4].copy_from_slice(&length.to_be_bytes());
    edited[at + 4..at + 6].copy_from_slice(&sequence.to_be_bytes());
    edited
}

fn without_first_sop(codestream: &[u8]) -> Vec<u8> {
    let sot = marker_offset(codestream, SOT);
    let psot = u32::from_be_bytes(
        codestream[sot + 6..sot + 10]
            .try_into()
            .expect("Psot is four bytes"),
    );
    let sop = sop_offsets(codestream)[0];
    let mut edited = codestream.to_vec();
    edited.drain(sop..sop + 6);
    edited[sot + 6..sot + 10].copy_from_slice(&(psot - 6).to_be_bytes());
    edited
}

fn assert_sop_decode_fails(codestream: &[u8], case: &str) {
    let image = Image::new(codestream, &DecodeSettings::default()).expect("parse codestream");
    let Err(error) = image.decode_native() else {
        panic!("{case}: invalid SOP marker decoded");
    };
    assert!(
        format!("{error}: {error:?}").contains("SOP marker"),
        "{case}: {error:?}"
    );
}

#[test]
fn sop_markers_validate_length_and_tile_wide_sequence_when_parsed() {
    let (width, height) = SINGLE_TILE;
    let pixels = textured_pixels(width, height, 1);
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        num_layers: 2,
        write_plt: true,
        write_sop: true,
        tile_part_packet_limit: Some(1),
        ..EncodeOptions::default()
    };
    let original = encode(&pixels, width, height, 1, 8, false, &options).expect("encode fixture");
    let offsets = sop_offsets(&original);
    assert_eq!(offsets.len(), 6, "two layers over three resolutions");
    for (packet, &at) in offsets.iter().enumerate() {
        assert_eq!(&original[at + 2..at + 4], &[0, 4], "Lsop");
        assert_eq!(
            u16::from_be_bytes([original[at + 4], original[at + 5]]),
            u16::try_from(packet).expect("small packet ordinal"),
            "Nsop"
        );
    }

    assert_sop_decode_fails(&with_sop_fields(&original, 0, 3, 0), "bad Lsop");
    assert_sop_decode_fails(
        &with_sop_fields(&original, 0, 4, 1),
        "first Nsop is not zero",
    );
    assert_sop_decode_fails(
        &with_sop_fields(&original, 1, 4, 0),
        "Nsop restarts in the second tile-part",
    );

    // SOP markers are optional packet by packet. Packet 1 keeps Nsop 1 when
    // packet 0 has no SOP, so the sequence counts packets, not SOP markers.
    let without_plt = encode(
        &pixels,
        width,
        height,
        1,
        8,
        false,
        &EncodeOptions {
            write_plt: false,
            ..options.clone()
        },
    )
    .expect("encode fixture without PLT");
    let missing_first_sop = without_first_sop(&without_plt);
    let expected = Image::new(&without_plt, &DecodeSettings::default())
        .expect("parse clean codestream")
        .decode_native()
        .expect("decode clean codestream");
    let actual = Image::new(&missing_first_sop, &DecodeSettings::default())
        .expect("parse codestream without its first SOP")
        .decode_native()
        .expect("Nsop still counts the packet without an SOP");
    assert_eq!(actual.data, expected.data);

    // In LRCP order packet 2 is the discarded finest-resolution packet of
    // layer 0. A half-resolution decode skips it by PLT length, then parses
    // packet 3: the skipped marker is not validated, but still counts.
    let damaged_discarded = with_sop_fields(&original, 2, 4, 99);
    assert_sop_decode_fails(&damaged_discarded, "bad Nsop in a full decode");
    let settings = DecodeSettings {
        target_resolution: Some((width / 2, height / 2)),
        ..DecodeSettings::default()
    };
    let expected = Image::new(&original, &settings)
        .expect("parse clean codestream")
        .decode_native()
        .expect("decode clean half resolution");
    let actual = Image::new(&damaged_discarded, &settings)
        .expect("parse edited codestream")
        .decode_native()
        .expect("skip the discarded packet without validating its SOP");
    assert_eq!(actual.data, expected.data);

    // CPRL puts both layers of a component-resolution precinct together. A
    // half decode skips C0R2L0 and C0R2L1 in one PLT operation, then parses
    // C1R0L0 as packet 6: both skipped packets must advance its expected Nsop.
    let cprl_pixels = textured_pixels(width, height, 3);
    let cprl = encode(
        &cprl_pixels,
        width,
        height,
        3,
        8,
        false,
        &EncodeOptions {
            progression_order: EncodeProgressionOrder::Cprl,
            tile_part_packet_limit: None,
            ..options
        },
    )
    .expect("encode CPRL fixture");
    let cprl_sops = sop_offsets(&cprl);
    assert_eq!(
        u16::from_be_bytes([cprl[cprl_sops[6] + 4], cprl[cprl_sops[6] + 5]]),
        6,
        "C1R0L0 Nsop counts both discarded C0R2 packets"
    );
    let cprl_damaged_discarded = with_sop_fields(&cprl, 5, 4, u16::MAX);
    let expected = Image::new(&cprl, &settings)
        .expect("parse clean CPRL codestream")
        .decode_native()
        .expect("decode clean CPRL half resolution");
    let actual = Image::new(&cprl_damaged_discarded, &settings)
        .expect("parse edited CPRL codestream")
        .decode_native()
        .expect("skip both discarded CPRL packets and count both");
    assert_eq!(actual.data, expected.data);
}

#[test]
fn tile_part_cod_can_disable_sop_and_eph() {
    let original = encode_fixture(SINGLE_TILE, 3, REVERSIBLE, None);
    let cod = main_header_segment(&original, COD);
    assert_eq!(cod[4] & 0x06, 0, "fixture COD has no packet markers");

    let mut patched = original.clone();
    let main_cod = main_header_segment_offset(&patched, COD);
    patched[main_cod + 4] |= 0x06;
    insert_tile_part_segments(&mut patched, 0, &cod);

    assert_decodes_match(
        &patched,
        &original,
        "tile-part COD disables main-header SOP and EPH",
    );
}

#[test]
fn tile_part_cod_overrides_the_main_header_wavelet() {
    for components in [1, 3] {
        for style in [REVERSIBLE, IRREVERSIBLE] {
            let case = format!("{components} components {style:?}");
            let original = encode_fixture(SINGLE_TILE, components, style, None);
            let mut patched = original.clone();
            swap_main_header_wavelet(&mut patched);
            assert_decode_differs(&patched, &original, &case);

            insert_tile_part_segments(&mut patched, 0, &main_header_segment(&original, COD));
            assert_decodes_match(&patched, &original, &case);
        }
    }
}

#[test]
fn tile_part_coc_overrides_a_main_header_coc() {
    for style in [REVERSIBLE, IRREVERSIBLE] {
        let style = Style {
            mct: false,
            ..style
        };
        let case = format!("{style:?}");
        let original = encode_fixture(SINGLE_TILE, 3, style, None);
        let restore = coc_from_cod(&main_header_segment(&original, COD), 1);
        let mut other = restore.clone();
        swap_wavelet(&mut other);
        let mut patched = original.clone();
        insert_after_main_header_segment(&mut patched, COD, &other);
        assert_decode_differs(&patched, &original, &case);

        insert_tile_part_segments(&mut patched, 0, &restore);
        assert_decodes_match(&patched, &original, &case);
    }
}

#[test]
fn tile_part_coc_takes_precedence_over_tile_part_cod_in_either_order() {
    for components in [1_u8, 3] {
        for coc_first in [true, false] {
            let case = format!("{components} components, COC first: {coc_first}");
            let original = encode_fixture(SINGLE_TILE, components.into(), REVERSIBLE, None);
            let cod = main_header_segment(&original, COD);
            let mut other_cod = cod.clone();
            swap_wavelet(&mut other_cod);
            let cocs = (0..components)
                .flat_map(|component| coc_from_cod(&cod, component))
                .collect::<Vec<_>>();
            let segments = if coc_first {
                [cocs, other_cod].concat()
            } else {
                [other_cod, cocs].concat()
            };
            let mut patched = original.clone();
            insert_tile_part_segments(&mut patched, 0, &segments);
            assert_decodes_match(&patched, &original, &case);
        }
    }
}

/// A tile-part COD whose Lcod (12) leaves out the precinct byte its Scod
/// declares, followed by a tile-part QCD. The COD is malformed, as the same
/// COD in the main header is, so decoding fails instead of reading the QCD
/// marker as the precinct byte and skipping the QCD.
#[test]
fn tile_part_cod_missing_its_precinct_byte_is_rejected() {
    let style = Style {
        levels: 0,
        ..IRREVERSIBLE
    };
    let original = encode_fixture(SINGLE_TILE, 1, style, None);
    let qcd = main_header_segment(&original, QCD);
    let other_qcd = with_other_mantissas(&qcd);
    let mut only_qcd = original.clone();
    insert_tile_part_segments(&mut only_qcd, 0, &other_qcd);
    assert_decode_differs(&only_qcd, &original, "tile-part QCD alone");

    let mut cod = main_header_segment(&original, COD);
    assert_eq!(cod.len(), 14, "no precinct bytes");
    cod[4] |= 0x01; // Scod: precincts follow
    let mut patched = original.clone();
    insert_tile_part_segments(&mut patched, 0, &[cod, other_qcd].concat());

    let decoded =
        Image::new(&patched, &DecodeSettings::default()).and_then(|image| image.decode_native());
    assert!(
        decoded.is_err(),
        "a tile-part COD that runs into the next marker must not decode"
    );
}

/// `segment` with `extra` after its fields, counted in its length.
fn with_trailing_bytes(segment: &[u8], extra: &[u8]) -> Vec<u8> {
    let extra_len = u16::try_from(extra.len()).expect("extra bytes fit a segment");
    let len = u16::from_be_bytes([segment[2], segment[3]]) + extra_len;
    let mut longer = segment.to_vec();
    longer[2..4].copy_from_slice(&len.to_be_bytes());
    longer.extend_from_slice(extra);
    longer
}

/// A tile-part COD or QCD whose length counts bytes after its fields is read
/// by that length: the fields are used and the bytes after them skipped,
/// even when they look like a marker.
#[test]
fn tile_part_cod_and_qcd_longer_than_their_fields_decode() {
    for style in [REVERSIBLE, IRREVERSIBLE] {
        let original = encode_fixture(SINGLE_TILE, 3, style, None);
        let mut other_main = original.clone();
        swap_main_header_wavelet(&mut other_main);
        assert_decode_differs(&other_main, &original, "main-header COD");
        let cod = with_trailing_bytes(&main_header_segment(&original, COD), &[0, 0xFF, 0x93]);
        let mut patched = other_main;
        insert_tile_part_segments(&mut patched, 0, &cod);
        assert_decodes_match(&patched, &original, &format!("{style:?}: long COD"));
    }

    let original = encode_fixture(SINGLE_TILE, 3, IRREVERSIBLE, None);
    let qcd = main_header_segment(&original, QCD);
    let at = main_header_segment_offset(&original, QCD);
    let mut other_main = original.clone();
    other_main[at..at + qcd.len()].copy_from_slice(&with_other_mantissas(&qcd));
    assert_decode_differs(&other_main, &original, "main-header QCD");
    // One byte more is an odd scalar expounded payload: half a step.
    for extra in [&[0x00][..], &[0x00, 0xFF, 0x93]] {
        let mut patched = other_main.clone();
        insert_tile_part_segments(&mut patched, 0, &with_trailing_bytes(&qcd, extra));
        assert_decodes_match(&patched, &original, &format!("QCD with {extra:02X?}"));
    }
    // A scalar derived QCD reads one step whatever its length says.
    let derived = [0xFF, QCD, 0x00, 0x05, (qcd[4] & 0xE0) | 1, qcd[5], qcd[6]];
    let mut exact = other_main.clone();
    insert_tile_part_segments(&mut exact, 0, &derived);
    let mut padded = other_main;
    insert_tile_part_segments(
        &mut padded,
        0,
        &with_trailing_bytes(&derived, &[0x12, 0x34]),
    );
    assert_decodes_match(&padded, &exact, "scalar derived QCD with a spare step");
}

/// A tile-part COD or QCD whose fields run past its length is rejected, even
/// when the bytes after the segment would complete them.
#[test]
fn tile_part_cod_and_qcd_fields_past_their_length_are_rejected() {
    let style = Style {
        levels: 0,
        ..IRREVERSIBLE
    };
    let original = encode_fixture(SINGLE_TILE, 1, style, None);
    let mut cod = main_header_segment(&original, COD);
    assert_eq!(cod.len(), 14, "no precinct bytes");
    cod[4] |= 0x01; // Scod: precincts follow; Lcod still ends before them.
    cod.push(0x77); // A precinct byte after the segment.
    let qcd = main_header_segment(&original, QCD);
    // A scalar derived QCD whose Lqcd 4 ends before its step.
    let derived = [0xFF, QCD, 0x00, 0x04, (qcd[4] & 0xE0) | 1, qcd[5], qcd[6]];
    for (case, segment) in [("COD", &cod[..]), ("QCD", &derived[..])] {
        let mut patched = original.clone();
        insert_tile_part_segments(&mut patched, 0, segment);
        let decoded = Image::new(&patched, &DecodeSettings::default())
            .and_then(|image| image.decode_native());
        assert!(decoded.is_err(), "{case}: fields past the segment's length");
    }
}

/// Of two CODs, two QCDs or two COCs for one component in one tile-part
/// header, the last one is used.
#[test]
fn the_last_of_repeated_tile_part_coding_segments_wins() {
    let style = Style {
        mct: false,
        ..IRREVERSIBLE
    };
    let original = encode_fixture(SINGLE_TILE, 3, style, None);
    let cod = main_header_segment(&original, COD);
    let mut other_cod = cod.clone();
    swap_wavelet(&mut other_cod);
    let qcd = main_header_segment(&original, QCD);
    let other_qcd = with_other_mantissas(&qcd);
    let coc = coc_from_cod(&cod, 1);
    let mut coc_with_other_wavelet = coc.clone();
    swap_wavelet(&mut coc_with_other_wavelet);

    for (case, other, own) in [
        ("COD", &other_cod, &cod),
        ("QCD", &other_qcd, &qcd),
        ("COC", &coc_with_other_wavelet, &coc),
    ] {
        let mut last_is_other = original.clone();
        insert_tile_part_segments(
            &mut last_is_other,
            0,
            &[own.clone(), other.clone()].concat(),
        );
        assert_decode_differs(&last_is_other, &original, &format!("{case}: other last"));
        let mut last_is_own = original.clone();
        insert_tile_part_segments(
            &mut last_is_own,
            0,
            &[other.clone(), other.clone(), own.clone()].concat(),
        );
        assert_decodes_match(&last_is_own, &original, &format!("{case}: own last"));
    }
}

/// Tile-part COC and QCC segments are read by their lengths, as COD and QCD
/// are: bytes after the fields are skipped, even when they look like a
/// marker.
#[test]
fn tile_part_coc_and_qcc_longer_than_their_fields_decode() {
    let style = Style {
        mct: false,
        ..IRREVERSIBLE
    };
    let original = encode_fixture(SINGLE_TILE, 3, style, None);
    let coc = coc_from_cod(&main_header_segment(&original, COD), 1);
    let mut other_wavelet = coc.clone();
    swap_wavelet(&mut other_wavelet);
    let qcd = main_header_segment(&original, QCD);
    let qcc = qcc_from_qcd(&qcd, 1);
    let other_steps = qcc_from_qcd(&with_other_mantissas(&qcd), 1);

    for (case, main, own) in [("COC", &other_wavelet, &coc), ("QCC", &other_steps, &qcc)] {
        let mut other_main = original.clone();
        insert_after_main_header_segment(&mut other_main, QCD, main);
        assert_decode_differs(&other_main, &original, &format!("main-header {case}"));
        for extra in [&[0x00][..], &[0x00, 0xFF, 0x93]] {
            let mut patched = other_main.clone();
            insert_tile_part_segments(&mut patched, 0, &with_trailing_bytes(own, extra));
            assert_decodes_match(&patched, &original, &format!("{case} with {extra:02X?}"));
        }
    }
}

/// A tile-part COC or QCC whose fields run past its length is rejected, even
/// when the bytes after the segment would complete them.
#[test]
fn tile_part_coc_and_qcc_fields_past_their_length_are_rejected() {
    let original = encode_fixture(SINGLE_TILE, 1, IRREVERSIBLE, None);
    // COC for component 0: Scoc says precincts follow, five levels, 9/7, and
    // Lcoc 9 ends before the six precinct bytes that follow it anyway.
    let mut coc = vec![
        0xFF, COC, 0x00, 0x09, 0x00, 0x01, 0x05, 0x04, 0x04, 0x00, 0x00,
    ];
    coc.extend_from_slice(&[0x77; 6]);
    let qcd = main_header_segment(&original, QCD);
    // A scalar derived QCC whose Lqcc 5 ends before its step.
    let qcc = [
        0xFF,
        QCC,
        0x00,
        0x05,
        0x00,
        (qcd[4] & 0xE0) | 1,
        qcd[5],
        qcd[6],
    ];
    for (case, segment) in [("COC", &coc[..]), ("QCC", &qcc[..])] {
        let mut patched = original.clone();
        insert_tile_part_segments(&mut patched, 0, segment);
        let decoded = Image::new(&patched, &DecodeSettings::default())
            .and_then(|image| image.decode_native());
        assert!(decoded.is_err(), "{case}: fields past the segment's length");
    }
}

/// Thousands of COC and QCC segments for one component in one tile-part
/// header: the last of each is the one used.
#[test]
fn thousands_of_repeated_tile_part_coc_and_qcc_decode_as_the_last() {
    let style = Style {
        mct: false,
        ..IRREVERSIBLE
    };
    let original = encode_fixture(SINGLE_TILE, 3, style, None);
    let coc = coc_from_cod(&main_header_segment(&original, COD), 1);
    let mut other_wavelet = coc.clone();
    swap_wavelet(&mut other_wavelet);
    let qcd = main_header_segment(&original, QCD);
    let qcc = qcc_from_qcd(&qcd, 1);
    let other_steps = qcc_from_qcd(&with_other_mantissas(&qcd), 1);
    let repeated = [other_wavelet.clone(), other_steps.clone()]
        .concat()
        .repeat(5000);

    let mut own_last = original.clone();
    insert_tile_part_segments(&mut own_last, 0, &[&repeated[..], &coc, &qcc].concat());
    assert_decodes_match(&own_last, &original, "own COC and QCC last");

    let mut other_last = original.clone();
    let segments = [&coc[..], &qcc, &repeated].concat();
    insert_tile_part_segments(&mut other_last, 0, &segments);
    assert_decode_differs(&other_last, &original, "other COC and QCC last");
}

#[test]
fn tile_part_qcc_takes_precedence_over_tile_part_qcd_in_either_order() {
    let original = encode_fixture(SINGLE_TILE, 3, IRREVERSIBLE, None);
    let qcd = main_header_segment(&original, QCD);
    let other_qcd = with_other_mantissas(&qcd);
    let mut only_other = original.clone();
    insert_tile_part_segments(&mut only_other, 0, &other_qcd);
    assert_decode_differs(&only_other, &original, "tile-part QCD alone");

    let qccs = (0..3)
        .flat_map(|component| qcc_from_qcd(&qcd, component))
        .collect::<Vec<_>>();
    for qcc_first in [true, false] {
        let segments = if qcc_first {
            [qccs.clone(), other_qcd.clone()].concat()
        } else {
            [other_qcd.clone(), qccs.clone()].concat()
        };
        let mut patched = original.clone();
        insert_tile_part_segments(&mut patched, 0, &segments);
        assert_decodes_match(&patched, &original, &format!("QCC first: {qcc_first}"));
    }
}

const TWO_TILES: (u32, u32) = (256, 64);
const TILE: (u32, u32) = (128, 64);

/// Tile 0 of `left` under its main header, then tile 1 of `right` with
/// `right`'s main-header coding style and quantization in its tile-part
/// header.
fn splice_second_tile(left: &[u8], right: &[u8]) -> Vec<u8> {
    assert_eq!(
        main_header_segment(left, 0x51),
        main_header_segment(right, 0x51),
        "both encodes share one SIZ"
    );
    let (left_parts, right_parts) = (tile_part_offsets(left), tile_part_offsets(right));
    assert_eq!((left_parts.len(), right_parts.len()), (2, 2));
    let mut spliced = left[..left_parts[1]].to_vec();
    let start = right_parts[1];
    spliced.extend(&right[start..start + tile_part_len(right, start)]);
    spliced.extend([0xFF, 0xD9]);
    insert_tile_part_segments(&mut spliced, 1, &main_header_coding_segments(right));
    spliced
}

fn tile_part_len(codestream: &[u8], sot: usize) -> usize {
    let psot = u32::from_be_bytes(codestream[sot + 6..sot + 10].try_into().expect("Psot"));
    usize::try_from(psot).expect("Psot fits usize")
}

/// Each decode of the spliced image gives the columns of tile 0 as `left`
/// decodes them and the rest as `right` does.
#[test]
fn tiles_with_different_coding_styles_decode_as_their_own_encodes() {
    let no_mct = |style: Style| Style {
        mct: false,
        ..style
    };
    let two_levels = Style {
        levels: 2,
        ..REVERSIBLE
    };
    let cases = [
        (1, REVERSIBLE, IRREVERSIBLE),
        (1, IRREVERSIBLE, REVERSIBLE),
        (3, REVERSIBLE, IRREVERSIBLE),
        (3, IRREVERSIBLE, REVERSIBLE),
        (3, REVERSIBLE, no_mct(REVERSIBLE)),
        (3, no_mct(IRREVERSIBLE), IRREVERSIBLE),
        (3, REVERSIBLE, two_levels),
    ];
    for (components, left_style, right_style) in cases {
        let case = format!("{components} components, {left_style:?} then {right_style:?}");
        let left = encode_fixture(TWO_TILES, components, left_style, Some(TILE));
        let right = encode_fixture(TWO_TILES, components, right_style, Some(TILE));
        let spliced = splice_second_tile(&left, &right);
        assert_rows_match_planes(&spliced, &case);
        let (width, height) = TWO_TILES;
        for mode in decode_modes(width, height) {
            let (left_image, right_image) = (
                decode_with_mode(&left, mode),
                decode_with_mode(&right, mode),
            );
            let decoded = decode_with_mode(&spliced, mode);
            let tile_width = if mode.half_resolution {
                TILE.0.div_ceil(2)
            } else {
                TILE.0
            };
            let x0 = mode.region.map_or(0, |(x, ..)| x);
            let pixel = usize::from(components);
            let mut expected = Vec::with_capacity(left_image.data.len());
            let rows = left_image
                .data
                .chunks_exact(left_image.width as usize * pixel);
            let right_rows = right_image
                .data
                .chunks_exact(right_image.width as usize * pixel);
            for (left_row, right_row) in rows.zip(right_rows) {
                for column in 0..left_image.width {
                    let source = if x0 + column < tile_width {
                        left_row
                    } else {
                        right_row
                    };
                    let at = column as usize * pixel;
                    expected.extend(&source[at..at + pixel]);
                }
            }
            assert_eq!(decoded.width, left_image.width, "{case} {mode:?}");
            assert!(decoded.data == expected, "{case} {mode:?}");
        }
    }
}

/// The planes of an image hold integers for exact-integer decodes and floats
/// otherwise, so tiles that differ in which they need cannot share them.
#[test]
fn tiles_that_differ_in_needing_exact_integer_decode_are_rejected() {
    let (width, height) = TWO_TILES;
    let pixels = (0..width * height)
        .flat_map(|index: u32| (index.wrapping_mul(2_654_435_761) >> 3).to_le_bytes())
        .collect::<Vec<_>>();
    let encode_29_bit = |reversible: bool| {
        let options = EncodeOptions {
            reversible,
            use_mct: false,
            tile_size: Some(TILE),
            ..EncodeOptions::default()
        };
        encode(&pixels, width, height, 1, 29, false, &options).expect("29-bit encode")
    };
    let (exact, float) = (encode_29_bit(true), encode_29_bit(false));
    for (left, right) in [(&exact, &float), (&float, &exact)] {
        let error = Image::new(&splice_second_tile(left, right), &DecodeSettings::default())
            .expect("parse spliced codestream")
            .decode_native()
            .err()
            .expect("mixed exact-integer tiles must be rejected");
        assert_eq!(
            error.to_string(),
            "unsupported decoding feature: tiles that differ in needing exact integer decode"
        );
    }
}

/// Small code-blocks in many layers give packet headers that one PPT segment
/// cannot hold. Each segment has to end with a completed packet header
/// (T.800 A.7.5).
#[test]
fn packet_headers_in_several_ppt_segments_round_trip() {
    const WIDTH: u32 = 160;
    const HEIGHT: u32 = 160;
    const COMPONENTS: u16 = 4;
    let mut state = 0x9E37_79B9_u32;
    let pixels: Vec<u8> = (0..WIDTH * HEIGHT * u32::from(COMPONENTS))
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()[0]
        })
        .collect();
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 1,
        code_block_width_exp: 0,
        code_block_height_exp: 0,
        num_layers: 5,
        write_ppt: true,
        ..EncodeOptions::default()
    };
    let codestream =
        encode(&pixels, WIDTH, HEIGHT, COMPONENTS, 8, false, &options).expect("PPT encode");

    let mut segments = 0;
    let mut at = marker_offset(&codestream, 0x90) + 12;
    while codestream[at + 1] != 0x93 {
        segments += usize::from(codestream[at + 1] == 0x61);
        at += segment_len(&codestream, at);
    }
    assert!(segments > 1, "the headers need several PPT segments");

    let decoded = Image::new(&codestream, &DecodeSettings::default())
        .and_then(|image| image.decode())
        .expect("PPT decode");
    assert!(decoded == pixels, "lossless round trip");
}
