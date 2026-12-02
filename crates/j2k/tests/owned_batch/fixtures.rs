// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k::{
    wrap_j2k_codestream, J2kChannelAssociation, J2kChannelDefinition, J2kChannelType,
    J2kFileBoxMetadata, J2kFileColorSpec, J2kFileWrapOptions,
};
use j2k_core::Colorspace;
use j2k_native::{encode, encode_htj2k, EncodeOptions};
use j2k_test_support::Htj2kRgbaAlpha;

pub(super) fn htj2k_gray8_fixture(width: u32, height: u32) -> Vec<u8> {
    htj2k_gray8_fixture_with_levels(width, height, 1)
}

pub(super) fn classic_gray8_fixture(width: u32, height: u32) -> Vec<u8> {
    classic_gray8_fixture_with_tile_size(width, height, None)
}

pub(super) fn classic_gray8_fixture_with_tile_size(
    width: u32,
    height: u32,
    tile_size: Option<(u32, u32)>,
) -> Vec<u8> {
    let pixels = (0..width * height)
        .map(|index| (index & 0xff) as u8)
        .collect::<Vec<_>>();
    encode(
        &pixels,
        width,
        height,
        1,
        8,
        false,
        &EncodeOptions {
            reversible: true,
            num_decomposition_levels: 1,
            tile_size,
            ..EncodeOptions::default()
        },
    )
    .expect("encode classic J2K gray8")
}

/// A greyscale JP2 of [`classic_gray8_fixture`] followed by a truncated XML
/// box: a strict parse rejects it, and a lenient parse recovers it by
/// ignoring the box.
pub(super) fn lenient_trailing_metadata_jp2(width: u32, height: u32) -> Vec<u8> {
    let mut jp2 = wrap_j2k_codestream(
        &classic_gray8_fixture(width, height),
        J2kFileWrapOptions::jp2().with_color(J2kFileColorSpec::Enumerated(Colorspace::SGray)),
    )
    .expect("wrap gray JP2");
    jp2.extend_from_slice(&[0, 0, 0, 16, b'x', b'm', b'l', b' ']);
    jp2
}

pub(super) fn htj2k_gray8_fixture_with_levels(
    width: u32,
    height: u32,
    num_decomposition_levels: u8,
) -> Vec<u8> {
    let pixels = (0..width * height)
        .map(|index| (index & 0xff) as u8)
        .collect::<Vec<_>>();
    encode_htj2k(
        &pixels,
        width,
        height,
        1,
        8,
        false,
        &EncodeOptions {
            reversible: true,
            num_decomposition_levels,
            ..EncodeOptions::default()
        },
    )
    .expect("encode HTJ2K gray8")
}

/// Keep the encoded tile's ladder while declaring one extra level in the main header.
pub(super) fn with_shorter_tile_ladder(mut encoded: Vec<u8>) -> Vec<u8> {
    let marker = |bytes: &[u8], code| {
        bytes
            .windows(2)
            .position(|pair| pair == [0xff, code])
            .expect("fixture marker")
    };
    let cod = marker(&encoded, 0x52);
    let cod_len = usize::from(u16::from_be_bytes([encoded[cod + 2], encoded[cod + 3]]));
    let mut tile_headers = encoded[cod..cod + 2 + cod_len].to_vec();
    assert_eq!(encoded[cod + 4], 0, "fixture uses default precinct sizes");
    encoded[cod + 9] += 1;

    let qcd = marker(&encoded, 0x5c);
    let qcd_len = u16::from_be_bytes([encoded[qcd + 2], encoded[qcd + 3]]);
    let qcd_end = qcd + 2 + usize::from(qcd_len);
    tile_headers.extend_from_slice(&encoded[qcd..qcd_end]);
    assert_eq!(encoded[qcd + 4] & 0x1f, 0, "fixture is reversible");
    let last_step = encoded[qcd_end - 1];
    encoded[qcd + 2..qcd + 4].copy_from_slice(&(qcd_len + 3).to_be_bytes());
    encoded.splice(qcd_end..qcd_end, [last_step; 3]);

    let sot = marker(&encoded, 0x90);
    let psot = u32::from_be_bytes(encoded[sot + 6..sot + 10].try_into().unwrap());
    assert_ne!(psot, 0, "fixture has an explicit tile-part length");
    let psot = psot + u32::try_from(tile_headers.len()).unwrap();
    encoded[sot + 6..sot + 10].copy_from_slice(&psot.to_be_bytes());
    let tile_header_start = sot + 12;
    assert_eq!(
        &encoded[tile_header_start..tile_header_start + 2],
        &[0xff, 0x93]
    );
    encoded.splice(tile_header_start..tile_header_start, tile_headers);
    encoded
}

pub(super) fn rewrite_component_descriptor(bytes: &mut [u8], component: usize, descriptor: u8) {
    let siz_marker = bytes
        .windows(2)
        .position(|marker| marker == [0xff, 0x51])
        .expect("SIZ marker");
    bytes[siz_marker + 40 + component * 3] = descriptor;
}

pub(super) fn rgb8_fixture() -> Vec<u8> {
    let pixels = (0_u8..48).collect::<Vec<_>>();
    encode(
        &pixels,
        4,
        4,
        3,
        8,
        false,
        &EncodeOptions {
            reversible: true,
            num_decomposition_levels: 1,
            ..EncodeOptions::default()
        },
    )
    .expect("encode RGB8")
}

pub(super) fn four_component_fixture() -> Vec<u8> {
    let pixels = (0_u8..64).collect::<Vec<_>>();
    encode(
        &pixels,
        4,
        4,
        4,
        8,
        false,
        &EncodeOptions {
            reversible: true,
            num_decomposition_levels: 1,
            use_mct: false,
            ..EncodeOptions::default()
        },
    )
    .expect("encode four-component image")
}

fn rgba_channel_definitions(alpha_type: J2kChannelType) -> [J2kChannelDefinition; 4] {
    [
        J2kChannelDefinition {
            channel_index: 0,
            channel_type: J2kChannelType::Color,
            association: J2kChannelAssociation::Color { index: 1 },
        },
        J2kChannelDefinition {
            channel_index: 1,
            channel_type: J2kChannelType::Color,
            association: J2kChannelAssociation::Color { index: 2 },
        },
        J2kChannelDefinition {
            channel_index: 2,
            channel_type: J2kChannelType::Color,
            association: J2kChannelAssociation::Color { index: 3 },
        },
        J2kChannelDefinition {
            channel_index: 3,
            channel_type: alpha_type,
            association: J2kChannelAssociation::WholeImage,
        },
    ]
}

pub(super) fn wrap_rgba_jph(codestream: &[u8], alpha: Htj2kRgbaAlpha) -> Vec<u8> {
    wrap_rgba(codestream, alpha, J2kFileWrapOptions::jph())
}

/// Wrap a classic four-component codestream as JP2 with explicit alpha.
pub(super) fn wrap_rgba_jp2(codestream: &[u8], alpha: Htj2kRgbaAlpha) -> Vec<u8> {
    wrap_rgba(codestream, alpha, J2kFileWrapOptions::jp2())
}

fn wrap_rgba(codestream: &[u8], alpha: Htj2kRgbaAlpha, options: J2kFileWrapOptions) -> Vec<u8> {
    let alpha_type = match alpha {
        Htj2kRgbaAlpha::Straight => J2kChannelType::Opacity,
        Htj2kRgbaAlpha::Premultiplied => J2kChannelType::PremultipliedOpacity,
    };
    let channel_definitions = rgba_channel_definitions(alpha_type);
    wrap_j2k_codestream(
        codestream,
        options
            .with_color(J2kFileColorSpec::Enumerated(Colorspace::SRgb))
            .with_metadata(J2kFileBoxMetadata {
                palette: None,
                component_mappings: &[],
                channel_definitions: &channel_definitions,
            }),
    )
    .expect("wrap explicit RGBA image")
}

pub(super) fn signed_gray16_fixture(samples: &[i16], width: u32, height: u32) -> Vec<u8> {
    let bytes = samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect::<Vec<_>>();
    encode(
        &bytes,
        width,
        height,
        1,
        16,
        true,
        &EncodeOptions {
            reversible: true,
            num_decomposition_levels: 1,
            use_mct: false,
            ..EncodeOptions::default()
        },
    )
    .expect("encode signed gray16")
}

pub(super) fn htj2k_native_fixture(
    components: u16,
    precision: u8,
    signed: bool,
    width: u32,
    height: u32,
) -> Vec<u8> {
    htj2k_native_fixture_with_levels(components, precision, signed, width, height, 1)
}

pub(super) fn htj2k_native_fixture_with_levels(
    components: u16,
    precision: u8,
    signed: bool,
    width: u32,
    height: u32,
    levels: u8,
) -> Vec<u8> {
    let sample_count = width as usize * height as usize * components as usize;
    let bytes: Vec<u8> = if signed {
        let magnitude = 1_i32 << u32::from(precision - 1);
        (0..sample_count)
            .flat_map(|index| {
                let value = (i32::try_from(index).expect("small fixture") * 193 + 17)
                    % (magnitude * 2)
                    - magnitude;
                i16::try_from(value)
                    .expect("signed fixture value")
                    .to_le_bytes()
            })
            .collect()
    } else if precision <= 8 {
        (0..sample_count)
            .map(|index| {
                u8::try_from((index * 47 + 13) & ((1 << precision) - 1))
                    .expect("masked 8-bit fixture value")
            })
            .collect()
    } else {
        let modulus = 1_u32 << u32::from(precision);
        (0..sample_count)
            .flat_map(|index| {
                u16::try_from((u32::try_from(index).expect("small fixture") * 977 + 31) % modulus)
                    .expect("unsigned fixture value")
                    .to_le_bytes()
            })
            .collect()
    };
    encode_htj2k(
        &bytes,
        width,
        height,
        components,
        precision,
        signed,
        &EncodeOptions {
            reversible: true,
            num_decomposition_levels: levels,
            use_mct: false,
            ..EncodeOptions::default()
        },
    )
    .expect("encode native HTJ2K request fixture")
}

/// `codestream` with every no-quantization exponent of its main QCD raised
/// by `raise`, as the 16-bit T.803 `file7` streams code theirs: the header
/// then no longer bounds the reversible transforms within what `f32` holds.
pub(super) fn with_raised_qcd_exponents(codestream: &[u8], raise: u8) -> Vec<u8> {
    let mut bytes = codestream.to_vec();
    let mut at = 2;
    loop {
        let marker = u16::from_be_bytes([bytes[at], bytes[at + 1]]);
        assert_ne!(marker, 0xFF90, "a QCD in the main header");
        let length = usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
        if marker == 0xFF5C {
            assert_eq!(bytes[at + 4] & 0x1F, 0, "no quantization");
            for exponent in &mut bytes[at + 5..at + 2 + length] {
                *exponent += raise << 3;
            }
            return bytes;
        }
        at += 2 + length;
    }
}
