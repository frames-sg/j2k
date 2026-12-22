// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{Htj2kRgbaAlpha, Htj2kRgbaFixture, Htj2kRgbaSamples};
use j2k::{
    wrap_j2k_codestream, J2kChannelAssociation, J2kChannelDefinition, J2kChannelType,
    J2kFileBoxMetadata, J2kFileColorSpec, J2kFileWrapOptions,
};
use j2k_core::Colorspace;

/// Wrap a four-channel HT codestream with its alpha channel definition.
pub fn wrap_rgba_jph(codestream: &[u8], alpha: Htj2kRgbaAlpha) -> Vec<u8> {
    wrap_rgba_container(codestream, alpha, J2kFileWrapOptions::jph())
}

/// Wrap a four-channel classic codestream with its alpha channel definition.
pub fn wrap_rgba_jp2(codestream: &[u8], alpha: Htj2kRgbaAlpha) -> Vec<u8> {
    wrap_rgba_container(codestream, alpha, J2kFileWrapOptions::jp2())
}

/// Encode the fixture with the requested classic decomposition depth and wrap it as JP2.
///
/// # Panics
/// Panics if the fixture cannot be encoded.
pub fn wrap_classic_rgba_jp2(fixture: &Htj2kRgbaFixture, levels: u8) -> Vec<u8> {
    let bytes = samples_as_encoded_bytes(&fixture.samples);
    let codestream = j2k_native::encode(
        &bytes,
        fixture.width,
        fixture.height,
        4,
        fixture.bit_depth,
        fixture.signed,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: levels,
            use_mct: fixture.use_mct,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode classic RGBA fixture");
    wrap_rgba_jp2(&codestream, fixture.alpha)
}

fn samples_as_encoded_bytes(samples: &Htj2kRgbaSamples) -> Vec<u8> {
    match samples {
        Htj2kRgbaSamples::U8(samples) => samples.clone(),
        Htj2kRgbaSamples::U16(samples) => samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect(),
        Htj2kRgbaSamples::I16(samples) => samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect(),
    }
}

fn wrap_rgba_container(
    codestream: &[u8],
    alpha: Htj2kRgbaAlpha,
    options: J2kFileWrapOptions<'_>,
) -> Vec<u8> {
    let alpha_type = match alpha {
        Htj2kRgbaAlpha::Straight => J2kChannelType::Opacity,
        Htj2kRgbaAlpha::Premultiplied => J2kChannelType::PremultipliedOpacity,
    };
    let definitions = [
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
    ];
    wrap_j2k_codestream(
        codestream,
        options
            .with_color(J2kFileColorSpec::Enumerated(Colorspace::SRgb))
            .with_metadata(J2kFileBoxMetadata {
                palette: None,
                component_mappings: &[],
                channel_definitions: &definitions,
            }),
    )
    .expect("wrap RGBA container")
}
