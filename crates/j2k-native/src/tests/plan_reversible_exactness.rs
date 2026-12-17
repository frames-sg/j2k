// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decode plans run the reversible 5/3 and colour transforms in `f32` with
//! no check of the decoded coefficients, so every plan builder refuses a
//! stream whose header doesn't prove those transforms exact: one the image
//! decoder decodes with integers, or checks after Tier-1. The refusal is an
//! unsupported feature, not `DirectPlanUnsupported`, which the GPU adapters
//! take as a reason to try another route, and comes before any refusal of
//! the stream's tile or component layout. Ordinary lossless streams still
//! plan.

use j2k_test_support::{
    coarse_bands_raised, exponent_of_24_bits, qcd_coded_bitplanes, qcd_guard_bits,
    with_component_exponents, with_component_precision, with_qcd_exponents, with_roi_shift,
};

use super::lifting_mismatch::lifting_mismatch_codestream;
use crate::{
    encode, encode_htj2k, DecodeError, DecodeErrorClass, DecodeSettings, DecoderContext,
    DecodingError, EncodeOptions, Image,
};

/// The plan builders' refusal of a stream whose `f32` transforms the header
/// doesn't prove exact.
const NOT_EXACT: &str =
    "reversible transform values may exceed 2^24; the f32 plan transforms are not exact for this stream";

const SIZE: u32 = 64;
const LEVELS: u8 = 5;

/// A lossless `bits`-bit noise image of `components` components.
fn lossless(
    bits: u8,
    components: u16,
    mct: bool,
    high_throughput: bool,
    tile_size: Option<(u32, u32)>,
) -> Vec<u8> {
    let mut state = 0x2545_f491_u32;
    let bytes_per_sample = if bits <= 8 { 1 } else { 2 };
    let mut pixels = Vec::new();
    for _ in 0..SIZE * SIZE * u32::from(components) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let sample = state & ((1 << bits) - 1);
        pixels.extend_from_slice(&sample.to_le_bytes()[..bytes_per_sample]);
    }
    let options = EncodeOptions {
        num_decomposition_levels: LEVELS,
        reversible: true,
        use_mct: mct,
        tile_size,
        ..EncodeOptions::default()
    };
    if high_throughput {
        encode_htj2k(&pixels, SIZE, SIZE, components, bits, false, &options)
    } else {
        encode(&pixels, SIZE, SIZE, components, bits, false, &options)
    }
    .expect("encode lossless source")
}

const REGION: (u32, u32, u32, u32) = (5, 7, 33, 29);

/// The public plan builders.
#[derive(Clone, Copy, Debug)]
enum Builder {
    DirectGray,
    DirectGrayRegion,
    DirectColor,
    DirectColorRegion,
    ComponentGrid,
    ReferencedHtj2kRegion,
    ReferencedClassicRegion,
}

impl Builder {
    fn plan<'a>(
        self,
        image: &Image<'a>,
        context: &mut DecoderContext<'a>,
    ) -> Result<(), DecodeError> {
        match self {
            Self::DirectGray => image
                .build_direct_grayscale_plan_with_context(context)
                .map(drop),
            Self::DirectGrayRegion => image
                .build_direct_grayscale_plan_region_with_context(context, REGION)
                .map(drop),
            Self::DirectColor => image
                .build_direct_color_plan_with_context(context)
                .map(drop),
            Self::DirectColorRegion => image
                .build_direct_color_plan_region_with_context(context, REGION)
                .map(drop),
            Self::ComponentGrid => image
                .build_component_grid_color_plan_with_context(context)
                .map(drop),
            Self::ReferencedHtj2kRegion => image
                .build_referenced_htj2k_plan_region_with_context(context, REGION)
                .map(drop),
            Self::ReferencedClassicRegion => image
                .build_referenced_classic_plan_region_with_context(context, REGION)
                .map(drop),
        }
    }

    const fn is_referenced(self) -> bool {
        matches!(
            self,
            Self::ReferencedHtj2kRegion | Self::ReferencedClassicRegion
        )
    }
}

const ALL_BUILDERS: [Builder; 7] = [
    Builder::DirectGray,
    Builder::DirectGrayRegion,
    Builder::DirectColor,
    Builder::DirectColorRegion,
    Builder::ComponentGrid,
    Builder::ReferencedHtj2kRegion,
    Builder::ReferencedClassicRegion,
];

/// Every plan builder that takes a stream of `components` components with
/// or without the colour transform, coded classic or HT.
fn builders(components: u16, mct: bool, high_throughput: bool) -> Vec<Builder> {
    let mut builders = if components == 1 {
        vec![Builder::DirectGray, Builder::DirectGrayRegion]
    } else {
        vec![Builder::DirectColor, Builder::DirectColorRegion]
    };
    if components == 3 && !mct {
        builders.push(Builder::ComponentGrid);
    }
    builders.push(if high_throughput {
        Builder::ReferencedHtj2kRegion
    } else {
        Builder::ReferencedClassicRegion
    });
    builders
}

fn plan(bytes: &[u8], builder: Builder) -> Result<(), DecodeError> {
    let image = Image::new(bytes, &DecodeSettings::default()).expect("parse");
    let mut context = DecoderContext::default();
    builder.plan(&image, &mut context)
}

fn is_not_exact(error: &DecodeError) -> bool {
    *error == DecodeError::Decoding(DecodingError::UnsupportedFeature(NOT_EXACT))
        && error.classify() == (DecodeErrorClass::Unsupported { what: NOT_EXACT })
}

/// Streams the image decoder decodes with integers from Tier-1 on, or
/// checks after Tier-1, made from `source`.
fn unproven_variants(source: &[u8], bits: u8, components: u16) -> Vec<(String, Vec<u8>)> {
    let guard_bits = qcd_guard_bits(source);
    let mut variants = vec![
        (
            // 25 coefficient bits in the first band.
            "integers: exponent past 24 bits".to_string(),
            with_qcd_exponents(
                source,
                |band, exponent| {
                    if band == 1 {
                        26 - guard_bits
                    } else {
                        exponent
                    }
                },
            ),
        ),
        (
            "integers: 21-bit samples".to_string(),
            with_component_precision(source, 0, 21),
        ),
        (
            "integers: ROI shift of 25".to_string(),
            with_roi_shift(source, 0, 25),
        ),
        (
            "checked: coarse bands of 24 bits".to_string(),
            with_qcd_exponents(
                source,
                coarse_bands_raised(LEVELS, exponent_of_24_bits(source)),
            ),
        ),
    ];
    if components == 3 {
        variants.push((
            "checked: one component's coarse bands of 24 bits".to_string(),
            with_component_exponents(
                source,
                1,
                coarse_bands_raised(LEVELS, exponent_of_24_bits(source)),
            ),
        ));
    }
    if bits == 8 {
        // A shift that brings the bands to 31 coded bitplanes, the most an
        // HT code block holds: 21 with one guard bit, 20 with the two the
        // colour transform's encode writes. Past what five levels prove.
        let shift = 31 - qcd_coded_bitplanes(source);
        assert!(shift >= 20, "{shift}");
        variants.push((
            format!("checked: ROI shift of {shift}"),
            with_roi_shift(source, 0, shift),
        ));
    }
    variants
}

#[test]
fn plan_builders_refuse_streams_whose_f32_transforms_are_not_proven_exact() {
    let mut failures = Vec::new();
    let mut refusals = 0;
    for high_throughput in [false, true] {
        for (components, mct) in [(1, false), (3, true), (3, false)] {
            for tile_size in [None, Some((32, 32))] {
                for bits in [8, 12, 16] {
                    let source = lossless(bits, components, mct, high_throughput, tile_size);
                    let label = format!(
                        "{} {bits}-bit x{components} mct={mct} tiles={tile_size:?}",
                        if high_throughput { "HT" } else { "classic" },
                    );
                    for builder in builders(components, mct, high_throughput) {
                        if tile_size.is_some() && !builder.is_referenced() {
                            continue;
                        }
                        if let Err(error) = plan(&source, builder) {
                            failures.push(format!("{label} {builder:?}: ordinary stream: {error}"));
                            continue;
                        }
                        for (variant, bytes) in unproven_variants(&source, bits, components) {
                            match plan(&bytes, builder) {
                                Err(error) if is_not_exact(&error) => refusals += 1,
                                Err(error) => failures
                                    .push(format!("{label} {builder:?} {variant}: {error:?}")),
                                Ok(()) => {
                                    failures
                                        .push(format!("{label} {builder:?} {variant}: planned"));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(refusals > 300, "{refusals} refusals");
}

/// A builder refuses a stream whose transforms the header doesn't prove
/// exact as such even when it would refuse the stream for its layout: more
/// than one tile for the single-tile builders, the wrong component count,
/// the colour transform for the component grid. Tiles are 32x32 or the
/// whole image.
#[test]
fn plan_builders_refuse_inexact_transforms_before_the_stream_layout() {
    let mut failures = Vec::new();
    let mut layout_refusals = 0;
    for high_throughput in [false, true] {
        for (components, mct) in [(1, false), (2, false), (3, true), (3, false)] {
            for tile_size in [None, Some((32, 32))] {
                let bits = 16;
                let source = lossless(bits, components, mct, high_throughput, tile_size);
                let label = format!(
                    "{} x{components} mct={mct} tiles={tile_size:?}",
                    if high_throughput { "HT" } else { "classic" },
                );
                for builder in ALL_BUILDERS {
                    match plan(&source, builder) {
                        Err(DecodeError::Decoding(DecodingError::DirectPlanUnsupported(_))) => {
                            layout_refusals += 1;
                        }
                        // Planned, or refused for another reason: the test
                        // above covers the builders that take the stream.
                        _ => continue,
                    }
                    for (variant, bytes) in unproven_variants(&source, bits, components) {
                        match plan(&bytes, builder) {
                            Err(error) if is_not_exact(&error) => {}
                            Err(error) => {
                                failures.push(format!("{label} {builder:?} {variant}: {error:?}"));
                            }
                            Ok(()) => {
                                failures.push(format!("{label} {builder:?} {variant}: planned"));
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(layout_refusals >= 30, "{layout_refusals} layout refusals");
}

/// The constructed stream whose `f32` inverse 5/3 transform differs from
/// the integer one at one sample, every coefficient an integer `f32` holds.
#[test]
fn plan_builders_refuse_the_lifting_mismatch_construction() {
    for high_throughput in [false, true] {
        for components in [1, 3] {
            let bytes = lifting_mismatch_codestream(high_throughput, 32, components);
            for builder in ALL_BUILDERS {
                let result = plan(&bytes, builder);
                assert!(
                    result.as_ref().is_err_and(is_not_exact),
                    "HT={high_throughput} x{components} {builder:?}: {result:?}"
                );
            }
        }
    }
}
