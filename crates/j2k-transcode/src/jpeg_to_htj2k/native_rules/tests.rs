// SPDX-License-Identifier: MIT OR Apache-2.0

//! Compare the transcoder's route selection with the result of encoding the
//! same coefficient image through each native 9/7 input route.

use j2k_native::{
    encode_precomputed_htj2k_97, encode_precomputed_htj2k_97_batch_with_accelerator,
    encode_preencoded_htj2k_97, encode_preencoded_htj2k_97_compact_owned_with_accelerator,
    encode_prequantized_htj2k_97, CpuOnlyJ2kEncodeStageAccelerator,
};

use super::super::batch::htj2k97_codeblock_options;
use super::super::canonical97::{
    canonical_97_wavelet_from_component, j2k_dwt97_from_wavelet_f32,
    prequantized_component_from_wavelet_f32, ComponentWavelet97F32,
};
use super::super::{
    component_sampling_for_jpeg, decomposition_levels_for_components, map_encode_error,
    validate_image_encode_options, validate_transcode_options, DctExtractOptions,
    JpegToHtj2kOptions, JpegToHtj2kScratch, TranscodeTimingReport,
};
use super::{compact_route_accepts, packet_route_accepts, JpegToHtj2kError};
use crate::htj2k97_codeblock_oracle::{
    htj2k97_level_total_bitplanes, validate_htj2k97_levels, MAX_HTJ2K_CODED_BITPLANES,
};
use crate::{
    validate_htj2k97_codeblock_options, CpuOnlyDctToWaveletStageAccelerator,
    Htj2k97CodeBlockOptions, Htj2kEncodeErrorKind, J2kSubBandType, PreencodedHtj2k97CompactImage,
    PrequantizedHtj2k97Component, PrequantizedHtj2k97Image,
};
use j2k::{PrecomputedHtj2k97Component, PrecomputedHtj2k97Image, PreencodedHtj2k97Image};
use j2k_test_support::{JPEG_BASELINE_420_16X16, JPEG_BASELINE_444_8X8, JPEG_GRAYSCALE_8X8};
use j2k_transcode_test_support::{compact_component, encode_component};

/// The canonical wavelets of one JPEG, as the transcoder hands them to the
/// native encoder.
struct CoefficientImage {
    width: u32,
    height: u32,
    sampling: Vec<(u8, u8)>,
    component_sizes: Vec<(usize, usize)>,
    levels: u8,
    wavelets: Vec<ComponentWavelet97F32>,
}

fn coefficient_image(jpeg: &[u8], requested_levels: u8) -> CoefficientImage {
    let dct = j2k_jpeg::transcode::extract_dct_blocks(jpeg, DctExtractOptions::dequantized_only())
        .expect("JPEG");
    let sampling =
        component_sampling_for_jpeg(&dct.components, dct.width, dct.height).expect("JPEG sampling");
    let levels = decomposition_levels_for_components(&dct.components, requested_levels)
        .expect("decomposition levels");
    let mut scratch = JpegToHtj2kScratch::default();
    let mut timings = TranscodeTimingReport::default();
    let wavelets = dct
        .components
        .iter()
        .map(|component| {
            canonical_97_wavelet_from_component(
                component,
                levels,
                &mut scratch,
                &mut CpuOnlyDctToWaveletStageAccelerator,
                &mut timings,
            )
            .expect("canonical 9/7 wavelet")
        })
        .collect();
    CoefficientImage {
        width: dct.width,
        height: dct.height,
        sampling,
        component_sizes: dct
            .components
            .iter()
            .map(|component| (component.width as usize, component.height as usize))
            .collect(),
        levels,
        wavelets,
    }
}

impl CoefficientImage {
    fn precomputed(&self, bit_depth: u8) -> PrecomputedHtj2k97Image {
        PrecomputedHtj2k97Image {
            width: self.width,
            height: self.height,
            bit_depth,
            signed: false,
            components: self
                .wavelets
                .iter()
                .zip(&self.sampling)
                .zip(&self.component_sizes)
                .map(|((wavelet, &(x_rsiz, y_rsiz)), &(width, height))| {
                    PrecomputedHtj2k97Component {
                        x_rsiz,
                        y_rsiz,
                        dwt: j2k_dwt97_from_wavelet_f32(wavelet, width, height)
                            .expect("precomputed bands"),
                    }
                })
                .collect(),
        }
    }

    fn prequantized_components(
        &self,
        options: Htj2k97CodeBlockOptions,
    ) -> Vec<PrequantizedHtj2k97Component> {
        self.wavelets
            .iter()
            .zip(&self.sampling)
            .map(|(wavelet, &(x_rsiz, y_rsiz))| {
                prequantized_component_from_wavelet_f32(wavelet, x_rsiz, y_rsiz, options)
                    .expect("canonical quantization")
            })
            .collect()
    }

    fn prequantized(&self, options: Htj2k97CodeBlockOptions) -> PrequantizedHtj2k97Image {
        PrequantizedHtj2k97Image {
            width: self.width,
            height: self.height,
            bit_depth: options.bit_depth,
            signed: false,
            components: self.prequantized_components(options),
        }
    }

    fn preencoded(&self, options: Htj2k97CodeBlockOptions) -> PreencodedHtj2k97Image {
        PreencodedHtj2k97Image {
            width: self.width,
            height: self.height,
            bit_depth: options.bit_depth,
            signed: false,
            components: self
                .prequantized_components(options)
                .into_iter()
                .map(encode_component)
                .collect(),
        }
    }

    fn compact(&self, options: Htj2k97CodeBlockOptions) -> PreencodedHtj2k97CompactImage {
        let preencoded = self.preencoded(options);
        let mut payload = Vec::new();
        let components = preencoded
            .components
            .into_iter()
            .map(|component| compact_component(component, &mut payload))
            .collect();
        PreencodedHtj2k97CompactImage {
            width: self.width,
            height: self.height,
            bit_depth: options.bit_depth,
            signed: false,
            payload,
            components,
        }
    }
}

/// Code-block options the coefficient image is built with: the request's,
/// or, where the request is outside the encoder's limits, the nearest options
/// that still build an image (the encoder rejects the request's options
/// before it reads the image).
fn image_codeblock_options(options: &JpegToHtj2kOptions, levels: u8) -> Htj2k97CodeBlockOptions {
    let requested = htj2k97_codeblock_options(&options.encode_options);
    if validate_htj2k97_levels(requested, levels).is_ok() {
        return requested;
    }
    let fallback = Htj2k97CodeBlockOptions {
        guard_bits: requested.guard_bits.min(7),
        ..requested
    };
    if validate_htj2k97_levels(fallback, levels).is_ok() {
        return fallback;
    }
    htj2k97_codeblock_options(&JpegToHtj2kOptions::lossy_97().encode_options)
}

/// What the transcoder decides before any transform: the error it returns,
/// or whether the packet-input and compact routes take the options.
fn transcoder_gate(
    options: &JpegToHtj2kOptions,
    image: &CoefficientImage,
) -> Result<(bool, bool), JpegToHtj2kError> {
    validate_transcode_options(options)?;
    validate_image_encode_options(
        options,
        image.width,
        image.height,
        &image.sampling,
        image.levels,
    )?;
    Ok((
        packet_route_accepts(&options.encode_options),
        compact_route_accepts(&options.encode_options),
    ))
}

type RouteOutcome = (&'static str, Result<(), JpegToHtj2kError>);

/// An edit of the transcode options that an option case applies.
type OptionsEdit = fn(&mut JpegToHtj2kOptions);

fn outcome<T>(result: j2k_native::EncodeResult<T>) -> Result<(), JpegToHtj2kError> {
    result.map(drop).map_err(map_encode_error)
}

/// The native encoder's verdict on every 9/7 coefficient-input route.
fn native_outcomes(options: &JpegToHtj2kOptions, image: &CoefficientImage) -> [RouteOutcome; 5] {
    let native = options.encode_options.to_native().expect("native options");
    let codeblock = image_codeblock_options(options, image.levels);
    [
        (
            "precomputed",
            outcome(encode_precomputed_htj2k_97(&image.precomputed(8), &native)),
        ),
        (
            "precomputed batch",
            outcome(encode_precomputed_htj2k_97_batch_with_accelerator(
                &[image.precomputed(8)],
                &native,
                &mut CpuOnlyJ2kEncodeStageAccelerator,
            )),
        ),
        (
            "prequantized",
            outcome(encode_prequantized_htj2k_97(
                &image.prequantized(codeblock),
                &native,
            )),
        ),
        (
            "preencoded",
            outcome(encode_preencoded_htj2k_97(
                &image.preencoded(codeblock),
                &native,
            )),
        ),
        (
            "compact",
            outcome(encode_preencoded_htj2k_97_compact_owned_with_accelerator(
                image.compact(codeblock),
                &native,
                &mut CpuOnlyJ2kEncodeStageAccelerator,
            )),
        ),
    ]
}

fn encode_error(error: &JpegToHtj2kError) -> &crate::Htj2kEncodeError {
    let JpegToHtj2kError::Encode(error) = error else {
        panic!("expected a native encode error, got {error:?}");
    };
    error
}

const PACKET_OPTION_CASES: [(&str, OptionsEdit); 11] = [
    ("tlm", |o| o.encode_options.write_tlm = true),
    ("plt", |o| o.encode_options.write_plt = true),
    ("plm", |o| o.encode_options.write_plm = true),
    ("ppm", |o| o.encode_options.write_ppm = true),
    ("ppt", |o| o.encode_options.write_ppt = true),
    ("sop", |o| o.encode_options.write_sop = true),
    ("eph", |o| o.encode_options.write_eph = true),
    ("ppm+ppt", |o| {
        o.encode_options.write_ppm = true;
        o.encode_options.write_ppt = true;
    }),
    ("tile-part limit 0", |o| {
        o.encode_options.tile_part_packet_limit = Some(0);
    }),
    ("tile-part limit 1", |o| {
        o.encode_options.tile_part_packet_limit = Some(1);
    }),
    ("plt+sop+eph layers 2", |o| {
        o.encode_options.write_plt = true;
        o.encode_options.write_sop = true;
        o.encode_options.write_eph = true;
        o.encode_options.num_layers = 2;
    }),
];

/// One-factor option variants on top of `lossy_97`, for one image.
fn option_cases(image: &CoefficientImage) -> Vec<(String, JpegToHtj2kOptions)> {
    let mut cases = Vec::new();
    let mut push = |name: String, edit: &dyn Fn(&mut JpegToHtj2kOptions)| {
        let mut options = JpegToHtj2kOptions::lossy_97();
        options.encode_options.num_decomposition_levels = image.levels;
        edit(&mut options);
        cases.push((name, options));
    };
    push("default".into(), &|_| {});
    for guard_bits in [0, 1, 2, 7, 8] {
        push(format!("guard {guard_bits}"), &|o| {
            o.encode_options.guard_bits = guard_bits;
        });
    }
    for (layers, targets) in [
        (0, vec![]),
        (2, vec![]),
        (32, vec![]),
        (33, vec![]),
        (1, vec![4096]),
        (2, vec![512, 4096]),
        (1, vec![1, 2]),
    ] {
        push(format!("layers {layers} targets {targets:?}"), &|o| {
            o.encode_options.num_layers = layers;
            o.encode_options
                .quality_layer_byte_targets
                .clone_from(&targets);
        });
    }
    let (width, height) = (image.width, image.height);
    for tile in [
        (width, height),
        (width + 1, height + 7),
        (width - 1, height),
        (width, height - 1),
        (0, height),
        (width, 0),
        (u32::MAX, u32::MAX),
    ] {
        push(format!("tile {tile:?}"), &|o| {
            o.encode_options.tile_size = Some(tile);
        });
    }
    let mut differing = image.sampling.clone();
    differing[0] = (2, 2);
    let mut extra = image.sampling.clone();
    extra.push((1, 1));
    for sampling in [image.sampling.clone(), differing, extra, Vec::new()] {
        push(format!("sampling {sampling:?}"), &|o| {
            o.encode_options.component_sampling = Some(sampling.clone());
        });
    }
    for (name, edit) in PACKET_OPTION_CASES {
        push(name.into(), &edit);
    }
    push("precincts at the code-block limit".into(), &|o| {
        let precincts = &mut o.encode_options.precinct_exponents;
        *precincts = vec![(7, 7); usize::from(image.levels) + 1];
        precincts[0] = (6, 6);
    });
    for exponents in [(0, 0), (8, 0), (9, 0), (5, 5)] {
        push(format!("code-block {exponents:?}"), &|o| {
            o.encode_options.code_block_width_exp = exponents.0;
            o.encode_options.code_block_height_exp = exponents.1;
        });
    }
    for scale in [f32::NAN, 0.0, 1.0e-30] {
        push(format!("scale {scale}"), &|o| {
            o.encode_options.irreversible_quantization_scale = scale;
        });
    }
    push("tile and layers 2".into(), &|o| {
        o.encode_options.tile_size = Some((width, height));
        o.encode_options.num_layers = 2;
    });
    cases
}

/// Check each native route's result and error kind against the transcoder's
/// option checks. Packet routes reject all explicit tiles, even a zero-size
/// tile that the precomputed route reports as invalid input.
#[test]
fn native_rules_agree_with_the_native_encoder() {
    for (name, jpeg) in [
        ("gray 8x8", JPEG_GRAYSCALE_8X8),
        ("4:4:4 8x8", JPEG_BASELINE_444_8X8),
        ("4:2:0 16x16", JPEG_BASELINE_420_16X16),
    ] {
        for requested_levels in [1, 2, 3] {
            let image = coefficient_image(jpeg, requested_levels);
            for (case, options) in option_cases(&image) {
                let context = format!("{name}, {} levels, {case}", image.levels);
                let gate = transcoder_gate(&options, &image);
                for (route, outcome) in native_outcomes(&options, &image) {
                    let expected = match &gate {
                        Err(error) => {
                            let error = encode_error(error);
                            if route == "precomputed"
                                && !error.to_string().contains("9/7 code-block")
                            {
                                let actual = outcome.as_ref().expect_err(&context);
                                assert_eq!(encode_error(actual), error, "{context}");
                            }
                            // Packet routes reject all explicit tiles before checking their dimensions.
                            if route != "precomputed"
                                && matches!(options.encode_options.tile_size, Some((0, _) | (_, 0)))
                            {
                                assert_eq!(
                                    error.kind(),
                                    Htj2kEncodeErrorKind::InvalidInput,
                                    "{context}"
                                );
                                Err(Htj2kEncodeErrorKind::Unsupported)
                            } else {
                                Err(error.kind())
                            }
                        }
                        Ok((packet, compact)) => {
                            let supported = match route {
                                "precomputed" => true,
                                "compact" => *compact,
                                _ => *packet,
                            };
                            if supported {
                                Ok(())
                            } else {
                                Err(Htj2kEncodeErrorKind::Unsupported)
                            }
                        }
                    };
                    assert_eq!(
                        outcome.map_err(|e| encode_error(&e).kind()),
                        expected,
                        "{context} {route}"
                    );
                }
            }
        }
    }
}

/// The smallest power-of-two fraction of `scale` at which the most
/// bitplanes any subband of a `levels`-deep decomposition needs reaches
/// `bitplanes`.
fn scale_reaching(options: Htj2k97CodeBlockOptions, levels: u8, bitplanes: u8) -> f32 {
    let mut scale = 1.0f32;
    loop {
        let candidate = Htj2k97CodeBlockOptions {
            irreversible_quantization_scale: scale,
            ..options
        };
        let most = (1..=levels)
            .flat_map(|level| {
                [
                    J2kSubBandType::LowLow,
                    J2kSubBandType::HighLow,
                    J2kSubBandType::LowHigh,
                    J2kSubBandType::HighHigh,
                ]
                .into_iter()
                .filter(move |&subband| subband != J2kSubBandType::LowLow || level == levels)
                .map(move |subband| {
                    htj2k97_level_total_bitplanes(candidate, subband, level, levels)
                })
            })
            .max()
            .expect("subbands");
        if most >= bitplanes {
            assert_eq!(most, bitplanes, "scale {scale} skips {bitplanes} bitplanes");
            return scale;
        }
        scale *= 0.5;
        assert!(scale > 0.0, "no scale reaches {bitplanes} bitplanes");
    }
}

/// One boundary case: code-block options, the decomposition
/// depth they are used at, and whether every path accepts them.
type CodeblockLimitRow = (&'static str, Htj2k97CodeBlockOptions, u8, bool);

fn edited(
    base: Htj2k97CodeBlockOptions,
    edit: impl FnOnce(&mut Htj2k97CodeBlockOptions),
) -> Htj2k97CodeBlockOptions {
    let mut options = base;
    edit(&mut options);
    options
}

/// Boundary cases for the default 9/7 code-block options.
fn codeblock_limit_rows(base: Htj2k97CodeBlockOptions) -> Vec<CodeblockLimitRow> {
    let max = MAX_HTJ2K_CODED_BITPLANES;
    let at_most = scale_reaching(base, 1, max);
    let beyond = scale_reaching(base, 1, max + 1);
    let guard_7 = edited(base, |o| o.guard_bits = 7);
    let guard_7_at_most = scale_reaching(guard_7, 1, max);
    // Deeper bands take finer steps: a scale one level allows can be too fine
    // for three levels.
    let deep_beyond = scale_reaching(base, 3, max + 1);
    // The rows reach the boundary: one level needs exactly 31 bitplanes at
    // `at_most`, and three levels pass 31 at a coarser scale.
    assert!(at_most > beyond && deep_beyond > beyond);
    let scaled = |scale: f32| edited(base, |o| o.irreversible_quantization_scale = scale);
    let code_block = |width_exp: u8, height_exp: u8| {
        edited(base, |o| {
            o.code_block_width_exp = width_exp;
            o.code_block_height_exp = height_exp;
        })
    };
    vec![
        ("default", base, 1, true),
        ("guard 0", edited(base, |o| o.guard_bits = 0), 1, true),
        ("guard 7", guard_7, 1, true),
        ("guard 8", edited(base, |o| o.guard_bits = 8), 1, false),
        ("bit depth 16", edited(base, |o| o.bit_depth = 16), 1, true),
        ("bit depth 17", edited(base, |o| o.bit_depth = 17), 1, false),
        ("bit depth 30", edited(base, |o| o.bit_depth = 30), 1, false),
        ("code-block 4x4", code_block(0, 0), 1, true),
        ("code-block 1024x4", code_block(8, 0), 1, true),
        ("code-block 2048x4", code_block(9, 0), 1, false),
        ("code-block 128x128", code_block(5, 5), 1, false),
        ("scale NaN", scaled(f32::NAN), 1, false),
        ("scale 0", scaled(0.0), 1, false),
        (
            "HH scale 0",
            edited(base, |o| {
                o.irreversible_quantization_subband_scales.high_high = 0.0;
            }),
            1,
            false,
        ),
        ("31 bitplanes", scaled(at_most), 1, true),
        ("32 bitplanes", scaled(beyond), 1, false),
        (
            "guard 7, 31 bitplanes",
            edited(guard_7, |o| {
                o.irreversible_quantization_scale = guard_7_at_most;
            }),
            1,
            true,
        ),
        (
            "three levels, 31 bitplanes at one level",
            scaled(at_most),
            3,
            false,
        ),
        ("three levels, 32 bitplanes", scaled(deep_beyond), 3, false),
    ]
}

/// The shared validator, the CPU canonical route and the native encoder all
/// accept `requested`, or all refuse it.
fn assert_codeblock_row(
    (name, requested, _, accepted): CodeblockLimitRow,
    image: &CoefficientImage,
) {
    // Rows hold the requested guard bits. Code-block options carry the
    // effective count, at least two for 9/7, as the transcoder passes it.
    let options = Htj2k97CodeBlockOptions {
        guard_bits: requested.guard_bits.max(2),
        ..requested
    };
    let validator = if image.levels == 1 {
        validate_htj2k97_codeblock_options(options).map(drop)
    } else {
        validate_htj2k97_levels(options, image.levels).map(drop)
    };
    assert_eq!(
        validator.is_ok(),
        accepted,
        "validator, {name}: {validator:?}"
    );
    let cpu = prequantized_component_from_wavelet_f32(&image.wavelets[0], 1, 1, options);
    assert_eq!(cpu.is_ok(), accepted, "CPU canonical route, {name}");

    // The native encoder quantizes the same bands itself.
    let native = j2k_native::EncodeOptions {
        guard_bits: requested.guard_bits,
        code_block_width_exp: options.code_block_width_exp,
        code_block_height_exp: options.code_block_height_exp,
        irreversible_quantization_scale: options.irreversible_quantization_scale,
        irreversible_quantization_subband_scales: options.irreversible_quantization_subband_scales,
        ..JpegToHtj2kOptions::lossy_97()
            .encode_options
            .to_native()
            .expect("native options")
    };
    let precomputed = encode_precomputed_htj2k_97(&image.precomputed(options.bit_depth), &native);
    assert_eq!(
        precomputed.is_ok(),
        accepted,
        "native precomputed route, {name}: {precomputed:?}"
    );
    if let Ok(component) = cpu {
        let prequantized = PrequantizedHtj2k97Image {
            width: image.width,
            height: image.height,
            bit_depth: options.bit_depth,
            signed: false,
            components: vec![component],
        };
        assert!(
            encode_prequantized_htj2k_97(&prequantized, &native).is_ok(),
            "native prequantized route, {name}"
        );
    }
}

/// Which 9/7 code-block options (bit depth, guard bits,
/// code-block exponents, quantization scale) are valid. The shared validator,
/// the CPU canonical route and the native encoder must give the same answer.
#[test]
fn codeblock_limits_agree_across_validator_cpu_route_and_native_encoder() {
    let base = Htj2k97CodeBlockOptions {
        bit_depth: 8,
        guard_bits: 2,
        code_block_width_exp: 4,
        code_block_height_exp: 4,
        irreversible_quantization_scale: 1.9,
        irreversible_quantization_subband_scales:
            j2k::IrreversibleQuantizationSubbandScales::default(),
    };
    let one_level = coefficient_image(JPEG_GRAYSCALE_8X8, 1);
    let three_levels = coefficient_image(JPEG_GRAYSCALE_8X8, 3);
    assert_eq!(three_levels.levels, 3);
    for row in codeblock_limit_rows(base) {
        let image = if row.2 == 1 {
            &one_level
        } else {
            &three_levels
        };
        assert_codeblock_row(row, image);
    }
}

/// The guard-bit copy agrees with the native encoder's quantization marker
/// field: the transcoder accepts what a pixel encode accepts.
#[test]
fn guard_bit_limit_matches_the_native_encoder() {
    for guard_bits in 0..=9 {
        let native = j2k_native::EncodeOptions {
            guard_bits,
            reversible: false,
            use_mct: false,
            num_decomposition_levels: 1,
            ..j2k_native::EncodeOptions::default()
        };
        let encoded = j2k_native::encode(&[0; 64], 8, 8, 1, 8, false, &native);
        let mut options = JpegToHtj2kOptions::lossy_97();
        options.encode_options.guard_bits = guard_bits;
        assert_eq!(
            validate_transcode_options(&options).is_ok(),
            encoded.is_ok(),
            "guard {guard_bits}: {encoded:?}"
        );
    }
}
