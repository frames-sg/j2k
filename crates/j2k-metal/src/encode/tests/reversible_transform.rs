// SPDX-License-Identifier: MIT OR Apache-2.0

//! The lossless `reversible_transform` option on every Metal encode route:
//! the codestream's colour transform and guard bits follow the CPU encoder.

use super::*;

/// Odd sizes put partial code blocks at every level; both sides reach the
/// 64-sample minimum for a 5/3 level.
const WIDTH: u32 = 97;
const HEIGHT: u32 = 67;

#[derive(Debug, Clone, Copy)]
enum Route {
    /// `submit_lossless_batch` with padded input: the single-tile resident
    /// encode, which fuses the colour transform into the 5/3 kernel.
    SubmitPadded,
    /// `submit_lossless_batch` with copied input: the batched resident encode.
    SubmitCopyAndPad,
    /// `encode_lossless_batch_with_report` with two padded tiles.
    EncodeBatchWithReport,
    /// `submit_lossless_batch_to_metal`: resident codestreams in Metal buffers.
    SubmitToMetal,
}

const ROUTES: [Route; 4] = [
    Route::SubmitPadded,
    Route::SubmitCopyAndPad,
    Route::EncodeBatchWithReport,
    Route::SubmitToMetal,
];

/// Noise keeps every band busy, so a wrong transform changes the bytes.
fn noise_pixels(components: u16, seed: u32) -> Vec<u8> {
    let mut state = seed;
    (0..WIDTH as usize * HEIGHT as usize * usize::from(components))
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()[1]
        })
        .collect()
}

fn pixel_format(components: u16) -> PixelFormat {
    match components {
        1 => PixelFormat::Gray8,
        3 => PixelFormat::Rgb8,
        4 => PixelFormat::Rgba8,
        _ => panic!("no 8-bit Metal pixel format has {components} components"),
    }
}

/// COD's multiple component transform flag and QCD's guard bits, read from
/// the main-header marker segments.
fn mct_and_guard_bits(codestream: &[u8]) -> (bool, u8) {
    assert_eq!(codestream.get(..2), Some(&[0xFF, 0x4F][..]), "SOC");
    let (mut mct, mut guard_bits) = (None, None);
    let mut at = 2;
    while let Some(&[0xFF, marker, high, low]) = codestream.get(at..at + 4) {
        let segment = &codestream[at + 4..at + 2 + usize::from(u16::from_be_bytes([high, low]))];
        match marker {
            // Scod, progression order, layers (2 bytes), then the MCT flag.
            0x52 => mct = Some(segment[4] != 0),
            0x5C => guard_bits = Some(segment[0] >> 5),
            0x90 => break,
            _ => {}
        }
        at += 2 + usize::from(u16::from_be_bytes([high, low]));
    }
    (
        mct.expect("main header has a COD marker"),
        guard_bits.expect("main header has a QCD marker"),
    )
}

fn encode_on_route(
    route: Route,
    tiles: &[super::super::MetalLosslessEncodeTile<'_>],
    options: J2kLosslessEncodeOptions,
    session: &crate::MetalBackendSession,
) -> Result<Vec<Vec<u8>>, crate::Error> {
    let request = |staging| super::super::MetalLosslessEncodeBatchRequest {
        tiles,
        staging,
        config: super::super::MetalLosslessEncodeConfig::default(),
    };
    let padded = super::super::MetalEncodeInputStaging::AlreadyPaddedContiguous;
    match route {
        Route::SubmitPadded => {
            Ok(
                super::super::submit_lossless_batch(request(padded), &options, session)?
                    .wait()?
                    .into_iter()
                    .map(|encoded| encoded.codestream)
                    .collect(),
            )
        }
        Route::SubmitCopyAndPad => Ok(super::super::submit_lossless_batch(
            request(super::super::MetalEncodeInputStaging::CopyAndPad),
            &options,
            session,
        )?
        .wait()?
        .into_iter()
        .map(|encoded| encoded.codestream)
        .collect()),
        Route::EncodeBatchWithReport => Ok(super::super::encode_lossless_batch_with_report(
            request(padded),
            &options,
            session,
        )?
        .into_iter()
        .map(|outcome| outcome.encoded.codestream)
        .collect()),
        Route::SubmitToMetal => {
            super::super::submit_lossless_batch_to_metal(request(padded), &options, session)?
                .wait()?
                .outcomes
                .iter()
                .map(|outcome| outcome.encoded.codestream_bytes())
                .collect()
        }
    }
}

fn cpu_encode(pixels: &[u8], components: u16, options: J2kLosslessEncodeOptions) -> Vec<u8> {
    encode_j2k_lossless(
        J2kLosslessSamples::new(pixels, WIDTH, HEIGHT, components, 8, false)
            .expect("valid CPU samples"),
        &options.with_backend(EncodeBackendPreference::CpuOnly),
    )
    .expect("CPU lossless encode")
    .codestream
}

/// The CPU encoder's codestream with the resident route's 32x32 code blocks,
/// and the colour transform the CPU encoder chose for `options`.
fn resident_cpu_reference(
    pixels: &[u8],
    components: u16,
    options: J2kLosslessEncodeOptions,
) -> Vec<u8> {
    let samples = J2kLosslessSamples::new(pixels, WIDTH, HEIGHT, components, 8, false)
        .expect("valid CPU samples");
    let (use_mct, _) = mct_and_guard_bits(&cpu_encode(pixels, components, options));
    let levels = j2k::j2k_lossless_decomposition_levels_for_options(samples, options);
    assert_eq!(
        Some(levels),
        options.max_decomposition_levels,
        "the fixture runs the requested 5/3 levels",
    );
    let native = EncodeOptions {
        num_decomposition_levels: levels,
        reversible: true,
        code_block_width_exp: 3,
        code_block_height_exp: 3,
        use_ht_block_coding: options.block_coding_mode == J2kBlockCodingMode::HighThroughput,
        use_mct,
        validate_high_throughput_codestream: false,
        ..EncodeOptions::default()
    };
    j2k_native::encode(pixels, WIDTH, HEIGHT, components, 8, false, &native)
        .expect("CPU reference encode")
}

fn assert_decodes_to(codestream: &[u8], pixels: &[u8], label: &str) {
    let decoded = Image::new(codestream, &DecodeSettings::default())
        .unwrap_or_else(|error| panic!("{label}: codestream parses: {error:?}"))
        .decode_native()
        .unwrap_or_else(|error| panic!("{label}: codestream decodes: {error:?}"));
    assert!(decoded.data == pixels, "{label}: decoded pixels differ");
}

fn assert_same_codestream(actual: &[u8], expected: &[u8], label: &str) {
    let first_difference = actual
        .iter()
        .zip(expected)
        .position(|(actual, expected)| actual != expected);
    assert!(
        actual == expected,
        "{label}: codestream differs from the CPU encoder's (lengths {} / {}, first \
         difference at byte {first_difference:?})",
        actual.len(),
        expected.len(),
    );
}

/// Encodes `components` 8-bit samples on `route` and checks each codestream
/// against the CPU encoder: the same colour transform and guard bits,
/// lossless decoding, and the same bytes as the CPU encoder with the resident
/// code-block size. The batched classic route codes with selective arithmetic
/// coding bypass, which the CPU encoder does not, so its bytes always differ.
fn assert_route_matches_cpu(
    route: Route,
    components: u16,
    options: J2kLosslessEncodeOptions,
    session: &crate::MetalBackendSession,
) -> Result<(), crate::Error> {
    let frames = [
        noise_pixels(components, 0x2545_f491),
        noise_pixels(components, 0x9e37_79b9),
    ];
    let buffers: Vec<_> = frames
        .iter()
        .map(|pixels| {
            crate::benchmark_private_buffer_with_bytes(session, pixels)
                .expect("private Metal input buffer")
        })
        .collect();
    let tile_count = if matches!(route, Route::EncodeBatchWithReport) {
        2
    } else {
        1
    };
    let tiles: Vec<_> = buffers[..tile_count]
        .iter()
        .map(|buffer| super::super::MetalLosslessEncodeTile {
            buffer,
            byte_offset: 0,
            width: WIDTH,
            height: HEIGHT,
            pitch_bytes: WIDTH as usize * usize::from(components),
            output_width: WIDTH,
            output_height: HEIGHT,
            format: pixel_format(components),
        })
        .collect();
    let codestreams = encode_on_route(route, &tiles, options, session)?;
    assert_eq!(codestreams.len(), tile_count);
    for (index, (codestream, pixels)) in codestreams.iter().zip(&frames).enumerate() {
        let label = format!(
            "{route:?} {components} components {:?} {:?} max levels {:?} tile {index}",
            options.reversible_transform,
            options.block_coding_mode,
            options.max_decomposition_levels,
        );
        let cpu = cpu_encode(pixels, components, options);
        assert_eq!(
            mct_and_guard_bits(codestream),
            mct_and_guard_bits(&cpu),
            "{label}: COD colour transform and QCD guard bits",
        );
        assert_decodes_to(codestream, pixels, &label);
        if options.block_coding_mode == J2kBlockCodingMode::HighThroughput
            || matches!(route, Route::SubmitPadded)
        {
            assert_same_codestream(
                codestream,
                &resident_cpu_reference(pixels, components, options),
                &label,
            );
        }
    }
    Ok(())
}

fn transform_options(
    backend: EncodeBackendPreference,
    reversible_transform: ReversibleTransform,
    block_coding_mode: J2kBlockCodingMode,
    max_decomposition_levels: Option<u8>,
) -> J2kLosslessEncodeOptions {
    lossless_options! {
        backend: backend,
        block_coding_mode: block_coding_mode,
        max_decomposition_levels: max_decomposition_levels,
        reversible_transform: reversible_transform,
        validation: J2kEncodeValidation::External,
    }
}

const BLOCK_CODING_MODES: [J2kBlockCodingMode; 2] = [
    J2kBlockCodingMode::Classic,
    J2kBlockCodingMode::HighThroughput,
];
const TRANSFORMS: [ReversibleTransform; 2] =
    [ReversibleTransform::Rct53, ReversibleTransform::None53];
/// No 5/3 level runs the plain deinterleave; two run the fused 5/3 kernel on
/// the single-tile route.
const MAX_LEVELS: [Option<u8>; 2] = [Some(0), Some(2)];

/// With the device required, Gray and RGB tiles carry the colour transform
/// and guard bits the CPU encoder writes for the same options, on every route
/// to the resident encoder; RGBA tiles are refused.
#[test]
fn require_device_lossless_transform_matches_cpu_on_every_resident_route() {
    if !should_run_metal_runtime() {
        return;
    }

    let session = crate::MetalBackendSession::system_default().expect("Metal session");
    for route in ROUTES {
        for mode in BLOCK_CODING_MODES {
            for transform in TRANSFORMS {
                for levels in MAX_LEVELS {
                    let options = transform_options(
                        EncodeBackendPreference::RequireDevice,
                        transform,
                        mode,
                        levels,
                    );
                    for components in [1, 3] {
                        assert_route_matches_cpu(route, components, options, &session)
                            .unwrap_or_else(|error| {
                                panic!(
                                    "{route:?} {components} components {transform:?} {mode:?} \
                                     {levels:?}: {error:?}"
                                )
                            });
                    }
                    let rgba = assert_route_matches_cpu(route, 4, options, &session);
                    assert!(
                        matches!(rgba, Err(crate::Error::UnsupportedMetalRequest { .. })),
                        "{route:?} RGBA {transform:?} {mode:?} {levels:?}: {rgba:?}"
                    );
                }
            }
        }
    }
}

/// An Auto request for no colour transform yields an RGB codestream without
/// one, whichever route serves it.
#[test]
fn auto_lossless_none53_rgb_codestream_has_no_colour_transform_on_every_route() {
    if !should_run_metal_runtime() {
        return;
    }

    let session = crate::MetalBackendSession::system_default().expect("Metal session");
    for mode in BLOCK_CODING_MODES {
        let options = transform_options(
            EncodeBackendPreference::Auto,
            ReversibleTransform::None53,
            mode,
            Some(2),
        );
        for route in ROUTES {
            let pixels = noise_pixels(3, 0x2545_f491);
            let buffer = crate::benchmark_private_buffer_with_bytes(&session, &pixels)
                .expect("private Metal input buffer");
            let tile = super::super::MetalLosslessEncodeTile {
                buffer: &buffer,
                byte_offset: 0,
                width: WIDTH,
                height: HEIGHT,
                pitch_bytes: WIDTH as usize * 3,
                output_width: WIDTH,
                output_height: HEIGHT,
                format: PixelFormat::Rgb8,
            };
            let label = format!("Auto None53 {mode:?} {route:?}");
            let codestreams = encode_on_route(route, &[tile], options, &session)
                .unwrap_or_else(|error| panic!("{label}: {error:?}"));
            assert_eq!(
                mct_and_guard_bits(&codestreams[0]),
                (false, 1),
                "{label}: COD colour transform and QCD guard bits",
            );
            assert_decodes_to(&codestreams[0], &pixels, &label);
        }

        // The stage accelerator's resident HT tile route.
        let pixels = noise_pixels(3, 0x9e37_79b9);
        for (name, mut accelerator) in [
            (
                "auto host output",
                MetalEncodeStageAccelerator::for_auto_host_output(),
            ),
            (
                "host output benchmark",
                MetalEncodeStageAccelerator::for_host_output_benchmark(),
            ),
        ] {
            let label = format!("Auto None53 {mode:?} stage accelerator {name}");
            let encoded = encode_j2k_lossless_with_accelerator(
                J2kLosslessSamples::new(&pixels, WIDTH, HEIGHT, 3, 8, false)
                    .expect("valid samples"),
                &options,
                BackendKind::Metal,
                &mut accelerator,
            )
            .unwrap_or_else(|error| panic!("{label}: {error:?}"));
            assert_eq!(
                mct_and_guard_bits(&encoded.codestream),
                (false, 1),
                "{label}: COD colour transform and QCD guard bits",
            );
            assert_same_codestream(
                &encoded.codestream,
                &cpu_encode(&pixels, 3, options),
                &label,
            );
        }
    }
}

/// The resident plan takes the colour transform and guard bits the CPU
/// encoder derives from the options and component count.
#[test]
fn resident_plan_transform_matches_cpu_rule() {
    for components in [1u8, 3, 4] {
        let pixels = noise_pixels(u16::from(components), 0x2545_f491);
        for transform in TRANSFORMS {
            let options = transform_options(
                EncodeBackendPreference::RequireDevice,
                transform,
                J2kBlockCodingMode::HighThroughput,
                Some(2),
            );
            let plan = super::super::lossless_device_encode_plan(
                WIDTH, HEIGHT, components, 8, options, 32, 32,
            )
            .expect("plan result")
            .expect("supported plan");
            assert_eq!(
                (plan.use_mct, plan.guard_bits),
                mct_and_guard_bits(&cpu_encode(&pixels, u16::from(components), options)),
                "{components} components {transform:?}",
            );
        }
    }
}
