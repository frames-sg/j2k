// SPDX-License-Identifier: MIT OR Apache-2.0

//! Explicit Metal accepts and rejects encode options as the CPU does, and
//! rejects what no native encoder route accepts before any Metal dispatch.
//!
//! Set `J2K_REQUIRE_METAL_RUNTIME=1` to fail instead of skipping when no
//! Metal device is available.

#![cfg(target_os = "macos")]

use j2k_native::J2kEncodeStageAccelerator;
use j2k_test_support::{JPEG_BASELINE_420_16X16, JPEG_GRAYSCALE_8X8};
use j2k_transcode::{
    JpegTileBatchInput, JpegToHtj2kError, JpegToHtj2kOptions, JpegToHtj2kTranscoder,
};
use j2k_transcode_metal::MetalDctToWaveletStageAccelerator;
use j2k_transcode_test_support::transcode97_matrix::lossy_97_scale_needing_bitplanes;

fn should_run_metal_runtime() -> bool {
    j2k_test_support::metal_runtime_gate(module_path!())
}

/// An encode accelerator with the trait defaults: a batch of float bands is
/// offered to the native batch API, which shares Tier-1 across tiles.
struct SharedTier1Encode;

impl J2kEncodeStageAccelerator for SharedTier1Encode {}

fn cpu(jpeg: &[u8], options: &JpegToHtj2kOptions) -> Result<Vec<u8>, String> {
    JpegToHtj2kTranscoder::default()
        .transcode(jpeg, options)
        .map(|encoded| encoded.codestream)
        .map_err(|error| error.to_string())
}

/// Explicit Metal single and batch codestreams, and the Metal 9/7 work it
/// attempted.
fn metal(jpeg: &[u8], options: &JpegToHtj2kOptions) -> (Result<Vec<Vec<u8>>, String>, usize) {
    let mut transcoder = JpegToHtj2kTranscoder::default();
    let mut single_accelerator = MetalDctToWaveletStageAccelerator::new_explicit();
    let single = transcoder
        .transcode_with_accelerator(jpeg, options, &mut single_accelerator)
        .map(|encoded| encoded.codestream);
    let tiles = [JpegTileBatchInput { bytes: jpeg }; 3];
    let mut batch_accelerator = MetalDctToWaveletStageAccelerator::new_explicit();
    let batch = transcoder.transcode_batch_with_accelerators(
        &tiles,
        options,
        &mut batch_accelerator,
        &mut SharedTier1Encode,
    );
    let attempts = [&single_accelerator, &batch_accelerator]
        .into_iter()
        .map(|accelerator| {
            accelerator.dwt97_attempts()
                + accelerator.dwt97_batch_attempts()
                + accelerator.htj2k97_codeblock_batch_attempts()
        })
        .sum();
    let codestreams = single.and_then(|single| {
        let mut codestreams = vec![single];
        for tile in batch?.tiles {
            codestreams.push(tile?.codestream);
        }
        Ok(codestreams)
    });
    (
        codestreams.map_err(|error: JpegToHtj2kError| error.to_string()),
        attempts,
    )
}

fn assert_metal_matches_cpu(jpeg: &[u8], options: &JpegToHtj2kOptions, context: &str) {
    let expected = cpu(jpeg, options).unwrap_or_else(|error| panic!("{context} CPU: {error}"));
    let (codestreams, attempts) = metal(jpeg, options);
    let codestreams = codestreams.unwrap_or_else(|error| panic!("{context} Metal: {error}"));
    assert!(attempts > 0, "{context}: Metal took no work");
    for codestream in codestreams {
        assert_eq!(
            codestream, expected,
            "{context}: Metal bytes differ from the CPU"
        );
    }
}

fn assert_metal_rejects_like_cpu(jpeg: &[u8], options: &JpegToHtj2kOptions, context: &str) {
    let expected = cpu(jpeg, options).expect_err(context);
    let (codestreams, attempts) = metal(jpeg, options);
    assert_eq!(codestreams, Err(expected), "{context}");
    assert_eq!(attempts, 0, "{context}: Metal ran before the rejection");
}

/// Report input (a) on Metal: the JPEG's own sampling, requested explicitly,
/// used to make the Metal code-block route fail.
#[test]
fn explicit_metal_accepts_requested_sampling_equal_to_the_jpeg() {
    if !should_run_metal_runtime() {
        return;
    }
    for (name, jpeg, sampling) in [
        ("gray", JPEG_GRAYSCALE_8X8, vec![(1, 1)]),
        (
            "4:2:0",
            JPEG_BASELINE_420_16X16,
            vec![(1, 1), (2, 2), (2, 2)],
        ),
    ] {
        let mut options = JpegToHtj2kOptions::lossy_97();
        options.encode_options.component_sampling = Some(sampling);
        assert_metal_matches_cpu(jpeg, &options, name);
    }
}

/// A sampling other than the JPEG's is rejected on Metal as on the CPU,
/// before any Metal work.
#[test]
fn explicit_metal_rejects_differing_sampling_before_dispatch() {
    if !should_run_metal_runtime() {
        return;
    }
    let mut options = JpegToHtj2kOptions::lossy_97();
    options.encode_options.component_sampling = Some(vec![(2, 2)]);
    assert_metal_rejects_like_cpu(JPEG_GRAYSCALE_8X8, &options, "differing sampling");
}

/// Report input (c) on Metal: a whole-image tile or one byte target used to
/// fail in a Metal batch whose encode accelerator shares Tier-1 across tiles.
#[test]
fn explicit_metal_batch_encodes_a_whole_image_tile_and_a_byte_target() {
    if !should_run_metal_runtime() {
        return;
    }
    let mut tile = JpegToHtj2kOptions::lossy_97();
    tile.encode_options.tile_size = Some((8, 8));
    assert_metal_matches_cpu(JPEG_GRAYSCALE_8X8, &tile, "whole-image tile");

    let mut target = JpegToHtj2kOptions::lossy_97();
    target.encode_options.quality_layer_byte_targets = vec![96];
    assert_metal_matches_cpu(JPEG_GRAYSCALE_8X8, &target, "byte target");
}

/// Finding 2 on Metal: 31 coded bitplanes, which the native encoder takes,
/// used to be refused by the shared validator; options the encoder refuses
/// used to run the Metal transform first.
#[test]
fn explicit_metal_takes_31_bitplanes_and_refuses_what_the_encoder_refuses() {
    if !should_run_metal_runtime() {
        return;
    }
    let mut at_limit = JpegToHtj2kOptions::lossy_97();
    at_limit.encode_options.irreversible_quantization_scale = lossy_97_scale_needing_bitplanes(31);
    assert_metal_matches_cpu(JPEG_GRAYSCALE_8X8, &at_limit, "31 bitplanes");

    let mut beyond = JpegToHtj2kOptions::lossy_97();
    beyond.encode_options.irreversible_quantization_scale = lossy_97_scale_needing_bitplanes(32);
    assert_metal_rejects_like_cpu(JPEG_GRAYSCALE_8X8, &beyond, "32 bitplanes");

    let mut guard = JpegToHtj2kOptions::lossy_97();
    guard.encode_options.guard_bits = 8;
    assert_metal_rejects_like_cpu(JPEG_GRAYSCALE_8X8, &guard, "guard bits 8");
}
