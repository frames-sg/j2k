// SPDX-License-Identifier: MIT OR Apache-2.0

//! Explicit CUDA accepts and rejects encode options as the CPU does, picks a
//! native encoder route that takes them, and rejects what no route takes
//! before any CUDA work.
//!
//! The tests need the `cuda-runtime` feature and a CUDA device; set
//! `J2K_REQUIRE_CUDA_RUNTIME=1` to fail instead of skipping without one.

#![cfg(feature = "cuda-runtime")]

use j2k_native::J2kEncodeStageAccelerator;
use j2k_test_support::{cuda_runtime_gate, JPEG_BASELINE_420_16X16, JPEG_GRAYSCALE_8X8};
use j2k_transcode::{
    EncodedTranscodeBatch, JpegTileBatchInput, JpegToHtj2kError, JpegToHtj2kOptions,
    JpegToHtj2kTranscoder,
};
use j2k_transcode_cuda::CudaDctToWaveletStageAccelerator;
use j2k_transcode_test_support::transcode97_matrix::lossy_97_scale_needing_bitplanes;

/// An edit of the transcode options that a test case applies.
type OptionsEdit = fn(&mut JpegToHtj2kOptions);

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

fn accelerators() -> [(&'static str, CudaDctToWaveletStageAccelerator); 2] {
    [
        (
            "host-bounce",
            CudaDctToWaveletStageAccelerator::new_explicit(),
        ),
        (
            "resident",
            CudaDctToWaveletStageAccelerator::new_explicit_resident_ht_encode(),
        ),
    ]
}

fn batch(
    jpeg: &[u8],
    options: &JpegToHtj2kOptions,
    accelerator: &mut CudaDctToWaveletStageAccelerator,
) -> Result<EncodedTranscodeBatch, JpegToHtj2kError> {
    let tiles = [JpegTileBatchInput { bytes: jpeg }; 3];
    JpegToHtj2kTranscoder::default().transcode_batch_with_accelerators(
        &tiles,
        options,
        accelerator,
        &mut SharedTier1Encode,
    )
}

/// Every explicit CUDA path encodes the CPU bytes. Returns the device HT
/// code-block dispatches of the resident batch.
fn assert_cuda_matches_cpu(jpeg: &[u8], options: &JpegToHtj2kOptions, context: &str) -> usize {
    let expected = cpu(jpeg, options).unwrap_or_else(|error| panic!("{context} CPU: {error}"));
    let mut single_accelerator = CudaDctToWaveletStageAccelerator::new_explicit();
    let single = JpegToHtj2kTranscoder::default()
        .transcode_with_accelerator(jpeg, options, &mut single_accelerator)
        .unwrap_or_else(|error| panic!("{context} CUDA single: {error}"));
    assert!(single.report.timings.accelerator_work_observed());
    assert_eq!(single.codestream, expected, "{context} CUDA single");
    let mut resident_ht_dispatches = 0;
    for (route, mut accelerator) in accelerators() {
        let encoded = batch(jpeg, options, &mut accelerator)
            .unwrap_or_else(|error| panic!("{context} CUDA {route}: {error}"));
        assert!(
            encoded.report.timings.accelerator_work_observed(),
            "{context} CUDA {route} did not dispatch"
        );
        if route == "resident" {
            resident_ht_dispatches = encoded.report.timings.dwt97_batch_ht_codeblock_dispatches;
        }
        for tile in encoded.tiles {
            let tile = tile.unwrap_or_else(|error| panic!("{context} CUDA {route} tile: {error}"));
            assert_eq!(tile.codestream, expected, "{context} CUDA {route} tile");
        }
    }
    resident_ht_dispatches
}

/// Every explicit CUDA path fails as the CPU does, before any CUDA work.
fn assert_cuda_rejects_like_cpu(jpeg: &[u8], options: &JpegToHtj2kOptions, context: &str) {
    let expected = cpu(jpeg, options).expect_err(context);
    for (route, mut accelerator) in accelerators() {
        let single = JpegToHtj2kTranscoder::default()
            .transcode_with_accelerator(jpeg, options, &mut accelerator)
            .map(drop)
            .map_err(|error| error.to_string());
        assert_eq!(
            single,
            Err(expected.clone()),
            "{context} CUDA {route} single"
        );
        let tiles = batch(jpeg, options, &mut accelerator).map(|encoded| {
            encoded
                .tiles
                .into_iter()
                .map(|tile| tile.map(drop).map_err(|error| error.to_string()))
                .collect::<Vec<_>>()
        });
        match tiles {
            Err(error) => assert_eq!(error.to_string(), expected, "{context} CUDA {route}"),
            Ok(tiles) => {
                for tile in tiles {
                    assert_eq!(tile, Err(expected.clone()), "{context} CUDA {route} tile");
                }
            }
        }
        assert_eq!(
            accelerator.dwt97_attempts()
                + accelerator.dwt97_batch_attempts()
                + accelerator.htj2k97_codeblock_batch_attempts(),
            0,
            "{context} CUDA {route}: CUDA ran before the rejection"
        );
    }
}

/// Report input (b): with resident HT encode, packet markers or a tile-part
/// limit used to select the compact payload route, which the native encoder
/// refuses for them. The owned preencoded route takes them, still encoding
/// on the device.
#[test]
fn explicit_cuda_resident_writes_packet_markers_when_required() {
    if !cuda_runtime_gate(module_path!()) {
        return;
    }
    let cases: [(&str, OptionsEdit); 4] = [
        ("PLT", |o| o.encode_options.write_plt = true),
        ("SOP and EPH", |o| {
            o.encode_options.write_sop = true;
            o.encode_options.write_eph = true;
        }),
        ("PPT", |o| o.encode_options.write_ppt = true),
        ("tile-part limit", |o| {
            o.encode_options.tile_part_packet_limit = Some(2);
        }),
    ];
    for (name, edit) in cases {
        for jpeg in [JPEG_GRAYSCALE_8X8, JPEG_BASELINE_420_16X16] {
            let mut options = JpegToHtj2kOptions::lossy_97();
            edit(&mut options);
            let device_ht = assert_cuda_matches_cpu(jpeg, &options, name);
            assert!(device_ht > 0, "{name}: HT encode left the device");
        }
    }
}

/// Report input (a) on CUDA: the JPEG's own sampling, requested explicitly,
/// used to make the CUDA code-block routes fail.
#[test]
fn explicit_cuda_accepts_requested_sampling_equal_to_the_jpeg_when_required() {
    if !cuda_runtime_gate(module_path!()) {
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
        assert_cuda_matches_cpu(jpeg, &options, name);
    }
}

/// Report input (c) on CUDA: a whole-image tile or one byte target used to
/// fail in a batch whose encode accelerator shares Tier-1 across tiles.
#[test]
fn explicit_cuda_batch_encodes_a_whole_image_tile_and_a_byte_target_when_required() {
    if !cuda_runtime_gate(module_path!()) {
        return;
    }
    let mut tile = JpegToHtj2kOptions::lossy_97();
    tile.encode_options.tile_size = Some((8, 8));
    assert_cuda_matches_cpu(JPEG_GRAYSCALE_8X8, &tile, "whole-image tile");

    let mut target = JpegToHtj2kOptions::lossy_97();
    target.encode_options.quality_layer_byte_targets = vec![96];
    assert_cuda_matches_cpu(JPEG_GRAYSCALE_8X8, &target, "byte target");
}

/// Finding 2 on CUDA: 31 coded bitplanes, which the native encoder takes,
/// used to be refused by the shared validator. The resident HT kernel takes
/// at most 30, so at 31 CUDA quantizes on the device and the CPU HT-encodes;
/// at 30 the device still HT-encodes. Options the encoder refuses fail before
/// any CUDA work.
#[test]
fn explicit_cuda_bitplane_limits_match_the_cpu_when_required() {
    if !cuda_runtime_gate(module_path!()) {
        return;
    }
    let mut kernel_limit = JpegToHtj2kOptions::lossy_97();
    kernel_limit.encode_options.irreversible_quantization_scale =
        lossy_97_scale_needing_bitplanes(30);
    let device_ht = assert_cuda_matches_cpu(JPEG_GRAYSCALE_8X8, &kernel_limit, "30 bitplanes");
    assert!(device_ht > 0, "30 bitplanes: HT encode left the device");

    let mut encoder_limit = JpegToHtj2kOptions::lossy_97();
    encoder_limit.encode_options.irreversible_quantization_scale =
        lossy_97_scale_needing_bitplanes(31);
    let device_ht = assert_cuda_matches_cpu(JPEG_GRAYSCALE_8X8, &encoder_limit, "31 bitplanes");
    assert_eq!(
        device_ht, 0,
        "31 bitplanes: the device HT kernel took the job"
    );

    let mut beyond = JpegToHtj2kOptions::lossy_97();
    beyond.encode_options.irreversible_quantization_scale = lossy_97_scale_needing_bitplanes(32);
    assert_cuda_rejects_like_cpu(JPEG_GRAYSCALE_8X8, &beyond, "32 bitplanes");

    let mut guard = JpegToHtj2kOptions::lossy_97();
    guard.encode_options.guard_bits = 8;
    assert_cuda_rejects_like_cpu(JPEG_GRAYSCALE_8X8, &guard, "guard bits 8");

    let mut sampling = JpegToHtj2kOptions::lossy_97();
    sampling.encode_options.component_sampling = Some(vec![(2, 2)]);
    assert_cuda_rejects_like_cpu(JPEG_GRAYSCALE_8X8, &sampling, "differing sampling");
}
