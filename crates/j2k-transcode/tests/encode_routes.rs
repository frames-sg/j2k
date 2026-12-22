// SPDX-License-Identifier: MIT OR Apache-2.0

//! One set of encode options succeeds or fails the same way on every
//! transcode path: binary32 and binary64 precision, single image and batch,
//! CPU and accelerated. The transcoder picks a native coefficient route that
//! accepts the options, and rejects what no route accepts before any
//! transform work.

use j2k::J2kEncodeStageAccelerator;
use j2k_test_support::{JPEG_BASELINE_420_16X16, JPEG_GRAYSCALE_8X8};
use j2k_transcode::accelerator::{
    DctGridI16ToHtj2k97CodeBlockJob, DctGridToDwt97Job, DctGridToHtj2k97CodeBlockJob,
    DctToWaveletStageAccelerator, Htj2k97CodeBlockOptions, PreencodedHtj2k97CompactBatch,
    PreencodedHtj2k97Component, PrequantizedHtj2k97Component, TranscodeStageError,
};
use j2k_transcode::{
    htj2k97_subband_total_bitplanes, jpeg_to_htj2k, jpeg_to_htj2k_batch, Dwt97TwoDimensional,
    EncodedTranscodeBatch, Htj2kEncodeErrorKind, J2kSubBandType, JpegTileBatchInput,
    JpegToHtj2kError, JpegToHtj2kOptions, JpegToHtj2kTranscoder, TranscodePrecision,
};
use j2k_transcode_test_support::transcode97_matrix::lossy_97_scale_needing_bitplanes;
use j2k_transcode_test_support::{
    canonical_codeblock_component, compact_component, encode_component, CanonicalStageAccelerator,
};

/// An edit of the transcode options that a test case applies.
type OptionsEdit = fn(&mut JpegToHtj2kOptions);

/// An encode accelerator that keeps the trait defaults, so a batch whose
/// components are all float bands is offered to the native batch API.
struct SharedTier1Encode;

impl J2kEncodeStageAccelerator for SharedTier1Encode {}

fn lossy(levels: u8) -> JpegToHtj2kOptions {
    let mut options = JpegToHtj2kOptions::lossy_97();
    options.encode_options.num_decomposition_levels = levels;
    options
}

fn single(jpeg: &[u8], options: &JpegToHtj2kOptions) -> Result<Vec<u8>, JpegToHtj2kError> {
    jpeg_to_htj2k(jpeg, options).map(|encoded| encoded.codestream)
}

fn batch_codestreams(
    result: Result<EncodedTranscodeBatch, JpegToHtj2kError>,
) -> Result<Vec<Vec<u8>>, String> {
    let batch = result.map_err(|error| error.to_string())?;
    batch
        .tiles
        .into_iter()
        .map(|tile| {
            tile.map(|encoded| encoded.codestream)
                .map_err(|error| error.to_string())
        })
        .collect()
}

fn cpu_batch(jpeg: &[u8], options: &JpegToHtj2kOptions) -> Result<Vec<Vec<u8>>, String> {
    let tiles = [JpegTileBatchInput { bytes: jpeg }; 2];
    batch_codestreams(jpeg_to_htj2k_batch(&tiles, options))
}

fn accelerated_batch<A: DctToWaveletStageAccelerator>(
    jpeg: &[u8],
    options: &JpegToHtj2kOptions,
    accelerator: &mut A,
) -> Result<Vec<Vec<u8>>, String> {
    let tiles = [JpegTileBatchInput { bytes: jpeg }; 3];
    batch_codestreams(
        JpegToHtj2kTranscoder::default().transcode_batch_with_accelerators(
            &tiles,
            options,
            accelerator,
            &mut SharedTier1Encode,
        ),
    )
}

fn with_precision(
    options: &JpegToHtj2kOptions,
    precision: TranscodePrecision,
) -> JpegToHtj2kOptions {
    let mut options = options.clone();
    options.precision = precision;
    options
}

/// Every path encodes `options` to the bytes the CPU encodes at its
/// precision, single and batched, with and without the accelerator.
fn assert_every_path_encodes(jpeg: &[u8], options: &JpegToHtj2kOptions, context: &str) {
    for precision in [TranscodePrecision::F32, TranscodePrecision::F64] {
        let options = with_precision(options, precision);
        let expected = single(jpeg, &options)
            .unwrap_or_else(|error| panic!("{context} {precision:?} single: {error}"));
        for tile in cpu_batch(jpeg, &options)
            .unwrap_or_else(|error| panic!("{context} {precision:?} batch: {error}"))
        {
            assert_eq!(tile, expected, "{context} {precision:?} batch tile");
        }
        let mut accelerator = CanonicalStageAccelerator::default();
        for tile in accelerated_batch(jpeg, &options, &mut accelerator)
            .unwrap_or_else(|error| panic!("{context} {precision:?} accelerated batch: {error}"))
        {
            assert_eq!(
                tile, expected,
                "{context} {precision:?} accelerated batch tile"
            );
        }
        if precision == TranscodePrecision::F32 {
            assert!(
                accelerator.jobs() > 0,
                "{context}: the accelerator took no work"
            );
        }
    }
}

/// Every path rejects `options` with the same native encode error, and the
/// accelerator takes no work. Returns that error's kind.
fn assert_every_path_rejects(
    jpeg: &[u8],
    options: &JpegToHtj2kOptions,
    context: &str,
) -> Htj2kEncodeErrorKind {
    let error = single(jpeg, options).expect_err(context);
    let JpegToHtj2kError::Encode(encode) = &error else {
        panic!("{context}: expected a native encode error, got {error:?}");
    };
    let kind = encode.kind();
    let message = error.to_string();
    for precision in [TranscodePrecision::F32, TranscodePrecision::F64] {
        let options = with_precision(options, precision);
        assert_eq!(
            single(jpeg, &options).map_err(|error| error.to_string()),
            Err(message.clone()),
            "{context} {precision:?} single"
        );
        assert_eq!(
            cpu_batch(jpeg, &options),
            Err(message.clone()),
            "{context} {precision:?} batch"
        );
        let mut accelerator = CanonicalStageAccelerator::default();
        assert_eq!(
            accelerated_batch(jpeg, &options, &mut accelerator),
            Err(message.clone()),
            "{context} {precision:?} accelerated batch"
        );
        let mut single_accelerator = CanonicalStageAccelerator::default();
        assert_eq!(
            JpegToHtj2kTranscoder::default()
                .transcode_with_accelerator(jpeg, &options, &mut single_accelerator)
                .map(drop)
                .map_err(|error| error.to_string()),
            Err(message.clone()),
            "{context} {precision:?} accelerated single"
        );
        assert_eq!(
            accelerator.jobs() + single_accelerator.jobs(),
            0,
            "{context} {precision:?}: transform work ran before the rejection"
        );
    }
    kind
}

/// Report input (a): `component_sampling` equal to the JPEG's own sampling
/// used to fail on the binary32 9/7 route and be ignored on binary64 and 5/3.
#[test]
fn requested_sampling_equal_to_the_jpeg_is_accepted_on_every_path() {
    for (name, jpeg, sampling) in [
        ("gray", JPEG_GRAYSCALE_8X8, vec![(1, 1)]),
        (
            "4:2:0",
            JPEG_BASELINE_420_16X16,
            vec![(1, 1), (2, 2), (2, 2)],
        ),
    ] {
        let mut options = lossy(1);
        let unrequested = single(jpeg, &options).expect("no requested sampling");
        options.encode_options.component_sampling = Some(sampling.clone());
        assert_eq!(
            single(jpeg, &options).expect("requested sampling equal to the JPEG's"),
            unrequested,
            "{name}"
        );
        assert_every_path_encodes(jpeg, &options, name);

        let mut lossless = JpegToHtj2kOptions::lossless_53();
        let unrequested = single(jpeg, &lossless).expect("5/3 without sampling");
        lossless.encode_options.component_sampling = Some(sampling);
        assert_eq!(
            single(jpeg, &lossless).expect("5/3 with the JPEG's sampling"),
            unrequested,
            "{name} 5/3"
        );
    }
}

/// A `component_sampling` other than the JPEG's used to be ignored by the
/// binary64 and 5/3 routes. Every route now rejects it before any transform.
#[test]
fn requested_sampling_that_differs_from_the_jpeg_is_rejected_on_every_path() {
    for (name, jpeg, sampling) in [
        ("gray", JPEG_GRAYSCALE_8X8, vec![(2, 2)]),
        (
            "4:2:0",
            JPEG_BASELINE_420_16X16,
            vec![(1, 1), (1, 1), (1, 1)],
        ),
        ("4:2:0 count", JPEG_BASELINE_420_16X16, vec![(1, 1)]),
    ] {
        let mut options = lossy(1);
        options.encode_options.component_sampling = Some(sampling.clone());
        assert_eq!(
            assert_every_path_rejects(jpeg, &options, name),
            Htj2kEncodeErrorKind::InvalidInput
        );
        let mut lossless = JpegToHtj2kOptions::lossless_53();
        lossless.encode_options.component_sampling = Some(sampling);
        let error = single(jpeg, &lossless).expect_err("5/3 differing sampling");
        assert!(
            matches!(&error, JpegToHtj2kError::Encode(e) if e.kind() == Htj2kEncodeErrorKind::InvalidInput),
            "{name} 5/3: {error:?}"
        );
    }
}

/// Report input (c): an explicit whole-image tile, or one byte target, with
/// one layer used to fail in an accelerated batch whose encode accelerator
/// shares Tier-1 across tiles, and succeed for a single image.
#[test]
fn whole_image_tile_and_byte_target_encode_alike_in_batch_and_single() {
    let mut tile = lossy(1);
    tile.encode_options.tile_size = Some((8, 8));
    assert_every_path_encodes(JPEG_GRAYSCALE_8X8, &tile, "whole-image tile");

    let mut larger_tile = lossy(1);
    larger_tile.encode_options.tile_size = Some((64, 32));
    assert_every_path_encodes(
        JPEG_GRAYSCALE_8X8,
        &larger_tile,
        "tile larger than the image",
    );

    let mut target = lossy(1);
    target.encode_options.quality_layer_byte_targets = vec![96];
    assert_every_path_encodes(JPEG_GRAYSCALE_8X8, &target, "one byte target");

    let mut layers = lossy(1);
    layers.encode_options.num_layers = 2;
    layers.encode_options.write_plt = true;
    assert_every_path_encodes(JPEG_BASELINE_420_16X16, &layers, "two layers with PLT");
}

/// Options no native route accepts fail the same way on every path, before
/// the accelerator is offered any work.
#[test]
fn options_no_route_accepts_are_rejected_alike_before_any_transform() {
    let cases: [(&str, &[u8], OptionsEdit, Htj2kEncodeErrorKind); 11] = [
        (
            "decreasing targets",
            JPEG_GRAYSCALE_8X8,
            |o| {
                o.encode_options.num_layers = 2;
                o.encode_options.quality_layer_byte_targets = vec![4096, 512];
            },
            Htj2kEncodeErrorKind::InvalidInput,
        ),
        (
            "precinct count",
            JPEG_GRAYSCALE_8X8,
            |o| o.encode_options.precinct_exponents = vec![(7, 7)],
            Htj2kEncodeErrorKind::InvalidInput,
        ),
        (
            "precinct exponent",
            JPEG_GRAYSCALE_8X8,
            |o| o.encode_options.precinct_exponents = vec![(16, 7); 2],
            Htj2kEncodeErrorKind::InvalidInput,
        ),
        (
            "precinct below code-block size",
            JPEG_GRAYSCALE_8X8,
            |o| o.encode_options.precinct_exponents = vec![(6, 6); 2],
            Htj2kEncodeErrorKind::InvalidInput,
        ),
        (
            "guard bits 8",
            JPEG_GRAYSCALE_8X8,
            |o| o.encode_options.guard_bits = 8,
            Htj2kEncodeErrorKind::InvalidInput,
        ),
        (
            "no layers",
            JPEG_GRAYSCALE_8X8,
            |o| o.encode_options.num_layers = 0,
            Htj2kEncodeErrorKind::InvalidInput,
        ),
        (
            "33 layers",
            JPEG_GRAYSCALE_8X8,
            |o| o.encode_options.num_layers = 33,
            Htj2kEncodeErrorKind::Unsupported,
        ),
        (
            "PPM and PPT",
            JPEG_GRAYSCALE_8X8,
            |o| {
                o.encode_options.write_ppm = true;
                o.encode_options.write_ppt = true;
            },
            Htj2kEncodeErrorKind::InvalidInput,
        ),
        (
            "tile smaller than the image",
            JPEG_GRAYSCALE_8X8,
            |o| o.encode_options.tile_size = Some((4, 8)),
            Htj2kEncodeErrorKind::Unsupported,
        ),
        (
            "tile with sampled components",
            JPEG_BASELINE_420_16X16,
            |o| o.encode_options.tile_size = Some((16, 16)),
            Htj2kEncodeErrorKind::Unsupported,
        ),
        (
            "code-block 128x128",
            JPEG_GRAYSCALE_8X8,
            |o| {
                o.encode_options.code_block_width_exp = 5;
                o.encode_options.code_block_height_exp = 5;
            },
            Htj2kEncodeErrorKind::InvalidInput,
        ),
    ];
    for (name, jpeg, edit, kind) in cases {
        let mut options = lossy(1);
        edit(&mut options);
        assert_eq!(
            assert_every_path_rejects(jpeg, &options, name),
            kind,
            "{name}"
        );
    }
}

#[test]
fn invalid_reversible_codeblock_is_rejected_before_transform() {
    let mut options = JpegToHtj2kOptions::lossless_53();
    options.encode_options.code_block_width_exp = 5;
    options.encode_options.code_block_height_exp = 5;
    let mut accelerator = j2k_transcode::RayonReversibleDwt53Accelerator::default();
    let error = accelerated_batch(JPEG_GRAYSCALE_8X8, &options, &mut accelerator)
        .expect_err("128x128 code-block");
    assert!(
        error.contains("code-block dimensions exceed JPEG 2000 Part 1 area limit"),
        "{error}"
    );
    assert_eq!(
        accelerator.reversible_dwt53_attempts() + accelerator.reversible_dwt53_batch_attempts(),
        0
    );
}

/// Finding 2: 31 coded bitplanes, the HTJ2K maximum, used to be refused by
/// the shared GPU validator and accepted on the CPU. 32 used to fail only in
/// the native encoder, after the whole transform.
#[test]
fn coded_bitplane_limit_is_the_same_on_every_path() {
    let mut at_limit = lossy(1);
    at_limit.encode_options.irreversible_quantization_scale = lossy_97_scale_needing_bitplanes(31);
    assert_every_path_encodes(JPEG_GRAYSCALE_8X8, &at_limit, "31 bitplanes");

    let mut beyond = lossy(1);
    beyond.encode_options.irreversible_quantization_scale = lossy_97_scale_needing_bitplanes(32);
    assert_eq!(
        assert_every_path_rejects(JPEG_GRAYSCALE_8X8, &beyond, "32 bitplanes"),
        Htj2kEncodeErrorKind::InvalidInput
    );
}

/// A device-encoded tile carries the CPU's coefficients. Its HTJ2K
/// magnitude bound (CAP) can differ, because this stand-in reports none and
/// the encoder then derives a bound from the payloads, so compare samples.
fn assert_same_samples(device: &[u8], cpu: &[u8], context: &str) {
    let decode = |codestream: &[u8]| {
        j2k_native::Image::new(codestream, &j2k_native::DecodeSettings::default())
            .and_then(|image| image.decode_native())
            .unwrap_or_else(|error| panic!("{context}: decode: {error}"))
            .data
    };
    assert!(
        decode(device) == decode(cpu),
        "{context}: device-encoded samples differ from the CPU"
    );
}

/// A CPU stand-in for an accelerator that HT-encodes code blocks on the
/// device, with and without the compact payload layout.
#[derive(Default)]
struct DeviceHtEncodeAccelerator {
    canonical: CanonicalStageAccelerator,
    compact_jobs: usize,
    last_dispatch_encoded_ht: bool,
    preencoded_jobs: usize,
    /// The most coded bitplanes the device HT encoder takes, as for the CUDA
    /// HT kernel; the HT hooks decline options past it.
    max_ht_bitplanes: Option<u8>,
}

impl DeviceHtEncodeAccelerator {
    fn declines(&self, options: Htj2k97CodeBlockOptions) -> bool {
        self.max_ht_bitplanes.is_some_and(|limit| {
            [
                J2kSubBandType::LowLow,
                J2kSubBandType::HighLow,
                J2kSubBandType::LowHigh,
                J2kSubBandType::HighHigh,
            ]
            .into_iter()
            .any(|subband| htj2k97_subband_total_bitplanes(options, subband) > limit)
        })
    }
}

fn f64_blocks(blocks: &[[i16; 64]]) -> Vec<[[f64; 8]; 8]> {
    blocks
        .iter()
        .map(|block| {
            let mut rows = [[0.0; 8]; 8];
            for (index, &value) in block.iter().enumerate() {
                rows[index / 8][index % 8] = f64::from(value);
            }
            rows
        })
        .collect()
}

fn preencoded_component(
    job: &DctGridI16ToHtj2k97CodeBlockJob<'_>,
    options: Htj2k97CodeBlockOptions,
) -> Result<PreencodedHtj2k97Component, TranscodeStageError> {
    let blocks = f64_blocks(job.dequantized_blocks);
    let prequantized: PrequantizedHtj2k97Component = canonical_codeblock_component(
        &DctGridToHtj2k97CodeBlockJob {
            blocks: &blocks,
            block_cols: job.block_cols,
            block_rows: job.block_rows,
            width: job.width,
            height: job.height,
            x_rsiz: job.x_rsiz,
            y_rsiz: job.y_rsiz,
        },
        options,
    )?;
    Ok(encode_component(prequantized))
}

impl DctToWaveletStageAccelerator for DeviceHtEncodeAccelerator {
    fn last_dwt97_batch_stage_timings(&self) -> Option<j2k_transcode::Dwt97BatchStageTimings> {
        self.last_dispatch_encoded_ht
            .then_some(j2k_transcode::Dwt97BatchStageTimings {
                ht_codeblock_dispatches: 1,
                ..Default::default()
            })
    }

    fn supports_dwt97_batch(&self) -> bool {
        true
    }

    fn supports_htj2k97_codeblock_batch(&self) -> bool {
        true
    }

    fn supports_htj2k97_i16_preencoded_batch(&self) -> bool {
        true
    }

    fn dct_grid_to_dwt97(
        &mut self,
        job: DctGridToDwt97Job<'_>,
    ) -> Result<Option<Dwt97TwoDimensional<f64>>, TranscodeStageError> {
        self.last_dispatch_encoded_ht = false;
        self.canonical.dct_grid_to_dwt97(job)
    }

    fn dct_grid_to_dwt97_batch(
        &mut self,
        jobs: &[DctGridToDwt97Job<'_>],
    ) -> Result<Option<Vec<Dwt97TwoDimensional<f64>>>, TranscodeStageError> {
        self.last_dispatch_encoded_ht = false;
        self.canonical.dct_grid_to_dwt97_batch(jobs)
    }

    fn dct_grid_to_htj2k97_codeblock_batch(
        &mut self,
        jobs: &[DctGridToHtj2k97CodeBlockJob<'_>],
        options: Htj2k97CodeBlockOptions,
    ) -> Result<Option<Vec<PrequantizedHtj2k97Component>>, TranscodeStageError> {
        self.last_dispatch_encoded_ht = false;
        self.canonical
            .dct_grid_to_htj2k97_codeblock_batch(jobs, options)
    }

    fn dct_grid_i16_to_htj2k97_preencoded_batch(
        &mut self,
        jobs: &[DctGridI16ToHtj2k97CodeBlockJob<'_>],
        options: Htj2k97CodeBlockOptions,
    ) -> Result<Option<Vec<PreencodedHtj2k97Component>>, TranscodeStageError> {
        if self.declines(options) {
            return Ok(None);
        }
        self.last_dispatch_encoded_ht = true;
        self.preencoded_jobs += jobs.len();
        jobs.iter()
            .map(|job| preencoded_component(job, options))
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    fn dct_grid_i16_to_htj2k97_compact_preencoded_batch(
        &mut self,
        jobs: &[DctGridI16ToHtj2k97CodeBlockJob<'_>],
        options: Htj2k97CodeBlockOptions,
    ) -> Result<Option<PreencodedHtj2k97CompactBatch>, TranscodeStageError> {
        if self.declines(options) {
            return Ok(None);
        }
        self.last_dispatch_encoded_ht = true;
        self.compact_jobs += jobs.len();
        let mut payload = Vec::new();
        let mut components = Vec::with_capacity(jobs.len());
        for job in jobs {
            components.push(compact_component(
                preencoded_component(job, options)?,
                &mut payload,
            ));
        }
        Ok(Some(PreencodedHtj2k97CompactBatch {
            payload,
            components,
        }))
    }
}

/// Report input (b): with an accelerator that HT-encodes on the device,
/// packet markers or a tile-part limit used to select the compact payload
/// route, which the native encoder refuses for them. The owned preencoded
/// route takes them instead, still encoding on the device; options the
/// compact route accepts keep using it.
#[test]
fn packet_markers_take_the_owned_preencoded_route_on_device_ht_encode() {
    let marker_cases: [(&str, OptionsEdit); 4] = [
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
    for (name, edit) in marker_cases {
        let mut options = lossy(1);
        edit(&mut options);
        let cpu = single(JPEG_GRAYSCALE_8X8, &options).expect("CPU transcode");
        let mut accelerator = DeviceHtEncodeAccelerator::default();
        let tiles = accelerated_batch(JPEG_GRAYSCALE_8X8, &options, &mut accelerator)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(accelerator.compact_jobs, 0, "{name}: compact route offered");
        assert!(
            accelerator.preencoded_jobs > 0,
            "{name}: device HT encode skipped"
        );
        for tile in tiles {
            assert_same_samples(&tile, &cpu, name);
        }
    }

    let options = lossy(1);
    let cpu = single(JPEG_GRAYSCALE_8X8, &options).expect("CPU transcode");
    let mut accelerator = DeviceHtEncodeAccelerator::default();
    let tiles =
        accelerated_batch(JPEG_GRAYSCALE_8X8, &options, &mut accelerator).expect("compact route");
    assert!(accelerator.compact_jobs > 0, "compact route skipped");
    for tile in tiles {
        assert_same_samples(&tile, &cpu, "no markers");
    }
}

/// A device HT encoder that takes fewer bitplanes than the native encoder
/// (the CUDA kernel takes 30) declines options past its limit. The
/// transcoder then quantizes on the device and HT-encodes on the CPU, rather
/// than failing or moving the whole transform to the CPU.
#[test]
fn device_ht_encode_past_its_bitplane_limit_still_quantizes_on_the_device() {
    let mut accelerator = DeviceHtEncodeAccelerator {
        max_ht_bitplanes: Some(30),
        ..Default::default()
    };
    let tiles = [JpegTileBatchInput {
        bytes: JPEG_GRAYSCALE_8X8,
    }; 3];
    for (bitplanes, write_plt, expected_dispatches) in
        [(30, false, 1), (30, true, 1), (31, false, 0)]
    {
        let mut options = lossy(1);
        options.encode_options.write_plt = write_plt;
        options.encode_options.irreversible_quantization_scale =
            lossy_97_scale_needing_bitplanes(bitplanes);
        let batch = JpegToHtj2kTranscoder::default()
            .transcode_batch_with_accelerators(
                &tiles,
                &options,
                &mut accelerator,
                &mut SharedTier1Encode,
            )
            .expect("transcode");
        assert_eq!(
            batch.report.timings.dwt97_batch_ht_codeblock_dispatches,
            expected_dispatches
        );
        if bitplanes == 31 {
            let cpu = single(JPEG_GRAYSCALE_8X8, &options).expect("CPU transcode");
            for tile in batch.tiles {
                assert_eq!(tile.expect("tile").codestream, cpu);
            }
        }
    }
    assert_eq!(
        (
            accelerator.compact_jobs,
            accelerator.preencoded_jobs,
            accelerator.canonical.codeblock_jobs
        ),
        (3, 3, 3)
    );
}

/// The route variants of the shared equality matrix encode to the CPU bytes
/// on every path, including a device HT encoder. The GPU equality tests take
/// the fixtures above 512x512, which only their staged kernels treat apart.
#[test]
fn route_variants_of_the_equality_matrix_encode_alike_on_every_path() {
    use j2k_transcode_test_support::transcode97_matrix::{
        matrix_jpegs, matrix_options_for, ROUTE_VARIANTS,
    };
    let mut checked = 0usize;
    for jpeg in matrix_jpegs() {
        let (width, height) = j2k_jpeg::Decoder::inspect(&jpeg.bytes)
            .expect("matrix JPEG header")
            .dimensions;
        if width > 512 || height > 512 {
            continue;
        }
        for variant in ROUTE_VARIANTS {
            let Some(options) = matrix_options_for(variant, &jpeg.bytes) else {
                continue;
            };
            let context = format!("{} / {}", jpeg.name, variant.name);
            assert_every_path_encodes(&jpeg.bytes, &options, &context);
            let cpu = single(&jpeg.bytes, &options).expect("CPU transcode");
            let mut device = DeviceHtEncodeAccelerator::default();
            for tile in accelerated_batch(&jpeg.bytes, &options, &mut device)
                .unwrap_or_else(|error| panic!("{context} device HT encode: {error}"))
            {
                assert_same_samples(&tile, &cpu, &context);
            }
            checked += 1;
        }
    }
    assert!(
        checked >= ROUTE_VARIANTS.len() * 9,
        "only {checked} cases ran"
    );
}
