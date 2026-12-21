// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k::{
    decode_tiles_into, decode_tiles_region_into, decode_tiles_region_scaled_into,
    decode_tiles_scaled_into, wrap_j2k_codestream, Downscale, J2kDecoder, J2kFileWrapOptions,
    PixelFormat, Rect, TileBatchOptions, TileDecodeJob, TileRegionDecodeJob,
    TileRegionScaledDecodeJob, TileScaledDecodeJob,
};
use j2k_native::{encode, encode_htj2k, EncodeOptions};
use std::num::NonZeroUsize;

fn encode_codestream(
    pixels: &[u8],
    width: u32,
    height: u32,
    components: u8,
    bit_depth: u8,
) -> Vec<u8> {
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 1,
        ..EncodeOptions::default()
    };
    encode(
        pixels,
        width,
        height,
        components.into(),
        bit_depth,
        false,
        &options,
    )
    .expect("encode")
}

fn encode_ht_codestream(
    pixels: &[u8],
    width: u32,
    height: u32,
    components: u8,
    bit_depth: u8,
) -> Vec<u8> {
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        ..EncodeOptions::default()
    };
    encode_htj2k(
        pixels,
        width,
        height,
        components.into(),
        bit_depth,
        false,
        &options,
    )
    .expect("encode HTJ2K")
}

fn rgb_fixture() -> Vec<u8> {
    let pixels = (0_u8..48).collect::<Vec<_>>();
    encode_codestream(&pixels, 4, 4, 3, 8)
}

fn ht_rgb_fixture() -> Vec<u8> {
    let pixels = (0..16 * 16 * 3)
        .map(|idx| u8::try_from((idx * 13 + idx / 3) & 0xff).expect("masked fixture byte"))
        .collect::<Vec<_>>();
    encode_ht_codestream(&pixels, 16, 16, 3, 8)
}

fn classic_rgb16_fixture() -> Vec<u8> {
    let pixels = (0..16 * 16 * 3)
        .map(|idx| u8::try_from((idx * 7 + idx / 5) & 0xff).expect("masked fixture byte"))
        .collect::<Vec<_>>();
    encode_codestream(&pixels, 16, 16, 3, 8)
}

fn ht_rgb_jph_fixture() -> Vec<u8> {
    wrap_j2k_codestream(&ht_rgb_fixture(), J2kFileWrapOptions::jph()).expect("wrap JPH")
}

fn decode_rgb8_reference(bytes: &[u8]) -> (Vec<u8>, usize) {
    let mut decoder = J2kDecoder::new(bytes).expect("decoder");
    let (width, height) = decoder.info().dimensions;
    let stride = width as usize * PixelFormat::Rgb8.bytes_per_pixel();
    let mut out = vec![0_u8; stride * height as usize];
    decoder
        .decode_into(&mut out, stride, PixelFormat::Rgb8)
        .expect("decode reference");
    (out, stride)
}

fn assert_region_scaled_batch_matches_single_decode(bytes: &[u8], fmt: PixelFormat) {
    const JOBS: usize = 8;
    let roi = Rect {
        x: 4,
        y: 4,
        w: 8,
        h: 8,
    };
    let scale = Downscale::Half;
    let scaled_roi = roi.scaled_covering(scale);
    let stride = scaled_roi.w as usize * fmt.bytes_per_pixel();

    let mut decoder = J2kDecoder::new(bytes).expect("decoder");
    let mut pool = j2k::J2kScratchPool::new();
    let mut expected = vec![0_u8; stride * scaled_roi.h as usize];
    decoder
        .decode_region_scaled_into(&mut pool, &mut expected, stride, fmt, roi, scale)
        .expect("decode reference");

    let mut outputs = (0..JOBS)
        .map(|_| vec![0_u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions::new(NonZeroUsize::new(4));

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileRegionScaledDecodeJob {
                input: bytes,
                out: out.as_mut_slice(),
                stride,
                roi,
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_region_scaled_into(&mut jobs, fmt, options).expect("batch decode")
    };

    assert_eq!(outcomes.len(), JOBS);
    for outcome in &outcomes {
        assert_eq!(outcome.decoded, scaled_roi);
    }
    for (index, out) in outputs.iter().enumerate() {
        assert_eq!(out, &expected, "tile {index} output diverged");
    }
}

#[test]
fn production_batch_decode_empty_input_succeeds() {
    let mut jobs: Vec<TileDecodeJob<'_, '_>> = Vec::new();

    let outcomes = decode_tiles_into(&mut jobs, PixelFormat::Rgb8, TileBatchOptions::default())
        .expect("empty batch succeeds");

    assert_eq!(
        outcomes,
        [] as [j2k::DecodeOutcome<j2k::J2kDecodeWarning>; 0]
    );
}

#[test]
fn production_batch_decode_worker_one_matches_single_tile_decode() {
    let codestream = rgb_fixture();
    let (expected, stride) = decode_rgb8_reference(&codestream);
    let mut actual = vec![0_u8; expected.len()];
    let options = TileBatchOptions::new(NonZeroUsize::new(1));

    let outcomes = {
        let mut jobs = vec![TileDecodeJob {
            input: &codestream,
            out: actual.as_mut_slice(),
            stride,
        }];
        decode_tiles_into(&mut jobs, PixelFormat::Rgb8, options).expect("batch decode")
    };

    assert_eq!(outcomes.len(), 1);
    assert_eq!(actual, expected);
}

#[test]
fn production_batch_decode_parallel_preserves_order_and_output() {
    const JOBS: usize = 16;
    let codestream = rgb_fixture();
    let (expected, stride) = decode_rgb8_reference(&codestream);
    let mut outputs = (0..JOBS)
        .map(|_| vec![0_u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions::new(NonZeroUsize::new(4));

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileDecodeJob {
                input: codestream.as_slice(),
                out: out.as_mut_slice(),
                stride,
            })
            .collect::<Vec<_>>();
        decode_tiles_into(&mut jobs, PixelFormat::Rgb8, options).expect("batch decode")
    };

    assert_eq!(outcomes.len(), JOBS);
    for (index, out) in outputs.iter().enumerate() {
        assert_eq!(out, &expected, "tile {index} output diverged");
    }
}

#[test]
fn production_batch_decode_matches_repeated_single_tile_decodes() {
    let inputs = [
        rgb_fixture(),
        encode_codestream(&(48_u8..96).collect::<Vec<_>>(), 4, 4, 3, 8),
        encode_codestream(&(96_u8..144).collect::<Vec<_>>(), 4, 4, 3, 8),
    ];
    let expected = inputs
        .iter()
        .map(|input| decode_rgb8_reference(input).0)
        .collect::<Vec<_>>();
    let stride = 4 * PixelFormat::Rgb8.bytes_per_pixel();
    let mut outputs = expected
        .iter()
        .map(|tile| vec![0_u8; tile.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions::new(NonZeroUsize::new(2));

    let outcomes = {
        let mut jobs = inputs
            .iter()
            .zip(outputs.iter_mut())
            .map(|(input, out)| TileDecodeJob {
                input: input.as_slice(),
                out: out.as_mut_slice(),
                stride,
            })
            .collect::<Vec<_>>();
        decode_tiles_into(&mut jobs, PixelFormat::Rgb8, options).expect("batch decode")
    };

    assert_eq!(outcomes.len(), inputs.len());
    assert_eq!(outputs, expected);
}

#[test]
fn production_batch_region_scaled_decode_parallel_preserves_order_and_output() {
    const JOBS: usize = 12;
    let codestream = rgb_fixture();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let scale = Downscale::Half;
    let scaled_roi = roi.scaled_covering(scale);
    let stride = scaled_roi.w as usize * PixelFormat::Rgb8.bytes_per_pixel();

    let mut decoder = J2kDecoder::new(&codestream).expect("decoder");
    let mut pool = j2k::J2kScratchPool::new();
    let mut expected = vec![0_u8; stride * scaled_roi.h as usize];
    decoder
        .decode_region_scaled_into(
            &mut pool,
            &mut expected,
            stride,
            PixelFormat::Rgb8,
            roi,
            scale,
        )
        .expect("decode reference");

    let mut outputs = (0..JOBS)
        .map(|_| vec![0_u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions::new(NonZeroUsize::new(3));

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileRegionScaledDecodeJob {
                input: codestream.as_slice(),
                out: out.as_mut_slice(),
                stride,
                roi,
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgb8, options)
            .expect("batch decode")
    };

    assert_eq!(outcomes.len(), JOBS);
    for outcome in &outcomes {
        assert_eq!(outcome.decoded, scaled_roi);
    }
    for (index, out) in outputs.iter().enumerate() {
        assert_eq!(out, &expected, "tile {index} output diverged");
    }
}

#[test]
fn production_batch_region_decode_parallel_preserves_order_and_output() {
    const JOBS: usize = 12;
    let codestream = rgb_fixture();
    let roi = Rect {
        x: 1,
        y: 0,
        w: 2,
        h: 3,
    };
    let stride = roi.w as usize * PixelFormat::Rgb8.bytes_per_pixel();

    let mut decoder = J2kDecoder::new(&codestream).expect("decoder");
    let mut pool = j2k::J2kScratchPool::new();
    let mut expected = vec![0_u8; stride * roi.h as usize];
    decoder
        .decode_region_into(&mut pool, &mut expected, stride, PixelFormat::Rgb8, roi)
        .expect("decode reference");

    let mut outputs = (0..JOBS)
        .map(|_| vec![0_u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions::new(NonZeroUsize::new(3));

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileRegionDecodeJob {
                input: codestream.as_slice(),
                out: out.as_mut_slice(),
                stride,
                roi,
            })
            .collect::<Vec<_>>();
        decode_tiles_region_into(&mut jobs, PixelFormat::Rgb8, options).expect("batch decode")
    };

    assert_eq!(outcomes.len(), JOBS);
    for outcome in &outcomes {
        assert_eq!(outcome.decoded, roi);
    }
    for (index, out) in outputs.iter().enumerate() {
        assert_eq!(out, &expected, "tile {index} output diverged");
    }
}

#[test]
fn production_batch_scaled_decode_parallel_preserves_order_and_output() {
    const JOBS: usize = 12;
    let codestream = ht_rgb_fixture();
    let scale = Downscale::Half;
    let scaled = Rect::full((16, 16)).scaled_covering(scale);
    let stride = scaled.w as usize * PixelFormat::Rgb8.bytes_per_pixel();

    let mut decoder = J2kDecoder::new(&codestream).expect("decoder");
    let mut pool = j2k::J2kScratchPool::new();
    let mut expected = vec![0_u8; stride * scaled.h as usize];
    decoder
        .decode_scaled_into(&mut pool, &mut expected, stride, PixelFormat::Rgb8, scale)
        .expect("decode reference");

    let mut outputs = (0..JOBS)
        .map(|_| vec![0_u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions::new(NonZeroUsize::new(3));

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileScaledDecodeJob {
                input: codestream.as_slice(),
                out: out.as_mut_slice(),
                stride,
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_scaled_into(&mut jobs, PixelFormat::Rgb8, options).expect("batch decode")
    };

    assert_eq!(outcomes.len(), JOBS);
    for outcome in &outcomes {
        assert_eq!(outcome.decoded, scaled);
    }
    for (index, out) in outputs.iter().enumerate() {
        assert_eq!(out, &expected, "tile {index} output diverged");
    }
}

#[test]
fn production_batch_region_scaled_htj2k_rgb_matches_single_decode() {
    const JOBS: usize = 12;
    let codestream = ht_rgb_fixture();
    let roi = Rect {
        x: 4,
        y: 4,
        w: 8,
        h: 8,
    };
    let scale = Downscale::Half;
    let scaled_roi = roi.scaled_covering(scale);
    let stride = scaled_roi.w as usize * PixelFormat::Rgb8.bytes_per_pixel();

    let mut decoder = J2kDecoder::new(&codestream).expect("decoder");
    let mut pool = j2k::J2kScratchPool::new();
    let mut expected = vec![0_u8; stride * scaled_roi.h as usize];
    decoder
        .decode_region_scaled_into(
            &mut pool,
            &mut expected,
            stride,
            PixelFormat::Rgb8,
            roi,
            scale,
        )
        .expect("decode reference");

    let mut outputs = (0..JOBS)
        .map(|_| vec![0_u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions::new(NonZeroUsize::new(8));

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileRegionScaledDecodeJob {
                input: codestream.as_slice(),
                out: out.as_mut_slice(),
                stride,
                roi,
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgb8, options)
            .expect("batch decode")
    };

    assert_eq!(outcomes.len(), JOBS);
    for outcome in &outcomes {
        assert_eq!(outcome.decoded, scaled_roi);
    }
    for (index, out) in outputs.iter().enumerate() {
        assert_eq!(out, &expected, "tile {index} output diverged");
    }
}

#[test]
fn region_scaled_batch_mixes_direct_and_full_claim_fallback_without_deadlock() {
    const JOBS: usize = 12;
    let direct = ht_rgb_fixture();
    let fallback = classic_rgb16_fixture();
    let roi = Rect {
        x: 4,
        y: 4,
        w: 8,
        h: 8,
    };
    let scale = Downscale::Half;
    let scaled_roi = roi.scaled_covering(scale);
    let stride = scaled_roi.w as usize * PixelFormat::Rgb8.bytes_per_pixel();

    let expected = [&direct, &fallback].map(|input| {
        let mut decoder = J2kDecoder::new(input).expect("decoder");
        let mut pool = j2k::J2kScratchPool::new();
        let mut out = vec![0_u8; stride * scaled_roi.h as usize];
        decoder
            .decode_region_scaled_into(&mut pool, &mut out, stride, PixelFormat::Rgb8, roi, scale)
            .expect("reference decode");
        out
    });
    let inputs = (0..JOBS)
        .map(|index| {
            if index % 2 == 0 {
                direct.as_slice()
            } else {
                fallback.as_slice()
            }
        })
        .collect::<Vec<_>>();
    let mut outputs = (0..JOBS)
        .map(|_| vec![0_u8; stride * scaled_roi.h as usize])
        .collect::<Vec<_>>();
    let mut jobs = inputs
        .iter()
        .zip(&mut outputs)
        .map(|(input, out)| TileRegionScaledDecodeJob {
            input,
            out,
            stride,
            roi,
            scale,
        })
        .collect::<Vec<_>>();

    let outcomes = decode_tiles_region_scaled_into(
        &mut jobs,
        PixelFormat::Rgb8,
        TileBatchOptions::new(NonZeroUsize::new(8)),
    )
    .expect("mixed direct/fallback batch");

    assert_eq!(outcomes.len(), JOBS);
    for (index, output) in outputs.iter().enumerate() {
        assert_eq!(output, &expected[index % 2], "tile {index} output diverged");
    }
}

#[test]
fn production_batch_region_scaled_htj2k_jph_rgb_matches_single_decode() {
    let jph = ht_rgb_jph_fixture();

    assert_region_scaled_batch_matches_single_decode(&jph, PixelFormat::Rgb8);
}

#[test]
fn production_batch_region_scaled_htj2k_jph_rgba_matches_single_decode() {
    let jph = ht_rgb_jph_fixture();

    assert_region_scaled_batch_matches_single_decode(&jph, PixelFormat::Rgba8);
}

#[test]
fn production_batch_decode_reports_first_failing_tile_index() {
    let codestream = rgb_fixture();
    let (expected, stride) = decode_rgb8_reference(&codestream);
    let mut outputs = (0..3)
        .map(|_| vec![0_u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions::new(NonZeroUsize::new(2));

    let err = {
        let inputs: [&[u8]; 3] = [codestream.as_slice(), b"not j2k", codestream.as_slice()];
        let mut jobs = inputs
            .into_iter()
            .zip(outputs.iter_mut())
            .map(|(input, out)| TileDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride,
            })
            .collect::<Vec<_>>();
        decode_tiles_into(&mut jobs, PixelFormat::Rgb8, options).expect_err("bad tile fails")
    };

    match &err {
        j2k::TileBatchError::Tile(indexed) => assert_eq!(indexed.index, 1),
        j2k::TileBatchError::Infrastructure(error) => {
            panic!("codec failure became infrastructure error: {error}")
        }
        _ => panic!("codec failure returned an unknown batch error variant"),
    }
    assert!(err.infrastructure_error().is_none());

    let _: &j2k_core::BatchDecodeError<j2k::J2kError> = &err;
}

/// Tile batches of reduced regions of an image whose reference-grid origin
/// is odd at every resolution, classic and HTJ2K (whose RGB regions take the
/// direct colour plan), write and report what the single-image decoder does:
/// the reduced samples the region covers on the reference grid.
#[test]
fn reduced_tile_regions_of_an_odd_origin_image_match_single_image_decodes() {
    use j2k_test_support::{OPENJPEG_ORIGIN_23X17_AT_3_5, OPENJPH_ORIGIN_23X17_AT_3_5};
    let rois = [
        Rect::full((23, 17)),
        Rect {
            x: 4,
            y: 2,
            w: 13,
            h: 11,
        },
    ];
    let fmt = PixelFormat::Rgb8;
    for fixture in [OPENJPEG_ORIGIN_23X17_AT_3_5, OPENJPH_ORIGIN_23X17_AT_3_5] {
        for scale in [Downscale::Half, Downscale::Quarter, Downscale::Eighth] {
            for roi in rois {
                let case = format!("{scale:?}, {roi:?}");
                let stride = 12 * fmt.bytes_per_pixel();
                let mut expected = vec![0_u8; stride * 9];
                let reference = J2kDecoder::new(fixture)
                    .expect("decoder")
                    .decode_region_scaled_into(
                        &mut j2k::J2kScratchPool::new(),
                        &mut expected,
                        stride,
                        fmt,
                        roi,
                        scale,
                    )
                    .unwrap_or_else(|error| panic!("{case}: reference: {error:?}"));
                // Two identical jobs share one direct plan; one runs alone.
                for jobs in [1, 2] {
                    let mut outputs = vec![vec![0_u8; expected.len()]; jobs];
                    let outcomes = {
                        let mut jobs = outputs
                            .iter_mut()
                            .map(|out| TileRegionScaledDecodeJob {
                                input: fixture,
                                out: out.as_mut_slice(),
                                stride,
                                roi,
                                scale,
                            })
                            .collect::<Vec<_>>();
                        decode_tiles_region_scaled_into(&mut jobs, fmt, TileBatchOptions::default())
                            .unwrap_or_else(|error| panic!("{case}: batch: {error:?}"))
                    };
                    for (outcome, out) in outcomes.iter().zip(&outputs) {
                        assert_eq!(outcome.decoded, reference.decoded, "{case}, {jobs} jobs");
                        assert!(out == &expected, "{case}, {jobs} jobs: samples differ");
                    }
                }
            }
        }
    }
}

/// A tile of `width` x `height` with `components` 8- or 16-bit samples that
/// differ per tile, coded with `options`.
fn varied_tile(
    seed: u32,
    (width, height): (u32, u32),
    components: u8,
    bit_depth: u8,
    options: &EncodeOptions,
) -> Vec<u8> {
    let samples = width * height * u32::from(components);
    let pixels = if bit_depth > 8 {
        (0..samples)
            .flat_map(|index| {
                let value = (index.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(97)) & 0xffff;
                u16::try_from(value).expect("masked").to_le_bytes()
            })
            .collect::<Vec<_>>()
    } else {
        (0..samples)
            .map(|index| u8::try_from((index * 7 + seed * 29 + index / 13) & 0xff).expect("masked"))
            .collect::<Vec<_>>()
    };
    let encoded = if options.use_ht_block_coding {
        encode_htj2k(
            &pixels,
            width,
            height,
            components.into(),
            bit_depth,
            false,
            options,
        )
    } else {
        encode(
            &pixels,
            width,
            height,
            components.into(),
            bit_depth,
            false,
            options,
        )
    };
    encoded.expect("encode varied tile")
}

/// Classic 9/7, classic 5/3 and HTJ2K tiles of three sizes, so their decode
/// times differ and workers finish them unevenly.
fn heterogeneous_tiles(components: u8, bit_depth: u8) -> Vec<Vec<u8>> {
    let classic_97 = EncodeOptions {
        reversible: false,
        num_decomposition_levels: 2,
        ..EncodeOptions::default()
    };
    let classic_53 = EncodeOptions {
        reversible: true,
        ..classic_97.clone()
    };
    let ht = EncodeOptions {
        use_ht_block_coding: true,
        ..classic_53.clone()
    };
    let mut tiles = Vec::new();
    for (seed, size) in [(16, 16), (48, 40), (96, 64)].into_iter().enumerate() {
        for options in [&classic_97, &classic_53, &ht] {
            let seed = u32::try_from(seed * 3 + tiles.len()).expect("seed");
            tiles.push(varied_tile(seed, size, components, bit_depth, options));
        }
    }
    tiles
}

/// Each tile decoded alone, after checking serial and parallel decodes agree.
fn single_decodes(tiles: &[Vec<u8>], fmt: PixelFormat) -> Vec<(Vec<u8>, usize)> {
    tiles
        .iter()
        .map(|tile| {
            let mut decoder = J2kDecoder::new(tile).expect("reference decoder");
            let (width, height) = decoder.info().dimensions;
            let stride = width as usize * fmt.bytes_per_pixel();
            let mut outputs = [
                j2k::CpuDecodeParallelism::Serial,
                j2k::CpuDecodeParallelism::Auto,
            ]
            .map(|parallelism| {
                decoder.set_cpu_decode_parallelism(parallelism);
                let mut out = vec![0_u8; stride * height as usize];
                decoder
                    .decode_into(&mut out, stride, fmt)
                    .expect("reference decode");
                out
            });
            assert_eq!(outputs[0], outputs[1], "serial and parallel decodes agree");
            (core::mem::take(&mut outputs[0]), stride)
        })
        .collect()
}

#[test]
fn heterogeneous_batches_keep_order_and_bytes_for_every_worker_shape() {
    for (components, bit_depth, fmt) in [(3, 8, PixelFormat::Rgb8), (1, 16, PixelFormat::Gray16)] {
        let tiles = heterogeneous_tiles(components, bit_depth);
        let references = single_decodes(&tiles, fmt);
        for workers in [None, Some(1_usize), Some(2), Some(3), Some(7), Some(18)] {
            let count = workers.unwrap_or(4);
            let job_counts = [1, count.saturating_sub(1).max(1), count, count + 1, 24];
            for job_count in job_counts {
                // Uneven: each job takes the next tile, so sizes and codecs mix.
                let order = (0..job_count)
                    .map(|job| (job * 5 + job / 3) % tiles.len())
                    .collect::<Vec<_>>();
                let mut outputs = order
                    .iter()
                    .map(|&tile| vec![0_u8; references[tile].0.len()])
                    .collect::<Vec<_>>();
                let mut jobs = order
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(&tile, out)| TileDecodeJob {
                        input: &tiles[tile],
                        out: out.as_mut_slice(),
                        stride: references[tile].1,
                    })
                    .collect::<Vec<_>>();
                let outcomes = decode_tiles_into(
                    &mut jobs,
                    fmt,
                    TileBatchOptions::new(workers.and_then(NonZeroUsize::new)),
                )
                .expect("heterogeneous batch");
                drop(jobs);
                assert_eq!(outcomes.len(), job_count);
                for (job, (&tile, out)) in order.iter().zip(&outputs).enumerate() {
                    assert_eq!(
                        *out, references[tile].0,
                        "{fmt:?}: job {job} of {job_count} on {workers:?} workers"
                    );
                }
            }
        }
    }
}

#[test]
fn the_first_failing_tile_is_reported_on_every_run_and_worker_count() {
    let tiles = heterogeneous_tiles(3, 8);
    let references = single_decodes(&tiles, PixelFormat::Rgb8);
    let failing = [5_usize, 9, 17];
    for _ in 0..3 {
        for workers in [None, Some(2_usize), Some(3), Some(7), Some(18)] {
            let mut outputs = (0..24)
                .map(|job| vec![0_u8; references[job % tiles.len()].0.len()])
                .collect::<Vec<_>>();
            let mut jobs = outputs
                .iter_mut()
                .enumerate()
                .map(|(job, out)| TileDecodeJob {
                    input: if failing.contains(&job) {
                        b"not j2k".as_slice()
                    } else {
                        tiles[job % tiles.len()].as_slice()
                    },
                    out: out.as_mut_slice(),
                    stride: references[job % tiles.len()].1,
                })
                .collect::<Vec<_>>();
            let error = decode_tiles_into(
                &mut jobs,
                PixelFormat::Rgb8,
                TileBatchOptions::new(workers.and_then(NonZeroUsize::new)),
            )
            .expect_err("failing tiles");
            assert_eq!(
                error.tile_error().map(|error| error.index),
                Some(failing[0]),
                "{workers:?} workers"
            );
        }
    }
}

#[test]
fn region_and_scaled_batches_match_single_decodes_on_every_worker_shape() {
    let tiles = heterogeneous_tiles(3, 8);
    for workers in [None, Some(1_usize), Some(3), Some(18)] {
        let options = TileBatchOptions::new(workers.and_then(NonZeroUsize::new));
        let mut expected = Vec::new();
        let mut outputs = Vec::new();
        for tile in &tiles {
            let mut decoder = J2kDecoder::new(tile).expect("reference decoder");
            let (width, height) = decoder.info().dimensions;
            let roi = Rect {
                x: 1,
                y: 2,
                w: width - 3,
                h: height - 5,
            };
            let mut out = vec![0_u8; roi.w as usize * roi.h as usize * 3];
            decoder
                .decode_region_into(
                    &mut j2k::J2kScratchPool::new(),
                    &mut out,
                    roi.w as usize * 3,
                    PixelFormat::Rgb8,
                    roi,
                )
                .expect("reference region");
            expected.push((out, roi));
            outputs.push(vec![0_u8; roi.w as usize * roi.h as usize * 3]);
        }
        let mut jobs = tiles
            .iter()
            .zip(&expected)
            .zip(outputs.iter_mut())
            .map(|((tile, (_, roi)), out)| TileRegionDecodeJob {
                input: tile,
                out: out.as_mut_slice(),
                stride: roi.w as usize * 3,
                roi: *roi,
            })
            .collect::<Vec<_>>();
        decode_tiles_region_into(&mut jobs, PixelFormat::Rgb8, options).expect("region batch");
        drop(jobs);
        for (job, (out, (reference, _))) in outputs.iter().zip(&expected).enumerate() {
            assert_eq!(out, reference, "region job {job} on {workers:?} workers");
        }

        let mut expected = Vec::new();
        let mut outputs = Vec::new();
        for tile in &tiles {
            let mut decoder = J2kDecoder::new(tile).expect("reference decoder");
            let (width, height) = decoder.info().dimensions;
            let (width, height) = (width.div_ceil(2) as usize, height.div_ceil(2) as usize);
            let mut out = vec![0_u8; width * height * 3];
            decoder
                .decode_scaled_into(
                    &mut j2k::J2kScratchPool::new(),
                    &mut out,
                    width * 3,
                    PixelFormat::Rgb8,
                    Downscale::Half,
                )
                .expect("reference scaled");
            expected.push((out, width * 3));
            outputs.push(vec![0_u8; width * height * 3]);
        }
        let mut jobs = tiles
            .iter()
            .zip(&expected)
            .zip(outputs.iter_mut())
            .map(|((tile, (_, stride)), out)| TileScaledDecodeJob {
                input: tile,
                out: out.as_mut_slice(),
                stride: *stride,
                scale: Downscale::Half,
            })
            .collect::<Vec<_>>();
        decode_tiles_scaled_into(&mut jobs, PixelFormat::Rgb8, options).expect("scaled batch");
        drop(jobs);
        for (job, (out, (reference, _))) in outputs.iter().zip(&expected).enumerate() {
            assert_eq!(out, reference, "scaled job {job} on {workers:?} workers");
        }
    }
}

/// A reversible HTJ2K RGB stream whose samples are `precision` bits deep,
/// coded with the exponents of 16-bit samples, so that every coefficient and
/// transform value stays within `f32`'s exact range.
fn deep_rgb_htj2k(precision: u8) -> Vec<u8> {
    let (width, height) = (64_u32, 64_u32);
    let pixels: Vec<u8> = (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                // Around half scale, where a level shift of 2^27 is rounded
                // to a multiple of 16 in `f32`.
                let sample = 32_760 + (x * 3 + y * 5) % 17;
                let sample = u16::try_from(sample).expect("16-bit");
                [sample, sample.wrapping_add(1), sample.wrapping_sub(1)]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
            })
        })
        .collect();
    let options = EncodeOptions {
        reversible: true,
        use_mct: true,
        num_decomposition_levels: 3,
        ..EncodeOptions::default()
    };
    let mut bytes =
        encode_htj2k(&pixels, width, height, 3, 16, false, &options).expect("encode RGB16");
    for component in 0..3 {
        bytes = j2k_test_support::with_component_precision(&bytes, component, precision);
    }
    bytes
}

/// The batch's reduced-region RGB route plans no stream above 20 bits,
/// whose level shift `f32` may not hold, and decodes it as the
/// single-image decoder does: to the same bytes at 21 to 24 bits, and to
/// the same refusal above 24, where that decoder takes no 8-bit output.
#[test]
fn region_scaled_rgb_batch_of_deep_samples_matches_the_single_image_decode() {
    let roi = Rect {
        x: 6,
        y: 10,
        w: 40,
        h: 34,
    };
    for precision in [21, 24, 28] {
        let bytes = deep_rgb_htj2k(precision);
        for fmt in [PixelFormat::Rgb8, PixelFormat::Rgba8] {
            let label = format!("{precision}-bit {fmt:?}");
            let out = roi.scaled_covering(Downscale::Half);
            let stride = out.w as usize * fmt.bytes_per_pixel();
            let mut expected = vec![0_u8; stride * out.h as usize];
            let single = J2kDecoder::new(&bytes)
                .expect("decoder")
                .decode_region_scaled_into(
                    &mut j2k::J2kScratchPool::new(),
                    &mut expected,
                    stride,
                    fmt,
                    roi,
                    Downscale::Half,
                )
                .map(drop)
                .map_err(|error| error.to_string());
            let mut first = vec![0_u8; expected.len()];
            let mut second = vec![0_u8; expected.len()];
            let mut jobs = [
                TileRegionScaledDecodeJob {
                    input: &bytes,
                    out: &mut first,
                    stride,
                    roi,
                    scale: Downscale::Half,
                },
                TileRegionScaledDecodeJob {
                    input: &bytes,
                    out: &mut second,
                    stride,
                    roi,
                    scale: Downscale::Half,
                },
            ];
            let batch =
                decode_tiles_region_scaled_into(&mut jobs, fmt, TileBatchOptions::default())
                    .map(drop)
                    .map_err(|error| error.to_string());
            match (&single, &batch) {
                (Ok(()), Ok(())) => {
                    assert!(first == expected, "{label}: first job");
                    assert!(second == expected, "{label}: second job");
                }
                (Err(single), Err(batch)) => {
                    assert!(precision > 24, "{label}: {single}");
                    assert!(
                        batch.contains(single.as_str()),
                        "{label}: {batch} / {single}"
                    );
                }
                _ => panic!("{label}: single-image {single:?}, batch {batch:?}"),
            }
        }
    }
}
