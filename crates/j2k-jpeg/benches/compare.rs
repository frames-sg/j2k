// SPDX-License-Identifier: MIT OR Apache-2.0

// The workers' reviewed Send impls expect this nursery lint; enable it so
// every lint run, not only the strict gate, checks those expectations.
#![warn(clippy::non_send_fields_in_send_ty)]

mod common;
#[path = "compare/matched_batch.rs"]
mod matched_batch;

use std::num::NonZeroUsize;

use common::{
    centered_roi, classification::CorpusInputClass, j2k_decode, j2k_decode_gray, j2k_decode_region,
    j2k_decode_region_scaled, j2k_decode_reused, j2k_decode_rows, j2k_decode_scaled,
    j2k_decode_tile_batch_region_scaled, j2k_decode_tile_batch_scaled, j2k_decode_with_scratch,
    j2k_inspect, jpeg_decoder_decode, jpeg_decoder_decode_batch_region_scaled,
    jpeg_decoder_decode_batch_scaled, jpeg_decoder_decode_region,
    jpeg_decoder_decode_region_scaled, jpeg_decoder_decode_scaled, jpeg_decoder_inspect,
    libjpeg_turbo_available, libjpeg_turbo_decode, libjpeg_turbo_decode_batch,
    libjpeg_turbo_decode_batch_region_scaled, libjpeg_turbo_decode_batch_scaled,
    libjpeg_turbo_decode_region, libjpeg_turbo_decode_region_scaled, libjpeg_turbo_decode_scaled,
    libjpeg_turbo_inspect, load_bench_inputs, output_geometry, should_bench_decode_rows_rgb,
    should_compare_full_frame, zune_decode, zune_decode_batch_region_scaled,
    zune_decode_batch_scaled, zune_decode_region, zune_decode_region_scaled, zune_decode_scaled,
    zune_inspect, DecodeMode, J2KTileBatchRegionScaledRgbSession, J2KTileBatchRgbOutputBuffers,
    J2KTileBatchRgbScratch, J2KTileBatchRgbSession, J2KTileBatchScaledRgbSession,
    TurboJpegBatchRgbOutputBuffers, TurboJpegDecoder, ONE_WORKER,
};
use criterion::{criterion_group, criterion_main, Criterion};
use j2k_jpeg::{
    ColorSpace, DecodeRequest, Decoder, DecoderContext, Downscale, JpegView, PixelFormat,
    ScratchPool, TileBatchOptions,
};

fn verify_pixels(name: &str, group: &str, actual: &[u8], expected: &[u8], tolerance: u8) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{name} {group}: output length"
    );
    if let Some(index) = actual
        .iter()
        .zip(expected)
        .position(|(&a, &b)| a.abs_diff(b) > tolerance)
    {
        panic!(
            "{name} {group}: sample {index} differs from libjpeg-turbo ({} vs {}, tolerance {tolerance})",
            actual[index], expected[index]
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "this benchmark registry keeps the comparable codec cases in one ordered Criterion group"
)]
fn bench_compare(c: &mut Criterion) {
    let inputs = load_bench_inputs();
    let verify = std::env::var_os("J2K_BENCH_VERIFY_OUTPUTS").is_some();
    if verify {
        let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
        for input in inputs
            .iter()
            .filter(|input| should_compare_full_frame(input.mode, input.input_class))
        {
            let (format, expected) = match input.mode {
                DecodeMode::Gray => (PixelFormat::Gray8, turbo.decode_gray(&input.bytes)),
                DecodeMode::Rgb => (PixelFormat::Rgb8, turbo.decode_rgb(&input.bytes)),
            };
            let expected = expected.expect("libjpeg-turbo reference decode");
            let actual = Decoder::new(&input.bytes)
                .expect("j2k decoder")
                .decode_request(DecodeRequest::full(format))
                .expect("j2k decode")
                .0;
            verify_pixels(&input.name, "full frame", &actual, &expected, 0);
        }
    }

    // Keep matched-worker batch sweeps separate from single-image and legacy
    // groups, so filtering never constructs unrelated large batch sessions.
    if std::env::var_os("J2K_BENCH_MATCHED_BATCH_ONLY").is_some() {
        if std::env::var_os("J2K_BENCH_BATCH_MIXED").is_some() {
            for mode in [DecodeMode::Gray, DecodeMode::Rgb] {
                let selected = inputs
                    .iter()
                    .filter(|input| {
                        input.mode == mode
                            && should_compare_full_frame(input.mode, input.input_class)
                    })
                    .map(|input| input.bytes.as_slice())
                    .collect::<Vec<_>>();
                matched_batch::bench_mixed(c, &selected, mode);
            }
            return;
        }
        for input in inputs
            .iter()
            .filter(|input| should_compare_full_frame(input.mode, input.input_class))
        {
            matched_batch::bench(c, &input.name, &input.bytes, input.mode);
        }
        return;
    }

    let mut inspect = c.benchmark_group("inspect");
    for input in &inputs {
        inspect.bench_function(format!("j2k/{}", input.name), |b| {
            b.iter(|| j2k_inspect(&input.bytes));
        });
        inspect.bench_function(format!("jpeg-decoder/{}", input.name), |b| {
            b.iter(|| jpeg_decoder_inspect(&input.bytes));
        });
        inspect.bench_function(format!("zune-jpeg/{}", input.name), |b| {
            b.iter(|| zune_inspect(&input.bytes));
        });
        if libjpeg_turbo_available() {
            let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
            inspect.bench_function(format!("libjpeg-turbo/{}", input.name), move |b| {
                b.iter(|| libjpeg_turbo_inspect(&mut turbo, &input.bytes));
            });
        }
    }
    inspect.finish();

    let mut decode_rgb = c.benchmark_group("decode_rgb");
    for input in inputs.iter().filter(|input| {
        input.mode == DecodeMode::Rgb && should_compare_full_frame(input.mode, input.input_class)
    }) {
        decode_rgb.bench_function(format!("j2k/{}", input.name), |b| {
            b.iter(|| j2k_decode(&input.bytes, DecodeMode::Rgb));
        });
        decode_rgb.bench_function(format!("jpeg-decoder/{}", input.name), |b| {
            b.iter(|| jpeg_decoder_decode(&input.bytes));
        });
        decode_rgb.bench_function(format!("zune-jpeg/{}", input.name), |b| {
            b.iter(|| zune_decode(&input.bytes, DecodeMode::Rgb));
        });
        if libjpeg_turbo_available() {
            let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
            decode_rgb.bench_function(format!("libjpeg-turbo/{}", input.name), move |b| {
                b.iter(|| libjpeg_turbo_decode(&mut turbo, &input.bytes, DecodeMode::Rgb));
            });
        }
    }
    decode_rgb.finish();

    let mut decode_gray = c.benchmark_group("decode_gray");
    for input in inputs.iter().filter(|input| {
        input.mode == DecodeMode::Gray && should_compare_full_frame(input.mode, input.input_class)
    }) {
        decode_gray.bench_function(format!("j2k/{}", input.name), |b| {
            b.iter(|| j2k_decode(&input.bytes, DecodeMode::Gray));
        });
        decode_gray.bench_function(format!("jpeg-decoder/{}", input.name), |b| {
            b.iter(|| jpeg_decoder_decode(&input.bytes));
        });
        decode_gray.bench_function(format!("zune-jpeg/{}", input.name), |b| {
            b.iter(|| zune_decode(&input.bytes, DecodeMode::Gray));
        });
        if libjpeg_turbo_available() {
            let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
            decode_gray.bench_function(format!("libjpeg-turbo/{}", input.name), move |b| {
                b.iter(|| libjpeg_turbo_decode(&mut turbo, &input.bytes, DecodeMode::Gray));
            });
        }
    }
    decode_gray.finish();

    // Gray output of color inputs: the whole image, a centered region, and
    // both at reduced sizes.
    for (group_name, region_side, scale) in [
        ("decode_gray_from_color", None, Downscale::None),
        ("wsi_region_gray", Some(256), Downscale::None),
        ("wsi_scaled_gray_q2", None, Downscale::Half),
        ("wsi_scaled_gray_q4", None, Downscale::Quarter),
        ("wsi_scaled_gray_q8", None, Downscale::Eighth),
        ("wsi_region_scaled_gray_q4", Some(256), Downscale::Quarter),
    ] {
        let mut group = c.benchmark_group(group_name);
        for input in inputs.iter().filter(|input| {
            input.mode == DecodeMode::Rgb && input.input_class == CorpusInputClass::BoundedFullFrame
        }) {
            let roi = region_side.map(|side| centered_roi(input.dimensions, side));
            let decode = || j2k_decode_gray(&input.bytes, roi, scale);
            if verify {
                let source = Decoder::new(&input.bytes)
                    .expect("JPEG header")
                    .info()
                    .color_space;
                // RGB-stored JPEGs use different luma weights. Stored Y must match exactly.
                let tolerance = u8::from(source == ColorSpace::Rgb);
                let expected = TurboJpegDecoder::new()
                    .expect("libjpeg-turbo decoder")
                    .decode_region_scaled_gray(&input.bytes, roi, scale)
                    .expect("libjpeg-turbo gray reference");
                verify_pixels(&input.name, group_name, &decode(), &expected, tolerance);
            }
            group.bench_function(format!("j2k/{}", input.name), |b| b.iter(decode));
            if libjpeg_turbo_available() {
                let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
                group.bench_function(format!("libjpeg-turbo/{}", input.name), move |b| {
                    b.iter(|| {
                        turbo
                            .decode_region_scaled_gray(&input.bytes, roi, scale)
                            .expect("libjpeg-turbo gray decode")
                    });
                });
            }
        }
        group.finish();
    }

    // Compare complete first-image setup separately from the default warm
    // context/handle groups. Both sides allocate and destroy a fresh context
    // and owned output within each timed iteration.
    if std::env::var_os("J2K_BENCH_COLD_CONTEXT").is_some() {
        for (mode, suffix, format) in [
            (DecodeMode::Gray, "gray", PixelFormat::Gray8),
            (DecodeMode::Rgb, "rgb", PixelFormat::Rgb8),
        ] {
            let mut group = c.benchmark_group(format!("decode_cold_{suffix}"));
            for input in inputs.iter().filter(|input| {
                input.mode == mode && should_compare_full_frame(input.mode, input.input_class)
            }) {
                group.bench_function(format!("j2k/{}", input.name), |b| {
                    b.iter(|| {
                        let mut context = DecoderContext::new();
                        let view = JpegView::parse(&input.bytes).expect("j2k parsed view");
                        let decoder = Decoder::from_view_in_context(view, &mut context)
                            .expect("j2k fresh-context decoder");
                        let output = decoder
                            .decode_request(DecodeRequest::full(format))
                            .expect("j2k fresh-context decode");
                        std::hint::black_box(output);
                    });
                });
                if libjpeg_turbo_available() {
                    group.bench_function(format!("libjpeg-turbo/{}", input.name), |b| {
                        b.iter(|| {
                            let mut turbo =
                                TurboJpegDecoder::new().expect("libjpeg-turbo fresh decoder");
                            libjpeg_turbo_decode(&mut turbo, &input.bytes, mode);
                        });
                    });
                }
            }
            group.finish();
        }
    }

    // Large size sweeps should not allocate unrelated tile-batch sessions.
    if std::env::var_os("J2K_BENCH_FULL_FRAME_ONLY").is_some() {
        return;
    }

    let mut decode_reused_rgb = c.benchmark_group("decode_reused_rgb");
    for input in inputs.iter().filter(|input| {
        input.mode == DecodeMode::Rgb && input.input_class == CorpusInputClass::BoundedFullFrame
    }) {
        let dec = Decoder::new(&input.bytes).expect("j2k decoder (reused-setup)");
        let (fmt, stride, len) = output_geometry(&dec, DecodeMode::Rgb);
        let mut out = vec![0u8; len];
        decode_reused_rgb.bench_function(format!("j2k_reused/{}", input.name), |b| {
            b.iter(|| j2k_decode_reused(&dec, &mut out, stride, fmt));
        });
        bench_turbo_prepared(
            &mut decode_reused_rgb,
            &input.name,
            &input.bytes,
            input.mode,
        );
    }
    decode_reused_rgb.finish();

    let mut decode_reused_gray = c.benchmark_group("decode_reused_gray");
    for input in inputs.iter().filter(|input| {
        input.mode == DecodeMode::Gray && input.input_class == CorpusInputClass::BoundedFullFrame
    }) {
        let dec = Decoder::new(&input.bytes).expect("j2k decoder (reused-setup)");
        let (fmt, stride, len) = output_geometry(&dec, DecodeMode::Gray);
        let mut out = vec![0u8; len];
        decode_reused_gray.bench_function(format!("j2k_reused/{}", input.name), |b| {
            b.iter(|| j2k_decode_reused(&dec, &mut out, stride, fmt));
        });
        bench_turbo_prepared(
            &mut decode_reused_gray,
            &input.name,
            &input.bytes,
            input.mode,
        );
    }
    decode_reused_gray.finish();

    let mut decode_scratch_rgb = c.benchmark_group("decode_scratch_rgb");
    for input in inputs.iter().filter(|input| {
        input.mode == DecodeMode::Rgb && input.input_class == CorpusInputClass::BoundedFullFrame
    }) {
        let dec = Decoder::new(&input.bytes).expect("j2k decoder (scratch-setup)");
        let (fmt, stride, len) = output_geometry(&dec, DecodeMode::Rgb);
        let mut out = vec![0u8; len];
        let mut pool = ScratchPool::new();
        // Warm the pool once so iteration 1 pays zero allocation cost.
        j2k_decode_with_scratch(&dec, &mut pool, &mut out, stride, fmt);
        decode_scratch_rgb.bench_function(format!("j2k_scratch/{}", input.name), |b| {
            b.iter(|| j2k_decode_with_scratch(&dec, &mut pool, &mut out, stride, fmt));
        });
        bench_turbo_prepared(
            &mut decode_scratch_rgb,
            &input.name,
            &input.bytes,
            input.mode,
        );
    }
    decode_scratch_rgb.finish();

    let mut decode_scratch_gray = c.benchmark_group("decode_scratch_gray");
    for input in inputs.iter().filter(|input| {
        input.mode == DecodeMode::Gray && input.input_class == CorpusInputClass::BoundedFullFrame
    }) {
        let dec = Decoder::new(&input.bytes).expect("j2k decoder (scratch-setup)");
        let (fmt, stride, len) = output_geometry(&dec, DecodeMode::Gray);
        let mut out = vec![0u8; len];
        let mut pool = ScratchPool::new();
        j2k_decode_with_scratch(&dec, &mut pool, &mut out, stride, fmt);
        decode_scratch_gray.bench_function(format!("j2k_scratch/{}", input.name), |b| {
            b.iter(|| j2k_decode_with_scratch(&dec, &mut pool, &mut out, stride, fmt));
        });
        bench_turbo_prepared(
            &mut decode_scratch_gray,
            &input.name,
            &input.bytes,
            input.mode,
        );
    }
    decode_scratch_gray.finish();

    if std::env::var_os("J2K_BENCH_PREPARED_ONLY").is_some() {
        return;
    }

    // CPU-first JPEG proving groups start here. These large tiled image benches are
    // the acceptance contract for Apple Silicon and other non-Metal hosts.
    let mut decode_rows_rgb = c.benchmark_group("decode_rows_rgb");
    for input in inputs
        .iter()
        .filter(|input| should_bench_decode_rows_rgb(input.mode, input.input_class))
    {
        decode_rows_rgb.bench_function(format!("j2k/{}", input.name), |b| {
            b.iter(|| j2k_decode_rows(&input.bytes));
        });
    }
    decode_rows_rgb.finish();

    // The `wsi_tile_batch_*` comparison groups decode a batch on one thread
    // in every library: the others have no batch API and run a loop, so J2K
    // gets one worker. `wsi_tile_batch_session_rgb` times J2K's batch API with
    // all workers, and the matched batch groups compare libraries at equal
    // worker counts.
    let batch_size = wsi_tile_batch_size();
    let mut wsi_tile_batch_rgb = c.benchmark_group("wsi_tile_batch_rgb");
    for input in inputs.iter().filter(|input| input.mode == DecodeMode::Rgb) {
        let bytes = &input.bytes;
        let mut j2k_batch = J2KTileBatchRgbScratch::new_with_options(bytes, batch_size, ONE_WORKER);
        wsi_tile_batch_rgb.bench_function(format!("j2k/{}", input.name), move |b| {
            b.iter(|| j2k_batch.run(bytes));
        });
        if libjpeg_turbo_available() {
            let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
            wsi_tile_batch_rgb.bench_function(format!("libjpeg-turbo/{}", input.name), move |b| {
                b.iter(|| libjpeg_turbo_decode_batch(&mut turbo, &input.bytes, batch_size));
            });
        }
    }
    wsi_tile_batch_rgb.finish();

    let mut wsi_tile_batch_session_rgb = c.benchmark_group("wsi_tile_batch_session_rgb");
    for batch_size in [16usize, 64, 256] {
        for input in inputs.iter().filter(|input| input.mode == DecodeMode::Rgb) {
            let bytes = &input.bytes;
            let mut current_batch = J2KTileBatchRgbScratch::new(bytes, batch_size);
            wsi_tile_batch_session_rgb.bench_function(
                format!("current_free_batch/{}/{}", batch_size, input.name),
                move |b| b.iter(|| current_batch.run(bytes)),
            );

            for workers in [1usize, 2, 4] {
                let bytes = &input.bytes;
                let options = TileBatchOptions {
                    workers: NonZeroUsize::new(workers),
                };
                let mut fixed_worker_batch =
                    J2KTileBatchRgbScratch::new_with_options(bytes, batch_size, options);
                wsi_tile_batch_session_rgb.bench_function(
                    format!(
                        "current_free_batch_workers_{workers}/{}/{}",
                        batch_size, input.name
                    ),
                    move |b| b.iter(|| fixed_worker_batch.run(bytes)),
                );
            }

            let bytes = &input.bytes;
            let mut session_batch = J2KTileBatchRgbSession::new(bytes, batch_size);
            wsi_tile_batch_session_rgb.bench_function(
                format!("warm_session/{}/{}", batch_size, input.name),
                move |b| b.iter(|| session_batch.run(bytes)),
            );

            let bytes = &input.bytes;
            let mut output_session = J2KTileBatchRgbOutputBuffers::new(bytes, batch_size);
            wsi_tile_batch_session_rgb.bench_function(
                format!("warm_session_output_buffers/{}/{}", batch_size, input.name),
                move |b| b.iter(|| output_session.run(bytes)),
            );

            if libjpeg_turbo_available() {
                let bytes = &input.bytes;
                let mut turbo_output_session =
                    TurboJpegBatchRgbOutputBuffers::new(bytes, batch_size);
                wsi_tile_batch_session_rgb.bench_function(
                    format!(
                        "libjpeg-turbo_prealloc_workers_1/{}/{}",
                        batch_size, input.name
                    ),
                    move |b| b.iter(|| turbo_output_session.run(bytes)),
                );
            }

            let bytes = &input.bytes;
            wsi_tile_batch_session_rgb.bench_function(
                format!("current_scaled_q4/{}/{}", batch_size, input.name),
                move |b| {
                    b.iter(|| {
                        j2k_decode_tile_batch_scaled(
                            bytes,
                            batch_size,
                            Downscale::Quarter,
                            TileBatchOptions::default(),
                        );
                    });
                },
            );

            let bytes = &input.bytes;
            let mut scaled_session =
                J2KTileBatchScaledRgbSession::new(bytes, batch_size, Downscale::Quarter);
            wsi_tile_batch_session_rgb.bench_function(
                format!("warm_session_scaled_q4/{}/{}", batch_size, input.name),
                move |b| b.iter(|| scaled_session.run(bytes)),
            );

            let bytes = &input.bytes;
            wsi_tile_batch_session_rgb.bench_function(
                format!("current_region_scaled_q4/{}/{}", batch_size, input.name),
                move |b| {
                    b.iter(|| {
                        j2k_decode_tile_batch_region_scaled(
                            bytes,
                            batch_size,
                            256,
                            Downscale::Quarter,
                            TileBatchOptions::default(),
                        );
                    });
                },
            );

            let bytes = &input.bytes;
            let mut region_scaled_session =
                J2KTileBatchRegionScaledRgbSession::new(bytes, batch_size, 256, Downscale::Quarter);
            wsi_tile_batch_session_rgb.bench_function(
                format!(
                    "warm_session_region_scaled_q4/{}/{}",
                    batch_size, input.name
                ),
                move |b| b.iter(|| region_scaled_session.run(bytes)),
            );
        }
    }
    wsi_tile_batch_session_rgb.finish();

    let mut wsi_region_rgb = c.benchmark_group("wsi_region_rgb");
    for input in inputs.iter().filter(|input| {
        input.mode == DecodeMode::Rgb && input.input_class == CorpusInputClass::BoundedFullFrame
    }) {
        let roi = centered_roi(input.dimensions, 256);
        wsi_region_rgb.bench_function(format!("j2k/{}", input.name), |b| {
            b.iter(|| j2k_decode_region(&input.bytes, 256));
        });
        wsi_region_rgb.bench_function(format!("jpeg-decoder/{}", input.name), |b| {
            b.iter(|| jpeg_decoder_decode_region(&input.bytes, 256));
        });
        wsi_region_rgb.bench_function(format!("zune-jpeg/{}", input.name), |b| {
            b.iter(|| zune_decode_region(&input.bytes, 256));
        });
        if libjpeg_turbo_available() {
            let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
            wsi_region_rgb.bench_function(format!("libjpeg-turbo/{}", input.name), move |b| {
                b.iter(|| libjpeg_turbo_decode_region(&mut turbo, &input.bytes, roi));
            });
        }
    }
    wsi_region_rgb.finish();

    for (group_name, scale) in [
        ("wsi_scaled_rgb_q2", Downscale::Half),
        ("wsi_scaled_rgb_q4", Downscale::Quarter),
        ("wsi_scaled_rgb_q8", Downscale::Eighth),
    ] {
        let mut group = c.benchmark_group(group_name);
        for input in inputs.iter().filter(|input| {
            input.mode == DecodeMode::Rgb && input.input_class == CorpusInputClass::BoundedFullFrame
        }) {
            group.bench_function(format!("j2k/{}", input.name), |b| {
                b.iter(|| j2k_decode_scaled(&input.bytes, scale));
            });
            group.bench_function(format!("jpeg-decoder/{}", input.name), |b| {
                b.iter(|| jpeg_decoder_decode_scaled(&input.bytes, scale));
            });
            group.bench_function(format!("zune-jpeg/{}", input.name), |b| {
                b.iter(|| zune_decode_scaled(&input.bytes, scale));
            });
            if libjpeg_turbo_available() {
                let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
                group.bench_function(format!("libjpeg-turbo/{}", input.name), move |b| {
                    b.iter(|| {
                        libjpeg_turbo_decode_scaled(&mut turbo, &input.bytes, scale);
                    });
                });
            }
        }
        group.finish();
    }

    for (group_name, scale) in [
        ("wsi_region_scaled_rgb_q2", Downscale::Half),
        ("wsi_region_scaled_rgb_q4", Downscale::Quarter),
        ("wsi_region_scaled_rgb_q8", Downscale::Eighth),
    ] {
        let mut group = c.benchmark_group(group_name);
        for input in inputs.iter().filter(|input| {
            input.mode == DecodeMode::Rgb && input.input_class == CorpusInputClass::BoundedFullFrame
        }) {
            let roi = centered_roi(input.dimensions, 256);
            group.bench_function(format!("j2k/{}", input.name), |b| {
                b.iter(|| j2k_decode_region_scaled(&input.bytes, 256, scale));
            });
            group.bench_function(format!("jpeg-decoder/{}", input.name), |b| {
                b.iter(|| {
                    jpeg_decoder_decode_region_scaled(&input.bytes, 256, scale);
                });
            });
            group.bench_function(format!("zune-jpeg/{}", input.name), |b| {
                b.iter(|| zune_decode_region_scaled(&input.bytes, 256, scale));
            });
            if libjpeg_turbo_available() {
                let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
                group.bench_function(format!("libjpeg-turbo/{}", input.name), move |b| {
                    b.iter(|| {
                        libjpeg_turbo_decode_region_scaled(&mut turbo, &input.bytes, roi, scale);
                    });
                });
            }
        }
        group.finish();
    }

    let mut wsi_tile_batch_scaled_rgb_q4 = c.benchmark_group("wsi_tile_batch_scaled_rgb_q4");
    for input in inputs.iter().filter(|input| input.mode == DecodeMode::Rgb) {
        wsi_tile_batch_scaled_rgb_q4.bench_function(format!("j2k/{}", input.name), |b| {
            b.iter(|| {
                j2k_decode_tile_batch_scaled(&input.bytes, 64, Downscale::Quarter, ONE_WORKER);
            });
        });
        wsi_tile_batch_scaled_rgb_q4.bench_function(format!("jpeg-decoder/{}", input.name), |b| {
            b.iter(|| jpeg_decoder_decode_batch_scaled(&input.bytes, 64, Downscale::Quarter));
        });
        wsi_tile_batch_scaled_rgb_q4.bench_function(format!("zune-jpeg/{}", input.name), |b| {
            b.iter(|| zune_decode_batch_scaled(&input.bytes, 64, Downscale::Quarter));
        });
        if libjpeg_turbo_available() {
            let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
            wsi_tile_batch_scaled_rgb_q4.bench_function(
                format!("libjpeg-turbo/{}", input.name),
                move |b| {
                    b.iter(|| {
                        libjpeg_turbo_decode_batch_scaled(
                            &mut turbo,
                            &input.bytes,
                            64,
                            Downscale::Quarter,
                        );
                    });
                },
            );
        }
    }
    wsi_tile_batch_scaled_rgb_q4.finish();

    let mut wsi_tile_batch_region_scaled_rgb_q4 =
        c.benchmark_group("wsi_tile_batch_region_scaled_rgb_q4");
    for input in inputs.iter().filter(|input| input.mode == DecodeMode::Rgb) {
        let roi = centered_roi(input.dimensions, 256);
        wsi_tile_batch_region_scaled_rgb_q4.bench_function(format!("j2k/{}", input.name), |b| {
            b.iter(|| {
                j2k_decode_tile_batch_region_scaled(
                    &input.bytes,
                    64,
                    256,
                    Downscale::Quarter,
                    ONE_WORKER,
                );
            });
        });
        wsi_tile_batch_region_scaled_rgb_q4.bench_function(
            format!("jpeg-decoder/{}", input.name),
            |b| {
                b.iter(|| {
                    jpeg_decoder_decode_batch_region_scaled(
                        &input.bytes,
                        64,
                        256,
                        Downscale::Quarter,
                    );
                });
            },
        );
        wsi_tile_batch_region_scaled_rgb_q4.bench_function(
            format!("zune-jpeg/{}", input.name),
            |b| {
                b.iter(|| {
                    zune_decode_batch_region_scaled(&input.bytes, 64, 256, Downscale::Quarter);
                });
            },
        );
        if libjpeg_turbo_available() {
            let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
            wsi_tile_batch_region_scaled_rgb_q4.bench_function(
                format!("libjpeg-turbo/{}", input.name),
                move |b| {
                    b.iter(|| {
                        libjpeg_turbo_decode_batch_region_scaled(
                            &mut turbo,
                            &input.bytes,
                            64,
                            roi,
                            Downscale::Quarter,
                        );
                    });
                },
            );
        }
    }
    wsi_tile_batch_region_scaled_rgb_q4.finish();
}

fn bench_turbo_prepared(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    bytes: &[u8],
    mode: DecodeMode,
) {
    if !libjpeg_turbo_available() {
        return;
    }
    let mut turbo = TurboJpegDecoder::new().expect("libjpeg-turbo decoder");
    let info = turbo.prepare_rgb(bytes).expect("libjpeg-turbo prepare");
    let channels = match mode {
        DecodeMode::Gray => 1,
        DecodeMode::Rgb => 3,
    };
    let stride = info.width as usize * channels;
    let mut output = vec![0u8; stride * info.height as usize];
    let mut run = || {
        let result = match mode {
            DecodeMode::Gray => turbo.decode_prepared_gray_into(
                bytes,
                &mut output,
                stride,
                info.width as usize,
                info.height as usize,
            ),
            DecodeMode::Rgb => turbo.decode_prepared_rgb_into(
                bytes,
                &mut output,
                stride,
                info.width as usize,
                info.height as usize,
            ),
        };
        result.expect("libjpeg-turbo prepared decode");
        std::hint::black_box(&output);
    };
    run();
    group.bench_function(format!("libjpeg-turbo_prepared/{name}"), |b| {
        b.iter(&mut run);
    });
}

fn wsi_tile_batch_size() -> usize {
    std::env::var("J2K_JPEG_TILE_BATCH_SIZE")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(64)
}

criterion_group!(compare_benches, bench_compare);
criterion_main!(compare_benches);
