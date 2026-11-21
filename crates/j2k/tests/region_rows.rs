// SPDX-License-Identifier: MIT OR Apache-2.0

//! A serial 8-bit region decode writes rows into the caller's buffer as they
//! are finished, where a parallel one fills component planes first. Both must
//! write the same bytes, leave stride padding alone, and fail the same way.

use std::sync::{Mutex, Once};

use j2k::{CpuDecodeParallelism, J2kDecoder, J2kError, J2kScratchPool};
use j2k_core::{PixelFormat, Rect};
use j2k_native::{encode, EncodeOptions};
use j2k_test_support::{wrap_jp2_codestream, wrap_jp2_rgba_codestream};

const WIDTH: u32 = 203;
const HEIGHT: u32 = 157;
const PADDING: u8 = 0xab;

fn noisy_pixels(components: u32) -> Vec<u8> {
    let mut state = 0x2545_f491_u32;
    (0..WIDTH * HEIGHT * components)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 24) as u8
        })
        .collect()
}

fn codestream(components: u16, options: &EncodeOptions) -> Vec<u8> {
    let pixels = noisy_pixels(u32::from(components));
    encode(&pixels, WIDTH, HEIGHT, components, 8, false, options).expect("encode fixture")
}

/// The region into a padded buffer, or the error, decoded at `levels`.
fn decode(
    bytes: &[u8],
    parallelism: CpuDecodeParallelism,
    fmt: PixelFormat,
    roi: Rect,
    levels: u8,
) -> Result<Vec<u8>, String> {
    let mut decoder = J2kDecoder::new(bytes).expect("decoder");
    decoder.set_cpu_decode_parallelism(parallelism);
    let divisor = 1 << levels;
    let width = (roi.x + roi.w).div_ceil(divisor) - roi.x / divisor;
    let height = (roi.y + roi.h).div_ceil(divisor) - roi.y / divisor;
    let stride = width as usize * fmt.bytes_per_pixel() + 5;
    let mut out = vec![PADDING; stride * height as usize];
    let result = decoder.decode_region_scaled_pow2_into(
        &mut J2kScratchPool::new(),
        &mut out,
        stride,
        fmt,
        roi,
        levels,
    );
    match result {
        Ok(_) => {
            for row in out.chunks(stride) {
                assert!(
                    row[width as usize * fmt.bytes_per_pixel()..]
                        .iter()
                        .all(|&byte| byte == PADDING),
                    "stride padding untouched"
                );
            }
            Ok(out)
        }
        Err(error) => {
            assert!(
                out.iter().all(|&byte| byte == PADDING),
                "a rejected format writes nothing"
            );
            Err(error_kind(&error))
        }
    }
}

fn error_kind(error: &J2kError) -> String {
    format!("{error:?}")
}

#[test]
fn serial_region_rows_match_parallel_planes() {
    let base = EncodeOptions {
        num_decomposition_levels: 4,
        ..EncodeOptions::default()
    };
    let rgb = codestream(
        3,
        &EncodeOptions {
            reversible: false,
            ..base.clone()
        },
    );
    let rgb_tiled = codestream(
        3,
        &EncodeOptions {
            reversible: true,
            tile_size: Some((64, 64)),
            use_ht_block_coding: true,
            ..base.clone()
        },
    );
    let gray = codestream(
        1,
        &EncodeOptions {
            reversible: true,
            ..base.clone()
        },
    );
    let rgba = codestream(
        4,
        &EncodeOptions {
            reversible: false,
            ..base
        },
    );
    let fixtures = [
        ("rgb", rgb.clone()),
        ("rgb tiled HT", rgb_tiled),
        ("gray", gray.clone()),
        (
            "gray jp2",
            wrap_jp2_codestream(&gray, WIDTH, HEIGHT, 1, 8, 17),
        ),
        (
            "rgb jp2",
            wrap_jp2_codestream(&rgb, WIDTH, HEIGHT, 3, 8, 16),
        ),
        // The channel definition keeps this one on the planes path.
        (
            "rgba jp2",
            wrap_jp2_rgba_codestream(&rgba, WIDTH, HEIGHT, 8),
        ),
    ];
    let regions = [
        Rect {
            x: 0,
            y: 0,
            w: WIDTH,
            h: HEIGHT,
        },
        Rect {
            x: 37,
            y: 21,
            w: 130,
            h: 101,
        },
        Rect {
            x: 63,
            y: 60,
            w: 9,
            h: 70,
        },
    ];
    let mut decoded = 0;
    for (label, bytes) in &fixtures {
        for fmt in [PixelFormat::Rgb8, PixelFormat::Rgba8, PixelFormat::Gray8] {
            for roi in regions {
                for levels in [0, 1, 2] {
                    let serial = decode(bytes, CpuDecodeParallelism::Serial, fmt, roi, levels);
                    let parallel = decode(bytes, CpuDecodeParallelism::Auto, fmt, roi, levels);
                    assert_eq!(serial, parallel, "{label} {fmt:?} {roi:?} levels={levels}");
                    decoded += usize::from(serial.is_ok());
                }
            }
        }
    }
    // Gray to RGB and RGB to gray are rejected; the rest must decode.
    assert!(decoded > 50, "{decoded} decodes succeeded");
}

/// The image decoded into a tight buffer, and its row length.
fn decode_full(
    bytes: &[u8],
    parallelism: CpuDecodeParallelism,
    fmt: PixelFormat,
) -> (Vec<u8>, usize) {
    let mut decoder = J2kDecoder::new(bytes).expect("decoder");
    decoder.set_cpu_decode_parallelism(parallelism);
    let (width, height) = decoder.info().dimensions;
    let stride = width as usize * fmt.bytes_per_pixel();
    let mut out = vec![0; stride * height as usize];
    decoder
        .decode_into(&mut out, stride, fmt)
        .expect("full decode");
    (out, stride)
}

/// A region of a tile whose coarse resolutions are empty (a one-sample tile
/// row or column at an odd position, with two levels) decodes the full
/// image's pixels, on the streamed rows and on the planes, at both bit depths.
#[test]
fn region_of_tile_with_empty_coarse_levels_matches_full_decode() {
    let gray: &[u8] = include_bytes!(
        "../../j2k-test-support/fixtures/empty_coarse_levels/openjpeg_gray_8x6_tile8x5_53.j2k"
    );
    let rgb: &[u8] = include_bytes!(
        "../../j2k-test-support/fixtures/empty_coarse_levels/openjpeg_rgb_6x6_tile5x5_97.j2k"
    );
    let fixtures = [
        (
            "gray 5/3",
            gray,
            [PixelFormat::Gray8, PixelFormat::Gray16],
            [(0, 5, 8, 1), (3, 5, 1, 1), (2, 3, 5, 3), (0, 0, 8, 6)],
        ),
        (
            "rgb 9/7",
            rgb,
            [PixelFormat::Rgb8, PixelFormat::Rgb16],
            [(5, 0, 1, 6), (5, 5, 1, 1), (0, 5, 6, 1), (3, 2, 3, 4)],
        ),
    ];
    for (label, bytes, formats, regions) in fixtures {
        for fmt in formats {
            let bytes_per_pixel = fmt.bytes_per_pixel();
            for parallelism in [CpuDecodeParallelism::Auto, CpuDecodeParallelism::Serial] {
                let (full, full_stride) = decode_full(bytes, parallelism, fmt);
                for (x, y, w, h) in regions {
                    let roi = Rect { x, y, w, h };
                    let stride = w as usize * bytes_per_pixel;
                    let mut out = vec![0; stride * h as usize];
                    let mut decoder = J2kDecoder::new(bytes).expect("decoder");
                    decoder.set_cpu_decode_parallelism(parallelism);
                    decoder
                        .decode_region_into(&mut J2kScratchPool::new(), &mut out, stride, fmt, roi)
                        .unwrap_or_else(|error| {
                            panic!("{label} {fmt:?} {parallelism:?} {roi:?}: {error:?}")
                        });
                    let crop: Vec<u8> = full
                        .chunks(full_stride)
                        .skip(y as usize)
                        .take(h as usize)
                        .flat_map(|row| &row[x as usize * bytes_per_pixel..][..stride])
                        .copied()
                        .collect();
                    assert_eq!(out, crop, "{label} {fmt:?} {parallelism:?} {roi:?}");
                }
            }
        }
    }
    // The reversible image decodes losslessly.
    let expected: Vec<u8> = (0..6_u32)
        .flat_map(|y| (0..8_u32).map(move |x| ((13 * x + 29 * y + 7) % 251) as u8))
        .collect();
    assert_eq!(
        decode_full(gray, CpuDecodeParallelism::Auto, PixelFormat::Gray8).0,
        expected
    );
}

/// The names of the threads on which the native decoder reported decoding
/// a region's tiles on workers.
static TILE_WORKER_THREADS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Records the native decoder's reports of region tiles decoded on workers.
struct TileWorkerLog;

impl log::Log for TileWorkerLog {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.target().ends_with("::tile_workers")
    }

    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) || !record.args().to_string().contains("workers") {
            return;
        }
        if let Some(name) = std::thread::current().name() {
            TILE_WORKER_THREADS
                .lock()
                .expect("worker log")
                .push(name.to_owned());
        }
    }

    fn flush(&self) {}
}

/// Start recording which threads decoded region tiles on workers.
fn watch_tile_workers() {
    static LOGGER: TileWorkerLog = TileWorkerLog;
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        log::set_logger(&LOGGER).expect("only this test binary sets a logger");
        log::set_max_level(log::LevelFilter::Trace);
    });
}

/// Reports of region tiles decoded on workers from threads named `prefix`.
fn tile_worker_reports(prefix: &str) -> usize {
    TILE_WORKER_THREADS
        .lock()
        .expect("worker log")
        .iter()
        .filter(|name| name.starts_with(prefix))
        .count()
}

/// The region `roi` covers at `levels`, in tightly packed `fmt`, decoded
/// with `parallelism` on `pool`, and its covered rectangle.
fn decode_tight(
    bytes: &[u8],
    pool: Option<&rayon::ThreadPool>,
    fmt: PixelFormat,
    roi: Rect,
    levels: u8,
) -> (Vec<u8>, Rect) {
    let decode = || {
        let mut decoder = J2kDecoder::new(bytes).expect("decoder");
        decoder.set_cpu_decode_parallelism(if pool.is_some() {
            CpuDecodeParallelism::Auto
        } else {
            CpuDecodeParallelism::Serial
        });
        let plan = decoder
            .region_decode_plan(fmt, roi, levels)
            .expect("region plan");
        let mut out = vec![0; plan.buffer_bytes];
        let outcome = decoder
            .decode_region_scaled_pow2_into(
                &mut J2kScratchPool::new(),
                &mut out,
                plan.row_bytes,
                fmt,
                roi,
                levels,
            )
            .unwrap_or_else(|error| panic!("{fmt:?} {roi:?} levels={levels}: {error:?}"));
        assert_eq!(outcome.decoded, plan.output_region);
        (out, plan.output_region)
    };
    match pool {
        Some(pool) => pool.install(decode),
        None => decode(),
    }
}

/// The whole image at `levels` in tightly packed `fmt`, decoded serially.
fn decode_scaled_tight(bytes: &[u8], fmt: PixelFormat, levels: u8) -> (Vec<u8>, usize) {
    let scale = match levels {
        0 => j2k_core::Downscale::None,
        1 => j2k_core::Downscale::Half,
        2 => j2k_core::Downscale::Quarter,
        _ => j2k_core::Downscale::Eighth,
    };
    let mut decoder = J2kDecoder::new(bytes).expect("decoder");
    decoder.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
    let (width, height) = decoder.info().dimensions;
    let divisor = 1 << levels;
    let (width, height) = (width.div_ceil(divisor), height.div_ceil(divisor));
    let stride = width as usize * fmt.bytes_per_pixel();
    let mut out = vec![0; stride * height as usize];
    decoder
        .decode_scaled_into(&mut J2kScratchPool::new(), &mut out, stride, fmt, scale)
        .expect("scaled decode");
    (out, stride)
}

/// A tightly packed RGB8 region that meets several tiles decodes them at
/// once under `Auto`, packing each tile's rows straight into the caller's
/// rows; other outputs keep the serial tile loop. Every pool size, the
/// serial decode and a crop of the full decode must agree, at every
/// reduction, for windows over several tiles and for the whole image.
#[test]
fn tight_regions_over_several_tiles_match_the_full_decode() {
    watch_tile_workers();
    let base = EncodeOptions {
        num_decomposition_levels: 3,
        tile_size: Some((48, 40)),
        ..EncodeOptions::default()
    };
    let ht = codestream(
        3,
        &EncodeOptions {
            reversible: true,
            use_ht_block_coding: true,
            ..base.clone()
        },
    );
    let classic = codestream(
        3,
        &EncodeOptions {
            reversible: false,
            ..base.clone()
        },
    );
    let gray = codestream(
        1,
        &EncodeOptions {
            reversible: false,
            use_ht_block_coding: true,
            ..base
        },
    );
    // Named apart from every other test's threads.
    let pool_name = |threads: usize| format!("tight-regions-{threads}-");
    let pools: Vec<rayon::ThreadPool> = [2, 4, 8, 16]
        .into_iter()
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(move |index| format!("tight-regions-{threads}-{index}"))
                .build()
                .expect("pool")
        })
        .collect();
    let rgb = [PixelFormat::Rgb8, PixelFormat::Rgba8, PixelFormat::Rgb16];
    let fixtures = [
        ("HT 5/3", &ht, &rgb[..]),
        ("classic 9/7", &classic, &rgb[..]),
        ("gray HT 9/7", &gray, &[PixelFormat::Gray8][..]),
    ];
    let regions = [
        // Two by two tiles, three by three tiles, and the whole image.
        Rect {
            x: 40,
            y: 32,
            w: 48,
            h: 40,
        },
        Rect {
            x: 24,
            y: 16,
            w: 104,
            h: 88,
        },
        Rect {
            x: 0,
            y: 0,
            w: WIDTH,
            h: HEIGHT,
        },
    ];
    for (label, bytes, formats) in fixtures {
        for &fmt in formats {
            let bytes_per_pixel = fmt.bytes_per_pixel();
            for levels in [0, 2, 3] {
                let (full, full_stride) = decode_scaled_tight(bytes, fmt, levels);
                for roi in regions {
                    let (serial, output) = decode_tight(bytes, None, fmt, roi, levels);
                    let crop: Vec<u8> = full
                        .chunks(full_stride)
                        .skip(output.y as usize)
                        .take(output.h as usize)
                        .flat_map(|row| {
                            &row[output.x as usize * bytes_per_pixel..]
                                [..output.w as usize * bytes_per_pixel]
                        })
                        .copied()
                        .collect();
                    let case = format!("{label} {fmt:?} {roi:?} levels={levels}");
                    assert_eq!(serial, crop, "{case}");
                    for pool in &pools {
                        let threads = pool.current_num_threads();
                        let reports = tile_worker_reports(&pool_name(threads));
                        let (auto, _) = decode_tight(bytes, Some(pool), fmt, roi, levels);
                        assert_eq!(auto, serial, "{case} on {threads}");
                        // Only RGB8 decodes its tiles on workers, whenever
                        // rows stream; at 1/8 resolution no IDWT level is
                        // left to stream them from.
                        let on_workers = tile_worker_reports(&pool_name(threads)) - reports;
                        let expected = usize::from(fmt == PixelFormat::Rgb8 && levels < 3);
                        assert_eq!(on_workers, expected, "{case} on {threads}");
                    }
                }
            }
        }
    }
}
