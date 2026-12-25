// SPDX-License-Identifier: MIT OR Apache-2.0

//! Noise starts halfway down a flat image to force a switch from `f32` to
//! integers after rows have already reached the sink. Compare with the same
//! integer reference as `reversible_data_check`.

use alloc::vec::Vec;

use j2k_test_support::{
    coarse_bands_raised, exponent_of_24_bits, with_component_exponents, with_qcd_exponents,
};

use super::reversible_data_check::{codestream, crafted_codestream, HEIGHT, WIDTH};
use crate::j2c::codestream::FORCE_EXACT_INTEGER_DECODE;
use crate::j2c::{keeping_wide_samples, with_integer_lanes};
use crate::{
    ComponentPlane, ComponentRowSink, CpuDecodeParallelism, DecodeSettings, DecoderContext, Image,
};

type Region = (u32, u32, u32, u32);

/// Collects the rows a sink receives into region-sized planes and, when it
/// offers an RGB8 region, the RGB8 pixels, packed by the decode or rounded
/// and saturated here from the rows it hands over.
struct Rows {
    width: usize,
    samples: usize,
    planes: Vec<Vec<f32>>,
    rgb8: Option<Vec<u8>>,
}

impl Rows {
    fn new((_, _, width, height): Region, rgb8: bool) -> Self {
        let samples = (width * height) as usize;
        Self {
            width: width as usize,
            samples,
            planes: Vec::new(),
            rgb8: rgb8.then(|| alloc::vec![0; 3 * samples]),
        }
    }
}

impl ComponentRowSink for Rows {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "samples are rounded and saturated to 8 bits, as the destination contract says"
    )]
    fn write_rows(&mut self, x: u32, y: u32, planes: &[ComponentPlane<'_>]) {
        let (width, height) = planes[0].dimensions();
        if self.planes.is_empty() {
            self.planes = alloc::vec![alloc::vec![0.0; self.samples]; planes.len()];
        }
        for (channel, (plane, samples)) in planes.iter().zip(&mut self.planes).enumerate() {
            for row in 0..height as usize {
                let at = (y as usize + row) * self.width + x as usize;
                let from = row * width as usize;
                let rows = &plane.samples()[from..from + width as usize];
                samples[at..at + width as usize].copy_from_slice(rows);
                if let Some(rgb8) = self.rgb8.as_mut().filter(|_| planes.len() == 3) {
                    for (column, sample) in rows.iter().enumerate() {
                        rgb8[(at + column) * 3 + channel] = sample.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }

    fn rgb8_region(&mut self, width: u32, height: u32) -> Option<&mut [u8]> {
        let len = 3 * width as usize * height as usize;
        self.rgb8.as_mut().map(|rgb8| &mut rgb8[..len])
    }
}

struct Route {
    label: &'static str,
    parallelism: CpuDecodeParallelism,
    threads: Option<usize>,
    whole_window_tier1: bool,
    rows: bool,
}

const ROUTES: [Route; 5] = [
    Route {
        label: "line route over whole windows",
        parallelism: CpuDecodeParallelism::Serial,
        threads: None,
        whole_window_tier1: true,
        rows: false,
    },
    Route {
        label: "serial bands into planes",
        parallelism: CpuDecodeParallelism::Serial,
        threads: None,
        whole_window_tier1: false,
        rows: false,
    },
    Route {
        label: "pool bands into planes",
        parallelism: CpuDecodeParallelism::Auto,
        threads: Some(4),
        whole_window_tier1: false,
        rows: false,
    },
    Route {
        label: "rows from serial bands",
        parallelism: CpuDecodeParallelism::Serial,
        threads: None,
        whole_window_tier1: false,
        rows: true,
    },
    Route {
        label: "rows from pool bands",
        parallelism: CpuDecodeParallelism::Auto,
        threads: Some(4),
        whole_window_tier1: false,
        rows: true,
    },
];

struct Streamed {
    /// Native samples from planes, or the sink's RGB8 pixels.
    native: Vec<u8>,
    planes: Vec<Vec<f32>>,
    pool_band_components: usize,
    switches: Switches,
    on_route: bool,
}

impl Streamed {
    fn new(
        context: &DecoderContext<'_>,
        (native, planes): (Vec<u8>, Vec<Vec<f32>>),
        on_route: bool,
    ) -> Self {
        let counters = &context.tile_decode_context.debug_counters;
        #[cfg(feature = "parallel")]
        let batched = counters.pool_band_readers > 1;
        #[cfg(not(feature = "parallel"))]
        let batched = false;
        Self {
            native,
            planes,
            pool_band_components: counters.pool_band_components,
            switches: Switches {
                levels: counters.integer_line_levels,
                mid_image: counters.integer_line_levels_mid_image,
                rct_tiles: counters.integer_rct_tiles,
                rct_rows: counters.integer_rct_rows,
                batched_rct_rows: if batched {
                    counters.integer_rct_rows
                } else {
                    0
                },
                lanes: counters.lane_line_levels,
            },
            on_route,
        }
    }
}

fn context<'a>(route: &Route) -> DecoderContext<'a> {
    let mut context = DecoderContext::default();
    context.set_cpu_decode_parallelism(route.parallelism);
    context.tile_decode_context.whole_window_tier1 = route.whole_window_tier1;
    context
}

fn on_pool<T: Send>(threads: Option<usize>, decode: impl FnOnce() -> T + Send) -> T {
    match threads {
        #[cfg(feature = "parallel")]
        Some(threads) => rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("test pool")
            .install(decode),
        _ => decode(),
    }
}

fn streamed(image: &Image<'_>, roi: Region, route: &Route, rgb8: bool) -> Streamed {
    on_pool(route.threads, || {
        let mut context = context(route);
        if route.rows {
            let mut sink = Rows::new(roi, rgb8);
            image
                .decode_region_rows_for_integer_output_with_context(roi, &mut context, &mut sink)
                .unwrap_or_else(|error| panic!("{}: rows: {error:?}", route.label));
            let on_route = context.tile_decode_context.stream_rows;
            Streamed::new(
                &context,
                (sink.rgb8.unwrap_or_default(), sink.planes),
                on_route,
            )
        } else {
            let native = image
                .decode_native_region_with_context(roi, &mut context)
                .unwrap_or_else(|error| panic!("{}: native region: {error:?}", route.label))
                .data;
            let on_route = context.tile_decode_context.line_region_idwt;
            Streamed::new(&context, (native, Vec::new()), on_route)
        }
    })
}

/// The integer path's native region samples, its region planes, and its
/// RGB8 rows when `rgb8`, with every reversible component on it.
fn reference(image: &Image<'_>, roi: Region, rgb8: bool) -> (Vec<u8>, Vec<Vec<f32>>, Vec<u8>) {
    FORCE_EXACT_INTEGER_DECODE.with(|force| force.set(true));
    let mut context = DecoderContext::default();
    context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
    let native = image
        .decode_native_region_with_context(roi, &mut context)
        .expect("integer native region")
        .data;
    let mut context = DecoderContext::default();
    context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
    let planes = image
        .decode_region_components_for_integer_output_with_context(roi, &mut context)
        .expect("integer region planes")
        .planes()
        .iter()
        .map(|plane| plane.samples()[..(roi.2 * roi.3) as usize].to_vec())
        .collect();
    let mut packed = Vec::new();
    if rgb8 {
        let mut context = DecoderContext::default();
        context.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
        let mut sink = Rows::new(roi, true);
        image
            .decode_region_rows_for_integer_output_with_context(roi, &mut context, &mut sink)
            .expect("integer RGB8 rows");
        packed = sink.rgb8.unwrap_or_default();
    }
    FORCE_EXACT_INTEGER_DECODE.with(|force| force.set(false));
    (native, planes, packed)
}

/// Float planes hold the integer samples exactly below 2^23; past that,
/// where every integer output clamps, they hold a large value of the same
/// sign.
fn assert_planes_match(actual: &[Vec<f32>], expected: &[Vec<f32>], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: components");
    for (component, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label}: component {component}"
        );
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let matches = if expected.abs() < 8_388_608.0 {
                actual.to_bits() == expected.to_bits()
            } else {
                actual.abs() >= 8_388_608.0 && actual.signum() == expected.signum()
            };
            assert!(
                matches,
                "{label}: component {component} sample {index}: {actual} != {expected}"
            );
        }
    }
}

/// What routes switched to integers: levels, levels that switched after
/// streaming rows in `f32`, tiles and rows whose RCT ran in integers; and
/// the rows that did so on batches of a reader per component.
#[derive(Default, Debug)]
struct Switches {
    levels: usize,
    mid_image: usize,
    rct_tiles: usize,
    rct_rows: usize,
    batched_rct_rows: usize,
    /// Levels that lifted in `i32` lanes.
    lanes: usize,
}

fn assert_streams_match_integer_decode(bytes: &[u8], label: &str) -> Switches {
    assert_regions_match_integer_decode(bytes, label, &[(17, 9, 40, 33)], true)
}

/// [`assert_streams_match_integer_decode`] over the whole image and
/// `regions`, its bands on the pool where the route names them when
/// `pooled`, which small tiles leave to the serial bands.
fn assert_regions_match_integer_decode(
    bytes: &[u8],
    label: &str,
    regions: &[Region],
    pooled: bool,
) -> Switches {
    let image = Image::new(bytes, &DecodeSettings::default()).expect("parse");
    let (width, height) = (image.width(), image.height());
    let mut switches = Switches::default();
    for &roi in core::iter::once(&(0, 0, width, height)).chain(regions) {
        let (native, planes, _) = reference(&image, roi, false);
        for route in &ROUTES {
            if route.threads.is_some() && !cfg!(feature = "parallel") {
                continue;
            }
            let label = alloc::format!("{label}, {}, {roi:?}", route.label);
            let decoded = streamed(&image, roi, route, false);
            assert!(decoded.on_route, "{label}: takes the streamed route");
            if pooled && route.threads.is_some() {
                assert!(
                    decoded.pool_band_components > 0,
                    "{label}: bands on the pool"
                );
            }
            if route.rows {
                assert_planes_match(&decoded.planes, &planes, &label);
            } else {
                assert!(decoded.native == native, "{label}: native samples");
            }
            switches.levels += decoded.switches.levels;
            switches.mid_image += decoded.switches.mid_image;
            switches.rct_tiles += decoded.switches.rct_tiles;
            switches.rct_rows += decoded.switches.rct_rows;
            switches.batched_rct_rows += decoded.switches.batched_rct_rows;
            switches.lanes += decoded.switches.lanes;
        }
    }
    switches
}

fn assert_wide_samples_match_integer_decode(bytes: &[u8], label: &str) -> Switches {
    // The data check keeps the wide samples, which the lanes skip.
    let switches = with_integer_lanes(false, || {
        keeping_wide_samples(|| {
            assert_streams_match_integer_decode(bytes, &alloc::format!("{label}, wide"))
        })
    });
    assert!(switches.rct_tiles > 0, "{label}: integer RCT tiles");
    assert!(switches.rct_rows > 0, "{label}: integer RCT rows");
    switches
}

#[test]
fn streamed_reversible_transforms_past_the_f32_range_decode_like_the_integer_path() {
    // The `i32` lanes bypass the data check, so switch counts cover only the
    // remaining work.
    for lanes in [false, true] {
        with_integer_lanes(lanes, || {
            let everywhere = |_, _| true;
            for high_throughput in [false, true] {
                let coder = if high_throughput { "HT" } else { "classic" };
                for (components, mct) in [(1, false), (3, true)] {
                    let source = codestream(
                        (WIDTH, HEIGHT),
                        components,
                        mct,
                        high_throughput,
                        None,
                        everywhere,
                    );
                    let raised = with_qcd_exponents(
                        &source,
                        coarse_bands_raised(4, exponent_of_24_bits(&source)),
                    );
                    let label = alloc::format!("{coder} x{components} coarse bands raised");
                    let switches = assert_streams_match_integer_decode(&raised, &label);
                    assert!(lanes || switches.levels > 0, "{label}: {switches:?}");
                    if mct {
                        let wide = assert_wide_samples_match_integer_decode(&raised, &label);
                        // HTJ2K tiles reconstruct each component on its own reader
                        // on the pool.
                        assert!(
                            lanes
                                || !high_throughput
                                || !cfg!(feature = "parallel")
                                || wide.batched_rct_rows > 0,
                            "{label}: {wide:?}"
                        );
                    }

                    // Three guard bits put the coefficients at up to 24 bits, whose
                    // `f32` sums lose their low bit at the first level.
                    for guard_bits in [1, 3] {
                        let crafted =
                            crafted_codestream(high_throughput, components, mct, guard_bits);
                        let label = alloc::format!(
                            "{coder} x{components} crafted, {guard_bits} guard bits"
                        );
                        let switches = assert_streams_match_integer_decode(&crafted, &label);
                        assert!(lanes || switches.levels > 0, "{label}: {switches:?}");
                        if mct {
                            assert!(
                                lanes || switches.rct_tiles + switches.rct_rows > 0,
                                "{label}: {switches:?}"
                            );
                        }
                    }
                }
                for mct in [false, true] {
                    let source =
                        codestream((WIDTH, HEIGHT), 3, mct, high_throughput, None, everywhere);
                    let raised = with_component_exponents(
                        &source,
                        1,
                        coarse_bands_raised(4, exponent_of_24_bits(&source)),
                    );
                    let label = alloc::format!("{coder} x3 mct {mct} one component raised");
                    let switches = assert_streams_match_integer_decode(&raised, &label);
                    assert!(lanes || switches.levels > 0, "{label}: {switches:?}");
                }
            }
        });
    }
}

/// Noise only below the middle of the image: the levels stream their top
/// rows in `f32` and switch to integers when they reach it, keeping every
/// row they made.
#[test]
fn streamed_levels_switch_to_integers_partway_down_the_image() {
    for lanes in [false, true] {
        with_integer_lanes(lanes, || {
            for high_throughput in [false, true] {
                for (components, mct) in [(1, false), (3, true)] {
                    let source = codestream(
                        (WIDTH, HEIGHT),
                        components,
                        mct,
                        high_throughput,
                        None,
                        |_, y| y >= HEIGHT / 2,
                    );
                    let raised = with_qcd_exponents(
                        &source,
                        coarse_bands_raised(4, exponent_of_24_bits(&source)),
                    );
                    let label = alloc::format!(
                        "{} x{components} noisy bottom half",
                        if high_throughput { "HT" } else { "classic" }
                    );
                    let switches = assert_streams_match_integer_decode(&raised, &label);
                    assert!(lanes || switches.mid_image > 0, "{label}: {switches:?}");
                }
            }
        });
    }
}

/// Tiles of 64 x 64 with noise in one of them: only that tile switches,
/// and regions across tiles stream each tile's rows.
#[test]
fn streamed_tiles_switch_on_their_own_data() {
    for high_throughput in [false, true] {
        let source = codestream(
            (256, 128),
            3,
            true,
            high_throughput,
            Some((64, 64)),
            |x, y| (64..128).contains(&x) && y < 64,
        );
        let raised = with_qcd_exponents(
            &source,
            coarse_bands_raised(4, exponent_of_24_bits(&source)),
        );
        let label = alloc::format!(
            "{} tiled, one noisy tile",
            if high_throughput { "HT" } else { "classic" }
        );
        let switches = assert_regions_match_integer_decode(
            &raised,
            &label,
            &[(40, 20, 150, 90), (70, 3, 40, 50)],
            false,
        );
        assert!(switches.levels > 0, "{label}: {switches:?}");
    }
}

#[test]
fn streamed_rgb8_rows_past_the_f32_range_pack_like_the_integer_path() {
    for high_throughput in [false, true] {
        let pixels: Vec<u8> = (0..256 * 128 * 3_u32)
            .map(|index| (index.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        let options = crate::EncodeOptions {
            num_decomposition_levels: 3,
            reversible: true,
            use_mct: true,
            tile_size: Some((64, 64)),
            ..crate::EncodeOptions::default()
        };
        let source = if high_throughput {
            crate::encode_htj2k(&pixels, 256, 128, 3, 8, false, &options)
        } else {
            crate::encode(&pixels, 256, 128, 3, 8, false, &options)
        }
        .expect("encode 8-bit source");
        let raised = with_qcd_exponents(
            &source,
            coarse_bands_raised(4, exponent_of_24_bits(&source)),
        );
        let image = Image::new(&raised, &DecodeSettings::default()).expect("parse");
        let mut levels = 0;
        for roi in [(0, 0, 256, 128), (30, 20, 150, 90)] {
            let (_, _, expected) = reference(&image, roi, true);
            for route in ROUTES.iter().filter(|route| route.rows) {
                for threads in [route.threads, route.threads.map(|_| 12)] {
                    if threads.is_some() && !cfg!(feature = "parallel") {
                        continue;
                    }
                    let route = Route { threads, ..*route };
                    let label = alloc::format!(
                        "8-bit {}, {} on {threads:?}, {roi:?}",
                        if high_throughput { "HT" } else { "classic" },
                        route.label
                    );
                    let decoded = streamed(&image, roi, &route, true);
                    assert!(decoded.on_route, "{label}: streams its rows");
                    assert!(decoded.native == expected, "{label}: RGB8");
                    levels += decoded.switches.levels;
                }
            }
        }
        assert!(levels > 0, "integer levels");
    }
}
