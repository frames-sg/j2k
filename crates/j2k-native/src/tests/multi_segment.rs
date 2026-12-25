// SPDX-License-Identifier: MIT OR Apache-2.0

//! See `fixtures/multi_segment/README.md` for the `OpenJPEG` encoding commands
//! and per-component packet layout.

use alloc::string::String;
use alloc::vec::Vec;
use core::cell::Cell;

use crate::{
    ComponentPlane, ComponentRowSink, CpuDecodeParallelism, DecodeSettings, DecoderContext, Image,
};

const FIXTURES: [(&str, &[u8]); 11] = [
    (
        "bypass gray 5/3",
        include_bytes!("../../fixtures/multi_segment/bypass_gray_53.j2k"),
    ),
    (
        "bypass rgb 9/7",
        include_bytes!("../../fixtures/multi_segment/bypass_rgb_97.j2k"),
    ),
    (
        "termall gray 9/7",
        include_bytes!("../../fixtures/multi_segment/termall_gray_97.j2k"),
    ),
    (
        "termall rgb 5/3",
        include_bytes!("../../fixtures/multi_segment/termall_rgb_53.j2k"),
    ),
    (
        "reset rgb 9/7",
        include_bytes!("../../fixtures/multi_segment/reset_rgb_97.j2k"),
    ),
    (
        "segmark gray 5/3",
        include_bytes!("../../fixtures/multi_segment/segmark_gray_53.j2k"),
    ),
    (
        "bypass and termall gray 9/7",
        include_bytes!("../../fixtures/multi_segment/bypass_termall_gray_97.j2k"),
    ),
    (
        "bypass and termall rgb 5/3",
        include_bytes!("../../fixtures/multi_segment/bypass_termall_rgb_53.j2k"),
    ),
    (
        "all modes gray 9/7",
        include_bytes!("../../fixtures/multi_segment/all_modes_gray_97.j2k"),
    ),
    (
        "bypass rgb 9/7, 64 x 64 blocks",
        include_bytes!("../../fixtures/multi_segment/bypass_rgb_97_64x64.j2k"),
    ),
    (
        "bypass rgb 5/3, code-block size per component",
        include_bytes!("../../fixtures/multi_segment/bypass_rgb_53_blocks_per_component.j2k"),
    ),
];

struct Rows {
    width: usize,
    planes: Vec<Vec<u32>>,
    arrivals: Vec<u8>,
}

impl ComponentRowSink for Rows {
    fn write_rows(&mut self, x: u32, y: u32, planes: &[ComponentPlane<'_>]) {
        if self.planes.is_empty() {
            self.planes = alloc::vec![alloc::vec![0; self.arrivals.len()]; planes.len()];
        }
        let (width, height) = planes[0].dimensions();
        for (component, plane) in planes.iter().enumerate() {
            for row in 0..height as usize {
                for column in 0..width as usize {
                    let at = (y as usize + row) * self.width + x as usize + column;
                    self.planes[component][at] =
                        plane.samples()[row * width as usize + column].to_bits();
                    if component == 0 {
                        self.arrivals[at] += 1;
                    }
                }
            }
        }
    }
}

struct Decoded {
    samples: Vec<Vec<u32>>,
    streamed: bool,
    pool_components: usize,
    parted_bands: usize,
    uncharged_line_samples: usize,
    channel_bytes: usize,
    /// The bytes the decode's budget held after `reset`.
    baseline_bytes: usize,
    /// Bytes charged, then bytes held once the bands decoded.
    thread_scratch: (usize, usize),
}

fn context(parallelism: CpuDecodeParallelism) -> DecoderContext<'static> {
    let mut context = DecoderContext::default();
    context.set_cpu_decode_parallelism(parallelism);
    context
}

fn rows(image: &Image<'_>, roi: (u32, u32, u32, u32)) -> Decoded {
    rows_with(image, roi, |_| {})
}

fn rows_with(
    image: &Image<'_>,
    roi: (u32, u32, u32, u32),
    configure: impl FnOnce(&mut DecoderContext<'_>),
) -> Decoded {
    let mut context = context(CpuDecodeParallelism::Auto);
    configure(&mut context);
    let mut sink = Rows {
        width: roi.2 as usize,
        planes: Vec::new(),
        arrivals: alloc::vec![0; (roi.2 * roi.3) as usize],
    };
    image
        .decode_region_rows_for_integer_output_with_context(roi, &mut context, &mut sink)
        .expect("decode region rows");
    assert!(
        sink.arrivals.iter().all(|&count| count == 1),
        "every sample arrives once"
    );
    let counters = context.tile_decode_context.debug_counters;
    Decoded {
        samples: sink.planes,
        streamed: context.tile_decode_context.stream_rows,
        pool_components: counters.pool_band_components,
        parted_bands: counters.pool_band_parts,
        uncharged_line_samples: counters.uncharged_line_samples,
        channel_bytes: counters.workspace_peak.bytes().channels,
        baseline_bytes: counters.decode_baseline_bytes,
        thread_scratch: (
            counters.thread_scratch_charged,
            counters.thread_scratch_held,
        ),
    }
}

fn planes(image: &Image<'_>, roi: (u32, u32, u32, u32)) -> Vec<Vec<u32>> {
    let mut context = context(CpuDecodeParallelism::Serial);
    let components = image
        .decode_region_components_for_integer_output_with_context(roi, &mut context)
        .expect("decode region planes");
    components
        .planes()
        .iter()
        .map(|plane| {
            plane.samples()[..(roi.2 * roi.3) as usize]
                .iter()
                .map(|sample| sample.to_bits())
                .collect()
        })
        .collect()
}

fn native(image: &Image<'_>, roi: Option<(u32, u32, u32, u32)>) -> Vec<u8> {
    let mut context = context(CpuDecodeParallelism::Auto);
    match roi {
        Some(roi) => image.decode_native_region_with_context(roi, &mut context),
        None => image.decode_native_with_context(&mut context),
    }
    .expect("decode native samples")
    .data
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("build pool")
}

fn regions(image: &Image<'_>) -> [(u32, u32, u32, u32); 3] {
    let (width, height) = (image.width(), image.height());
    [
        (0, 0, width, height),
        (width / 5, height / 7, width / 2, height / 3),
        (width / 3, 1, width / 4, height - 2),
    ]
}

#[test]
fn multi_segment_blocks_decode_on_a_pool_as_on_one_thread() {
    let one = pool(1);
    for (label, bytes) in FIXTURES {
        for reduction in [0_u8, 1] {
            let image = Image::new_with_reduction(bytes, &DecodeSettings::default(), reduction)
                .expect("parse fixture");
            let regions = regions(&image);
            let expected_full = one.install(|| native(&image, None));
            let expected: Vec<_> = regions
                .iter()
                .map(|&roi| one.install(|| (native(&image, Some(roi)), rows(&image, roi))))
                .collect();
            for (&roi, (_, rows)) in regions.iter().zip(&expected) {
                assert_eq!(
                    rows.samples,
                    planes(&image, roi),
                    "{label} 1/{} {roi:?}: rows on one thread against the planes",
                    1 << reduction
                );
            }
            for threads in [2, 4, 12] {
                pool(threads).install(|| {
                    assert!(
                        native(&image, None) == expected_full,
                        "{label} 1/{} on {threads} threads: full image",
                        1 << reduction
                    );
                    for (&roi, (expected_native, expected_rows)) in regions.iter().zip(&expected) {
                        let context = format!("{label} 1/{} {roi:?}", 1 << reduction);
                        assert!(
                            native(&image, Some(roi)) == *expected_native,
                            "{context} on {threads} threads: region"
                        );
                        assert_eq!(
                            rows(&image, roi).samples,
                            expected_rows.samples,
                            "{context} on {threads} threads: rows"
                        );
                    }
                });
            }
        }
    }
}

/// On a pool, these tiles decode on the pool's own routes: the tile route
/// for the planes, and pool bands for streamed rows, which then hold no
/// planes and leave no line-buffer samples uncharged.
#[test]
fn multi_segment_tiles_take_the_pool_routes() {
    let mut parted = 0;
    for threads in [4, 12] {
        pool(threads).install(|| {
            for (label, bytes) in FIXTURES {
                let image = Image::new(bytes, &DecodeSettings::default()).expect("parse fixture");
                let mut context = context(CpuDecodeParallelism::Auto);
                image
                    .decode_native_with_context(&mut context)
                    .expect("decode fixture");
                assert!(
                    context
                        .tile_decode_context
                        .debug_counters
                        .classic_task_workspace_growths
                        > 0,
                    "{label} on {threads} threads: the planes decode on the tile route"
                );
                for roi in regions(&image) {
                    let decoded = rows(&image, roi);
                    let components = decoded.samples.len();
                    assert!(
                        decoded.streamed
                            && decoded.pool_components == components
                            && decoded.channel_bytes <= 256,
                        "{label} {roi:?} on {threads} threads: rows from pool bands, no \
                         planes: streamed {}, pool components {} of {components}, plane bytes {}",
                        decoded.streamed,
                        decoded.pool_components,
                        decoded.channel_bytes,
                    );
                    assert_eq!(decoded.uncharged_line_samples, 0, "{label} {roi:?}");
                    parted += decoded.parted_bands;
                }
            }
        });
    }
    assert!(parted > 0, "some pool bands decode in parts");
}

/// When the planes would exceed the decode budget, tiles that only serial
/// bands can stream must stream instead of failing.
#[test]
fn rows_stream_from_serial_bands_when_the_planes_pass_the_budget() {
    for (label, bytes) in FIXTURES {
        let image = Image::new(bytes, &DecodeSettings::default()).expect("parse fixture");
        let roi = (0, 0, image.width(), image.height());
        let expected = pool(1).install(|| rows(&image, roi));
        pool(4).install(|| {
            let planes = rows_with(&image, roi, |context| {
                context.tile_decode_context.force_per_sub_band = true;
            });
            assert!(!planes.streamed, "{label}: planes within the budget");
            assert_eq!(planes.samples, expected.samples, "{label}: planes");
            // `reset` charged the structural bytes and the planes: the
            // planes pass this budget, which leaves room for a packet cache
            // of up to half their size, which a decode past the budget
            // drops to try again.
            let budget = planes.baseline_bytes - planes.channel_bytes / 2;
            let streamed = rows_with(&image, roi, |context| {
                context.tile_decode_context.force_per_sub_band = true;
                context.tile_decode_context.planes_budget = Some(budget);
            });
            assert!(
                streamed.streamed && streamed.pool_components == 0 && streamed.channel_bytes <= 256,
                "{label}: serial bands past the budget: streamed {}, pool components {}, plane \
                 bytes {}",
                streamed.streamed,
                streamed.pool_components,
                streamed.channel_bytes,
            );
            assert_eq!(streamed.samples, expected.samples, "{label}: serial bands");
            let pooled = rows_with(&image, roi, |context| {
                context.tile_decode_context.planes_budget = Some(budget);
            });
            let components = pooled.samples.len();
            assert!(
                pooled.streamed && pooled.pool_components == components,
                "{label}: pool bands within the budget"
            );
            assert_eq!(pooled.samples, expected.samples, "{label}: pool bands");
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Segments {
    /// Blocks of several segments.
    segmented: usize,
    raw: usize,
    raw_then_arithmetic: usize,
    /// Segments that hold coding passes and no bytes.
    empty: usize,
}

std::thread_local! {
    /// Whether the image [`segments`] reads codes with selective bypass, and
    /// in one codeword segment per block, and what it found in its tile.
    static STYLE: Cell<(bool, bool)> = const { Cell::new((false, true)) };
    static FOUND: Cell<Option<Segments>> = const { Cell::new(None) };
}

fn segments(image: &Image<'_>) -> Segments {
    let style = image
        .main_header
        .coding_defaults
        .component_coding
        .parameters
        .code_block_style;
    pool(4).install(|| {
        STYLE.with(|cell| {
            cell.set((style.bypass(), style.one_codeword_segment()));
        });
        let mut context = context(CpuDecodeParallelism::Auto);
        context.tile_decode_context.tile_route_post_decode = Some(|records| {
            // Past the first ten passes, the passes but the cleanup ones
            // are raw. A block of one segment numbers its layers'
            // contributions instead.
            let (bypass, single) = STYLE.with(Cell::get);
            let raw = |pass: u8| bypass && pass >= 10 && !pass.is_multiple_of(3);
            let mut found = Segments::default();
            for block in &records.code_blocks {
                // Each segment's first pass, passes and bytes.
                let mut segments: Vec<(u8, u8, usize)> = Vec::new();
                let (mut index, mut passes) = (None, 0_u8);
                for layer in &records.layers[block.layers.clone()] {
                    let Some(range) = layer.segment_shares() else {
                        continue;
                    };
                    for record in &records.segment_shares[range] {
                        if index != Some(record.segment_index) && !(single && index.is_some()) {
                            index = Some(record.segment_index);
                            segments.push((passes, 0, 0));
                        }
                        if let Some(segment) = segments.last_mut() {
                            segment.1 += record.pass_count;
                            segment.2 += record.bytes.len();
                        }
                        passes += record.pass_count;
                    }
                }
                found.segmented += usize::from(segments.len() > 1);
                for (at, &(first, passes, bytes)) in segments.iter().enumerate() {
                    if raw(first) {
                        found.raw += 1;
                        found.raw_then_arithmetic += usize::from(
                            segments.get(at + 1).is_some_and(|&(next, _, _)| !raw(next)),
                        );
                    }
                    found.empty += usize::from(passes > 0 && bytes == 0);
                }
            }
            FOUND.with(|cell| cell.set(Some(found)));
            Ok(())
        });
        image
            .decode_native_with_context(&mut context)
            .expect("decode fixture");
        FOUND
            .with(Cell::take)
            .expect("the tile route decoded the tile")
    })
}

#[test]
fn fixtures_hold_every_kind_of_codeword_segment() {
    let mut empty = 0;
    for (label, bytes) in FIXTURES {
        let image = Image::new(bytes, &DecodeSettings::default()).expect("parse fixture");
        let style = image
            .main_header
            .coding_defaults
            .component_coding
            .parameters
            .code_block_style;
        let found = segments(&image);
        assert_eq!(
            found.segmented > 0,
            !style.one_codeword_segment(),
            "{label}: {found:?}"
        );
        if style.bypass() {
            assert!(
                found.raw > 0 && found.raw_then_arithmetic > 0,
                "{label}: {found:?}"
            );
        }
        empty += found.empty;
    }
    assert!(empty > 0, "some segments hold coding passes and no bytes");
}

struct Outcome {
    planes: Result<Vec<u8>, String>,
    rows: Result<Vec<Vec<u32>>, String>,
    /// Tiles whose failed pool bands decoded again over whole windows, and
    /// the pool threads' scratches still held when they did.
    reruns: usize,
    live_scratches: usize,
}

fn outcome(bytes: &[u8], strict: bool, case: &str) -> Outcome {
    let settings = DecodeSettings {
        strict,
        ..DecodeSettings::default()
    };
    let image = match Image::new(bytes, &settings) {
        Ok(image) => image,
        Err(error) => {
            return Outcome {
                planes: Err(format!("parse {error:?}")),
                rows: Err(format!("parse {error:?}")),
                reruns: 0,
                live_scratches: 0,
            }
        }
    };
    let planes = image
        .decode_native_with_context(&mut context(CpuDecodeParallelism::Auto))
        .map(|decoded| decoded.data)
        .map_err(|error| format!("{error:?}"));
    let roi = (0, 0, image.width(), image.height());
    let mut context = context(CpuDecodeParallelism::Auto);
    let mut sink = Rows {
        width: roi.2 as usize,
        planes: Vec::new(),
        arrivals: alloc::vec![0; (roi.2 * roi.3) as usize],
    };
    let rows = image
        .decode_region_rows_for_integer_output_with_context(roi, &mut context, &mut sink)
        .map(|()| {
            assert!(
                sink.arrivals.iter().all(|&count| count == 1),
                "{case}: every sample arrives once"
            );
            sink.planes
        })
        .map_err(|error| format!("{error:?}"));
    let counters = context.tile_decode_context.debug_counters;
    Outcome {
        planes,
        rows,
        reruns: counters.whole_window_reruns,
        live_scratches: counters.scratches_live_in_reruns,
    }
}

/// A tile whose pool bands fail decodes them again over whole windows to find
/// the error, without the pool threads' scratch.
#[test]
fn corrupt_multi_segment_blocks_decode_on_a_pool_as_on_one_thread() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (one, four) = (pool(1), pool(4));
    let (mut failures, mut reruns, mut live_scratches) = (0, 0, 0);
    for (label, bytes) in FIXTURES {
        let data = bytes
            .windows(2)
            .position(|pair| pair == [0xff, 0x93])
            .expect("start of data")
            + 2;
        for iteration in 0..16 {
            let mut mutant = Vec::new();
            mutant.extend_from_slice(bytes);
            for _ in 0..=next() % 3 {
                let span = u64::try_from(mutant.len() - data).expect("fixture length");
                let at = data + usize::try_from(next() % span).expect("offset in the fixture");
                mutant[at] ^= 1 << (next() % 8);
            }
            for strict in [false, true] {
                let case = format!("{label} iteration {iteration} strict {strict}");
                let expected = one.install(|| outcome(&mutant, strict, &case));
                let pooled = four.install(|| outcome(&mutant, strict, &case));
                // Whole sample vectors, compared without printing them.
                assert!(
                    pooled.planes == expected.planes,
                    "{case}: planes {:?}, on one thread {:?}",
                    pooled.planes.as_ref().err(),
                    expected.planes.as_ref().err()
                );
                assert!(
                    pooled.rows == expected.rows,
                    "{case}: rows {:?}, on one thread {:?}",
                    pooled.rows.as_ref().err(),
                    expected.rows.as_ref().err()
                );
                failures += usize::from(expected.rows.is_err());
                reruns += pooled.reruns;
                live_scratches += pooled.live_scratches;
            }
        }
    }
    assert!(
        failures > 20 && reruns > 0,
        "{failures} failures, {reruns} whole-window reruns"
    );
    assert_eq!(
        live_scratches, 0,
        "pool threads' scratches held while failed bands decoded again"
    );
}

/// A tile streaming its rows from pool bands holds the scratch of every
/// thread, its workers' and its readers', as charged before they start,
/// though its components' blocks may differ in size.
#[test]
fn streamed_pool_band_threads_hold_the_scratch_charged_for_them() {
    for threads in [4, 12] {
        pool(threads).install(|| {
            for (label, bytes) in FIXTURES {
                let image = Image::new(bytes, &DecodeSettings::default()).expect("parse fixture");
                let decoded = rows(&image, (0, 0, image.width(), image.height()));
                let (charged, held) = decoded.thread_scratch;
                assert!(
                    decoded.pool_components == decoded.samples.len() && held > 0 && charged == held,
                    "{label} on {threads} threads: scratch charged {charged}, held {held}"
                );
            }
        });
    }
}
