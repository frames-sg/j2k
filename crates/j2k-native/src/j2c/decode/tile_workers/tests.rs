// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;
use std::sync::Mutex;

use super::append_reserved;
use crate::j2c::decode::WorkspaceBytes;
use crate::{
    encode, CpuDecodeParallelism, DecodeError, DecodeSettings, DecoderContext, EncodeOptions, Image,
};

const AUTO: CpuDecodeParallelism = CpuDecodeParallelism::Auto;
const SERIAL: CpuDecodeParallelism = CpuDecodeParallelism::Serial;

#[test]
fn worker_results_only_append_into_preallocated_capacity() {
    let mut reserved = Vec::new();
    reserved.try_reserve_exact(2).expect("reserve destination");
    let reserved_capacity = reserved.capacity();
    let destination = Mutex::new(reserved);
    let mut worker = Vec::new();
    worker
        .try_reserve_exact(reserved_capacity)
        .expect("reserve worker results");
    worker.extend(0..reserved_capacity);
    append_reserved(&destination, &mut worker).expect("worker results");
    assert_eq!(worker, [] as [usize; 0]);
    let destination = destination.into_inner().expect("destination");
    assert_eq!(destination.len(), reserved_capacity);
    assert_eq!(destination.capacity(), reserved_capacity);

    let full = Mutex::new(destination);
    let mut extra = Vec::from([usize::MAX]);
    assert!(append_reserved(&full, &mut extra).is_none());
    assert_eq!(extra, [usize::MAX]);
}

/// A noisy 8-bit image of `components` planes in tiles of `tile`, with the
/// MCT when there are at least three.
fn encode_tiled(
    (width, height): (u32, u32),
    tile: (u32, u32),
    components: u16,
    ht: bool,
    reversible: bool,
) -> Vec<u8> {
    let options = EncodeOptions {
        reversible,
        use_ht_block_coding: ht,
        num_decomposition_levels: 3,
        tile_size: Some(tile),
        use_mct: components >= 3,
        ..EncodeOptions::default()
    };
    encode_noise((width, height), components, &options)
}

/// A noisy 8-bit image of `components` planes, encoded with `options`.
fn encode_noise((width, height): (u32, u32), components: u16, options: &EncodeOptions) -> Vec<u8> {
    let mut state = 0x9e37_79b9_u32;
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for component in 0..u32::from(components) {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                pixels.push((x * 3 + y * 5 + component * 41 + (state & 31)).to_le_bytes()[0]);
            }
        }
    }
    encode(&pixels, width, height, components, 8, false, options).expect("encode")
}

#[derive(Debug, PartialEq)]
struct Decoded {
    planes: Result<Vec<Vec<u32>>, DecodeError>,
    bitmap: Result<Vec<u8>, DecodeError>,
}

/// Decode twice with one context, the second time into reused planes, and
/// return the first result with the workspace peak of its plane decode.
fn decode(
    bytes: &[u8],
    settings: &DecodeSettings,
    reduction: u8,
    policy: CpuDecodeParallelism,
    threads: usize,
) -> (Decoded, WorkspaceBytes) {
    let image = match Image::new_with_reduction(bytes, settings, reduction) {
        Ok(image) => image,
        Err(error) => {
            let decoded = Decoded {
                planes: Err(error),
                bitmap: Err(error),
            };
            return (decoded, WorkspaceBytes::default());
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("test pool");
    pool.install(|| {
        let mut context = DecoderContext::default();
        context.set_cpu_decode_parallelism(policy);
        let first = decode_once(&image, &mut context);
        assert_eq!(
            decode_once(&image, &mut context).0,
            first.0,
            "reused context"
        );
        first
    })
}

fn decode_once<'a>(
    image: &Image<'a>,
    context: &mut DecoderContext<'a>,
) -> (Decoded, WorkspaceBytes) {
    let planes = image
        .decode_components_with_context(context)
        .map(|decoded| {
            let planes = decoded.planes().iter();
            planes
                .map(|plane| {
                    plane
                        .samples()
                        .iter()
                        .map(|sample| sample.to_bits())
                        .collect()
                })
                .collect()
        });
    let peak = context.tile_decode_context.debug_counters.workspace_peak;
    let bitmap = image.decode_with_context(context).map(|bitmap| bitmap.data);
    (Decoded { planes, bitmap }, peak.bytes())
}

#[test]
fn concurrent_tiles_match_the_serial_decode() {
    // (size, tile, components, HT, reversible, reductions)
    let fixtures = [
        // An even grid.
        ((256, 192), (64, 64), 3, true, true, 0),
        // Partial edge tiles.
        ((200, 150), (64, 48), 3, false, false, 0),
        // Odd sizes leave SIMD padding after the last plane row.
        ((331, 203), (64, 48), 3, true, false, 1),
        // Gray, so the store applies the level shift; tall tiles.
        ((180, 120), (48, 96), 1, true, false, 0),
        // A fourth plane, shifted after the MCT; wide tiles.
        ((160, 128), (80, 40), 4, false, true, 0),
        // Every reduction that leaves work for two workers.
        ((768, 448), (192, 160), 3, true, false, 2),
    ];
    let settings = DecodeSettings::default();
    for (size, tile, components, ht, reversible, reductions) in fixtures {
        let bytes = encode_tiled(size, tile, components, ht, reversible);
        for reduction in 0..=reductions {
            let (serial, _) = decode(&bytes, &settings, reduction, SERIAL, 2);
            assert!(serial.bitmap.is_ok());
            for threads in [2, 3] {
                let (auto, _) = decode(&bytes, &settings, reduction, AUTO, threads);
                let label = format!("{size:?} in {tile:?} reduced {reduction} on {threads}");
                assert_eq!(auto, serial, "{label}");
            }
        }
    }
}

#[test]
fn concurrent_tile_workspaces_add_up_in_the_peak() {
    let bytes = encode_tiled((256, 192), (64, 64), 3, true, true);
    let settings = DecodeSettings::default();
    let (_, serial) = decode(&bytes, &settings, 0, SERIAL, 3);
    let (_, auto) = decode(&bytes, &settings, 0, AUTO, 3);
    // Each worker that takes a tile adds its own tile's coefficients, so the
    // peak lies between one worker's and all three workers'. How many take a
    // tile depends on scheduling, so the bounds are what every run shows.
    assert_eq!(auto.channels, serial.channels);
    assert!(
        (serial.coefficients..=3 * serial.coefficients).contains(&auto.coefficients),
        "{auto:?} vs {serial:?}"
    );
}

#[test]
fn failing_tiles_report_the_serial_error() {
    let valid = encode_tiled((256, 192), (64, 64), 3, true, true);
    let tile_parts: Vec<usize> = valid
        .windows(4)
        .enumerate()
        .filter(|(_, window)| *window == [0xff, 0x90, 0x00, 0x0a])
        .map(|(offset, _)| offset)
        .collect();
    assert_eq!(tile_parts.len(), 12);
    // Break the last packet byte of the given tiles, or cut the codestream.
    let broken = |tiles: &[usize]| {
        let mut bytes = valid.clone();
        for &tile in tiles {
            bytes[tile_parts[tile + 1] - 1] = 0xff;
        }
        bytes
    };
    let cases = [
        broken(&[1]),
        broken(&[3, 9]),
        broken(&[10]),
        valid[..tile_parts[7] + 100].to_vec(),
    ];
    for (index, bytes) in cases.iter().enumerate() {
        for strict in [true, false] {
            let settings = DecodeSettings {
                strict,
                ..DecodeSettings::default()
            };
            let (serial, _) = decode(bytes, &settings, 0, SERIAL, 2);
            for threads in [2, 4] {
                let (auto, _) = decode(bytes, &settings, 0, AUTO, threads);
                assert_eq!(auto, serial, "case {index} strict {strict} on {threads}");
            }
        }
    }
}

/// Packs what a region decode hands it into tight RGB8 rows, as a sink of
/// three 8-bit components does, and offers those rows as its RGB8 region
/// when `offers` is set.
struct RegionRgb8 {
    width: usize,
    rgb: Vec<u8>,
    offers: bool,
}

impl crate::ComponentRowSink for RegionRgb8 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "samples are rounded and saturated to 8 bits, as the destination contract says"
    )]
    fn write_rows(&mut self, x: u32, y: u32, planes: &[crate::ComponentPlane<'_>]) {
        let (width, height) = planes[0].dimensions();
        for row in 0..height as usize {
            for column in 0..width as usize {
                let pixel = (y as usize + row) * self.width + x as usize + column;
                for (channel, plane) in planes.iter().enumerate() {
                    let sample = plane.samples()[row * width as usize + column];
                    self.rgb[pixel * 3 + channel] = sample.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    fn rgb8_region(&mut self, width: u32, height: u32) -> Option<&mut [u8]> {
        let len = (width as usize * 3).checked_mul(height as usize)?;
        self.offers.then(|| &mut self.rgb[..len])
    }
}

/// The workers a region decode's tiles decoded on, and whether they started
/// on workers and decoded again on the serial loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WorkerRun {
    workers: usize,
    fallbacks: usize,
}

/// The RGB8 rows of `roi` of `image`, and how its tiles ran on workers.
fn decode_region(
    image: &Image<'_>,
    roi: (u32, u32, u32, u32),
    policy: CpuDecodeParallelism,
    offers: bool,
    control: Option<crate::DecodeOperationControl>,
) -> (Result<Vec<u8>, DecodeError>, WorkerRun) {
    let mut context = DecoderContext::default();
    context.set_cpu_decode_parallelism(policy);
    let mut sink = RegionRgb8 {
        width: roi.2 as usize,
        rgb: alloc::vec![0; roi.2 as usize * roi.3 as usize * 3],
        offers,
    };
    let decoded = context.with_operation_control(control.unwrap_or_default(), |context| {
        image.decode_region_rows_for_integer_output_with_context(roi, context, &mut sink)
    });
    let counters = &context.tile_decode_context.debug_counters;
    let run = WorkerRun {
        workers: counters.region_tile_workers,
        fallbacks: counters.region_worker_fallbacks,
    };
    (decoded.map(|()| sink.rgb), run)
}

/// `decode`, with the worker of `tile`, once it has packed the tile's rows,
/// overwriting them and failing. Call it on the thread that decodes.
fn with_failing_worker_tile<T>(tile: usize, decode: impl FnOnce() -> T) -> T {
    super::FAILING_WORKER_TILE.with(|failing| failing.set(Some(tile)));
    let decoded = decode();
    super::FAILING_WORKER_TILE.with(|failing| failing.set(None));
    decoded
}

/// Pools of each of `threads`.
fn pools(threads: &[usize]) -> Vec<rayon::ThreadPool> {
    threads
        .iter()
        .map(|&threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("test pool")
        })
        .collect()
}

/// `roi` of `image` decoded on each of `pools` must write the serial loop's
/// bytes, and those of `full`, `width` pixels a row, without starting on
/// workers and decoding again. Returns the decodes whose tiles decoded on
/// workers.
fn assert_region_on_pools(
    image: &Image<'_>,
    full: &[u8],
    width: u32,
    roi: (u32, u32, u32, u32),
    pools: &[rayon::ThreadPool],
    label: &str,
) -> usize {
    let (serial, run) = decode_region(image, roi, SERIAL, true, None);
    assert_eq!(run.workers, 0, "{label}");
    let serial = serial.unwrap_or_else(|error| panic!("{label}: {error:?}"));
    assert_eq!(serial, crop(full, width, roi), "{label}");
    let mut on_workers = 0;
    for pool in pools {
        let (auto, run) = pool.install(|| decode_region(image, roi, AUTO, true, None));
        let threads = pool.current_num_threads();
        assert_eq!(auto.as_ref(), Ok(&serial), "{label} on {threads}");
        assert_eq!(run.fallbacks, 0, "{label} on {threads}");
        on_workers += usize::from(run.workers > 1);
    }
    on_workers
}

/// `roi` of an image decoded into RGB8 `full` of `width` pixels a row.
fn crop(full: &[u8], width: u32, (x, y, w, h): (u32, u32, u32, u32)) -> Vec<u8> {
    let mut cropped = Vec::new();
    for row in y..y + h {
        let start = (row * width + x) as usize * 3;
        cropped.extend_from_slice(&full[start..start + w as usize * 3]);
    }
    cropped
}

/// A region decode that meets several tiles decodes them on workers, each
/// packing its rows into its own lines of the sink's RGB8 region, and must
/// write the bytes the serial loop writes and the full decode holds there,
/// on pools of every size, at every reduction.
#[test]
fn region_tiles_on_workers_match_the_serial_loop_and_the_full_decode() {
    // (size, tile, HT, reversible, reductions)
    let fixtures = [
        ((256, 192), (64, 64), true, true, 2),
        ((200, 150), (64, 48), false, false, 1),
        ((331, 203), (64, 48), true, false, 2),
    ];
    let pools = pools(&[2, 4, 8, 16]);
    let settings = DecodeSettings::default();
    let mut on_workers = 0;
    for (size, tile, ht, reversible, reductions) in fixtures {
        let bytes = encode_tiled(size, tile, 3, ht, reversible);
        for reduction in 0..=reductions {
            let image = Image::new_with_reduction(&bytes, &settings, reduction).expect("image");
            let (width, height) = (image.width(), image.height());
            let full = image
                .decode_with_context(&mut DecoderContext::default())
                .expect("full decode")
                .data;
            let scale = |value: u32| value >> reduction;
            let regions = [
                // Two by two tiles, three by three tiles, and one tile.
                (scale(40), scale(30), scale(60), scale(50)),
                (scale(20), scale(10), scale(140), scale(110)),
                (scale(70), scale(52), scale(40), scale(30)),
                (0, 0, width, height),
            ];
            for roi in regions {
                let label = format!("{size:?} in {tile:?} reduced {reduction} at {roi:?}");
                on_workers += assert_region_on_pools(&image, &full, width, roi, &pools, &label);
            }
        }
    }
    assert!(on_workers > 20, "{on_workers} region decodes on workers");
}

/// A sink without an RGB8 region takes its rows through `write_rows`, from
/// the serial loop.
#[test]
fn region_tiles_without_an_rgb8_region_stream_from_the_serial_loop() {
    let bytes = encode_tiled((256, 192), (64, 64), 3, true, false);
    let image = Image::new(&bytes, &DecodeSettings::default()).expect("image");
    let roi = (20, 10, 140, 110);
    let (serial, _) = decode_region(&image, roi, SERIAL, true, None);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("test pool");
    let (auto, run) = pool.install(|| decode_region(&image, roi, AUTO, false, None));
    assert_eq!(run.workers, 0);
    assert_eq!(auto.expect("rows"), serial.expect("serial rows"));
}

/// A cancellable decode keeps to bounded serial work, so its tiles never
/// decode on workers; a cancelled one stops.
#[test]
fn cancellable_region_decodes_keep_their_tiles_serial() {
    use core::sync::atomic::AtomicBool;
    use std::sync::Arc;
    let bytes = encode_tiled((256, 192), (64, 64), 3, false, true);
    let image = Image::new(&bytes, &DecodeSettings::default()).expect("image");
    let roi = (20, 10, 140, 110);
    let (serial, _) = decode_region(&image, roi, SERIAL, true, None);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("test pool");
    let flag = Arc::new(AtomicBool::new(false));
    let control = || crate::DecodeOperationControl::new(None, Some(Arc::clone(&flag)));
    let (auto, run) = pool.install(|| decode_region(&image, roi, AUTO, true, Some(control())));
    assert_eq!(run.workers, 0);
    assert_eq!(auto.expect("rows"), serial.expect("serial rows"));
    flag.store(true, core::sync::atomic::Ordering::Relaxed);
    let (cancelled, _) = pool.install(|| decode_region(&image, roi, AUTO, true, Some(control())));
    assert!(
        matches!(
            cancelled,
            Err(DecodeError::Decoding(
                crate::error::DecodingError::Cancelled
            ))
        ),
        "{cancelled:?}"
    );
}

/// Under a working-memory limit, a region's tiles start on workers only when
/// each can decode its tiles within its share, so no decode the serial loop
/// can finish within the limit decodes on workers first and serially after,
/// one-row and one-column slices included, which hold far more per sample
/// than windows. Every limit decodes the serial loop's bytes, or fails for
/// want of memory.
#[test]
fn region_tiles_within_a_working_memory_limit_decode_the_same_bytes() {
    let pools = pools(&[3, 8]);
    let settings = DecodeSettings::default();
    let limits: Vec<usize> = core::iter::successors(Some(128 * 1024_usize), |limit| {
        Some(limit + limit / 4).filter(|&limit| limit <= 32 * 1024 * 1024)
    })
    .collect();
    let (mut on_workers, mut held_serial) = (0, 0);
    for ht in [true, false] {
        let options = EncodeOptions {
            reversible: ht,
            use_ht_block_coding: ht,
            num_decomposition_levels: 5,
            tile_size: Some((128, 128)),
            use_mct: true,
            ..EncodeOptions::default()
        };
        let bytes = encode_noise((384, 256), 3, &options);
        for reduction in [0, 2] {
            let image = Image::new_with_reduction(&bytes, &settings, reduction).expect("image");
            let (width, height) = (image.width(), image.height());
            let regions = [
                (width / 8, height / 8, width * 2 / 3, height * 2 / 3),
                (0, height / 3, width, 1),
                (width * 2 / 5, 0, 1, height),
                (0, 0, width, height),
            ];
            for roi in regions {
                let (serial, _) = decode_region(&image, roi, SERIAL, true, None);
                let serial = serial.expect("serial rows");
                for limit in &limits {
                    let control = || crate::DecodeOperationControl::new(Some(*limit), None);
                    let (limited, _) = decode_region(&image, roi, SERIAL, true, Some(control()));
                    for pool in &pools {
                        let (auto, run) = pool
                            .install(|| decode_region(&image, roi, AUTO, true, Some(control())));
                        let label = format!(
                            "HT {ht} reduced {reduction} at {roi:?} within {limit} on {}",
                            pool.current_num_threads()
                        );
                        if limited.is_ok() {
                            assert_eq!(run.fallbacks, 0, "{label}");
                        }
                        match auto {
                            Ok(rows) => assert_eq!(rows, serial, "{label}"),
                            Err(error) => assert!(
                                crate::j2c::decode::is_capacity_error(&error),
                                "{label}: {error:?}"
                            ),
                        }
                        on_workers += usize::from(run.workers > 1);
                        held_serial += usize::from(limited.is_ok() && run.workers == 0);
                    }
                }
            }
        }
    }
    assert!(on_workers > 50, "{on_workers} limited decodes on workers");
    assert!(
        held_serial > 50,
        "{held_serial} limited decodes held serial"
    );
}

/// A worker that fails after packing its tile's rows leaves them in the
/// region and stops the others at their next row; the serial loop then
/// decodes every tile again, overwriting what any worker packed.
#[test]
fn rows_failed_workers_packed_are_overwritten_by_the_serial_loop() {
    let bytes = encode_tiled((256, 192), (64, 64), 3, true, false);
    let image = Image::new(&bytes, &DecodeSettings::default()).expect("image");
    // Tiles 0 to 2 and 4 to 6.
    let roi = (20, 10, 140, 110);
    let (serial, _) = decode_region(&image, roi, SERIAL, true, None);
    let serial = serial.expect("serial rows");
    for pool in pools(&[2, 4, 8]) {
        let threads = pool.current_num_threads();
        let (healthy, run) = pool.install(|| decode_region(&image, roi, AUTO, true, None));
        assert_eq!(healthy.as_ref(), Ok(&serial), "on {threads}");
        assert!(run.workers > 1, "{run:?} on {threads}");
        for tile in [0, 5, 6] {
            let (rows, run) = pool.install(|| {
                with_failing_worker_tile(tile, || decode_region(&image, roi, AUTO, true, None))
            });
            let label = format!("tile {tile} failing on {threads}");
            assert_eq!(
                run,
                WorkerRun {
                    workers: 0,
                    fallbacks: 1
                },
                "{label}"
            );
            assert_eq!(rows.as_ref(), Ok(&serial), "{label}");
        }
    }
}

/// `bytes`, a codestream of whole tiles with one precinct a resolution and
/// no markers in its tile-part headers, cut to `size`, with every tile
/// `cut` names holding `packets` empty packets in place of its own. Such a
/// codestream's edge tiles can be narrower than its decomposition is deep,
/// as other encoders write them; this crate's encoder caps the depth by its
/// smallest tile.
fn cut_to_empty_tiles(
    bytes: &[u8],
    (width, height): (u32, u32),
    cut: impl Fn(u16) -> bool,
    packets: u32,
) -> Vec<u8> {
    let be16 = |at: usize| u16::from_be_bytes([bytes[at], bytes[at + 1]]);
    let be32 = |at: usize| u32::from_be_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
    // The main header's marker segments, from SOC to the first SOT.
    let mut at = 2;
    while be16(at) != 0xff90 {
        at += 2 + usize::from(be16(at + 2));
    }
    let mut cut_bytes = bytes[..at].to_vec();
    let siz = cut_bytes
        .windows(2)
        .position(|marker| marker == [0xff, 0x51])
        .expect("SIZ");
    cut_bytes[siz + 6..siz + 10].copy_from_slice(&width.to_be_bytes());
    cut_bytes[siz + 10..siz + 14].copy_from_slice(&height.to_be_bytes());
    while be16(at) == 0xff90 {
        let length = be32(at + 6) as usize;
        assert_eq!(be16(at + 12), 0xff93, "SOD after a bare SOT");
        if cut(be16(at + 4)) {
            cut_bytes.extend_from_slice(&bytes[at..at + 6]);
            cut_bytes.extend_from_slice(&(14 + packets).to_be_bytes());
            cut_bytes.extend_from_slice(&bytes[at + 10..at + 14]);
            cut_bytes.extend(core::iter::repeat_n(0, packets as usize));
        } else {
            cut_bytes.extend_from_slice(&bytes[at..at + length]);
        }
        at += length;
    }
    assert_eq!(&bytes[at..], [0xff, 0xd9], "EOC");
    cut_bytes.extend_from_slice(&bytes[at..]);
    cut_bytes
}

/// Edge tiles a few samples wide reconstruct no samples at deeper
/// reductions, and regions meet tiles at their edges only, where the tile
/// the reference grid places beside a region holds none of its samples; on
/// workers, such regions decode to the serial loop's bytes.
#[test]
fn regions_at_collapsed_and_touching_tiles_match_the_serial_loop() {
    let options = EncodeOptions {
        reversible: false,
        use_ht_block_coding: true,
        num_decomposition_levels: 3,
        tile_size: Some((61, 45)),
        use_mct: true,
        ..EncodeOptions::default()
    };
    // Six by six tiles, cut to a last column 3 samples wide at x = 305 and
    // a last row 2 samples high at y = 225, which no sample at 1/4 or 1/8
    // resolution starts in; each of their packets, a layer of each of four
    // resolutions of three components, is empty.
    let whole = encode_noise((366, 270), 3, &options);
    let bytes = cut_to_empty_tiles(
        &whole,
        (308, 227),
        |tile| tile % 6 == 5 || tile / 6 == 5,
        12,
    );
    let pools = pools(&[2, 4, 8]);
    let settings = DecodeSettings::default();
    let mut on_workers = 0;
    for reduction in 0..=3_u8 {
        let image = Image::new_with_reduction(&bytes, &settings, reduction).expect("image");
        let (width, height) = (image.width(), image.height());
        let full = image
            .decode_with_context(&mut DecoderContext::default())
            .expect("full decode")
            .data;
        // The first sample of the third tile column and of the second tile
        // row, neither on a multiple of the reduction's scale.
        let x = (61 * 2_u32).div_ceil(1 << reduction);
        let y = 45_u32.div_ceil(1 << reduction);
        let regions = [
            (0, 0, width, height),
            // The last column and row, and the corner.
            (width - 1, 0, 1, height),
            (0, height - 1, width, 1),
            (width - 2, height - 2, 2, 2),
            // One column either side of a tile edge, and one row.
            (x - 1, 0, 2, height),
            (0, y - 1, width, 2),
            // Ending at a tile edge, and starting at one.
            (0, 0, x, y),
            (x, y, width - x, height - y),
        ];
        for roi in regions {
            let label = format!("reduced {reduction} at {roi:?}");
            on_workers += assert_region_on_pools(&image, &full, width, roi, &pools, &label);
        }
    }
    assert!(on_workers > 40, "{on_workers} region decodes on workers");
}

/// Three components coded without the MCT pack into RGB8 on workers as
/// they do on the serial loop.
#[test]
fn region_tiles_without_the_mct_match_the_serial_loop() {
    let pools = pools(&[2, 4]);
    let settings = DecodeSettings::default();
    for (ht, reversible) in [(true, true), (false, false), (true, false)] {
        let options = EncodeOptions {
            reversible,
            use_ht_block_coding: ht,
            num_decomposition_levels: 3,
            tile_size: Some((64, 48)),
            use_mct: false,
            ..EncodeOptions::default()
        };
        let bytes = encode_noise((200, 150), 3, &options);
        for reduction in [0, 2] {
            let image = Image::new_with_reduction(&bytes, &settings, reduction).expect("image");
            let (width, height) = (image.width(), image.height());
            let full = image
                .decode_with_context(&mut DecoderContext::default())
                .expect("full decode")
                .data;
            let scale = |value: u32| value >> reduction;
            for roi in [
                (scale(20), scale(10), scale(140), scale(110)),
                (0, 0, width, height),
            ] {
                let label =
                    format!("HT {ht} reversible {reversible} reduced {reduction} at {roi:?}");
                let on_workers = assert_region_on_pools(&image, &full, width, roi, &pools, &label);
                // At full resolution, nine tiles and more stream their rows.
                if reduction == 0 {
                    assert_eq!(on_workers, pools.len(), "{label}");
                }
            }
        }
    }
}

/// A region whose tiles fail on workers reports the error the serial loop
/// meets first, from the first failing tile in raster order.
#[test]
fn failing_region_tiles_report_the_serial_error() {
    let valid = encode_tiled((256, 192), (64, 64), 3, true, true);
    let tile_parts: Vec<usize> = valid
        .windows(4)
        .enumerate()
        .filter(|(_, window)| *window == [0xff, 0x90, 0x00, 0x0a])
        .map(|(offset, _)| offset)
        .collect();
    assert_eq!(tile_parts.len(), 12);
    let broken = |tiles: &[usize]| {
        let mut bytes = valid.clone();
        for &tile in tiles {
            bytes[tile_parts[tile + 1] - 1] = 0xff;
        }
        bytes
    };
    let cases = [
        broken(&[5]),
        broken(&[6, 9]),
        broken(&[10]),
        valid[..tile_parts[7] + 100].to_vec(),
    ];
    let pools = pools(&[2, 4, 8]);
    let mut failed = 0;
    for (index, bytes) in cases.iter().enumerate() {
        let Ok(image) = Image::new(bytes, &DecodeSettings::default()) else {
            continue;
        };
        for roi in [(20, 10, 140, 110), (0, 0, 256, 192), (70, 70, 120, 100)] {
            let (serial, _) = decode_region(&image, roi, SERIAL, true, None);
            failed += usize::from(serial.is_err());
            for pool in &pools {
                let (auto, _) = pool.install(|| decode_region(&image, roi, AUTO, true, None));
                let threads = pool.current_num_threads();
                assert_eq!(
                    auto.as_ref().err(),
                    serial.as_ref().err(),
                    "case {index} at {roi:?} on {threads}"
                );
                if serial.is_ok() {
                    assert_eq!(auto, serial, "case {index} at {roi:?} on {threads}");
                }
            }
        }
    }
    assert!(failed > 3, "{failed} regions failed");
}
