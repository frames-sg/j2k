// SPDX-License-Identifier: MIT OR Apache-2.0

//! Batch decode must finish inside Rayon and when all global workers are
//! blocked. The latter test needs an isolated process.

use std::num::NonZeroUsize;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::Arc;
#[cfg(feature = "parallel")]
use std::sync::Mutex;
use std::time::Duration;
#[cfg(feature = "parallel")]
use std::time::Instant;

use j2k::{
    decode_tiles_into, BatchDecodeOptions, CpuBatchDecoder, CpuBatchSamples, CpuDecodeParallelism,
    EncodedImage, J2kDecoder, PixelFormat, TileBatchOptions, TileDecodeJob,
};
#[cfg(feature = "parallel")]
use j2k::{decode_tiles_region_scaled_into, Downscale, Rect, TileRegionScaledDecodeJob};
use j2k_native::{encode_htj2k, EncodeOptions};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Runs `work` on a pool of `threads` threads, or on this thread when the
/// build has no `parallel` feature and so no pool.
#[cfg(feature = "parallel")]
fn on_pool<R: Send>(threads: usize, work: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool")
        .install(work)
}

#[cfg(not(feature = "parallel"))]
fn on_pool<R>(_threads: usize, work: impl FnOnce() -> R) -> R {
    work()
}

const SIDE: u32 = 48;
const STRIDE: usize = SIDE as usize * 3;
const TILE_BYTES: usize = STRIDE * SIDE as usize;

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, NonZeroUsize::get)
}

fn tiles(count: usize) -> Vec<Vec<u8>> {
    (0..count)
        .map(|tile| {
            let seed = u32::try_from(tile).expect("tile index");
            let pixels = (0..SIDE * SIDE * 3)
                .map(|index| {
                    u8::try_from((index * 7 + seed * 41 + index / 29) & 0xff).expect("masked")
                })
                .collect::<Vec<_>>();
            encode_htj2k(
                &pixels,
                SIDE,
                SIDE,
                3,
                8,
                false,
                &EncodeOptions {
                    reversible: true,
                    num_decomposition_levels: 2,
                    ..EncodeOptions::default()
                },
            )
            .expect("encode tile")
        })
        .collect()
}

#[cfg(feature = "parallel")]
const LARGE_SIDE: u32 = 384;
#[cfg(feature = "parallel")]
const LARGE_STRIDE: usize = LARGE_SIDE as usize * 3;

/// Large enough that a parallel decode splits its code blocks and wavelet
/// bands over several threads.
#[cfg(feature = "parallel")]
fn large_tile() -> Vec<u8> {
    let pixels = (0..LARGE_SIDE * LARGE_SIDE * 3)
        .map(|index| u8::try_from((index * 13 + index / 97) & 0xff).expect("masked"))
        .collect::<Vec<_>>();
    encode_htj2k(
        &pixels,
        LARGE_SIDE,
        LARGE_SIDE,
        3,
        8,
        false,
        &EncodeOptions {
            reversible: true,
            num_decomposition_levels: 3,
            ..EncodeOptions::default()
        },
    )
    .expect("encode large tile")
}

#[cfg(feature = "parallel")]
fn decode_large(tile: &[u8], count: usize) -> Vec<Vec<u8>> {
    let mut outputs = vec![vec![0_u8; LARGE_STRIDE * LARGE_SIDE as usize]; count];
    let mut jobs = outputs
        .iter_mut()
        .map(|out| TileDecodeJob {
            input: tile,
            out,
            stride: LARGE_STRIDE,
        })
        .collect::<Vec<_>>();
    decode_tiles_into(&mut jobs, PixelFormat::Rgb8, TileBatchOptions::default())
        .expect("large-tile batch");
    drop(jobs);
    outputs
}

#[cfg(feature = "parallel")]
fn decode_large_shapes(tile: &[u8]) -> [Vec<Vec<u8>>; 5] {
    let mut owned = CpuBatchDecoder::new(BatchDecodeOptions::default());
    [
        decode_large(tile, 1),
        decode_large(tile, 3),
        decode_regions(tile, 1),
        decode_regions(tile, 3),
        vec![owned_samples(&mut owned, &[tile.to_vec()])],
    ]
}

#[cfg(feature = "parallel")]
fn decode_regions(tile: &[u8], count: usize) -> Vec<Vec<u8>> {
    let roi = Rect {
        x: 40,
        y: 24,
        w: 300,
        h: 280,
    };
    let scale = Downscale::Half;
    let scaled = roi.scaled_covering(scale);
    let stride = scaled.w as usize * 3;
    let mut outputs = vec![vec![0_u8; stride * scaled.h as usize]; count];
    let mut jobs = outputs
        .iter_mut()
        .map(|out| TileRegionScaledDecodeJob {
            input: tile,
            out,
            stride,
            roi,
            scale,
        })
        .collect::<Vec<_>>();
    decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgb8, TileBatchOptions::default())
        .expect("region-scaled batch");
    drop(jobs);
    outputs
}

fn serial_reference(tile: &[u8]) -> Vec<u8> {
    let mut decoder = J2kDecoder::new(tile).expect("reference decoder");
    decoder.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
    let mut out = vec![0_u8; TILE_BYTES];
    decoder
        .decode_into(&mut out, STRIDE, PixelFormat::Rgb8)
        .expect("reference decode");
    out
}

fn decode_free(tiles: &[Vec<u8>], workers: Option<usize>) -> Vec<Vec<u8>> {
    let mut outputs = vec![vec![0_u8; TILE_BYTES]; tiles.len()];
    let mut jobs = tiles
        .iter()
        .zip(outputs.iter_mut())
        .map(|(input, out)| TileDecodeJob {
            input,
            out,
            stride: STRIDE,
        })
        .collect::<Vec<_>>();
    decode_tiles_into(
        &mut jobs,
        PixelFormat::Rgb8,
        TileBatchOptions::new(workers.and_then(NonZeroUsize::new)),
    )
    .expect("free batch");
    drop(jobs);
    outputs
}

fn decode_session(decoder: &mut CpuBatchDecoder, tiles: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut outputs = vec![vec![0_u8; TILE_BYTES]; tiles.len()];
    let mut jobs = tiles
        .iter()
        .zip(outputs.iter_mut())
        .map(|(input, out)| TileDecodeJob {
            input,
            out,
            stride: STRIDE,
        })
        .collect::<Vec<_>>();
    decoder
        .decode_tiles_into(&mut jobs, PixelFormat::Rgb8)
        .expect("session batch");
    drop(jobs);
    outputs
}

fn encoded(tiles: &[Vec<u8>]) -> Vec<EncodedImage> {
    tiles
        .iter()
        .map(|tile| EncodedImage::full(Arc::from(tile.as_slice())))
        .collect()
}

fn owned_samples(decoder: &mut CpuBatchDecoder, tiles: &[Vec<u8>]) -> Vec<u8> {
    let result = decoder.decode(encoded(tiles)).expect("owned batch");
    assert!(result.errors().is_empty(), "{:?}", result.errors());
    result
        .groups()
        .iter()
        .flat_map(|group| match group.samples() {
            CpuBatchSamples::U8(values) => values.clone(),
            other => panic!("expected 8-bit samples, got {other:?}"),
        })
        .collect()
}

fn within<T: Send + 'static>(what: &str, work: impl FnOnce() -> T + Send + 'static) -> T {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(work());
    });
    match receiver.recv_timeout(Duration::from_secs(120)) {
        Ok(value) => value,
        Err(RecvTimeoutError::Timeout) => panic!("{what} deadlocked"),
        Err(RecvTimeoutError::Disconnected) => panic!("{what} panicked"),
    }
}

#[cfg(feature = "parallel")]
fn private_pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("test pool")
}

#[test]
fn batches_inside_a_pool_larger_than_the_host_match_single_decodes() {
    let tiles = tiles(cores() + 3);
    let expected = tiles
        .iter()
        .map(|tile| serial_reference(tile))
        .collect::<Vec<_>>();
    let mut outside = CpuBatchDecoder::new(BatchDecodeOptions::default());
    let owned_expected = owned_samples(&mut outside, &tiles);
    let (free, session, owned) = within("batches in a large pool", move || {
        on_pool(cores() * 2 + 1, || {
            let mut decoder = CpuBatchDecoder::new(BatchDecodeOptions::default());
            (
                decode_free(&tiles, None),
                decode_session(&mut decoder, &tiles),
                owned_samples(&mut decoder, &tiles),
            )
        })
    });
    assert_eq!(free, expected);
    assert_eq!(session, expected);
    assert_eq!(owned, owned_expected);
}

#[test]
fn a_worker_count_far_above_the_jobs_decodes_them() {
    let tiles = tiles(2);
    let expected = tiles
        .iter()
        .map(|tile| serial_reference(tile))
        .collect::<Vec<_>>();
    let outputs = within("a batch asking for 10 000 workers", move || {
        decode_free(&tiles, Some(10_000))
    });
    assert_eq!(outputs, expected);
}

#[cfg(feature = "parallel")]
#[test]
fn batches_from_parallel_iterators_sharing_one_decoder_finish() {
    // Rayon workers that wait inside Rayon run other queued items; one that
    // held the decoder's lock and ran an item needing the same lock would
    // wait for itself. Batches from Rayon workers never wait that way.
    let tiles = Arc::new(tiles(6));
    let expected = tiles
        .iter()
        .map(|tile| serial_reference(tile))
        .collect::<Vec<_>>();
    let shared = Arc::new(CpuBatchDecoder::new(BatchDecodeOptions::default()));
    let locked = Arc::new(Mutex::new(CpuBatchDecoder::new(
        BatchDecodeOptions::default(),
    )));
    let pool = private_pool(4);
    let worker_tiles = Arc::clone(&tiles);
    let decoded = within("batches from par_iter", move || {
        pool.install(|| {
            (0..16)
                .into_par_iter()
                .map(|item| {
                    let prepared = shared.prepare(encoded(&worker_tiles)).expect("prepare");
                    assert!(prepared.errors().is_empty(), "{:?}", prepared.errors());
                    let mut decoder = locked.lock().expect("decoder lock");
                    if item % 2 == 0 {
                        decode_session(&mut decoder, &worker_tiles)
                    } else {
                        drop(decoder);
                        decode_free(&worker_tiles, None)
                    }
                })
                .collect::<Vec<_>>()
        })
    });
    for outputs in decoded {
        assert_eq!(outputs, expected);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn batches_finish_while_every_global_pool_thread_waits_for_them() {
    // Every global-pool thread waits for the producer's batches to finish,
    // as in a pipeline whose consumers run on the pool. Batches that needed
    // a free global thread would never finish.
    let tiles = tiles(cores() * 2 + 1);
    let expected = tiles
        .iter()
        .map(|tile| serial_reference(tile))
        .collect::<Vec<_>>();
    let large = large_tile();
    let large_expected = decode_large_shapes(&large);
    let done = Arc::new(AtomicBool::new(false));
    let waiting = Arc::new(AtomicUsize::new(0));
    let global_threads = rayon::current_num_threads();
    let blocked = {
        let done = Arc::clone(&done);
        let waiting = Arc::clone(&waiting);
        std::thread::spawn(move || {
            rayon::broadcast(|_| {
                waiting.fetch_add(1, Ordering::SeqCst);
                let deadline = Instant::now() + Duration::from_secs(150);
                while !done.load(Ordering::SeqCst) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
        })
    };
    while waiting.load(Ordering::SeqCst) < global_threads {
        std::thread::sleep(Duration::from_millis(1));
    }
    let producer_done = Arc::clone(&done);
    let (free, session, owned, large) = within("batches with a blocked global pool", move || {
        let mut decoder = CpuBatchDecoder::new(BatchDecodeOptions::default());
        let mut explicit = CpuBatchDecoder::new({
            let mut options = BatchDecodeOptions::default();
            options.workers = NonZeroUsize::new(3);
            options
        });
        let result = (
            decode_free(&tiles, None),
            decode_session(&mut decoder, &tiles),
            (
                owned_samples(&mut decoder, &tiles),
                owned_samples(&mut explicit, &tiles),
            ),
            decode_large_shapes(&large),
        );
        producer_done.store(true, Ordering::SeqCst);
        result
    });
    blocked.join().expect("blocked pool threads");
    assert_eq!(free, expected);
    assert_eq!(session, expected);
    assert_eq!(owned.0, owned.1);
    assert_eq!(large, large_expected);
}
