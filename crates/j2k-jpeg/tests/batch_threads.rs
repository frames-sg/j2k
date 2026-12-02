// SPDX-License-Identifier: MIT OR Apache-2.0

//! JPEG batch sessions called from inside Rayon, or while every thread of
//! the global Rayon pool waits for them, finish instead of deadlocking. Each
//! scenario runs under a timeout, so a deadlock fails the test instead of
//! hanging it. This file is its own test process because one test blocks
//! every thread of the global pool.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use j2k_jpeg::{
    encode_jpeg_baseline, Decoder, JpegBatchSession, JpegEncodeOptions, JpegSamples,
    JpegSubsampling, PixelFormat, TileBatchOptions, TileDecodeJob,
};
use rayon::prelude::*;

const SIDE: u32 = 48;
const STRIDE: usize = SIDE as usize * 3;

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, NonZeroUsize::get)
}

/// Distinct 48x48 RGB baseline JPEGs.
fn tiles(count: usize) -> Vec<Vec<u8>> {
    (0..count)
        .map(|tile| {
            let seed = u32::try_from(tile).expect("tile index");
            let pixels = (0..SIDE * SIDE * 3)
                .map(|index| {
                    u8::try_from((index * 7 + seed * 41 + index / 29) & 0xff).expect("masked")
                })
                .collect::<Vec<_>>();
            encode_jpeg_baseline(
                JpegSamples::Rgb8 {
                    data: &pixels,
                    width: SIDE,
                    height: SIDE,
                },
                JpegEncodeOptions {
                    subsampling: JpegSubsampling::Ybr420,
                    ..JpegEncodeOptions::default()
                },
            )
            .expect("encode tile")
            .data
        })
        .collect()
}

fn reference(tile: &[u8]) -> Vec<u8> {
    let decoder = Decoder::new(tile).expect("reference decoder");
    let mut out = vec![0_u8; STRIDE * SIDE as usize];
    decoder
        .decode_into(&mut out, STRIDE, PixelFormat::Rgb8)
        .expect("reference decode");
    out
}

fn decode(session: &mut JpegBatchSession, tiles: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut outputs = vec![vec![0_u8; STRIDE * SIDE as usize]; tiles.len()];
    let mut jobs = tiles
        .iter()
        .zip(outputs.iter_mut())
        .map(|(input, out)| TileDecodeJob {
            input,
            out,
            stride: STRIDE,
        })
        .collect::<Vec<_>>();
    session
        .decode_tiles_into(&mut jobs, PixelFormat::Rgb8)
        .expect("session batch");
    drop(jobs);
    outputs
}

fn session(workers: Option<usize>) -> JpegBatchSession {
    JpegBatchSession::new(TileBatchOptions {
        workers: workers.and_then(NonZeroUsize::new),
    })
}

/// Run `work` on its own thread and fail if it takes longer than two
/// minutes, so a deadlock fails the test instead of hanging it.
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

fn private_pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("test pool")
}

#[test]
fn sessions_inside_a_pool_larger_than_the_host_match_single_decodes() {
    let tiles = tiles(cores() + 3);
    let expected = tiles.iter().map(|tile| reference(tile)).collect::<Vec<_>>();
    let pool = private_pool(cores() * 2 + 1);
    let outputs = within("a session in a large pool", move || {
        pool.install(|| decode(&mut session(None), &tiles))
    });
    assert_eq!(outputs, expected);
}

#[test]
fn a_worker_count_far_above_the_jobs_decodes_them() {
    let tiles = tiles(2);
    let expected = tiles.iter().map(|tile| reference(tile)).collect::<Vec<_>>();
    let outputs = within("a session asking for 10 000 workers", move || {
        let mut session = session(Some(10_000));
        let outputs = decode(&mut session, &tiles);
        assert_eq!(session.worker_count(), 2);
        outputs
    });
    assert_eq!(outputs, expected);
}

#[test]
fn sessions_behind_a_lock_from_parallel_iterators_finish() {
    // A Rayon worker holding the session's lock while it waited inside
    // Rayon could run another item that needs the same lock.
    let tiles = Arc::new(tiles(6));
    let expected = tiles.iter().map(|tile| reference(tile)).collect::<Vec<_>>();
    let shared = Arc::new(Mutex::new(session(None)));
    let explicit = Arc::new(Mutex::new(session(Some(3))));
    let pool = private_pool(4);
    let worker_tiles = Arc::clone(&tiles);
    let decoded = within("sessions from par_iter", move || {
        pool.install(|| {
            (0..16)
                .into_par_iter()
                .map(|item| {
                    let session = if item % 2 == 0 { &shared } else { &explicit };
                    decode(&mut session.lock().expect("session lock"), &worker_tiles)
                })
                .collect::<Vec<_>>()
        })
    });
    for outputs in decoded {
        assert_eq!(outputs, expected);
    }
}

#[test]
fn sessions_finish_while_every_global_pool_thread_waits_for_them() {
    let tiles = tiles(cores() * 2 + 1);
    let expected = tiles.iter().map(|tile| reference(tile)).collect::<Vec<_>>();
    let done = Arc::new(AtomicBool::new(false));
    let waiting = Arc::new(AtomicUsize::new(0));
    let global_threads = rayon::current_num_threads();
    let blocked = {
        let done = Arc::clone(&done);
        let waiting = Arc::clone(&waiting);
        std::thread::spawn(move || {
            rayon::broadcast(|_| {
                waiting.fetch_add(1, Ordering::SeqCst);
                // Each thread waits for the producer, but never forever.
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
    let (automatic, explicit) = within("sessions with a blocked global pool", move || {
        let result = (
            decode(&mut session(None), &tiles),
            decode(&mut session(Some(3)), &tiles),
        );
        producer_done.store(true, Ordering::SeqCst);
        result
    });
    blocked.join().expect("blocked pool threads");
    assert_eq!(automatic, expected);
    assert_eq!(explicit, expected);
}
