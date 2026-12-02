// SPDX-License-Identifier: MIT OR Apache-2.0

//! A child forked from a codec-idle parent after a completed batch runs a
//! batch of its own. The retained parent pools have no threads in the child,
//! so the child builds its own. Forking while codec work is active is
//! unsupported. This is the only test in its integration-test binary.

#![cfg(unix)]

use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use j2k_jpeg::{
    encode_jpeg_baseline, Decoder, JpegBatchSession, JpegEncodeOptions, JpegSamples,
    JpegSubsampling, PixelFormat, TileBatchOptions, TileDecodeJob,
};

const SIDE: u32 = 48;
const STRIDE: usize = SIDE as usize * 3;

fn tiles(count: u32) -> Vec<Vec<u8>> {
    (0..count)
        .map(|seed| {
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
    let mut out = vec![0_u8; STRIDE * SIDE as usize];
    Decoder::new(tile)
        .expect("reference decoder")
        .decode_into(&mut out, STRIDE, PixelFormat::Rgb8)
        .expect("reference decode");
    out
}

/// A batch of `tiles` on four workers, which runs on a batch pool.
fn decode(tiles: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut session = JpegBatchSession::new(TileBatchOptions {
        workers: NonZeroUsize::new(4),
    });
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

#[test]
fn a_child_forked_from_an_idle_parent_runs_batches_on_pools_of_its_own() {
    let tiles = tiles(8);
    let expected = tiles.iter().map(|tile| reference(tile)).collect::<Vec<_>>();
    // The parent builds a batch pool and keeps it, idle, for later batches.
    assert_eq!(decode(&tiles), expected);

    // SAFETY: no codec operation is active in the parent. The child runs only
    // the supported idle-parent batch case before `_exit`; it never returns
    // into the test harness or runs the parent's destructors.
    let child = unsafe { libc::fork() };
    assert!(child >= 0, "fork failed");
    if child == 0 {
        let matched = std::panic::catch_unwind(|| decode(&tiles) == expected).unwrap_or(false);
        // SAFETY: ends the forked child at once with its result.
        unsafe { libc::_exit(i32::from(!matched)) };
    }

    let deadline = Instant::now() + Duration::from_secs(60);
    let mut status = 0;
    loop {
        // SAFETY: polls the child forked above; `status` is a valid out
        // pointer for the call.
        let done = unsafe { libc::waitpid(child, &raw mut status, libc::WNOHANG) };
        if done == child {
            break;
        }
        assert_eq!(done, 0, "waitpid failed");
        if Instant::now() > deadline {
            // SAFETY: kills and reaps the child forked above, which hangs.
            unsafe {
                libc::kill(child, libc::SIGKILL);
                libc::waitpid(child, &raw mut status, 0);
            }
            panic!("the forked child's batch never finished");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "the forked child's batch failed (status {status})"
    );
}
