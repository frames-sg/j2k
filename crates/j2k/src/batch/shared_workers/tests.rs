// SPDX-License-Identifier: MIT OR Apache-2.0

use core::num::NonZeroUsize;

use j2k_core::PixelFormat;

use j2k_core::BatchInfrastructureError;

use super::{retained_workspace_bytes, sets_workspace_bytes, SharedWorkers};
use crate::batch::{TileBatchError, TileBatchOptions, TileDecodeJob};
use crate::J2kDecoder;

const SIDE: u32 = 32;
const TILE_BYTES: usize = (SIDE * SIDE * 3) as usize;

/// Distinct 32x32 RGB HTJ2K tiles with two decomposition levels.
fn rgb8_tiles(count: u8) -> Vec<Vec<u8>> {
    (0..count)
        .map(|tile| {
            let pixels = (0..SIDE * SIDE * 3)
                .map(|index| {
                    u8::try_from((index * 7 + u32::from(tile) * 29) & 0xff).expect("masked")
                })
                .collect::<Vec<_>>();
            j2k_native::encode_htj2k(
                &pixels,
                SIDE,
                SIDE,
                3,
                8,
                false,
                &j2k_native::EncodeOptions {
                    reversible: true,
                    num_decomposition_levels: 2,
                    ..j2k_native::EncodeOptions::default()
                },
            )
            .expect("encode RGB8 HTJ2K tile")
        })
        .collect()
}

fn single_tile_reference(inputs: &[Vec<u8>]) -> Vec<Vec<u8>> {
    inputs
        .iter()
        .map(|input| {
            let mut out = core::iter::repeat_n(0_u8, TILE_BYTES).collect::<Vec<_>>();
            J2kDecoder::new(input)
                .expect("reference decoder")
                .decode_into(&mut out, (SIDE * 3) as usize, PixelFormat::Rgb8)
                .expect("reference decode");
            out
        })
        .collect()
}

fn decode_shared(
    shared: &SharedWorkers,
    inputs: &[Vec<u8>],
    workers: usize,
    retention_cap_bytes: usize,
) -> Vec<Vec<u8>> {
    let mut outputs = inputs
        .iter()
        .map(|_| core::iter::repeat_n(0_u8, TILE_BYTES).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut jobs = inputs
        .iter()
        .zip(outputs.iter_mut())
        .map(|(input, out)| TileDecodeJob {
            input,
            out,
            stride: (SIDE * 3) as usize,
        })
        .collect::<Vec<_>>();
    let outcomes = shared
        .decode(
            &mut jobs,
            PixelFormat::Rgb8,
            TileBatchOptions {
                workers: NonZeroUsize::new(workers),
            },
            retention_cap_bytes,
        )
        .expect("shared-worker decode");
    assert_eq!(outcomes.len(), inputs.len());
    outputs
}

/// Sum of a per-worker counter across every idle worker set.
fn worker_total(
    shared: &SharedWorkers,
    counter: fn(j2k_native::DecoderWorkspaceStats) -> u64,
) -> u64 {
    shared
        .lock_idle()
        .iter()
        .flatten()
        .map(|worker| counter(worker.native_workspace_stats()))
        .sum()
}

fn idle_workers(shared: &SharedWorkers) -> Vec<usize> {
    shared.lock_idle().iter().map(Vec::len).collect()
}

#[test]
fn shared_workers_keep_their_workspaces_across_calls() {
    let shared = SharedWorkers::new();
    let inputs = rgb8_tiles(4);
    let expected = single_tile_reference(&inputs);

    for call in 0..2 {
        assert_eq!(
            decode_shared(&shared, &inputs, 2, usize::MAX),
            expected,
            "call {call}"
        );
    }

    assert_eq!(idle_workers(&shared), [2]);
    assert_eq!(
        worker_total(&shared, j2k_native::DecoderWorkspaceStats::decode_calls),
        8
    );
    // Every decode after a worker's first reuses that worker's component
    // owners; which worker takes which tile is up to the scheduler.
    assert!(
        worker_total(
            &shared,
            j2k_native::DecoderWorkspaceStats::component_owner_reuses
        ) >= 6
    );
    let retained = sets_workspace_bytes(&shared.lock_idle());
    assert!(retained > 0);
    assert_eq!(shared.retained_bytes(), retained);
}

#[test]
fn concurrent_calls_use_separate_sets_and_keep_both() {
    let shared = SharedWorkers::new();
    let inputs = rgb8_tiles(4);
    let expected = single_tile_reference(&inputs);
    decode_shared(&shared, &inputs, 2, usize::MAX);
    // A call in flight holds the only idle set; another call neither waits
    // for it nor shares it.
    let (held, generation) = shared.take_set();
    assert_eq!(held.len(), 2);
    assert_eq!(shared.retained_bytes(), 0, "only idle sets count");

    assert_eq!(decode_shared(&shared, &inputs, 2, usize::MAX), expected);
    assert_eq!(idle_workers(&shared), [2]);
    shared.keep_set(held, generation, usize::MAX);
    assert_eq!(idle_workers(&shared), [2, 2]);
    assert_eq!(
        worker_total(&shared, j2k_native::DecoderWorkspaceStats::decode_calls),
        8
    );
}

#[test]
fn shared_workers_over_the_retention_cap_are_released() {
    let shared = SharedWorkers::new();
    let inputs = rgb8_tiles(4);
    let expected = single_tile_reference(&inputs);

    assert_eq!(decode_shared(&shared, &inputs, 2, 0), expected);
    assert_eq!(shared.retained_bytes(), 0);
    assert_eq!(sets_workspace_bytes(&shared.lock_idle()), 0);
}

#[test]
fn over_the_cap_only_the_largest_workers_are_released() {
    let shared = SharedWorkers::new();
    let small = rgb8_tiles(4);
    decode_shared(&shared, &small, 2, usize::MAX);
    let (small_set, generation) = shared.take_set();
    let small_bytes = retained_workspace_bytes(&small_set);
    // A larger tile leaves one worker of another set holding more.
    let pixels = (0..96_u32 * 96 * 3)
        .map(|index| u8::try_from((index * 13) & 0xff).expect("masked"))
        .collect::<Vec<_>>();
    let large = j2k_native::encode_htj2k(
        &pixels,
        96,
        96,
        3,
        8,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode large tile");
    let mut out = vec![0_u8; pixels.len()];
    let mut jobs = [TileDecodeJob {
        input: &large,
        out: &mut out,
        stride: 96 * 3,
    }];
    shared
        .decode(
            &mut jobs,
            PixelFormat::Rgb8,
            TileBatchOptions {
                workers: NonZeroUsize::new(1),
            },
            usize::MAX,
        )
        .expect("large tile");
    let large_bytes = sets_workspace_bytes(&shared.lock_idle());
    assert!(
        large_bytes > small_bytes / 2,
        "{large_bytes} vs {small_bytes}"
    );

    // Returning the small set over a cap that fits only it releases the
    // large worker and keeps both small ones.
    shared.keep_set(small_set, generation, small_bytes);
    assert_eq!(idle_workers(&shared), [2]);
    assert_eq!(shared.retained_bytes(), small_bytes);
}

#[test]
fn a_panicking_batch_drops_its_set() {
    let shared = SharedWorkers::new();
    let inputs = rgb8_tiles(4);
    decode_shared(&shared, &inputs, 2, usize::MAX);
    let mut jobs = [0_u8, 1, 2, 3];
    let error = shared
        .decode_with(
            &mut jobs,
            TileBatchOptions {
                workers: NonZeroUsize::new(2),
            },
            usize::MAX,
            |_, chunk, _| {
                assert!(!chunk.contains(&2), "job 2 panics");
                Ok(())
            },
        )
        .expect_err("panicking batch");
    assert!(matches!(
        error,
        TileBatchError::Infrastructure(BatchInfrastructureError::WorkerPanicked { .. })
    ));
    assert_eq!(idle_workers(&shared), Vec::<usize>::new());

    let expected = single_tile_reference(&inputs);
    assert_eq!(decode_shared(&shared, &inputs, 2, usize::MAX), expected);
    assert_eq!(
        worker_total(&shared, j2k_native::DecoderWorkspaceStats::decode_calls),
        4,
        "the panicked set was replaced"
    );
}

#[test]
fn a_panic_after_another_failure_still_drops_the_set() {
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    let shared = SharedWorkers::new();
    let inputs = rgb8_tiles(4);
    decode_shared(&shared, &inputs, 2, usize::MAX);
    assert_eq!(idle_workers(&shared), [2]);
    // Job 2 fails once job 5, claimed after it, has panicked.
    let panicking = AtomicBool::new(false);
    let mut jobs = (0_u8..8).collect::<Vec<_>>();
    let error = shared
        .decode_with(
            &mut jobs,
            TileBatchOptions {
                workers: NonZeroUsize::new(2),
            },
            usize::MAX,
            |_, chunk, _| {
                for job in chunk.iter() {
                    if *job == 2 {
                        let deadline = Instant::now() + Duration::from_secs(20);
                        while !panicking.load(Ordering::SeqCst) {
                            assert!(Instant::now() < deadline, "job 5 never ran");
                            std::thread::yield_now();
                        }
                        return Err(BatchInfrastructureError::MissingResult { index: 2 });
                    }
                    if *job == 5 {
                        panicking.store(true, Ordering::SeqCst);
                        panic!("job 5 panics");
                    }
                }
                Ok(())
            },
        )
        .expect_err("failing batch");
    assert!(
        matches!(
            error,
            TileBatchError::Infrastructure(BatchInfrastructureError::WorkerPanicked { .. })
        ),
        "{error:?}"
    );
    assert_eq!(idle_workers(&shared), Vec::<usize>::new());
}

#[test]
fn monitoring_and_release_do_not_wait_for_a_running_batch() {
    let shared = SharedWorkers::new();
    let inputs = rgb8_tiles(4);
    let expected = single_tile_reference(&inputs);
    decode_shared(&shared, &inputs, 2, usize::MAX);
    let retained = shared.retained_bytes();
    assert!(retained > 0);

    // A batch holds the set: reading and releasing return at once, and the
    // set is dropped when the batch ends instead of being kept.
    let mut outputs = inputs
        .iter()
        .map(|_| core::iter::repeat_n(0_u8, TILE_BYTES).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut jobs = inputs
        .iter()
        .zip(outputs.iter_mut())
        .map(|(input, out)| TileDecodeJob {
            input,
            out,
            stride: (SIDE * 3) as usize,
        })
        .collect::<Vec<_>>();
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(2),
    };
    shared
        .with_set(jobs.len(), options, usize::MAX, |workers| {
            // The running batch holds the only set; no idle bytes remain.
            assert_eq!(shared.retained_bytes(), 0);
            shared.release();
            assert_eq!(shared.retained_bytes(), 0);
            crate::batch::scheduler::decode_retained_tiles(
                workers,
                &mut jobs,
                PixelFormat::Rgb8,
                options,
                crate::DecodeSettings::default(),
            )
        })
        .expect("batch during release");
    drop(jobs);
    assert_eq!(outputs, expected);
    assert_eq!(idle_workers(&shared), Vec::<usize>::new());

    assert_eq!(decode_shared(&shared, &inputs, 2, usize::MAX), expected);
    assert_eq!(
        worker_total(&shared, j2k_native::DecoderWorkspaceStats::decode_calls),
        4,
        "the workers retained before the release were dropped"
    );
}

#[test]
fn release_frees_idle_workers_immediately() {
    let shared = SharedWorkers::new();
    decode_shared(&shared, &rgb8_tiles(4), 2, usize::MAX);
    assert!(shared.retained_bytes() > 0);

    shared.release();

    assert_eq!(shared.retained_bytes(), 0);
    assert_eq!(idle_workers(&shared), Vec::<usize>::new());
}
