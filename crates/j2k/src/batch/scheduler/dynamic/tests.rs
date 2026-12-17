// SPDX-License-Identifier: MIT OR Apache-2.0

use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use j2k_core::BatchInfrastructureError;

use super::{
    run_dynamic, run_dynamic_with_recovery, BatchPools, BatchThreads, SharedPool, WorkerThreads,
    MAX_BATCH_POOLS,
};
use crate::CpuDecodeParallelism;

/// A private pool, so tests never share threads with each other.
fn private_pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("test pool")
}

/// Every way workers run, with `workers` workers: spawned threads, a pool
/// with a thread per worker, one with fewer threads than workers, and the
/// codec's own batch pools.
fn thread_choices(workers: usize) -> Vec<(&'static str, BatchThreads)> {
    vec![
        (
            "spawned",
            BatchThreads::spawned(CpuDecodeParallelism::Serial),
        ),
        ("pool", BatchThreads::on_pool(private_pool(workers))),
        ("small pool", BatchThreads::on_pool(private_pool(2))),
        (
            "batch pool",
            BatchThreads::for_batch(workers, CpuDecodeParallelism::Serial),
        ),
    ]
}

/// A job's simulated cost: uneven, so static chunks would finish unevenly.
fn spin(job: usize) {
    let micros = [5_u64, 400, 20, 1_500, 60][job % 5];
    let until = Instant::now() + Duration::from_micros(micros);
    while Instant::now() < until {
        core::hint::spin_loop();
    }
}

#[test]
fn heterogeneous_jobs_land_in_their_own_slots_for_every_shape() {
    for workers in [1_usize, 2, 3, 7, 18] {
        for job_count in [
            1,
            workers.saturating_sub(1).max(1),
            workers,
            workers + 1,
            24,
        ] {
            for (label, threads) in thread_choices(workers) {
                let mut jobs = (0..job_count).collect::<Vec<_>>();
                let mut results = vec![None; job_count];
                let mut states = vec![0_usize; workers];
                run_dynamic(
                    &mut states,
                    &threads,
                    &mut jobs,
                    &mut results,
                    |decoded: &mut usize, claim| {
                        for (offset, (job, slot)) in
                            claim.jobs.iter().zip(claim.results.iter_mut()).enumerate()
                        {
                            assert_eq!(*job, claim.start + offset);
                            spin(*job);
                            *slot = Some(*job * 3);
                        }
                        *decoded += claim.jobs.len();
                        Ok(())
                    },
                )
                .expect("dynamic batch");
                let expected = (0..job_count).map(|job| Some(job * 3)).collect::<Vec<_>>();
                assert_eq!(
                    results, expected,
                    "{workers} workers, {job_count} jobs, {label}"
                );
                assert_eq!(states.iter().sum::<usize>(), job_count);
            }
        }
    }
}

#[test]
fn the_smallest_failing_index_is_reported_on_every_run() {
    let failing = [5_usize, 9, 17];
    for _ in 0..20 {
        for workers in [2_usize, 3, 7] {
            for (label, threads) in thread_choices(workers) {
                let mut jobs = (0..24).collect::<Vec<_>>();
                let mut results = vec![None::<usize>; 24];
                let mut states = vec![(); workers];
                let error = run_dynamic(
                    &mut states,
                    &threads,
                    &mut jobs,
                    &mut results,
                    |(), claim| {
                        for job in claim.jobs.iter() {
                            // Later failures come first in time.
                            if *job == failing[0] {
                                std::thread::sleep(Duration::from_millis(2));
                            }
                            if failing.contains(job) {
                                return Err(BatchInfrastructureError::MissingResult {
                                    index: *job,
                                });
                            }
                        }
                        Ok(())
                    },
                )
                .expect_err("failing jobs");
                assert_eq!(
                    error,
                    BatchInfrastructureError::MissingResult { index: failing[0] },
                    "{workers} workers, {label}"
                );
            }
        }
    }
}

#[test]
fn a_panicking_job_is_an_error_after_claimed_work_finishes() {
    for workers in [1_usize, 2, 4] {
        for (label, threads) in thread_choices(workers) {
            let finished = AtomicUsize::new(0);
            let mut jobs = (0..16).collect::<Vec<_>>();
            let mut results = vec![None::<usize>; 16];
            let mut reset = vec![false; workers];
            let error = run_dynamic_with_recovery(
                &mut reset,
                &threads,
                &mut jobs,
                &mut results,
                |state| *state = true,
                |_, claim| {
                    for job in claim.jobs.iter() {
                        assert_ne!(*job, 3, "job 3 panics");
                        spin(*job);
                        finished.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(())
                },
            )
            .expect_err("panicking job");
            assert!(
                matches!(error, BatchInfrastructureError::WorkerPanicked { worker } if reset.get(worker) == Some(&true)),
                "{error:?} on {label}"
            );
            assert_eq!(
                reset.iter().filter(|&&was_reset| was_reset).count(),
                1,
                "only the panicked worker is reset on {label}"
            );
            // Jobs 0..3 were claimed before job 3 and always finish.
            assert!(finished.load(Ordering::SeqCst) >= 3, "{label}");
        }
    }
}

#[test]
fn every_concurrently_panicked_worker_is_reset() {
    let claimed = AtomicUsize::new(0);
    let mut workers = [(None, false); 2];
    let error = run_dynamic_with_recovery(
        &mut workers,
        &BatchThreads::on_pool(private_pool(2)),
        &mut [(), ()],
        &mut [(), ()],
        |state| state.1 = true,
        |state, claim| {
            state.0 = Some(claim.start);
            claimed.fetch_add(1, Ordering::SeqCst);
            wait_for(&claimed, 2, "both workers to claim a job");
            panic!("both workers panic after taking a claim");
        },
    )
    .unwrap_err();
    assert!(workers.iter().all(|(_, reset)| *reset));
    assert!(
        matches!(error, BatchInfrastructureError::WorkerPanicked { worker } if workers[worker].0 == Some(0))
    );
}

#[test]
fn a_panic_outranks_an_earlier_failure() {
    // Job 2 fails only after job 5, claimed later, has panicked: the batch
    // reports the panic, so callers that keep worker state drop it.
    for _ in 0..10 {
        for (label, threads) in [
            (
                "spawned",
                BatchThreads::spawned(CpuDecodeParallelism::Serial),
            ),
            ("pool", BatchThreads::on_pool(private_pool(2))),
        ] {
            let panicking = AtomicBool::new(false);
            let mut jobs = (0..8).collect::<Vec<_>>();
            let mut results = vec![None::<usize>; 8];
            let mut states = vec![(); 2];
            let error = run_dynamic(
                &mut states,
                &threads,
                &mut jobs,
                &mut results,
                |(), claim| {
                    for job in claim.jobs.iter() {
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
                matches!(error, BatchInfrastructureError::WorkerPanicked { .. }),
                "{error:?} on {label}"
            );
        }
    }
}

/// Wait until `count` reaches `target`, or panic after a generous timeout so
/// a scheduling bug fails instead of hanging.
fn wait_for(count: &AtomicUsize, target: usize, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while count.load(Ordering::SeqCst) < target {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::yield_now();
    }
}

#[test]
fn every_worker_runs_at_once_when_jobs_outnumber_them() {
    // 24 jobs on 18 workers: the first 18 jobs only finish once 18 workers
    // run together, which static chunks of two jobs (12 workers) never do.
    let workers = 18;
    for (label, threads) in [
        (
            "spawned",
            BatchThreads::spawned(CpuDecodeParallelism::Serial),
        ),
        ("pool", BatchThreads::on_pool(private_pool(workers))),
    ] {
        let started = AtomicUsize::new(0);
        let seen = Mutex::new(BTreeSet::new());
        let mut jobs = (0..24).collect::<Vec<_>>();
        let mut results = vec![None::<usize>; 24];
        let mut states = (0..workers).collect::<Vec<_>>();
        run_dynamic(
            &mut states,
            &threads,
            &mut jobs,
            &mut results,
            |worker: &mut usize, claim| {
                seen.lock().expect("seen").insert(*worker);
                for job in claim.jobs.iter() {
                    started.fetch_add(1, Ordering::SeqCst);
                    if *job < workers {
                        wait_for(&started, workers, "all workers to start");
                    }
                }
                Ok(())
            },
        )
        .expect("latched batch");
        assert_eq!(seen.into_inner().expect("seen").len(), workers, "{label}");
    }
}

#[test]
fn a_blocked_job_does_not_hold_back_the_others() {
    for (label, threads) in [
        (
            "spawned",
            BatchThreads::spawned(CpuDecodeParallelism::Serial),
        ),
        ("pool", BatchThreads::on_pool(private_pool(4))),
    ] {
        let finished = AtomicUsize::new(0);
        let mut jobs = (0..24).collect::<Vec<_>>();
        let mut results = vec![None::<usize>; 24];
        let mut states = vec![(); 4];
        run_dynamic(
            &mut states,
            &threads,
            &mut jobs,
            &mut results,
            |(), claim| {
                for job in claim.jobs.iter() {
                    if *job == 0 {
                        // Job 0 blocks until every other job is done: with static
                        // chunks its chunk-mates would wait behind it forever.
                        wait_for(&finished, 23, "the other jobs");
                    }
                    finished.fetch_add(1, Ordering::SeqCst);
                }
                Ok(())
            },
        )
        .expect("blocked batch");
        assert_eq!(finished.load(Ordering::SeqCst), 24, "{label}");
    }
}

#[test]
fn a_batch_from_a_rayon_worker_spawns_serial_threads() {
    let outer = private_pool(3);
    for planned in [CpuDecodeParallelism::Serial, CpuDecodeParallelism::Auto] {
        let (kind, inner_parallel) = outer.install(|| {
            let threads = BatchThreads::for_batch(4, planned);
            (threads.kind(), threads.inner_parallel())
        });
        assert_eq!(kind, WorkerThreads::Spawned);
        assert!(!inner_parallel);
        let (lone, lone_parallel) = outer.install(|| {
            let threads = BatchThreads::for_batch(1, planned);
            (threads.kind(), threads.inner_parallel())
        });
        assert_eq!(lone, WorkerThreads::Caller);
        assert!(!lone_parallel);
        let admission = outer.install(|| BatchThreads::spawned(planned).inner_parallel());
        assert!(!admission);
    }
}

#[test]
fn a_lone_parallel_worker_runs_on_the_shared_pool_and_a_serial_one_here() {
    let caller = std::thread::current().id();
    for (planned, on_pool) in [
        (CpuDecodeParallelism::Auto, true),
        (CpuDecodeParallelism::Serial, false),
    ] {
        let threads = BatchThreads::for_batch(1, planned);
        assert_eq!(threads.kind(), WorkerThreads::Caller);
        assert_eq!(threads.inner_parallel(), on_pool);
        let mut jobs = vec![0_usize; 3];
        let mut results = vec![None::<(bool, bool)>; 3];
        let mut states = vec![()];
        run_dynamic(
            &mut states,
            &threads,
            &mut jobs,
            &mut results,
            |(), claim| {
                for slot in claim.results.iter_mut() {
                    *slot = Some((
                        rayon::current_thread_index().is_some(),
                        std::thread::current().id() == caller,
                    ));
                }
                Ok(())
            },
        )
        .expect("lone worker");
        assert_eq!(results, vec![Some((on_pool, !on_pool)); 3], "{planned:?}");
    }
}

#[test]
fn admission_workers_decode_in_parallel_only_on_the_shared_pool() {
    let parallel = BatchThreads::spawned(CpuDecodeParallelism::Auto);
    assert_eq!(parallel.kind(), WorkerThreads::Spawned);
    assert!(parallel.inner_parallel());
    assert!(parallel.inner_pool().is_some());
    let serial = BatchThreads::spawned(CpuDecodeParallelism::Serial);
    assert!(!serial.inner_parallel());
    assert!(serial.inner_pool().is_none());
}

/// Pools of their own for one test, so leases of concurrent tests don't
/// change what it sees.
fn test_pools() -> &'static BatchPools {
    Box::leak(Box::new(BatchPools::new()))
}

#[test]
fn concurrent_checkouts_never_build_more_than_the_limit() {
    let pools = test_pools();
    let barrier = std::sync::Barrier::new(12);
    let leases = std::thread::scope(|scope| {
        let handles = (0..12)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    pools.checkout()
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("checkout thread"))
            .collect::<Vec<_>>()
    });
    let granted = leases.iter().filter(|lease| lease.is_some()).count();
    assert_eq!(granted, MAX_BATCH_POOLS);
    assert_eq!(pools.live(), MAX_BATCH_POOLS);
    drop(leases);
    assert_eq!(pools.live(), MAX_BATCH_POOLS, "returned pools stay built");
    assert!(pools.checkout().is_some(), "an idle pool is leased again");
}

#[test]
fn a_fifth_concurrent_batch_runs_on_spawned_threads() {
    let pools = test_pools();
    let held = (0..MAX_BATCH_POOLS)
        .map(|_| pools.checkout().expect("pool"))
        .collect::<Vec<_>>();
    for planned in [CpuDecodeParallelism::Serial, CpuDecodeParallelism::Auto] {
        let threads = BatchThreads::for_batch_from(pools, 3, planned);
        assert_eq!(threads.kind(), WorkerThreads::Spawned);
        assert!(!threads.inner_parallel());
        // A lone worker needs no batch pool: it parallelizes, if at all, on
        // the shared pool.
        let lone = BatchThreads::for_batch_from(pools, 1, planned);
        assert_eq!(lone.kind(), WorkerThreads::Caller);
        assert_eq!(lone.inner_parallel(), planned == CpuDecodeParallelism::Auto);
        let mut jobs = (0..10).collect::<Vec<usize>>();
        let mut results = vec![None::<usize>; 10];
        let mut states = vec![(); 3];
        run_dynamic(
            &mut states,
            &threads,
            &mut jobs,
            &mut results,
            |(), claim| {
                for (job, slot) in claim.jobs.iter().zip(claim.results.iter_mut()) {
                    *slot = Some(job + 1);
                }
                Ok(())
            },
        )
        .expect("spawned fallback batch");
        assert_eq!(results, (1..=10).map(Some).collect::<Vec<_>>());
    }
    drop(held);
}

#[test]
fn pid_change_bookkeeping_discards_stale_pools_and_leases() {
    // Synthetic process IDs exercise bookkeeping only. They do not model
    // fork synchronization or show that forking during codec work is safe.
    let pools = test_pools();
    let parent = pools.checkout_for(1).expect("parent pool");
    drop(parent);
    // A stale lease must not re-enter the replacement process's pool set.
    let held_at_fork = pools.checkout_for(1).expect("idle parent pool");
    let child = pools.checkout_for(2).expect("child pool");
    assert_eq!(pools.live(), 1, "the parent's pools no longer count");
    drop(held_at_fork);
    drop(child);
    let _again = pools.checkout_for(2).expect("child pool again");
    assert_eq!(pools.live(), 1, "the parent's lease was not taken back");

    let shared = Box::leak(Box::new(SharedPool::new()));
    let parent_shared = shared.get_for(1).expect("parent shared pool");
    assert!(Arc::ptr_eq(
        &shared.get_for(1).expect("same pool"),
        &parent_shared
    ));
    let child_shared = shared.get_for(2).expect("child shared pool");
    assert!(
        !Arc::ptr_eq(&child_shared, &parent_shared),
        "the child builds its own shared pool"
    );
    assert!(Arc::ptr_eq(
        &shared.get_for(2).expect("child pool again"),
        &child_shared
    ));
}
