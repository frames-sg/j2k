// SPDX-License-Identifier: MIT OR Apache-2.0

//! Dynamic job distribution for JPEG batch sessions.
//!
//! Workers run on a batch pool the batch has to itself, entered only from a
//! thread that is not a Rayon worker: a Rayon worker waiting inside Rayon
//! runs other queued jobs meanwhile, and could run one that needs a lock it
//! holds, or wait forever for threads of a shared pool that are all waiting
//! for it. A batch called from a Rayon worker spawns its own threads.
//!
//! On a batch pool the caller runs the first worker itself, and each worker
//! wakes the next one, while jobs remain unclaimed, before it claims any.

use alloc::vec::Vec;
use core::mem::size_of;
use core::ops::Range;
#[cfg(test)]
use core::sync::atomic::{AtomicBool, Ordering};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, MutexGuard};

use j2k_core::{
    BatchInfrastructureError, DynamicBatchClaim as Claim, DynamicBatchJobs as DynamicJobs,
    RetainedBatchPoolLease as PoolLease, RetainedBatchPools as BatchPools,
};

use super::allocation::{
    ensure_live_domains, try_vec_with_capacity, BatchPlan, JPEG_BATCH_METADATA_ALLOWANCE_BYTES,
};
use super::worker::WorkerSlot;
use super::BatchResultSlot;

/// Where a batch's workers run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WorkerThreads {
    /// The caller's thread alone.
    Caller,
    /// A batch pool this batch has to itself.
    Pool,
    /// Scoped threads spawned for this batch; the caller is worker zero.
    Spawned,
}

/// The threads one batch runs on, chosen on the caller's thread.
pub(super) struct BatchThreads {
    threads: WorkerThreads,
    pool: Option<PoolLease>,
}

impl BatchThreads {
    /// The caller alone for one worker; else a batch pool, or spawned
    /// threads when the caller is a Rayon worker or every pool is in use.
    pub(super) fn for_batch(worker_count: usize) -> Self {
        Self::for_batch_from(&BATCH_POOLS, worker_count)
    }

    fn for_batch_from(pools: &'static BatchPools, worker_count: usize) -> Self {
        if worker_count <= 1 {
            return Self {
                threads: WorkerThreads::Caller,
                pool: None,
            };
        }
        let pool = if on_rayon_worker() {
            None
        } else {
            pools.checkout()
        };
        match pool {
            Some(pool) => Self {
                threads: WorkerThreads::Pool,
                pool: Some(pool),
            },
            None => Self::spawned(),
        }
    }

    pub(super) const fn spawned() -> Self {
        Self {
            threads: WorkerThreads::Spawned,
            pool: None,
        }
    }

    /// Workers on `pool`, which the batch has to itself; for tests.
    #[cfg(test)]
    pub(super) fn on_pool(pool: rayon::ThreadPool) -> Self {
        Self {
            threads: WorkerThreads::Pool,
            pool: Some(PoolLease::from_pool(pool)),
        }
    }

    #[cfg(test)]
    pub(super) const fn kind(&self) -> WorkerThreads {
        self.threads
    }
}

/// Whether the current thread is a worker of any Rayon pool.
fn on_rayon_worker() -> bool {
    rayon::current_thread_index().is_some()
}

/// Decode `jobs` with worker `i` holding `workers[i]` for the whole batch.
/// Workers claim the next run of unclaimed jobs as they finish earlier ones:
/// a quarter of an even share of what remains, at least one job. Claims
/// follow input order, so the failure reported is the one with the smallest
/// input index on every run, except that a panic outranks every other
/// failure. A failure stops further claims; a panic is
/// [`BatchInfrastructureError::WorkerPanicked`] and leaves its worker's slot
/// reset rather than poisoned.
pub(super) fn run_chunks<T, R, F>(
    workers: &[Mutex<WorkerSlot>],
    jobs: &mut [T],
    plan: BatchPlan,
    threads: &BatchThreads,
    decode_chunk: F,
) -> Result<Vec<BatchResultSlot<R>>, BatchInfrastructureError>
where
    T: Send,
    R: Send,
    F: Fn(
            &mut WorkerSlot,
            usize,
            &mut [T],
            &mut [BatchResultSlot<R>],
        ) -> Result<(), BatchInfrastructureError>
        + Sync,
{
    let job_count = jobs.len();
    let (mut results, capacity_extra) = allocate_result_slots(job_count, plan)?;
    ensure_plan_capacity(plan, capacity_extra)?;
    let worker_count = plan.worker_count.max(1);
    let workers =
        workers
            .get(..worker_count)
            .ok_or(BatchInfrastructureError::WorkerSlotMissing {
                worker: workers.len(),
                available: workers.len(),
            })?;
    let shared = DynamicJobs::new(jobs, &mut results, worker_count)?;
    let run_worker = |worker: usize| {
        if let Some(slot) = workers.get(worker) {
            run_worker_claims(&shared, worker, slot, &decode_chunk);
        }
    };
    let pool = threads
        .pool
        .as_ref()
        .and_then(PoolLease::pool)
        // A Rayon worker waiting on the pool would run other jobs meanwhile.
        .filter(|_| worker_count > 1 && !on_rayon_worker());
    match (threads.threads, pool) {
        (_, _) if worker_count == 1 => run_worker(0),
        (WorkerThreads::Pool, Some(pool)) => {
            // The caller runs worker zero and wakes the others on the pool
            // (see `start_workers`). JPEG decodes never enter Rayon, so a
            // pool thread never takes up a second worker while it is still
            // running one, and the caller, not a Rayon worker, never runs
            // pool jobs: it decodes its own claims, then blocks until the
            // pool's workers finish.
            pool.in_place_scope(|scope| {
                start_workers(scope, 0..worker_count, &shared, &run_worker);
            });
        }
        _ => run_spawned(worker_count, &shared, &run_worker),
    }
    shared.finish()?;
    Ok(results)
}

/// Run the first of `workers` here after waking the next one on the pool,
/// which wakes the one after it the same way. Each woken worker wakes the
/// next before it claims a job, so one pool thread signals each wake-up
/// instead of the caller signalling them all in turn, and no worker wakes
/// once the running ones have claimed every job.
fn start_workers<'s, T, R>(
    scope: &rayon::Scope<'s>,
    workers: Range<usize>,
    shared: &'s DynamicJobs<'_, T, R>,
    run_worker: &'s (impl Fn(usize) + Sync),
) where
    T: Send,
    R: Send,
{
    let next = workers.start + 1..workers.end;
    if !next.is_empty() && shared.has_unclaimed() {
        scope.spawn(move |scope| start_workers(scope, next, shared, run_worker));
    }
    run_worker(workers.start);
}

/// Workers `1..worker_count` on spawned threads, worker zero on the caller.
fn run_spawned<T, R>(
    worker_count: usize,
    shared: &DynamicJobs<'_, T, R>,
    run_worker: &(impl Fn(usize) + Sync),
) {
    std::thread::scope(|scope| {
        for worker in 1..worker_count {
            if std::thread::Builder::new()
                .spawn_scoped(scope, move || run_worker(worker))
                .is_err()
            {
                // The caller still runs worker zero, so every claimed job
                // finishes before the failure is reported.
                shared.fail(0, BatchInfrastructureError::WorkerSpawnFailed { worker });
                break;
            }
        }
        run_worker(0);
    });
}

fn run_worker_claims<T, R, F>(
    shared: &DynamicJobs<'_, T, BatchResultSlot<R>>,
    worker: usize,
    slot: &Mutex<WorkerSlot>,
    decode_chunk: &F,
) where
    F: Fn(
        &mut WorkerSlot,
        usize,
        &mut [T],
        &mut [BatchResultSlot<R>],
    ) -> Result<(), BatchInfrastructureError>,
{
    // The worker holds its slot for the whole batch.
    let mut guard = match lock_worker(slot) {
        Ok(guard) => guard,
        Err(error) => {
            shared.fail(0, error);
            return;
        }
    };
    run_claims(shared, worker, &mut guard, decode_chunk);
    drop(guard);
}

fn run_claims<T, R, F>(
    shared: &DynamicJobs<'_, T, BatchResultSlot<R>>,
    worker: usize,
    slot: &mut WorkerSlot,
    decode_chunk: &F,
) where
    F: Fn(
        &mut WorkerSlot,
        usize,
        &mut [T],
        &mut [BatchResultSlot<R>],
    ) -> Result<(), BatchInfrastructureError>,
{
    while let Some(claim) = shared.claim() {
        let Claim {
            start,
            jobs,
            results,
            ..
        } = claim;
        match catch_unwind(AssertUnwindSafe(|| {
            decode_chunk(slot, start, jobs, results)
        })) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                shared.fail(start, error);
                return;
            }
            Err(_) => {
                // The slot's decoder state may be half-updated.
                *slot = WorkerSlot::default();
                shared.fail(start, BatchInfrastructureError::WorkerPanicked { worker });
                return;
            }
        }
    }
}

const MAX_BATCH_POOLS: usize = 4;
static BATCH_POOLS: BatchPools = BatchPools::new("j2k-jpeg-batch", MAX_BATCH_POOLS);

pub(super) fn batch_pool_threads() -> usize {
    j2k_core::batch_pool_threads()
}

pub(super) fn lock_worker(
    slot: &Mutex<WorkerSlot>,
) -> Result<MutexGuard<'_, WorkerSlot>, BatchInfrastructureError> {
    slot.lock()
        .map_err(|_| BatchInfrastructureError::SchedulerPoisoned)
}

fn allocate_result_slots<R>(
    job_count: usize,
    plan: BatchPlan,
) -> Result<(Vec<BatchResultSlot<R>>, usize), BatchInfrastructureError> {
    let mut results = try_vec_with_capacity(job_count, "JPEG ordered worker result slots")?;
    let capacity_extra = capacity_extra_bytes::<BatchResultSlot<R>>(
        job_count,
        results.capacity(),
        "JPEG ordered worker result slots",
    )?;
    ensure_plan_capacity(plan, capacity_extra)?;
    results.resize_with(job_count, || None);
    Ok((results, capacity_extra))
}

fn capacity_extra_bytes<T>(
    requested_capacity: usize,
    actual_capacity: usize,
    what: &'static str,
) -> Result<usize, BatchInfrastructureError> {
    let requested = requested_capacity.checked_mul(size_of::<T>()).ok_or(
        BatchInfrastructureError::AllocationTooLarge {
            what,
            requested: usize::MAX,
            cap: JPEG_BATCH_METADATA_ALLOWANCE_BYTES,
        },
    )?;
    let actual = actual_capacity.checked_mul(size_of::<T>()).ok_or(
        BatchInfrastructureError::AllocationTooLarge {
            what,
            requested: usize::MAX,
            cap: JPEG_BATCH_METADATA_ALLOWANCE_BYTES,
        },
    )?;
    Ok(actual.saturating_sub(requested))
}

fn ensure_plan_capacity(
    plan: BatchPlan,
    capacity_extra: usize,
) -> Result<(), BatchInfrastructureError> {
    let metadata_bytes = plan.metadata_bytes.checked_add(capacity_extra).ok_or(
        BatchInfrastructureError::AllocationTooLarge {
            what: "JPEG scheduler capacity",
            requested: usize::MAX,
            cap: JPEG_BATCH_METADATA_ALLOWANCE_BYTES,
        },
    )?;
    ensure_live_domains(plan.codec_bytes, metadata_bytes, "JPEG scheduler capacity")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocator_capacity_delta_has_an_exact_plan_boundary() {
        let plan = BatchPlan {
            worker_count: 1,
            live_bytes: JPEG_BATCH_METADATA_ALLOWANCE_BYTES - 8,
            metadata_bytes: JPEG_BATCH_METADATA_ALLOWANCE_BYTES - 8,
            codec_bytes: 0,
        };
        ensure_plan_capacity(plan, 8).expect("exact scheduler capacity");
        assert!(matches!(
            ensure_plan_capacity(plan, 9),
            Err(BatchInfrastructureError::AllocationTooLarge {
                cap: JPEG_BATCH_METADATA_ALLOWANCE_BYTES,
                ..
            })
        ));
    }

    #[test]
    fn missing_worker_slot_is_typed_instead_of_index_panicking() {
        let workers: Vec<Mutex<WorkerSlot>> = Vec::new();
        let plan = BatchPlan {
            worker_count: 1,
            live_bytes: 0,
            metadata_bytes: 0,
            codec_bytes: 0,
        };
        let mut jobs = [0usize];
        assert!(matches!(
            run_chunks::<_, usize, _>(
                &workers,
                &mut jobs,
                plan,
                &BatchThreads::for_batch(1),
                |_, _, _, _| Ok(()),
            ),
            Err(BatchInfrastructureError::WorkerSlotMissing {
                worker: 0,
                available: 0,
            })
        ));
    }

    fn two_workers() -> (Vec<Mutex<WorkerSlot>>, BatchPlan) {
        let workers = (0..2)
            .map(|_| Mutex::new(WorkerSlot::default()))
            .collect::<Vec<_>>();
        let plan = BatchPlan {
            worker_count: 2,
            live_bytes: 0,
            metadata_bytes: 0,
            codec_bytes: 0,
        };
        (workers, plan)
    }

    /// Spawned threads, a private two-thread pool, a one-thread pool that
    /// runs both workers in turn, and the session's own batch pools.
    fn thread_choices() -> [(&'static str, BatchThreads); 4] {
        let pool = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("test pool")
        };
        [
            ("spawned", BatchThreads::spawned()),
            ("pool", BatchThreads::on_pool(pool(2))),
            ("one-thread pool", BatchThreads::on_pool(pool(1))),
            ("batch pool", BatchThreads::for_batch(2)),
        ]
    }

    #[test]
    fn scheduler_reports_the_first_failure_in_input_order() {
        for (label, threads) in thread_choices() {
            for _ in 0..20 {
                let (workers, plan) = two_workers();
                let mut jobs = [0usize, 1, 2, 3, 4, 5, 6, 7];
                let error = run_chunks::<_, usize, _>(
                    &workers,
                    &mut jobs,
                    plan,
                    &threads,
                    |_, start, chunk, _| {
                        if chunk.contains(&1) {
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                        if chunk.iter().any(|job| *job % 2 == 1) {
                            return Err(BatchInfrastructureError::MissingResult { index: start });
                        }
                        Ok(())
                    },
                )
                .expect_err("odd jobs fail");
                assert_eq!(
                    error,
                    BatchInfrastructureError::MissingResult { index: 1 },
                    "{label}"
                );
            }
        }
    }

    #[test]
    fn scheduler_maps_a_panic_to_a_worker_error_and_resets_its_slot() {
        for (label, threads) in thread_choices() {
            let (workers, plan) = two_workers();
            let mut jobs = [0usize, 1, 2, 3];
            let error = run_chunks::<_, usize, _>(
                &workers,
                &mut jobs,
                plan,
                &threads,
                |_, start, chunk, results| {
                    assert!(!chunk.contains(&2), "job 2 panics");
                    for (offset, slot) in results.iter_mut().enumerate() {
                        *slot = Some(Ok(start + offset));
                    }
                    Ok(())
                },
            )
            .expect_err("panicking worker");
            assert!(
                matches!(error, BatchInfrastructureError::WorkerPanicked { worker } if worker < 2),
                "{error:?} on {label}"
            );
            assert!(
                workers.iter().all(|slot| !slot.is_poisoned()),
                "a panic resets its slot instead of poisoning it ({label})"
            );
        }
    }

    #[test]
    fn every_job_lands_in_its_own_slot() {
        for (label, threads) in thread_choices() {
            let (workers, plan) = two_workers();
            let mut jobs = (0..37).collect::<Vec<usize>>();
            let results = run_chunks::<_, usize, _>(
                &workers,
                &mut jobs,
                plan,
                &threads,
                |_, start, chunk, results| {
                    for (offset, (job, slot)) in chunk.iter().zip(results.iter_mut()).enumerate() {
                        assert_eq!(*job, start + offset);
                        *slot = Some(Ok(*job * 2));
                    }
                    Ok(())
                },
            )
            .expect("dynamic batch");
            let doubled = results
                .into_iter()
                .map(|slot| slot.and_then(Result::ok))
                .collect::<Vec<_>>();
            assert_eq!(
                doubled,
                (0..37).map(|job| Some(job * 2)).collect::<Vec<_>>(),
                "{label}"
            );
        }
    }

    #[test]
    fn a_panic_outranks_an_earlier_failure() {
        use std::time::{Duration, Instant};
        for (label, threads) in thread_choices() {
            if label == "one-thread pool" {
                // One thread runs the workers in turn, so job 2 cannot wait
                // for a job another worker has not started.
                continue;
            }
            let (workers, plan) = two_workers();
            let panicking = AtomicBool::new(false);
            let mut jobs = (0..8).collect::<Vec<usize>>();
            let error =
                run_chunks::<_, usize, _>(&workers, &mut jobs, plan, &threads, |_, _, chunk, _| {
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
                })
                .expect_err("failing batch");
            assert!(
                matches!(error, BatchInfrastructureError::WorkerPanicked { .. }),
                "{error:?} on {label}"
            );
        }
    }

    /// A one-thread pool whose thread stays busy until the returned flag is
    /// set, or for 10 seconds.
    fn busy_pool() -> (rayon::ThreadPool, std::sync::Arc<AtomicBool>) {
        use std::sync::Arc;
        use std::time::{Duration, Instant};
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("test pool");
        let release = Arc::new(AtomicBool::new(false));
        let busy = Arc::new(AtomicBool::new(false));
        let (thread_release, thread_busy) = (Arc::clone(&release), Arc::clone(&busy));
        pool.spawn(move || {
            thread_busy.store(true, Ordering::SeqCst);
            let deadline = Instant::now() + Duration::from_secs(10);
            while !thread_release.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        while !busy.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        (pool, release)
    }

    /// Run `jobs` on `workers` slots and a busy one-thread pool, freeing the
    /// pool once the last job is decoded. Returns the doubled jobs and the
    /// threads that decoded them.
    fn decode_on_a_busy_pool(
        workers: &[Mutex<WorkerSlot>],
        jobs: &mut [usize],
    ) -> (
        Result<Vec<BatchResultSlot<usize>>, BatchInfrastructureError>,
        Vec<std::thread::ThreadId>,
    ) {
        let (pool, release) = busy_pool();
        let plan = BatchPlan {
            worker_count: workers.len(),
            live_bytes: 0,
            metadata_bytes: 0,
            codec_bytes: 0,
        };
        let job_count = jobs.len();
        let decoded = Mutex::new(Vec::new());
        let results = run_chunks::<_, usize, _>(
            workers,
            jobs,
            plan,
            &BatchThreads::on_pool(pool),
            |_, _, chunk, results| {
                let mut decoded = decoded.lock().expect("decoded threads");
                for (job, slot) in chunk.iter().zip(results.iter_mut()) {
                    *slot = Some(Ok(*job * 2));
                    decoded.push(std::thread::current().id());
                }
                if decoded.len() == job_count {
                    release.store(true, Ordering::SeqCst);
                }
                Ok(())
            },
        );
        (results, decoded.into_inner().expect("decoded threads"))
    }

    #[test]
    fn the_caller_decodes_while_every_pool_thread_is_busy() {
        let (workers, _) = two_workers();
        let mut jobs = (0..6).collect::<Vec<usize>>();
        let (results, decoded_on) = decode_on_a_busy_pool(&workers, &mut jobs);
        let doubled = results
            .expect("batch on a busy pool")
            .into_iter()
            .map(|slot| slot.and_then(Result::ok))
            .collect::<Vec<_>>();
        assert_eq!(doubled, (0..6).map(|job| Some(job * 2)).collect::<Vec<_>>());
        let caller = std::thread::current().id();
        assert!(
            decoded_on.iter().all(|thread| *thread == caller),
            "the caller runs worker zero instead of waiting for a pool thread"
        );
    }

    #[test]
    fn no_worker_starts_once_every_job_is_claimed() {
        let workers = (0..4)
            .map(|_| Mutex::new(WorkerSlot::default()))
            .collect::<Vec<_>>();
        // A worker that started would find its slot poisoned and fail the
        // batch. The caller claims every job while the pool is busy, so
        // worker 1 wakes and finds none left, and wakes no one.
        for slot in &workers[2..] {
            let poisoned = catch_unwind(AssertUnwindSafe(|| {
                let _guard = slot.lock().expect("worker slot");
                panic!("poison the worker slot");
            }));
            assert!(poisoned.is_err() && slot.is_poisoned());
        }
        let mut jobs = (0..6).collect::<Vec<usize>>();
        let (results, _) = decode_on_a_busy_pool(&workers, &mut jobs);
        assert_eq!(results.expect("the caller claims every job first").len(), 6);
    }

    #[test]
    fn a_batch_from_a_rayon_worker_spawns_its_threads() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("test pool");
        assert_eq!(
            pool.install(|| BatchThreads::for_batch(4).kind()),
            WorkerThreads::Spawned
        );
        assert_eq!(BatchThreads::for_batch(1).kind(), WorkerThreads::Caller);
    }

    /// Pools of their own for one test, so leases of concurrent tests don't
    /// change what it sees.
    fn test_pools() -> &'static BatchPools {
        Box::leak(Box::new(BatchPools::new(
            "j2k-jpeg-test-batch",
            MAX_BATCH_POOLS,
        )))
    }

    #[test]
    fn a_fifth_concurrent_batch_runs_on_spawned_threads() {
        let pools = test_pools();
        let held = (0..MAX_BATCH_POOLS)
            .map(|_| pools.checkout().expect("pool"))
            .collect::<Vec<_>>();
        let threads = BatchThreads::for_batch_from(pools, 2);
        assert_eq!(threads.kind(), WorkerThreads::Spawned);
        let (workers, plan) = two_workers();
        let mut jobs = (0..9).collect::<Vec<usize>>();
        let results = run_chunks::<_, usize, _>(
            &workers,
            &mut jobs,
            plan,
            &threads,
            |_, _, chunk, results| {
                for (job, slot) in chunk.iter().zip(results.iter_mut()) {
                    *slot = Some(Ok(*job + 1));
                }
                Ok(())
            },
        )
        .expect("spawned fallback batch");
        assert_eq!(
            results
                .into_iter()
                .map(|slot| slot.and_then(Result::ok))
                .collect::<Vec<_>>(),
            (1..=9).map(Some).collect::<Vec<_>>()
        );
        drop(held);
    }
}
