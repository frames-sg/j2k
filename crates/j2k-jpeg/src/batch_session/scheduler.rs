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
use core::sync::atomic::{AtomicBool, Ordering};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, MutexGuard, PoisonError};

use j2k_core::BatchInfrastructureError;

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
            pool: Some(PoolLease {
                pool: Some(pool),
                pid: std::process::id(),
                pools: None,
            }),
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
    let shared = DynamicJobs::new(jobs, &mut results, worker_count);
    let run_worker = |worker: usize| {
        if let Some(slot) = workers.get(worker) {
            shared.run_worker(worker, slot, &decode_chunk);
        }
    };
    let pool = threads
        .pool
        .as_ref()
        .and_then(|lease| lease.pool.as_ref())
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

struct Unclaimed<'a, T, R> {
    jobs: &'a mut [T],
    results: &'a mut [BatchResultSlot<R>],
    start: usize,
}

struct DynamicJobs<'a, T, R> {
    unclaimed: Mutex<Unclaimed<'a, T, R>>,
    workers: usize,
    stop: AtomicBool,
    failure: Mutex<Option<(usize, BatchInfrastructureError)>>,
}

impl<'a, T, R> DynamicJobs<'a, T, R> {
    fn new(jobs: &'a mut [T], results: &'a mut [BatchResultSlot<R>], workers: usize) -> Self {
        Self {
            unclaimed: Mutex::new(Unclaimed {
                jobs,
                results,
                start: 0,
            }),
            workers: workers.max(1),
            stop: AtomicBool::new(false),
            failure: Mutex::new(None),
        }
    }

    /// Whether a worker starting now could still claim a job.
    fn has_unclaimed(&self) -> bool {
        !self.stop.load(Ordering::Acquire)
            && !self
                .unclaimed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .jobs
                .is_empty()
    }

    #[expect(
        clippy::type_complexity,
        reason = "a claim is its start index with its job and result slices"
    )]
    fn claim(&self) -> Option<(usize, &'a mut [T], &'a mut [BatchResultSlot<R>])> {
        if self.stop.load(Ordering::Acquire) {
            return None;
        }
        // Only slice splitting happens under this lock, which cannot panic.
        let mut unclaimed = self
            .unclaimed
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let remaining = unclaimed.jobs.len().min(unclaimed.results.len());
        if remaining == 0 {
            return None;
        }
        let grain = (remaining / self.workers.saturating_mul(4)).clamp(1, remaining);
        let (jobs, rest_jobs) = core::mem::take(&mut unclaimed.jobs).split_at_mut(grain);
        let (results, rest_results) = core::mem::take(&mut unclaimed.results).split_at_mut(grain);
        unclaimed.jobs = rest_jobs;
        unclaimed.results = rest_results;
        let start = unclaimed.start;
        unclaimed.start = start + grain;
        drop(unclaimed);
        Some((start, jobs, results))
    }

    /// Record a failure: the one with the smallest claim start, except that
    /// a panic outranks any other failure.
    fn fail(&self, start: usize, error: BatchInfrastructureError) {
        self.stop.store(true, Ordering::Release);
        let panicked = matches!(error, BatchInfrastructureError::WorkerPanicked { .. });
        let mut failure = self.failure.lock().unwrap_or_else(PoisonError::into_inner);
        let replace = match failure.as_ref() {
            None => true,
            Some((first, kept)) => {
                let kept_panic = matches!(kept, BatchInfrastructureError::WorkerPanicked { .. });
                (panicked && !kept_panic) || (panicked == kept_panic && start < *first)
            }
        };
        if replace {
            *failure = Some((start, error));
        }
    }

    fn run_worker<F>(&self, worker: usize, slot: &Mutex<WorkerSlot>, decode_chunk: &F)
    where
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
                self.fail(0, error);
                return;
            }
        };
        self.run_claims(worker, &mut guard, decode_chunk);
        drop(guard);
    }

    fn run_claims<F>(&self, worker: usize, slot: &mut WorkerSlot, decode_chunk: &F)
    where
        F: Fn(
            &mut WorkerSlot,
            usize,
            &mut [T],
            &mut [BatchResultSlot<R>],
        ) -> Result<(), BatchInfrastructureError>,
    {
        while let Some((start, jobs, results)) = self.claim() {
            match catch_unwind(AssertUnwindSafe(|| {
                decode_chunk(slot, start, jobs, results)
            })) {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    self.fail(start, error);
                    return;
                }
                Err(_) => {
                    // The slot's decoder state may be half-updated.
                    *slot = WorkerSlot::default();
                    self.fail(start, BatchInfrastructureError::WorkerPanicked { worker });
                    return;
                }
            }
        }
    }

    fn finish(self) -> Result<(), BatchInfrastructureError> {
        let failure = self
            .failure
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some((_, error)) = failure {
            return Err(error);
        }
        let unclaimed = self
            .unclaimed
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        if unclaimed.jobs.is_empty() {
            Ok(())
        } else {
            Err(BatchInfrastructureError::MissingResult {
                index: unclaimed.start,
            })
        }
    }
}

/// Threads of one batch pool, and the workers a batch plans when the caller
/// leaves the count to the codec: `RAYON_NUM_THREADS` when it is set to a
/// positive number, as Rayon sizes its global pool, else one per core.
pub(super) fn batch_pool_threads() -> usize {
    // Read once, as Rayon reads it once for its global pool.
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|threads| threads.trim().parse::<usize>().ok())
            .filter(|&threads| threads > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(1, core::num::NonZeroUsize::get)
            })
    })
}

/// Most batch pools kept at once; more concurrent batches spawn threads.
const MAX_BATCH_POOLS: usize = 4;

/// Batch pools, built on first use and kept for the process.
static BATCH_POOLS: BatchPools = BatchPools::new();

/// Idle pools and the count of pools built, for the process that built them.
/// After a supported idle-parent fork, the child inherits idle pools without
/// their threads; its first checkout discards them and starts over. This PID
/// check cannot make a fork during active codec work safe because the child
/// may inherit a scheduler mutex held by a vanished thread.
struct BatchPools {
    state: Mutex<PoolState>,
}

struct PoolState {
    /// Process the idle pools and the count belong to; 0 before any pool.
    pid: u32,
    idle: Vec<rayon::ThreadPool>,
    /// Pools built for `pid` and not dropped, idle or leased.
    live: usize,
}

impl BatchPools {
    const fn new() -> Self {
        Self {
            state: Mutex::new(PoolState {
                pid: 0,
                idle: Vec::new(),
                live: 0,
            }),
        }
    }

    /// The pool state of process `pid`, discarding an idle forked parent's.
    fn lock_for(&self, pid: u32) -> MutexGuard<'_, PoolState> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.pid != pid {
            // Pools of another process have no threads here: dropping one
            // would signal threads that don't exist, so they are leaked.
            for pool in core::mem::take(&mut state.idle) {
                core::mem::forget(pool);
            }
            state.pid = pid;
            state.live = 0;
        }
        state
    }

    fn checkout(&'static self) -> Option<PoolLease> {
        self.checkout_for(std::process::id())
    }

    /// An idle pool, or a new one while fewer than [`MAX_BATCH_POOLS`]
    /// exist; `None` when every pool is in use or a new one cannot start.
    fn checkout_for(&'static self, pid: u32) -> Option<PoolLease> {
        let mut state = self.lock_for(pid);
        if let Some(pool) = state.idle.pop() {
            return Some(PoolLease {
                pool: Some(pool),
                pid,
                pools: Some(self),
            });
        }
        if state.live >= MAX_BATCH_POOLS {
            return None;
        }
        state.live += 1;
        drop(state);
        let Ok(pool) = rayon::ThreadPoolBuilder::new()
            .num_threads(batch_pool_threads())
            .thread_name(|index| format!("j2k-jpeg-batch-{index}"))
            .build()
        else {
            let mut state = self.lock_for(pid);
            state.live = state.live.saturating_sub(1);
            drop(state);
            return None;
        };
        Some(PoolLease {
            pool: Some(pool),
            pid,
            pools: Some(self),
        })
    }

    /// Return a pool leased in process `pid`. One leased in another process
    /// than the current state's is leaked instead (see [`Self::lock_for`]).
    fn checkin(&self, pool: rayon::ThreadPool, pid: u32) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.pid != pid {
            drop(state);
            core::mem::forget(pool);
            return;
        }
        if state.idle.try_reserve(1).is_ok() {
            state.idle.push(pool);
            return;
        }
        state.live = state.live.saturating_sub(1);
        drop(state);
        drop(pool);
    }

    #[cfg(test)]
    fn live(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .live
    }
}

/// A pool leased to one batch; returned to its pools when dropped.
struct PoolLease {
    pool: Option<rayon::ThreadPool>,
    /// Process the lease was taken in.
    pid: u32,
    /// The pools the lease came from; `None` for a test pool.
    pools: Option<&'static BatchPools>,
}

impl Drop for PoolLease {
    fn drop(&mut self) {
        if let (Some(pool), Some(pools)) = (self.pool.take(), self.pools) {
            pools.checkin(pool, self.pid);
        }
    }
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
        assert_eq!(
            leases.iter().filter(|lease| lease.is_some()).count(),
            MAX_BATCH_POOLS
        );
        assert_eq!(pools.live(), MAX_BATCH_POOLS);
        drop(leases);
        assert!(pools.checkout().is_some(), "an idle pool is leased again");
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
    }
}
