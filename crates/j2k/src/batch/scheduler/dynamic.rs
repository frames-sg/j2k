// SPDX-License-Identifier: MIT OR Apache-2.0

//! Dynamic distribution of one batch's jobs over a fixed set of workers.
//!
//! Workers claim the next run of unclaimed jobs, with their result slots,
//! until none are left. A run is a quarter of an even share of what remains
//! (at least one job), so early claims amortize the lock and the last ones
//! leave no worker idle while another still has a long tail. Claims follow
//! input order, so when one fails, every job before it was claimed by some
//! worker and runs to completion: the failure with the smallest input index
//! is the same on every run. A failure stops further claims.
//!
//! Workers run on a batch pool the batch has to itself, entered only from a
//! thread that is not a Rayon worker. A Rayon worker that waits inside Rayon
//! runs other queued jobs meanwhile; a caller holding a lock could then run
//! a job that takes the same lock, and a batch that needed free threads of a
//! shared pool could wait forever behind tasks that wait for it. So a batch
//! called from a Rayon worker spawns its own threads and decodes each image
//! serially, and pool workers run as broadcast jobs, one per pool thread,
//! which other threads never steal.

use alloc::vec::Vec;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use j2k_core::BatchInfrastructureError;

use crate::CpuDecodeParallelism;

/// One claimed run of consecutive jobs and their result slots.
pub(crate) struct Claim<'a, J, R> {
    /// Input index of the first job.
    pub(crate) start: usize,
    pub(crate) jobs: &'a mut [J],
    pub(crate) results: &'a mut [R],
    /// Jobs still unclaimed after this claim.
    pub(crate) unclaimed: usize,
    /// Claims of the batch made before this one.
    pub(crate) index: usize,
}

struct Unclaimed<'a, J, R> {
    jobs: &'a mut [J],
    results: &'a mut [R],
    start: usize,
    /// Claims made so far.
    claims: usize,
}

/// The jobs of one batch, shared by the workers that decode them.
pub(crate) struct DynamicJobs<'a, J, R> {
    unclaimed: Mutex<Unclaimed<'a, J, R>>,
    workers: usize,
    stop: AtomicBool,
    /// The failure with the smallest claim start so far.
    failure: Mutex<Option<(usize, BatchInfrastructureError)>>,
}

impl<'a, J, R> DynamicJobs<'a, J, R> {
    pub(crate) fn new(
        jobs: &'a mut [J],
        results: &'a mut [R],
        workers: usize,
    ) -> Result<Self, BatchInfrastructureError> {
        if jobs.len() != results.len() {
            return Err(BatchInfrastructureError::MissingResult {
                index: results.len().min(jobs.len()),
            });
        }
        Ok(Self {
            unclaimed: Mutex::new(Unclaimed {
                jobs,
                results,
                start: 0,
                claims: 0,
            }),
            workers: workers.max(1),
            stop: AtomicBool::new(false),
            failure: Mutex::new(None),
        })
    }

    /// The next run of jobs, or `None` once every job is claimed or a
    /// failure stopped the batch.
    fn claim(&self) -> Option<Claim<'a, J, R>> {
        if self.stop.load(Ordering::Acquire) {
            return None;
        }
        // Only slice splitting happens under the lock, which cannot panic, so
        // the lock is never poisoned by a worker.
        let mut unclaimed = self
            .unclaimed
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let remaining = unclaimed.jobs.len();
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
        let index = unclaimed.claims;
        unclaimed.claims += 1;
        drop(unclaimed);
        Some(Claim {
            start,
            jobs,
            results,
            unclaimed: remaining - grain,
            index,
        })
    }

    /// Record a failure. The one with the smallest claim start is kept, but
    /// a panic outranks any other failure: its worker's state may be
    /// inconsistent, and callers that keep worker state look for it.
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

    /// Decode claims on worker `worker` until none are left. A panic while
    /// decoding is reported as [`BatchInfrastructureError::WorkerPanicked`]
    /// and stops the batch. Call `on_panic` before the state can be reused.
    pub(crate) fn run_worker<W>(
        &self,
        worker: usize,
        state: &mut W,
        on_panic: fn(&mut W),
        decode: &(impl Fn(&mut W, Claim<'a, J, R>) -> Result<(), BatchInfrastructureError> + Sync),
    ) {
        while let Some(claim) = self.claim() {
            let start = claim.start;
            match catch_unwind(AssertUnwindSafe(|| decode(state, claim))) {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    self.fail(start, error);
                    return;
                }
                Err(_) => {
                    self.fail(start, BatchInfrastructureError::WorkerPanicked { worker });
                    on_panic(state);
                    return;
                }
            }
        }
    }

    /// The first failure in input order, or an error if a job was never
    /// claimed without one.
    pub(crate) fn finish(self) -> Result<(), BatchInfrastructureError> {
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

/// Where the workers of a batch run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkerThreads {
    /// The caller's thread alone.
    Caller,
    /// A batch pool this batch has to itself.
    Pool,
    /// Scoped operating-system threads spawned for this batch; the caller
    /// is worker zero.
    Spawned,
}

/// The threads one batch runs on, chosen on the caller's thread before the
/// batch starts, and whether its decodes may parallelize inside an image.
/// Parallel work always runs on the library's own pools, never on a pool the
/// caller shares, so a batch never needs a free thread of the global pool.
pub(crate) struct BatchThreads {
    threads: WorkerThreads,
    /// The batch pool several workers run on.
    pool: Option<PoolLease>,
    /// The shared pool a lone worker, or spawned workers, run their
    /// parallel decodes on.
    shared: Option<Arc<rayon::ThreadPool>>,
}

impl BatchThreads {
    /// Threads for a batch of `worker_count` workers whose plan decodes with
    /// `planned` parallelism. Several workers run on a batch pool leased to
    /// the batch, or on spawned threads, decoding serially, when every pool
    /// is in use. A lone worker runs on the caller's thread, or on the shared
    /// pool when it may parallelize. From a Rayon worker thread, the batch
    /// spawns its own threads (or stays on the caller's) and decodes
    /// serially.
    pub(crate) fn for_batch(worker_count: usize, planned: CpuDecodeParallelism) -> Self {
        Self::for_batch_from(&BATCH_POOLS, worker_count, planned)
    }

    fn for_batch_from(
        pools: &'static BatchPools,
        worker_count: usize,
        planned: CpuDecodeParallelism,
    ) -> Self {
        if on_rayon_worker() {
            return Self::serial(if worker_count > 1 {
                WorkerThreads::Spawned
            } else {
                WorkerThreads::Caller
            });
        }
        if worker_count <= 1 {
            return Self {
                threads: WorkerThreads::Caller,
                pool: None,
                shared: shared_pool_for(planned),
            };
        }
        match pools.checkout() {
            Some(pool) => Self {
                threads: WorkerThreads::Pool,
                pool: Some(pool),
                shared: None,
            },
            None => Self::serial(WorkerThreads::Spawned),
        }
    }

    /// Spawned threads for workers that may block waiting for memory
    /// admission: they must never hold a pool thread another task needs.
    /// When they may parallelize, each takes its admission claim on its own
    /// thread and then runs the decode on the shared pool (see
    /// [`Self::inner_pool`]); from a Rayon worker they decode serially.
    pub(crate) fn spawned(planned: CpuDecodeParallelism) -> Self {
        Self {
            threads: WorkerThreads::Spawned,
            pool: None,
            shared: shared_pool_for(planned),
        }
    }

    const fn serial(threads: WorkerThreads) -> Self {
        Self {
            threads,
            pool: None,
            shared: None,
        }
    }

    /// Workers on `pool`, which the batch has to itself; for tests.
    #[cfg(test)]
    pub(crate) fn on_pool(pool: rayon::ThreadPool) -> Self {
        Self {
            threads: WorkerThreads::Pool,
            pool: Some(PoolLease {
                pool: Some(pool),
                pid: std::process::id(),
                pools: None,
            }),
            shared: None,
        }
    }

    pub(crate) const fn kind(&self) -> WorkerThreads {
        self.threads
    }

    /// Whether decodes of this batch may parallelize inside one image: only
    /// on one of the library's pools.
    pub(crate) const fn inner_parallel(&self) -> bool {
        self.pool.is_some() || self.shared.is_some()
    }

    /// The pool spawned workers run their parallel decodes on, after taking
    /// any admission claim on their own thread.
    pub(crate) fn inner_pool(&self) -> Option<Arc<rayon::ThreadPool>> {
        match self.threads {
            WorkerThreads::Spawned => self.shared.clone(),
            WorkerThreads::Caller | WorkerThreads::Pool => None,
        }
    }

    // A Rayon worker waiting on a pool would run other jobs meanwhile, so
    // only other threads enter one.
    fn leased_pool(&self) -> Option<&rayon::ThreadPool> {
        self.pool
            .as_ref()
            .and_then(|lease| lease.pool.as_ref())
            .filter(|_| !on_rayon_worker())
    }

    fn shared_pool(&self) -> Option<&rayon::ThreadPool> {
        self.shared.as_deref().filter(|_| !on_rayon_worker())
    }
}

/// The shared pool, for a caller that is not a Rayon worker and work that
/// may decode in parallel.
fn shared_pool_for(planned: CpuDecodeParallelism) -> Option<Arc<rayon::ThreadPool>> {
    if planned == CpuDecodeParallelism::Auto && !on_rayon_worker() {
        SHARED_POOL.get()
    } else {
        None
    }
}

/// Whether the current thread is a worker of any Rayon pool. A batch called
/// from one decodes serially on threads of its own (see [`BatchThreads`]).
pub(crate) fn on_rayon_worker() -> bool {
    rayon::current_thread_index().is_some()
}

/// Run `decode` on `states.len()` workers, each with its own state, over
/// `jobs`. Returns the first failure in input order, or a panic before any
/// other failure.
pub(crate) fn run_dynamic<W, J, R, F>(
    states: &mut [W],
    threads: &BatchThreads,
    jobs: &mut [J],
    results: &mut [R],
    decode: F,
) -> Result<(), BatchInfrastructureError>
where
    W: Send,
    J: Send,
    R: Send,
    F: Fn(&mut W, Claim<'_, J, R>) -> Result<(), BatchInfrastructureError> + Sync,
{
    // One-shot workers are dropped when this batch returns.
    run_dynamic_with_recovery(states, threads, jobs, results, |_| {}, decode)
}

/// Recover each worker whose claim panics, even when several claims panic
/// concurrently and only one error can be returned to the caller.
pub(super) fn run_dynamic_with_recovery<W, J, R, F>(
    states: &mut [W],
    threads: &BatchThreads,
    jobs: &mut [J],
    results: &mut [R],
    on_panic: fn(&mut W),
    decode: F,
) -> Result<(), BatchInfrastructureError>
where
    W: Send,
    J: Send,
    R: Send,
    F: Fn(&mut W, Claim<'_, J, R>) -> Result<(), BatchInfrastructureError> + Sync,
{
    if jobs.is_empty() {
        return Ok(());
    }
    let worker_count = states.len();
    if worker_count == 0 {
        return Err(BatchInfrastructureError::WorkerSlotMissing {
            worker: 0,
            available: 0,
        });
    }
    let shared = DynamicJobs::new(jobs, results, worker_count)?;
    let run_worker = |index, state: &mut W| shared.run_worker(index, state, on_panic, &decode);
    match (threads.threads, threads.leased_pool()) {
        (WorkerThreads::Pool, Some(pool)) if worker_count > 1 => {
            run_broadcast(pool, states, &run_worker)?;
        }
        (WorkerThreads::Caller, _) if worker_count == 1 => {
            let state = &mut states[0];
            match threads.shared_pool() {
                // The caller blocks while a pool thread runs the worker and
                // the pool's other threads take its parallel work.
                Some(pool) => pool.install(|| run_worker(0, state)),
                None => run_worker(0, state),
            }
        }
        _ => run_spawned(states, &shared, &run_worker)?,
    }
    shared.finish()
}

/// Workers as broadcast jobs: pool thread `t` runs workers `t`, `t + n`,
/// ... of a pool of `n` threads. A broadcast job runs only on its own
/// thread, so a thread waiting inside a decode never picks up another
/// worker of this batch, and the caller, not a Rayon worker, blocks
/// without running pool jobs.
fn run_broadcast<W: Send>(
    pool: &rayon::ThreadPool,
    states: &mut [W],
    run_worker: &(impl Fn(usize, &mut W) + Sync),
) -> Result<(), BatchInfrastructureError> {
    let mut cells = Vec::new();
    cells.try_reserve_exact(states.len()).map_err(|_| {
        BatchInfrastructureError::HostAllocationFailed {
            what: "J2K batch worker cells",
            bytes: states
                .len()
                .saturating_mul(core::mem::size_of::<Mutex<Option<&mut W>>>()),
        }
    })?;
    cells.extend(states.iter_mut().map(|state| Mutex::new(Some(state))));
    let cells = &cells;
    pool.broadcast(|context| {
        let threads = context.num_threads().max(1);
        let mut worker = context.index();
        while let Some(cell) = cells.get(worker) {
            let state = cell.lock().unwrap_or_else(PoisonError::into_inner).take();
            if let Some(state) = state {
                run_worker(worker, state);
            }
            worker = worker.saturating_add(threads);
        }
    });
    Ok(())
}

fn run_spawned<W, J, R>(
    states: &mut [W],
    shared: &DynamicJobs<'_, J, R>,
    run_worker: &(impl Fn(usize, &mut W) + Sync),
) -> Result<(), BatchInfrastructureError>
where
    W: Send,
{
    let (first, others) =
        states
            .split_first_mut()
            .ok_or(BatchInfrastructureError::WorkerSlotMissing {
                worker: 0,
                available: 0,
            })?;
    std::thread::scope(|scope| {
        let mut spawn_error = None;
        for (index, state) in others.iter_mut().enumerate() {
            let worker = index + 1;
            if std::thread::Builder::new()
                .spawn_scoped(scope, move || {
                    run_worker(worker, state);
                })
                .is_err()
            {
                spawn_error = Some(BatchInfrastructureError::WorkerSpawnFailed { worker });
                break;
            }
        }
        // The caller is worker zero, so a failed spawn still leaves the
        // spawned workers and the caller to finish every claimed job.
        if let Some(error) = spawn_error {
            shared.fail(0, error);
        }
        run_worker(0, first);
    });
    Ok(())
}

/// Threads of one batch pool, and the workers a batch plans when the caller
/// leaves the count to the codec: `RAYON_NUM_THREADS` when it is set to a
/// positive number, as Rayon sizes its global pool, else one per core.
/// Retained worker sets are sized from the same count.
pub(crate) fn batch_pool_threads() -> usize {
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

/// Most batch pools kept at once. A batch has its pool to itself, so this
/// many batches can run on pools concurrently; more spawn threads instead.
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
            .thread_name(|index| format!("j2k-batch-{index}"))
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

/// The pool lone workers and spawned workers run their parallel decodes
/// on, built on first use. Unlike a batch pool it is shared: its jobs are
/// decodes that wait only for their own parallel work, never for a lock,
/// memory admission or another task, so concurrent batches on it only slow
/// each other down, as they would on the global pool.
static SHARED_POOL: SharedPool = SharedPool::new();

/// The shared pool and the process that built it, which a child of a
/// supported idle-parent fork replaces as it does batch pools.
struct SharedPool {
    pool: Mutex<Option<(u32, Arc<rayon::ThreadPool>)>>,
}

impl SharedPool {
    const fn new() -> Self {
        Self {
            pool: Mutex::new(None),
        }
    }

    fn get(&self) -> Option<Arc<rayon::ThreadPool>> {
        self.get_for(std::process::id())
    }

    /// The pool of process `pid`, built if it has none; `None` if it cannot
    /// start, and the work decodes serially.
    fn get_for(&self, pid: u32) -> Option<Arc<rayon::ThreadPool>> {
        let mut slot = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
        match slot.take() {
            Some((built, pool)) if built == pid => {
                let shared = Arc::clone(&pool);
                *slot = Some((built, pool));
                return Some(shared);
            }
            // Built before a supported idle-parent fork: leaked, like a batch
            // pool.
            Some((_, stale)) => core::mem::forget(stale),
            None => {}
        }
        // Built under the lock, so concurrent first batches build one pool.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(batch_pool_threads())
            .thread_name(|index| format!("j2k-batch-shared-{index}"))
            .build()
            .ok()
            .map(Arc::new)?;
        *slot = Some((pid, Arc::clone(&pool)));
        drop(slot);
        Some(pool)
    }
}

#[cfg(test)]
mod tests;
