// SPDX-License-Identifier: MIT OR Apache-2.0

//! Claim a quarter of an even share to amortize locking without stranding work.
//! Input-order claims let earlier jobs finish after a failure, preserving the
//! first error.
//!
//! Waiting Rayon workers can run jobs that need their own locks. Calls from
//! Rayon therefore decode serially per worker on independent threads. Pool
//! workers use non-stealable broadcast jobs.

use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(feature = "parallel")]
use alloc::vec::Vec;
#[cfg(feature = "parallel")]
use std::sync::{Arc, Mutex, PoisonError};

pub(crate) use j2k_core::DynamicBatchClaim as Claim;
use j2k_core::{BatchInfrastructureError, DynamicBatchJobs as DynamicJobs};
#[cfg(feature = "parallel")]
use j2k_core::{RetainedBatchPoolLease as PoolLease, RetainedBatchPools as BatchPools};

use crate::CpuDecodeParallelism;

fn run_claims_on_worker<'a, W, J, R>(
    shared: &DynamicJobs<'a, J, R>,
    worker: usize,
    state: &mut W,
    on_panic: fn(&mut W),
    decode: &(impl Fn(&mut W, Claim<'a, J, R>) -> Result<(), BatchInfrastructureError> + Sync),
) {
    while let Some(claim) = shared.claim() {
        let start = claim.start;
        match catch_unwind(AssertUnwindSafe(|| decode(state, claim))) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                shared.fail(start, error);
                return;
            }
            Err(_) => {
                shared.fail(start, BatchInfrastructureError::WorkerPanicked { worker });
                on_panic(state);
                return;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkerThreads {
    Caller,
    Pool,
    // Only the pool-backed scheduler spawns threads.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    Spawned,
}

/// Use only library-owned pools so a batch never depends on a free global Rayon
/// thread.
pub(crate) struct BatchThreads {
    threads: WorkerThreads,
    #[cfg(feature = "parallel")]
    pool: Option<PoolLease>,
    #[cfg(feature = "parallel")]
    shared: Option<Arc<rayon::ThreadPool>>,
}

impl BatchThreads {
    /// If all batch pools are busy, use spawned threads with serial decodes. A
    /// lone worker may borrow the shared pool for inner parallelism.
    #[cfg(feature = "parallel")]
    pub(crate) fn for_batch(worker_count: usize, planned: CpuDecodeParallelism) -> Self {
        Self::for_batch_from(&BATCH_POOLS, worker_count, planned)
    }

    /// Without `parallel` every batch runs on the caller's thread.
    #[cfg(not(feature = "parallel"))]
    pub(crate) fn for_batch(_worker_count: usize, _planned: CpuDecodeParallelism) -> Self {
        Self::serial(WorkerThreads::Caller)
    }

    #[cfg(feature = "parallel")]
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
    #[cfg(feature = "parallel")]
    pub(crate) fn spawned(planned: CpuDecodeParallelism) -> Self {
        Self {
            threads: WorkerThreads::Spawned,
            pool: None,
            shared: shared_pool_for(planned),
        }
    }

    /// Without `parallel`, memory admission still leaves the decode on the
    /// caller's thread.
    #[cfg(not(feature = "parallel"))]
    pub(crate) fn spawned(_planned: CpuDecodeParallelism) -> Self {
        Self::serial(WorkerThreads::Caller)
    }

    const fn serial(threads: WorkerThreads) -> Self {
        Self {
            threads,
            #[cfg(feature = "parallel")]
            pool: None,
            #[cfg(feature = "parallel")]
            shared: None,
        }
    }

    #[cfg(all(feature = "parallel", test))]
    pub(crate) fn on_pool(pool: rayon::ThreadPool) -> Self {
        Self {
            threads: WorkerThreads::Pool,
            pool: Some(PoolLease::from_pool(pool)),
            shared: None,
        }
    }

    pub(crate) const fn kind(&self) -> WorkerThreads {
        self.threads
    }

    #[cfg(feature = "parallel")]
    pub(crate) const fn inner_parallel(&self) -> bool {
        self.pool.is_some() || self.shared.is_some()
    }

    /// Without a pool there is nothing to lend an inner decode.
    #[cfg(not(feature = "parallel"))]
    pub(crate) const fn inner_parallel(&self) -> bool {
        let _ = self;
        false
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn inner_pool(&self) -> Option<Arc<rayon::ThreadPool>> {
        match self.threads {
            WorkerThreads::Spawned => self.shared.clone(),
            WorkerThreads::Caller | WorkerThreads::Pool => None,
        }
    }

    // A Rayon worker waiting on a pool would run other jobs meanwhile, so
    // only other threads enter one.
    #[cfg(feature = "parallel")]
    fn leased_pool(&self) -> Option<&rayon::ThreadPool> {
        self.pool
            .as_ref()
            .and_then(PoolLease::pool)
            .filter(|_| !on_rayon_worker())
    }

    #[cfg(feature = "parallel")]
    fn shared_pool(&self) -> Option<&rayon::ThreadPool> {
        self.shared.as_deref().filter(|_| !on_rayon_worker())
    }
}

#[cfg(feature = "parallel")]
fn shared_pool_for(planned: CpuDecodeParallelism) -> Option<Arc<rayon::ThreadPool>> {
    if planned == CpuDecodeParallelism::Auto && !on_rayon_worker() {
        SHARED_POOL.get()
    } else {
        None
    }
}

#[cfg(feature = "parallel")]
pub(crate) fn on_rayon_worker() -> bool {
    rayon::current_thread_index().is_some()
}

/// Panics take precedence over the first failure in input order.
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
    let run_worker =
        |index, state: &mut W| run_claims_on_worker(&shared, index, state, on_panic, &decode);
    #[cfg(feature = "parallel")]
    {
        match (threads.threads, threads.leased_pool()) {
            (WorkerThreads::Pool, Some(pool)) if worker_count > 1 => {
                run_broadcast(pool, states, &run_worker)?;
            }
            (WorkerThreads::Caller, _) if worker_count == 1 => {
                let state = &mut states[0];
                match threads.shared_pool() {
                    Some(pool) => pool.install(|| run_worker(0, state)),
                    None => run_worker(0, state),
                }
            }
            _ => run_spawned(states, &shared, &run_worker)?,
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        // Without `parallel` the scheduler picked the caller thread and one
        // worker: run every claim inline on it.
        debug_assert_eq!(threads.kind(), WorkerThreads::Caller);
        run_worker(0, &mut states[0]);
        serial_inline::record();
    }
    shared.finish()
}

/// Broadcast keeps each job on its own thread. A worker waiting inside a decode
/// cannot start another worker from the same batch.
#[cfg(feature = "parallel")]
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

#[cfg(feature = "parallel")]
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

#[cfg(feature = "parallel")]
const MAX_BATCH_POOLS: usize = 4;
#[cfg(feature = "parallel")]
static BATCH_POOLS: BatchPools = BatchPools::new("j2k-batch", MAX_BATCH_POOLS);

pub(crate) fn batch_pool_threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        j2k_core::batch_pool_threads()
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

/// Serial fallback evidence: how many batches ran inline on the caller's
/// thread and which thread ran the most recent one. The in-crate
/// `serial_tests` module asserts both, so a `parallel`-off build is provably
/// caller-thread and pool-free.
#[cfg(not(feature = "parallel"))]
mod serial_inline {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, PoisonError};

    static RUNS: AtomicU64 = AtomicU64::new(0);
    static CALLER: Mutex<Option<std::thread::ThreadId>> = Mutex::new(None);

    pub(super) fn record() {
        RUNS.fetch_add(1, Ordering::Relaxed);
        *CALLER.lock().unwrap_or_else(PoisonError::into_inner) = Some(std::thread::current().id());
    }

    #[cfg(test)]
    pub(super) fn snapshot() -> (u64, Option<std::thread::ThreadId>) {
        (
            RUNS.load(Ordering::Relaxed),
            *CALLER.lock().unwrap_or_else(PoisonError::into_inner),
        )
    }
}

#[cfg(all(test, not(feature = "parallel")))]
pub(crate) fn serial_inline_snapshot() -> (u64, Option<std::thread::ThreadId>) {
    serial_inline::snapshot()
}

/// Concurrent decodes can share this pool because jobs wait only on their own
/// parallel work. Keep locks and memory admission outside it.
#[cfg(feature = "parallel")]
static SHARED_POOL: SharedPool = SharedPool::new();

/// The shared pool and the process that built it, which a child of a
/// supported idle-parent fork replaces as it does batch pools.
#[cfg(feature = "parallel")]
struct SharedPool {
    pool: Mutex<Option<(u32, Arc<rayon::ThreadPool>)>>,
}

#[cfg(feature = "parallel")]
impl SharedPool {
    const fn new() -> Self {
        Self {
            pool: Mutex::new(None),
        }
    }

    fn get(&self) -> Option<Arc<rayon::ThreadPool>> {
        self.get_for(std::process::id())
    }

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

#[cfg(all(test, feature = "parallel"))]
mod tests;
