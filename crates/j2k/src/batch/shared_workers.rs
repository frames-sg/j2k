// SPDX-License-Identifier: MIT OR Apache-2.0

//! Worker workspaces the free batch functions keep between calls.
//!
//! Each decode allocates several image-sized buffers. Freeing them after
//! every call lets the allocator return the memory to the kernel, so the next
//! call page-faults and zero-fills it again; with many workers that churn
//! dominates. The process keeps idle worker sets instead, bounded in bytes.
//! A call takes a set (or starts an empty one), decodes on it and returns
//! it, so concurrent calls never wait for each other and each keeps its
//! workspaces.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use j2k_core::{BatchInfrastructureError, PixelFormat};

use super::allocation::try_vec_with_capacity;
use super::scheduler::{decode_retained_jobs, decode_retained_tiles, plan_batch};
use super::worker::BatchWorker;
use super::{
    BatchOutcome, J2kBatchResultSlot, TileBatchError, TileBatchOptions, TileDecodeJob,
    TileRegionDecodeJob, TileScaledDecodeJob,
};
use crate::DecodeSettings;

/// Workers whose allocations the free batch functions keep between calls.
static SHARED_TILE_WORKERS: SharedWorkers = SharedWorkers::new();

/// Workspace bytes the idle worker sets may keep together after a call.
/// Beyond it, the workers holding the most are released first.
const SHARED_WORKSPACE_CAP_BYTES: usize = 256 * 1024 * 1024;

pub(super) fn decode_tiles_with_shared_workers(
    jobs: &mut [TileDecodeJob<'_, '_>],
    fmt: PixelFormat,
    options: TileBatchOptions,
) -> Result<Vec<BatchOutcome>, TileBatchError> {
    SHARED_TILE_WORKERS.decode(jobs, fmt, options, SHARED_WORKSPACE_CAP_BYTES)
}

pub(super) fn decode_regions_with_shared_workers(
    jobs: &mut [TileRegionDecodeJob<'_, '_>],
    fmt: PixelFormat,
    options: TileBatchOptions,
) -> Result<Vec<BatchOutcome>, TileBatchError> {
    SHARED_TILE_WORKERS.decode_with(
        jobs,
        options,
        SHARED_WORKSPACE_CAP_BYTES,
        |worker, chunk, results| worker.decode_tile_region_jobs(chunk, results, fmt),
    )
}

pub(super) fn decode_scaled_with_shared_workers(
    jobs: &mut [TileScaledDecodeJob<'_, '_>],
    fmt: PixelFormat,
    options: TileBatchOptions,
) -> Result<Vec<BatchOutcome>, TileBatchError> {
    SHARED_TILE_WORKERS.decode_with(
        jobs,
        options,
        SHARED_WORKSPACE_CAP_BYTES,
        |worker, chunk, results| worker.decode_tile_scaled_jobs(chunk, results, fmt),
    )
}

pub(super) fn shared_tile_workspace_bytes() -> usize {
    SHARED_TILE_WORKERS.retained_bytes()
}

pub(super) fn release_shared_tile_workers() {
    SHARED_TILE_WORKERS.release();
}

/// Idle worker sets. The lock is held only to take or return a set, never
/// while decoding, so reading the retained size or releasing never waits
/// for a running batch.
struct SharedWorkers {
    idle: Mutex<Vec<Vec<BatchWorker>>>,
    /// Workspace bytes the idle sets hold; updated under the idle lock.
    retained_bytes: AtomicUsize,
    /// Advanced by `release` under the idle lock; a set taken before it is
    /// dropped on return.
    generation: AtomicU64,
}

impl SharedWorkers {
    const fn new() -> Self {
        Self {
            idle: Mutex::new(Vec::new()),
            retained_bytes: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
        }
    }

    fn retained_bytes(&self) -> usize {
        self.retained_bytes.load(Ordering::Relaxed)
    }

    /// Free the idle sets now; sets in use are freed when their call ends.
    fn release(&self) {
        let mut idle = self.lock_idle();
        self.generation.fetch_add(1, Ordering::AcqRel);
        let released = core::mem::take(&mut *idle);
        self.retained_bytes.store(0, Ordering::Relaxed);
        drop(idle);
        // Freed outside the lock, so other calls never wait on it.
        drop(released);
    }

    fn decode(
        &self,
        jobs: &mut [TileDecodeJob<'_, '_>],
        fmt: PixelFormat,
        options: TileBatchOptions,
        retention_cap_bytes: usize,
    ) -> Result<Vec<BatchOutcome>, TileBatchError> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        self.with_set(jobs.len(), options, retention_cap_bytes, |workers| {
            decode_retained_tiles(workers, jobs, fmt, options, DecodeSettings::default())
        })
    }

    /// Decode with `decode_chunk` on a retained set, as the region and
    /// scaled batch functions do.
    fn decode_with<J, F>(
        &self,
        jobs: &mut [J],
        options: TileBatchOptions,
        retention_cap_bytes: usize,
        decode_chunk: F,
    ) -> Result<Vec<BatchOutcome>, TileBatchError>
    where
        J: Send,
        F: Fn(
                &mut BatchWorker,
                &mut [J],
                &mut [J2kBatchResultSlot],
            ) -> Result<(), BatchInfrastructureError>
            + Sync,
    {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        self.with_set(jobs.len(), options, retention_cap_bytes, |workers| {
            decode_retained_jobs(workers, jobs, options, decode_chunk)
        })
    }

    /// Run `decode` on a set grown to the planned worker count, then keep
    /// the set unless a release came meanwhile or a worker panicked.
    fn with_set<T>(
        &self,
        job_count: usize,
        options: TileBatchOptions,
        retention_cap_bytes: usize,
        decode: impl FnOnce(&mut [BatchWorker]) -> Result<T, TileBatchError>,
    ) -> Result<T, TileBatchError> {
        let worker_count = plan_batch(job_count, options)?.worker_count;
        let (mut workers, generation) = self.take_set();
        if workers.len() < worker_count {
            let mut grown = match try_vec_with_capacity(worker_count, "J2K shared tile workers") {
                Ok(grown) => grown,
                Err(error) => {
                    // The taken set is still whole: keep it for later calls.
                    self.keep_set(workers, generation, retention_cap_bytes);
                    return Err(error.into());
                }
            };
            grown.append(&mut workers);
            grown.resize_with(worker_count, || BatchWorker::new_owned(worker_count.max(2)));
            workers = grown;
        }
        let result = decode(&mut workers);
        // A worker that panicked may hold a workspace that was taken out and
        // never returned, so its whole set is dropped. A panic outranks any
        // other failure of the batch, so it is never hidden behind one.
        let panicked = matches!(
            result,
            Err(TileBatchError::Infrastructure(
                BatchInfrastructureError::WorkerPanicked { .. }
            ))
        );
        if !panicked {
            self.keep_set(workers, generation, retention_cap_bytes);
        }
        result
    }

    fn lock_idle(&self) -> MutexGuard<'_, Vec<Vec<BatchWorker>>> {
        // Only pushes, pops and trims happen under the lock, never a decode,
        // so a set behind a poisoned lock is still whole.
        self.idle.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// An idle set, or an empty one, and the release generation it was
    /// taken in.
    fn take_set(&self) -> (Vec<BatchWorker>, u64) {
        let mut idle = self.lock_idle();
        let set = idle.pop().unwrap_or_default();
        self.retained_bytes
            .store(sets_workspace_bytes(&idle), Ordering::Relaxed);
        let generation = self.generation.load(Ordering::Acquire);
        drop(idle);
        (set, generation)
    }

    /// Return `workers`, taken in `generation`, to the idle sets, then
    /// release the workers holding the most bytes until all idle sets fit
    /// `cap_bytes`. A set taken before a release is dropped instead.
    fn keep_set(&self, workers: Vec<BatchWorker>, generation: u64, cap_bytes: usize) {
        let mut released = Vec::new();
        let mut idle = self.lock_idle();
        if self.generation.load(Ordering::Acquire) != generation || idle.try_reserve(1).is_err() {
            drop(idle);
            drop(workers);
            return;
        }
        idle.push(workers);
        let mut total = sets_workspace_bytes(&idle);
        while total > cap_bytes {
            let Some((set, worker, bytes)) = largest_worker(&idle) else {
                break;
            };
            let worker = idle[set].swap_remove(worker);
            if released.try_reserve(1).is_ok() {
                released.push(worker);
            }
            total = total.saturating_sub(bytes);
        }
        idle.retain(|set| !set.is_empty());
        self.retained_bytes.store(total, Ordering::Relaxed);
        drop(idle);
        // Freed outside the lock, so other calls never wait on it.
        drop(released);
    }
}

/// The set and index of the worker holding the most workspace bytes.
fn largest_worker(sets: &[Vec<BatchWorker>]) -> Option<(usize, usize, usize)> {
    sets.iter()
        .enumerate()
        .flat_map(|(set, workers)| {
            workers
                .iter()
                .enumerate()
                .map(move |(index, worker)| (set, index, worker_workspace_bytes(worker)))
        })
        .max_by_key(|&(_, _, bytes)| bytes)
}

fn sets_workspace_bytes(sets: &[Vec<BatchWorker>]) -> usize {
    sets.iter()
        .map(|set| retained_workspace_bytes(set))
        .fold(0, usize::saturating_add)
}

/// Decoded-component, Tier-1, IDWT and row-scratch bytes the workers keep
/// allocated.
fn retained_workspace_bytes(workers: &[BatchWorker]) -> usize {
    workers
        .iter()
        .map(worker_workspace_bytes)
        .fold(0, usize::saturating_add)
}

fn worker_workspace_bytes(worker: &BatchWorker) -> usize {
    let stats = worker.native_workspace_stats();
    stats
        .retained_component_bytes()
        .saturating_add(stats.retained_scratch_bytes())
        .saturating_add(worker.retained_row_scratch_bytes())
}

#[cfg(test)]
mod tests;
