// SPDX-License-Identifier: MIT OR Apache-2.0

//! Scoped scheduling over worker contexts retained by an owned batch session.

use alloc::vec::Vec;

use j2k_core::{BatchInfrastructureError, PixelFormat, TileBatchOptions};

use super::{allocate_result_slots, claim_parallelism, collect_results, plan_batch, BatchThreads};
use crate::batch::allocation::{
    actual_warning_owner_bytes, ensure_execution_capacity, ensure_pre_execution_capacity,
};
use crate::batch::worker::BatchWorker;
use crate::batch::{BatchOutcome, J2kBatchResultSlot, TileBatchError, TileDecodeJob};
use crate::DecodeSettings;

/// Parallelism each retained worker uses inside one image decode for a batch
/// of `job_count` jobs; see `with_inner_parallelism`.
#[cfg(test)]
pub(crate) fn retained_inner_parallelism(
    job_count: usize,
    options: TileBatchOptions,
) -> Result<crate::CpuDecodeParallelism, BatchInfrastructureError> {
    Ok(plan_batch(job_count, options)?.inner_parallelism)
}

/// Workers that [`run_retained_chunks`] runs at once for a batch of
/// `job_count` jobs.
pub(crate) fn retained_worker_count(
    job_count: usize,
    options: TileBatchOptions,
) -> Result<usize, BatchInfrastructureError> {
    Ok(plan_batch(job_count, options)?.worker_count)
}

/// How the jobs of a retained batch may parallelize inside one job.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RetainedInner {
    /// Never: the jobs don't decode, as in preparation. A lone worker stays
    /// on the caller's thread.
    Never,
    /// With the batch plan's parallelism.
    Planned,
    /// With the plan's parallelism, and the batch's last claims in parallel
    /// once workers start to go idle (see [`super::claim_parallelism`]).
    PlannedWithTail,
}

/// Run disjoint jobs without destroying worker-owned scratch after each call.
pub(crate) fn run_retained_chunks<J, R, F>(
    workers: &mut [BatchWorker],
    jobs: &mut [J],
    results: &mut [Option<R>],
    options: TileBatchOptions,
    decode_chunk: F,
) -> Result<(), BatchInfrastructureError>
where
    J: Send,
    R: Send,
    F: Fn(&mut BatchWorker, &mut [J], &mut [Option<R>]) -> Result<(), BatchInfrastructureError>
        + Sync,
{
    run_retained_jobs(
        workers,
        jobs,
        results,
        options,
        RetainedInner::Planned,
        decode_chunk,
    )
}

/// [`run_retained_chunks`] for jobs that never decode in parallel, such as
/// preparation.
pub(crate) fn run_retained_serial_chunks<J, R, F>(
    workers: &mut [BatchWorker],
    jobs: &mut [J],
    results: &mut [Option<R>],
    options: TileBatchOptions,
    decode_chunk: F,
) -> Result<(), BatchInfrastructureError>
where
    J: Send,
    R: Send,
    F: Fn(&mut BatchWorker, &mut [J], &mut [Option<R>]) -> Result<(), BatchInfrastructureError>
        + Sync,
{
    run_retained_jobs(
        workers,
        jobs,
        results,
        options,
        RetainedInner::Never,
        decode_chunk,
    )
}

/// Run jobs on retained workers that parallelize as `inner` says.
pub(crate) fn run_retained_jobs<J, R, F>(
    workers: &mut [BatchWorker],
    jobs: &mut [J],
    results: &mut [Option<R>],
    options: TileBatchOptions,
    inner: RetainedInner,
    decode_chunk: F,
) -> Result<(), BatchInfrastructureError>
where
    J: Send,
    R: Send,
    F: Fn(&mut BatchWorker, &mut [J], &mut [Option<R>]) -> Result<(), BatchInfrastructureError>
        + Sync,
{
    if jobs.is_empty() {
        return Ok(());
    }
    if jobs.len() != results.len() {
        return Err(BatchInfrastructureError::MissingResult {
            index: results.len().min(jobs.len()),
        });
    }
    let plan = plan_batch(jobs.len(), options)?;
    if workers.is_empty() {
        return Err(BatchInfrastructureError::WorkerSlotMissing {
            worker: 0,
            available: 0,
        });
    }
    // The plan never asks for more workers than a session retains when both
    // come from the same core count, but a session sized under a working
    // memory limit may hold fewer: fewer workers only lower concurrency.
    let worker_count = plan.worker_count.clamp(1, workers.len());
    let workers = &mut workers[..worker_count];
    let planned = match inner {
        RetainedInner::Never => crate::CpuDecodeParallelism::Serial,
        RetainedInner::Planned | RetainedInner::PlannedWithTail => plan.inner_parallelism,
    };
    let threads = BatchThreads::for_batch(worker_count, planned);
    for worker in workers.iter_mut() {
        worker.allow_inner_parallelism(threads.inner_parallel());
        worker.set_owned_inner_parallelism(plan.inner_parallelism);
        worker.set_tail_claim(false);
    }
    let result = super::dynamic::run_dynamic_with_recovery(
        workers,
        &threads,
        jobs,
        results,
        BatchWorker::reset_after_panic,
        |worker: &mut BatchWorker, claim| {
            if inner == RetainedInner::PlannedWithTail {
                let parallelism = claim_parallelism(
                    plan.inner_parallelism,
                    &claim,
                    worker_count,
                    &threads,
                    options,
                );
                worker.set_tail_claim(parallelism != plan.inner_parallelism);
                worker.set_owned_inner_parallelism(parallelism);
            }
            decode_chunk(worker, claim.jobs, claim.results)
        },
    );
    drop(threads);
    result
}

/// Decode full-tile jobs on retained workers with the one-shot path's
/// admission plan, capacity checks, and ordered result collection.
pub(crate) fn decode_retained_tiles(
    workers: &mut [BatchWorker],
    jobs: &mut [TileDecodeJob<'_, '_>],
    fmt: PixelFormat,
    options: TileBatchOptions,
    settings: DecodeSettings,
) -> Result<Vec<BatchOutcome>, TileBatchError> {
    decode_retained_jobs(workers, jobs, options, |worker, chunk, slots| {
        worker.decode_retained_tile_jobs(chunk, slots, fmt, settings)
    })
}

/// Decode jobs with `decode_chunk` on retained workers, with the one-shot
/// path's admission plan, capacity checks, and ordered result collection.
pub(crate) fn decode_retained_jobs<J, F>(
    workers: &mut [BatchWorker],
    jobs: &mut [J],
    options: TileBatchOptions,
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
    let plan = plan_batch(jobs.len(), options)?;
    let (mut results, capacity_extra) = allocate_result_slots(jobs.len())?;
    ensure_pre_execution_capacity(plan, capacity_extra)?;
    run_retained_jobs(
        workers,
        jobs,
        &mut results,
        options,
        RetainedInner::PlannedWithTail,
        decode_chunk,
    )?;
    let warning_bytes = actual_warning_owner_bytes(&results)?;
    ensure_execution_capacity(plan, capacity_extra, warning_bytes)?;
    collect_results(results)
}
