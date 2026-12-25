// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fallible scoped scheduling over one preallocated disjoint result-slot vector.

use alloc::vec::Vec;
use std::sync::Arc;

use j2k_core::{
    tile_batch_worker_count, try_collect_ordered_batch_results_with_limits,
    BatchInfrastructureError, TileBatchOptions,
};

use super::admission::BatchAllocationBudget;
use super::allocation::{
    actual_warning_owner_bytes, batch_host_cap_bytes, capacity_extra_bytes,
    ensure_execution_capacity, ensure_pre_execution_capacity, try_vec_with_capacity,
    J2K_BATCH_METADATA_ALLOWANCE_BYTES,
};
use super::planning::{select_batch_plan, select_direct_batch_plan, BatchPlan};
use super::worker::BatchWorker;
use super::{BatchOutcome, J2kBatchResultSlot, TileBatchError};
use crate::CpuDecodeParallelism;

mod dynamic;
mod retained;

pub(crate) use self::dynamic::{
    batch_pool_threads, on_rayon_worker, run_dynamic, BatchThreads, Claim, WorkerThreads,
};
#[cfg(test)]
pub(crate) use self::retained::retained_inner_parallelism;
pub(crate) use self::retained::{
    decode_retained_jobs, decode_retained_tiles, retained_worker_count, run_retained_chunks,
    run_retained_serial_chunks,
};

pub(super) type ScopedWorkerHandle<'scope> = (
    usize,
    std::thread::ScopedJoinHandle<'scope, Result<(), BatchInfrastructureError>>,
);

/// Parallelism one claim of a batch decodes with. On a batch pool, when the
/// caller left the worker count to the codec, a claim after the first
/// `worker_count` claims that leaves fewer jobs unclaimed than there are other
/// workers parallelizes inside its decodes on the batch's pool: workers that
/// finish their current jobs find nothing left and take its work. The first
/// `worker_count` claims keep the plan's parallelism. Thus, when the batch has
/// at most one job per worker, no claim turns on extra parallelism on a busy
/// pool. Some 16-bit images still decode on their worker's thread (see
/// `J2kDecoder::late_claim_decodes_alone`). The bytes are the same either
/// way. A caller that chose the worker count keeps every decode on its
/// worker's thread, and a batch whose threads may not parallelize (see
/// [`BatchThreads::for_batch`]) decodes serially.
pub(crate) fn claim_parallelism<J, R>(
    plan_parallelism: CpuDecodeParallelism,
    claim: &Claim<'_, J, R>,
    worker_count: usize,
    threads: &BatchThreads,
    options: TileBatchOptions,
) -> CpuDecodeParallelism {
    if !threads.inner_parallel() {
        CpuDecodeParallelism::Serial
    } else if threads.kind() == WorkerThreads::Pool
        && options.workers.is_none()
        && claim.index >= worker_count
        && claim.unclaimed.saturating_add(1) < worker_count
    {
        CpuDecodeParallelism::Auto
    } else {
        plan_parallelism
    }
}

#[cfg(test)]
pub(super) fn decode_batch<J, F>(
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
    let results = run_chunks_scoped(jobs, plan, options, None, decode_chunk)?;
    collect_results(results)
}

pub(super) fn plan_direct_batch(
    job_count: usize,
    options: TileBatchOptions,
) -> Result<BatchPlan, BatchInfrastructureError> {
    let available = available_tile_batch_workers();
    let desired_workers = tile_batch_worker_count(job_count, options, available);
    let plan = select_direct_batch_plan(job_count, desired_workers)?;
    Ok(with_inner_parallelism(plan, job_count, options, available))
}

pub(super) fn plan_batch(
    job_count: usize,
    options: TileBatchOptions,
) -> Result<BatchPlan, BatchInfrastructureError> {
    let available = available_tile_batch_workers();
    let desired_workers = tile_batch_worker_count(job_count, options, available);
    let plan = select_batch_plan(job_count, desired_workers)?;
    Ok(with_inner_parallelism(plan, job_count, options, available))
}

/// A lone job always may parallelize internally, whatever the worker count.
/// Otherwise, when the caller left the worker count to the codec and memory
/// admission granted fewer workers than the host has threads, each worker
/// spreads one decode's code blocks and wavelet bands over the shared pool so
/// the remaining cores work too. An explicit worker count keeps every decode
/// of a multi-job batch on its worker's thread.
fn with_inner_parallelism(
    mut plan: BatchPlan,
    job_count: usize,
    options: TileBatchOptions,
    available_workers: usize,
) -> BatchPlan {
    plan.inner_parallelism =
        if job_count <= 1 || (options.workers.is_none() && plan.worker_count < available_workers) {
            CpuDecodeParallelism::Auto
        } else {
            CpuDecodeParallelism::Serial
        };
    plan
}

/// Decode `jobs` on fresh workers, which are dropped before the results are
/// returned. Workers with an `allocation_budget` may wait for memory
/// admission, so they run on spawned threads of their own.
pub(super) fn run_chunks_scoped<J, F>(
    jobs: &mut [J],
    plan: BatchPlan,
    options: TileBatchOptions,
    allocation_budget: Option<&Arc<BatchAllocationBudget>>,
    decode_chunk: F,
) -> Result<Vec<J2kBatchResultSlot>, BatchInfrastructureError>
where
    J: Send,
    F: Fn(
            &mut BatchWorker,
            &mut [J],
            &mut [J2kBatchResultSlot],
        ) -> Result<(), BatchInfrastructureError>
        + Sync,
{
    let (mut results, result_capacity_extra) = allocate_result_slots(jobs.len())?;
    ensure_pre_execution_capacity(plan, result_capacity_extra)?;

    let mut workers =
        try_vec_with_capacity::<BatchWorker>(plan.worker_count, "J2K batch worker contexts")?;
    let worker_capacity_extra =
        capacity_extra_bytes(plan.worker_count, &workers, "J2K batch worker contexts")?;
    let capacity_extra = result_capacity_extra
        .checked_add(worker_capacity_extra)
        .ok_or(BatchInfrastructureError::AllocationTooLarge {
            what: "J2K scheduler capacity",
            requested: usize::MAX,
            cap: J2K_BATCH_METADATA_ALLOWANCE_BYTES,
        })?;
    ensure_pre_execution_capacity(plan, capacity_extra)?;
    let threads = if allocation_budget.is_some() {
        BatchThreads::spawned(plan.inner_parallelism)
    } else {
        BatchThreads::for_batch(plan.worker_count, plan.inner_parallelism)
    };
    workers.resize_with(plan.worker_count, || {
        let mut worker = BatchWorker::new(plan.inner_parallelism, allocation_budget.cloned());
        worker.allow_inner_parallelism(threads.inner_parallel());
        worker.set_inner_pool(threads.inner_pool());
        worker
    });
    let worker_count = plan.worker_count;
    let decode_result = run_dynamic(
        &mut workers,
        &threads,
        jobs,
        &mut results,
        |worker: &mut BatchWorker, claim| {
            worker.set_owned_inner_parallelism(claim_parallelism(
                plan.inner_parallelism,
                &claim,
                worker_count,
                &threads,
                options,
            ));
            decode_chunk(worker, claim.jobs, claim.results)
        },
    );
    // Worker contexts and both scratch owners end before collection, and
    // before the leased pool goes back for another batch.
    drop(workers);
    drop(threads);
    decode_result?;

    let warning_bytes = actual_warning_owner_bytes(&results)?;
    ensure_execution_capacity(plan, capacity_extra, warning_bytes)?;
    Ok(results)
}

pub(super) fn collect_results(
    results: Vec<J2kBatchResultSlot>,
) -> Result<Vec<BatchOutcome>, TileBatchError> {
    let job_count = results.len();
    let warning_bytes = actual_warning_owner_bytes(&results)?;
    // Native claims, direct plans, workers, and scoped handles are no longer
    // live here. The shared collector therefore receives only the actual deep
    // warning ownership retained beside the source and ordered vectors.
    try_collect_ordered_batch_results_with_limits(
        job_count,
        results,
        warning_bytes,
        batch_host_cap_bytes(),
        warning_bytes,
        J2K_BATCH_METADATA_ALLOWANCE_BYTES,
    )
}

fn allocate_result_slots(
    job_count: usize,
) -> Result<(Vec<J2kBatchResultSlot>, usize), BatchInfrastructureError> {
    let mut results = try_vec_with_capacity(job_count, "J2K ordered worker result slots")?;
    let capacity_extra =
        capacity_extra_bytes(job_count, &results, "J2K ordered worker result slots")?;
    results.resize_with(job_count, || None);
    Ok((results, capacity_extra))
}

/// Workers a batch that leaves the worker count to the codec may use: the
/// size of a batch pool. Retained worker sets are sized from the same
/// count, and the global Rayon pool is never touched for it.
fn available_tile_batch_workers() -> usize {
    batch_pool_threads()
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroUsize;

    use super::*;

    #[test]
    fn lone_job_parallelizes_internally_and_explicit_workers_keep_batches_serial() {
        for workers in [1, 4] {
            let options = TileBatchOptions {
                workers: NonZeroUsize::new(workers),
            };
            let lone =
                with_inner_parallelism(select_batch_plan(1, workers).unwrap(), 1, options, 16);
            assert_eq!(lone.inner_parallelism, CpuDecodeParallelism::Auto);
            let batch =
                with_inner_parallelism(select_batch_plan(8, workers).unwrap(), 8, options, 16);
            assert_eq!(batch.inner_parallelism, CpuDecodeParallelism::Serial);
        }
        for job_count in [1, 8] {
            let plan = select_batch_plan(job_count, 4).unwrap();
            let automatic =
                with_inner_parallelism(plan, job_count, TileBatchOptions::default(), 16);
            assert_eq!(automatic.inner_parallelism, CpuDecodeParallelism::Auto);
        }
    }

    #[test]
    fn only_claims_after_the_first_worker_count_may_parallelize_the_tail() {
        let workers = 4;
        let threads = BatchThreads::on_pool(
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .expect("test pool"),
        );
        let parallelism = |index: usize, unclaimed: usize, options: TileBatchOptions| {
            let (mut jobs, mut results) = ([0_u8], [None::<u8>]);
            let claim = Claim {
                start: index,
                jobs: &mut jobs,
                results: &mut results,
                unclaimed,
                index,
            };
            claim_parallelism(
                CpuDecodeParallelism::Serial,
                &claim,
                workers,
                &threads,
                options,
            )
        };
        let automatic = TileBatchOptions::default();
        // Four jobs on four workers: every claim index is below the worker
        // count, so no claim turns on extra parallelism.
        for index in 0..workers {
            assert_eq!(
                parallelism(index, workers - 1 - index, automatic),
                CpuDecodeParallelism::Serial,
                "initial claim {index}"
            );
        }
        // Nine jobs: claims 4 and 5 leave at least a job for each of the
        // three other workers; claims 6 to 8 leave idle workers to help.
        assert_eq!(parallelism(4, 4, automatic), CpuDecodeParallelism::Serial);
        assert_eq!(parallelism(5, 3, automatic), CpuDecodeParallelism::Serial);
        for index in 6..9 {
            assert_eq!(
                parallelism(index, 8 - index, automatic),
                CpuDecodeParallelism::Auto,
                "claim {index} of the tail"
            );
        }
        // A caller that chose the worker count keeps every decode serial.
        let chosen = TileBatchOptions::new(NonZeroUsize::new(workers));
        assert_eq!(parallelism(8, 0, chosen), CpuDecodeParallelism::Serial);
    }

    #[test]
    fn empty_batch_is_allocation_free() {
        let mut jobs: [u8; 0] = [];
        let outcomes = decode_batch(&mut jobs, TileBatchOptions::default(), |_, _, _| Ok(()))
            .expect("empty batch");
        assert!(outcomes.is_empty(), "{outcomes:?}");
    }

    #[test]
    fn parallel_panic_is_reported_after_claimed_jobs_finish() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for workers in [2, 4] {
            let options = TileBatchOptions::new(NonZeroUsize::new(workers));
            for budget in [None, Some(BatchAllocationBudget::with_baseline(0).unwrap())] {
                let spawned = budget.is_some();
                let completed = AtomicUsize::new(0);
                let mut jobs = [0, 1, 2, 3, 4, 5, 6, 7];
                let plan = select_batch_plan(jobs.len(), workers).unwrap();
                let error =
                    run_chunks_scoped(&mut jobs, plan, options, budget.as_ref(), |_, jobs, _| {
                        assert!(!jobs.contains(&5), "job 5 panics");
                        completed.fetch_add(jobs.len(), Ordering::SeqCst);
                        Ok(())
                    })
                    .unwrap_err();
                assert!(
                    matches!(error, BatchInfrastructureError::WorkerPanicked { worker } if worker < workers),
                    "{error:?}"
                );
                // Claims follow input order: jobs before the panic all ran.
                assert!(completed.load(Ordering::SeqCst) >= 5, "spawned: {spawned}");
            }
        }
    }
}
