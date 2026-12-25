// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cross-image staged CPU entropy and tile execution.

use super::cpu_execute::CpuTypedDecodeJob;
use super::cpu_fast::CpuGroupFastWorkspace;
use super::cpu_prepared::{
    execute_staged_entropy_job, finish_staged_plan_samples, finish_staged_tile,
    prepare_staged_entropy_worker, prepare_staged_image, prepare_staged_tile, staged_tile_count,
};
use super::cpu_staged::{CpuEntropyOutcome, CpuStagedWorkspace, CPU_ENTROPY_IMAGES_PER_WINDOW};
use super::{
    run_retained_chunks, BatchCodecRoute, BatchInfrastructureError, BatchWorker, J2kError,
    PreparedBatchGroupRef, TileBatchOptions,
};
use crate::batch::allocation::batch_execution_cap_bytes;
use core::{ops::Range, sync::atomic::Ordering};

struct StagedWindowContext<'a> {
    group: PreparedBatchGroupRef<'a>,
    route: BatchCodecRoute,
    tile_options: TileBatchOptions,
    image_range: Range<usize>,
}

struct StagedTileJobContext<'a> {
    image_scratch: &'a [std::sync::Mutex<j2k_native::J2kDirectCpuScratch>],
    failed: &'a [core::sync::atomic::AtomicBool],
    route: BatchCodecRoute,
    window_start: usize,
    image_count: usize,
    tile_index: usize,
}

impl<'a> StagedTileJobContext<'a> {
    fn new(
        execution: &super::cpu_staged::CpuStagedExecution<'a>,
        route: BatchCodecRoute,
        window_start: usize,
        image_count: usize,
        tile_index: usize,
    ) -> Self {
        Self {
            image_scratch: execution.image_scratch,
            failed: execution.failed,
            route,
            window_start,
            image_count,
            tile_index,
        }
    }
}

fn process_staged_tile_jobs<T: Copy>(
    context: &StagedTileJobContext<'_>,
    jobs: &mut [CpuTypedDecodeJob<'_, '_, T>],
    results: &mut [Option<Result<(), J2kError>>],
    process: impl Fn(
        &CpuTypedDecodeJob<'_, '_, T>,
        &mut j2k_native::J2kDirectCpuScratch,
    ) -> Result<(), J2kError>,
) -> Result<(), BatchInfrastructureError> {
    for (job, result) in jobs.iter_mut().zip(results) {
        if result.as_ref().is_some_and(Result::is_err) {
            continue;
        }
        let scratch_index = job.slot.checked_sub(context.window_start).ok_or(
            BatchInfrastructureError::ResultIndexOutOfBounds {
                index: job.slot,
                job_count: context.image_count,
            },
        )?;
        let tile_count = match staged_tile_count(job.image, context.route) {
            Ok(count) => count,
            Err(error) => {
                context.failed[scratch_index].store(true, Ordering::Release);
                *result = Some(Err(error));
                continue;
            }
        };
        if context.tile_index >= tile_count {
            continue;
        }
        let scratch = context.image_scratch.get(scratch_index).ok_or(
            BatchInfrastructureError::ResultIndexOutOfBounds {
                index: scratch_index,
                job_count: context.image_scratch.len(),
            },
        )?;
        let mut scratch = scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Err(error) = process(job, &mut scratch) {
            context.failed[scratch_index].store(true, Ordering::Release);
            *result = Some(Err(error));
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "the staged group boundary keeps retained workers, image owners, flattened payloads, and dense output slots explicit"
)]
pub(super) fn run_staged_typed_group<T: Copy + Send>(
    workers: &mut [BatchWorker],
    group: PreparedBatchGroupRef<'_>,
    tile_options: TileBatchOptions,
    image_jobs: &mut [CpuTypedDecodeJob<'_, '_, T>],
    image_results: &mut [Option<Result<(), J2kError>>],
    flattened: &mut CpuGroupFastWorkspace,
    staged: &mut CpuStagedWorkspace,
    convert: fn(f32, u8) -> T,
) -> Result<(), BatchInfrastructureError> {
    let route = flattened
        .route()
        .ok_or(BatchInfrastructureError::MissingResult { index: 0 })?;
    // Every image of a window keeps its own whole-image scratch until the
    // window is materialized. Keep the summed planned executions within the
    // same cap the generic scheduler uses; windows run one after another.
    let window_budget = group
        .working_memory_limit
        .map_or(batch_execution_cap_bytes(), |limit| {
            batch_execution_cap_bytes().min(limit.get())
        });
    let mut window_start = 0;
    while window_start < image_jobs.len() {
        let (window_end, _) = staged_window_len(
            image_jobs[window_start..].iter().map(|job| {
                let execution = job.image.cpu_execution();
                execution
                    .plan_bytes()
                    .unwrap_or_else(|| execution.claim_bytes())
            }),
            window_budget,
        );
        let window_end = window_start + window_end;
        let window = StagedWindowContext {
            group,
            route,
            tile_options,
            image_range: Range {
                start: window_start,
                end: window_end,
            },
        };
        let tile_count = prepare_staged_window(
            workers,
            staged,
            flattened,
            &window,
            image_jobs,
            image_results,
        )?;
        execute_staged_window_tiles(
            workers,
            staged,
            flattened,
            &window,
            tile_count,
            image_jobs,
            image_results,
        )?;
        materialize_staged_window(workers, staged, &window, image_jobs, image_results, convert)?;
        window_start = window_end;
    }
    Ok(())
}

/// Images in the next staged window (at least one, at most
/// [`CPU_ENTROPY_IMAGES_PER_WINDOW`]) whose planned execution claims together
/// fit `budget`, and their summed claim, never above `budget`: one image's
/// claim is at most one worst-case decode, which the cap always admits.
fn staged_window_len(claims: impl IntoIterator<Item = usize>, budget: usize) -> (usize, usize) {
    let mut count = 0;
    let mut bytes = 0usize;
    for claim in claims.into_iter().take(CPU_ENTROPY_IMAGES_PER_WINDOW) {
        let next = bytes.saturating_add(claim);
        if count > 0 && next > budget {
            break;
        }
        count += 1;
        bytes = next;
    }
    (count, bytes.min(budget))
}

fn prepare_staged_window<T: Copy + Send>(
    workers: &mut [BatchWorker],
    staged: &mut CpuStagedWorkspace,
    flattened: &CpuGroupFastWorkspace,
    window: &StagedWindowContext<'_>,
    image_jobs: &mut [CpuTypedDecodeJob<'_, '_, T>],
    image_results: &mut [Option<Result<(), J2kError>>],
) -> Result<usize, BatchInfrastructureError> {
    let image_range = window.image_range.clone();
    let window_start = image_range.start;
    staged.prepare_window(flattened, image_range.clone())?;
    {
        let execution = staged.execution();
        run_retained_chunks(
            workers,
            &mut image_jobs[image_range.clone()],
            &mut image_results[image_range.clone()],
            window.tile_options,
            |worker, jobs, results| {
                let _ = worker.prepare_owned_decode();
                for (job, result) in jobs.iter_mut().zip(results) {
                    let scratch_index = job.slot.checked_sub(window_start).ok_or(
                        BatchInfrastructureError::ResultIndexOutOfBounds {
                            index: job.slot,
                            job_count: image_range.len(),
                        },
                    )?;
                    let scratch = execution.image_scratch.get(scratch_index).ok_or(
                        BatchInfrastructureError::ResultIndexOutOfBounds {
                            index: scratch_index,
                            job_count: execution.image_scratch.len(),
                        },
                    )?;
                    let mut scratch = scratch
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    *result = Some(prepare_staged_image(
                        job.image,
                        window.route,
                        worker,
                        &mut scratch,
                    ));
                }
                Ok(())
            },
        )?;
        for (local_index, result) in image_results[image_range.clone()].iter().enumerate() {
            if result.as_ref().is_some_and(Result::is_err) {
                execution.failed[local_index].store(true, Ordering::Release);
            }
        }
    }

    let mut tile_count = 0usize;
    let execution = staged.execution();
    for (local_index, job) in image_jobs[image_range].iter().enumerate() {
        if image_results[job.slot].as_ref().is_some_and(Result::is_err) {
            continue;
        }
        match staged_tile_count(job.image, window.route) {
            Ok(count) => tile_count = tile_count.max(count),
            Err(error) => {
                image_results[job.slot] = Some(Err(error));
                execution.failed[local_index].store(true, Ordering::Release);
            }
        }
    }
    Ok(tile_count)
}

fn execute_staged_window_tiles<T: Copy + Send>(
    workers: &mut [BatchWorker],
    staged: &mut CpuStagedWorkspace,
    flattened: &mut CpuGroupFastWorkspace,
    window: &StagedWindowContext<'_>,
    tile_count: usize,
    image_jobs: &mut [CpuTypedDecodeJob<'_, '_, T>],
    image_results: &mut [Option<Result<(), J2kError>>],
) -> Result<(), BatchInfrastructureError> {
    let image_range = window.image_range.clone();
    let window_start = image_range.start;
    for tile_index in 0..tile_count {
        run_staged_tile_window(
            workers,
            staged,
            window,
            tile_index,
            image_jobs,
            image_results,
            |job, scratch| prepare_staged_tile(job.image, window.route, tile_index, scratch),
        )?;
        staged.prepare_tile_jobs(flattened, image_range.clone(), tile_index)?;
        let entropy_job_count = execute_staged_tile_entropy(
            workers,
            window.group,
            staged,
            flattened,
            window.route,
            window.tile_options,
            window_start,
            image_range.clone(),
            image_results,
        )?;
        flattened.record_entropy_dispatch(entropy_job_count, image_range.len());
        run_staged_tile_window(
            workers,
            staged,
            window,
            tile_index,
            image_jobs,
            image_results,
            |job, scratch| {
                finish_staged_tile(
                    job.image,
                    window.route,
                    tile_index,
                    window.group.info.signed,
                    scratch,
                )
            },
        )?;
    }
    Ok(())
}

fn materialize_staged_window<T: Copy + Send>(
    workers: &mut [BatchWorker],
    staged: &mut CpuStagedWorkspace,
    window: &StagedWindowContext<'_>,
    image_jobs: &mut [CpuTypedDecodeJob<'_, '_, T>],
    image_results: &mut [Option<Result<(), J2kError>>],
    convert: fn(f32, u8) -> T,
) -> Result<(), BatchInfrastructureError> {
    let image_range = window.image_range.clone();
    let window_start = image_range.start;
    let execution = staged.execution();
    run_retained_chunks(
        workers,
        &mut image_jobs[image_range.clone()],
        &mut image_results[image_range],
        window.tile_options,
        |_worker, jobs, results| {
            for (job, result) in jobs.iter_mut().zip(results) {
                if result.as_ref().is_some_and(Result::is_err) {
                    continue;
                }
                let scratch_index = job.slot.checked_sub(window_start).ok_or(
                    BatchInfrastructureError::ResultIndexOutOfBounds {
                        index: job.slot,
                        job_count: execution.image_scratch.len(),
                    },
                )?;
                let scratch = execution.image_scratch.get(scratch_index).ok_or(
                    BatchInfrastructureError::ResultIndexOutOfBounds {
                        index: scratch_index,
                        job_count: execution.image_scratch.len(),
                    },
                )?;
                let mut scratch = scratch
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *result = Some(finish_staged_plan_samples(
                    job.image,
                    window.group.info,
                    &mut scratch,
                    job.output,
                    convert,
                ));
            }
            Ok(())
        },
    )
}

fn run_staged_tile_window<T: Copy + Send>(
    workers: &mut [BatchWorker],
    staged: &mut CpuStagedWorkspace,
    window: &StagedWindowContext<'_>,
    tile_index: usize,
    image_jobs: &mut [CpuTypedDecodeJob<'_, '_, T>],
    image_results: &mut [Option<Result<(), J2kError>>],
    process: impl Fn(
            &CpuTypedDecodeJob<'_, '_, T>,
            &mut j2k_native::J2kDirectCpuScratch,
        ) -> Result<(), J2kError>
        + Sync,
) -> Result<(), BatchInfrastructureError> {
    let image_range = window.image_range.clone();
    let execution = staged.execution();
    let context = StagedTileJobContext::new(
        &execution,
        window.route,
        image_range.start,
        image_range.len(),
        tile_index,
    );
    run_retained_chunks(
        workers,
        &mut image_jobs[image_range.clone()],
        &mut image_results[image_range.clone()],
        window.tile_options,
        |_worker, jobs, results| process_staged_tile_jobs(&context, jobs, results, &process),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the cross-image entropy boundary keeps retained workers, flattened payloads, failure flags, and indexed results explicit"
)]
fn execute_staged_tile_entropy(
    workers: &mut [BatchWorker],
    group: PreparedBatchGroupRef<'_>,
    staged: &mut CpuStagedWorkspace,
    flattened: &CpuGroupFastWorkspace,
    route: BatchCodecRoute,
    tile_options: TileBatchOptions,
    window_start: usize,
    image_range: Range<usize>,
    image_results: &mut [Option<Result<(), J2kError>>],
) -> Result<usize, BatchInfrastructureError> {
    let execution = staged.execution();
    let entropy_job_count = execution.jobs.len();
    run_retained_chunks(
        workers,
        execution.jobs,
        execution.results,
        tile_options,
        |worker, jobs, results| {
            let _ = worker.prepare_owned_decode();
            let mut workspace_ready = false;
            for (job, result) in jobs.iter_mut().zip(results) {
                let scratch_index = job.image_slot.checked_sub(window_start).ok_or(
                    BatchInfrastructureError::ResultIndexOutOfBounds {
                        index: job.image_slot,
                        job_count: image_range.len(),
                    },
                )?;
                let failed = execution.failed.get(scratch_index).ok_or(
                    BatchInfrastructureError::ResultIndexOutOfBounds {
                        index: scratch_index,
                        job_count: execution.failed.len(),
                    },
                )?;
                if failed.load(Ordering::Acquire) {
                    *result = Some(CpuEntropyOutcome::Complete);
                    continue;
                }
                let image = group.images.get(job.image_slot).ok_or(
                    BatchInfrastructureError::ResultIndexOutOfBounds {
                        index: job.image_slot,
                        job_count: group.images.len(),
                    },
                )?;
                if !workspace_ready {
                    if let Err(error) = prepare_staged_entropy_worker(image, route, worker) {
                        failed.store(true, Ordering::Release);
                        *result = Some(CpuEntropyOutcome::Error(error));
                        continue;
                    }
                    workspace_ready = true;
                }
                let scratch = execution.image_scratch.get(scratch_index).ok_or(
                    BatchInfrastructureError::ResultIndexOutOfBounds {
                        index: scratch_index,
                        job_count: execution.image_scratch.len(),
                    },
                )?;
                let mut scratch = scratch
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let outcome =
                    execute_staged_entropy_job(image, *job, flattened, worker, &mut scratch);
                drop(scratch);
                if outcome.is_err() {
                    failed.store(true, Ordering::Release);
                }
                *result = Some(match outcome {
                    Ok(()) => CpuEntropyOutcome::Complete,
                    Err(error) => CpuEntropyOutcome::Error(error),
                });
            }
            Ok(())
        },
    )?;
    let image_result_count = image_results.len();
    for (job, outcome) in execution.jobs.iter().zip(execution.results.iter_mut()) {
        let Some(CpuEntropyOutcome::Error(error)) = outcome.take() else {
            continue;
        };
        let image_result = image_results.get_mut(job.image_slot).ok_or(
            BatchInfrastructureError::ResultIndexOutOfBounds {
                index: job.image_slot,
                job_count: image_result_count,
            },
        )?;
        if image_result.as_ref().is_some_and(Result::is_ok) {
            *image_result = Some(Err(error));
        }
    }
    Ok(entropy_job_count)
}

#[cfg(test)]
mod tests {
    use super::{staged_window_len, CPU_ENTROPY_IMAGES_PER_WINDOW};

    #[test]
    fn staged_windows_fit_their_summed_plans_in_the_cap() {
        const MIB: usize = 1024 * 1024;
        // The smallest cap (four worst-case decodes) holds six images
        // planned at 330 MiB.
        assert_eq!(
            staged_window_len([330 * MIB; 8], 4 * 512 * MIB),
            (6, 6 * 330 * MIB)
        );
        // A larger cap keeps full windows.
        assert_eq!(
            staged_window_len([330 * MIB; 8], 32 * 512 * MIB),
            (CPU_ENTROPY_IMAGES_PER_WINDOW, 8 * 330 * MIB)
        );
        assert_eq!(
            staged_window_len([3 * MIB; 64], 4 * 512 * MIB),
            (CPU_ENTROPY_IMAGES_PER_WINDOW, 8 * 3 * MIB)
        );
        // A window always makes progress, and its claim stays in budget.
        assert_eq!(staged_window_len([600 * MIB], 512 * MIB), (1, 512 * MIB));
        assert_eq!(staged_window_len([], 512 * MIB), (0, 0));
    }
}
