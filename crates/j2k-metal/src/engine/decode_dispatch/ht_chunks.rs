// SPDX-License-Identifier: MIT OR Apache-2.0

mod execution;
mod mapped;
mod prepared;

#[cfg(test)]
mod tests;

use core::{mem::size_of, num::NonZeroUsize};

use j2k_core::{
    plan_ht_gpu_job_chunks, HtGpuJobChunkLimits, HtGpuJobChunkPlan, HtGpuJobChunkPlanError,
    HtGpuJobChunkRequest, HtGpuJobPassBucket,
};
use j2k_native::HtCodeBlockPayloadRanges;

use std::sync::{Arc, OnceLock};

use super::{Error, J2kHtCleanupBatchJob};
use crate::engine::{PreparedHtExecutionOwner, PreparedHtPayloadSource};

#[derive(Clone, Copy)]
pub(in crate::engine) struct HtOutput<'a> {
    pub(in crate::engine) buffer: &'a crate::metal_types::Buffer,
    pub(in crate::engine) words: usize,
    /// Zero for f32, a width for the final details only, or `u32::MAX`
    /// for all bands and intermediate 5/3 planes stored as signed pairs.
    pub(in crate::engine) packed_detail_width: u32,
}

pub(in crate::engine) use execution::{
    encode_metal_ht_batches_in_encoder, encode_metal_ht_batches_with_zero_layouts_in_encoder,
    encode_repeated_metal_ht_batch_in_command_buffer,
};
pub(in crate::engine) use prepared::cache::{
    prepared_metal_ht_execution, PreparedMetalHtExecutionCache,
};

const MAX_METAL_HT_JOBS_PER_CHUNK: usize = 16_384;
const MAX_METAL_HT_PAYLOAD_BYTES_PER_CHUNK: usize = 64 * 1024 * 1024;
const MAX_METAL_HT_DESCRIPTOR_BYTES_PER_CHUNK: usize =
    MAX_METAL_HT_JOBS_PER_CHUNK * size_of::<J2kHtCleanupBatchJob>();

#[derive(Clone, Copy)]
pub(in crate::engine) struct HtBatchInput<'a> {
    pub(in crate::engine) source_index: usize,
    pub(in crate::engine) payload: HtPayloadSource<'a>,
    pub(in crate::engine) jobs: &'a [J2kHtCleanupBatchJob],
    pub(in crate::engine) output_base: usize,
    pub(in crate::engine) execution_owner: &'a Arc<PreparedHtExecutionOwner>,
}

/// The coefficient arena of one batch input: `extent` words from its
/// `output_base`, of which only `uncovered` rectangles (relative to the base)
/// are left unwritten by its jobs.
#[derive(Clone, Copy)]
pub(in crate::engine) struct HtZeroLayout<'a> {
    pub(in crate::engine) extent: usize,
    pub(in crate::engine) uncovered: &'a [crate::engine::abi::J2kZeroRect],
}

#[derive(Clone, Copy)]
pub(in crate::engine) enum HtPayloadSource<'a> {
    Contiguous(&'a [u8]),
    Referenced {
        input: &'a Arc<[u8]>,
        ranges: &'a [HtCodeBlockPayloadRanges],
    },
}

impl PreparedHtPayloadSource {
    pub(in crate::engine) fn as_ht_payload_source(&self) -> HtPayloadSource<'_> {
        match self {
            Self::Contiguous(data) => HtPayloadSource::Contiguous(data),
            Self::Referenced { input, ranges } => HtPayloadSource::Referenced { input, ranges },
        }
    }
}

#[derive(Clone, Copy)]
struct FlattenedHtJob<'a> {
    source_index: usize,
    cleanup_tail: &'a [u8],
    refinement: &'a [u8],
    job: &'a J2kHtCleanupBatchJob,
    output_base: usize,
}

pub(in crate::engine) struct MetalHtChunkPlan<'a> {
    jobs: Vec<FlattenedHtJob<'a>>,
    plan: HtGpuJobChunkPlan,
}

#[cfg(test)]
pub(in crate::engine) struct PackedMetalHtChunk {
    pub(in crate::engine) bucket: HtGpuJobPassBucket,
    pub(in crate::engine) coded_data: Vec<u8>,
    pub(in crate::engine) jobs: Vec<J2kHtCleanupBatchJob>,
    pub(in crate::engine) source_indices: Vec<usize>,
}

pub(in crate::engine) struct PackedMetalHtChunkJobs {
    pub(in crate::engine) bucket: HtGpuJobPassBucket,
    pub(in crate::engine) jobs: Vec<J2kHtCleanupBatchJob>,
    pub(in crate::engine) source_indices: Vec<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::engine) enum MetalHtPipelineKind {
    CleanupOnly,
    SigProp,
    MagRef,
}

pub(in crate::engine) const fn metal_ht_pipeline_kind_for_bucket(
    bucket: HtGpuJobPassBucket,
) -> MetalHtPipelineKind {
    match bucket {
        HtGpuJobPassBucket::CleanupOnly => MetalHtPipelineKind::CleanupOnly,
        HtGpuJobPassBucket::SigProp => MetalHtPipelineKind::SigProp,
        HtGpuJobPassBucket::MagRef => MetalHtPipelineKind::MagRef,
    }
}

struct PackedMetalHtChunkOwners {
    #[cfg(test)]
    coded_data: Vec<u8>,
    jobs: Vec<J2kHtCleanupBatchJob>,
    source_indices: Vec<usize>,
}

fn allocate_packed_metal_ht_chunk(
    payload_bytes: usize,
    job_count: usize,
    mut budget: crate::batch_allocation::BatchMetadataBudget,
) -> Result<PackedMetalHtChunkOwners, Error> {
    budget.preflight(&[
        crate::batch_allocation::BatchMetadataRequest::of::<u8>(payload_bytes),
        crate::batch_allocation::BatchMetadataRequest::of::<J2kHtCleanupBatchJob>(job_count),
        crate::batch_allocation::BatchMetadataRequest::of::<usize>(job_count),
    ])?;
    Ok(PackedMetalHtChunkOwners {
        #[cfg(test)]
        coded_data: budget.try_vec(payload_bytes, "HTJ2K Metal packed chunk payload")?,
        jobs: budget.try_vec(job_count, "HTJ2K Metal packed chunk jobs")?,
        source_indices: budget.try_vec(job_count, "HTJ2K Metal packed chunk source indices")?,
    })
}

pub(in crate::engine) fn default_metal_ht_chunk_limits() -> HtGpuJobChunkLimits {
    HtGpuJobChunkLimits::new(
        NonZeroUsize::new(MAX_METAL_HT_JOBS_PER_CHUNK).unwrap_or(NonZeroUsize::MIN),
        MAX_METAL_HT_PAYLOAD_BYTES_PER_CHUNK,
        MAX_METAL_HT_DESCRIPTOR_BYTES_PER_CHUNK,
    )
}

pub(in crate::engine) fn plan_metal_ht_chunks<'a>(
    batches: &[HtBatchInput<'a>],
    limits: HtGpuJobChunkLimits,
) -> Result<MetalHtChunkPlan<'a>, Error> {
    let job_count = crate::batch_allocation::checked_count_sum(
        batches.iter().map(|batch| batch.jobs.len()),
        "HTJ2K Metal chunk planning jobs",
    )?;
    let mut budget =
        crate::batch_allocation::BatchMetadataBudget::new("HTJ2K Metal chunk planning metadata");
    let mut jobs = budget.try_vec(job_count, "HTJ2K Metal flattened chunk jobs")?;
    let mut requests = budget.try_vec(job_count, "HTJ2K Metal chunk planner requests")?;

    for batch in batches {
        if let HtPayloadSource::Referenced { ranges, .. } = batch.payload {
            if ranges.len() != batch.jobs.len() {
                return Err(Error::MetalStateInvariant {
                    state: "HTJ2K Metal referenced batch input",
                    reason: "payload range count does not match job count",
                });
            }
        }
        for (job_index, job) in batch.jobs.iter().enumerate() {
            let coding_passes =
                u8::try_from(job.number_of_coding_passes).map_err(|_| Error::MetalKernel {
                    message: format!(
                        "HTJ2K Metal source {} job coding-pass count {} exceeds u8",
                        batch.source_index, job.number_of_coding_passes
                    ),
                })?;
            let payload_bytes = usize::try_from(job.coded_len).map_err(|_| Error::MetalKernel {
                message: format!(
                    "HTJ2K Metal source {} job payload length exceeds usize",
                    batch.source_index
                ),
            })?;
            requests.push(HtGpuJobChunkRequest::new(
                batch.source_index,
                coding_passes,
                payload_bytes,
                size_of::<J2kHtCleanupBatchJob>(),
            ));
            let (cleanup_tail, refinement) = match batch.payload {
                HtPayloadSource::Contiguous(coded_data) => {
                    let start = job.coded_offset as usize;
                    let end =
                        start
                            .checked_add(payload_bytes)
                            .ok_or_else(|| Error::MetalKernel {
                                message: format!(
                                    "HTJ2K Metal source {} coded payload range overflow",
                                    batch.source_index
                                ),
                            })?;
                    coded_data
                        .get(start..end)
                        .ok_or_else(|| Error::MetalKernel {
                            message: format!(
                                "HTJ2K Metal source {} coded payload range exceeds its input arena",
                                batch.source_index
                            ),
                        })?;
                    (&coded_data[start..], &[][..])
                }
                HtPayloadSource::Referenced { input, ranges } => {
                    let ranges = *ranges.get(job_index).ok_or(Error::MetalStateInvariant {
                        state: "HTJ2K Metal referenced batch input",
                        reason: "payload range index is outside the retained table",
                    })?;
                    referenced_ht_payload(batch.source_index, input, ranges, job)?
                }
            };
            jobs.push(FlattenedHtJob {
                source_index: batch.source_index,
                cleanup_tail,
                refinement,
                job,
                output_base: batch.output_base,
            });
        }
    }

    let plan = plan_ht_gpu_job_chunks(&requests, limits).map_err(chunk_plan_error)?;
    Ok(MetalHtChunkPlan { jobs, plan })
}

impl MetalHtChunkPlan<'_> {
    fn chunk(
        &self,
        index: usize,
    ) -> Result<(j2k_core::HtGpuJobChunk, &[j2k_core::HtGpuJobChunkEntry]), Error> {
        let chunk = self
            .plan
            .chunks()
            .get(index)
            .copied()
            .ok_or(Error::MetalStateInvariant {
                state: "HTJ2K Metal chunk plan",
                reason: "requested chunk index is outside the planned range",
            })?;
        let entries = self
            .plan
            .chunk_entries(index)
            .ok_or(Error::MetalStateInvariant {
                state: "HTJ2K Metal chunk plan",
                reason: "chunk entry range is outside the flattened job table",
            })?;
        Ok((chunk, entries))
    }

    #[cfg(target_os = "macos")]
    pub(in crate::engine) fn pack_chunk_into_buffer(
        &self,
        chunk_index: usize,
        inputs: crate::engine::HtInputAllocator<'_>,
    ) -> Result<(PackedMetalHtChunkJobs, super::Buffer), Error> {
        let (chunk, entries) = self.chunk(chunk_index)?;
        let PackedMetalHtChunkOwners {
            mut jobs,
            mut source_indices,
            ..
        } = allocate_packed_metal_ht_chunk(
            0,
            chunk.job_count(),
            crate::batch_allocation::BatchMetadataBudget::new("HTJ2K Metal packed chunk metadata"),
        )?;
        let buffer = inputs.shared_buffer(chunk.payload_bytes().max(1))?;
        // SAFETY: This fresh buffer has no other owner or GPU binding until packing returns.
        unsafe {
            j2k_metal_support::with_checked_buffer_slice_mut::<u8, _>(
                &buffer,
                0,
                chunk.payload_bytes(),
                |payload| self.pack_entries(entries, payload, &mut jobs, &mut source_indices),
            )
        }
        .map_err(|error| Error::MetalKernel {
            message: format!("HTJ2K Metal packed payload write: {error}"),
        })??;
        Ok((
            PackedMetalHtChunkJobs {
                bucket: chunk.bucket(),
                jobs,
                source_indices,
            },
            buffer,
        ))
    }

    pub(in crate::engine) fn chunk_count(&self) -> usize {
        self.plan.chunks().len()
    }

    pub(in crate::engine) fn job_count(&self) -> usize {
        self.jobs.len()
    }

    #[cfg(test)]
    pub(in crate::engine) fn pack_chunk(
        &self,
        chunk_index: usize,
    ) -> Result<PackedMetalHtChunk, Error> {
        let (chunk, entries) = self.chunk(chunk_index)?;
        let PackedMetalHtChunkOwners {
            mut coded_data,
            mut jobs,
            mut source_indices,
        } = allocate_packed_metal_ht_chunk(
            chunk.payload_bytes(),
            chunk.job_count(),
            crate::batch_allocation::BatchMetadataBudget::new("HTJ2K Metal packed chunk metadata"),
        )?;
        coded_data.resize(chunk.payload_bytes(), 0);
        self.pack_entries(entries, &mut coded_data, &mut jobs, &mut source_indices)?;
        Ok(PackedMetalHtChunk {
            bucket: chunk.bucket(),
            coded_data,
            jobs,
            source_indices,
        })
    }

    fn pack_entries(
        &self,
        entries: &[j2k_core::HtGpuJobChunkEntry],
        payload: &mut [u8],
        jobs: &mut Vec<J2kHtCleanupBatchJob>,
        source_indices: &mut Vec<usize>,
    ) -> Result<(), Error> {
        let mut len = 0;
        for entry in entries {
            let flattened = self.job(*entry)?;
            let adjusted = adjusted_job(flattened, len)?;
            len = len
                .checked_add(adjusted.coded_len as usize)
                .ok_or(PAYLOAD_MISMATCH)?;
            jobs.push(adjusted);
            source_indices.push(flattened.source_index);
        }
        if len != payload.len()
            || jobs.len() != entries.len()
            || source_indices.len() != entries.len()
        {
            return Err(PAYLOAD_MISMATCH);
        }
        // WHY: Packing holds the cache lock. Shared Rayon workers may be blocked on it.
        if payload.len() >= PARALLEL_PAYLOAD_BYTES
            && jobs.len() > 1
            && rayon::current_thread_index().is_none()
        {
            static COPIERS: OnceLock<Result<rayon::ThreadPool, rayon::ThreadPoolBuildError>> =
                OnceLock::new();
            let pool = COPIERS
                .get_or_init(|| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(rayon::current_num_threads().min(8))
                        .build()
                })
                .as_ref()
                .map_err(|error| Error::MetalKernel {
                    message: format!("HTJ2K Metal payload workers: {error}"),
                })?;
            return pool.install(|| self.write_payload(entries, jobs, payload));
        }
        self.copy_entries(entries, payload)
    }

    fn job(&self, entry: j2k_core::HtGpuJobChunkEntry) -> Result<&FlattenedHtJob<'_>, Error> {
        let job = self
            .jobs
            .get(entry.original_job_index())
            .ok_or(Error::MetalStateInvariant {
                state: "HTJ2K Metal chunk plan",
                reason: "planned job index is outside the flattened job table",
            })?;
        if job.source_index != entry.source_index() {
            return Err(Error::MetalStateInvariant {
                state: "HTJ2K Metal chunk plan",
                reason: "planned source identity does not match the flattened job",
            });
        }
        Ok(job)
    }

    fn write_payload(
        &self,
        entries: &[j2k_core::HtGpuJobChunkEntry],
        jobs: &[J2kHtCleanupBatchJob],
        payload: &mut [u8],
    ) -> Result<(), Error> {
        if payload.len() >= PARALLEL_PAYLOAD_BYTES && jobs.len() > 1 {
            let mid = jobs.len() / 2;
            let split = jobs[mid]
                .coded_offset
                .checked_sub(jobs[0].coded_offset)
                .ok_or(PAYLOAD_MISMATCH)? as usize;
            let (a, b) = payload
                .split_at_mut_checked(split)
                .ok_or(PAYLOAD_MISMATCH)?;
            let (left, right) = rayon::join(
                || self.write_payload(&entries[..mid], &jobs[..mid], a),
                || self.write_payload(&entries[mid..], &jobs[mid..], b),
            );
            return left.and(right);
        }
        self.copy_entries(entries, payload)
    }

    fn copy_entries(
        &self,
        entries: &[j2k_core::HtGpuJobChunkEntry],
        mut payload: &mut [u8],
    ) -> Result<(), Error> {
        let mut entries = entries.iter().peekable();
        while let Some(&entry) = entries.next() {
            let job = self.job(entry)?;
            let mut len = (job.job.coded_len as usize)
                .checked_sub(job.refinement.len())
                .ok_or(PAYLOAD_MISMATCH)?;
            if job.refinement.is_empty() {
                while let Some(&&next) = entries.peek() {
                    let next = self.job(next)?;
                    // WHY: Matching the whole suffix keeps a run inside one
                    // input even when two allocations are adjacent.
                    let tail = job.cleanup_tail.get(len..).ok_or(PAYLOAD_MISMATCH)?;
                    if !next.refinement.is_empty() || !std::ptr::eq(tail, next.cleanup_tail) {
                        break;
                    }
                    len = len
                        .checked_add(next.job.coded_len as usize)
                        .ok_or(PAYLOAD_MISMATCH)?;
                    entries.next();
                }
            }
            let cleanup = job.cleanup_tail.get(..len).ok_or(PAYLOAD_MISMATCH)?;
            for bytes in [cleanup, job.refinement] {
                let (target, rest) = payload
                    .split_at_mut_checked(bytes.len())
                    .ok_or(PAYLOAD_MISMATCH)?;
                target.copy_from_slice(bytes);
                payload = rest;
            }
        }
        if !payload.is_empty() {
            return Err(PAYLOAD_MISMATCH);
        }
        Ok(())
    }
}

const PARALLEL_PAYLOAD_BYTES: usize = 4 << 20;

const PAYLOAD_MISMATCH: Error = Error::MetalStateInvariant {
    state: "HTJ2K Metal packed chunk",
    reason: "packed arena lengths do not match the shared chunk plan",
};

fn adjusted_job(
    flattened: &FlattenedHtJob<'_>,
    offset: usize,
) -> Result<J2kHtCleanupBatchJob, Error> {
    let mut adjusted = *flattened.job;
    adjusted.coded_offset = u32::try_from(offset).map_err(|_| Error::MetalKernel {
        message: "HTJ2K Metal packed chunk payload exceeds u32".to_string(),
    })?;
    let output_base = u32::try_from(flattened.output_base).map_err(|_| Error::MetalKernel {
        message: format!(
            "HTJ2K Metal source {} output base exceeds u32",
            flattened.source_index
        ),
    })?;
    adjusted.output_offset = adjusted
        .output_offset
        .checked_add(output_base)
        .ok_or_else(|| Error::MetalKernel {
            message: format!(
                "HTJ2K Metal source {} output offset overflow",
                flattened.source_index
            ),
        })?;
    Ok(adjusted)
}

fn referenced_ht_payload<'a>(
    source_index: usize,
    input: &'a [u8],
    ranges: HtCodeBlockPayloadRanges,
    job: &J2kHtCleanupBatchJob,
) -> Result<(&'a [u8], &'a [u8]), Error> {
    referenced_payload_slice(source_index, input, ranges.cleanup)?;
    let refinement = match ranges.refinement {
        Some(range) => referenced_payload_slice(source_index, input, range)?,
        None => &[],
    };
    let refinement_len = refinement.len();
    let coded_len = ranges
        .cleanup
        .length
        .checked_add(refinement_len)
        .ok_or_else(|| Error::MetalKernel {
            message: format!(
                "HTJ2K Metal source {source_index} referenced payload length overflow"
            ),
        })?;
    if usize::try_from(job.cleanup_length).ok() != Some(ranges.cleanup.length)
        || usize::try_from(job.refinement_length).ok() != Some(refinement_len)
        || usize::try_from(job.coded_len).ok() != Some(coded_len)
    {
        return Err(Error::MetalKernel {
            message: format!(
                "HTJ2K Metal source {source_index} referenced payload lengths do not match its job"
            ),
        });
    }
    Ok((&input[ranges.cleanup.offset..], refinement))
}

fn referenced_payload_slice(
    source_index: usize,
    input: &[u8],
    range: j2k_native::J2kCodestreamRange,
) -> Result<&[u8], Error> {
    let end = range.end().ok_or_else(|| Error::MetalKernel {
        message: format!("HTJ2K Metal source {source_index} referenced payload range overflow"),
    })?;
    input
        .get(range.offset..end)
        .ok_or_else(|| Error::MetalKernel {
            message: format!(
                "HTJ2K Metal source {source_index} referenced payload range exceeds retained input"
            ),
        })
}

fn chunk_plan_error(source: HtGpuJobChunkPlanError) -> Error {
    match source {
        HtGpuJobChunkPlanError::BatchInfrastructure(source) => Error::BatchInfrastructure(source),
        _ => Error::MetalKernel {
            message: format!("HTJ2K Metal chunk planning failed: {source}"),
        },
    }
}
