// SPDX-License-Identifier: MIT OR Apache-2.0

pub(super) mod cache;

use crate::metal_types::Buffer;
use j2k_core::HtGpuJobChunkLimits;

use super::{
    execution::validate_pass_homogeneous_jobs, mapped::MappedInput, HtBatchInput,
    J2kHtCleanupBatchJob, PackedMetalHtChunkJobs,
};
use crate::engine::Error;

pub(in crate::engine) struct PreparedMetalHtExecution {
    chunks: Vec<PreparedMetalHtChunk>,
    job_count: usize,
}

pub(in crate::engine) struct PreparedMetalHtChunk {
    pub(in crate::engine) bucket: j2k_core::HtGpuJobPassBucket,
    jobs: Vec<J2kHtCleanupBatchJob>,
    pub(in crate::engine) source_indices: Vec<usize>,
    pub(in crate::engine) coded_buffer: Buffer,
    pub(super) pages: Vec<MappedInput>,
    pub(in crate::engine) jobs_buffer: Buffer,
}

#[expect(
    clippy::non_send_fields_in_send_ty,
    reason = "the retained MTLBuffers are read-only after construction, as the SAFETY comment states"
)]
// SAFETY: A prepared execution is immutable after construction. Its host
// arenas are read-only, and shaders only read its Metal buffers. The coded and
// job buffers are bound. The input pages are reached by GPU address and
// declared read-only with `useResource`. Each submission owns separate
// writable outputs. The page deallocator owns only an Arc<[u8]>, so the last
// reference may drop on any thread.
unsafe impl Send for PreparedMetalHtExecution {}
// SAFETY: Concurrent readers cannot mutate the host arenas or retained buffers
// through this type. The input pages alias caller-shared bytes that stay
// immutable behind their Arc. All GPU writes target per-submission storage.
unsafe impl Sync for PreparedMetalHtExecution {}

impl PreparedMetalHtExecution {
    fn prepare(
        inputs: crate::engine::HtInputAllocator<'_>,
        batches: &[HtBatchInput<'_>],
        limits: HtGpuJobChunkLimits,
    ) -> Result<Self, Error> {
        let plan = super::plan_metal_ht_chunks(batches, limits)?;
        let mut chunks = Vec::new();
        chunks
            .try_reserve_exact(plan.chunk_count())
            .map_err(|source| Error::PreparedPlanCacheAllocation {
                context: "J2K Metal prepared HT execution chunks",
                source,
            })?;
        for chunk_index in 0..plan.chunk_count() {
            let (packed, coded_buffer, pages) =
                if let Some(mapped) = plan.mapped(batches, inputs)? {
                    (mapped.packed, mapped.coded, mapped.pages)
                } else {
                    let (packed, coded) = plan.pack_chunk_into_buffer(chunk_index, inputs)?;
                    (packed, coded, Vec::new())
                };
            validate_pass_homogeneous_jobs(packed.bucket, &packed.jobs)?;
            #[cfg(test)]
            crate::engine::test_counters::record_ht_immutable_payload_upload();
            #[cfg(test)]
            crate::engine::test_counters::record_ht_immutable_job_upload();
            let jobs_buffer = inputs.copied_slice(&packed.jobs)?;
            chunks.push(PreparedMetalHtChunk::new(
                packed,
                coded_buffer,
                jobs_buffer,
                pages,
            ));
        }
        Ok(Self {
            chunks,
            job_count: plan.job_count(),
        })
    }

    pub(in crate::engine) fn chunks(&self) -> &[PreparedMetalHtChunk] {
        &self.chunks
    }

    pub(in crate::engine) const fn job_count(&self) -> usize {
        self.job_count
    }
}

impl PreparedMetalHtChunk {
    fn new(
        packed: PackedMetalHtChunkJobs,
        coded_buffer: Buffer,
        jobs_buffer: Buffer,
        pages: Vec<MappedInput>,
    ) -> Self {
        Self {
            bucket: packed.bucket,
            jobs: packed.jobs,
            source_indices: packed.source_indices,
            coded_buffer,
            jobs_buffer,
            pages,
        }
    }

    pub(in crate::engine) fn job_count(&self) -> usize {
        self.jobs.len()
    }
}
