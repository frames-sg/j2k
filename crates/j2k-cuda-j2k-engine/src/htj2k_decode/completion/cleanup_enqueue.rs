// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    allocation::HostPhaseBudget,
    bytes::{htj2k_cleanup_multi_jobs_as_bytes, htj2k_statuses_byte_len},
    error::CudaError,
    execution::{CudaExecutionStats, CudaLaunchMode},
    memory::{pooled_device_buffer, CudaBufferPool},
};

use super::super::{
    context_validation::validate_cleanup_context,
    launch::cleanup_scratch,
    planning::{
        htj2k_cleanup_multi_kernel_jobs_with_live_host_bytes,
        htj2k_decode_multi_cleanup_dequant_route_for_jobs, htj2k_decode_multi_route_for_jobs,
        Htj2kMultiDecodeRoute,
    },
    queued::CudaQueuedHtj2kCleanup,
    status_group::CudaQueuedHtj2kCleanupGroup,
    types::{
        htj2k_decode_kernel_tables, CudaHtj2kCleanupTarget, CudaHtj2kDecodeResources,
        Htj2kDecodeCodeblocksMultiLaunch,
    },
};

#[derive(Clone, Copy)]
struct QueuedCleanupMode {
    dequantize: bool,
}

impl QueuedCleanupMode {
    fn route(
        self,
        jobs: &[super::super::types::CudaHtj2kCleanupMultiKernelJob],
    ) -> Result<Htj2kMultiDecodeRoute, CudaError> {
        if !self.dequantize {
            return Ok(htj2k_decode_multi_route_for_jobs(jobs));
        }
        htj2k_decode_multi_cleanup_dequant_route_for_jobs(jobs).ok_or_else(|| {
            CudaError::InvalidArgument {
                message: "queued fused HTJ2K cleanup/dequantize requires cleanup-only jobs"
                    .to_string(),
            }
        })
    }

    const fn phase(self, retained: bool) -> &'static str {
        match (self.dequantize, retained) {
            (false, false) => "CUDA queued HTJ2K cleanup metadata",
            (false, true) => "CUDA queued HTJ2K cleanup retained metadata",
            (true, false) => "CUDA queued fused HTJ2K cleanup/dequantize metadata",
            (true, true) => "CUDA queued fused HTJ2K cleanup/dequantize retained metadata",
        }
    }

    const fn missing_status(self) -> &'static str {
        if self.dequantize {
            "owned fused HTJ2K status allocation disappeared before launch"
        } else {
            "owned HTJ2K status allocation disappeared before launch"
        }
    }
}

impl crate::J2kCudaEngine<'_> {
    /// Enqueue HTJ2K cleanup passes for multiple output buffers. Cleanup-only work
    /// uses two dispatches. Keep the returned value live until `finish` validates
    /// the kernel statuses after the default stream has completed.
    ///
    /// # Safety
    ///
    /// Every target coefficient buffer must remain allocated and must not be
    /// mutated or reused until the returned cleanup is finished or dropped.
    /// Target allocations and each target's job write regions must be
    /// pairwise disjoint; both conditions are validated before launch.
    /// The decode payload and table resources must remain live for the same
    /// duration. The resources, targets, and pool must belong to this context
    /// (validated at runtime), and all pool clones must remain confined to this
    /// context's default stream until that completion point.
    #[doc(hidden)]
    pub unsafe fn decode_htj2k_codeblocks_cleanup_multi_enqueue_with_resources_and_pool(
        &self,
        resources: &CudaHtj2kDecodeResources,
        targets: &[CudaHtj2kCleanupTarget<'_>],
        pool: &CudaBufferPool,
    ) -> Result<CudaQueuedHtj2kCleanup, CudaError> {
        // SAFETY: this wrapper preserves the caller's target and pool lifetime
        // requirements and contributes no additional caller-live host owners.
        unsafe {
            self.decode_htj2k_codeblocks_cleanup_multi_enqueue_with_resources_and_pool_and_live_host_bytes(
                resources,
                targets,
                pool,
                0,
            )
        }
    }

    /// Enqueue HTJ2K cleanup while accounting caller-live host metadata.
    ///
    /// # Safety
    ///
    /// The target buffers, resources, and pool must satisfy the same lifetime,
    /// aliasing, context, and stream-confinement requirements as
    /// [`Self::decode_htj2k_codeblocks_cleanup_multi_enqueue_with_resources_and_pool`].
    #[doc(hidden)]
    pub unsafe fn decode_htj2k_codeblocks_cleanup_multi_enqueue_with_resources_and_pool_and_live_host_bytes(
        &self,
        resources: &CudaHtj2kDecodeResources,
        targets: &[CudaHtj2kCleanupTarget<'_>],
        pool: &CudaBufferPool,
        live_host_bytes: usize,
    ) -> Result<CudaQueuedHtj2kCleanup, CudaError> {
        // SAFETY: this forwards the caller's complete target/resource lifetime
        // contract and requests an owned per-launch status allocation.
        unsafe {
            self.enqueue_htj2k_cleanup_multi_impl(
                resources,
                targets,
                pool,
                live_host_bytes,
                None,
                false,
            )
        }
    }

    /// Enqueue one HTJ2K cleanup launch into a group-owned status arena.
    ///
    /// # Safety
    ///
    /// In addition to the normal queued-cleanup requirements, `status_group`
    /// must outlive the returned cleanup and finish it before exposing output.
    #[doc(hidden)]
    pub unsafe fn decode_htj2k_codeblocks_cleanup_multi_enqueue_into_status_group(
        &self,
        resources: &CudaHtj2kDecodeResources,
        targets: &[CudaHtj2kCleanupTarget<'_>],
        pool: &CudaBufferPool,
        live_host_bytes: usize,
        status_group: &CudaQueuedHtj2kCleanupGroup,
        status_offset: usize,
    ) -> Result<CudaQueuedHtj2kCleanup, CudaError> {
        // SAFETY: this forwards the caller's target/resource/status-group
        // lifetime and aliasing requirements unchanged.
        unsafe {
            self.enqueue_htj2k_cleanup_multi_impl(
                resources,
                targets,
                pool,
                live_host_bytes,
                Some((status_group, status_offset)),
                false,
            )
        }
    }

    pub(super) unsafe fn enqueue_htj2k_cleanup_multi_impl(
        &self,
        resources: &CudaHtj2kDecodeResources,
        targets: &[CudaHtj2kCleanupTarget<'_>],
        pool: &CudaBufferPool,
        live_host_bytes: usize,
        status_group: Option<(&CudaQueuedHtj2kCleanupGroup, usize)>,
        dequantize: bool,
    ) -> Result<CudaQueuedHtj2kCleanup, CudaError> {
        let cleanup_mode = QueuedCleanupMode { dequantize };
        validate_cleanup_context(self.context, resources, targets, pool)?;
        let kernel_jobs = htj2k_cleanup_multi_kernel_jobs_with_live_host_bytes(
            targets,
            resources.payload_len,
            live_host_bytes,
        )?;
        if kernel_jobs.is_empty() {
            return Ok(CudaQueuedHtj2kCleanup {
                context: self.context.clone(),
                resources: Vec::new(),
                status_buffer: None,
                status_count: 0,
                status_offset: status_group.map_or(0, |(_, offset)| offset),
                uses_external_status_group: status_group.is_some(),
                kernel_name: Htj2kMultiDecodeRoute::Cleanup { dequantize }.status_kernel_name(),
                execution: CudaExecutionStats::default(),
                pool_reuse_guard: None,
                finish_host_live_bytes: 0,
            });
        }
        let route = cleanup_mode.route(&kernel_jobs)?;
        self.prepare_operation()?;
        let tables = htj2k_decode_kernel_tables(resources)?;

        let mut host_budget =
            HostPhaseBudget::with_live_bytes(cleanup_mode.phase(false), live_host_bytes)?;
        host_budget.account_vec(&kernel_jobs)?;
        let mut queued_resources = host_budget.try_vec_with_capacity(2)?;
        let jobs_buffer =
            pool.upload_pinned_parts_enqueue(&[htj2k_cleanup_multi_jobs_as_bytes(&kernel_jobs)])?;
        queued_resources.push(jobs_buffer);
        let scratch_index = cleanup_scratch(route, kernel_jobs.len(), pool)?.map(|scratch| {
            queued_resources.push(scratch);
            queued_resources.len() - 1
        });
        let dispatches = 1 + usize::from(scratch_index.is_some());
        let mut finish_budget =
            HostPhaseBudget::with_live_bytes(cleanup_mode.phase(true), live_host_bytes)?;
        finish_budget.account_vec(&queued_resources)?;
        let status_buffer = status_group
            .is_none()
            .then(|| pool.take(htj2k_statuses_byte_len(kernel_jobs.len())?))
            .transpose()?;
        let payload_buffer = resources.payload.buffer()?;
        let jobs_device_buffer = pooled_device_buffer(&queued_resources[0])?;
        let (status_device_buffer, status_byte_offset, status_offset) = match status_group {
            Some((group, offset)) => {
                let (buffer, byte_offset) = group.status_destination(offset, kernel_jobs.len())?;
                (buffer, byte_offset, offset)
            }
            None => (
                pooled_device_buffer(status_buffer.as_ref().ok_or(
                    CudaError::InternalInvariant {
                        what: cleanup_mode.missing_status(),
                    },
                )?)?,
                0,
                0,
            ),
        };
        let pool_reuse_guard = pool.defer_reuse()?;
        let launch_result =
            self.launch_htj2k_decode_codeblocks_multi(Htj2kDecodeCodeblocksMultiLaunch {
                scratch: scratch_index
                    .map(|index| pooled_device_buffer(&queued_resources[index]))
                    .transpose()?,
                route,
                payload: payload_buffer,
                jobs: jobs_device_buffer,
                tables,
                statuses: status_device_buffer,
                status_byte_offset,
                job_count: kernel_jobs.len(),
                mode: CudaLaunchMode::Async,
            });
        if let Err(error) = launch_result {
            return pool_reuse_guard.synchronize_then_error(error);
        }

        Ok(CudaQueuedHtj2kCleanup {
            context: self.context.clone(),
            resources: queued_resources,
            status_buffer,
            status_count: kernel_jobs.len(),
            status_offset,
            uses_external_status_group: status_group.is_some(),
            kernel_name: route.status_kernel_name(),
            execution: CudaExecutionStats::new(dispatches, 0, dispatches, false),
            pool_reuse_guard: Some(pool_reuse_guard),
            finish_host_live_bytes: finish_budget.live_bytes(),
        })
    }
}
