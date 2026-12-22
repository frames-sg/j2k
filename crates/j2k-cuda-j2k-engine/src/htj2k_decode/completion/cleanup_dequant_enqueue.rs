// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{error::CudaError, memory::CudaBufferPool};

use super::super::{
    queued::CudaQueuedHtj2kCleanup,
    status_group::CudaQueuedHtj2kCleanupGroup,
    types::{CudaHtj2kCleanupTarget, CudaHtj2kDecodeResources},
};

impl crate::J2kCudaEngine<'_> {
    /// Enqueue MEL/VLC followed by warp-parallel MagSgn and dequantization.
    ///
    /// The returned guard retains status and metadata resources until
    /// [`CudaQueuedHtj2kCleanup::finish`] validates the completed launch.
    ///
    /// # Safety
    ///
    /// Every target, decode resource, and pool allocation must remain live and
    /// unmodified until the returned guard is finished or dropped. Targets
    /// must be pairwise disjoint and belong to this context.
    #[doc(hidden)]
    pub unsafe fn decode_htj2k_codeblocks_cleanup_dequantize_multi_enqueue_with_resources_and_pool(
        &self,
        resources: &CudaHtj2kDecodeResources,
        targets: &[CudaHtj2kCleanupTarget<'_>],
        pool: &CudaBufferPool,
        live_host_bytes: usize,
    ) -> Result<CudaQueuedHtj2kCleanup, CudaError> {
        // SAFETY: this forwards the caller's target/resource lifetime contract
        // and requests an owned per-launch status allocation.
        unsafe {
            self.enqueue_htj2k_cleanup_dequantize_multi_impl(
                resources,
                targets,
                pool,
                live_host_bytes,
                None,
            )
        }
    }

    /// Enqueue fused cleanup/dequantization into a group-owned status arena.
    ///
    /// # Safety
    ///
    /// In addition to the normal queued-cleanup requirements, `status_group`
    /// must outlive the returned cleanup and finish it before exposing output.
    #[doc(hidden)]
    pub unsafe fn decode_htj2k_codeblocks_cleanup_dequantize_multi_enqueue_into_status_group(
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
            self.enqueue_htj2k_cleanup_dequantize_multi_impl(
                resources,
                targets,
                pool,
                live_host_bytes,
                Some((status_group, status_offset)),
            )
        }
    }

    unsafe fn enqueue_htj2k_cleanup_dequantize_multi_impl(
        &self,
        resources: &CudaHtj2kDecodeResources,
        targets: &[CudaHtj2kCleanupTarget<'_>],
        pool: &CudaBufferPool,
        live_host_bytes: usize,
        status_group: Option<(&CudaQueuedHtj2kCleanupGroup, usize)>,
    ) -> Result<CudaQueuedHtj2kCleanup, CudaError> {
        // SAFETY: the shared implementation preserves the caller's target,
        // resource, pool, and optional status-arena lifetime contract.
        unsafe {
            self.enqueue_htj2k_cleanup_multi_impl(
                resources,
                targets,
                pool,
                live_host_bytes,
                status_group,
                true,
            )
        }
    }
}
