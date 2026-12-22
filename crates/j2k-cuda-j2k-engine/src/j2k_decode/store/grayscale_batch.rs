// SPDX-License-Identifier: MIT OR Apache-2.0

mod api;
mod enqueue;
mod plan;

use crate::{
    error::CudaError,
    execution::{CudaEvent, CudaExecutionStats},
    memory::CudaDeviceBuffer,
};

/// Completion owner for an asynchronously enqueued grayscale final-store
/// batch. Dropping unfinished work waits before releasing uploaded job data.
#[doc(hidden)]
#[derive(Debug)]
#[must_use = "queued J2K final store must be retained or finished"]
pub struct CudaQueuedJ2kStoreBatch {
    pub(super) completion: Option<CudaEvent>,
    pub(super) jobs: Option<CudaDeviceBuffer>,
    pub(super) execution: CudaExecutionStats,
}

impl CudaQueuedJ2kStoreBatch {
    pub(super) fn empty() -> Self {
        Self {
            completion: None,
            jobs: None,
            execution: CudaExecutionStats::default(),
        }
    }

    pub(super) fn finish_owned(
        self,
        output: CudaDeviceBuffer,
        ranges: Vec<crate::memory::CudaDeviceBufferRange>,
    ) -> Result<crate::execution::CudaKernelContiguousBatchOutput, CudaError> {
        let execution = match self.finish() {
            Ok(execution) => execution,
            Err(error) => {
                if error.completion_is_uncertain() {
                    core::mem::forget(output);
                }
                return Err(error);
            }
        };
        Ok(crate::execution::CudaKernelContiguousBatchOutput {
            output,
            ranges,
            execution,
        })
    }

    /// Query final-store completion without waiting on the host.
    pub fn is_complete(&self) -> Result<bool, CudaError> {
        self.completion
            .as_ref()
            .map_or(Ok(true), CudaEvent::is_complete)
    }

    /// Wait for final store completion and release retained job metadata.
    pub fn finish(mut self) -> Result<CudaExecutionStats, CudaError> {
        if let Some(completion) = self.completion.take() {
            if let Err(error) = completion.synchronize() {
                if let Some(jobs) = self.jobs.take() {
                    // The driver may still reference uploaded metadata.
                    std::mem::forget(jobs);
                }
                return Err(error);
            }
        }
        self.jobs.take();
        Ok(self.execution)
    }

    /// Release final-store metadata after another ordered operation has
    /// already established completion of this context's default stream.
    ///
    /// # Safety
    ///
    /// The caller must prove that all default-stream work through this final
    /// store has completed, for example with a later synchronous status
    /// download on the same stream.
    #[doc(hidden)]
    pub unsafe fn release_after_stream_completion(mut self) -> CudaExecutionStats {
        self.completion.take();
        self.jobs.take();
        self.execution
    }

    /// Kernel dispatch counters for this queued final store.
    #[must_use]
    pub const fn execution(&self) -> CudaExecutionStats {
        self.execution
    }
}

impl Drop for CudaQueuedJ2kStoreBatch {
    fn drop(&mut self) {
        let Some(completion) = self.completion.take() else {
            return;
        };
        if completion.synchronize().is_ok() {
            self.jobs.take();
        } else if let Some(jobs) = self.jobs.take() {
            // Completion is uncertain, so intentionally retain the allocation
            // rather than free metadata still reachable by the driver.
            std::mem::forget(jobs);
        }
    }
}

impl crate::J2kCudaEngine<'_> {
    /// # Safety
    /// The descriptors must match the kernel. Source planes and destinations
    /// must remain valid until the returned guard is retired.
    pub(super) unsafe fn enqueue_store_descriptors(
        &self,
        kernel: super::super::store_launch::BatchStoreKernel,
        bytes: &[u8],
        max_pixels: usize,
        active_count: usize,
    ) -> Result<CudaQueuedJ2kStoreBatch, CudaError> {
        if active_count == 0 {
            return Ok(CudaQueuedJ2kStoreBatch::empty());
        }
        let jobs = self.upload(bytes)?;
        // SAFETY: the caller supplies validated descriptors and their backing
        // planes. The guard owns this upload through default-stream completion.
        let launch =
            unsafe { self.launch_store_batch_async(kernel, &jobs, max_pixels, active_count) };
        if let Err(error) = launch {
            return self.synchronize_then_error(error);
        }
        let completion = match self.create_event().and_then(|event| {
            event.record_default_stream()?;
            Ok(event)
        }) {
            Ok(event) => event,
            Err(error) => return self.synchronize_then_error(error),
        };
        Ok(CudaQueuedJ2kStoreBatch {
            completion: Some(completion),
            jobs: Some(jobs),
            execution: CudaExecutionStats::new(1, 0, 1, false),
        })
    }
}
