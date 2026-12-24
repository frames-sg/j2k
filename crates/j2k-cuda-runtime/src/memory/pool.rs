// SPDX-License-Identifier: MIT OR Apache-2.0

mod cache_policy;
#[cfg(test)]
mod readback;
mod reuse_guard;
mod size_buckets;

use self::cache_policy::{
    checked_deferred_bytes, observe_deferred_high_water, CudaBufferPoolMetrics,
};
pub use self::cache_policy::{CudaBufferPoolDiagnostics, CudaBufferPoolLimits};
#[cfg(test)]
pub(crate) use self::readback::copy_pooled_bytes_to_vec_uninit;
pub use self::reuse_guard::CudaBufferPoolReuseGuard;
use self::size_buckets::CudaBufferPoolSizeBuckets;
use super::{
    pinned_staging::{select_pinned_upload_result, PendingUploadRetireError},
    CudaDeviceBuffer,
};
use crate::{
    allocation::host_allocation_error,
    bytes::{f32_slice_as_bytes, i16_slice_as_bytes},
    context::CudaContext,
    error::CudaError,
    execution::CudaEvent,
};
use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

/// Reusable CUDA device-buffer pool for repeated adapter dispatches.
///
/// A buffer returns to the reuse cache only after work that used it on this
/// context's default stream has completed: synchronous paths complete before
/// dropping, and queued paths hold [`CudaBufferPool::defer_reuse`] or
/// synchronize first. Uploads on the pool's separate upload stream rely on this
/// and do not wait for earlier default-stream work on a reused buffer.
#[derive(Clone, Debug)]
pub struct CudaBufferPool {
    pub(crate) inner: Arc<CudaBufferPoolInner>,
}

#[derive(Debug)]
pub(crate) struct CudaBufferPoolInner {
    pub(crate) context: CudaContext,
    pub(crate) limits: CudaBufferPoolLimits,
    pub(crate) state: Mutex<CudaBufferPoolState>,
    pub(crate) upload_stream: Mutex<Option<crate::execution::CudaStream>>,
}

#[derive(Debug)]
pub(crate) struct CudaBufferPoolState {
    pub(crate) free: CudaBufferPoolFree,
    pub(crate) deferred: Vec<CudaDeviceBuffer>,
    pub(crate) deferred_bytes: usize,
    pub(crate) reuse_holds: usize,
    metrics: CudaBufferPoolMetrics,
}

#[derive(Debug)]
pub(crate) enum CudaBufferPoolFree {
    FirstFit(Vec<CudaDeviceBuffer>),
    SizeBuckets(CudaBufferPoolSizeBuckets),
}

impl CudaBufferPoolInner {
    fn recycle_buffer(&self, buffer: CudaDeviceBuffer) -> Result<(), CudaError> {
        if !buffer.is_owned_by(&self.context) {
            return Err(CudaError::InvalidArgument {
                message: "CUDA buffer must belong to the pool's context".to_string(),
            });
        }
        if let Err(error) = self.context.inner.ensure_resource_lifetime_available() {
            drop(buffer);
            return Err(error);
        }
        let mut state = match self.state.lock() {
            Ok(state) => state,
            Err(error) => {
                // Pool invariants are unknown after poisoning. Retain the
                // allocation instead of letting it be freed while queued CUDA
                // work may still reference it.
                std::mem::forget(buffer);
                return Err(CudaError::StatePoisoned {
                    message: error.to_string(),
                });
            }
        };
        if state.reuse_holds != 0 {
            let deferred_bytes =
                match checked_deferred_bytes(state.deferred_bytes, buffer.byte_len()) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        // Queued work may still reference the allocation. Preserve
                        // the token when even the safety ledger cannot represent it.
                        std::mem::forget(buffer);
                        return Err(error);
                    }
                };
            if state.deferred.try_reserve(1).is_err() {
                let error = host_allocation_error::<CudaDeviceBuffer>(
                    state.deferred.len().saturating_add(1),
                );
                // Queued CUDA work may still reference this allocation. If
                // retention metadata cannot grow, intentionally leak the
                // device token instead of running its destructor early.
                std::mem::forget(buffer);
                return Err(error);
            }
            state.deferred.push(buffer);
            state.deferred_bytes = deferred_bytes;
            observe_deferred_high_water(&mut state);
            return Ok(());
        }
        drop(state);
        self.recycle_completed_buffer(buffer)
    }

    fn release_reuse_hold(&self) -> Result<(), CudaError> {
        let deferred = {
            let mut state = self
                .state
                .lock()
                .map_err(|error| CudaError::StatePoisoned {
                    message: error.to_string(),
                })?;
            release_reuse_hold_state(&mut state)?
        };
        if let Some(deferred) = deferred {
            // Completion is established before the final hold is released.
            // Admission and device release both happen outside the state lock.
            for buffer in deferred {
                self.recycle_completed_buffer(buffer)?;
            }
        }
        Ok(())
    }
}

fn acquire_reuse_hold(state: &mut CudaBufferPoolState) -> Result<(), CudaError> {
    state.reuse_holds =
        state
            .reuse_holds
            .checked_add(1)
            .ok_or_else(|| CudaError::InvalidArgument {
                message: "CUDA buffer pool reuse hold count overflow".to_string(),
            })?;
    Ok(())
}

fn release_reuse_hold_state(
    state: &mut CudaBufferPoolState,
) -> Result<Option<Vec<CudaDeviceBuffer>>, CudaError> {
    if state.reuse_holds == 0 {
        return Err(CudaError::InvalidArgument {
            message: "CUDA buffer pool reuse hold is already released".to_string(),
        });
    }
    state.reuse_holds -= 1;
    if state.reuse_holds == 0 {
        let deferred = std::mem::take(&mut state.deferred);
        state.deferred_bytes = 0;
        return Ok(Some(deferred));
    }
    Ok(None)
}

#[cfg(test)]
mod reuse_hold_tests {
    use super::*;

    #[test]
    fn nested_pool_reuse_holds_release_only_at_zero() {
        let mut state = CudaBufferPoolState {
            free: CudaBufferPoolFree::FirstFit(Vec::new()),
            deferred: Vec::new(),
            deferred_bytes: 0,
            reuse_holds: 0,
            metrics: CudaBufferPoolMetrics::default(),
        };

        acquire_reuse_hold(&mut state).expect("first reuse hold");
        acquire_reuse_hold(&mut state).expect("nested reuse hold");
        assert_eq!(state.reuse_holds, 2);

        assert!(release_reuse_hold_state(&mut state)
            .expect("release nested hold")
            .is_none());
        assert_eq!(state.reuse_holds, 1);
        assert!(release_reuse_hold_state(&mut state)
            .expect("release final hold")
            .is_some());
        assert_eq!(state.reuse_holds, 0);
        assert_eq!(state.deferred_bytes, 0);
        assert!(matches!(
            release_reuse_hold_state(&mut state),
            Err(CudaError::InvalidArgument { .. })
        ));
    }
}

#[doc(hidden)]
/// Diagnostics for one traced [`CudaBufferPool`] acquisition.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CudaBufferPoolTakeTrace {
    /// Requested byte length for the checkout.
    pub requested_len: usize,
    /// Number of cached free buffers before the checkout.
    pub free_count_before: usize,
    /// Number of cached entries examined while finding a reusable buffer or allocating.
    pub scanned_count: usize,
    /// Whether the checkout reused a cached allocation.
    pub reused: bool,
    /// Actual allocation byte length backing the checkout.
    pub allocation_byte_len: usize,
}

impl CudaBufferPool {
    fn take_buffer(
        &self,
        len: usize,
    ) -> Result<(CudaDeviceBuffer, CudaBufferPoolTakeTrace), CudaError> {
        self.inner
            .context
            .inner
            .ensure_resource_lifetime_available()?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|error| CudaError::StatePoisoned {
                message: error.to_string(),
            })?;
        let free_count_before = state.free.cached_count();
        let (reusable_buffer, scanned_count) = pool_take_fit_buffer(&mut state.free, len);
        let reused = reusable_buffer.is_some();
        let buffer = if let Some(buffer) = reusable_buffer {
            buffer
        } else {
            drop(state);
            self.inner.context.allocate(len)?
        };
        let trace = CudaBufferPoolTakeTrace {
            requested_len: len,
            free_count_before,
            scanned_count,
            reused,
            allocation_byte_len: buffer.byte_len(),
        };
        Ok((buffer, trace))
    }

    fn checkout(&self, buffer: CudaDeviceBuffer, requested_len: usize) -> CudaPooledDeviceBuffer {
        CudaPooledDeviceBuffer {
            buffer: Some(buffer),
            pending_upload: None,
            pending_default_stream_fill: None,
            requested_len,
            pool: self.inner.clone(),
        }
    }

    /// Acquire a device buffer with at least `len` bytes.
    pub fn take(&self, len: usize) -> Result<CudaPooledDeviceBuffer, CudaError> {
        let (buffer, _) = self.take_buffer(len)?;
        Ok(self.checkout(buffer, len))
    }

    /// Return a raw device buffer to this pool.
    pub fn recycle(&self, buffer: CudaDeviceBuffer) -> Result<(), CudaError> {
        self.inner.recycle_buffer(buffer)
    }

    #[doc(hidden)]
    /// Acquire a device buffer with diagnostics for profiling pool behavior.
    pub fn take_with_trace(
        &self,
        len: usize,
    ) -> Result<(CudaPooledDeviceBuffer, CudaBufferPoolTakeTrace), CudaError> {
        let (buffer, trace) = self.take_buffer(len)?;
        Ok((self.checkout(buffer, len), trace))
    }

    /// Upload host bytes into a pooled device buffer.
    pub fn upload(&self, bytes: &[u8]) -> Result<CudaPooledDeviceBuffer, CudaError> {
        let buffer = self.take(bytes.len())?;
        if !bytes.is_empty() {
            self.inner
                .context
                .inner
                .with_current_resource_operation(|| {
                    // SAFETY: `buffer` is a live device allocation with at
                    // least `bytes.len()` bytes, and `bytes` covers that many
                    // host bytes while the lifecycle gate is held.
                    let result = unsafe {
                        (self.inner.context.inner.driver.cu_memcpy_htod)(
                            buffer.device_ptr(),
                            bytes.as_ptr().cast::<c_void>(),
                            bytes.len(),
                        )
                    };
                    self.inner
                        .context
                        .inner
                        .driver
                        .check("cuMemcpyHtoD_v2", result)
                })?;
            self.inner.context.record_host_to_device_copy(bytes.len());
        }
        Ok(buffer)
    }

    /// Upload host bytes through temporary page-locked staging into a pooled device buffer.
    pub fn upload_pinned(&self, bytes: &[u8]) -> Result<CudaPooledDeviceBuffer, CudaError> {
        self.upload_pinned_parts(&[bytes])
    }

    /// Upload `parts` back to back into one pooled device buffer.
    ///
    /// Each part is copied once, straight into page-locked staging, so callers
    /// holding several host buffers need not concatenate them first.
    #[doc(hidden)]
    #[expect(
        clippy::significant_drop_tightening,
        reason = "`CudaPinnedUploadStagingCheckout::recycle` consumes the staging checkout at its last use"
    )]
    pub fn upload_pinned_parts(
        &self,
        parts: &[&[u8]],
    ) -> Result<CudaPooledDeviceBuffer, CudaError> {
        let len = parts
            .iter()
            .try_fold(0_usize, |total, part| total.checked_add(part.len()))
            .ok_or(CudaError::LengthTooLarge { len: usize::MAX })?;
        if len == 0 {
            return self.upload(&[]);
        }

        let operation = self.inner.context.begin_pinned_upload_operation()?;
        let buffer = self.take(len)?;
        let mut staging = operation.prepare_upload(len)?;
        staging.copy_from_parts(parts)?;
        let staging_bytes = staging.as_slice()?;
        let upload_result = self
            .inner
            .context
            .inner
            .with_current_resource_operation(|| {
                // SAFETY: `buffer` is a live device allocation with at least
                // `len` bytes, the pinned staging slice covers that
                // range, and the lifecycle gate is held.
                let result = unsafe {
                    (self.inner.context.inner.driver.cu_memcpy_htod)(
                        buffer.device_ptr(),
                        staging_bytes.as_ptr().cast::<c_void>(),
                        len,
                    )
                };
                self.inner
                    .context
                    .inner
                    .driver
                    .check("cuMemcpyHtoD_v2", result)
            });
        if upload_result.is_ok() {
            self.inner.context.record_host_to_device_copy(len);
        }
        let recycle_result = staging.recycle();
        select_pinned_upload_result(upload_result.map(|()| buffer), recycle_result)
    }

    /// Enqueue pinned payload parts on the pool's upload stream and order all
    /// subsequent default-stream work after the transfer event. The returned
    /// buffer retains staging until transfer completion, including early drop.
    /// The transfer is not ordered after earlier default-stream work, so it
    /// relies on the pool reusing a buffer only after that work completed.
    /// Other streams must establish their own dependency on the default stream.
    #[doc(hidden)]
    #[expect(
        clippy::significant_drop_tightening,
        reason = "`into_pending` consumes the staging checkout, and the upload-stream guard must outlive the stream borrowed by `enqueue`"
    )]
    pub fn upload_pinned_parts_enqueue(
        &self,
        parts: &[&[u8]],
    ) -> Result<CudaPooledDeviceBuffer, CudaError> {
        let len = parts
            .iter()
            .try_fold(0usize, |total, part| total.checked_add(part.len()))
            .ok_or(CudaError::LengthTooLarge { len: usize::MAX })?;
        let mut buffer = self.take(len)?;
        if len == 0 {
            return Ok(buffer);
        }
        let completion = self.inner.context.create_event()?;
        let operation = self.inner.context.begin_pinned_upload_operation()?;
        let mut staging = operation.prepare_upload(len)?;
        staging.copy_from_parts(parts)?;
        let mut pending = staging.into_pending(completion)?;
        // Retirement takes this same transaction gate, so it must not remain
        // held while enqueue errors or a returned buffer can trigger retirement.
        drop(operation);
        let enqueue_result = (|| {
            let mut stream =
                self.inner
                    .upload_stream
                    .lock()
                    .map_err(|error| CudaError::StatePoisoned {
                        message: error.to_string(),
                    })?;
            let stream: &crate::execution::CudaStream = match &mut *stream {
                Some(stream) => stream,
                empty => empty.insert(crate::execution::CudaStream::nonblocking(
                    &self.inner.context,
                )?),
            };
            let destination = buffer.buffer.as_ref().ok_or(CudaError::InternalInvariant {
                what: "CUDA upload destination checkout is empty",
            })?;
            pending.enqueue(destination, stream)
        })();
        buffer.pending_upload = Some(pending);
        if let Err(error) = enqueue_result {
            let retirement = buffer.finish_pending_upload();
            return select_pinned_upload_result(Err(error), retirement);
        }
        Ok(buffer)
    }

    /// Upload host `f32` samples into a pooled device buffer.
    pub fn upload_f32(&self, samples: &[f32]) -> Result<CudaPooledDeviceBuffer, CudaError> {
        self.upload(f32_slice_as_bytes(samples))
    }

    /// Upload host `f32` samples through pinned staging into a pooled device buffer.
    pub fn upload_f32_pinned(&self, samples: &[f32]) -> Result<CudaPooledDeviceBuffer, CudaError> {
        self.upload_pinned(f32_slice_as_bytes(samples))
    }

    #[doc(hidden)]
    /// Upload host `i16` samples into a pooled device buffer.
    pub fn upload_i16(&self, samples: &[i16]) -> Result<CudaPooledDeviceBuffer, CudaError> {
        self.upload(i16_slice_as_bytes(samples))
    }

    #[doc(hidden)]
    /// Upload host `i16` samples through pinned staging into a pooled device buffer.
    pub fn upload_i16_pinned(&self, samples: &[i16]) -> Result<CudaPooledDeviceBuffer, CudaError> {
        self.upload_pinned(i16_slice_as_bytes(samples))
    }

    /// Number of free buffers currently cached by the pool.
    pub fn cached_count(&self) -> Result<usize, CudaError> {
        self.inner
            .context
            .inner
            .ensure_resource_lifetime_available()?;
        Ok(self
            .inner
            .state
            .lock()
            .map_err(|error| CudaError::StatePoisoned {
                message: error.to_string(),
            })?
            .free
            .cached_count())
    }

    /// Hold deferred buffers out of the reuse cache until completion.
    #[doc(hidden)]
    pub fn defer_reuse(&self) -> Result<CudaBufferPoolReuseGuard, CudaError> {
        self.inner
            .context
            .inner
            .ensure_resource_lifetime_available()?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|error| CudaError::StatePoisoned {
                message: error.to_string(),
            })?;
        acquire_reuse_hold(&mut state)?;
        drop(state);
        Ok(CudaBufferPoolReuseGuard {
            pool: self.inner.clone(),
            active: true,
        })
    }

    /// Return whether this pool belongs to `context`.
    #[doc(hidden)]
    #[must_use]
    pub fn is_owned_by(&self, context: &CudaContext) -> bool {
        self.inner.context.is_same_context(context)
    }
}

impl CudaBufferPoolFree {
    fn cached_count(&self) -> usize {
        match self {
            Self::FirstFit(free) => free.len(),
            Self::SizeBuckets(free) => free.cached_count(),
        }
    }
}

pub(crate) fn pool_take_fit_buffer(
    free: &mut CudaBufferPoolFree,
    len: usize,
) -> (Option<CudaDeviceBuffer>, usize) {
    match free {
        CudaBufferPoolFree::FirstFit(free) => pool_take_first_fit_buffer(free, len),
        CudaBufferPoolFree::SizeBuckets(free) => free.take(len),
    }
}

pub(crate) fn pool_take_first_fit_buffer(
    free: &mut Vec<CudaDeviceBuffer>,
    len: usize,
) -> (Option<CudaDeviceBuffer>, usize) {
    let mut examined = 0usize;
    for (index, buffer) in free.iter().enumerate() {
        examined = examined.saturating_add(1);
        if buffer.byte_len() >= len {
            return (Some(free.remove(index)), examined);
        }
    }
    (None, examined)
}

#[cfg(test)]
pub(crate) fn pool_fit_buffer_index_by_len<I>(lengths: I, len: usize) -> Option<usize>
where
    I: IntoIterator<Item = (usize, usize)>,
{
    let lengths = lengths.into_iter().collect::<Vec<_>>();
    let mut left = 0usize;
    let mut right = lengths.len();
    while left < right {
        let mid = left + (right - left) / 2;
        if lengths[mid].1 < len {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    (left < lengths.len()).then_some(lengths[left].0)
}

/// Device buffer borrowed from a [`CudaBufferPool`].
#[derive(Debug)]
pub struct CudaPooledDeviceBuffer {
    pub(crate) buffer: Option<CudaDeviceBuffer>,
    pending_upload: Option<super::pinned_staging::PendingPinnedUpload>,
    pending_default_stream_fill: Option<PendingDefaultStreamFill>,
    pub(crate) requested_len: usize,
    pub(crate) pool: Arc<CudaBufferPoolInner>,
}

impl CudaPooledDeviceBuffer {
    /// Raw CUDA device pointer value for kernel argument binding.
    pub fn device_ptr(&self) -> u64 {
        self.buffer.as_ref().map_or(0, CudaDeviceBuffer::device_ptr)
    }

    /// Requested byte length for the current checkout.
    pub fn byte_len(&self) -> usize {
        self.requested_len
    }

    /// Actual device allocation byte length.
    pub fn allocation_byte_len(&self) -> usize {
        self.buffer.as_ref().map_or(0, CudaDeviceBuffer::byte_len)
    }

    /// Borrow the underlying device buffer while the checkout is live.
    pub fn as_device_buffer(&self) -> Option<&CudaDeviceBuffer> {
        self.buffer.as_ref()
    }

    /// Detach and return the underlying device buffer instead of recycling it
    /// when this checkout is dropped.
    pub fn into_device_buffer(mut self) -> Result<CudaDeviceBuffer, CudaError> {
        self.finish_pending_upload()?;
        self.finish_pending_default_stream_fill()?;
        self.buffer
            .take()
            .ok_or_else(|| CudaError::InvalidArgument {
                message: "pooled CUDA buffer checkout is empty".to_string(),
            })
    }

    fn finish_pending_upload(&mut self) -> Result<(), CudaError> {
        let Some(mut pending) = self.pending_upload.take() else {
            return Ok(());
        };
        pending.finish().map_err(|error| match error {
            PendingUploadRetireError::CompletionUncertain(error) => {
                // CUDA may still write the destination. Never recycle or
                // release it.
                std::mem::forget(self.buffer.take());
                error
            }
            PendingUploadRetireError::RecycleFailed(error) => error,
        })
    }

    /// Fill the first `words` 32-bit words on the context's default stream and
    /// keep this allocation out of the reuse cache until the fill completes.
    ///
    /// Later default-stream work is ordered after the fill. Unlike a bare
    /// [`CudaContext::memset_d32_async`], dropping this checkout before any
    /// completion boundary (for example on an error path) waits for the fill
    /// before the allocation can be reused, so the fill can never land in a
    /// later checkout written from another stream (such as the pool's
    /// non-blocking upload stream). If completion cannot be established the
    /// allocation is retained, never recycled or freed.
    #[doc(hidden)]
    pub fn memset_d32_async_fenced(
        &mut self,
        value: std::os::raw::c_uint,
        words: usize,
    ) -> Result<(), CudaError> {
        let buffer = self
            .buffer
            .as_ref()
            .ok_or_else(|| CudaError::InvalidArgument {
                message: "pooled CUDA buffer checkout is empty".to_string(),
            })?;
        // Create the fence before submitting the fill: a failure here leaves
        // no queued work behind.
        let completion = buffer.context.create_event()?;
        // A failed submission already re-established context completion or
        // quarantined the context inside the recoverable driver operation.
        buffer.context.memset_d32_async(buffer, value, words)?;
        // Likewise, a failed record leaves the fill complete or the context
        // quarantined (which blocks recycling and freeing).
        completion.record_default_stream()?;
        // Default-stream work completes in submission order, so a newer fence
        // also covers any earlier pending fill on this checkout.
        self.pending_default_stream_fill = Some(PendingDefaultStreamFill { completion });
        Ok(())
    }

    fn finish_pending_default_stream_fill(&mut self) -> Result<(), CudaError> {
        let Some(pending) = self.pending_default_stream_fill.take() else {
            return Ok(());
        };
        let completion = pending.completion.is_complete().and_then(|complete| {
            if complete {
                Ok(())
            } else {
                pending.completion.synchronize()
            }
        });
        retain_unless_completed(completion, &mut self.buffer)
    }

    /// Copy the requested bytes for this checkout into caller-owned host output.
    pub fn copy_to_host(&self, out: &mut [u8]) -> Result<(), CudaError> {
        if out.len() < self.requested_len {
            return Err(CudaError::OutputTooSmall {
                required: self.requested_len,
                have: out.len(),
            });
        }
        if self.requested_len == 0 {
            return Ok(());
        }
        let buffer = self
            .buffer
            .as_ref()
            .ok_or_else(|| CudaError::InvalidArgument {
                message: "pooled CUDA buffer checkout is empty".to_string(),
            })?;
        buffer.context.inner.with_current_resource_operation(|| {
            // SAFETY: `buffer.ptr` is a live allocation with at least
            // `requested_len` bytes and `out` covers that range while the
            // lifecycle gate is held.
            let result = unsafe {
                (buffer.context.inner.driver.cu_memcpy_dtoh)(
                    out.as_mut_ptr().cast::<c_void>(),
                    buffer.ptr,
                    self.requested_len,
                )
            };
            buffer.context.inner.driver.check("cuMemcpyDtoH_v2", result)
        })?;
        buffer
            .context
            .record_device_to_host_copy(self.requested_len);
        Ok(())
    }
}

impl Drop for CudaPooledDeviceBuffer {
    fn drop(&mut self) {
        // Uncertain DMA completion forgets the destination inside
        // `finish_pending_upload`; a completed transfer can always be recycled.
        let _ = self.finish_pending_upload();
        // Uncertain fill completion likewise forgets the allocation.
        let _ = self.finish_pending_default_stream_fill();
        if let Some(buffer) = self.buffer.take() {
            let _ = self.pool.recycle_buffer(buffer);
        }
    }
}

/// Completion fence for a default-stream fill submitted on a pooled checkout.
#[derive(Debug)]
struct PendingDefaultStreamFill {
    completion: CudaEvent,
}

// SAFETY: the event handle is only queried or waited on through `&mut`
// retirement of the owning checkout; no shared (`&self`) method reaches it.
unsafe impl Sync for PendingDefaultStreamFill {}

/// Keep `owner` alive forever unless `completion` proved that queued device
/// work referencing it has finished.
fn retain_unless_completed<T>(
    completion: Result<(), CudaError>,
    owner: &mut Option<T>,
) -> Result<(), CudaError> {
    if let Err(error) = completion {
        // CUDA may still write the allocation. Never recycle or release it.
        std::mem::forget(owner.take());
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
mod fill_fence_tests {
    use super::{retain_unless_completed, CudaError};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountsDrops<'a>(&'a AtomicUsize);

    impl Drop for CountsDrops<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn fill_fence_keeps_pooled_checkouts_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<super::CudaPooledDeviceBuffer>();
    }

    #[test]
    fn completed_fill_keeps_the_allocation_recyclable() {
        let drops = AtomicUsize::new(0);
        let mut owner = Some(CountsDrops(&drops));
        retain_unless_completed(Ok(()), &mut owner).expect("completed fence");
        assert!(owner.is_some());
        drop(owner);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn uncertain_fill_completion_never_releases_the_allocation() {
        let drops = AtomicUsize::new(0);
        let mut owner = Some(CountsDrops(&drops));
        let result = retain_unless_completed(
            Err(CudaError::StatePoisoned {
                message: "fence query failed".to_string(),
            }),
            &mut owner,
        );
        assert!(matches!(result, Err(CudaError::StatePoisoned { .. })));
        assert!(owner.is_none());
        drop(owner);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
    }
}

#[cfg(test)]
pub(crate) fn pooled_device_buffer(
    buffer: &CudaPooledDeviceBuffer,
) -> Result<&CudaDeviceBuffer, CudaError> {
    buffer
        .as_device_buffer()
        .ok_or_else(|| CudaError::InvalidArgument {
            message: "pooled CUDA buffer checkout is empty".to_string(),
        })
}
