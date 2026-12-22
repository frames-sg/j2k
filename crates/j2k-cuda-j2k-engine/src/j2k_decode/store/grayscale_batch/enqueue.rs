// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::batch_plan::StoreBatchPlan;
use super::CudaQueuedJ2kStoreBatch;
use crate::j2k_decode::store_launch::BatchStoreKernel;
use crate::{
    bytes::{
        store_gray16_batch_jobs_as_bytes, store_gray8_batch_jobs_as_bytes,
        store_grayi16_batch_jobs_as_bytes,
    },
    error::CudaError,
    j2k_decode::types::{
        CudaJ2kStoreGray16BatchJob, CudaJ2kStoreGray16Target, CudaJ2kStoreGray8BatchJob,
        CudaJ2kStoreGray8Target, CudaJ2kStoreGrayI16BatchJob, CudaJ2kStoreGrayI16Target,
    },
};

impl crate::J2kCudaEngine<'_> {
    pub(super) fn enqueue_gray8_batch(
        &self,
        targets: &[CudaJ2kStoreGray8Target<'_>],
        plan: &StoreBatchPlan,
        output_base: u64,
    ) -> Result<CudaQueuedJ2kStoreBatch, CudaError> {
        let jobs = gray_descriptors(targets, plan, output_base, |target, output_ptr| {
            CudaJ2kStoreGray8BatchJob {
                input_ptr: target.input.device_ptr(),
                output_ptr,
                job: target.job,
                native_samples: u32::from(target.native_samples),
            }
        })?;
        // SAFETY: the Gray8 records match the kernel; the caller retains the
        // input and output buffers until the queued store finishes.
        unsafe {
            self.enqueue_store_descriptors(
                BatchStoreKernel::Gray8,
                store_gray8_batch_jobs_as_bytes(&jobs),
                plan.max_pixels,
                plan.active_count,
            )
        }
    }

    pub(super) fn enqueue_gray16_batch(
        &self,
        targets: &[CudaJ2kStoreGray16Target<'_>],
        plan: &StoreBatchPlan,
        output_base: u64,
    ) -> Result<CudaQueuedJ2kStoreBatch, CudaError> {
        let jobs = gray_descriptors(targets, plan, output_base, |target, output_ptr| {
            CudaJ2kStoreGray16BatchJob {
                input_ptr: target.input.device_ptr(),
                output_ptr,
                job: target.job,
                native_samples: u32::from(target.native_samples),
                reserved_tail: 0,
            }
        })?;
        // SAFETY: the Gray16 records match the kernel; the caller retains the
        // input and output buffers until the queued store finishes.
        unsafe {
            self.enqueue_store_descriptors(
                BatchStoreKernel::Gray16,
                store_gray16_batch_jobs_as_bytes(&jobs),
                plan.max_pixels,
                plan.active_count,
            )
        }
    }

    pub(super) fn enqueue_grayi16_batch(
        &self,
        targets: &[CudaJ2kStoreGrayI16Target<'_>],
        plan: &StoreBatchPlan,
        output_base: u64,
    ) -> Result<CudaQueuedJ2kStoreBatch, CudaError> {
        let jobs = gray_descriptors(targets, plan, output_base, |target, output_ptr| {
            CudaJ2kStoreGrayI16BatchJob {
                input_ptr: target.input.device_ptr(),
                output_ptr,
                job: target.job,
            }
        })?;
        // SAFETY: the GrayI16 records match the kernel; the caller retains the
        // input and output buffers until the queued store finishes.
        unsafe {
            self.enqueue_store_descriptors(
                BatchStoreKernel::GrayI16,
                store_grayi16_batch_jobs_as_bytes(&jobs),
                plan.max_pixels,
                plan.active_count,
            )
        }
    }
}

fn gray_descriptors<T, J>(
    targets: &[T],
    plan: &StoreBatchPlan,
    output_base: u64,
    make: impl Fn(&T, u64) -> J,
) -> Result<Vec<J>, CudaError> {
    let mut jobs = Vec::new();
    jobs.try_reserve_exact(plan.active_count)
        .map_err(|_| CudaError::HostAllocationFailed {
            bytes: plan.active_count.saturating_mul(std::mem::size_of::<J>()),
        })?;
    for entry in plan.active_targets(targets, output_base) {
        let (target, output_ptr) = entry?;
        jobs.push(make(target, output_ptr));
    }
    Ok(jobs)
}
