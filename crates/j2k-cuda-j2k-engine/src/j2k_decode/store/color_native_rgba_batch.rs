// SPDX-License-Identifier: MIT OR Apache-2.0

use super::batch_plan::{NativeSampleStorage, StoreBatchPlan};

mod validation;

use crate::j2k_decode::store_launch::BatchStoreKernel;
use validation::{validate_external, validate_targets};

use crate::{
    allocation::HostPhaseBudget,
    bytes::store_rgba_native_batch_jobs_as_bytes,
    error::CudaError,
    execution::CudaKernelContiguousBatchOutput,
    memory::{CudaDeviceBuffer, CudaDeviceBufferRange, CudaExternalDeviceBufferViewMut},
};

use super::CudaQueuedJ2kStoreBatch;
use crate::j2k_decode::types::{CudaJ2kStoreRgbaNativeBatchJob, CudaJ2kStoreRgbaNativeTarget};

const RGBA_CHANNELS: usize = 4;

impl crate::J2kCudaEngine<'_> {
    /// Store exact-native RGBA U8 into one codec-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgba8_native_batch_contiguous_device(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
    ) -> Result<CudaKernelContiguousBatchOutput, CudaError> {
        self.store_rgba_native_batch(targets, NativeSampleStorage::U8)
    }

    /// Store exact-native RGBA U16 into one codec-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgba16_native_batch_contiguous_device(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
    ) -> Result<CudaKernelContiguousBatchOutput, CudaError> {
        self.store_rgba_native_batch(targets, NativeSampleStorage::U16)
    }

    /// Store exact-native signed RGBA I16 into one codec-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgbai16_native_batch_contiguous_device(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
    ) -> Result<CudaKernelContiguousBatchOutput, CudaError> {
        self.store_rgba_native_batch(targets, NativeSampleStorage::I16)
    }

    /// Enqueue exact-native RGBA U8 into one codec-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgba8_native_batch_contiguous_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
    ) -> Result<
        (
            CudaDeviceBuffer,
            Vec<CudaDeviceBufferRange>,
            CudaQueuedJ2kStoreBatch,
        ),
        CudaError,
    > {
        self.enqueue_owned_rgba_native_batch(targets, NativeSampleStorage::U8)
    }

    /// Enqueue exact-native RGBA U16 into one codec-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgba16_native_batch_contiguous_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
    ) -> Result<
        (
            CudaDeviceBuffer,
            Vec<CudaDeviceBufferRange>,
            CudaQueuedJ2kStoreBatch,
        ),
        CudaError,
    > {
        self.enqueue_owned_rgba_native_batch(targets, NativeSampleStorage::U16)
    }

    /// Enqueue exact-native signed RGBA I16 into one codec-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgbai16_native_batch_contiguous_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
    ) -> Result<
        (
            CudaDeviceBuffer,
            Vec<CudaDeviceBufferRange>,
            CudaQueuedJ2kStoreBatch,
        ),
        CudaError,
    > {
        self.enqueue_owned_rgba_native_batch(targets, NativeSampleStorage::I16)
    }

    fn store_rgba_native_batch(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
        storage: NativeSampleStorage,
    ) -> Result<CudaKernelContiguousBatchOutput, CudaError> {
        let (output, ranges, queued) = self.enqueue_owned_rgba_native_batch(targets, storage)?;
        queued.finish_owned(output, ranges)
    }

    fn enqueue_owned_rgba_native_batch(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
        storage: NativeSampleStorage,
    ) -> Result<
        (
            CudaDeviceBuffer,
            Vec<CudaDeviceBufferRange>,
            CudaQueuedJ2kStoreBatch,
        ),
        CudaError,
    > {
        let plan = validate_targets(self.context, targets, storage)?;
        let output = self.allocate(plan.total_bytes)?;
        // SAFETY: returned owners retain output and the caller retains planes.
        let queued =
            unsafe { self.enqueue_rgba_native(targets, &plan, output.device_ptr(), storage)? };
        Ok((output, plan.ranges, queued))
    }

    /// Enqueue RGBA U8 into validated caller-owned CUDA storage.
    #[doc(hidden)]
    pub unsafe fn j2k_store_rgba8_native_batch_into_external_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
        destination: &mut CudaExternalDeviceBufferViewMut<'_>,
    ) -> Result<(Vec<CudaDeviceBufferRange>, CudaQueuedJ2kStoreBatch), CudaError> {
        // SAFETY: forwarded lifetime and exclusivity contract.
        unsafe { self.enqueue_external_rgba_native(targets, destination, NativeSampleStorage::U8) }
    }

    /// Enqueue RGBA U16 into validated caller-owned CUDA storage.
    #[doc(hidden)]
    pub unsafe fn j2k_store_rgba16_native_batch_into_external_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
        destination: &mut CudaExternalDeviceBufferViewMut<'_>,
    ) -> Result<(Vec<CudaDeviceBufferRange>, CudaQueuedJ2kStoreBatch), CudaError> {
        // SAFETY: forwarded lifetime and exclusivity contract.
        unsafe { self.enqueue_external_rgba_native(targets, destination, NativeSampleStorage::U16) }
    }

    /// Enqueue signed RGBA I16 into validated caller-owned CUDA storage.
    #[doc(hidden)]
    pub unsafe fn j2k_store_rgbai16_native_batch_into_external_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
        destination: &mut CudaExternalDeviceBufferViewMut<'_>,
    ) -> Result<(Vec<CudaDeviceBufferRange>, CudaQueuedJ2kStoreBatch), CudaError> {
        // SAFETY: forwarded lifetime and exclusivity contract.
        unsafe { self.enqueue_external_rgba_native(targets, destination, NativeSampleStorage::I16) }
    }

    unsafe fn enqueue_external_rgba_native(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
        destination: &mut CudaExternalDeviceBufferViewMut<'_>,
        storage: NativeSampleStorage,
    ) -> Result<(Vec<CudaDeviceBufferRange>, CudaQueuedJ2kStoreBatch), CudaError> {
        let plan = validate_targets(self.context, targets, storage)?;
        let output_base = validate_external(self.context, destination, &plan, storage)?;
        // SAFETY: caller retains and excludes all source/destination storage.
        let queued = unsafe { self.enqueue_rgba_native(targets, &plan, output_base, storage)? };
        Ok((plan.ranges, queued))
    }

    unsafe fn enqueue_rgba_native(
        &self,
        targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
        plan: &StoreBatchPlan,
        output_base: u64,
        storage: NativeSampleStorage,
    ) -> Result<CudaQueuedJ2kStoreBatch, CudaError> {
        if plan.active_count == 0 {
            return Ok(CudaQueuedJ2kStoreBatch::empty());
        }
        let mut budget = HostPhaseBudget::new("CUDA exact-native RGBA batch job metadata");
        let mut jobs = budget.try_vec_with_capacity(plan.active_count)?;
        for entry in plan.active_targets(targets, output_base) {
            let (target, output_ptr) = entry?;
            jobs.push(CudaJ2kStoreRgbaNativeBatchJob {
                plane0_ptr: target.plane0.device_ptr(),
                plane1_ptr: target.plane1.device_ptr(),
                plane2_ptr: target.plane2.device_ptr(),
                plane3_ptr: target.plane3.device_ptr(),
                output_ptr,
                job: target.job,
                reserved_tail: 0,
            });
        }
        let kernel = match storage {
            NativeSampleStorage::U8 => BatchStoreKernel::Rgba8Native,
            NativeSampleStorage::U16 => BatchStoreKernel::Rgba16Native,
            NativeSampleStorage::I16 => BatchStoreKernel::RgbaI16Native,
        };
        // SAFETY: these records match the selected native kernel; the caller
        // retains the planes and destination until completion.
        unsafe {
            self.enqueue_store_descriptors(
                kernel,
                store_rgba_native_batch_jobs_as_bytes(&jobs),
                plan.max_pixels,
                plan.active_count,
            )
        }
    }
}
