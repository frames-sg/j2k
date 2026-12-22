// SPDX-License-Identifier: MIT OR Apache-2.0

use super::batch_plan::{NativeSampleStorage, StoreBatchPlan};

use crate::j2k_decode::store_launch::BatchStoreKernel;
use crate::{
    allocation::HostPhaseBudget,
    bytes::store_rgb_native_batch_jobs_as_bytes,
    error::CudaError,
    execution::CudaKernelContiguousBatchOutput,
    memory::{CudaDeviceBuffer, CudaDeviceBufferRange, CudaExternalDeviceBufferViewMut},
};

use super::CudaQueuedJ2kStoreBatch;
use crate::j2k_decode::types::{CudaJ2kStoreRgbNativeBatchJob, CudaJ2kStoreRgbNativeTarget};

mod plan;
use plan::{validate_external_destination, validate_native_rgb_targets};

impl crate::J2kCudaEngine<'_> {
    /// Store an exact-native RGB U8 batch into one J2K-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgb8_native_batch_contiguous_device(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
    ) -> Result<CudaKernelContiguousBatchOutput, CudaError> {
        self.store_rgb_native_batch_contiguous_device(targets, NativeSampleStorage::U8)
    }

    /// Enqueue exact-native RGB U8 output into one J2K-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgb8_native_batch_contiguous_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
    ) -> Result<
        (
            CudaDeviceBuffer,
            Vec<CudaDeviceBufferRange>,
            CudaQueuedJ2kStoreBatch,
        ),
        CudaError,
    > {
        self.store_rgb_native_batch_contiguous_device_enqueue(targets, NativeSampleStorage::U8)
    }

    /// Store an exact-native RGB U16 batch into one J2K-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgb16_native_batch_contiguous_device(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
    ) -> Result<CudaKernelContiguousBatchOutput, CudaError> {
        self.store_rgb_native_batch_contiguous_device(targets, NativeSampleStorage::U16)
    }

    /// Enqueue exact-native RGB U16 output into one J2K-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgb16_native_batch_contiguous_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
    ) -> Result<
        (
            CudaDeviceBuffer,
            Vec<CudaDeviceBufferRange>,
            CudaQueuedJ2kStoreBatch,
        ),
        CudaError,
    > {
        self.store_rgb_native_batch_contiguous_device_enqueue(targets, NativeSampleStorage::U16)
    }

    /// Store an exact-native signed RGB I16 batch into one J2K-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgbi16_native_batch_contiguous_device(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
    ) -> Result<CudaKernelContiguousBatchOutput, CudaError> {
        self.store_rgb_native_batch_contiguous_device(targets, NativeSampleStorage::I16)
    }

    /// Enqueue exact-native signed RGB I16 output into one J2K-owned allocation.
    #[doc(hidden)]
    pub fn j2k_store_rgbi16_native_batch_contiguous_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
    ) -> Result<
        (
            CudaDeviceBuffer,
            Vec<CudaDeviceBufferRange>,
            CudaQueuedJ2kStoreBatch,
        ),
        CudaError,
    > {
        self.store_rgb_native_batch_contiguous_device_enqueue(targets, NativeSampleStorage::I16)
    }

    fn store_rgb_native_batch_contiguous_device(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
        storage: NativeSampleStorage,
    ) -> Result<CudaKernelContiguousBatchOutput, CudaError> {
        let (output, ranges, queued) =
            self.store_rgb_native_batch_contiguous_device_enqueue(targets, storage)?;
        queued.finish_owned(output, ranges)
    }

    fn store_rgb_native_batch_contiguous_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
        storage: NativeSampleStorage,
    ) -> Result<
        (
            CudaDeviceBuffer,
            Vec<CudaDeviceBufferRange>,
            CudaQueuedJ2kStoreBatch,
        ),
        CudaError,
    > {
        let plan = validate_native_rgb_targets(self.context, targets, storage)?;
        let output = self.allocate(plan.total_bytes)?;
        // SAFETY: the returned owners retain the destination and every caller
        // retains the source planes until the queued guard is retired.
        let queued =
            unsafe { self.enqueue_rgb_native_batch(targets, &plan, output.device_ptr(), storage)? };
        let ranges = plan.ranges;
        Ok((output, ranges, queued))
    }

    /// Enqueue exact-native RGB U8 output into caller-owned CUDA storage.
    ///
    /// # Safety
    ///
    /// All source planes and the external destination must remain live and
    /// inaccessible until the returned completion owner is retired.
    #[doc(hidden)]
    pub unsafe fn j2k_store_rgb8_native_batch_into_external_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
        destination: &mut CudaExternalDeviceBufferViewMut<'_>,
    ) -> Result<(Vec<CudaDeviceBufferRange>, CudaQueuedJ2kStoreBatch), CudaError> {
        // SAFETY: forwarded from the caller after validating the destination.
        unsafe {
            self.store_rgb_native_batch_into_external_device_enqueue(
                targets,
                destination,
                NativeSampleStorage::U8,
            )
        }
    }

    /// Enqueue exact-native RGB U16 output into caller-owned CUDA storage.
    ///
    /// # Safety
    ///
    /// All source planes and the external destination must remain live and
    /// inaccessible until the returned completion owner is retired.
    #[doc(hidden)]
    pub unsafe fn j2k_store_rgb16_native_batch_into_external_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
        destination: &mut CudaExternalDeviceBufferViewMut<'_>,
    ) -> Result<(Vec<CudaDeviceBufferRange>, CudaQueuedJ2kStoreBatch), CudaError> {
        // SAFETY: forwarded from the caller after validating the destination.
        unsafe {
            self.store_rgb_native_batch_into_external_device_enqueue(
                targets,
                destination,
                NativeSampleStorage::U16,
            )
        }
    }

    /// Enqueue exact-native signed RGB I16 output into caller-owned CUDA storage.
    ///
    /// # Safety
    ///
    /// All source planes and the external destination must remain live and
    /// inaccessible until the returned completion owner is retired.
    #[doc(hidden)]
    pub unsafe fn j2k_store_rgbi16_native_batch_into_external_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
        destination: &mut CudaExternalDeviceBufferViewMut<'_>,
    ) -> Result<(Vec<CudaDeviceBufferRange>, CudaQueuedJ2kStoreBatch), CudaError> {
        // SAFETY: forwarded from the caller after validating the destination.
        unsafe {
            self.store_rgb_native_batch_into_external_device_enqueue(
                targets,
                destination,
                NativeSampleStorage::I16,
            )
        }
    }

    unsafe fn store_rgb_native_batch_into_external_device_enqueue(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
        destination: &mut CudaExternalDeviceBufferViewMut<'_>,
        storage: NativeSampleStorage,
    ) -> Result<(Vec<CudaDeviceBufferRange>, CudaQueuedJ2kStoreBatch), CudaError> {
        let plan = validate_native_rgb_targets(self.context, targets, storage)?;
        let output_base = validate_external_destination(self.context, destination, &plan, storage)?;
        // SAFETY: caller retains every source and destination owner through
        // the returned completion guard.
        let queued =
            unsafe { self.enqueue_rgb_native_batch(targets, &plan, output_base, storage)? };
        Ok((plan.ranges, queued))
    }

    unsafe fn enqueue_rgb_native_batch(
        &self,
        targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
        plan: &StoreBatchPlan,
        output_base: u64,
        storage: NativeSampleStorage,
    ) -> Result<CudaQueuedJ2kStoreBatch, CudaError> {
        if plan.active_count == 0 {
            return Ok(CudaQueuedJ2kStoreBatch::empty());
        }
        let mut budget = HostPhaseBudget::new("CUDA exact-native RGB batch job metadata");
        let mut jobs = budget.try_vec_with_capacity(plan.active_count)?;
        for entry in plan.active_targets(targets, output_base) {
            let (target, output_ptr) = entry?;
            jobs.push(CudaJ2kStoreRgbNativeBatchJob {
                plane0_ptr: target.plane0.device_ptr(),
                plane1_ptr: target.plane1.device_ptr(),
                plane2_ptr: target.plane2.device_ptr(),
                output_ptr,
                job: target.job,
            });
        }
        let kernel = match storage {
            NativeSampleStorage::U8 => BatchStoreKernel::Rgb8Native,
            NativeSampleStorage::U16 => BatchStoreKernel::Rgb16Native,
            NativeSampleStorage::I16 => BatchStoreKernel::RgbI16Native,
        };
        // SAFETY: these records match the selected native kernel; the caller
        // retains the planes and destination until completion.
        unsafe {
            self.enqueue_store_descriptors(
                kernel,
                store_rgb_native_batch_jobs_as_bytes(&jobs),
                plan.max_pixels,
                plan.active_count,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::validation::{
        NATIVE_COLOR_LAYOUT_NCHW, NATIVE_COLOR_LAYOUT_NHWC,
        NATIVE_COLOR_TRANSFORM_IRREVERSIBLE_NO_MCT, NATIVE_COLOR_TRANSFORM_NONE,
    };
    use super::NativeSampleStorage;

    #[test]
    fn native_storage_precision_and_layout_codes() {
        assert_eq!(NativeSampleStorage::U8.max_precision(), 8);
        assert_eq!(NativeSampleStorage::U16.max_precision(), 16);
        assert_eq!(NativeSampleStorage::I16.max_precision(), 16);
        assert_eq!((NATIVE_COLOR_LAYOUT_NHWC, NATIVE_COLOR_LAYOUT_NCHW), (0, 1));
        assert_eq!(
            (
                NATIVE_COLOR_TRANSFORM_NONE,
                NATIVE_COLOR_TRANSFORM_IRREVERSIBLE_NO_MCT,
            ),
            (0, 3)
        );
    }
}
