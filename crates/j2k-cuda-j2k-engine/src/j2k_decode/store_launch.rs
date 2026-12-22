// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    error::CudaError,
    execution::cuda_kernel_param,
    kernels::{j2k_forward_rct_launch_geometry, j2k_store_batch_launch_geometry, CudaKernel},
    memory::CudaDeviceBuffer,
};

/// Store kernels that take one device array of job descriptors.
#[derive(Clone, Copy)]
pub(super) enum BatchStoreKernel {
    Gray8,
    Gray16,
    GrayI16,
    Rgb8Mct,
    Rgb8Native,
    Rgb16Native,
    RgbI16Native,
    Rgba8Native,
    Rgba16Native,
    RgbaI16Native,
}

impl crate::J2kCudaEngine<'_> {
    pub(in crate::j2k_decode) fn launch_j2k_store_gray8(
        &self,
        input: &CudaDeviceBuffer,
        output: &CudaDeviceBuffer,
        job: &CudaDeviceBuffer,
        pixels: usize,
    ) -> Result<(), CudaError> {
        self.launch_gray_store(CudaKernel::J2kStoreGray8, input, output, job, pixels)
    }

    pub(in crate::j2k_decode) fn launch_j2k_store_gray16(
        &self,
        input: &CudaDeviceBuffer,
        output: &CudaDeviceBuffer,
        job: &CudaDeviceBuffer,
        pixels: usize,
    ) -> Result<(), CudaError> {
        self.launch_gray_store(CudaKernel::J2kStoreGray16, input, output, job, pixels)
    }

    pub(in crate::j2k_decode) fn launch_j2k_expand_sampled_plane(
        &self,
        input: &CudaDeviceBuffer,
        output: &CudaDeviceBuffer,
        job: &CudaDeviceBuffer,
        samples: usize,
    ) -> Result<(), CudaError> {
        let function = Self::j2k_decode_store_kernel_function(CudaKernel::J2kExpandSampledPlane)?;
        let mut input_ptr = input.device_ptr();
        let mut output_ptr = output.device_ptr();
        let mut job_ptr = job.device_ptr();
        let mut params = cuda_kernel_params!(input_ptr, output_ptr, job_ptr);
        let geometry = j2k_forward_rct_launch_geometry(samples)
            .ok_or(CudaError::LengthTooLarge { len: samples })?;
        self.launch_kernel(function, geometry, &mut params)
    }

    pub(in crate::j2k_decode) fn launch_j2k_inverse_mct(
        &self,
        plane0: &CudaDeviceBuffer,
        plane1: &CudaDeviceBuffer,
        plane2: &CudaDeviceBuffer,
        job: &CudaDeviceBuffer,
        len: usize,
    ) -> Result<(), CudaError> {
        let function = Self::j2k_decode_store_kernel_function(CudaKernel::J2kInverseMct)?;
        let mut plane0_ptr = plane0.device_ptr();
        let mut plane1_ptr = plane1.device_ptr();
        let mut plane2_ptr = plane2.device_ptr();
        let mut job_ptr = job.device_ptr();
        let mut params = cuda_kernel_params!(plane0_ptr, plane1_ptr, plane2_ptr, job_ptr);
        let geometry =
            j2k_forward_rct_launch_geometry(len).ok_or(CudaError::LengthTooLarge { len })?;
        self.launch_kernel(function, geometry, &mut params)
    }

    pub(in crate::j2k_decode) fn launch_j2k_store_rgb8(
        &self,
        plane0: &CudaDeviceBuffer,
        plane1: &CudaDeviceBuffer,
        plane2: &CudaDeviceBuffer,
        output: &CudaDeviceBuffer,
        job: &CudaDeviceBuffer,
        pixels: usize,
    ) -> Result<(), CudaError> {
        self.launch_rgb_store(
            CudaKernel::J2kStoreRgb8,
            [plane0, plane1, plane2],
            output,
            job,
            pixels,
        )
    }

    pub(in crate::j2k_decode) fn launch_j2k_store_rgb16(
        &self,
        plane0: &CudaDeviceBuffer,
        plane1: &CudaDeviceBuffer,
        plane2: &CudaDeviceBuffer,
        output: &CudaDeviceBuffer,
        job: &CudaDeviceBuffer,
        pixels: usize,
    ) -> Result<(), CudaError> {
        self.launch_rgb_store(
            CudaKernel::J2kStoreRgb16,
            [plane0, plane1, plane2],
            output,
            job,
            pixels,
        )
    }

    pub(in crate::j2k_decode) fn launch_j2k_store_rgb16_mct(
        &self,
        plane0: &CudaDeviceBuffer,
        plane1: &CudaDeviceBuffer,
        plane2: &CudaDeviceBuffer,
        output: &CudaDeviceBuffer,
        job: &CudaDeviceBuffer,
        pixels: usize,
    ) -> Result<(), CudaError> {
        self.launch_rgb_store(
            CudaKernel::J2kStoreRgb16Mct,
            [plane0, plane1, plane2],
            output,
            job,
            pixels,
        )
    }

    pub(in crate::j2k_decode) unsafe fn launch_j2k_idwt_vertical_rgb8_mct_batch_enqueue(
        &self,
        jobs: &CudaDeviceBuffer,
        max_tiles: usize,
        job_count: usize,
    ) -> Result<(), CudaError> {
        let function =
            Self::j2k_decode_store_kernel_function(CudaKernel::J2kIdwtVerticalRgb8MctBatch)?;
        let mut jobs_ptr = jobs.device_ptr();
        let mut params = cuda_kernel_params!(jobs_ptr);
        let geometry = crate::kernels::CudaLaunchGeometry::new(
            (
                u32::try_from(max_tiles)
                    .map_err(|_| CudaError::LengthTooLarge { len: max_tiles })?,
                u32::try_from(job_count)
                    .map_err(|_| CudaError::LengthTooLarge { len: job_count })?,
                1,
            ),
            (j2k_codec_math::dwt::FUSED_VERTICAL_TILE_THREADS, 1, 1),
        )
        .ok_or(CudaError::LengthTooLarge { len: max_tiles })?;
        self.launch_kernel_async(function, geometry, &mut params)
    }

    fn launch_gray_store(
        &self,
        kernel: CudaKernel,
        input: &CudaDeviceBuffer,
        output: &CudaDeviceBuffer,
        job: &CudaDeviceBuffer,
        pixels: usize,
    ) -> Result<(), CudaError> {
        let function = Self::j2k_decode_store_kernel_function(kernel)?;
        let mut input_ptr = input.device_ptr();
        let mut output_ptr = output.device_ptr();
        let mut job_ptr = job.device_ptr();
        let mut params = cuda_kernel_params!(input_ptr, output_ptr, job_ptr);
        let geometry = j2k_forward_rct_launch_geometry(pixels)
            .ok_or(CudaError::LengthTooLarge { len: pixels })?;
        self.launch_kernel(function, geometry, &mut params)
    }

    fn launch_rgb_store(
        &self,
        kernel: CudaKernel,
        planes: [&CudaDeviceBuffer; 3],
        output: &CudaDeviceBuffer,
        job: &CudaDeviceBuffer,
        pixels: usize,
    ) -> Result<(), CudaError> {
        let function = Self::j2k_decode_store_kernel_function(kernel)?;
        let mut plane0_ptr = planes[0].device_ptr();
        let mut plane1_ptr = planes[1].device_ptr();
        let mut plane2_ptr = planes[2].device_ptr();
        let mut output_ptr = output.device_ptr();
        let mut job_ptr = job.device_ptr();
        let mut params =
            cuda_kernel_params!(plane0_ptr, plane1_ptr, plane2_ptr, output_ptr, job_ptr);
        let geometry = j2k_forward_rct_launch_geometry(pixels)
            .ok_or(CudaError::LengthTooLarge { len: pixels })?;
        self.launch_kernel(function, geometry, &mut params)
    }

    /// # Safety
    /// The uploaded descriptors must match the selected kernel. The caller
    /// retains their buffer and referenced planes until the stream completes.
    pub(super) unsafe fn launch_store_batch_async(
        &self,
        kernel: BatchStoreKernel,
        jobs: &CudaDeviceBuffer,
        max_pixels: usize,
        job_count: usize,
    ) -> Result<(), CudaError> {
        let function = Self::j2k_decode_store_kernel_function(match kernel {
            BatchStoreKernel::Gray8 => CudaKernel::J2kStoreGray8Batch,
            BatchStoreKernel::Gray16 => CudaKernel::J2kStoreGray16Batch,
            BatchStoreKernel::GrayI16 => CudaKernel::J2kStoreGrayI16Batch,
            BatchStoreKernel::Rgb8Mct => CudaKernel::J2kStoreRgb8MctBatch,
            BatchStoreKernel::Rgb8Native => CudaKernel::J2kStoreRgb8NativeBatch,
            BatchStoreKernel::Rgb16Native => CudaKernel::J2kStoreRgb16NativeBatch,
            BatchStoreKernel::RgbI16Native => CudaKernel::J2kStoreRgbI16NativeBatch,
            BatchStoreKernel::Rgba8Native => CudaKernel::J2kStoreRgba8NativeBatch,
            BatchStoreKernel::Rgba16Native => CudaKernel::J2kStoreRgba16NativeBatch,
            BatchStoreKernel::RgbaI16Native => CudaKernel::J2kStoreRgbaI16NativeBatch,
        })?;
        let mut jobs_ptr = jobs.device_ptr();
        let mut params = cuda_kernel_params!(jobs_ptr);
        let geometry = j2k_store_batch_launch_geometry(max_pixels, job_count)
            .ok_or(CudaError::LengthTooLarge { len: max_pixels })?;
        self.launch_kernel_async(function, geometry, &mut params)
    }

    fn j2k_decode_store_kernel_function(
        kernel: CudaKernel,
    ) -> Result<crate::driver::CuFunction, CudaError> {
        kernel.spec()
    }
}
