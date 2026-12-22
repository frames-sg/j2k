// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    bytes::{
        inverse_mct_job_as_bytes, store_gray16_job_as_bytes, store_gray8_job_as_bytes,
        store_rgb16_job_as_bytes, store_rgb16_mct_job_as_bytes, store_rgb8_job_as_bytes,
    },
    error::CudaError,
    execution::{CudaExecutionStats, CudaKernelOutput},
    memory::{checked_image_words, CudaDeviceBuffer},
};

use super::types::{
    CudaJ2kInverseMctJob, CudaJ2kStoreGray16Job, CudaJ2kStoreGray8Job, CudaJ2kStoreRgb16Job,
    CudaJ2kStoreRgb16MctJob, CudaJ2kStoreRgb8Job, CudaJ2kStoreRgb8MctJob,
    CudaJ2kStoreRgb8MctTarget,
};

mod batch;
mod batch_plan;
mod color_native_batch;
mod color_native_rgba_batch;
mod destination;
mod destination_groups;
mod expand;
mod grayscale_batch;
pub use grayscale_batch::CudaQueuedJ2kStoreBatch;
mod validation;

use destination::{validate_store_destination, zero_unwritten_store_output};
use validation::{
    validate_inverse_mct_planes_disjoint, validate_store_buffer_context, validate_store_plane,
};

#[derive(Clone, Copy)]
struct StoreWindow {
    output_size: (u32, u32),
    destination: (u32, u32),
    copy_size: (u32, u32),
}

impl crate::J2kCudaEngine<'_> {
    /// Store a device f32 component plane as tightly packed Gray8 pixels.
    #[doc(hidden)]
    pub fn j2k_store_gray8_device(
        &self,
        input: &CudaDeviceBuffer,
        job: CudaJ2kStoreGray8Job,
    ) -> Result<CudaKernelOutput, CudaError> {
        self.store_image(
            &[(input, job.input_width, job.source_x, job.source_y)],
            StoreWindow {
                output_size: (job.output_width, job.output_height),
                destination: (job.output_x, job.output_y),
                copy_size: (job.copy_width, job.copy_height),
            },
            1,
            1,
            store_gray8_job_as_bytes(&job),
            |output, params, pixels| self.launch_j2k_store_gray8(input, output, params, pixels),
        )
    }

    /// Store a device f32 component plane as tightly packed Gray16 pixels.
    #[doc(hidden)]
    pub fn j2k_store_gray16_device(
        &self,
        input: &CudaDeviceBuffer,
        job: CudaJ2kStoreGray16Job,
    ) -> Result<CudaKernelOutput, CudaError> {
        self.store_image(
            &[(input, job.input_width, job.source_x, job.source_y)],
            StoreWindow {
                output_size: (job.output_width, job.output_height),
                destination: (job.output_x, job.output_y),
                copy_size: (job.copy_width, job.copy_height),
            },
            1,
            2,
            store_gray16_job_as_bytes(&job),
            |output, params, pixels| self.launch_j2k_store_gray16(input, output, params, pixels),
        )
    }

    fn store_image(
        &self,
        sources: &[(&CudaDeviceBuffer, u32, u32, u32)],
        window: StoreWindow,
        channels: u8,
        bytes_per_sample: usize,
        job: &[u8],
        launch: impl FnOnce(&CudaDeviceBuffer, &CudaDeviceBuffer, usize) -> Result<(), CudaError>,
    ) -> Result<CudaKernelOutput, CudaError> {
        validate_store_buffer_context(
            self.context,
            sources.iter().map(|&(buffer, _, _, _)| buffer),
        )?;
        let (width, height) = window.output_size;
        let (copy_width, copy_height) = window.copy_size;
        let samples = checked_image_words(width, height, usize::from(channels))?;
        let output_bytes = samples
            .checked_mul(bytes_per_sample)
            .ok_or(CudaError::LengthTooLarge { len: samples })?;
        let pixels = checked_image_words(copy_width, copy_height, 1)?;
        let full = validate_store_destination(
            width,
            height,
            window.destination.0,
            window.destination.1,
            copy_width,
            copy_height,
            u32::from(channels),
        )?;
        if pixels != 0 {
            for &(plane, input_width, x, y) in sources {
                validate_store_plane(plane, input_width, x, y, copy_width, copy_height)?;
            }
        }
        let output = self.allocate(output_bytes)?;
        let clear_output = || -> Result<(), CudaError> {
            if zero_unwritten_store_output(self.context, &output, output_bytes, full)? {
                self.synchronize()?;
            }
            Ok(())
        };
        let execution = if output_bytes == 0 || pixels == 0 {
            clear_output()?;
            CudaExecutionStats::default()
        } else {
            let params = self.upload(job)?;
            clear_output()?;
            launch(&output, &params, pixels)?;
            CudaExecutionStats::new(1, 0, 1, false)
        };
        Ok(CudaKernelOutput {
            buffer: output,
            execution,
        })
    }

    /// Apply inverse RCT/ICT in place on three pairwise-disjoint device f32 component planes.
    #[doc(hidden)]
    pub fn j2k_inverse_mct_device(
        &self,
        plane0: &CudaDeviceBuffer,
        plane1: &CudaDeviceBuffer,
        plane2: &CudaDeviceBuffer,
        job: CudaJ2kInverseMctJob,
    ) -> Result<CudaExecutionStats, CudaError> {
        validate_store_buffer_context(self.context, [plane0, plane1, plane2])?;
        validate_inverse_mct_planes_disjoint([plane0, plane1, plane2])?;
        let bytes = (job.len as usize)
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or(CudaError::LengthTooLarge { len: usize::MAX })?;
        if bytes > plane0.byte_len() || bytes > plane1.byte_len() || bytes > plane2.byte_len() {
            return Err(CudaError::LengthTooLarge { len: bytes });
        }
        if job.len == 0 {
            return Ok(CudaExecutionStats::default());
        }

        let job_buffer = self.upload(inverse_mct_job_as_bytes(&job))?;
        self.launch_j2k_inverse_mct(plane0, plane1, plane2, &job_buffer, job.len as usize)?;
        Ok(CudaExecutionStats::new(1, 0, 1, false))
    }

    /// Store three device f32 component planes as tightly packed RGB8/RGBA8.
    #[doc(hidden)]
    pub fn j2k_store_rgb8_device(
        &self,
        plane0: &CudaDeviceBuffer,
        plane1: &CudaDeviceBuffer,
        plane2: &CudaDeviceBuffer,
        job: CudaJ2kStoreRgb8Job,
    ) -> Result<CudaKernelOutput, CudaError> {
        self.store_image(
            &[
                (plane0, job.input_width0, job.source_x0, job.source_y0),
                (plane1, job.input_width1, job.source_x1, job.source_y1),
                (plane2, job.input_width2, job.source_x2, job.source_y2),
            ],
            StoreWindow {
                output_size: (job.output_width, job.output_height),
                destination: (job.output_x, job.output_y),
                copy_size: (job.copy_width, job.copy_height),
            },
            if job.rgba == 0 { 3 } else { 4 },
            1,
            store_rgb8_job_as_bytes(&job),
            |output, params, pixels| {
                self.launch_j2k_store_rgb8(plane0, plane1, plane2, output, params, pixels)
            },
        )
    }

    /// Store three device f32 component planes as tightly packed RGB16/RGBA16.
    #[doc(hidden)]
    pub fn j2k_store_rgb16_device(
        &self,
        plane0: &CudaDeviceBuffer,
        plane1: &CudaDeviceBuffer,
        plane2: &CudaDeviceBuffer,
        job: CudaJ2kStoreRgb16Job,
    ) -> Result<CudaKernelOutput, CudaError> {
        self.store_image(
            &[
                (plane0, job.input_width0, job.source_x0, job.source_y0),
                (plane1, job.input_width1, job.source_x1, job.source_y1),
                (plane2, job.input_width2, job.source_x2, job.source_y2),
            ],
            StoreWindow {
                output_size: (job.output_width, job.output_height),
                destination: (job.output_x, job.output_y),
                copy_size: (job.copy_width, job.copy_height),
            },
            if job.rgba == 0 { 3 } else { 4 },
            2,
            store_rgb16_job_as_bytes(&job),
            |output, params, pixels| {
                self.launch_j2k_store_rgb16(plane0, plane1, plane2, output, params, pixels)
            },
        )
    }

    /// Apply inverse RCT/ICT and store tightly packed RGB8/RGBA8 in one dispatch.
    #[doc(hidden)]
    pub fn j2k_store_rgb8_mct_device(
        &self,
        plane0: &CudaDeviceBuffer,
        plane1: &CudaDeviceBuffer,
        plane2: &CudaDeviceBuffer,
        job: CudaJ2kStoreRgb8MctJob,
    ) -> Result<CudaKernelOutput, CudaError> {
        let batch = self.j2k_store_rgb8_mct_batch_device(&[CudaJ2kStoreRgb8MctTarget {
            plane0,
            plane1,
            plane2,
            job,
        }])?;
        let (mut outputs, execution) = batch.into_parts();
        let buffer = outputs.pop().ok_or_else(|| CudaError::InvalidArgument {
            message: "single RGB8 MCT batch store returned no output".to_string(),
        })?;
        Ok(CudaKernelOutput { buffer, execution })
    }

    /// Apply inverse RCT/ICT and store tightly packed RGB16/RGBA16 in one dispatch.
    #[doc(hidden)]
    pub fn j2k_store_rgb16_mct_device(
        &self,
        plane0: &CudaDeviceBuffer,
        plane1: &CudaDeviceBuffer,
        plane2: &CudaDeviceBuffer,
        job: CudaJ2kStoreRgb16MctJob,
    ) -> Result<CudaKernelOutput, CudaError> {
        let store = job.store;
        self.store_image(
            &[
                (plane0, store.input_width0, store.source_x0, store.source_y0),
                (plane1, store.input_width1, store.source_x1, store.source_y1),
                (plane2, store.input_width2, store.source_x2, store.source_y2),
            ],
            StoreWindow {
                output_size: (store.output_width, store.output_height),
                destination: (store.output_x, store.output_y),
                copy_size: (store.copy_width, store.copy_height),
            },
            if store.rgba == 0 { 3 } else { 4 },
            2,
            store_rgb16_mct_job_as_bytes(&job),
            |output, params, pixels| {
                self.launch_j2k_store_rgb16_mct(plane0, plane1, plane2, output, params, pixels)
            },
        )
    }
}

#[cfg(test)]
mod tests;
