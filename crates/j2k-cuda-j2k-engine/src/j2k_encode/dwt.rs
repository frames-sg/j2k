// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(test)]
mod tests;
mod validation;

use j2k_types::J2kWaveletTransform;

use crate::{
    allocation::{try_vec_from_slice, try_vec_with_capacity, HostPhaseBudget},
    bytes::f32_slice_as_bytes,
    error::CudaError,
    execution::CudaExecutionStats,
    j2k_decode::active_dwt53_buffers,
    kernels::CudaKernel,
    memory::CudaDeviceBuffer,
};

use super::{
    validate_encode_buffer_context, CudaDwt53LevelPass, CudaDwt53LevelShape, CudaDwt53Output,
    CudaDwt53Pass, CudaDwt97Output, CudaJ2kResidentComponents, CudaResidentDwt53Output,
    CudaResidentDwt97Output,
};
use validation::validate_forward_dwt_request;

struct ForwardDwtOutput<B> {
    coefficients: B,
    levels: Vec<CudaDwt53LevelShape>,
    ll_width: u32,
    ll_height: u32,
    execution: CudaExecutionStats,
}

impl crate::J2kCudaEngine<'_> {
    /// Run the reversible 5/3 forward DWT stage on one component plane.
    #[doc(hidden)]
    pub fn j2k_forward_dwt53(
        &self,
        samples: &[f32],
        width: u32,
        height: u32,
        num_levels: u8,
    ) -> Result<CudaDwt53Output, CudaError> {
        self.j2k_forward_dwt53_at_origin(samples, width, height, num_levels, (0, 0))
    }

    /// Run forward DWT with an absolute tile-component origin.
    #[doc(hidden)]
    pub fn j2k_forward_dwt53_at_origin(
        &self,
        samples: &[f32],
        width: u32,
        height: u32,
        num_levels: u8,
        origin: (u32, u32),
    ) -> Result<CudaDwt53Output, CudaError> {
        let result = self.forward_dwt_samples(
            samples,
            (width, height),
            num_levels,
            origin,
            J2kWaveletTransform::Reversible53,
        )?;
        Ok(CudaDwt53Output {
            transformed: result.coefficients,
            levels: result.levels,
            ll_width: result.ll_width,
            ll_height: result.ll_height,
            execution: result.execution,
        })
    }

    /// Run the reversible 5/3 forward DWT on one resident component plane.
    #[doc(hidden)]
    pub fn j2k_forward_dwt53_resident_component(
        &self,
        components: &CudaJ2kResidentComponents,
        component: u8,
        width: u32,
        height: u32,
        num_levels: u8,
    ) -> Result<CudaResidentDwt53Output, CudaError> {
        let result = self.forward_dwt_component(
            components,
            component,
            (width, height),
            num_levels,
            J2kWaveletTransform::Reversible53,
        )?;
        Ok(CudaResidentDwt53Output {
            buffer: result.coefficients,
            sample_count: components.num_pixels,
            levels: result.levels,
            ll_width: result.ll_width,
            ll_height: result.ll_height,
            execution: result.execution,
        })
    }

    /// Run the irreversible 9/7 forward DWT stage on one component plane.
    #[doc(hidden)]
    pub fn j2k_forward_dwt97(
        &self,
        samples: &[f32],
        width: u32,
        height: u32,
        num_levels: u8,
    ) -> Result<CudaDwt97Output, CudaError> {
        self.j2k_forward_dwt97_at_origin(samples, width, height, num_levels, (0, 0))
    }

    /// Run forward DWT with an absolute tile-component origin.
    #[doc(hidden)]
    pub fn j2k_forward_dwt97_at_origin(
        &self,
        samples: &[f32],
        width: u32,
        height: u32,
        num_levels: u8,
        origin: (u32, u32),
    ) -> Result<CudaDwt97Output, CudaError> {
        let result = self.forward_dwt_samples(
            samples,
            (width, height),
            num_levels,
            origin,
            J2kWaveletTransform::Irreversible97,
        )?;
        Ok(CudaDwt97Output {
            transformed: result.coefficients,
            levels: result.levels,
            ll_width: result.ll_width,
            ll_height: result.ll_height,
            execution: result.execution,
        })
    }

    /// Run the irreversible 9/7 forward DWT on one resident component plane.
    #[doc(hidden)]
    pub fn j2k_forward_dwt97_resident_component(
        &self,
        components: &CudaJ2kResidentComponents,
        component: u8,
        width: u32,
        height: u32,
        num_levels: u8,
    ) -> Result<CudaResidentDwt97Output, CudaError> {
        let result = self.forward_dwt_component(
            components,
            component,
            (width, height),
            num_levels,
            J2kWaveletTransform::Irreversible97,
        )?;
        Ok(CudaResidentDwt97Output {
            buffer: result.coefficients,
            sample_count: components.num_pixels,
            levels: result.levels,
            ll_width: result.ll_width,
            ll_height: result.ll_height,
            execution: result.execution,
        })
    }

    fn forward_dwt_samples(
        &self,
        samples: &[f32],
        dimensions: (u32, u32),
        num_levels: u8,
        origin: (u32, u32),
        wavelet: J2kWaveletTransform,
    ) -> Result<ForwardDwtOutput<Vec<f32>>, CudaError> {
        let (width, height) = dimensions;
        validate_sample_count(samples.len(), width, height)?;
        validation::validate_forward_dwt_origin(width, height, origin)?;
        validate_forward_dwt_request(width, height, num_levels)?;
        if samples.is_empty() || num_levels == 0 {
            return Ok(ForwardDwtOutput {
                coefficients: try_vec_from_slice(samples)?,
                levels: Vec::new(),
                ll_width: width,
                ll_height: height,
                execution: CudaExecutionStats::default(),
            });
        }

        self.prepare_operation()?;
        let buffer_a = self.upload(f32_slice_as_bytes(samples))?;
        let resident = self.forward_dwt_buffer(
            buffer_a,
            samples.len(),
            dimensions,
            num_levels,
            0,
            origin,
            wavelet,
        )?;
        let mut host_budget = HostPhaseBudget::new(match wavelet {
            J2kWaveletTransform::Reversible53 => "CUDA forward 5/3 DWT host output",
            J2kWaveletTransform::Irreversible97 => "CUDA forward 9/7 DWT host output",
        });
        host_budget.account_vec(&resident.levels)?;
        let transformed = super::readback::download_dwt_coefficients(
            &resident.coefficients,
            samples.len(),
            &mut host_budget,
        )?;
        let levels = host_budget.try_vec_from_slice(&resident.levels)?;
        Ok(ForwardDwtOutput {
            coefficients: transformed,
            levels,
            ll_width: resident.ll_width,
            ll_height: resident.ll_height,
            execution: resident.execution,
        })
    }

    fn forward_dwt_component(
        &self,
        components: &CudaJ2kResidentComponents,
        component: u8,
        dimensions: (u32, u32),
        num_levels: u8,
        wavelet: J2kWaveletTransform,
    ) -> Result<ForwardDwtOutput<CudaDeviceBuffer>, CudaError> {
        let (width, height) = dimensions;
        validate_encode_buffer_context(self.context, [&components.buffer])?;
        validate_sample_count(components.num_pixels, width, height)?;
        validate_forward_dwt_request(width, height, num_levels)?;

        let plane_range = components.component_plane_byte_range(component)?;
        let byte_len = plane_range.len();
        let buffer_a =
            self.copy_device_range_to_device_with_kernel(&components.buffer, plane_range)?;
        let copy_dispatches = usize::from(byte_len != 0);
        self.forward_dwt_buffer(
            buffer_a,
            components.num_pixels,
            dimensions,
            num_levels,
            copy_dispatches,
            (0, 0),
            wavelet,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "resident transforms track the buffer owner, its shape, the absolute tile origin and incoming device copies"
    )]
    fn forward_dwt_buffer(
        &self,
        buffer_a: CudaDeviceBuffer,
        sample_count: usize,
        dimensions: (u32, u32),
        num_levels: u8,
        initial_copy_dispatches: usize,
        origin: (u32, u32),
        wavelet: J2kWaveletTransform,
    ) -> Result<ForwardDwtOutput<CudaDeviceBuffer>, CudaError> {
        let (width, height) = dimensions;
        if sample_count == 0 || num_levels == 0 {
            return Ok(ForwardDwtOutput {
                coefficients: buffer_a,
                levels: Vec::new(),
                ll_width: width,
                ll_height: height,
                execution: CudaExecutionStats::new(
                    initial_copy_dispatches,
                    initial_copy_dispatches,
                    0,
                    false,
                ),
            });
        }

        let buffer_b = self.allocate(
            sample_count
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or(CudaError::LengthTooLarge { len: sample_count })?,
        )?;
        let mut current_width = width;
        let mut current_height = height;
        let mut level_origin = origin;
        let mut levels = try_vec_with_capacity(usize::from(num_levels))?;
        let mut dispatches = 0usize;
        let mut active_is_a = true;

        // The level passes ping-pong between the two buffers in queue order on
        // the default stream; one wait at the end lets the idle buffer be
        // released and the caller use the active one.
        self.complete_launches(|| {
            for _ in 0..num_levels {
                if current_width < 2 && current_height < 2 {
                    break;
                }
                let (level_dispatches, level_shape) = self.launch_forward_dwt_level(
                    wavelet,
                    &buffer_a,
                    &buffer_b,
                    &mut active_is_a,
                    CudaDwt53LevelPass {
                        origin: level_origin,
                        full_width: width,
                        current_width,
                        current_height,
                    },
                )?;
                dispatches = dispatches.saturating_add(level_dispatches);
                levels.push(level_shape);
                current_width = level_shape.low_width;
                current_height = level_shape.low_height;
                level_origin = (level_origin.0.div_ceil(2), level_origin.1.div_ceil(2));
            }
            Ok(())
        })?;

        let buffer = if active_is_a { buffer_a } else { buffer_b };
        Ok(ForwardDwtOutput {
            coefficients: buffer,
            levels,
            ll_width: current_width,
            ll_height: current_height,
            execution: CudaExecutionStats::new(
                initial_copy_dispatches.saturating_add(dispatches),
                initial_copy_dispatches,
                0,
                false,
            ),
        })
    }

    fn launch_forward_dwt_level(
        &self,
        wavelet: J2kWaveletTransform,
        buffer_a: &CudaDeviceBuffer,
        buffer_b: &CudaDeviceBuffer,
        active_is_a: &mut bool,
        pass: CudaDwt53LevelPass,
    ) -> Result<(usize, CudaDwt53LevelShape), CudaError> {
        let (vertical, horizontal) = match wavelet {
            J2kWaveletTransform::Reversible53 => (
                CudaKernel::J2kForwardDwt53Vertical,
                CudaKernel::J2kForwardDwt53Horizontal,
            ),
            J2kWaveletTransform::Irreversible97 => (
                CudaKernel::J2kForwardDwt97Vertical,
                CudaKernel::J2kForwardDwt97Horizontal,
            ),
        };
        let dimensions = j2k_types::encode_geometry::encode_dwt_level_dimensions_at_origin(
            pass.current_width,
            pass.current_height,
            pass.origin,
        );
        let low_width = dimensions.low_width;
        let low_height = dimensions.low_height;
        let mut dispatches = 0usize;

        if pass.current_height >= 2 {
            let (input, output) = active_dwt53_buffers(buffer_a, buffer_b, *active_is_a);
            self.launch_j2k_forward_dwt53_pass(
                vertical,
                input,
                output,
                CudaDwt53Pass {
                    full_width: pass.full_width,
                    current_width: pass.current_width,
                    current_height: pass.current_height,
                    low_extent: low_height,
                    phase: pass.origin.1 & 1,
                },
            )?;
            *active_is_a = !*active_is_a;
            dispatches = dispatches.saturating_add(1);
        }

        if pass.current_width >= 2 {
            let (input, output) = active_dwt53_buffers(buffer_a, buffer_b, *active_is_a);
            self.launch_j2k_forward_dwt53_pass(
                horizontal,
                input,
                output,
                CudaDwt53Pass {
                    full_width: pass.full_width,
                    current_width: pass.current_width,
                    current_height: pass.current_height,
                    low_extent: low_width,
                    phase: pass.origin.0 & 1,
                },
            )?;
            *active_is_a = !*active_is_a;
            dispatches = dispatches.saturating_add(1);
        }

        Ok((
            dispatches,
            CudaDwt53LevelShape {
                width: pass.current_width,
                height: pass.current_height,
                low_width,
                low_height,
                high_width: dimensions.high_width,
                high_height: dimensions.high_height,
            },
        ))
    }
}

fn validate_sample_count(count: usize, width: u32, height: u32) -> Result<(), CudaError> {
    if (width as usize).checked_mul(height as usize) != Some(count) {
        return Err(CudaError::ImageTooLarge {
            width,
            height,
            channels: 1,
        });
    }
    Ok(())
}
