// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::metal_types::{ComputePipelineState, Device};
use j2k_metal_support::{MetalPipelineLoader, MetalSupportError};

pub(in crate::engine) struct BufferKernels {
    pub(in crate::engine) zero_u32_buffer: ComputePipelineState,
    pub(in crate::engine) zero_u32_rects: ComputePipelineState,
    pub(in crate::engine) flag_failed_statuses: ComputePipelineState,
    pub(in crate::engine) zero_image_rows_if_failed: ComputePipelineState,
    pub(in crate::engine) validate_bytes_equal: ComputePipelineState,
    pub(in crate::engine) copy_interleaved_padded: ComputePipelineState,
    pub(in crate::engine) copy_rows: ComputePipelineState,
    pub(in crate::engine) copy_rows_rgb8_to_rgba8: ComputePipelineState,
}

impl BufferKernels {
    pub(super) fn new(device: &Device) -> Result<Self, MetalSupportError> {
        let source = super::super::shader_source::buffers_shader_source();
        let loader = MetalPipelineLoader::new(device, &source)?;
        Ok(Self {
            zero_u32_buffer: loader.pipeline("j2k_zero_u32_buffer")?,
            zero_u32_rects: loader.pipeline("j2k_zero_u32_rects")?,
            flag_failed_statuses: loader.pipeline("j2k_flag_failed_statuses")?,
            zero_image_rows_if_failed: loader.pipeline("j2k_zero_image_rows_if_failed")?,
            validate_bytes_equal: loader.pipeline("j2k_validate_bytes_equal")?,
            copy_interleaved_padded: loader.pipeline("j2k_copy_interleaved_padded")?,
            copy_rows: loader.pipeline("j2k_copy_rows")?,
            copy_rows_rgb8_to_rgba8: loader.pipeline("j2k_copy_rows_rgb8_to_rgba8")?,
        })
    }
}
