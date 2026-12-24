// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;

#[cfg(test)]
use super::test_counters;
use super::{
    active_forward_dwt53_buffers, copied_slice_buffer, dispatch_2d_pipeline, dispatch_3d_pipeline,
    dispatch_forward_dwt53_batched_pass, dispatch_forward_dwt53_pass, hybrid_stage_signpost,
    label_compute_encoder, new_compute_command_encoder, new_resident_encode_command_buffer, Buffer,
    CommandBuffer, CommandBufferRef, Error, J2kBatchedPacketPayloadCopyDispatch,
    J2kForwardDwt53BatchedParams, J2kForwardDwt53Params, J2kForwardRctParams,
    J2kLosslessCoefficientJob, J2kLosslessDeinterleaveParams, J2kLosslessDevicePrepareJob,
    J2kPacketPayloadCopyParams, MetalRuntime, PACKET_PAYLOAD_COPY_BYTES_PER_STRIPE,
    PACKET_PAYLOAD_COPY_STRIPES_PER_JOB,
};

pub(in crate::engine) struct ForwardDwt53SplitProfile<T> {
    pub(in crate::engine) active: T,
    pub(in crate::engine) vertical_command_buffers: Vec<CommandBuffer>,
    pub(in crate::engine) horizontal_command_buffers: Vec<CommandBuffer>,
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_batched_packet_payload_copy(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    dispatch: J2kBatchedPacketPayloadCopyDispatch<'_>,
) -> Result<bool, Error> {
    if dispatch.tile_count == 0 || dispatch.max_payload_copy_jobs_per_tile == 0 {
        return Ok(false);
    }

    let signpost = hybrid_stage_signpost(dispatch.signpost_name);
    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, dispatch.label);
    encoder.setComputePipelineState(&runtime.encode()?.packet_payload_copy_batched);
    encoder.set_buffer(0, Some(dispatch.payload_buffer), 0);
    encoder.set_buffer(1, Some(dispatch.packet_output_buffer), 0);
    encoder.set_buffer(2, Some(dispatch.packet_job_buffer), 0);
    encoder.set_buffer(3, Some(dispatch.packet_status_buffer), 0);
    encoder.set_buffer(4, Some(dispatch.packet_payload_copy_job_buffer), 0);
    let params = J2kPacketPayloadCopyParams {
        bytes_per_thread: PACKET_PAYLOAD_COPY_BYTES_PER_STRIPE,
        stripes_per_job: PACKET_PAYLOAD_COPY_STRIPES_PER_JOB,
    };
    encoder.set_bytes::<J2kPacketPayloadCopyParams>(5, &params);
    encoder.dispatch_threads(
        j2k_metal_support::mtl_size(
            dispatch.max_payload_copy_jobs_per_tile,
            dispatch.tile_count,
            u64::from(PACKET_PAYLOAD_COPY_STRIPES_PER_JOB),
        ),
        j2k_metal_support::mtl_size(
            runtime
                .encode()?
                .packet_payload_copy_batched
                .threadExecutionWidth()
                .max(1) as u64,
            1,
            1,
        ),
    );
    encoder.endEncoding();
    drop(signpost);
    Ok(true)
}

/// The input's byte offset and the sample layout the deinterleave kernels read.
#[cfg(target_os = "macos")]
pub(in crate::engine) fn lossless_deinterleave_params(
    job: J2kLosslessDevicePrepareJob<'_>,
) -> Result<(u64, J2kLosslessDeinterleaveParams), Error> {
    let input_byte_offset =
        u64::try_from(job.input_byte_offset).map_err(|_| Error::MetalKernel {
            message: "J2K Metal resident encode input offset exceeds u64".to_string(),
        })?;
    let src_row_bytes = usize::try_from(job.input_width)
        .ok()
        .and_then(|width| width.checked_mul(usize::from(job.component_count)))
        .and_then(|samples| samples.checked_mul(usize::from(job.bytes_per_sample)))
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K Metal resident encode input row size overflow".to_string(),
        })?;
    let src_stride = crate::engine::j2k_u32_source_row_stride(
        job.input_pitch_bytes,
        job.input_height,
        src_row_bytes,
    )?;
    let sample_offset = if job.bit_depth == 0 || job.bit_depth > 16 {
        return Err(Error::MetalKernel {
            message: "J2K Metal resident encode bit depth must be 1-16".to_string(),
        });
    } else {
        1u32 << (u32::from(job.bit_depth) - 1)
    };
    let params = J2kLosslessDeinterleaveParams {
        src_width: job.input_width,
        src_height: job.input_height,
        src_stride,
        dst_width: job.output_width,
        dst_height: job.output_height,
        components: u32::from(job.component_count),
        bytes_per_sample: u32::from(job.bytes_per_sample),
        bit_depth: u32::from(job.bit_depth),
        sample_offset,
        signed_samples: 0,
    };
    Ok((input_byte_offset, params))
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_lossless_deinterleave(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    job: J2kLosslessDevicePrepareJob<'_>,
    plane0: &Buffer,
    plane1: &Buffer,
    plane2: &Buffer,
) -> Result<(), Error> {
    let (input_byte_offset, params) = lossless_deinterleave_params(job)?;
    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, "J2K coefficient prep deinterleave");
    encoder.setComputePipelineState(&runtime.encode()?.lossless_deinterleave_to_planes);
    encoder.set_buffer(0, Some(job.input), input_byte_offset);
    encoder.set_buffer(1, Some(plane0), 0);
    encoder.set_buffer(2, Some(plane1), 0);
    encoder.set_buffer(3, Some(plane2), 0);
    encoder.set_bytes::<J2kLosslessDeinterleaveParams>(4, &params);
    encoder.set_buffer(5, Some(plane2), 0);
    dispatch_2d_pipeline(
        &encoder,
        &runtime.encode()?.lossless_deinterleave_to_planes,
        (job.output_width, job.output_height),
    );
    encoder.endEncoding();
    Ok(())
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_lossless_deinterleave_rct_rgb8(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    job: J2kLosslessDevicePrepareJob<'_>,
    plane0: &Buffer,
    plane1: &Buffer,
    plane2: &Buffer,
    status_buffer: &Buffer,
) -> Result<(), Error> {
    let (input_byte_offset, params) = lossless_deinterleave_params(job)?;
    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, "J2K coefficient prep deinterleave + RCT");
    encoder.setComputePipelineState(&runtime.encode()?.lossless_deinterleave_rct_rgb8_to_planes);
    encoder.set_buffer(0, Some(job.input), input_byte_offset);
    encoder.set_buffer(1, Some(plane0), 0);
    encoder.set_buffer(2, Some(plane1), 0);
    encoder.set_buffer(3, Some(plane2), 0);
    encoder.set_bytes::<J2kLosslessDeinterleaveParams>(4, &params);
    encoder.set_buffer(5, Some(status_buffer), 0);
    dispatch_2d_pipeline(
        &encoder,
        &runtime.encode()?.lossless_deinterleave_rct_rgb8_to_planes,
        (job.output_width, job.output_height),
    );
    encoder.endEncoding();
    #[cfg(test)]
    test_counters::record_lossless_deinterleave_rct_fused_dispatch();
    Ok(())
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn lossless_deinterleave_rct_rgb8_supported(
    job: J2kLosslessDevicePrepareJob<'_>,
) -> bool {
    job.use_mct && job.component_count == 3 && job.bytes_per_sample == 1
}

/// Whether the RCT runs as its own pass after the plain deinterleave.
#[cfg(target_os = "macos")]
pub(in crate::engine) fn lossless_separate_rct_required(
    job: J2kLosslessDevicePrepareJob<'_>,
) -> bool {
    job.use_mct && job.component_count == 3 && !lossless_deinterleave_rct_rgb8_supported(job)
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_forward_rct_on_buffers(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    plane0: &Buffer,
    plane1: &Buffer,
    plane2: &Buffer,
    len: usize,
    status_buffer: &Buffer,
) -> Result<(), Error> {
    if len == 0 {
        return Ok(());
    }
    let params = J2kForwardRctParams {
        _len: u32::try_from(len).map_err(|_| Error::MetalKernel {
            message: "J2K Metal resident encode RCT length exceeds u32".to_string(),
        })?,
        _reserved0: 0,
        _reserved1: 0,
        _reserved2: 0,
    };
    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, "J2K coefficient prep RCT");
    encoder.setComputePipelineState(&runtime.encode()?.forward_rct);
    encoder.set_buffer(0, Some(plane0), 0);
    encoder.set_buffer(1, Some(plane1), 0);
    encoder.set_buffer(2, Some(plane2), 0);
    encoder.set_bytes::<J2kForwardRctParams>(3, &params);
    encoder.set_buffer(4, Some(status_buffer), 0);
    let width = runtime
        .encode()?
        .forward_rct
        .threadExecutionWidth()
        .max(1)
        .min(len);
    encoder.dispatch_threads(
        j2k_metal_support::mtl_size(len as u64, 1, 1),
        j2k_metal_support::mtl_size(width as u64, 1, 1),
    );
    encoder.endEncoding();
    Ok(())
}

#[derive(Clone, Copy)]
enum DwtTargets<'a> {
    Single(&'a Buffer, &'a Buffer),
    Components(&'a [Buffer], &'a [Buffer], u32),
}

#[derive(Clone, Copy)]
enum Axis {
    Vertical,
    Horizontal,
}

impl Axis {
    fn label(self) -> &'static str {
        match self {
            Self::Vertical => "J2K coefficient prep DWT 5/3 vertical",
            Self::Horizontal => "J2K coefficient prep DWT 5/3 horizontal",
        }
    }

    fn command_label(self) -> &'static str {
        match self {
            Self::Vertical => "j2k coefficient prep DWT 5/3 vertical",
            Self::Horizontal => "j2k coefficient prep DWT 5/3 horizontal",
        }
    }
}

impl DwtTargets<'_> {
    fn encode(
        &self,
        runtime: &MetalRuntime,
        command: &CommandBufferRef,
        params: J2kForwardDwt53Params,
        axis: Axis,
        active_is_input: bool,
    ) -> Result<(), Error> {
        let kernels = runtime.encode()?;
        let threads = match axis {
            Axis::Vertical => params.current_width,
            Axis::Horizontal => params.low_width,
        };
        match *self {
            Self::Single(input, scratch) => {
                let (src, dst) = active_forward_dwt53_buffers(input, scratch, active_is_input);
                let pipeline = match axis {
                    Axis::Vertical => &kernels.fdwt53_vertical,
                    Axis::Horizontal => &kernels.fdwt53_horizontal,
                };
                dispatch_forward_dwt53_pass(
                    pipeline,
                    command,
                    src,
                    dst,
                    params,
                    threads,
                    axis.label(),
                )
            }
            Self::Components(planes, scratch, component_count) => {
                let (src, dst) = if active_is_input {
                    (planes, scratch)
                } else {
                    (scratch, planes)
                };
                let pipeline = match axis {
                    Axis::Vertical => &kernels.fdwt53_vertical_batched,
                    Axis::Horizontal => &kernels.fdwt53_horizontal_batched,
                };
                let batch = J2kForwardDwt53BatchedParams {
                    full_width: params.full_width,
                    current_width: params.current_width,
                    current_height: params.current_height,
                    low_width: params.low_width,
                    low_height: params.low_height,
                    component_count,
                };
                dispatch_forward_dwt53_batched_pass(
                    pipeline,
                    command,
                    src,
                    dst,
                    batch,
                    threads,
                    axis.label(),
                )
            }
        }
    }
}

// A profiled pass commits one command buffer per axis; otherwise every pass uses the caller's command buffer.
fn dispatch_dwt_levels(
    runtime: &MetalRuntime,
    shared_command: Option<&CommandBufferRef>,
    dimensions: (u32, u32),
    num_levels: u8,
    targets: DwtTargets<'_>,
) -> Result<ForwardDwt53SplitProfile<bool>, Error> {
    let (mut width, mut height) = dimensions;
    let mut passes = ForwardDwt53SplitProfile {
        active: true,
        vertical_command_buffers: Vec::new(),
        horizontal_command_buffers: Vec::new(),
    };
    for _ in 0..num_levels {
        if width < 2 && height < 2 {
            break;
        }
        let params = J2kForwardDwt53Params {
            x_phase: 0,
            y_phase: 0,
            full_width: dimensions.0,
            current_width: width,
            current_height: height,
            low_width: width.div_ceil(2),
            low_height: height.div_ceil(2),
        };
        for (axis, size) in [(Axis::Vertical, height), (Axis::Horizontal, width)] {
            if size < 2 {
                continue;
            }
            if let Some(command) = shared_command {
                targets.encode(runtime, command, params, axis, passes.active)?;
            } else {
                let command = new_resident_encode_command_buffer(runtime, axis.command_label())?;
                targets.encode(runtime, &command, params, axis, passes.active)?;
                command.commit();
                match axis {
                    Axis::Vertical => passes.vertical_command_buffers.push(command),
                    Axis::Horizontal => passes.horizontal_command_buffers.push(command),
                }
            }
            passes.active = !passes.active;
        }
        width = params.low_width;
        height = params.low_height;
    }
    Ok(passes)
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_forward_dwt53_on_buffers(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    input: &Buffer,
    scratch: &Buffer,
    width: u32,
    height: u32,
    num_levels: u8,
) -> Result<Buffer, Error> {
    let passes = dispatch_dwt_levels(
        runtime,
        Some(command_buffer),
        (width, height),
        num_levels,
        DwtTargets::Single(input, scratch),
    )?;
    let active = if passes.active { input } else { scratch }.to_owned();
    Ok(active)
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(in crate::engine) struct ForwardDwt53ComponentsDispatch<'a> {
    pub(in crate::engine) runtime: &'a MetalRuntime,
    pub(in crate::engine) command_buffer: &'a CommandBufferRef,
    pub(in crate::engine) plane_buffers: &'a [Buffer],
    pub(in crate::engine) scratch_buffers: &'a [Buffer],
    pub(in crate::engine) width: u32,
    pub(in crate::engine) height: u32,
    pub(in crate::engine) num_levels: u8,
    pub(in crate::engine) component_count: usize,
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_forward_dwt53_components_on_buffers(
    dispatch: ForwardDwt53ComponentsDispatch<'_>,
) -> Result<Vec<Buffer>, Error> {
    let ForwardDwt53ComponentsDispatch {
        runtime,
        command_buffer,
        plane_buffers,
        scratch_buffers,
        width,
        height,
        num_levels,
        component_count,
    } = dispatch;
    let component_count_u32 = u32::try_from(component_count).map_err(|_| Error::MetalKernel {
        message: "JPEG 2000 component count exceeds u32".to_string(),
    })?;

    let passes = dispatch_dwt_levels(
        runtime,
        Some(command_buffer),
        (width, height),
        num_levels,
        DwtTargets::Components(plane_buffers, scratch_buffers, component_count_u32),
    )?;
    let buffers = if passes.active {
        plane_buffers
    } else {
        scratch_buffers
    };
    let active = crate::batch_allocation::try_clone_slice(
        &buffers[..component_count],
        "J2K Metal active DWT buffer handles",
    )?;
    Ok(active)
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_forward_dwt53_on_buffers_split_profile(
    runtime: &MetalRuntime,
    input: &Buffer,
    scratch: &Buffer,
    width: u32,
    height: u32,
    num_levels: u8,
) -> Result<ForwardDwt53SplitProfile<Buffer>, Error> {
    let passes = dispatch_dwt_levels(
        runtime,
        None,
        (width, height),
        num_levels,
        DwtTargets::Single(input, scratch),
    )?;
    let active = if passes.active { input } else { scratch }.to_owned();
    Ok(ForwardDwt53SplitProfile {
        active,
        vertical_command_buffers: passes.vertical_command_buffers,
        horizontal_command_buffers: passes.horizontal_command_buffers,
    })
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_forward_dwt53_components_split_profile(
    runtime: &MetalRuntime,
    plane_buffers: &[Buffer],
    scratch_buffers: &[Buffer],
    width: u32,
    height: u32,
    num_levels: u8,
    component_count: usize,
) -> Result<ForwardDwt53SplitProfile<Vec<Buffer>>, Error> {
    let component_count_u32 = u32::try_from(component_count).map_err(|_| Error::MetalKernel {
        message: "JPEG 2000 component count exceeds u32".to_string(),
    })?;

    let passes = dispatch_dwt_levels(
        runtime,
        None,
        (width, height),
        num_levels,
        DwtTargets::Components(plane_buffers, scratch_buffers, component_count_u32),
    )?;
    let buffers = if passes.active {
        plane_buffers
    } else {
        scratch_buffers
    };
    let active = crate::batch_allocation::try_clone_slice(
        &buffers[..component_count],
        "J2K Metal split DWT active buffer handles",
    )?;
    Ok(ForwardDwt53SplitProfile {
        active,
        vertical_command_buffers: passes.vertical_command_buffers,
        horizontal_command_buffers: passes.horizontal_command_buffers,
    })
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_lossless_extract_coefficients(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    planes: &[Buffer],
    coefficient_buffer: &Buffer,
    coefficient_jobs: &[J2kLosslessCoefficientJob],
    output_width: u32,
) -> Result<Buffer, Error> {
    let coefficient_job_buffer = copied_slice_buffer(&runtime.device, coefficient_jobs)?;
    let job_count = u32::try_from(coefficient_jobs.len()).map_err(|_| Error::MetalKernel {
        message: "J2K Metal resident encode coefficient job count exceeds u32".to_string(),
    })?;
    let max_block_width = coefficient_jobs
        .iter()
        .map(|job| job.block_width)
        .max()
        .unwrap_or(1);
    let max_block_height = coefficient_jobs
        .iter()
        .map(|job| job.block_height)
        .max()
        .unwrap_or(1);
    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, "J2K coefficient prep extract");
    encoder.setComputePipelineState(&runtime.encode()?.lossless_extract_coefficients);
    encoder.set_buffer(0, planes.first().map(|buffer| &**buffer), 0);
    encoder.set_buffer(
        1,
        planes
            .get(1)
            .or_else(|| planes.first())
            .map(|buffer| &**buffer),
        0,
    );
    encoder.set_buffer(
        2,
        planes
            .get(2)
            .or_else(|| planes.first())
            .map(|buffer| &**buffer),
        0,
    );
    encoder.set_buffer(3, Some(coefficient_buffer), 0);
    encoder.set_buffer(4, Some(&coefficient_job_buffer), 0);
    encoder.set_bytes::<u32>(5, &job_count);
    dispatch_3d_pipeline(
        &encoder,
        &runtime.encode()?.lossless_extract_coefficients,
        (max_block_width, max_block_height, job_count),
    );
    encoder.endEncoding();
    let _ = output_width;
    Ok(coefficient_job_buffer)
}
