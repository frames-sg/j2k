// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;
#[cfg(target_os = "macos")]
use crate::metal_types::ComputePipelineState;

use super::{
    checked_buffer_copy_into, commit_and_wait_metal, copied_slice_buffer, dispatch_2d_pipeline,
    dispatch_3d_pipeline, hybrid_stage_signpost, label_compute_encoder, new_command_buffer,
    new_compute_command_encoder, new_shared_buffer, with_runtime, Buffer, CommandBufferRef,
    ComputeCommandEncoderRef, DirectIdwtCommandBuffers, Error, J2kIdwtSingleDecompositionParams,
    J2kRepeatedIdwtSingleDecompositionParams, J2kSingleDecompositionIdwtJob,
    SIGNPOST_DECODE_HYBRID_IDWT_COMMAND_ENCODE,
};

#[cfg(target_os = "macos")]
fn checked_host_output_layout(
    width: u32,
    height: u32,
    output_len: usize,
) -> Result<(usize, usize), Error> {
    let required_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K Metal IDWT output length overflow".to_string(),
        })?;
    let required_bytes = required_len
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K Metal IDWT output byte length overflow".to_string(),
        })?;
    if output_len < required_len {
        return Err(Error::MetalKernel {
            message: "J2K Metal IDWT output slice is too small".to_string(),
        });
    }
    Ok((required_len, required_bytes))
}
#[cfg(target_os = "macos")]
mod batched_irreversible;
#[cfg(target_os = "macos")]
mod irreversible;
#[cfg(all(test, target_os = "macos"))]
mod reversible_tests;
#[cfg(target_os = "macos")]
pub(in crate::engine) use batched_irreversible::{
    dispatch_irreversible97_repeated_buffers_in_command_buffer_with_offsets,
    dispatch_irreversible97_repeated_buffers_in_encoder_with_offsets,
};

#[cfg(target_os = "macos")]
const IDWT53_ROW_TILE: u32 = 128;
#[cfg(target_os = "macos")]
const IDWT53_ROWS_PER_GROUP: u32 = 4;
#[cfg(target_os = "macos")]
const IDWT53_ROW_THREADS: u32 = 64;
#[cfg(target_os = "macos")]
const IDWT53_COLS_PER_GROUP: u32 = 16;
#[cfg(target_os = "macos")]
const IDWT53_COL_TILE: u32 = 128;
#[cfg(target_os = "macos")]
const IDWT53_COL_ROW_THREADS: u32 = 16;

#[cfg(target_os = "macos")]
fn supports_reversible53_interleave_horizontal_fused(
    kernels: &crate::engine::runtime::DecodeKernels,
    pipeline: &ComputePipelineState,
    width: u32,
    height: u32,
) -> bool {
    width > IDWT53_ROW_TILE
        && height > 0
        && pipeline.maxTotalThreadsPerThreadgroup()
            >= (IDWT53_ROW_THREADS * IDWT53_ROWS_PER_GROUP) as usize
        && pipeline.staticThreadgroupMemoryLength() <= kernels.max_threadgroup_memory_length
}

/// Output tile of `j2k_idwt_reversible53_fused_2d`, and its threadgroup of
/// `IDWT53_2D_LANES` x `IDWT53_2D_ROWS` threads.
const IDWT53_2D_TILE_W: u32 = 60;
const IDWT53_2D_TILE_H: u32 = 60;
pub(super) const IDWT53_2D_LANES: u64 = 32;
pub(super) const IDWT53_2D_ROWS: u64 = 8;

/// Both dimensions at least 2, which the kernels' boundary handling assumes,
/// and a pipeline that fits its threadgroup.
#[cfg(target_os = "macos")]
pub(in crate::engine) fn supports_fused_2d_idwt(
    kernels: &crate::engine::runtime::DecodeKernels,
    pipeline: &ComputePipelineState,
    width: u32,
    height: u32,
) -> bool {
    #[cfg(test)]
    if !crate::engine::test_counters::fused_2d_idwt_for_test() {
        return false;
    }
    width >= 2
        && height >= 2
        && pipeline.threadExecutionWidth() as u64 == IDWT53_2D_LANES
        && pipeline.maxTotalThreadsPerThreadgroup() as u64 >= IDWT53_2D_LANES * IDWT53_2D_ROWS
        && pipeline.staticThreadgroupMemoryLength() <= kernels.max_threadgroup_memory_length
}

#[cfg(target_os = "macos")]
fn dispatch_reversible53_fused_2d_repeated(
    encoder: &ComputeCommandEncoderRef,
    dispatch: RepeatedIdwtDispatch<'_>,
) {
    let params = dispatch.params;
    encoder.setComputePipelineState(&dispatch.kernels.idwt_reversible53_fused_2d_batched);
    for (index, buffer, offset) in [
        (0, dispatch.sub_bands.ll, dispatch.sub_bands.ll_offset),
        (1, dispatch.sub_bands.hl, dispatch.sub_bands.hl_offset),
        (2, dispatch.sub_bands.lh, dispatch.sub_bands.lh_offset),
        (3, dispatch.sub_bands.hh, dispatch.sub_bands.hh_offset),
    ] {
        encoder.set_buffer(index, Some(buffer), offset as u64);
    }
    encoder.set_buffer(4, Some(dispatch.decoded), 0);
    encoder.set_bytes::<J2kRepeatedIdwtSingleDecompositionParams>(5, &params);
    encoder.dispatch_threadgroups(
        j2k_metal_support::mtl_size(
            u64::from(params.geometry.width.div_ceil(IDWT53_2D_TILE_W)),
            u64::from(params.geometry.height.div_ceil(IDWT53_2D_TILE_H)),
            u64::from(params.batch_count),
        ),
        j2k_metal_support::mtl_size(IDWT53_2D_LANES, IDWT53_2D_ROWS, 1),
    );
}

#[cfg(target_os = "macos")]
fn dispatch_reversible53_fused_2d_single(
    encoder: &ComputeCommandEncoderRef,
    dispatch: SingleIdwtDispatch<'_>,
) {
    let pipeline = &dispatch.kernels.idwt_reversible53_fused_2d;
    encoder.setComputePipelineState(pipeline);
    for (index, buffer, offset) in [
        (0, dispatch.sub_bands.ll, dispatch.sub_bands.ll_offset),
        (1, dispatch.sub_bands.hl, dispatch.sub_bands.hl_offset),
        (2, dispatch.sub_bands.lh, dispatch.sub_bands.lh_offset),
        (3, dispatch.sub_bands.hh, dispatch.sub_bands.hh_offset),
    ] {
        encoder.set_buffer(index, Some(buffer), offset as u64);
    }
    encoder.set_buffer(4, Some(dispatch.decoded), dispatch.decoded_offset as u64);
    encoder.set_bytes::<J2kIdwtSingleDecompositionParams>(5, &dispatch.params);
    encoder.dispatch_threadgroups(
        j2k_metal_support::mtl_size(
            u64::from(dispatch.params.width.div_ceil(IDWT53_2D_TILE_W)),
            u64::from(dispatch.params.height.div_ceil(IDWT53_2D_TILE_H)),
            1,
        ),
        j2k_metal_support::mtl_size(IDWT53_2D_LANES, IDWT53_2D_ROWS, 1),
    );
}

#[cfg(target_os = "macos")]
fn supports_reversible53_vertical_fused(
    kernels: &crate::engine::runtime::DecodeKernels,
    pipeline: &ComputePipelineState,
    width: u32,
    height: u32,
) -> bool {
    height > IDWT53_COL_TILE
        && width > 0
        && pipeline.maxTotalThreadsPerThreadgroup()
            >= (IDWT53_COLS_PER_GROUP * IDWT53_COL_ROW_THREADS) as usize
        && pipeline.staticThreadgroupMemoryLength() <= kernels.max_threadgroup_memory_length
}

#[cfg(target_os = "macos")]
fn dispatch_reversible53_horizontal_single(
    encoder: &ComputeCommandEncoderRef,
    kernels: &crate::engine::runtime::DecodeKernels,
    decoded: &Buffer,
    decoded_offset: usize,
    params: J2kIdwtSingleDecompositionParams,
) {
    let serial = &kernels.idwt_reversible53_horizontal;
    encoder.setComputePipelineState(serial);
    encoder.set_buffer(0, Some(decoded), decoded_offset as u64);
    encoder.set_bytes::<J2kIdwtSingleDecompositionParams>(1, &params);
    let threads = serial.threadExecutionWidth().max(1);
    encoder.dispatch_threads(
        j2k_metal_support::mtl_size(u64::from(params.height), 1, 1),
        j2k_metal_support::mtl_size(threads as u64, 1, 1),
    );
}

#[cfg(target_os = "macos")]
fn dispatch_reversible53_horizontal_repeated(
    encoder: &ComputeCommandEncoderRef,
    kernels: &crate::engine::runtime::DecodeKernels,
    decoded: &Buffer,
    params: J2kRepeatedIdwtSingleDecompositionParams,
) {
    let serial = &kernels.idwt_reversible53_horizontal_batched;
    encoder.setComputePipelineState(serial);
    encoder.set_buffer(0, Some(decoded), 0);
    encoder.set_bytes::<J2kRepeatedIdwtSingleDecompositionParams>(1, &params);
    let threads = serial.threadExecutionWidth().max(1);
    encoder.dispatch_threads(
        j2k_metal_support::mtl_size(
            u64::from(params.geometry.height),
            u64::from(params.batch_count),
            1,
        ),
        j2k_metal_support::mtl_size(threads as u64, 1, 1),
    );
}

#[cfg(target_os = "macos")]
fn dispatch_reversible53_vertical_single(
    encoder: &ComputeCommandEncoderRef,
    kernels: &crate::engine::runtime::DecodeKernels,
    decoded: &Buffer,
    decoded_offset: usize,
    params: J2kIdwtSingleDecompositionParams,
) {
    let fused = &kernels.idwt_reversible53_vertical_fused;
    encoder.set_buffer(0, Some(decoded), decoded_offset as u64);
    encoder.set_bytes::<J2kIdwtSingleDecompositionParams>(1, &params);
    if supports_reversible53_vertical_fused(kernels, fused, params.width, params.height) {
        encoder.setComputePipelineState(fused);
        encoder.dispatch_threadgroups(
            j2k_metal_support::mtl_size(
                u64::from(params.width.div_ceil(IDWT53_COLS_PER_GROUP)),
                1,
                1,
            ),
            j2k_metal_support::mtl_size(
                u64::from(IDWT53_COLS_PER_GROUP),
                u64::from(IDWT53_COL_ROW_THREADS),
                1,
            ),
        );
    } else {
        let serial = &kernels.idwt_reversible53_vertical;
        encoder.setComputePipelineState(serial);
        let threads = serial.threadExecutionWidth().max(1);
        encoder.dispatch_threads(
            j2k_metal_support::mtl_size(u64::from(params.width), 1, 1),
            j2k_metal_support::mtl_size(threads as u64, 1, 1),
        );
    }
}

#[cfg(target_os = "macos")]
fn dispatch_reversible53_vertical_repeated(
    encoder: &ComputeCommandEncoderRef,
    kernels: &crate::engine::runtime::DecodeKernels,
    decoded: &Buffer,
    params: J2kRepeatedIdwtSingleDecompositionParams,
) {
    let fused = &kernels.idwt_reversible53_vertical_fused_batched;
    encoder.set_buffer(0, Some(decoded), 0);
    encoder.set_bytes::<J2kRepeatedIdwtSingleDecompositionParams>(1, &params);
    if supports_reversible53_vertical_fused(
        kernels,
        fused,
        params.geometry.width,
        params.geometry.height,
    ) {
        encoder.setComputePipelineState(fused);
        encoder.dispatch_threadgroups(
            j2k_metal_support::mtl_size(
                u64::from(params.geometry.width.div_ceil(IDWT53_COLS_PER_GROUP)),
                1,
                u64::from(params.batch_count),
            ),
            j2k_metal_support::mtl_size(
                u64::from(IDWT53_COLS_PER_GROUP),
                u64::from(IDWT53_COL_ROW_THREADS),
                1,
            ),
        );
    } else {
        let serial = &kernels.idwt_reversible53_vertical_batched;
        encoder.setComputePipelineState(serial);
        let threads = serial.threadExecutionWidth().max(1);
        encoder.dispatch_threads(
            j2k_metal_support::mtl_size(
                u64::from(params.geometry.width),
                u64::from(params.batch_count),
                1,
            ),
            j2k_metal_support::mtl_size(threads as u64, 1, 1),
        );
    }
}

#[cfg(target_os = "macos")]
fn dispatch_reversible53_interleave_horizontal_fused_single(
    encoder: &ComputeCommandEncoderRef,
    dispatch: SingleIdwtDispatch<'_>,
) {
    let pipeline = &dispatch
        .kernels
        .idwt_reversible53_interleave_horizontal_fused;
    encoder.setComputePipelineState(pipeline);
    for (index, buffer, offset) in [
        (0, dispatch.sub_bands.ll, dispatch.sub_bands.ll_offset),
        (1, dispatch.sub_bands.hl, dispatch.sub_bands.hl_offset),
        (2, dispatch.sub_bands.lh, dispatch.sub_bands.lh_offset),
        (3, dispatch.sub_bands.hh, dispatch.sub_bands.hh_offset),
    ] {
        encoder.set_buffer(index, Some(buffer), offset as u64);
    }
    encoder.set_buffer(4, Some(dispatch.decoded), dispatch.decoded_offset as u64);
    encoder.set_bytes::<J2kIdwtSingleDecompositionParams>(5, &dispatch.params);
    encoder.dispatch_threadgroups(
        j2k_metal_support::mtl_size(
            u64::from(dispatch.params.width.div_ceil(IDWT53_ROW_TILE)),
            u64::from(dispatch.params.height.div_ceil(IDWT53_ROWS_PER_GROUP)),
            1,
        ),
        j2k_metal_support::mtl_size(
            u64::from(IDWT53_ROW_THREADS),
            u64::from(IDWT53_ROWS_PER_GROUP),
            1,
        ),
    );
}

#[cfg(target_os = "macos")]
fn dispatch_reversible53_interleave_horizontal_fused_repeated(
    encoder: &ComputeCommandEncoderRef,
    dispatch: RepeatedIdwtDispatch<'_>,
) {
    let pipeline = &dispatch
        .kernels
        .idwt_reversible53_interleave_horizontal_fused_batched;
    encoder.setComputePipelineState(pipeline);
    for (index, buffer, offset) in [
        (0, dispatch.sub_bands.ll, dispatch.sub_bands.ll_offset),
        (1, dispatch.sub_bands.hl, dispatch.sub_bands.hl_offset),
        (2, dispatch.sub_bands.lh, dispatch.sub_bands.lh_offset),
        (3, dispatch.sub_bands.hh, dispatch.sub_bands.hh_offset),
    ] {
        encoder.set_buffer(index, Some(buffer), offset as u64);
    }
    encoder.set_buffer(4, Some(dispatch.decoded), 0);
    encoder.set_bytes::<J2kRepeatedIdwtSingleDecompositionParams>(5, &dispatch.params);
    encoder.dispatch_threadgroups(
        j2k_metal_support::mtl_size(
            u64::from(dispatch.params.geometry.width.div_ceil(IDWT53_ROW_TILE)),
            u64::from(
                dispatch
                    .params
                    .geometry
                    .height
                    .div_ceil(IDWT53_ROWS_PER_GROUP),
            ),
            u64::from(dispatch.params.batch_count),
        ),
        j2k_metal_support::mtl_size(
            u64::from(IDWT53_ROW_THREADS),
            u64::from(IDWT53_ROWS_PER_GROUP),
            1,
        ),
    );
}
#[cfg(all(target_os = "macos", test))]
pub(crate) use irreversible::decode_irreversible97_staged_single_decomposition_idwt;
#[cfg(target_os = "macos")]
pub(crate) use irreversible::{
    decode_irreversible97_single_decomposition_idwt,
    decode_openjpeg_irreversible97_single_decomposition_idwt,
};
#[cfg(target_os = "macos")]
pub(in crate::engine) use irreversible::{
    dispatch_irreversible97_single_decomposition_buffers_in_command_buffer_with_offsets,
    dispatch_irreversible97_single_decomposition_buffers_in_encoder_with_offsets,
};

#[cfg(target_os = "macos")]
pub(crate) fn decode_reversible53_single_decomposition_idwt(
    job: J2kSingleDecompositionIdwtJob<'_>,
    output: &mut [f32],
) -> Result<(), Error> {
    decode_single_level_to_host(job, output, |command_buffer, dispatch| {
        let params = dispatch.params;
        let use_fused = supports_reversible53_interleave_horizontal_fused(
            dispatch.kernels,
            &dispatch
                .kernels
                .idwt_reversible53_interleave_horizontal_fused,
            params.width,
            params.height,
        );

        let encoder = new_compute_command_encoder(command_buffer)?;
        if use_fused {
            dispatch_reversible53_interleave_horizontal_fused_single(&encoder, dispatch);
        } else {
            encoder.setComputePipelineState(&dispatch.kernels.idwt_interleave);
            encoder.set_buffer(0, Some(dispatch.sub_bands.ll), 0);
            encoder.set_buffer(1, Some(dispatch.sub_bands.hl), 0);
            encoder.set_buffer(2, Some(dispatch.sub_bands.lh), 0);
            encoder.set_buffer(3, Some(dispatch.sub_bands.hh), 0);
            encoder.set_buffer(4, Some(dispatch.decoded), 0);
            encoder.set_bytes::<J2kIdwtSingleDecompositionParams>(5, &params);
            dispatch_2d_pipeline(
                &encoder,
                &dispatch.kernels.idwt_interleave,
                (params.width, params.height),
            );
        }
        encoder.endEncoding();

        if !use_fused {
            let encoder = new_compute_command_encoder(command_buffer)?;
            dispatch_reversible53_horizontal_single(
                &encoder,
                dispatch.kernels,
                dispatch.decoded,
                0,
                params,
            );
            encoder.endEncoding();
        }

        let encoder = new_compute_command_encoder(command_buffer)?;
        dispatch_reversible53_vertical_single(
            &encoder,
            dispatch.kernels,
            dispatch.decoded,
            0,
            params,
        );
        encoder.endEncoding();
        Ok(())
    })
}

fn decode_single_level_to_host(
    job: J2kSingleDecompositionIdwtJob<'_>,
    output: &mut [f32],
    encode: impl FnOnce(&CommandBufferRef, SingleIdwtDispatch<'_>) -> Result<(), Error>,
) -> Result<(), Error> {
    with_runtime(|runtime| {
        let (required_len, required_bytes) =
            checked_host_output_layout(job.rect.width(), job.rect.height(), output.len())?;

        let params = J2kIdwtSingleDecompositionParams {
            x0: job.rect.x0,
            y0: job.rect.y0,
            output_x: 0,
            output_y: 0,
            width: job.rect.width(),
            height: job.rect.height(),
            ll_x: 0,
            ll_y: 0,
            ll_width: job.ll.rect.width(),
            ll_height: job.ll.rect.height(),
            hl_x: 0,
            hl_y: 0,
            hl_width: job.hl.rect.width(),
            hl_height: job.hl.rect.height(),
            lh_x: 0,
            lh_y: 0,
            lh_width: job.lh.rect.width(),
            lh_height: job.lh.rect.height(),
            hh_x: 0,
            hh_y: 0,
            hh_width: job.hh.rect.width(),
            hh_height: job.hh.rect.height(),
        };

        let decoded = new_shared_buffer(&runtime.device, required_bytes)?;
        let ll = copied_slice_buffer(&runtime.device, job.ll.coefficients)?;
        let hl = copied_slice_buffer(&runtime.device, job.hl.coefficients)?;
        let lh = copied_slice_buffer(&runtime.device, job.lh.coefficients)?;
        let hh = copied_slice_buffer(&runtime.device, job.hh.coefficients)?;

        let command_buffer = new_command_buffer(&runtime.queue)?;
        let dispatch = SingleIdwtDispatch {
            kernels: runtime.decode()?,
            sub_bands: IdwtSubBandBuffers {
                ll: &ll,
                ll_offset: 0,
                hl: &hl,
                hl_offset: 0,
                lh: &lh,
                lh_offset: 0,
                hh: &hh,
                hh_offset: 0,
            },
            params,
            decoded: &decoded,
            decoded_offset: 0,
        };
        encode(&command_buffer, dispatch)?;
        commit_and_wait_metal(&command_buffer)?;
        checked_buffer_copy_into(&decoded, 0, &mut output[..required_len], "IDWT output")?;
        Ok(())
    })
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(in crate::engine) struct IdwtSubBandBuffers<'a> {
    pub(in crate::engine) ll: &'a Buffer,
    pub(in crate::engine) ll_offset: usize,
    pub(in crate::engine) hl: &'a Buffer,
    pub(in crate::engine) hl_offset: usize,
    pub(in crate::engine) lh: &'a Buffer,
    pub(in crate::engine) lh_offset: usize,
    pub(in crate::engine) hh: &'a Buffer,
    pub(in crate::engine) hh_offset: usize,
}

#[cfg(target_os = "macos")]
impl<'a> IdwtSubBandBuffers<'a> {
    pub(in crate::engine) fn from_slices(
        ll: &'a crate::engine::DirectBandSlice,
        hl: &'a crate::engine::DirectBandSlice,
        lh: &'a crate::engine::DirectBandSlice,
        hh: &'a crate::engine::DirectBandSlice,
    ) -> Self {
        Self {
            ll: &ll.buffer,
            ll_offset: ll.offset_bytes,
            hl: &hl.buffer,
            hl_offset: hl.offset_bytes,
            lh: &lh.buffer,
            lh_offset: lh.offset_bytes,
            hh: &hh.buffer,
            hh_offset: hh.offset_bytes,
        }
    }

    fn bind(self, encoder: &ComputeCommandEncoderRef, first_slot: u64) {
        for (slot, (buffer, offset)) in (first_slot..).zip([
            (self.ll, self.ll_offset),
            (self.hl, self.hl_offset),
            (self.lh, self.lh_offset),
            (self.hh, self.hh_offset),
        ]) {
            encoder.set_buffer(slot, Some(buffer), offset as u64);
        }
    }
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(in crate::engine) struct SingleIdwtDispatch<'a> {
    pub(in crate::engine) kernels: &'a crate::engine::runtime::DecodeKernels,
    pub(in crate::engine) sub_bands: IdwtSubBandBuffers<'a>,
    pub(in crate::engine) params: J2kIdwtSingleDecompositionParams,
    pub(in crate::engine) decoded: &'a Buffer,
    pub(in crate::engine) decoded_offset: usize,
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(in crate::engine) struct RepeatedIdwtDispatch<'a> {
    pub(in crate::engine) kernels: &'a crate::engine::runtime::DecodeKernels,
    pub(in crate::engine) sub_bands: IdwtSubBandBuffers<'a>,
    pub(in crate::engine) params: J2kRepeatedIdwtSingleDecompositionParams,
    pub(in crate::engine) decoded: &'a Buffer,
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_reversible53_single_decomposition_buffers_in_command_buffer_with_offsets(
    command_buffer: &CommandBufferRef,
    dispatch: SingleIdwtDispatch<'_>,
) -> Result<(), Error> {
    let _signpost = hybrid_stage_signpost(SIGNPOST_DECODE_HYBRID_IDWT_COMMAND_ENCODE);
    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, "J2K decode hybrid reversible53 IDWT");
    dispatch_reversible53_single_decomposition_buffers_in_encoder_with_offsets(&encoder, dispatch);
    encoder.endEncoding();
    Ok(())
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_reversible53_single_decomposition_buffers_in_encoder_with_offsets(
    encoder: &ComputeCommandEncoderRef,
    dispatch: SingleIdwtDispatch<'_>,
) {
    if supports_fused_2d_idwt(
        dispatch.kernels,
        &dispatch.kernels.idwt_reversible53_fused_2d,
        dispatch.params.width,
        dispatch.params.height,
    ) {
        dispatch_reversible53_fused_2d_single(encoder, dispatch);
        encoder.memory_barrier_with_resources(&[dispatch.decoded]);
        return;
    }
    let use_fused = supports_reversible53_interleave_horizontal_fused(
        dispatch.kernels,
        &dispatch
            .kernels
            .idwt_reversible53_interleave_horizontal_fused,
        dispatch.params.width,
        dispatch.params.height,
    );
    if use_fused {
        dispatch_reversible53_interleave_horizontal_fused_single(encoder, dispatch);
    }
    let SingleIdwtDispatch {
        kernels,
        sub_bands,
        params,
        decoded,
        decoded_offset,
    } = dispatch;
    let IdwtSubBandBuffers {
        ll,
        ll_offset,
        hl,
        hl_offset,
        lh,
        lh_offset,
        hh,
        hh_offset,
    } = sub_bands;
    if !use_fused {
        encoder.setComputePipelineState(&kernels.idwt_interleave);
        encoder.set_buffer(0, Some(ll), ll_offset as u64);
        encoder.set_buffer(1, Some(hl), hl_offset as u64);
        encoder.set_buffer(2, Some(lh), lh_offset as u64);
        encoder.set_buffer(3, Some(hh), hh_offset as u64);
        encoder.set_buffer(4, Some(decoded), decoded_offset as u64);
        encoder.set_bytes::<J2kIdwtSingleDecompositionParams>(5, &params);
        dispatch_2d_pipeline(
            encoder,
            &kernels.idwt_interleave,
            (params.width, params.height),
        );
        encoder.memory_barrier_with_resources(&[decoded]);

        dispatch_reversible53_horizontal_single(encoder, kernels, decoded, decoded_offset, params);
    }
    encoder.memory_barrier_with_resources(&[decoded]);

    dispatch_reversible53_vertical_single(encoder, kernels, decoded, decoded_offset, params);
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_reversible53_repeated_buffers_in_command_buffer_with_offsets(
    command_buffers: DirectIdwtCommandBuffers<'_>,
    dispatch: RepeatedIdwtDispatch<'_>,
) -> Result<(), Error> {
    let use_fused = supports_reversible53_interleave_horizontal_fused(
        dispatch.kernels,
        &dispatch
            .kernels
            .idwt_reversible53_interleave_horizontal_fused_batched,
        dispatch.params.geometry.width,
        dispatch.params.geometry.height,
    );
    let fused_dispatch = dispatch;
    let RepeatedIdwtDispatch {
        kernels,
        sub_bands,
        params,
        decoded,
    } = dispatch;
    let IdwtSubBandBuffers {
        ll,
        ll_offset,
        hl,
        hl_offset,
        lh,
        lh_offset,
        hh,
        hh_offset,
    } = sub_bands;
    let _signpost = hybrid_stage_signpost(SIGNPOST_DECODE_HYBRID_IDWT_COMMAND_ENCODE);
    let encoder = new_compute_command_encoder(command_buffers.interleave)?;
    if use_fused {
        label_compute_encoder(&encoder, "J2K decode hybrid repeated IDWT fused horizontal");
        dispatch_reversible53_interleave_horizontal_fused_repeated(&encoder, fused_dispatch);
    } else {
        label_compute_encoder(&encoder, "J2K decode hybrid repeated IDWT interleave");
        encoder.setComputePipelineState(&kernels.idwt_interleave_batched);
        encoder.set_buffer(0, Some(ll), ll_offset as u64);
        encoder.set_buffer(1, Some(hl), hl_offset as u64);
        encoder.set_buffer(2, Some(lh), lh_offset as u64);
        encoder.set_buffer(3, Some(hh), hh_offset as u64);
        encoder.set_buffer(4, Some(decoded), 0);
        encoder.set_bytes::<J2kRepeatedIdwtSingleDecompositionParams>(5, &params);
        dispatch_3d_pipeline(
            &encoder,
            &kernels.idwt_interleave_batched,
            (
                params.geometry.width,
                params.geometry.height,
                params.batch_count,
            ),
        );
    }
    encoder.endEncoding();

    if !use_fused {
        let encoder = new_compute_command_encoder(command_buffers.horizontal)?;
        label_compute_encoder(&encoder, "J2K decode hybrid repeated IDWT horizontal");
        dispatch_reversible53_horizontal_repeated(&encoder, kernels, decoded, params);
        encoder.endEncoding();
    }

    let encoder = new_compute_command_encoder(command_buffers.vertical)?;
    label_compute_encoder(&encoder, "J2K decode hybrid repeated IDWT vertical");
    dispatch_reversible53_vertical_repeated(&encoder, kernels, decoded, params);
    encoder.endEncoding();
    Ok(())
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_reversible53_repeated_buffers_in_encoder_with_offsets(
    encoder: &ComputeCommandEncoderRef,
    dispatch: RepeatedIdwtDispatch<'_>,
) {
    if dispatch.params.batch_count == 0 {
        return;
    }
    if supports_fused_2d_idwt(
        dispatch.kernels,
        &dispatch.kernels.idwt_reversible53_fused_2d_batched,
        dispatch.params.geometry.width,
        dispatch.params.geometry.height,
    ) {
        dispatch_reversible53_fused_2d_repeated(encoder, dispatch);
        encoder.memory_barrier_with_resources(&[dispatch.decoded]);
        return;
    }
    let use_fused = supports_reversible53_interleave_horizontal_fused(
        dispatch.kernels,
        &dispatch
            .kernels
            .idwt_reversible53_interleave_horizontal_fused_batched,
        dispatch.params.geometry.width,
        dispatch.params.geometry.height,
    );
    if use_fused {
        dispatch_reversible53_interleave_horizontal_fused_repeated(encoder, dispatch);
    }
    let RepeatedIdwtDispatch {
        kernels,
        sub_bands,
        params,
        decoded,
    } = dispatch;
    let IdwtSubBandBuffers {
        ll,
        ll_offset,
        hl,
        hl_offset,
        lh,
        lh_offset,
        hh,
        hh_offset,
    } = sub_bands;
    if !use_fused {
        encoder.setComputePipelineState(&kernels.idwt_interleave_batched);
        encoder.set_buffer(0, Some(ll), ll_offset as u64);
        encoder.set_buffer(1, Some(hl), hl_offset as u64);
        encoder.set_buffer(2, Some(lh), lh_offset as u64);
        encoder.set_buffer(3, Some(hh), hh_offset as u64);
        encoder.set_buffer(4, Some(decoded), 0);
        encoder.set_bytes::<J2kRepeatedIdwtSingleDecompositionParams>(5, &params);
        dispatch_3d_pipeline(
            encoder,
            &kernels.idwt_interleave_batched,
            (
                params.geometry.width,
                params.geometry.height,
                params.batch_count,
            ),
        );
        encoder.memory_barrier_with_resources(&[decoded]);

        dispatch_reversible53_horizontal_repeated(encoder, kernels, decoded, params);
    }
    encoder.memory_barrier_with_resources(&[decoded]);

    dispatch_reversible53_vertical_repeated(encoder, kernels, decoded, params);
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(in crate::engine) struct FusedIdwtStoreSource<'a> {
    pub(in crate::engine) sub_bands: IdwtSubBandBuffers<'a>,
    pub(in crate::engine) params: J2kIdwtSingleDecompositionParams,
    pub(in crate::engine) transform: super::J2kWaveletTransform,
}

#[cfg(target_os = "macos")]
fn fused_idwt_gray_store_pipeline(
    kernels: &crate::engine::runtime::DecodeKernels,
    transform: super::J2kWaveletTransform,
    kind: super::store::GrayStoreKind,
) -> &ComputePipelineState {
    match transform {
        super::J2kWaveletTransform::Reversible53 => &kernels.idwt53_gray_store[kind as usize],
        super::J2kWaveletTransform::Irreversible97 => &kernels.idwt97_gray_store[kind as usize],
    }
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn fused_idwt_gray_store_supported(
    kernels: &crate::engine::runtime::DecodeKernels,
    source: &FusedIdwtStoreSource<'_>,
    kind: super::store::GrayStoreKind,
) -> bool {
    supports_fused_2d_idwt(
        kernels,
        fused_idwt_gray_store_pipeline(kernels, source.transform, kind),
        source.params.width,
        source.params.height,
    )
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_fused_idwt_gray_store(
    encoder: &ComputeCommandEncoderRef,
    kernels: &crate::engine::runtime::DecodeKernels,
    source: FusedIdwtStoreSource<'_>,
    output: &crate::metal_types::BufferRef,
    output_offset_bytes: usize,
    store: &super::J2kGrayStoreParams,
    kind: super::store::GrayStoreKind,
) {
    let params = source.params;
    encoder.setComputePipelineState(fused_idwt_gray_store_pipeline(
        kernels,
        source.transform,
        kind,
    ));
    source.sub_bands.bind(encoder, 0);
    encoder.set_buffer(4, Some(output), output_offset_bytes as u64);
    encoder.set_bytes::<J2kIdwtSingleDecompositionParams>(5, &params);
    let store_slot = match source.transform {
        super::J2kWaveletTransform::Reversible53 => 6,
        super::J2kWaveletTransform::Irreversible97 => {
            bind_fused_idwt97_lift_steps(encoder, 6, &params, 1);
            8
        }
    };
    encoder.set_bytes::<super::J2kGrayStoreParams>(store_slot, store);
    dispatch_fused_idwt_grid(encoder, source.transform, &params, 1);
}

#[cfg(target_os = "macos")]
fn fused_idwt_mct_rgb8_pipeline(
    kernels: &crate::engine::runtime::DecodeKernels,
    transform: super::J2kWaveletTransform,
    sparse: bool,
) -> &ComputePipelineState {
    match transform {
        super::J2kWaveletTransform::Reversible53 => &kernels.idwt53_mct_rgb8[usize::from(sparse)],
        super::J2kWaveletTransform::Irreversible97 => &kernels.idwt97_mct_rgb8[usize::from(sparse)],
    }
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn fused_idwt_mct_rgb8_supported(
    kernels: &crate::engine::runtime::DecodeKernels,
    transform: super::J2kWaveletTransform,
    (width, height): (u32, u32),
) -> bool {
    supports_fused_2d_idwt(
        kernels,
        fused_idwt_mct_rgb8_pipeline(kernels, transform, false),
        width,
        height,
    )
}

/// `sources` must share one transform and size. Output matches
/// `j2k_pack_mct_rgb8`.
#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_fused_idwt_mct_rgb8(
    encoder: &ComputeCommandEncoderRef,
    kernels: &crate::engine::runtime::DecodeKernels,
    sources: &[FusedIdwtStoreSource<'_>; 3],
    cells: Option<(&Buffer, &[crate::engine::abi::J2kBandCells; 9])>,
    output: &crate::metal_types::BufferRef,
    pack: &crate::engine::abi::J2kMctRgb8PackParams,
) {
    let transform = sources[0].transform;
    encoder.setComputePipelineState(fused_idwt_mct_rgb8_pipeline(
        kernels,
        transform,
        cells.is_some(),
    ));
    if let Some((cells, band_cells)) = cells {
        encoder.set_buffer(23, Some(cells), 0);
        encoder.set_bytes::<[crate::engine::abi::J2kBandCells; 9]>(24, band_cells);
    }
    for (component, source) in (0_u64..).zip(sources) {
        source.sub_bands.bind(encoder, 4 * component);
        let params = source.params;
        encoder.set_bytes::<J2kIdwtSingleDecompositionParams>(14 + component, &params);
        if transform == super::J2kWaveletTransform::Irreversible97 {
            bind_fused_idwt97_lift_steps(encoder, 17 + 2 * component, &params, 1);
        }
    }
    encoder.set_buffer(12, Some(output), 0);
    encoder.set_bytes::<crate::engine::abi::J2kMctRgb8PackParams>(13, pack);
    dispatch_fused_idwt_grid(encoder, transform, &sources[0].params, 1);
}

#[cfg(target_os = "macos")]
fn bind_fused_idwt97_lift_steps(
    encoder: &ComputeCommandEncoderRef,
    first_slot: u64,
    params: &J2kIdwtSingleDecompositionParams,
    batch_count: u32,
) {
    #[cfg(test)]
    {
        crate::engine::test_counters::record_idwt97_stage_sequence();
        crate::engine::test_counters::record_idwt97_logical_dispatch((
            params.width,
            params.height,
            batch_count,
        ));
    }
    #[cfg(not(test))]
    let _ = batch_count;
    let high_pass = j2k_codec_math::dwt::IDWT97_OPENJPEG_TWO_INV_KAPPA_F32 * 0.5;
    for (slot, origin) in
        (first_slot..).zip([params.x0 + params.output_x, params.y0 + params.output_y])
    {
        encoder.set_bytes::<super::J2kIdwt97LiftSteps>(
            slot,
            &irreversible::irreversible97_horizontal_lift_steps(origin, high_pass),
        );
    }
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_stacked_rgb8(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    bands: IdwtSubBandBuffers<'_>,
    params: J2kRepeatedIdwtSingleDecompositionParams,
    destination: &j2k_metal_support::MetalImageDestination,
    pack: &crate::engine::abi::J2kMctRgb8PackParams,
) {
    encoder.setComputePipelineState(pipeline);
    bands.bind(encoder, 0);
    // SAFETY: The caller validated the dense layout and image count. The
    // destination stays exclusive until this submission completes, and only
    // this kernel writes through the handle.
    let output = unsafe { destination.raw_buffer() };
    encoder.set_buffer(4, Some(output), destination.layout().byte_offset() as u64);
    encoder.set_bytes::<J2kRepeatedIdwtSingleDecompositionParams>(5, &params);
    encoder.set_bytes::<crate::engine::abi::J2kMctRgb8PackParams>(6, pack);
    dispatch_fused_idwt_grid(
        encoder,
        super::J2kWaveletTransform::Reversible53,
        &params.geometry,
        params.batch_count / 3,
    );
}

#[cfg(target_os = "macos")]
fn dispatch_fused_idwt_grid(
    encoder: &ComputeCommandEncoderRef,
    transform: super::J2kWaveletTransform,
    params: &J2kIdwtSingleDecompositionParams,
    batch_count: u32,
) {
    let tile = match transform {
        super::J2kWaveletTransform::Reversible53 => (IDWT53_2D_TILE_W, IDWT53_2D_TILE_H),
        super::J2kWaveletTransform::Irreversible97 => (
            irreversible::IDWT97_2D_TILE_W,
            irreversible::IDWT97_2D_TILE_H,
        ),
    };
    encoder.dispatch_threadgroups(
        j2k_metal_support::mtl_size(
            u64::from(params.width.div_ceil(tile.0)),
            u64::from(params.height.div_ceil(tile.1)),
            u64::from(batch_count),
        ),
        j2k_metal_support::mtl_size(IDWT53_2D_LANES, IDWT53_2D_ROWS, 1),
    );
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn fused_idwt_stacked_gray_store_pipeline(
    kernels: &crate::engine::runtime::DecodeKernels,
    transform: super::J2kWaveletTransform,
    kind: super::store::GrayStoreKind,
) -> Option<&ComputePipelineState> {
    let pipelines = match transform {
        super::J2kWaveletTransform::Reversible53 => &kernels.idwt53_stacked_gray_store,
        super::J2kWaveletTransform::Irreversible97 => &kernels.idwt97_stacked_gray_store,
    };
    pipelines.get(kind as usize)
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(in crate::engine) struct FusedStackedGrayStore<'a> {
    pub(in crate::engine) sub_bands: IdwtSubBandBuffers<'a>,
    pub(in crate::engine) params: J2kRepeatedIdwtSingleDecompositionParams,
    pub(in crate::engine) transform: super::J2kWaveletTransform,
    pub(in crate::engine) output: &'a crate::metal_types::BufferRef,
    pub(in crate::engine) output_offset_bytes: usize,
    pub(in crate::engine) store: super::J2kStackedGrayStoreParams,
}

/// Output matches the group's component store followed by its grayscale pack.
#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_fused_idwt_stacked_gray_store(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    request: FusedStackedGrayStore<'_>,
) {
    let FusedStackedGrayStore {
        sub_bands,
        params,
        transform,
        output,
        output_offset_bytes,
        store,
    } = request;
    encoder.setComputePipelineState(pipeline);
    sub_bands.bind(encoder, 0);
    encoder.set_buffer(4, Some(output), output_offset_bytes as u64);
    encoder.set_bytes::<J2kRepeatedIdwtSingleDecompositionParams>(5, &params);
    let store_slot = match transform {
        super::J2kWaveletTransform::Reversible53 => 6,
        super::J2kWaveletTransform::Irreversible97 => {
            bind_fused_idwt97_lift_steps(encoder, 6, &params.geometry, params.batch_count);
            8
        }
    };
    encoder.set_bytes::<super::J2kStackedGrayStoreParams>(store_slot, &store);
    dispatch_fused_idwt_grid(encoder, transform, &params.geometry, params.batch_count);
}
