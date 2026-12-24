// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::metal_types::prelude::*;

use crate::buffers::new_shared_buffer;
use crate::buffers::MetalBatchScratch;
use crate::compute::entropy_decode::{
    encode_entropy, BufferSource, DecodedPlanes, EntropyDispatch,
};
use crate::compute::fast_packets::region_restarts;

use super::super::{
    batch, bind_three_plane_pack, core_rect_to_jpeg, dispatch_2d_pipeline,
    fast_subsampled_full_mcu_scaled_window, fast_subsampled_full_mcu_window,
    fast_subsampled_params, fast_subsampled_region_params, fast_subsampled_scaled_params,
    fast_subsampled_scaled_region_params, fast_subsampled_windowed_pack_params_for_dims,
    new_compute_command_encoder, pixel_format_to_out_format, BatchedDecodeItem, CommandBufferRef,
    Error, FastSubsampledMetal, JpegFast420Params, JpegFast420WindowedPackParams, MetalRuntime,
    PixelFormat, Rect, Surface,
};
use super::conversion::checked_u32;
use super::requests::{
    FastSubsampledOpBatchItemRequest, FastSubsampledScaledRegionBatchItemRequest,
};

#[cfg(target_os = "macos")]
pub(in crate::compute) fn encode_fast_subsampled_region_batch_item<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    packet: &P,
    fmt: PixelFormat,
    roi: Rect,
    scratch: Option<&mut MetalBatchScratch>,
) -> Result<BatchedDecodeItem, Error> {
    let roi = core_rect_to_jpeg(roi);
    let source_window = fast_subsampled_full_mcu_window::<P>(packet.dimensions(), roi);
    let mut params = fast_subsampled_region_params(packet, fmt, source_window)?;
    let restarts = region_restarts(packet, source_window, (P::MCU_WIDTH, P::MCU_HEIGHT))?;
    params.restart_start_mcu = restarts.start_mcu;
    params.restart_offset_count = restarts.count;
    params.entropy_len = restarts.entropy_len;

    let local_roi = j2k_jpeg::Rect {
        x: roi.x - source_window.x,
        y: roi.y - source_window.y,
        w: roi.w,
        h: roi.h,
    };
    let chroma = P::scaled_chroma(packet.dimensions().0, (source_window.w, source_window.h), 0);
    let pack_params = fast_subsampled_windowed_pack_params_for_dims::<P>(
        (source_window.w, source_window.h),
        chroma,
        fmt,
        local_roi,
    )?;
    let y_len = source_window.w as usize * source_window.h as usize;
    let chroma_len = chroma.plane_len();
    let decoded = encode_entropy(
        runtime,
        command_buffer,
        packet,
        &EntropyDispatch {
            pipeline: P::region_decode_pipeline(runtime),
            params: &params,
            restart_offsets: restarts.offsets,
            luma_len: y_len,
            chroma_len,
            shared_luma: false,
        },
        scratch.map_or(BufferSource::New, BufferSource::Scratch),
    )?;
    pack_window::<P>(
        runtime,
        command_buffer,
        decoded,
        &pack_params,
        (roi.w, roi.h),
        fmt,
        "JPEG Metal packed region output bytes",
    )
}

#[expect(
    clippy::similar_names,
    reason = "Cb and Cr are normative JPEG component names"
)]
pub(in crate::compute) fn encode_fast_subsampled_scaled_batch_item<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    packet: &P,
    fmt: PixelFormat,
    scale: j2k_core::Downscale,
    scratch: Option<&mut MetalBatchScratch>,
) -> Result<BatchedDecodeItem, Error> {
    let Some(params) = fast_subsampled_scaled_params(packet, scale) else {
        return Err(Error::MetalKernel {
            message: format!("unsupported JPEG Metal {} scale {scale:?}", P::FAMILY_NAME),
        });
    };

    let y_len = params.scaled_width as usize * params.scaled_height as usize;
    let chroma_len = params.chroma_width as usize * params.chroma_height as usize;
    let decoded = encode_entropy(
        runtime,
        command_buffer,
        packet,
        &EntropyDispatch {
            pipeline: P::scaled_decode_pipeline(runtime),
            params: &params,
            restart_offsets: packet.restart_offsets(),
            luma_len: y_len,
            chroma_len,
            shared_luma: fmt == PixelFormat::Gray8,
        },
        scratch.map_or(BufferSource::New, BufferSource::Scratch),
    )?;
    let [y_plane, cb_plane, cr_plane] = &decoded.planes;

    let out_buffer = if fmt == PixelFormat::Gray8 {
        None
    } else {
        let row_bytes = crate::batch_allocation::checked_count_product(
            params.scaled_width as usize,
            fmt.bytes_per_pixel(),
            "JPEG Metal packed scaled row bytes",
        )?;
        let out_len = crate::batch_allocation::checked_count_product(
            row_bytes,
            params.scaled_height as usize,
            "JPEG Metal packed scaled output bytes",
        )?;
        Some(new_shared_buffer(&runtime.device, out_len)?)
    };

    if let Some(out_buffer) = out_buffer.as_ref() {
        let chroma = P::scaled_chroma(
            packet.dimensions().0,
            (params.scaled_width, params.scaled_height),
            params.scale_shift,
        );
        let pack_params = JpegFast420Params {
            width: params.scaled_width,
            height: params.scaled_height,
            chroma_width: params.chroma_width,
            chroma_height: params.chroma_height,
            mcus_per_row: params.mcus_per_row,
            mcu_rows: params.mcu_rows,
            restart_interval_mcus: params.restart_interval_mcus,
            restart_offset_count: params.restart_offset_count,
            restart_start_mcu: params.restart_start_mcu,
            entropy_len: params.entropy_len,
            out_stride: checked_u32(
                params.scaled_width as usize * fmt.bytes_per_pixel(),
                "scaled output stride",
            )?,
            alpha: u32::from(u8::MAX),
            out_format: pixel_format_to_out_format(fmt).ok_or_else(|| Error::MetalKernel {
                message: format!("unsupported JPEG Metal pixel format {fmt:?}"),
            })?,
            origin_x: 0,
            origin_y: 0,
            chroma_mode: chroma.mode,
        };
        let Some(pack_pipeline) = P::pack_pipeline_for_format(runtime, fmt) else {
            return Err(Error::MetalKernel {
                message: format!(
                    "unsupported JPEG Metal {} pixel format {fmt:?}",
                    P::FAMILY_NAME
                ),
            });
        };
        let pack_encoder = new_compute_command_encoder(command_buffer)?;
        pack_encoder.setComputePipelineState(pack_pipeline);
        pack_encoder.bind_buffer(0, Some(y_plane), 0);
        pack_encoder.bind_buffer(1, Some(cb_plane), 0);
        pack_encoder.bind_buffer(2, Some(cr_plane), 0);
        pack_encoder.bind_buffer(3, Some(out_buffer), 0);
        pack_encoder.bind_bytes::<JpegFast420Params>(4, &pack_params);
        dispatch_2d_pipeline(
            &pack_encoder,
            pack_pipeline,
            (params.scaled_width, params.scaled_height),
        );
        pack_encoder.endEncoding();
    }

    let surface = Surface::from_metal_buffer(
        out_buffer.unwrap_or_else(|| y_plane.clone()),
        (params.scaled_width, params.scaled_height),
        fmt,
    )?;

    Ok(decoded.finish(surface))
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn encode_fast_subsampled_scaled_region_batch_item<
    P: FastSubsampledMetal,
>(
    request: FastSubsampledScaledRegionBatchItemRequest<'_, P>,
) -> Result<BatchedDecodeItem, Error> {
    let FastSubsampledScaledRegionBatchItemRequest {
        runtime,
        command_buffer,
        device_buffer_cache,
        packet,
        fmt,
        roi,
        scale,
    } = request;
    let Some(full_params) = fast_subsampled_scaled_params(packet, scale) else {
        return Err(Error::MetalKernel {
            message: format!("unsupported JPEG Metal {} scale {scale:?}", P::FAMILY_NAME),
        });
    };
    let scaled_roi = core_rect_to_jpeg(roi.scaled_covering(scale));
    let source_window = fast_subsampled_full_mcu_scaled_window::<P>(
        (full_params.scaled_width, full_params.scaled_height),
        scaled_roi,
        full_params.scale_shift,
    );
    let Some(mut decode_params) =
        fast_subsampled_scaled_region_params(packet, scale, source_window)
    else {
        return Err(Error::MetalKernel {
            message: format!(
                "unsupported JPEG Metal {} scaled region {scale:?}",
                P::FAMILY_NAME
            ),
        });
    };
    let mcu_width = P::MCU_WIDTH >> decode_params.scale_shift;
    let mcu_height = P::MCU_HEIGHT >> decode_params.scale_shift;
    let restarts = region_restarts(packet, source_window, (mcu_width, mcu_height))?;
    decode_params.restart_start_mcu = restarts.start_mcu;
    decode_params.restart_offset_count = restarts.count;
    decode_params.entropy_len = restarts.entropy_len;
    let local_roi = j2k_jpeg::Rect {
        x: scaled_roi.x - source_window.x,
        y: scaled_roi.y - source_window.y,
        w: scaled_roi.w,
        h: scaled_roi.h,
    };
    let chroma = P::scaled_chroma(
        packet.dimensions().0,
        (source_window.w, source_window.h),
        decode_params.scale_shift,
    );
    let pack_params = fast_subsampled_windowed_pack_params_for_dims::<P>(
        (source_window.w, source_window.h),
        chroma,
        fmt,
        local_roi,
    )?;
    let y_len = source_window.w as usize * source_window.h as usize;
    let chroma_len = chroma.plane_len();
    let decoded = encode_entropy(
        runtime,
        command_buffer,
        packet,
        &EntropyDispatch {
            pipeline: P::scaled_region_decode_pipeline(runtime),
            params: &decode_params,
            restart_offsets: restarts.offsets,
            luma_len: y_len,
            chroma_len,
            shared_luma: false,
        },
        BufferSource::PacketCache(device_buffer_cache),
    )?;
    pack_window::<P>(
        runtime,
        command_buffer,
        decoded,
        &pack_params,
        (scaled_roi.w, scaled_roi.h),
        fmt,
        "JPEG Metal packed scaled-region output bytes",
    )
}

fn pack_window<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    decoded: DecodedPlanes,
    params: &JpegFast420WindowedPackParams,
    dimensions: (u32, u32),
    fmt: PixelFormat,
    allocation: &'static str,
) -> Result<BatchedDecodeItem, Error> {
    let out_len = crate::batch_allocation::checked_count_product(
        params.out_stride as usize,
        dimensions.1 as usize,
        allocation,
    )?;
    let output = new_shared_buffer(&runtime.device, out_len)?;
    let encoder = new_compute_command_encoder(command_buffer)?;
    let pipeline = P::pack_windowed_pipeline_for_format(runtime, fmt);
    encoder.setComputePipelineState(pipeline);
    bind_three_plane_pack(
        &encoder,
        decoded.planes.each_ref().map(Some),
        &output,
        params,
    );
    dispatch_2d_pipeline(&encoder, pipeline, dimensions);
    encoder.endEncoding();
    Ok(decoded.finish(Surface::from_metal_buffer(output, dimensions, fmt)?))
}

#[cfg(target_os = "macos")]
#[expect(
    clippy::similar_names,
    reason = "Cb and Cr are normative JPEG component names"
)]
pub(in crate::compute) fn encode_fast_subsampled_batch_item<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    packet: &P,
    fmt: PixelFormat,
) -> Result<BatchedDecodeItem, Error> {
    let params = fast_subsampled_params(packet, fmt)?;
    let y_len = params.width as usize * params.height as usize;
    let chroma_len = params.chroma_width as usize * params.chroma_height as usize;
    let decoded = encode_entropy(
        runtime,
        command_buffer,
        packet,
        &EntropyDispatch {
            pipeline: P::decode_pipeline(runtime),
            params: &params,
            restart_offsets: packet.restart_offsets(),
            luma_len: y_len,
            chroma_len,
            shared_luma: fmt == PixelFormat::Gray8,
        },
        BufferSource::New,
    )?;
    let [y_plane, cb_plane, cr_plane] = &decoded.planes;

    let surface = if fmt == PixelFormat::Gray8 {
        Surface::from_metal_buffer(y_plane.clone(), packet.dimensions(), fmt)
    } else {
        let Some(pack_pipeline) = P::pack_pipeline_for_format(runtime, fmt) else {
            return Err(Error::MetalKernel {
                message: format!(
                    "unsupported JPEG Metal {} pixel format {fmt:?}",
                    P::FAMILY_NAME
                ),
            });
        };
        let out_len = crate::batch_allocation::checked_count_product(
            params.out_stride as usize,
            params.height as usize,
            "JPEG Metal packed full output bytes",
        )?;
        let out_buffer = new_shared_buffer(&runtime.device, out_len)?;
        let pack_encoder = new_compute_command_encoder(command_buffer)?;
        pack_encoder.setComputePipelineState(pack_pipeline);
        bind_three_plane_pack::<JpegFast420Params>(
            &pack_encoder,
            [Some(y_plane), Some(cb_plane), Some(cr_plane)],
            &out_buffer,
            &params,
        );
        dispatch_2d_pipeline(&pack_encoder, pack_pipeline, packet.dimensions());
        pack_encoder.endEncoding();
        Surface::from_metal_buffer(out_buffer, packet.dimensions(), fmt)
    }?;

    Ok(decoded.finish(surface))
}

/// Route one batch request to the family's encode item for its op.
#[cfg(target_os = "macos")]
pub(in crate::compute) fn encode_fast_subsampled_op_batch_item<P: FastSubsampledMetal>(
    request: FastSubsampledOpBatchItemRequest<'_, P>,
) -> Result<BatchedDecodeItem, Error> {
    let FastSubsampledOpBatchItemRequest {
        runtime,
        command_buffer,
        device_buffer_cache,
        packet,
        fmt,
        op,
    } = request;
    match op {
        batch::BatchOp::Full => {
            encode_fast_subsampled_batch_item(runtime, command_buffer, packet, fmt)
        }
        batch::BatchOp::Region(roi) => encode_fast_subsampled_region_batch_item(
            runtime,
            command_buffer,
            packet,
            fmt,
            roi,
            None,
        ),
        batch::BatchOp::Scaled(scale) => encode_fast_subsampled_scaled_batch_item(
            runtime,
            command_buffer,
            packet,
            fmt,
            scale,
            None,
        ),
        batch::BatchOp::RegionScaled { roi, scale } => {
            encode_fast_subsampled_scaled_region_batch_item(
                FastSubsampledScaledRegionBatchItemRequest {
                    runtime,
                    command_buffer,
                    device_buffer_cache,
                    packet,
                    fmt,
                    roi,
                    scale,
                },
            )
        }
    }
}
