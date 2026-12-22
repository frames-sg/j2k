// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{
    core_rect_to_jpeg, BatchDeviceBufferCache, BatchedDecodeItem, CommandBufferRef, Error,
    JpegFast444PacketV1, MetalRuntime, PixelFormat, PlaneMode, Rect,
};
use super::requests::Fast444ScaledRegionBatchItemRequest;
use super::surface::{encode_jpeg_pack_to_surface_in_command_buffer, JpegPackSurfaceRequest};
use crate::compute::entropy_decode::{encode_entropy, BufferSource};
use crate::compute::fast444_plan::Fast444Plan;
use j2k_core::accelerator::GpuAbi;

#[cfg(target_os = "macos")]
pub(in crate::compute) fn encode_fast444_region_batch_item(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    packet: &JpegFast444PacketV1,
    mode: PlaneMode,
    fmt: PixelFormat,
    roi: Rect,
) -> Result<BatchedDecodeItem, Error> {
    let plan = Fast444Plan::region(runtime, packet, core_rect_to_jpeg(roi))?;
    encode_fast444_dispatch(runtime, command_buffer, packet, mode, fmt, &plan, None)
}

pub(in crate::compute) fn encode_fast444_scaled_batch_item(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    packet: &JpegFast444PacketV1,
    mode: PlaneMode,
    fmt: PixelFormat,
    scale: j2k_core::Downscale,
) -> Result<BatchedDecodeItem, Error> {
    let plan = Fast444Plan::scaled(runtime, packet, scale).ok_or_else(|| Error::MetalKernel {
        message: format!("unsupported JPEG Metal fast444 scale {scale:?}"),
    })?;
    encode_fast444_dispatch(runtime, command_buffer, packet, mode, fmt, &plan, None)
}

pub(in crate::compute) fn encode_fast444_scaled_region_batch_item(
    request: Fast444ScaledRegionBatchItemRequest<'_>,
) -> Result<BatchedDecodeItem, Error> {
    let Fast444ScaledRegionBatchItemRequest {
        runtime,
        command_buffer,
        device_buffer_cache,
        packet,
        mode,
        fmt,
        roi,
        scale,
    } = request;
    let plan = Fast444Plan::scaled_region(
        runtime,
        packet,
        scale,
        core_rect_to_jpeg(roi.scaled_covering(scale)),
    )?
    .ok_or_else(|| Error::MetalKernel {
        message: format!("unsupported JPEG Metal fast444 scaled region {scale:?}"),
    })?;
    encode_fast444_dispatch(
        runtime,
        command_buffer,
        packet,
        mode,
        fmt,
        &plan,
        Some(device_buffer_cache),
    )
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn encode_fast444_batch_item(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    packet: &JpegFast444PacketV1,
    mode: PlaneMode,
    fmt: PixelFormat,
) -> Result<BatchedDecodeItem, Error> {
    let plan = Fast444Plan::full(runtime, packet)?;
    encode_fast444_dispatch(runtime, command_buffer, packet, mode, fmt, &plan, None)
}

#[expect(clippy::similar_names, reason = "Cb and Cr are JPEG component names")]
fn encode_fast444_dispatch<P: GpuAbi>(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    packet: &JpegFast444PacketV1,
    mode: PlaneMode,
    fmt: PixelFormat,
    plan: &Fast444Plan<'_, P>,
    cache: Option<&mut BatchDeviceBufferCache>,
) -> Result<BatchedDecodeItem, Error> {
    let decoded = encode_entropy(
        runtime,
        command_buffer,
        packet,
        &plan.dispatch(fmt == PixelFormat::Gray8 && mode != PlaneMode::Rgb),
        cache.map_or(BufferSource::New, BufferSource::PacketCache),
    )?;
    let [y_plane, cb_plane, cr_plane] = &decoded.planes;
    let surface = encode_jpeg_pack_to_surface_in_command_buffer(
        runtime,
        command_buffer,
        JpegPackSurfaceRequest {
            plane0: y_plane,
            plane1: Some(cb_plane),
            plane2: Some(cr_plane),
            dims: plan.output_dims,
            mode,
            fmt,
        },
    )?;

    Ok(decoded.finish(surface))
}
