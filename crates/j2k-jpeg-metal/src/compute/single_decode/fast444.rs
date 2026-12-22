// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{
    commit_and_wait_jpeg, fast_decode_status_error, new_command_buffer, pixel_format_to_out_format,
    CpuDecoder, Error, JpegColorSpace, JpegDecodeStatus, JpegFast444PacketV1, MetalRuntime,
    PixelFormat, PlaneMode, PlaneStage, Surface,
};
use crate::compute::entropy_decode::{BufferSource, DecodedPlanes};
use crate::compute::fast444_plan::Fast444Plan;
use crate::metal_types::Buffer;
use j2k_core::accelerator::GpuAbi;

#[cfg(target_os = "macos")]
pub(in crate::compute) fn fast444_plane_mode(decoder: &CpuDecoder<'_>) -> PlaneMode {
    match decoder.info().color_space {
        JpegColorSpace::Rgb => PlaneMode::Rgb,
        _ => PlaneMode::YCbCr,
    }
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast444_to_surface(
    runtime: &MetalRuntime,
    decoder: &CpuDecoder<'_>,
    packet: Option<&JpegFast444PacketV1>,
    fmt: PixelFormat,
) -> Result<Option<Surface>, Error> {
    let Some(packet) = packet else {
        return Ok(None);
    };
    let Some(_) = pixel_format_to_out_format(fmt) else {
        return Ok(None);
    };
    let plan = Fast444Plan::full(runtime, packet)?;
    let (stage, _) = decode_stage(
        runtime,
        packet,
        &plan,
        fast444_plane_mode(decoder),
        fmt,
        |status| Ok(fast_decode_status_error(status)),
    )?;
    stage.finish_resident_with_runtime(runtime, fmt).map(Some)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast444_to_private_rgb8_tile(
    runtime: &MetalRuntime,
    decoder: &CpuDecoder<'_>,
    packet: Option<&JpegFast444PacketV1>,
) -> Result<Option<crate::ResidentPrivateJpegTile>, Error> {
    let Some(packet) = packet else {
        return Ok(None);
    };
    let plan = Fast444Plan::full(runtime, packet)?;
    let (stage, status) = decode_stage(
        runtime,
        packet,
        &plan,
        fast444_plane_mode(decoder),
        PixelFormat::Rgb8,
        |status| Ok(fast_decode_status_error(status)),
    )?;
    stage
        .dispatch_private_rgb8_with_runtime(runtime, status)
        .map(Some)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast444_region_to_surface(
    runtime: &MetalRuntime,
    decoder: &CpuDecoder<'_>,
    packet: Option<&JpegFast444PacketV1>,
    fmt: PixelFormat,
    roi: j2k_jpeg::Rect,
) -> Result<Option<Surface>, Error> {
    let Some(packet) = packet else {
        return Ok(None);
    };
    let Some(_) = pixel_format_to_out_format(fmt) else {
        return Ok(None);
    };
    let plan = Fast444Plan::region(runtime, packet, roi)?;
    let (stage, _) = decode_stage(
        runtime,
        packet,
        &plan,
        fast444_plane_mode(decoder),
        fmt,
        |status| Ok(fast_decode_status_error(status)),
    )?;
    stage.finish_resident_with_runtime(runtime, fmt).map(Some)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast444_scaled_to_surface(
    runtime: &MetalRuntime,
    decoder: &CpuDecoder<'_>,
    packet: Option<&JpegFast444PacketV1>,
    fmt: PixelFormat,
    scale: j2k_core::Downscale,
) -> Result<Option<Surface>, Error> {
    let Some(packet) = packet else {
        return Ok(None);
    };
    let Some(_) = pixel_format_to_out_format(fmt) else {
        return Ok(None);
    };
    let Some(plan) = Fast444Plan::scaled(runtime, packet, scale) else {
        return Ok(None);
    };
    let (stage, _) = decode_stage(
        runtime,
        packet,
        &plan,
        fast444_plane_mode(decoder),
        fmt,
        |status| Ok(fast_decode_status_error(status)),
    )?;
    stage.finish_resident_with_runtime(runtime, fmt).map(Some)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast444_scaled_region_to_surface(
    runtime: &MetalRuntime,
    decoder: &CpuDecoder<'_>,
    packet: Option<&JpegFast444PacketV1>,
    fmt: PixelFormat,
    scaled_roi: j2k_jpeg::Rect,
    scale: j2k_core::Downscale,
) -> Result<Option<Surface>, Error> {
    let mode = fast444_plane_mode(decoder);
    try_decode_fast444_scaled_region_to_surface_with_mode_and_status(
        runtime,
        packet,
        fmt,
        scaled_roi,
        scale,
        mode,
        |status| Ok(fast_decode_status_error(status)),
    )
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast444_scaled_region_to_surface_with_mode_and_status(
    runtime: &MetalRuntime,
    packet: Option<&JpegFast444PacketV1>,
    fmt: PixelFormat,
    scaled_roi: j2k_jpeg::Rect,
    scale: j2k_core::Downscale,
    mode: PlaneMode,
    map_status: impl FnOnce(JpegDecodeStatus) -> Result<Error, Error>,
) -> Result<Option<Surface>, Error> {
    let Some(packet) = packet else {
        return Ok(None);
    };
    let Some(_) = pixel_format_to_out_format(fmt) else {
        return Ok(None);
    };
    let Some(plan) = Fast444Plan::scaled_region(runtime, packet, scale, scaled_roi)? else {
        return Ok(None);
    };
    let (stage, _) = decode_stage(runtime, packet, &plan, mode, fmt, map_status)?;
    stage.finish_resident_with_runtime(runtime, fmt).map(Some)
}

fn decode_stage<P: GpuAbi>(
    runtime: &MetalRuntime,
    packet: &JpegFast444PacketV1,
    plan: &Fast444Plan<'_, P>,
    mode: PlaneMode,
    fmt: PixelFormat,
    map_status: impl FnOnce(JpegDecodeStatus) -> Result<Error, Error>,
) -> Result<(PlaneStage, Buffer), Error> {
    let dispatch = plan.dispatch(fmt == PixelFormat::Gray8 && mode != PlaneMode::Rgb);
    let decoded = DecodedPlanes::allocate(runtime, packet, &dispatch, BufferSource::New)?;
    let command = new_command_buffer(&runtime.queue)?;
    decoded.encode(&command, packet, &dispatch)?;
    commit_and_wait_jpeg(&command)?;
    let ([plane0, plane1, plane2], status) = decoded.checked_planes(map_status)?;
    Ok((
        PlaneStage {
            dims: plan.output_dims,
            mode,
            plane0,
            plane1: Some(plane1),
            plane2: Some(plane2),
            cache_lease: None,
        },
        status,
    ))
}
