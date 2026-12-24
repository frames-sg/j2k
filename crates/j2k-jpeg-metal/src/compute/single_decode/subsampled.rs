// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::metal_types::prelude::*;

use crate::buffers::new_shared_buffer;
use crate::compute::entropy_decode::{BufferSource, DecodedPlanes, EntropyDispatch};
use crate::compute::fast_packets::region_restarts;

use super::super::{
    bind_three_plane_pack, commit_and_wait_jpeg, dispatch_2d_pipeline,
    encode_fast_subsampled_region_batch_item, encode_fast_subsampled_scaled_batch_item,
    fast422_status_error, fast_decode_status_error, fast_subsampled_full_mcu_scaled_window,
    fast_subsampled_params, fast_subsampled_scaled_params, fast_subsampled_scaled_region_params,
    fast_subsampled_windowed_pack_params_for_dims, first_decode_error_status, new_command_buffer,
    new_compute_command_encoder, new_private_buffer, pixel_format_to_out_format, CpuDecoder, Error,
    FastRgbDecodeBuffer, FastSubsampledMetal, JpegDecodeStatus, JpegFast420PacketV1,
    JpegFast420WindowedPackParams, JpegFast422PacketV1, MTLResourceOptions, MetalRuntime,
    PixelFormat, Rect, Surface,
};

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast422_to_surface(
    runtime: &MetalRuntime,
    packet: Option<&JpegFast422PacketV1>,
    fmt: PixelFormat,
) -> Result<Option<Surface>, Error> {
    try_decode_fast_subsampled_to_surface(runtime, packet, fmt, fast422_status_error)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn decode_fast422_to_rgb_buffer(
    runtime: &MetalRuntime,
    packet: Option<&JpegFast422PacketV1>,
    fmt: PixelFormat,
    output_storage: MTLResourceOptions,
) -> Result<Option<FastRgbDecodeBuffer>, Error> {
    decode_fast_subsampled_to_rgb_buffer(
        runtime,
        packet,
        fmt,
        output_storage,
        fast422_status_error,
        false,
    )
}

#[cfg(target_os = "macos")]
fn try_decode_fast_subsampled_to_surface<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    packet: Option<&P>,
    fmt: PixelFormat,
    map_status: impl Fn(JpegDecodeStatus) -> Error,
) -> Result<Option<Surface>, Error> {
    let Some(decoded) = decode_fast_subsampled_to_rgb_buffer(
        runtime,
        packet,
        fmt,
        MTLResourceOptions::StorageModeShared,
        map_status,
        true,
    )?
    else {
        return Ok(None);
    };
    Ok(Some(Surface::from_metal_buffer(
        decoded.buffer,
        decoded.dimensions,
        fmt,
    )?))
}

#[cfg(target_os = "macos")]
fn decode_fast_subsampled_to_rgb_buffer<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    packet: Option<&P>,
    fmt: PixelFormat,
    output_storage: MTLResourceOptions,
    map_status: impl Fn(JpegDecodeStatus) -> Error,
    reuse_temporaries: bool,
) -> Result<Option<FastRgbDecodeBuffer>, Error> {
    let Some(packet) = packet else {
        return Ok(None);
    };
    let Some(_out_format) = pixel_format_to_out_format(fmt) else {
        return Ok(None);
    };

    let params = fast_subsampled_params(packet, fmt)?;
    let y_len = params.width as usize * params.height as usize;
    let chroma_len = params.chroma_width as usize * params.chroma_height as usize;
    let mut scratch = reuse_temporaries
        .then(|| runtime.batch_scratch())
        .transpose()?;
    let dispatch = EntropyDispatch {
        pipeline: P::decode_pipeline(runtime),
        params: &params,
        restart_offsets: packet.restart_offsets(),
        luma_len: y_len,
        chroma_len,
        shared_luma: fmt == PixelFormat::Gray8,
    };
    let decoded = DecodedPlanes::allocate(
        runtime,
        packet,
        &dispatch,
        scratch
            .as_deref_mut()
            .map_or(BufferSource::New, BufferSource::Scratch),
    )?;

    let out_buffer = if fmt == PixelFormat::Gray8 {
        None
    } else {
        let out_len = crate::batch_allocation::checked_count_product(
            params.out_stride as usize,
            params.height as usize,
            "JPEG Metal subsampled output bytes",
        )?;
        Some(
            if output_storage == MTLResourceOptions::StorageModePrivate {
                new_private_buffer(&runtime.device, out_len)?
            } else {
                new_shared_buffer(&runtime.device, out_len)?
            },
        )
    };

    let command_buffer = new_command_buffer(&runtime.queue)?;
    decoded.encode(&command_buffer, packet, &dispatch)?;

    if let Some(out_buffer) = out_buffer.as_ref() {
        let Some(pack_pipeline) = P::pack_pipeline_for_format(runtime, fmt) else {
            return Ok(None);
        };
        let pack_encoder = new_compute_command_encoder(&command_buffer)?;
        pack_encoder.setComputePipelineState(pack_pipeline);
        bind_three_plane_pack(
            &pack_encoder,
            decoded.planes.each_ref().map(Some),
            out_buffer,
            &params,
        );
        dispatch_2d_pipeline(&pack_encoder, pack_pipeline, packet.dimensions());
        pack_encoder.endEncoding();
    }

    commit_and_wait_jpeg(&command_buffer)?;
    let ([y_plane, _, _], status_buffer) =
        decoded.checked_planes(|status| Ok(map_status(status)))?;

    Ok(Some(FastRgbDecodeBuffer {
        buffer: out_buffer.unwrap_or(y_plane),
        dimensions: packet.dimensions(),
        status_buffer,
        command_buffer,
    }))
}

#[cfg(target_os = "macos")]
fn try_decode_fast_subsampled_region_to_surface<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    packet: Option<&P>,
    fmt: PixelFormat,
    roi: j2k_jpeg::Rect,
    map_status: impl Fn(JpegDecodeStatus) -> Error,
) -> Result<Option<Surface>, Error> {
    let Some(packet) = packet else {
        return Ok(None);
    };
    let Some(_) = pixel_format_to_out_format(fmt) else {
        return Ok(None);
    };

    let command_buffer = new_command_buffer(&runtime.queue)?;
    let mut scratch = runtime.batch_scratch()?;
    let item = encode_fast_subsampled_region_batch_item(
        runtime,
        &command_buffer,
        packet,
        fmt,
        Rect {
            x: roi.x,
            y: roi.y,
            w: roi.w,
            h: roi.h,
        },
        Some(&mut scratch),
    )?;
    commit_and_wait_jpeg(&command_buffer)?;

    if let Some(status) = first_decode_error_status(&item.status_buffer, item.decode_threads)? {
        return Err(map_status(status));
    }

    Ok(Some(item.surface))
}

#[cfg(target_os = "macos")]
fn try_decode_fast_subsampled_scaled_to_surface<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    packet: Option<&P>,
    fmt: PixelFormat,
    scale: j2k_core::Downscale,
    map_status: impl Fn(JpegDecodeStatus) -> Error,
) -> Result<Option<Surface>, Error> {
    let Some(packet) = packet else {
        return Ok(None);
    };
    let Some(_) = pixel_format_to_out_format(fmt) else {
        return Ok(None);
    };
    if fast_subsampled_scaled_params(packet, scale).is_none() {
        return Ok(None);
    }

    let command_buffer = new_command_buffer(&runtime.queue)?;
    let mut scratch = runtime.batch_scratch()?;
    let item = encode_fast_subsampled_scaled_batch_item(
        runtime,
        &command_buffer,
        packet,
        fmt,
        scale,
        Some(&mut scratch),
    )?;
    commit_and_wait_jpeg(&command_buffer)?;

    if let Some(status) = first_decode_error_status(&item.status_buffer, item.decode_threads)? {
        return Err(map_status(status));
    }

    Ok(Some(item.surface))
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast422_region_to_surface(
    runtime: &MetalRuntime,
    packet: Option<&JpegFast422PacketV1>,
    fmt: PixelFormat,
    roi: j2k_jpeg::Rect,
) -> Result<Option<Surface>, Error> {
    try_decode_fast_subsampled_region_to_surface(runtime, packet, fmt, roi, fast422_status_error)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast422_scaled_to_surface(
    runtime: &MetalRuntime,
    packet: Option<&JpegFast422PacketV1>,
    fmt: PixelFormat,
    scale: j2k_core::Downscale,
) -> Result<Option<Surface>, Error> {
    try_decode_fast_subsampled_scaled_to_surface(runtime, packet, fmt, scale, fast422_status_error)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast422_scaled_region_to_surface(
    runtime: &MetalRuntime,
    packet: Option<&JpegFast422PacketV1>,
    fmt: PixelFormat,
    scaled_roi: j2k_jpeg::Rect,
    scale: j2k_core::Downscale,
) -> Result<Option<Surface>, Error> {
    try_decode_fast_subsampled_scaled_region_to_surface(
        runtime,
        packet,
        fmt,
        scaled_roi,
        scale,
        |status| Ok(fast422_status_error(status)),
    )
}

#[cfg(target_os = "macos")]
fn try_decode_fast_subsampled_scaled_region_to_surface<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    packet: Option<&P>,
    fmt: PixelFormat,
    scaled_roi: j2k_jpeg::Rect,
    scale: j2k_core::Downscale,
    map_status: impl FnOnce(JpegDecodeStatus) -> Result<Error, Error>,
) -> Result<Option<Surface>, Error> {
    let Some(packet) = packet else {
        return Ok(None);
    };
    let Some(_) = pixel_format_to_out_format(fmt) else {
        return Ok(None);
    };
    let Some(full_params) = fast_subsampled_scaled_params(packet, scale) else {
        return Ok(None);
    };
    let source_window = fast_subsampled_full_mcu_scaled_window::<P>(
        (full_params.scaled_width, full_params.scaled_height),
        scaled_roi,
        full_params.scale_shift,
    );
    let Some(mut decode_params) =
        fast_subsampled_scaled_region_params(packet, scale, source_window)
    else {
        return Ok(None);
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
        full_params.scale_shift,
    );
    let pack_params = fast_subsampled_windowed_pack_params_for_dims::<P>(
        (source_window.w, source_window.h),
        chroma,
        fmt,
        local_roi,
    )?;
    let y_len = source_window.w as usize * source_window.h as usize;
    let chroma_len = chroma.plane_len();
    let mut scratch = runtime.batch_scratch()?;
    let dispatch = EntropyDispatch {
        pipeline: P::scaled_region_decode_pipeline(runtime),
        params: &decode_params,
        restart_offsets: restarts.offsets,
        luma_len: y_len,
        chroma_len,
        shared_luma: false,
    };
    let decoded = DecodedPlanes::allocate(
        runtime,
        packet,
        &dispatch,
        BufferSource::Scratch(&mut scratch),
    )?;

    let out_len = crate::batch_allocation::checked_count_product(
        pack_params.out_stride as usize,
        scaled_roi.h as usize,
        "JPEG Metal subsampled region output bytes",
    )?;
    let out_buffer = new_shared_buffer(&runtime.device, out_len)?;

    let command_buffer = new_command_buffer(&runtime.queue)?;
    decoded.encode(&command_buffer, packet, &dispatch)?;

    let pack_encoder = new_compute_command_encoder(&command_buffer)?;
    let pack_pipeline = P::pack_windowed_pipeline_for_format(runtime, fmt);
    pack_encoder.setComputePipelineState(pack_pipeline);
    bind_three_plane_pack::<JpegFast420WindowedPackParams>(
        &pack_encoder,
        decoded.planes.each_ref().map(Some),
        &out_buffer,
        &pack_params,
    );
    dispatch_2d_pipeline(&pack_encoder, pack_pipeline, (scaled_roi.w, scaled_roi.h));
    pack_encoder.endEncoding();

    commit_and_wait_jpeg(&command_buffer)?;

    decoded.checked_planes(map_status)?;

    Ok(Some(Surface::from_metal_buffer(
        out_buffer,
        (scaled_roi.w, scaled_roi.h),
        fmt,
    )?))
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast420_to_surface(
    runtime: &MetalRuntime,
    _decoder: &CpuDecoder<'_>,
    packet: Option<&JpegFast420PacketV1>,
    fmt: PixelFormat,
) -> Result<Option<Surface>, Error> {
    try_decode_fast_subsampled_to_surface(runtime, packet, fmt, fast_decode_status_error)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn decode_fast420_to_rgb_buffer(
    runtime: &MetalRuntime,
    _decoder: &CpuDecoder<'_>,
    packet: Option<&JpegFast420PacketV1>,
    fmt: PixelFormat,
    output_storage: MTLResourceOptions,
) -> Result<Option<FastRgbDecodeBuffer>, Error> {
    decode_fast_subsampled_to_rgb_buffer(
        runtime,
        packet,
        fmt,
        output_storage,
        fast_decode_status_error,
        false,
    )
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast420_region_to_surface(
    runtime: &MetalRuntime,
    _decoder: &CpuDecoder<'_>,
    packet: Option<&JpegFast420PacketV1>,
    fmt: PixelFormat,
    roi: j2k_jpeg::Rect,
) -> Result<Option<Surface>, Error> {
    try_decode_fast_subsampled_region_to_surface(
        runtime,
        packet,
        fmt,
        roi,
        fast_decode_status_error,
    )
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast420_scaled_to_surface(
    runtime: &MetalRuntime,
    _decoder: &CpuDecoder<'_>,
    packet: Option<&JpegFast420PacketV1>,
    fmt: PixelFormat,
    scale: j2k_core::Downscale,
) -> Result<Option<Surface>, Error> {
    try_decode_fast_subsampled_scaled_to_surface(
        runtime,
        packet,
        fmt,
        scale,
        fast_decode_status_error,
    )
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast420_scaled_region_to_surface(
    runtime: &MetalRuntime,
    _decoder: &CpuDecoder<'_>,
    packet: Option<&JpegFast420PacketV1>,
    fmt: PixelFormat,
    scaled_roi: j2k_jpeg::Rect,
    scale: j2k_core::Downscale,
) -> Result<Option<Surface>, Error> {
    try_decode_fast420_scaled_region_to_surface_with_status(
        runtime,
        packet,
        fmt,
        scaled_roi,
        scale,
        |status| Ok(fast_decode_status_error(status)),
    )
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast420_scaled_region_to_surface_with_status(
    runtime: &MetalRuntime,
    packet: Option<&JpegFast420PacketV1>,
    fmt: PixelFormat,
    scaled_roi: j2k_jpeg::Rect,
    scale: j2k_core::Downscale,
    map_status: impl FnOnce(JpegDecodeStatus) -> Result<Error, Error>,
) -> Result<Option<Surface>, Error> {
    try_decode_fast_subsampled_scaled_region_to_surface(
        runtime, packet, fmt, scaled_roi, scale, map_status,
    )
}
