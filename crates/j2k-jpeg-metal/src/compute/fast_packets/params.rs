// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{
    checked_u32, new_shared_buffer_with_data, pixel_format_to_out_format, Buffer, Device, Error,
    JpegEntropyCheckpointHost, JpegEntropyCheckpointV1, JpegFast420Params, JpegFast420ScaledParams,
    JpegFast420WindowedPackParams, JpegFast444PacketV1, JpegFast444Params, JpegFast444ScaledParams,
    PixelFormat,
};
use super::descriptors::{FastSubsampledPacket, ScaledChroma};
use crate::buffers::{checked_copy_bytes_to_buffer_at, new_shared_buffer};
use j2k_core::accelerator::GpuAbi;

pub(in crate::compute) fn fast_subsampled_params<P: FastSubsampledPacket>(
    packet: &P,
    fmt: PixelFormat,
) -> Result<JpegFast420Params, Error> {
    let out_format = pixel_format_to_out_format(fmt).ok_or_else(|| Error::MetalKernel {
        message: format!(
            "unsupported JPEG Metal {} pixel format {fmt:?}",
            P::FAMILY_NAME
        ),
    })?;
    let out_stride = packet.dimensions().0 as usize * fmt.bytes_per_pixel();
    let chroma = P::scaled_chroma(packet.dimensions().0, packet.dimensions(), 0);
    Ok(JpegFast420Params {
        width: packet.dimensions().0,
        height: packet.dimensions().1,
        chroma_width: chroma.width,
        chroma_height: chroma.height,
        mcus_per_row: packet.mcus_per_row(),
        mcu_rows: packet.mcu_rows(),
        restart_interval_mcus: packet.restart_interval_mcus(),
        restart_offset_count: checked_entropy_segment_count(
            packet.restart_interval_mcus(),
            packet.restart_offsets().len(),
            packet.entropy_checkpoints().len(),
        )?,
        restart_start_mcu: 0,
        entropy_len: checked_u32(packet.entropy_bytes().len(), P::ENTROPY_PAYLOAD_CTX)?,
        out_stride: checked_u32(out_stride, P::OUTPUT_STRIDE_CTX)?,
        alpha: u32::from(u8::MAX),
        out_format,
        origin_x: 0,
        origin_y: 0,
        chroma_mode: chroma.mode,
    })
}

pub(in crate::compute) fn fast_subsampled_region_params<P: FastSubsampledPacket>(
    packet: &P,
    fmt: PixelFormat,
    source_window: j2k_jpeg::Rect,
) -> Result<JpegFast420Params, Error> {
    let out_format = pixel_format_to_out_format(fmt).ok_or_else(|| Error::MetalKernel {
        message: format!(
            "unsupported JPEG Metal {} pixel format {fmt:?}",
            P::FAMILY_NAME
        ),
    })?;
    let out_stride = source_window.w as usize * fmt.bytes_per_pixel();
    let chroma = P::scaled_chroma(packet.dimensions().0, (source_window.w, source_window.h), 0);
    Ok(JpegFast420Params {
        width: source_window.w,
        height: source_window.h,
        chroma_width: chroma.width,
        chroma_height: chroma.height,
        mcus_per_row: packet.mcus_per_row(),
        mcu_rows: packet.mcu_rows(),
        restart_interval_mcus: packet.restart_interval_mcus(),
        restart_offset_count: checked_entropy_segment_count(
            packet.restart_interval_mcus(),
            packet.restart_offsets().len(),
            packet.entropy_checkpoints().len(),
        )?,
        restart_start_mcu: 0,
        entropy_len: checked_u32(packet.entropy_bytes().len(), P::ENTROPY_PAYLOAD_CTX)?,
        out_stride: checked_u32(out_stride, P::REGION_OUTPUT_STRIDE_CTX)?,
        alpha: u32::from(u8::MAX),
        out_format,
        origin_x: source_window.x,
        origin_y: source_window.y,
        chroma_mode: chroma.mode,
    })
}

pub(in crate::compute) fn fast_subsampled_scaled_params<P: FastSubsampledPacket>(
    packet: &P,
    scale: j2k_core::Downscale,
) -> Option<JpegFast420ScaledParams> {
    let scale_shift = match scale {
        j2k_core::Downscale::None => 0,
        j2k_core::Downscale::Half => 1,
        j2k_core::Downscale::Quarter => 2,
        j2k_core::Downscale::Eighth => 3,
        _ => return None,
    };
    let denom = 1u32 << scale_shift;
    let scaled_width = packet.dimensions().0.div_ceil(denom);
    let scaled_height = packet.dimensions().1.div_ceil(denom);
    let chroma = P::scaled_chroma(
        packet.dimensions().0,
        (scaled_width, scaled_height),
        scale_shift,
    );
    Some(JpegFast420ScaledParams {
        scaled_width,
        scaled_height,
        chroma_width: chroma.width,
        chroma_height: chroma.height,
        mcus_per_row: packet.mcus_per_row(),
        mcu_rows: packet.mcu_rows(),
        restart_interval_mcus: packet.restart_interval_mcus(),
        restart_offset_count: optional_entropy_segment_count(
            packet.restart_interval_mcus(),
            packet.restart_offsets().len(),
            packet.entropy_checkpoints().len(),
        )?,
        restart_start_mcu: 0,
        entropy_len: checked_u32(packet.entropy_bytes().len(), P::SCALED_ENTROPY_PAYLOAD_CTX)
            .ok()?,
        scale_shift,
        origin_x: 0,
        origin_y: 0,
    })
}

pub(in crate::compute) fn fast_subsampled_scaled_region_params<P: FastSubsampledPacket>(
    packet: &P,
    scale: j2k_core::Downscale,
    source_window: j2k_jpeg::Rect,
) -> Option<JpegFast420ScaledParams> {
    let full = fast_subsampled_scaled_params(packet, scale)?;
    let chroma = P::scaled_chroma(
        packet.dimensions().0,
        (source_window.w, source_window.h),
        full.scale_shift,
    );
    Some(JpegFast420ScaledParams {
        scaled_width: source_window.w,
        scaled_height: source_window.h,
        chroma_width: chroma.width,
        chroma_height: chroma.height,
        origin_x: source_window.x,
        origin_y: source_window.y,
        ..full
    })
}

/// `roi` grown by the one pixel of neighbouring chroma the 2:1 smoothing
/// filters read on each side, so a window edge inside the image never stands
/// in for the image edge. 4:4:4 needs no context.
fn roi_with_chroma_context<P: FastSubsampledPacket>(
    dims: (u32, u32),
    roi: j2k_jpeg::Rect,
) -> j2k_jpeg::Rect {
    if !P::REGION_CHROMA_CONTEXT {
        return roi;
    }
    let x0 = roi.x.saturating_sub(1);
    let y0 = roi.y.saturating_sub(1);
    let x1 = roi.x.saturating_add(roi.w).saturating_add(1).min(dims.0);
    let y1 = roi.y.saturating_add(roi.h).saturating_add(1).min(dims.1);
    j2k_jpeg::Rect {
        x: x0,
        y: y0,
        w: x1.saturating_sub(x0),
        h: y1.saturating_sub(y0),
    }
}

pub(in crate::compute) fn fast_subsampled_full_mcu_window<P: FastSubsampledPacket>(
    dims: (u32, u32),
    roi: j2k_jpeg::Rect,
) -> j2k_jpeg::Rect {
    let roi = roi_with_chroma_context::<P>(dims, roi);
    let x0 = (roi.x / P::MCU_WIDTH) * P::MCU_WIDTH;
    let y0 = (roi.y / P::MCU_HEIGHT) * P::MCU_HEIGHT;
    // The ends are clamped to the image before they are rounded up to an MCU
    // boundary, so a rectangle outside the image cannot overflow them.
    let x_end = roi.x.saturating_add(roi.w).min(dims.0);
    let y_end = roi.y.saturating_add(roi.h).min(dims.1);
    let x1 = x_end.div_ceil(P::MCU_WIDTH) * P::MCU_WIDTH;
    let y1 = y_end.div_ceil(P::MCU_HEIGHT) * P::MCU_HEIGHT;
    j2k_jpeg::Rect {
        x: x0,
        y: y0,
        w: x1.min(dims.0).saturating_sub(x0),
        h: y1.min(dims.1).saturating_sub(y0),
    }
}

pub(in crate::compute) fn fast_subsampled_full_mcu_scaled_window<P: FastSubsampledPacket>(
    scaled_dims: (u32, u32),
    roi: j2k_jpeg::Rect,
    scale_shift: u32,
) -> j2k_jpeg::Rect {
    let roi = roi_with_chroma_context::<P>(scaled_dims, roi);
    let mcu_width = P::MCU_WIDTH >> scale_shift;
    let mcu_height = P::MCU_HEIGHT >> scale_shift;
    let x0 = (roi.x / mcu_width) * mcu_width;
    let y0 = (roi.y / mcu_height) * mcu_height;
    // Clamped before rounding up, as in `fast_subsampled_full_mcu_window`.
    let x_end = roi.x.saturating_add(roi.w).min(scaled_dims.0);
    let y_end = roi.y.saturating_add(roi.h).min(scaled_dims.1);
    let x1 = x_end.div_ceil(mcu_width) * mcu_width;
    let y1 = y_end.div_ceil(mcu_height) * mcu_height;
    j2k_jpeg::Rect {
        x: x0,
        y: y0,
        w: x1.min(scaled_dims.0).saturating_sub(x0),
        h: y1.min(scaled_dims.1).saturating_sub(y0),
    }
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn fast444_params(
    packet: &JpegFast444PacketV1,
) -> Result<JpegFast444Params, Error> {
    Ok(JpegFast444Params {
        width: packet.dimensions.0,
        height: packet.dimensions.1,
        mcus_per_row: packet.mcus_per_row,
        mcu_rows: packet.mcu_rows,
        restart_interval_mcus: packet.restart_interval_mcus,
        restart_offset_count: checked_entropy_segment_count(
            packet.restart_interval_mcus,
            packet.restart_offsets.len(),
            packet.entropy_checkpoints.len(),
        )?,
        restart_start_mcu: 0,
        entropy_len: checked_u32(packet.entropy_bytes.len(), "fast444 entropy payload")?,
        origin_x: 0,
        origin_y: 0,
    })
}

/// Whether `roi` has pixels and lies wholly inside `dims`.
///
/// The decode kernels write only the samples of a window that fall inside the
/// image and the pack kernels skip pixels outside the decoded window, so a
/// window that leaves `dims` would return unwritten plane or output bytes.
/// Every region parameter builder checks this before a kernel is planned.
fn window_is_inside(roi: j2k_jpeg::Rect, dims: (u32, u32)) -> bool {
    roi.w != 0 && roi.h != 0 && roi.is_within(dims)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn fast444_region_params(
    packet: &JpegFast444PacketV1,
    roi: j2k_jpeg::Rect,
) -> Result<JpegFast444Params, Error> {
    if !window_is_inside(roi, packet.dimensions) {
        return Err(j2k_jpeg::JpegError::RectOutOfBounds {
            rect: roi,
            width: packet.dimensions.0,
            height: packet.dimensions.1,
        }
        .into());
    }
    Ok(JpegFast444Params {
        width: roi.w,
        height: roi.h,
        origin_x: roi.x,
        origin_y: roi.y,
        ..fast444_params(packet)?
    })
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn fast444_scaled_params(
    packet: &JpegFast444PacketV1,
    scale: j2k_core::Downscale,
) -> Option<JpegFast444ScaledParams> {
    let scale_shift = match scale {
        j2k_core::Downscale::None => 0,
        j2k_core::Downscale::Half => 1,
        j2k_core::Downscale::Quarter => 2,
        j2k_core::Downscale::Eighth => 3,
        _ => return None,
    };
    let denom = 1u32 << scale_shift;
    Some(JpegFast444ScaledParams {
        scaled_width: packet.dimensions.0.div_ceil(denom),
        scaled_height: packet.dimensions.1.div_ceil(denom),
        mcus_per_row: packet.mcus_per_row,
        mcu_rows: packet.mcu_rows,
        restart_interval_mcus: packet.restart_interval_mcus,
        restart_offset_count: optional_entropy_segment_count(
            packet.restart_interval_mcus,
            packet.restart_offsets.len(),
            packet.entropy_checkpoints.len(),
        )?,
        restart_start_mcu: 0,
        entropy_len: checked_u32(packet.entropy_bytes.len(), "fast444 scaled entropy payload")
            .ok()?,
        scale_shift,
        origin_x: 0,
        origin_y: 0,
    })
}

/// Decode parameters for `roi`, a rectangle of the image scaled by `scale`.
/// `None` when the scale is unsupported or `roi` is empty or leaves the
/// scaled image.
#[cfg(target_os = "macos")]
pub(in crate::compute) fn fast444_scaled_region_params(
    packet: &JpegFast444PacketV1,
    scale: j2k_core::Downscale,
    roi: j2k_jpeg::Rect,
) -> Option<JpegFast444ScaledParams> {
    let full = fast444_scaled_params(packet, scale)?;
    if !window_is_inside(roi, (full.scaled_width, full.scaled_height)) {
        return None;
    }
    Some(JpegFast444ScaledParams {
        scaled_width: roi.w,
        scaled_height: roi.h,
        origin_x: roi.x,
        origin_y: roi.y,
        ..full
    })
}

#[cfg(target_os = "macos")]
/// Pack parameters for the `roi` of a decoded `dims` window whose chroma
/// planes have the geometry `chroma`.
///
/// The decoded window is clamped to the image, so a `roi` that leaves it is a
/// request for pixels outside the image and is rejected.
pub(in crate::compute) fn fast_subsampled_windowed_pack_params_for_dims<P: FastSubsampledPacket>(
    dims: (u32, u32),
    chroma: ScaledChroma,
    fmt: PixelFormat,
    roi: j2k_jpeg::Rect,
) -> Result<JpegFast420WindowedPackParams, Error> {
    if !window_is_inside(roi, dims) {
        return Err(Error::MetalKernel {
            message: format!(
                "JPEG Metal {} pack rectangle {roi:?} leaves its {}x{} decoded window",
                P::FAMILY_NAME,
                dims.0,
                dims.1
            ),
        });
    }
    let out_format = pixel_format_to_out_format(fmt).ok_or_else(|| Error::MetalKernel {
        message: format!(
            "unsupported JPEG Metal {} pixel format {fmt:?}",
            P::FAMILY_NAME
        ),
    })?;
    let out_stride = roi.w as usize * fmt.bytes_per_pixel();
    Ok(JpegFast420WindowedPackParams {
        src_width: dims.0,
        src_height: dims.1,
        chroma_width: chroma.width,
        chroma_height: chroma.height,
        src_x: roi.x,
        src_y: roi.y,
        width: roi.w,
        height: roi.h,
        out_stride: checked_u32(
            out_stride,
            &format!("{} windowed output stride", P::FAMILY_NAME),
        )?,
        alpha: u32::from(u8::MAX),
        out_format,
        chroma_mode: chroma.mode,
    })
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn restart_offsets_buffer(
    device: &Device,
    restart_offsets: &[u32],
) -> Result<Buffer, Error> {
    if restart_offsets.is_empty() {
        return Err(Error::MetalKernel {
            message: "JPEG Metal restart offsets must contain at least one entry".to_string(),
        });
    }
    let bytes = <u32 as GpuAbi>::slice_as_bytes(restart_offsets);
    new_shared_buffer_with_data(device, bytes)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn entropy_checkpoints_buffer(
    device: &Device,
    entropy_checkpoints: &[JpegEntropyCheckpointV1],
) -> Result<Buffer, Error> {
    if entropy_checkpoints.is_empty() {
        return Err(Error::MetalKernel {
            message: "JPEG Metal entropy checkpoints must contain at least one entry".to_string(),
        });
    }
    let checkpoint_bytes = core::mem::size_of::<JpegEntropyCheckpointHost>();
    let total_bytes = crate::batch_allocation::checked_count_product(
        entropy_checkpoints.len(),
        checkpoint_bytes,
        "JPEG Metal entropy checkpoint upload bytes",
    )?;
    let buffer = new_shared_buffer(device, total_bytes)?;
    for (index, checkpoint) in entropy_checkpoints.iter().copied().enumerate() {
        let checkpoint = JpegEntropyCheckpointHost::from(checkpoint);
        checked_copy_bytes_to_buffer_at(
            &buffer,
            index * checkpoint_bytes,
            JpegEntropyCheckpointHost::as_bytes(&checkpoint),
            "upload JPEG Metal entropy checkpoint",
        )?;
    }
    Ok(buffer)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn entropy_segment_count(
    restart_interval_mcus: u32,
    restart_offsets_len: usize,
    entropy_checkpoints_len: usize,
) -> u32 {
    let len = if restart_interval_mcus == 0 {
        entropy_checkpoints_len
    } else {
        restart_offsets_len
    };
    u32::try_from(len)
        .expect("JPEG Metal entropy segment count fits in u32")
        .max(1)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn optional_entropy_segment_count(
    restart_interval_mcus: u32,
    restart_offsets_len: usize,
    entropy_checkpoints_len: usize,
) -> Option<u32> {
    let len = if restart_interval_mcus == 0 {
        entropy_checkpoints_len
    } else {
        restart_offsets_len
    };
    u32::try_from(len).ok().map(|count| count.max(1))
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn checked_entropy_segment_count(
    restart_interval_mcus: u32,
    restart_offsets_len: usize,
    entropy_checkpoints_len: usize,
) -> Result<u32, Error> {
    optional_entropy_segment_count(
        restart_interval_mcus,
        restart_offsets_len,
        entropy_checkpoints_len,
    )
    .ok_or_else(|| Error::MetalKernel {
        message: "JPEG Metal entropy segment count does not fit in u32".to_string(),
    })
}

/// The restart intervals that cover `first_mcu..end_mcu`: the MCU the first
/// one starts at, their entropy offsets, and the entropy length that bounds
/// them.
///
/// The decode kernels end each interval at the next uploaded offset and the
/// last one at the entropy length in their parameters. The returned length is
/// therefore the start of the first interval left out, so the last selected
/// interval cannot read the bytes of the interval after it.
#[cfg(target_os = "macos")]
pub(in crate::compute) fn restart_work_for_mcu_range(
    restart_offsets: &[u32],
    restart_interval_mcus: u32,
    total_mcus: u32,
    first_mcu: u32,
    end_mcu: u32,
    entropy_len: u32,
) -> (u32, &[u32], u32) {
    if restart_interval_mcus == 0 || restart_offsets.len() <= 1 {
        return (0, restart_offsets, entropy_len);
    }

    let first_mcu = first_mcu.min(total_mcus);
    let end_mcu = end_mcu.min(total_mcus).max(first_mcu + 1);
    let restart_offset_count =
        u32::try_from(restart_offsets.len()).expect("JPEG Metal restart offsets fit in u32");
    let first_segment = (first_mcu / restart_interval_mcus).min(restart_offset_count - 1);
    let end_segment = end_mcu
        .div_ceil(restart_interval_mcus)
        .min(restart_offset_count)
        .max(first_segment + 1);
    let selected_entropy_len = restart_offsets
        .get(end_segment as usize)
        .map_or(entropy_len, |&next| next.min(entropy_len));
    (
        first_segment * restart_interval_mcus,
        &restart_offsets[first_segment as usize..end_segment as usize],
        selected_entropy_len,
    )
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn mcu_range_for_rect(
    rect: j2k_jpeg::Rect,
    mcus_per_row: u32,
    mcu_rows: u32,
    mcu_width: u32,
    mcu_height: u32,
) -> (u32, u32) {
    if rect.w == 0 || rect.h == 0 || mcus_per_row == 0 || mcu_rows == 0 {
        return (0, 0);
    }

    let max_col = mcus_per_row - 1;
    let max_row = mcu_rows - 1;
    let last_x = rect.x.saturating_add(rect.w).saturating_sub(1);
    let last_y = rect.y.saturating_add(rect.h).saturating_sub(1);
    let first_col = (rect.x / mcu_width).min(max_col);
    let last_col = (last_x / mcu_width).min(max_col);
    let first_row = (rect.y / mcu_height).min(max_row);
    let last_row = (last_y / mcu_height).min(max_row);
    let first_mcu = first_row * mcus_per_row + first_col;
    let end_mcu = last_row * mcus_per_row + last_col + 1;
    (first_mcu, end_mcu)
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn entropy_decode_thread_count(
    restart_interval_mcus: u32,
    restart_offsets_len: usize,
    entropy_checkpoints_len: usize,
) -> u32 {
    entropy_segment_count(
        restart_interval_mcus,
        restart_offsets_len,
        entropy_checkpoints_len,
    )
}

/// The restart intervals a region decode reads.
pub(in crate::compute) struct RegionRestarts<'a> {
    /// First MCU of the first interval.
    pub(in crate::compute) start_mcu: u32,
    /// Entropy segments to decode.
    pub(in crate::compute) count: u32,
    /// Byte offset of each interval in the entropy payload.
    pub(in crate::compute) offsets: &'a [u32],
    /// Where the last interval ends in the payload.
    pub(in crate::compute) entropy_len: u32,
}

/// Restrict entropy work to restart segments overlapping the requested MCU window.
pub(in crate::compute) fn region_restarts<P: FastSubsampledPacket>(
    packet: &P,
    roi: j2k_jpeg::Rect,
    mcu: (u32, u32),
) -> Result<RegionRestarts<'_>, Error> {
    let (first, end) =
        mcu_range_for_rect(roi, packet.mcus_per_row(), packet.mcu_rows(), mcu.0, mcu.1);
    let entropy_len = checked_u32(packet.entropy_bytes().len(), P::ENTROPY_PAYLOAD_CTX)?;
    let (start_mcu, offsets, entropy_len) = restart_work_for_mcu_range(
        packet.restart_offsets(),
        packet.restart_interval_mcus(),
        packet.mcus_per_row() * packet.mcu_rows(),
        first,
        end,
        entropy_len,
    );
    let count = checked_entropy_segment_count(
        packet.restart_interval_mcus(),
        offsets.len(),
        packet.entropy_checkpoints().len(),
    )?;
    Ok(RegionRestarts {
        start_mcu,
        count,
        offsets,
        entropy_len,
    })
}
