// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    downscale_profile_name, emit_jpeg_profile_fields, ColorSpace, DecodeIntegrity, DownscaleFactor,
    Duration, Info, JpegError, LosslessSample, MarkerKind, PreparedLosslessPlan, ProfileField,
    Rect, RestartIndex, RestartSegment, SofKind,
};
use crate::allocation::{checked_allocation_bytes, try_vec_with_capacity};
use crate::entropy::sequential::{scan_end_warnings, PreparedDecodePlan};
use crate::internal::checkpoint::expected_restart_markers;
use crate::parse::markers::{next_entropy_marker, EntropyMarker};

pub(crate) fn restart_index_allocation_bytes(
    info: &Info,
    restart_interval: Option<u16>,
) -> Result<usize, JpegError> {
    let Some(interval_mcus) = restart_interval
        .filter(|&interval| interval > 0)
        .map(u32::from)
    else {
        return Ok(0);
    };
    let capacity = restart_segment_capacity(info.mcu_geometry.count, interval_mcus)?;
    checked_allocation_bytes::<RestartSegment>(capacity)
}

pub(super) fn restart_index_for_stream(
    bytes: &[u8],
    scan_data_offset: Option<usize>,
    info: &Info,
    restart_interval: Option<u16>,
    integrity: DecodeIntegrity,
) -> Result<Option<RestartIndex>, JpegError> {
    let Some(interval_mcus) = restart_interval
        .filter(|&interval| interval > 0)
        .map(u32::from)
    else {
        return Ok(None);
    };
    let scan_data_offset = scan_data_offset.ok_or(JpegError::MissingMarker {
        marker: MarkerKind::Sos,
    })?;
    if !matches!(info.sof_kind, SofKind::Baseline8 | SofKind::Extended8) || info.scan_count != 1 {
        return Err(JpegError::NotImplemented { sof: info.sof_kind });
    }
    let total_mcus = info.mcu_geometry.count;
    let expected_restarts = expected_restart_markers(total_mcus, restart_interval);
    let segment_capacity = restart_segment_capacity(total_mcus, interval_mcus)?;
    let mut segments = try_vec_with_capacity(segment_capacity)?;
    segments.push(RestartSegment {
        start_mcu: 0,
        entropy_offset: scan_data_offset,
        marker_offset: None,
        marker: None,
    });

    let mut pos = scan_data_offset;
    for restart in 0..expected_restarts {
        // Each restart begins an interval within the scan, so this product fits in u32.
        let start_mcu = (restart + 1) * interval_mcus;
        let Some(EntropyMarker::Marker { code_pos, code, .. }) = next_entropy_marker(bytes, pos)
        else {
            return Err(JpegError::UnexpectedEoi {
                mcu_at: start_mcu,
                mcu_total: total_mcus,
            });
        };
        let expected = u8::try_from(restart % 8).unwrap_or_default();
        if code != 0xd0 + expected {
            return Err(JpegError::RestartMismatch {
                offset: code_pos - 1,
                expected,
                found: code,
            });
        }
        pos = code_pos + 1;
        segments.push(RestartSegment {
            start_mcu,
            entropy_offset: pos,
            marker_offset: Some(code_pos - 1),
            marker: Some(code),
        });
    }

    // The index cannot distinguish stray entropy bytes from the last
    // interval. Apply the decoder's policy from the first marker after it.
    match next_entropy_marker(bytes, pos) {
        Some(EntropyMarker::Marker { code: 0xd9, .. }) => {}
        marker => {
            let end = match marker {
                Some(
                    EntropyMarker::Marker { fill_start, .. }
                    | EntropyMarker::Unterminated { fill_start },
                ) => fill_start,
                None => bytes.len(),
            };
            integrity.validate(&scan_end_warnings(bytes, end)?)?;
        }
    }
    Ok(Some(RestartIndex {
        scan_data_offset,
        interval_mcus,
        segments,
    }))
}

fn restart_segment_capacity(total_mcus: u32, interval_mcus: u32) -> Result<usize, JpegError> {
    let expected_restarts = total_mcus.saturating_sub(1) / interval_mcus;
    let capacity = usize::try_from(expected_restarts)
        .ok()
        .and_then(|count| count.checked_add(1))
        .ok_or(JpegError::MemoryCapExceeded {
            requested: usize::MAX,
            cap: j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES,
        })?;
    checked_allocation_bytes::<RestartSegment>(capacity)?;
    Ok(capacity)
}

pub(super) fn emit_decode_scan_profile(
    scan_path: &str,
    dimensions: (u32, u32),
    decoded: Rect,
    downscale: DownscaleFactor,
    elapsed: Duration,
) {
    emit_jpeg_profile_fields("jpeg_lossless_scan_fields", "decode_scan", "cpu", || {
        Ok([
            ProfileField::label("scan_path", scan_path)?,
            ProfileField::label("downscale", downscale_profile_name(downscale))?,
            ProfileField::metric_with_summary("source_width", dimensions.0, false)?,
            ProfileField::metric_with_summary("source_height", dimensions.1, false)?,
            ProfileField::metric_with_summary("decoded_x", decoded.x, false)?,
            ProfileField::metric_with_summary("decoded_y", decoded.y, false)?,
            ProfileField::metric_with_summary("decoded_w", decoded.w, false)?,
            ProfileField::metric_with_summary("decoded_h", decoded.h, false)?,
            ProfileField::metric("scan_us", elapsed.as_micros())?,
        ])
    });
}

/// Scan-component index feeding each of the three output channels.
pub(super) fn lossless_output_order(
    decode_plan: &PreparedDecodePlan,
) -> Result<[usize; 3], JpegError> {
    let unsupported = || JpegError::UnsupportedComponentCount {
        count: u8::try_from(decode_plan.components.len()).unwrap_or(u8::MAX),
    };
    if decode_plan.components.len() != 3 {
        return Err(unsupported());
    }
    let mut order = [usize::MAX; 3];
    for (index, component) in decode_plan.components.iter().enumerate() {
        let slot = order
            .get_mut(component.output_index)
            .ok_or_else(unsupported)?;
        if *slot != usize::MAX {
            return Err(unsupported());
        }
        *slot = index;
    }
    Ok(order)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "component counts are validated against the JPEG maximum before error reporting"
)]
pub(super) fn validate_lossless_color_plan<P: LosslessSample>(
    plan: &PreparedLosslessPlan,
    decode_plan: &PreparedDecodePlan,
    info: &Info,
    color_space: ColorSpace,
) -> Result<(), JpegError> {
    if !P::holds_precision(plan.bit_depth) {
        return Err(JpegError::UnsupportedBitDepth {
            depth: plan.bit_depth,
        });
    }
    if info.color_space != color_space {
        return Err(JpegError::NotImplemented { sof: info.sof_kind });
    }
    if decode_plan.components.len() != 3 {
        return Err(JpegError::UnsupportedComponentCount {
            count: decode_plan.components.len() as u8,
        });
    }
    if !(1..=7).contains(&plan.predictor) {
        return Err(JpegError::UnsupportedPredictor {
            predictor: plan.predictor,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
