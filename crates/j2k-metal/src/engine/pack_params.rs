// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::Error;

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(super) struct J2kScalarPackParams {
    pub(super) max_value: f32,
    pub(super) u8_scale: f32,
    pub(super) u16_scale: f32,
}

#[cfg(target_os = "macos")]
pub(super) fn j2k_scalar_pack_params(bit_depth: u32) -> J2kScalarPackParams {
    let clamped = bit_depth.min(16);
    let max_value_u16 = u16::try_from(((1u32 << clamped) - 1).max(1)).unwrap_or(u16::MAX);
    let max_value = f32::from(max_value_u16);
    let u8_scale = 255.0 / max_value;
    let u16_scale = if bit_depth <= 8 {
        65_535.0 / max_value
    } else {
        1.0
    };
    J2kScalarPackParams {
        max_value,
        u8_scale,
        u16_scale,
    }
}

#[cfg(target_os = "macos")]
pub(super) fn j2k_u32_param(value: usize, message: &'static str) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::MetalKernel {
        message: message.to_string(),
    })
}

/// The pitch of a caller-owned source as the 32-bit row stride its kernels
/// index with.
///
/// The kernels read byte `row * stride + column bytes` in 32-bit arithmetic,
/// so the pitch fitting `u32` is not enough: a caller allocation of 4 GiB or
/// more can pad its rows until a later row's offset wraps and the kernel reads
/// another row. `rows` and `row_bytes` describe the rows the kernels read.
#[cfg(target_os = "macos")]
pub(super) fn j2k_u32_source_row_stride(
    pitch_bytes: usize,
    rows: u32,
    row_bytes: usize,
) -> Result<u32, Error> {
    let layout_error = |reason: &'static str| {
        crate::error::metal_kernel_support_error(
            "J2K Metal source layout exceeds 32-bit kernel indexing",
            j2k_metal_support::MetalSupportError::MetalImageLayout { reason },
        )
    };
    let stride = u32::try_from(pitch_bytes)
        .map_err(|_| layout_error("source row pitch exceeds 32-bit kernel byte indexing"))?;
    let last_row = u64::from(rows.saturating_sub(1)) * u64::from(stride);
    let span = u64::try_from(row_bytes)
        .ok()
        .and_then(|row_bytes| last_row.checked_add(row_bytes));
    match span {
        Some(span) if span <= 1 << 32 => Ok(stride),
        _ => Err(layout_error(
            "source rows span more bytes than 32-bit kernel indexing reaches",
        )),
    }
}

#[cfg(all(test, target_os = "macos"))]
mod source_stride_tests {
    use j2k_metal_support::MetalSupportError;

    use super::{j2k_u32_source_row_stride, Error};

    fn is_layout_error(result: &Result<u32, Error>) -> bool {
        matches!(
            result,
            Err(Error::MetalSupport {
                source: MetalSupportError::MetalImageLayout { .. },
                ..
            })
        )
    }

    /// Stride values alone decide these: no source allocation backs them.
    #[test]
    fn source_row_stride_rejects_rows_that_wrap_32_bit_byte_indices() {
        assert_eq!(j2k_u32_source_row_stride(48, 16, 48).ok(), Some(48));
        // Three rows whose pitch fits `u32` while the last row starts past it.
        assert!(is_layout_error(&j2k_u32_source_row_stride(
            (1 << 31) + 64,
            3,
            48
        )));
        // The last byte read is exactly `u32::MAX`, then one byte over.
        assert_eq!(
            j2k_u32_source_row_stride((1 << 31) - 24, 3, 48).ok(),
            Some((1 << 31) - 24)
        );
        assert!(is_layout_error(&j2k_u32_source_row_stride(
            (1 << 31) - 23,
            3,
            48
        )));
        // One row never multiplies the pitch, which must still fit `u32`.
        assert_eq!(
            j2k_u32_source_row_stride(u32::MAX as usize, 1, 48).ok(),
            Some(u32::MAX)
        );
        assert!(is_layout_error(&j2k_u32_source_row_stride(1 << 32, 1, 48)));
    }
}

#[cfg(target_os = "macos")]
pub(super) fn j2k_pack_scale_arrays(bit_depths: [u32; 4]) -> ([f32; 4], [f32; 4], [f32; 4]) {
    let mut max_values = [1.0f32; 4];
    let mut u8_scales = [255.0f32; 4];
    let mut u16_scales = [65_535.0f32; 4];
    for (index, bit_depth) in bit_depths.into_iter().enumerate() {
        let params = j2k_scalar_pack_params(bit_depth);
        max_values[index] = params.max_value;
        u8_scales[index] = params.u8_scale;
        u16_scales[index] = params.u16_scale;
    }
    (max_values, u8_scales, u16_scales)
}
