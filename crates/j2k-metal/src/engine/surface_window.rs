// SPDX-License-Identifier: MIT OR Apache-2.0

//! Copying a decoded surface, or rows of a buffer, into a rectangle of a
//! larger output buffer.

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;

use std::ops::Range;

use j2k_metal_support::dispatch_2d_pipeline;

use super::abi::J2kCopyRowsParams;
use super::{
    commit_and_wait_metal, new_command_buffer, new_compute_command_encoder, with_runtime,
    MetalRuntime,
};
use crate::metal_types::BufferRef;
use crate::{Error, Surface};

/// Where the rows of a surface go in a larger output buffer.
pub(crate) struct SurfaceWindow<'a> {
    pub(crate) buffer: &'a BufferRef,
    /// Byte offset of the rectangle's first sample.
    pub(crate) offset_bytes: usize,
    pub(crate) pitch_bytes: usize,
    /// Whether an RGB8 surface's pixels become opaque RGBA8 pixels.
    pub(crate) opaque_rgba8: bool,
}

fn copy_u32(value: usize, what: &'static str) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::MetalKernel {
        message: format!("J2K Metal surface window {what} exceeds u32"),
    })
}

/// The byte one past the last row of `rows` rows of `row_bytes` at `offset`
/// with `pitch`.
fn rows_end(offset: usize, pitch: usize, rows: usize, row_bytes: usize) -> Option<usize> {
    rows.checked_sub(1)?
        .checked_mul(pitch)?
        .checked_add(row_bytes)?
        .checked_add(offset)
}

/// Whether `rows` rows of `row_bytes` at `offset` with `pitch` lie inside a
/// buffer of `len` bytes, and every byte index the copy kernels compute for
/// them, in 32 bits, fits.
fn rows_fit(offset: usize, pitch: usize, rows: usize, row_bytes: usize, len: usize) -> bool {
    pitch >= row_bytes
        && rows_end(offset, pitch, rows, row_bytes)
            .is_some_and(|end| end <= len && end <= u32::MAX as usize + 1)
}

/// Rows of bytes copied from one place in a buffer to another.
pub(crate) struct BufferRowsCopy {
    pub(crate) src_offset: usize,
    pub(crate) src_pitch: usize,
    pub(crate) dst_offset: usize,
    pub(crate) dst_pitch: usize,
    pub(crate) row_bytes: usize,
    pub(crate) rows: usize,
}

/// Makes each of `copies` from `source` into `destination` in one command
/// buffer on `runtime`'s queue, and waits for it. The copies' destination
/// rows must not overlap.
pub(crate) fn copy_buffer_rows(
    runtime: &MetalRuntime,
    source: &BufferRef,
    destination: &BufferRef,
    copies: &[BufferRowsCopy],
) -> Result<(), Error> {
    let mut params = crate::batch_allocation::try_vec(copies.len(), "J2K Metal row copies")?;
    for copy in copies {
        if copy.rows == 0 || copy.row_bytes == 0 {
            continue;
        }
        if !rows_fit(
            copy.src_offset,
            copy.src_pitch,
            copy.rows,
            copy.row_bytes,
            source.length(),
        ) || !rows_fit(
            copy.dst_offset,
            copy.dst_pitch,
            copy.rows,
            copy.row_bytes,
            destination.length(),
        ) {
            return Err(Error::MetalStateInvariant {
                state: "J2K Metal buffer row copy",
                reason: "copied rows lie outside their buffer or 32-bit offsets",
            });
        }
        params.push(J2kCopyRowsParams {
            row_bytes: copy_u32(copy.row_bytes, "row size")?,
            rows: copy_u32(copy.rows, "row count")?,
            src_offset: copy_u32(copy.src_offset, "source offset")?,
            src_stride: copy_u32(copy.src_pitch, "source pitch")?,
            dst_offset: copy_u32(copy.dst_offset, "offset")?,
            dst_stride: copy_u32(copy.dst_pitch, "pitch")?,
        });
    }
    if params.is_empty() {
        return Ok(());
    }
    let pipeline = &runtime.buffers()?.copy_rows;
    let command_buffer = new_command_buffer(&runtime.queue)?;
    let encoder = new_compute_command_encoder(&command_buffer)?;
    encoder.setComputePipelineState(pipeline);
    encoder.set_buffer(0, Some(source), 0);
    encoder.set_buffer(1, Some(destination), 0);
    for params in &params {
        encoder.set_bytes::<J2kCopyRowsParams>(2, params);
        dispatch_2d_pipeline(&encoder, pipeline, (params.row_bytes, params.rows));
    }
    encoder.endEncoding();
    commit_and_wait_metal(&command_buffer)
}

/// Copies rows `rows` of the completed Metal `surface` into `window`, whose
/// first row receives the first of them, on the current runtime's queue,
/// and waits for the copy.
pub(crate) fn copy_surface_rows_into_window(
    surface: &Surface,
    rows: Range<u32>,
    window: &SurfaceWindow<'_>,
) -> Result<(), Error> {
    let Some((source, surface_offset)) = surface.metal_buffer_trusted() else {
        return Err(Error::MetalStateInvariant {
            state: "J2K Metal surface window copy",
            reason: "the copied surface is not in one Metal buffer",
        });
    };
    if rows.end > surface.dimensions.1 {
        return Err(Error::MetalStateInvariant {
            state: "J2K Metal surface window copy",
            reason: "the copied rows lie outside the surface",
        });
    }
    if window.opaque_rgba8 && surface.fmt != j2k_core::PixelFormat::Rgb8 {
        return Err(Error::MetalStateInvariant {
            state: "J2K Metal surface window copy",
            reason: "only an RGB8 surface widens to RGBA8",
        });
    }
    let row_bytes = (surface.dimensions.0 as usize)
        .checked_mul(surface.fmt.bytes_per_pixel())
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K Metal surface window row size overflows usize".to_string(),
        })?;
    // The window's rows: RGBA8 rows of the same pixels when they widen.
    let window_row_bytes = if window.opaque_rgba8 {
        row_bytes / 3 * 4
    } else {
        row_bytes
    };
    let row_count = rows.len();
    if row_count == 0 || row_bytes == 0 {
        return Ok(());
    }
    let source_offset = (rows.start as usize)
        .checked_mul(surface.pitch_bytes)
        .and_then(|offset| offset.checked_add(surface_offset))
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K Metal surface window source offset overflows usize".to_string(),
        })?;
    if !rows_fit(
        source_offset,
        surface.pitch_bytes,
        row_count,
        row_bytes,
        source.length(),
    ) || !rows_fit(
        window.offset_bytes,
        window.pitch_bytes,
        row_count,
        window_row_bytes,
        window.buffer.length(),
    ) {
        return Err(Error::MetalStateInvariant {
            state: "J2K Metal surface window copy",
            reason: "the surface or its window lies outside its buffer",
        });
    }
    let params = J2kCopyRowsParams {
        row_bytes: copy_u32(window_row_bytes, "row size")?,
        rows: copy_u32(row_count, "row count")?,
        src_offset: copy_u32(source_offset, "source offset")?,
        src_stride: copy_u32(surface.pitch_bytes, "source pitch")?,
        dst_offset: copy_u32(window.offset_bytes, "offset")?,
        dst_stride: copy_u32(window.pitch_bytes, "pitch")?,
    };
    with_runtime(|runtime| {
        let kernels = runtime.buffers()?;
        let pipeline = if window.opaque_rgba8 {
            &kernels.copy_rows_rgb8_to_rgba8
        } else {
            &kernels.copy_rows
        };
        let command_buffer = new_command_buffer(&runtime.queue)?;
        let encoder = new_compute_command_encoder(&command_buffer)?;
        encoder.setComputePipelineState(pipeline);
        encoder.set_buffer(0, Some(source), 0);
        encoder.set_buffer(1, Some(window.buffer), 0);
        encoder.set_bytes::<J2kCopyRowsParams>(2, &params);
        dispatch_2d_pipeline(&encoder, pipeline, (params.row_bytes, params.rows));
        encoder.endEncoding();
        commit_and_wait_metal(&command_buffer)
    })
}

#[cfg(test)]
mod tests {
    use super::rows_fit;

    /// The copy kernels index bytes in 32 bits, so rows that start below
    /// 4 GiB but end past it would wrap and overwrite the buffer's first
    /// rows. Such copies are rejected, as those starting past 4 GiB were.
    #[test]
    fn row_copies_stay_within_32_bit_byte_indices() {
        let end = u32::MAX as usize + 1;
        assert!(rows_fit(end - 200, 100, 2, 100, usize::MAX));
        assert!(!rows_fit(end - 199, 100, 2, 100, usize::MAX));
        assert!(!rows_fit(0, 100, 2, 100, 199), "past the buffer");
        assert!(!rows_fit(0, 99, 2, 100, usize::MAX), "pitch under a row");
    }
}
