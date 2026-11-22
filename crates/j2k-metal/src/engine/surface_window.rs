// SPDX-License-Identifier: MIT OR Apache-2.0

//! Copying a decoded surface into a rectangle of a larger output buffer.

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;

use j2k_metal_support::dispatch_2d_pipeline;

use super::abi::J2kCopyRowsParams;
use super::{commit_and_wait_metal, new_command_buffer, new_compute_command_encoder, with_runtime};
use crate::metal_types::Buffer;
use crate::{Error, Surface};

/// Where the rows of a surface go in a larger output buffer.
pub(crate) struct SurfaceWindow<'a> {
    pub(crate) buffer: &'a Buffer,
    /// Byte offset of the rectangle's first sample.
    pub(crate) offset_bytes: usize,
    pub(crate) pitch_bytes: usize,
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

/// Copies every row of the completed Metal `surface` into `window` on the
/// current runtime's queue and waits for the copy.
pub(crate) fn copy_surface_into_window(
    surface: &Surface,
    window: &SurfaceWindow<'_>,
) -> Result<(), Error> {
    let Some((source, source_offset)) = surface.metal_buffer_trusted() else {
        return Err(Error::MetalStateInvariant {
            state: "J2K Metal surface window copy",
            reason: "the copied surface is not Metal-resident",
        });
    };
    let rows = surface.dimensions.1 as usize;
    let row_bytes = (surface.dimensions.0 as usize)
        .checked_mul(surface.fmt.bytes_per_pixel())
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K Metal surface window row size overflows usize".to_string(),
        })?;
    if rows == 0 || row_bytes == 0 {
        return Ok(());
    }
    let fits = |offset, pitch, len| {
        pitch >= row_bytes && rows_end(offset, pitch, rows, row_bytes).is_some_and(|end| end <= len)
    };
    if !fits(source_offset, surface.pitch_bytes, source.length())
        || !fits(
            window.offset_bytes,
            window.pitch_bytes,
            window.buffer.length(),
        )
    {
        return Err(Error::MetalStateInvariant {
            state: "J2K Metal surface window copy",
            reason: "the surface or its window lies outside its buffer",
        });
    }
    let params = J2kCopyRowsParams {
        row_bytes: copy_u32(row_bytes, "row size")?,
        rows: copy_u32(rows, "row count")?,
        src_offset: copy_u32(source_offset, "source offset")?,
        src_stride: copy_u32(surface.pitch_bytes, "source pitch")?,
        dst_offset: copy_u32(window.offset_bytes, "offset")?,
        dst_stride: copy_u32(window.pitch_bytes, "pitch")?,
    };
    with_runtime(|runtime| {
        let pipeline = &runtime.buffers()?.copy_rows;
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
