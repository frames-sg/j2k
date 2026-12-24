// SPDX-License-Identifier: MIT OR Apache-2.0

use objc2::Message;
use objc2_metal::{MTLBlitCommandEncoder, MTLBuffer, MTLCommandEncoder};

use super::super::{
    commit_and_wait_jpeg, new_blit_command_encoder, new_command_buffer, Buffer, BufferError, Error,
    MetalRuntime, PixelFormat, Surface,
};

#[cfg(target_os = "macos")]
pub(in crate::compute) fn batch_output_buffer_or_new(
    runtime: &MetalRuntime,
    output: Option<&crate::MetalBatchOutputBuffer>,
    dimensions: (u32, u32),
    tile_count: usize,
    out_stride: usize,
    out_tile_len: usize,
) -> Result<Buffer, Error> {
    let Some(output) = output else {
        let byte_len = out_tile_len
            .checked_mul(tile_count)
            .ok_or(BufferError::SizeOverflow {
                what: "JPEG Metal batch output bytes",
            })?;
        return runtime.surface_output_buffer(byte_len);
    };

    if output.dimensions() != dimensions
        || output.pixel_format() != PixelFormat::Rgb8
        || output.pitch_bytes() != out_stride
        || output.tile_stride_bytes() < out_tile_len
    {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::unsupported_format(
                "JPEG Metal batch output buffer shape does not match requested RGB8 tiles",
            ),
        ));
    }
    if output.tile_capacity() < tile_count {
        return Err(BufferError::OutputTooSmall {
            required: output.tile_stride_bytes().checked_mul(tile_count).ok_or(
                BufferError::SizeOverflow {
                    what: "JPEG Metal batch output bytes",
                },
            )?,
            have: output.byte_len(),
        }
        .into());
    }

    Ok(output.clone_buffer())
}

#[cfg(target_os = "macos")]
pub(in crate::compute) type GroupedSurfaceResult = (usize, Result<Surface, Error>);

/// The byte offset of output slot `index`, once the whole `out_tile_len` tile
/// is known to lie inside the `output_len` bytes of the destination buffer.
///
/// A blit has no bounds trap, so every destination range is checked here
/// before the encoder that copies it exists.
#[cfg(target_os = "macos")]
fn checked_output_slot_offset(
    index: usize,
    tile_stride_bytes: usize,
    out_tile_len: usize,
    output_len: usize,
) -> Result<usize, Error> {
    let offset = index.checked_mul(tile_stride_bytes);
    let end = offset.and_then(|offset| offset.checked_add(out_tile_len));
    let (Some(offset), Some(end)) = (offset, end) else {
        return Err(BufferError::SizeOverflow {
            what: "JPEG Metal grouped output slot bytes",
        }
        .into());
    };
    if end > output_len {
        return Err(BufferError::OutputTooSmall {
            required: end,
            have: output_len,
        }
        .into());
    }
    Ok(offset)
}

/// Copies each decoded tile into its slot of `output`.
///
/// Every source and destination range is validated against its allocation
/// first. One range outside its buffer fails the whole call before any copy
/// is encoded, so no tile is written and no surface is returned.
#[cfg(target_os = "macos")]
pub(in crate::compute) fn copy_grouped_surfaces_to_output(
    runtime: &MetalRuntime,
    output: &crate::MetalBatchOutputBuffer,
    dimensions: (u32, u32),
    out_tile_len: usize,
    group_indices: &[usize],
    group_results: Vec<Result<Surface, Error>>,
    external_live_bytes: usize,
) -> Result<Vec<GroupedSurfaceResult>, Error> {
    if group_results.len() != group_indices.len() {
        return Err(Error::MetalKernel {
            message: "JPEG Metal grouped buffer result count mismatch".to_string(),
        });
    }

    let output_buffer = output.clone_buffer();
    let output_len = output_buffer.length();
    let tile_stride_bytes = output.tile_stride_bytes();
    if out_tile_len > tile_stride_bytes {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::unsupported_format(
                "JPEG Metal batch output buffer shape does not match requested RGB8 tiles",
            ),
        ));
    }
    let mut budget = crate::batch_allocation::BatchMetadataBudget::with_external_live(
        "JPEG Metal grouped surface output copy",
        external_live_bytes,
    );
    budget.preflight(&[
        crate::batch_allocation::BatchMetadataRequest::of::<(Buffer, usize, usize)>(
            group_indices.len(),
        ),
        crate::batch_allocation::BatchMetadataRequest::of::<GroupedSurfaceResult>(
            group_indices.len(),
        ),
    ])?;
    let mut copies = budget.try_vec(
        group_indices.len(),
        "JPEG Metal grouped surface copy records",
    )?;
    let mut mapped_results =
        budget.try_vec(group_indices.len(), "JPEG Metal grouped surface results")?;
    for (original_index, result) in group_indices.iter().copied().zip(group_results) {
        match result {
            Ok(surface) => {
                let (source, source_offset) =
                    surface
                        .metal_buffer_trusted()
                        .ok_or_else(|| Error::MetalKernel {
                            message: "JPEG Metal grouped buffer source was not Metal-backed"
                                .to_string(),
                        })?;
                if source_offset
                    .checked_add(out_tile_len)
                    .is_none_or(|end| end > source.length())
                {
                    return Err(Error::MetalKernel {
                        message: "JPEG Metal grouped buffer source tile exceeds its allocation"
                            .to_string(),
                    });
                }
                let destination_offset = checked_output_slot_offset(
                    original_index,
                    tile_stride_bytes,
                    out_tile_len,
                    output_len,
                )?;
                copies.push((source.retain(), source_offset, destination_offset));
                mapped_results.push((
                    original_index,
                    Ok(Surface::from_batch_output_buffer_offset(
                        output,
                        dimensions,
                        PixelFormat::Rgb8,
                        destination_offset,
                    )),
                ));
            }
            Err(error) => mapped_results.push((original_index, Err(error))),
        }
    }

    if !copies.is_empty() {
        let command_buffer = new_command_buffer(&runtime.queue)?;
        let blit = new_blit_command_encoder(&command_buffer)?;
        for (source, source_offset, destination_offset) in copies {
            // SAFETY: The loop above checked `source_offset + out_tile_len`
            // against the source length and `destination_offset +
            // out_tile_len` against the output length before this encoder was
            // created. Both buffers remain owned through completion.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &source,
                    source_offset,
                    &output_buffer,
                    destination_offset,
                    out_tile_len,
                );
            }
        }
        blit.endEncoding();
        commit_and_wait_jpeg(&command_buffer)?;
    }

    Ok(mapped_results)
}
