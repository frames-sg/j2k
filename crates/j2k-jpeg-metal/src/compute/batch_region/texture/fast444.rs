// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::metal_types::prelude::*;

use super::super::super::{
    batch, bind_fast_decode_entropy_inputs, checked_u32, dispatch_1d_pipeline,
    dispatch_rgba_texture_pack, fast444_packets_share_region_scaled_batch_shape,
    fast444_region_scaled_batch_groups, fast444_scaled_region_params, fast_packet_huffman_tables,
    new_compute_command_encoder, plane_mode_to_u32, validate_rgba_texture_batch_output,
    BatchEntropyBuffers, BatchedFastPacket, Buffer, CommandBufferRef, Error,
    FastDecodeEntropyInputs, JpegFast444PacketV1, JpegFastRegionScaledBatchParams,
    JpegTexturePackBatchParams, MetalRuntime, PixelFormat, PlaneMode, Rect,
};
use super::super::common::{fast444_region_packets, first_region_scaled_op};
use super::super::rgb::fast444_region_scaled_rgb_output_shape;

#[cfg(target_os = "macos")]
fn try_decode_fast444_restart_region_scaled_rgba_batch_to_textures(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    fast444_packets: &[(&JpegFast444PacketV1, PlaneMode)],
    output: &crate::MetalBatchTextureOutput,
) -> Result<Option<Vec<Result<crate::MetalTextureTile, Error>>>, Error> {
    if !fast444_packets
        .iter()
        .any(|(packet, _)| packet.restart_interval_mcus != 0)
    {
        return Ok(None);
    }
    if fast444_packets
        .iter()
        .any(|(packet, _)| packet.entropy_bytes.is_empty() || packet.entropy_checkpoints.is_empty())
    {
        return Ok(None);
    }

    let mut first_shape = None;
    for (request, (packet, _)) in requests.iter().zip(fast444_packets.iter().copied()) {
        let batch::BatchOp::RegionScaled { roi, scale } = request.op else {
            return Ok(None);
        };
        let Some((out_dims, _, _)) = fast444_region_scaled_rgb_output_shape(packet, roi, scale)
        else {
            return Ok(None);
        };
        let out_tile_len =
            out_dims.0 as usize * out_dims.1 as usize * PixelFormat::Rgba8.bytes_per_pixel();
        validate_rgba_texture_batch_output(output, out_dims, requests.len(), out_tile_len)?;
        first_shape.get_or_insert(out_dims);
    }

    let Some(out_dims) = first_shape else {
        return Ok(Some(Vec::new()));
    };
    super::decode_restart_textures(
        runtime,
        requests,
        fast444_packets
            .iter()
            .map(|&(packet, mode)| BatchedFastPacket::Fast444(packet, mode)),
        output,
        out_dims,
        "fast444",
    )
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
struct Fast444RegionTextureShape {
    tile_count: usize,
    segment_count: usize,
    total_decode_threads: u32,
    out_dims: (u32, u32),
    out_tile_len: usize,
    plane_len: usize,
    decode_params: JpegFastRegionScaledBatchParams,
    pack_params: JpegTexturePackBatchParams,
}

#[cfg(target_os = "macos")]
fn fast444_region_texture_shape(
    requests: &[batch::QueuedRequest],
    fast444_packets: &[(&JpegFast444PacketV1, PlaneMode)],
    first: &JpegFast444PacketV1,
    first_mode: PlaneMode,
    first_roi: Rect,
    first_scale: j2k_core::Downscale,
) -> Result<Option<Fast444RegionTextureShape>, Error> {
    let first_scaled = first_roi.scaled_covering(first_scale);
    let first_scaled_roi = j2k_jpeg::Rect {
        x: first_scaled.x,
        y: first_scaled.y,
        w: first_scaled.w,
        h: first_scaled.h,
    };
    let Some(first_decode_params) =
        fast444_scaled_region_params(first, first_scale, first_scaled_roi)
    else {
        return Ok(None);
    };
    let segment_count = first.entropy_checkpoints.len();
    let tile_count = fast444_packets.len();
    let tile_count_u32 = checked_u32(tile_count, "region scaled texture batch tile count")?;
    let segment_count_u32 =
        checked_u32(segment_count, "region scaled texture batch segment count")?;
    let total_decode_threads = checked_u32(
        tile_count
            .checked_mul(segment_count)
            .ok_or_else(|| Error::MetalKernel {
                message: "JPEG Metal region scaled texture batch decode thread count overflowed"
                    .to_string(),
            })?,
        "region scaled texture batch decode thread count",
    )?;

    for (request, (packet, mode)) in requests.iter().zip(fast444_packets.iter().copied()) {
        let batch::BatchOp::RegionScaled { roi, scale } = request.op else {
            return Ok(None);
        };
        if scale != first_scale
            || mode != first_mode
            || !fast444_packets_share_region_scaled_batch_shape(first, packet, segment_count)
        {
            return Ok(None);
        }
        let scaled = roi.scaled_covering(scale);
        let scaled_roi = j2k_jpeg::Rect {
            x: scaled.x,
            y: scaled.y,
            w: scaled.w,
            h: scaled.h,
        };
        if fast444_scaled_region_params(packet, scale, scaled_roi) != Some(first_decode_params) {
            return Ok(None);
        }
    }

    let out_dims = (
        first_decode_params.scaled_width,
        first_decode_params.scaled_height,
    );
    let out_tile_len =
        out_dims.0 as usize * out_dims.1 as usize * PixelFormat::Rgba8.bytes_per_pixel();
    Ok(Some(Fast444RegionTextureShape {
        tile_count,
        segment_count,
        total_decode_threads,
        out_dims,
        out_tile_len,
        plane_len: first_decode_params.scaled_width as usize
            * first_decode_params.scaled_height as usize,
        decode_params: JpegFastRegionScaledBatchParams {
            scaled_width: first_decode_params.scaled_width,
            scaled_height: first_decode_params.scaled_height,
            chroma_width: first_decode_params.scaled_width,
            chroma_height: first_decode_params.scaled_height,
            mcus_per_row: first_decode_params.mcus_per_row,
            mcu_rows: first_decode_params.mcu_rows,
            segment_count: segment_count_u32,
            tile_count: tile_count_u32,
            scale_shift: first_decode_params.scale_shift,
            origin_x: first_decode_params.origin_x,
            origin_y: first_decode_params.origin_y,
        },
        pack_params: JpegTexturePackBatchParams {
            width: out_dims.0,
            height: out_dims.1,
            chroma_width: out_dims.0,
            chroma_height: out_dims.1,
            tile_index: 0,
            alpha: u32::from(u8::MAX),
            mode: plane_mode_to_u32(first_mode),
        },
    }))
}

#[cfg(target_os = "macos")]
fn encode_fast444_region_texture_decode(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    first: &JpegFast444PacketV1,
    entropy_buffers: &BatchEntropyBuffers,
    status_buffer: &Buffer,
    planes: [&Buffer; 3],
    shape: Fast444RegionTextureShape,
) -> Result<(), Error> {
    let (dc_tables, ac_tables) = fast_packet_huffman_tables(first);
    let decoder_encoder = new_compute_command_encoder(command_buffer)?;
    decoder_encoder.setComputePipelineState(&runtime.pipelines.fast444_scaled_region_batch_decode);
    bind_fast_decode_entropy_inputs::<JpegFastRegionScaledBatchParams>(
        &decoder_encoder,
        &FastDecodeEntropyInputs {
            entropy_buffer: &entropy_buffers.payload,
            planes,
            params: &shape.decode_params,
            quants: [&first.y_quant, &first.cb_quant, &first.cr_quant],
            dc_tables: &dc_tables,
            ac_tables: &ac_tables,
            slot14_buffer: &entropy_buffers.offsets,
            slot15_buffer: &entropy_buffers.lens,
            slot16_buffer: status_buffer,
        },
    );
    decoder_encoder.bind_buffer(17, Some(&entropy_buffers.checkpoints), 0);
    dispatch_1d_pipeline(
        &decoder_encoder,
        &runtime.pipelines.fast444_scaled_region_batch_decode,
        shape.total_decode_threads,
    );
    decoder_encoder.endEncoding();
    Ok(())
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast444_region_scaled_rgba_batch_to_textures(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    packets: &[BatchedFastPacket<'_>],
    output: &crate::MetalBatchTextureOutput,
) -> Result<Option<Vec<Result<crate::MetalTextureTile, Error>>>, Error> {
    let Some(fast444_packets) = fast444_region_packets(requests, packets)? else {
        return Ok(None);
    };

    let Some((first, first_mode)) = fast444_packets.first().copied() else {
        return Ok(None);
    };
    let Some((first_roi, first_scale)) = first_region_scaled_op(requests) else {
        return Ok(None);
    };
    if fast444_packets
        .iter()
        .any(|(packet, _)| packet.restart_interval_mcus != 0)
    {
        return try_decode_fast444_restart_region_scaled_rgba_batch_to_textures(
            runtime,
            requests,
            &fast444_packets,
            output,
        );
    }
    if first.restart_interval_mcus != 0 || first.entropy_checkpoints.is_empty() {
        return Ok(None);
    }

    let Some(groups) = fast444_region_scaled_batch_groups(requests, &fast444_packets)? else {
        return Ok(None);
    };
    if groups.len() > 1 {
        return try_decode_grouped_fast444_region_scaled_rgba_batch_to_textures(
            runtime,
            requests,
            &fast444_packets,
            output,
            groups,
        );
    }

    let Some(shape) = fast444_region_texture_shape(
        requests,
        &fast444_packets,
        first,
        first_mode,
        first_roi,
        first_scale,
    )?
    else {
        return Ok(None);
    };
    super::dispatch_region_textures(
        runtime,
        requests,
        fast444_packets.iter().map(|&(p, _)| p),
        output,
        &super::TextureBatch {
            dimensions: shape.out_dims,
            tile_count: shape.tile_count,
            tile_bytes: shape.out_tile_len,
            segments: shape.segment_count,
            threads: shape.total_decode_threads,
            luma_len: shape.plane_len,
            chroma_len: shape.plane_len,
            status_budget: "JPEG Metal fast444 region texture statuses",
            status_allocation: "JPEG Metal fast444 region texture decode statuses",
        },
        |command, entropy, status, planes| {
            encode_fast444_region_texture_decode(
                runtime, command, first, entropy, status, planes, shape,
            )?;
            dispatch_rgba_texture_pack(
                command,
                &runtime.pipelines.pack_444_rgba_texture,
                planes.into(),
                output,
                shape.pack_params,
                shape.tile_count,
                shape.out_dims,
            )
        },
    )
}

#[cfg(target_os = "macos")]
fn try_decode_grouped_fast444_region_scaled_rgba_batch_to_textures(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    fast444_packets: &[(&JpegFast444PacketV1, PlaneMode)],
    output: &crate::MetalBatchTextureOutput,
    groups: Vec<Vec<usize>>,
) -> Result<Option<Vec<Result<crate::MetalTextureTile, Error>>>, Error> {
    for (request, (packet, _)) in requests.iter().zip(fast444_packets.iter().copied()) {
        let batch::BatchOp::RegionScaled { roi, scale } = request.op else {
            return Ok(None);
        };
        let scaled = roi.scaled_covering(scale);
        let scaled_roi = j2k_jpeg::Rect {
            x: scaled.x,
            y: scaled.y,
            w: scaled.w,
            h: scaled.h,
        };
        let Some(params) = fast444_scaled_region_params(packet, scale, scaled_roi) else {
            return Ok(None);
        };
        let out_dims = (params.scaled_width, params.scaled_height);
        let out_tile_len =
            out_dims.0 as usize * out_dims.1 as usize * PixelFormat::Rgba8.bytes_per_pixel();
        validate_rgba_texture_batch_output(output, out_dims, requests.len(), out_tile_len)?;
    }

    super::decode_grouped_textures(
        runtime,
        requests,
        output,
        groups,
        "fast444",
        |index| {
            let (packet, mode) = fast444_packets[index];
            BatchedFastPacket::Fast444(packet, mode)
        },
        try_decode_fast444_region_scaled_rgba_batch_to_textures,
    )
}
