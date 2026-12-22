// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::super::{
    batch, checked_u32, dispatch_windowed_rgba_texture_pack,
    fast_subsampled_region_scaled_batch_groups, fast_subsampled_region_scaled_batch_plan,
    validate_rgba_texture_batch_output, windowed_texture_pack_params, BatchedFastPacket, Error,
    FastRegionScaledMetal, FastSubsampledMetal, JpegFast420PacketV1, JpegFast422PacketV1,
    MetalRuntime, PixelFormat, PlaneMode,
};
use super::super::common::{
    encode_subsampled_region_texture_decode, first_region_scaled_op,
    subsampled_region_texture_batch_shape, subsampled_region_texture_packets,
};

#[cfg(target_os = "macos")]
fn try_decode_fast_subsampled_restart_region_scaled_rgba_batch_to_textures<
    P: FastSubsampledMetal,
>(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    family_packets: &[&P],
    output: &crate::MetalBatchTextureOutput,
) -> Result<Option<Vec<Result<crate::MetalTextureTile, Error>>>, Error> {
    if !family_packets
        .iter()
        .any(|packet| packet.restart_interval_mcus() != 0)
    {
        return Ok(None);
    }
    if family_packets
        .iter()
        .any(|packet| packet.entropy_bytes().is_empty() || packet.entropy_checkpoints().is_empty())
    {
        return Ok(None);
    }

    let mut first_plan = None;
    for (request, packet) in requests.iter().zip(family_packets.iter().copied()) {
        let batch::BatchOp::RegionScaled { roi, scale } = request.op else {
            return Ok(None);
        };
        let segment_count_u32 = checked_u32(
            packet.entropy_checkpoints().len(),
            &format!(
                "{} restart region scaled texture segment count",
                P::FAMILY_NAME
            ),
        )?;
        let Some(plan) = fast_subsampled_region_scaled_batch_plan(
            packet,
            roi,
            scale,
            1,
            segment_count_u32,
            PlaneMode::YCbCr,
        ) else {
            return Ok(None);
        };
        let out_tile_len = plan.out_dims.0 as usize
            * plan.out_dims.1 as usize
            * PixelFormat::Rgba8.bytes_per_pixel();
        validate_rgba_texture_batch_output(output, plan.out_dims, requests.len(), out_tile_len)?;
        first_plan.get_or_insert(plan);
    }

    let Some(plan) = first_plan else {
        return Ok(Some(Vec::new()));
    };
    super::decode_restart_textures(
        runtime,
        requests,
        family_packets.iter().map(|&packet| packet.to_batched()),
        output,
        plan.out_dims,
        P::FAMILY_NAME,
    )
}

#[cfg(target_os = "macos")]
fn try_decode_fast_subsampled_region_scaled_rgba_batch_to_textures<
    P: FastSubsampledMetal + FastRegionScaledMetal,
>(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    packets: &[BatchedFastPacket<'_>],
    output: &crate::MetalBatchTextureOutput,
) -> Result<Option<Vec<Result<crate::MetalTextureTile, Error>>>, Error> {
    let Some(family_packets) = subsampled_region_texture_packets::<P>(requests, packets)? else {
        return Ok(None);
    };

    let Some(first) = family_packets.first().copied() else {
        return Ok(None);
    };
    let Some((first_roi, first_scale)) = first_region_scaled_op(requests) else {
        return Ok(None);
    };
    if family_packets
        .iter()
        .any(|packet| packet.restart_interval_mcus() != 0)
    {
        return try_decode_fast_subsampled_restart_region_scaled_rgba_batch_to_textures(
            runtime,
            requests,
            &family_packets,
            output,
        );
    }
    if first.restart_interval_mcus() != 0 || first.entropy_checkpoints().is_empty() {
        return Ok(None);
    }

    let mut grouped_budget = crate::plan_owner_ledger::batch_execution_budget(
        "JPEG Metal grouped subsampled texture packet modes",
        requests,
    )?;
    let mut grouped_family_packets = grouped_budget.try_vec(
        family_packets.len(),
        "JPEG Metal grouped subsampled texture packet-mode pairs",
    )?;
    grouped_family_packets.extend(
        family_packets
            .iter()
            .copied()
            .map(|packet| (packet, PlaneMode::YCbCr)),
    );
    let Some(groups) =
        fast_subsampled_region_scaled_batch_groups(requests, &grouped_family_packets)?
    else {
        return Ok(None);
    };
    if groups.len() > 1 {
        return try_decode_grouped_fast_subsampled_region_scaled_rgba_batch_to_textures(
            runtime,
            requests,
            &family_packets,
            output,
            groups,
        );
    }

    let Some(shape) = subsampled_region_texture_batch_shape::<P>(
        requests,
        &family_packets,
        first,
        first_roi,
        first_scale,
    )?
    else {
        return Ok(None);
    };
    let out_tile_len = shape.plan.out_dims.0 as usize
        * shape.plan.out_dims.1 as usize
        * PixelFormat::Rgba8.bytes_per_pixel();
    super::dispatch_region_textures(
        runtime,
        requests,
        family_packets.iter().copied(),
        output,
        &super::TextureBatch {
            dimensions: shape.plan.out_dims,
            tile_count: shape.tile_count,
            tile_bytes: out_tile_len,
            segments: shape.segment_count,
            threads: shape.total_decode_threads,
            luma_len: shape.plan.y_len,
            chroma_len: shape.plan.chroma_len,
            status_budget: "JPEG Metal subsampled region texture statuses",
            status_allocation: "JPEG Metal subsampled region texture decode statuses",
        },
        |command, entropy, status, planes| {
            encode_subsampled_region_texture_decode::<P>(
                runtime, command, first, entropy, status, planes, shape,
            )?;

            dispatch_windowed_rgba_texture_pack(
                command,
                P::pack_windowed_rgba_texture_pipeline(runtime),
                planes.into(),
                output,
                windowed_texture_pack_params(shape.plan),
                shape.tile_count,
                shape.plan.out_dims,
            )
        },
    )
}

pub(in crate::compute) fn try_decode_fast420_region_scaled_rgba_batch_to_textures(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    packets: &[BatchedFastPacket<'_>],
    output: &crate::MetalBatchTextureOutput,
) -> Result<Option<Vec<Result<crate::MetalTextureTile, Error>>>, Error> {
    try_decode_fast_subsampled_region_scaled_rgba_batch_to_textures::<JpegFast420PacketV1>(
        runtime, requests, packets, output,
    )
}

#[cfg(target_os = "macos")]
fn try_decode_grouped_fast_subsampled_region_scaled_rgba_batch_to_textures<
    P: FastSubsampledMetal + FastRegionScaledMetal,
>(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    family_packets: &[&P],
    output: &crate::MetalBatchTextureOutput,
    groups: Vec<Vec<usize>>,
) -> Result<Option<Vec<Result<crate::MetalTextureTile, Error>>>, Error> {
    for (request, packet) in requests.iter().zip(family_packets.iter().copied()) {
        let batch::BatchOp::RegionScaled { roi, scale } = request.op else {
            return Ok(None);
        };
        let segment_count_u32 = checked_u32(
            packet.entropy_checkpoints().len(),
            &format!(
                "{} grouped region scaled texture batch segment count",
                P::FAMILY_NAME
            ),
        )?;
        let Some(plan) = fast_subsampled_region_scaled_batch_plan(
            packet,
            roi,
            scale,
            1,
            segment_count_u32,
            PlaneMode::YCbCr,
        ) else {
            return Ok(None);
        };
        let out_tile_len = plan.out_dims.0 as usize
            * plan.out_dims.1 as usize
            * PixelFormat::Rgba8.bytes_per_pixel();
        validate_rgba_texture_batch_output(output, plan.out_dims, requests.len(), out_tile_len)?;
    }

    super::decode_grouped_textures(
        runtime,
        requests,
        output,
        groups,
        P::FAMILY_NAME,
        |index| family_packets[index].to_batched(),
        try_decode_fast_subsampled_region_scaled_rgba_batch_to_textures::<P>,
    )
}

pub(in crate::compute) fn try_decode_fast422_region_scaled_rgba_batch_to_textures(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    packets: &[BatchedFastPacket<'_>],
    output: &crate::MetalBatchTextureOutput,
) -> Result<Option<Vec<Result<crate::MetalTextureTile, Error>>>, Error> {
    try_decode_fast_subsampled_region_scaled_rgba_batch_to_textures::<JpegFast422PacketV1>(
        runtime, requests, packets, output,
    )
}
