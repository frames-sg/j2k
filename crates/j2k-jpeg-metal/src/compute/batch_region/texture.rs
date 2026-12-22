// SPDX-License-Identifier: MIT OR Apache-2.0

mod fast444;
mod subsampled;

pub(in crate::compute) use fast444::try_decode_fast444_region_scaled_rgba_batch_to_textures;
pub(in crate::compute) use subsampled::{
    try_decode_fast420_region_scaled_rgba_batch_to_textures,
    try_decode_fast422_region_scaled_rgba_batch_to_textures,
};

use crate::compute::{
    batch_entropy_buffers, commit_and_wait_jpeg, copy_rgb8_surfaces_to_rgba_textures,
    new_command_buffer, texture_batch_error_results, texture_batch_success_results,
    validate_rgba_texture_batch_output, BatchEntropyBufferKeys, BatchEntropyBufferPlan,
    BatchEntropyBuffers, FastSubsampledMetal, JpegDecodeStatus, MetalRuntime,
};
use crate::metal_types::{Buffer, CommandBufferRef};
use crate::{batch, Error, MetalBatchTextureOutput, MetalTextureTile};

struct TextureBatch {
    dimensions: (u32, u32),
    tile_count: usize,
    tile_bytes: usize,
    segments: usize,
    threads: u32,
    luma_len: usize,
    chroma_len: usize,
    status_budget: &'static str,
    status_allocation: &'static str,
}

fn dispatch_region_textures<'a, P: FastSubsampledMetal + 'a>(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    packets: impl Iterator<Item = &'a P> + Clone,
    output: &MetalBatchTextureOutput,
    batch: &TextureBatch,
    encode: impl FnOnce(
        &CommandBufferRef,
        &BatchEntropyBuffers,
        &Buffer,
        [&Buffer; 3],
    ) -> Result<(), Error>,
) -> Result<Option<Vec<Result<MetalTextureTile, Error>>>, Error> {
    validate_rgba_texture_batch_output(
        output,
        batch.dimensions,
        batch.tile_count,
        batch.tile_bytes,
    )?;
    let mut scratch = runtime.batch_scratch()?;
    let keys = &P::REGION_SCALED_TEXTURE_KEYS;
    let Some(entropy) = batch_entropy_buffers(
        runtime,
        requests,
        &mut scratch,
        BatchEntropyBufferPlan {
            keys: BatchEntropyBufferKeys {
                payload: keys.entropy,
                offsets: keys.entropy_offsets,
                lens: keys.entropy_lens,
                checkpoints: keys.entropy_checkpoints,
            },
            tile_count: batch.tile_count,
            segment_count: batch.segments,
        },
        packets.clone().map(P::entropy_bytes),
        packets.map(P::entropy_checkpoints),
    )?
    else {
        return Ok(None);
    };
    let planes = super::common::region_plane_buffers(
        &mut scratch,
        &runtime.device,
        keys,
        batch.luma_len,
        batch.chroma_len,
        batch.tile_count,
    )?;
    let mut budget =
        crate::plan_owner_ledger::batch_execution_budget(batch.status_budget, requests)?;
    let statuses = budget.try_filled(
        batch.threads as usize,
        JpegDecodeStatus::default(),
        batch.status_allocation,
    )?;
    let status = scratch.shared_buffer_with_slice(&runtime.device, keys.status, &statuses)?;
    let command = new_command_buffer(&runtime.queue)?;
    encode(
        &command,
        &entropy,
        &status,
        [&planes.0, &planes.1, &planes.2],
    )?;
    commit_and_wait_jpeg(&command)?;
    // Keep the scratch lease until all per-tile statuses have been read.
    if let Some(results) = texture_batch_error_results(requests, &status, batch.threads)? {
        return Ok(Some(results));
    }
    Ok(Some(texture_batch_success_results(
        requests,
        output,
        batch.dimensions,
        requests.len(),
    )?))
}

use super::common::decode_region_scaled_packet_surface;

// The scratch allocation phase distinguishes 4:4:4 from the two subsampled formats.
macro_rules! texture_phase {
    ($family:expr, $prefix:literal, $suffix:literal) => {
        if $family == "fast444" {
            concat!($prefix, "fast444", $suffix)
        } else {
            concat!($prefix, "subsampled", $suffix)
        }
    };
}

fn decode_restart_textures<'a>(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    packets: impl Iterator<Item = crate::compute::BatchedFastPacket<'a>>,
    output: &MetalBatchTextureOutput,
    out_dims: (u32, u32),
    family: &'static str,
) -> Result<Option<Vec<Result<MetalTextureTile, Error>>>, Error> {
    let mut result_budget = crate::plan_owner_ledger::batch_execution_budget(
        texture_phase!(family, "JPEG Metal restart ", " texture results"),
        requests,
    )?;
    let mut surfaces = result_budget.try_vec(
        requests.len(),
        texture_phase!(family, "JPEG Metal restart ", " texture source surfaces"),
    )?;
    for (request, batched_packet) in requests.iter().zip(packets) {
        surfaces.push(decode_region_scaled_packet_surface(
            runtime,
            request,
            &batched_packet,
        ));
    }

    let mut group_indices = result_budget.try_vec(
        requests.len(),
        texture_phase!(family, "JPEG Metal restart ", " texture indices"),
    )?;
    group_indices.extend(0..requests.len());
    let copied = copy_rgb8_surfaces_to_rgba_textures(
        runtime,
        output,
        out_dims,
        requests.len(),
        &group_indices,
        surfaces,
        result_budget.live_bytes(),
    )?;
    let mut merged_results = result_budget.try_filled(
        requests.len(),
        None,
        texture_phase!(family, "JPEG Metal restart ", " texture merged results"),
    )?;
    for (index, result) in copied {
        merged_results[index] = Some(result);
    }

    crate::compute::batch_support::ordered_grouped_results(
        &mut result_budget,
        merged_results,
        texture_phase!(family, "JPEG Metal ordered restart ", " texture results"),
        |index| {
            format!(
                "JPEG Metal restart {family} region scaled texture result for tile {index} was missing"
            )
        },
    )
    .map(Some)
}

fn decode_grouped_textures<'a>(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    output: &MetalBatchTextureOutput,
    groups: Vec<Vec<usize>>,
    family: &'static str,
    packet_at: impl Fn(usize) -> crate::compute::BatchedFastPacket<'a>,
    decode: impl Fn(
        &MetalRuntime,
        &[batch::QueuedRequest],
        &[crate::compute::BatchedFastPacket<'a>],
        &MetalBatchTextureOutput,
    ) -> Result<Option<Vec<Result<MetalTextureTile, Error>>>, Error>,
) -> Result<Option<Vec<Result<MetalTextureTile, Error>>>, Error> {
    let mut result_budget = crate::plan_owner_ledger::batch_execution_budget(
        texture_phase!(family, "JPEG Metal grouped ", " texture results"),
        requests,
    )?;
    let mut merged_results = result_budget.try_filled(
        requests.len(),
        None,
        texture_phase!(family, "JPEG Metal grouped ", " texture result slots"),
    )?;
    for group_indices in groups {
        let group_output = output.clone_slots(&group_indices)?;
        let mut group_budget = crate::plan_owner_ledger::batch_execution_budget(
            texture_phase!(family, "JPEG Metal grouped ", " texture sub-batch"),
            requests,
        )?;
        let mut group_requests = group_budget.try_vec(
            group_indices.len(),
            texture_phase!(family, "JPEG Metal grouped ", " texture requests"),
        )?;
        group_requests.extend(group_indices.iter().map(|&index| requests[index].clone()));
        let mut group_packets = group_budget.try_vec(
            group_indices.len(),
            texture_phase!(family, "JPEG Metal grouped ", " texture packets"),
        )?;
        group_packets.extend(group_indices.iter().map(|&index| packet_at(index)));
        batch::stamp_execution_owner_baseline(&mut group_requests, 0, group_budget.live_bytes());

        let Some(group_results) = decode(runtime, &group_requests, &group_packets, &group_output)?
        else {
            return Ok(None);
        };
        if group_results.len() != group_indices.len() {
            return Err(Error::MetalKernel {
                message: format!(
                    "JPEG Metal grouped {family} region scaled texture result count mismatch"
                ),
            });
        }
        for (original_index, result) in group_indices.into_iter().zip(group_results) {
            merged_results[original_index] = Some(result);
        }
    }

    crate::compute::batch_support::ordered_grouped_results(
        &mut result_budget,
        merged_results,
        texture_phase!(family, "JPEG Metal ordered grouped ", " texture results"),
        |index| {
            format!(
                "JPEG Metal grouped {family} region scaled texture result for tile {index} was missing"
            )
        },
    )
    .map(Some)
}
