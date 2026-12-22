// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(test)]
use super::super::checked_u32;
use crate::metal_types::prelude::*;

use super::super::scratch_pool::BatchScratchLease;
use objc2_metal::MTLCommandBuffer;
#[cfg(test)]
use std::mem::size_of;
use std::time::Instant;

use super::super::{
    batch, batch_entropy_buffers_from_metadata, batch_entropy_metadata, batch_output_buffer_or_new,
    bind_fast_decode_entropy_inputs, bind_three_plane_pack, dispatch_1d_pipeline,
    dispatch_3d_pipeline, fast_batch_decode_mode, fast_packet_huffman_tables,
    fast_subsampled_full_rgb_batch_groups, fast_subsampled_packets_share_full_rgb_batch_shape,
    new_command_buffer, new_compute_command_encoder, packed_pair_extent,
    surface_batch_error_results, surface_batch_success_results, wait_for_completion_jpeg,
    BatchEntropyBufferKeys, BatchEntropyLabels, BatchEntropyMetadata, BatchedFastPacket, Buffer,
    CommandBuffer, CommandBufferRef, Error, FastBatchDecodeMode, FastBatchTiming,
    FastDecodeEntropyInputs, FastSubsampledMetal, JpegDecodeStatus, JpegEntropyCheckpointHost,
    JpegFast420BatchParams, MetalBatchScratch, MetalRuntime, PixelFormat, PreparedHuffmanHost,
    Surface,
};
#[cfg(test)]
use super::super::{encode_split_coeff_idct_passes, new_private_buffer, SplitCoeffIdctPasses};
use super::rgb_grouped::try_decode_grouped_fast_subsampled_full_rgb_batch_to_surfaces_with_output;

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast_subsampled_full_rgb_batch_to_surfaces<
    P: FastSubsampledMetal,
>(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    packets: &[BatchedFastPacket<'_>],
    output: Option<&crate::MetalBatchOutputBuffer>,
) -> Result<Option<Vec<Result<Surface, Error>>>, Error> {
    try_decode_fast_subsampled_full_rgb_batch_to_surfaces_with_mode_and_output::<P>(
        runtime,
        requests,
        packets,
        fast_batch_decode_mode(),
        output,
    )
}

#[cfg(target_os = "macos")]
pub(in crate::compute) fn try_decode_fast_subsampled_full_rgb_batch_to_surfaces_with_mode_and_output<
    P: FastSubsampledMetal,
>(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    packets: &[BatchedFastPacket<'_>],
    decode_mode: FastBatchDecodeMode,
    output: Option<&crate::MetalBatchOutputBuffer>,
) -> Result<Option<Vec<Result<Surface, Error>>>, Error> {
    if requests.is_empty()
        || requests
            .iter()
            .any(|request| request.op != batch::BatchOp::Full || request.fmt != PixelFormat::Rgb8)
    {
        return Ok(None);
    }

    let mut packet_budget = crate::plan_owner_ledger::batch_execution_budget(
        "JPEG Metal full RGB family packet plan",
        requests,
    )?;
    let mut family_packets = packet_budget.try_vec(
        packets.len(),
        "JPEG Metal full RGB family packet references",
    )?;
    for packet in packets {
        let Some(packet) = P::from_batched(packet) else {
            return Ok(None);
        };
        family_packets.push(packet);
    }

    let Some(first) = family_packets.first().copied() else {
        return Ok(None);
    };
    if (!P::FULL_RGB_BATCH_SUPPORTS_RESTART && first.restart_interval_mcus() != 0)
        || first.entropy_checkpoints().is_empty()
    {
        return Ok(None);
    }

    let Some(groups) = fast_subsampled_full_rgb_batch_groups(requests, &family_packets)? else {
        return Ok(None);
    };
    if groups.len() > 1 {
        return try_decode_grouped_fast_subsampled_full_rgb_batch_to_surfaces_with_output::<P>(
            runtime,
            requests,
            &family_packets,
            decode_mode,
            output,
            groups,
        );
    }

    let Some(pending) = try_submit_compatible_full_rgb_batch::<P>(
        runtime,
        requests,
        &family_packets,
        decode_mode,
        output,
        runtime.batch_scratch()?,
    )?
    else {
        return Ok(None);
    };
    pending.finish(requests, output).map(Some)
}

#[cfg(target_os = "macos")]
pub(super) fn try_submit_compatible_full_rgb_batch<'runtime, 'packet, P: FastSubsampledMetal>(
    runtime: &'runtime MetalRuntime,
    requests: &[batch::QueuedRequest],
    family_packets: &[&'packet P],
    decode_mode: FastBatchDecodeMode,
    output: Option<&crate::MetalBatchOutputBuffer>,
    mut batch_scratch: BatchScratchLease<'runtime>,
) -> Result<Option<PendingFullRgbBatch<'runtime, 'packet, P>>, Error> {
    let timing_enabled =
        decode_mode == FastBatchDecodeMode::Fused && P::full_rgb_batch_timing_enabled();
    let timing_total_start = timing_enabled.then(Instant::now);
    let mut timing = FastBatchTiming::default();

    let Some(first) = family_packets.first().copied() else {
        return Ok(None);
    };
    let segment_count = first.entropy_checkpoints().len();
    if !family_packets.iter().all(|packet| {
        fast_subsampled_packets_share_full_rgb_batch_shape(first, packet, segment_count)
    }) {
        return Ok(None);
    }

    let tile_count = family_packets.len();
    let shape = full_rgb_surface_batch_shape::<P>(first, tile_count, segment_count)?;
    if let Some(start) = timing_total_start {
        timing.accepted = start.elapsed();
    }

    let timing_entropy_start = timing_enabled.then(Instant::now);
    let entropy_owner_budget = crate::plan_owner_ledger::batch_execution_budget(
        "JPEG Metal full RGB entropy owners",
        requests,
    )?;
    let Some(entropy_metadata) = batch_entropy_metadata(
        family_packets.iter().map(|packet| packet.entropy_bytes()),
        family_packets
            .iter()
            .map(|packet| packet.entropy_checkpoints()),
        tile_count,
        segment_count,
        entropy_owner_budget.live_bytes(),
        BatchEntropyLabels {
            offset: "batch entropy offset",
            len: "batch entropy length",
        },
    )?
    else {
        return Ok(None);
    };
    if let Some(start) = timing_entropy_start {
        timing.entropy_concat = start.elapsed();
    }

    let timing_buffer_start = timing_enabled.then(Instant::now);
    let buffers = full_rgb_surface_batch_buffers::<P>(
        runtime,
        requests,
        &mut batch_scratch,
        output,
        family_packets,
        shape,
        &entropy_metadata,
    )?;
    if let Some(start) = timing_buffer_start {
        timing.buffer_alloc = start.elapsed();
    }

    let (dc_tables, ac_tables) = fast_packet_huffman_tables(first);
    let mut command_buffer = new_command_buffer(&runtime.queue)?;
    let decode_pass = FullRgbDecodePass {
        runtime,
        first,
        buffers: &buffers,
        shape,
        decode_mode,
        huffman_tables: (&dc_tables, &ac_tables),
    };
    let split_scratch = encode_fast_subsampled_full_rgb_decode::<P>(
        &decode_pass,
        &mut command_buffer,
        timing_enabled,
        &mut timing,
    )?;
    encode_fast_subsampled_full_rgb_pack::<P>(
        runtime,
        &command_buffer,
        &buffers,
        shape,
        timing_enabled,
        &mut timing,
    )?;
    command_buffer.commit();

    Ok(Some(PendingFullRgbBatch {
        first,
        command_buffer,
        _batch_scratch: batch_scratch,
        buffers,
        shape,
        split_scratch,
        timing: FullRgbFinishTiming {
            enabled: timing_enabled,
            total_start: timing_total_start,
            timing,
            segment_count,
        },
        waited: false,
    }))
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
struct FullRgbSurfaceBatchShape {
    geometry: super::FullBatchGeometry,
    #[cfg(test)]
    total_blocks: Option<usize>,
}

#[cfg(target_os = "macos")]
struct FullRgbSurfaceBatchBuffers {
    y_plane: Buffer,
    cb_plane: Buffer,
    cr_plane: Buffer,
    out_buffer: Buffer,
    status_buffer: Buffer,
    entropy_buffer: Buffer,
    entropy_offsets_buffer: Buffer,
    entropy_lens_buffer: Buffer,
    entropy_checkpoints_buffer: Buffer,
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
struct FullRgbDecodePass<'a, P> {
    runtime: &'a MetalRuntime,
    first: &'a P,
    buffers: &'a FullRgbSurfaceBatchBuffers,
    shape: FullRgbSurfaceBatchShape,
    decode_mode: FastBatchDecodeMode,
    huffman_tables: (&'a [PreparedHuffmanHost; 3], &'a [PreparedHuffmanHost; 3]),
}

#[cfg(target_os = "macos")]
pub(super) struct PendingFullRgbBatch<'runtime, 'packet, P> {
    first: &'packet P,
    command_buffer: CommandBuffer,
    _batch_scratch: BatchScratchLease<'runtime>,
    buffers: FullRgbSurfaceBatchBuffers,
    shape: FullRgbSurfaceBatchShape,
    split_scratch: Option<(Buffer, Buffer)>,
    timing: FullRgbFinishTiming,
    waited: bool,
}

#[cfg(target_os = "macos")]
struct FullRgbFinishTiming {
    enabled: bool,
    total_start: Option<Instant>,
    timing: FastBatchTiming,
    segment_count: usize,
}

#[cfg(target_os = "macos")]
fn full_rgb_surface_batch_shape<P: FastSubsampledMetal>(
    first: &P,
    tile_count: usize,
    segment_count: usize,
) -> Result<FullRgbSurfaceBatchShape, Error> {
    let geometry = super::FullBatchGeometry::new(
        first,
        tile_count,
        segment_count,
        PixelFormat::Rgb8,
        format_args!("batch"),
    )?;
    Ok(FullRgbSurfaceBatchShape {
        geometry,
        #[cfg(test)]
        total_blocks: full_rgb_surface_total_blocks::<P>(first, tile_count)?,
    })
}

#[cfg(all(target_os = "macos", test))]
fn full_rgb_surface_total_blocks<P: FastSubsampledMetal>(
    first: &P,
    tile_count: usize,
) -> Result<Option<usize>, Error> {
    let Some(blocks_per_mcu) = P::FULL_RGB_BATCH_BLOCKS_PER_MCU else {
        return Ok(None);
    };
    let total_mcus = first.mcus_per_row() as usize * first.mcu_rows() as usize;
    let blocks_per_tile =
        total_mcus
            .checked_mul(blocks_per_mcu)
            .ok_or_else(|| Error::MetalKernel {
                message: format!("JPEG Metal {} batch block count overflowed", P::FAMILY_NAME),
            })?;
    let total_blocks =
        blocks_per_tile
            .checked_mul(tile_count)
            .ok_or_else(|| Error::MetalKernel {
                message: format!(
                    "JPEG Metal {} batch total block count overflowed",
                    P::FAMILY_NAME
                ),
            })?;
    let _total_blocks_u32 = checked_u32(
        total_blocks,
        &format!("{} batch block count", P::FAMILY_NAME),
    )?;
    Ok(Some(total_blocks))
}

#[cfg(target_os = "macos")]
#[expect(
    clippy::similar_names,
    reason = "Cb and Cr are normative JPEG component names"
)]
fn full_rgb_surface_batch_buffers<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    requests: &[batch::QueuedRequest],
    batch_scratch: &mut MetalBatchScratch,
    output: Option<&crate::MetalBatchOutputBuffer>,
    family_packets: &[&P],
    shape: FullRgbSurfaceBatchShape,
    entropy_metadata: &BatchEntropyMetadata,
) -> Result<FullRgbSurfaceBatchBuffers, Error> {
    let first = family_packets
        .first()
        .copied()
        .ok_or_else(|| Error::MetalKernel {
            message: "JPEG Metal full RGB batch has no entropy packets".to_string(),
        })?;
    let y_plane = batch_scratch.private_buffer(
        &runtime.device,
        P::FULL_BATCH_KEYS.y,
        shape.geometry.luma_len() * shape.geometry.params.tile_count as usize,
    )?;
    let cb_plane = batch_scratch.private_buffer(
        &runtime.device,
        P::FULL_BATCH_KEYS.cb,
        shape.geometry.chroma_len() * shape.geometry.params.tile_count as usize,
    )?;
    let cr_plane = batch_scratch.private_buffer(
        &runtime.device,
        P::FULL_BATCH_KEYS.cr,
        shape.geometry.chroma_len() * shape.geometry.params.tile_count as usize,
    )?;
    let out_buffer = batch_output_buffer_or_new(
        runtime,
        output,
        first.dimensions(),
        shape.geometry.params.tile_count as usize,
        shape.geometry.params.out_stride as usize,
        shape.geometry.tile_bytes(),
    )?;
    let mut metadata_budget = crate::plan_owner_ledger::batch_execution_budget(
        "JPEG Metal full RGB entropy and status metadata",
        requests,
    )?;
    metadata_budget.account_capacity::<u32>(entropy_metadata.offsets.capacity())?;
    metadata_budget.account_capacity::<u32>(entropy_metadata.lens.capacity())?;
    metadata_budget
        .account_capacity::<JpegEntropyCheckpointHost>(entropy_metadata.checkpoints.capacity())?;
    let statuses = metadata_budget.try_filled(
        shape.geometry.total_decode_threads as usize,
        JpegDecodeStatus::default(),
        "JPEG Metal full RGB decode statuses",
    )?;
    let status_buffer = batch_scratch.shared_buffer_with_slice(
        &runtime.device,
        P::FULL_BATCH_KEYS.status,
        &statuses,
    )?;
    let entropy_buffers = batch_entropy_buffers_from_metadata(
        runtime,
        batch_scratch,
        BatchEntropyBufferKeys {
            payload: P::FULL_BATCH_KEYS.entropy,
            offsets: P::FULL_BATCH_KEYS.entropy_offsets,
            lens: P::FULL_BATCH_KEYS.entropy_lens,
            checkpoints: P::FULL_BATCH_KEYS.entropy_checkpoints,
        },
        family_packets.iter().map(|packet| packet.entropy_bytes()),
        entropy_metadata,
    )?;
    Ok(FullRgbSurfaceBatchBuffers {
        y_plane,
        cb_plane,
        cr_plane,
        out_buffer,
        status_buffer,
        entropy_buffer: entropy_buffers.payload,
        entropy_offsets_buffer: entropy_buffers.offsets,
        entropy_lens_buffer: entropy_buffers.lens,
        entropy_checkpoints_buffer: entropy_buffers.checkpoints,
    })
}

#[cfg(target_os = "macos")]
fn encode_fast_subsampled_full_rgb_decode<P: FastSubsampledMetal>(
    pass: &FullRgbDecodePass<'_, P>,
    command_buffer: &mut super::super::CommandBuffer,
    timing_enabled: bool,
    timing: &mut FastBatchTiming,
) -> Result<Option<(Buffer, Buffer)>, Error> {
    match pass.decode_mode {
        FastBatchDecodeMode::Fused => {
            let timing_encode_start = timing_enabled.then(Instant::now);
            let decode_pipeline = P::full_rgb_batch_decode_pipeline(pass.runtime);
            let decoder_encoder = new_compute_command_encoder(command_buffer)?;
            decoder_encoder.setComputePipelineState(decode_pipeline);
            bind_fast_decode_entropy_inputs::<JpegFast420BatchParams>(
                &decoder_encoder,
                &FastDecodeEntropyInputs {
                    entropy_buffer: &pass.buffers.entropy_buffer,
                    planes: [
                        &pass.buffers.y_plane,
                        &pass.buffers.cb_plane,
                        &pass.buffers.cr_plane,
                    ],
                    params: &pass.shape.geometry.params,
                    quants: [
                        pass.first.y_quant(),
                        pass.first.cb_quant(),
                        pass.first.cr_quant(),
                    ],
                    dc_tables: pass.huffman_tables.0,
                    ac_tables: pass.huffman_tables.1,
                    slot14_buffer: &pass.buffers.entropy_offsets_buffer,
                    slot15_buffer: &pass.buffers.entropy_lens_buffer,
                    slot16_buffer: &pass.buffers.status_buffer,
                },
            );
            decoder_encoder.bind_buffer(17, Some(&pass.buffers.entropy_checkpoints_buffer), 0);
            dispatch_1d_pipeline(
                &decoder_encoder,
                decode_pipeline,
                pass.shape.geometry.total_decode_threads,
            );
            decoder_encoder.endEncoding();
            if let Some(start) = timing_encode_start {
                timing.encode_decode = start.elapsed();
                command_buffer.commit();
                let timing_wait_start = Instant::now();
                let completed =
                    std::mem::replace(command_buffer, new_command_buffer(&pass.runtime.queue)?);
                wait_for_completion_jpeg(&completed)?;
                timing.wait_decode = timing_wait_start.elapsed();
            }
            Ok(None)
        }
        #[cfg(test)]
        FastBatchDecodeMode::SplitCoeffIdct => encode_fast_subsampled_full_rgb_split_decode::<P>(
            pass.runtime,
            command_buffer,
            pass.first,
            pass.buffers,
            pass.shape,
            pass.huffman_tables,
        ),
    }
}

#[cfg(all(target_os = "macos", test))]
fn encode_fast_subsampled_full_rgb_split_decode<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    first: &P,
    buffers: &FullRgbSurfaceBatchBuffers,
    shape: FullRgbSurfaceBatchShape,
    huffman_tables: (&[PreparedHuffmanHost; 3], &[PreparedHuffmanHost; 3]),
) -> Result<Option<(Buffer, Buffer)>, Error> {
    let Some((split, total_blocks)) =
        P::split_coeff_idct_pipelines(runtime).zip(shape.total_blocks)
    else {
        return Err(Error::MetalKernel {
            message: format!(
                "JPEG Metal {} batch split coeff/IDCT decode mode is unsupported",
                P::FAMILY_NAME
            ),
        });
    };
    let coeff_bytes = total_blocks
        .checked_mul(64)
        .and_then(|bytes| bytes.checked_mul(size_of::<i16>()))
        .ok_or_else(|| Error::MetalKernel {
            message: format!(
                "JPEG Metal {} batch coefficient scratch overflowed",
                P::FAMILY_NAME
            ),
        })?;
    let idct_component_depth =
        shape
            .geometry
            .params
            .tile_count
            .checked_mul(6)
            .ok_or_else(|| Error::MetalKernel {
                message: format!(
                    "JPEG Metal {} batch IDCT dispatch overflowed",
                    P::FAMILY_NAME
                ),
            })?;
    let coeff_blocks = new_private_buffer(&runtime.device, coeff_bytes)?;
    let dc_only_flags = new_private_buffer(&runtime.device, total_blocks)?;

    encode_split_coeff_idct_passes(SplitCoeffIdctPasses {
        command_buffer,
        pipelines: split,
        params: &shape.geometry.params,
        quants: [first.y_quant(), first.cb_quant(), first.cr_quant()],
        dc_tables: huffman_tables.0,
        ac_tables: huffman_tables.1,
        entropy: (
            &buffers.entropy_buffer,
            &buffers.entropy_offsets_buffer,
            &buffers.entropy_lens_buffer,
            &buffers.entropy_checkpoints_buffer,
        ),
        status_buffer: &buffers.status_buffer,
        planes: [&buffers.y_plane, &buffers.cb_plane, &buffers.cr_plane],
        scratch: (&coeff_blocks, &dc_only_flags),
        total_decode_threads: shape.geometry.total_decode_threads,
        idct_grid: (first.mcus_per_row(), first.mcu_rows(), idct_component_depth),
    })?;
    Ok(Some((coeff_blocks, dc_only_flags)))
}

#[cfg(target_os = "macos")]
fn encode_fast_subsampled_full_rgb_pack<P: FastSubsampledMetal>(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    buffers: &FullRgbSurfaceBatchBuffers,
    shape: FullRgbSurfaceBatchShape,
    timing_enabled: bool,
    timing: &mut FastBatchTiming,
) -> Result<(), Error> {
    let timing_pack_encode_start = timing_enabled.then(Instant::now);
    let pack_pipeline = P::pack_full_rgb_batch_pipeline(runtime);
    let pack_encoder = new_compute_command_encoder(command_buffer)?;
    pack_encoder.setComputePipelineState(pack_pipeline);
    bind_three_plane_pack::<JpegFast420BatchParams>(
        &pack_encoder,
        [
            Some(&buffers.y_plane),
            Some(&buffers.cb_plane),
            Some(&buffers.cr_plane),
        ],
        &buffers.out_buffer,
        &shape.geometry.params,
    );
    dispatch_3d_pipeline(
        &pack_encoder,
        pack_pipeline,
        (
            packed_pair_extent(shape.geometry.params.width),
            P::packed_height_extent(shape.geometry.params.height),
            shape.geometry.params.tile_count,
        ),
    );
    pack_encoder.endEncoding();
    if let Some(start) = timing_pack_encode_start {
        timing.encode_pack = start.elapsed();
    }
    Ok(())
}

impl<P: FastSubsampledMetal> PendingFullRgbBatch<'_, '_, P> {
    pub(super) fn finish(
        mut self,
        requests: &[batch::QueuedRequest],
        output: Option<&crate::MetalBatchOutputBuffer>,
    ) -> Result<Vec<Result<Surface, Error>>, Error> {
        let timing_wait_start = self.timing.enabled.then(Instant::now);
        let completion = wait_for_completion_jpeg(&self.command_buffer);
        self.waited = true;
        completion?;
        if self.timing.enabled {
            let timing = &mut self.timing;
            if let Some(start) = timing_wait_start {
                timing.timing.wait_pack = start.elapsed();
            }
            if let Some(start) = timing.total_start {
                timing.timing.total = start.elapsed();
            }
            timing.timing.log(
                P::FULL_RGB_BATCH_TIMING_TAG,
                "fused-stages",
                self.shape.geometry.params.tile_count as usize,
                self.first.dimensions(),
                timing.segment_count,
            );
        }
        let _ = self.split_scratch.take();
        // Keep scratch leased until the CPU has consumed the GPU status below.

        if let Some(results) = surface_batch_error_results(
            requests,
            &self.buffers.status_buffer,
            self.shape.geometry.total_decode_threads,
        )? {
            return Ok(results);
        }
        surface_batch_success_results(
            requests,
            &self.buffers.out_buffer,
            self.first.dimensions(),
            PixelFormat::Rgb8,
            requests.len(),
            self.shape.geometry.tile_bytes(),
            output,
        )
    }
}

impl<P> Drop for PendingFullRgbBatch<'_, '_, P> {
    fn drop(&mut self) {
        if !self.waited {
            self.command_buffer.waitUntilCompleted();
        }
    }
}
