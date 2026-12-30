// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{
    mem::size_of,
    time::{Duration, Instant},
};

use j2k_metal_support::{dispatch_1d_pipeline, dispatch_single_thread};

use crate::profile_env::{
    classic_tier1_gpu_token_pack_requested, classic_tier1_split_gpu_token_pack_requested,
    classic_tier1_split_mq_byte_gpu_token_pack_disabled,
    classic_tier1_split_mq_byte_gpu_token_pack_requested, hybrid_stage_signpost,
    label_command_buffer, label_compute_encoder,
    metal_profile_classic_tier1_arithmetic_pack_enabled,
    metal_profile_classic_tier1_density_enabled, metal_profile_classic_tier1_pass_plan_enabled,
    metal_profile_classic_tier1_raw_pack_enabled,
    metal_profile_classic_tier1_split_token_emit_enabled,
    metal_profile_classic_tier1_symbol_plan_enabled,
    metal_profile_classic_tier1_token_emit_enabled, metal_profile_stages_enabled,
    SIGNPOST_ENCODE_HYBRID_CLASSIC_CODESTREAM_ASSEMBLY_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_CLASSIC_PACKETIZATION_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_CLASSIC_PACKET_BUFFER_SETUP, SIGNPOST_ENCODE_HYBRID_CLASSIC_PACKET_PLAN,
    SIGNPOST_ENCODE_HYBRID_CLASSIC_PAYLOAD_COPY_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_CLASSIC_TIER1_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_CLASSIC_TIER1_SETUP,
    SIGNPOST_ENCODE_HYBRID_HT_CODESTREAM_ASSEMBLY_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_HT_PACKETIZATION_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_HT_PACKET_BLOCK_PREP_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_HT_PACKET_BUFFER_SETUP, SIGNPOST_ENCODE_HYBRID_HT_PACKET_PLAN,
    SIGNPOST_ENCODE_HYBRID_HT_PAYLOAD_COPY_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_HT_TIER1_COMMAND_ENCODE, SIGNPOST_ENCODE_HYBRID_HT_TIER1_SETUP,
};

use super::abi::{
    split_u64_words, J2kClassicEncodeBatchJob, J2kClassicEncodeStatus, J2kClassicSegment,
    J2kCodestreamAssemblyStatus, J2kHtCleanupBatchJob, J2kHtCleanupParams, J2kHtEncodeBatchJob,
    J2kHtEncodeStatus, J2kHtRepeatedBatchParams, J2kHtStatus, J2kLosslessCodestreamAssemblyParams,
    J2kPacketBlock, J2kPacketDescriptor, J2kPacketEncodeParams, J2kPacketEncodeStatus,
    J2kPacketPayloadCopyJob, J2kPacketResolution, J2kPacketStateBlock, J2kPacketSubband,
    J2kResidentPacketBlock, J2kResidentPacketBlockParams, J2K_ENCODE_STATUS_OK, J2K_HT_STATUS_OK,
    PACKET_PAYLOAD_COPY_STRIPES_PER_JOB,
};
use super::decode_dispatch::{
    dispatch_zero_u32_buffer_in_encoder, ht_batch_output_word_count, ht_output_word_count,
};
use super::lossless_prepare::dispatch_batched_packet_payload_copy;
use super::resident_tier1::{
    dispatch_classic_tier1_arithmetic_pack_profile, dispatch_classic_tier1_density_profile,
    dispatch_classic_tier1_pass_plan_profile, dispatch_classic_tier1_raw_pack_profile,
    dispatch_classic_tier1_split_token_emit_for_gpu_pack,
    dispatch_classic_tier1_split_token_emit_profile,
    dispatch_classic_tier1_split_token_pack_from_gpu_tokens,
    dispatch_classic_tier1_symbol_plan_profile, dispatch_classic_tier1_token_emit_for_gpu_pack,
    dispatch_classic_tier1_token_emit_profile, dispatch_classic_tier1_token_pack_from_gpu_tokens,
    schedule_classic_tier1_gpu_token_pack_readback, schedule_resident_tier1_status_readback,
    wait_resident_lossless_codestream, J2kBatchedPacketPayloadCopyDispatch,
    ResidentLosslessTier1Metal, ResidentTier1StatusReadbackRequest,
};
use super::tier1_encode::{classic_encode_sub_band_code, encode_status_error};
use super::{
    build_resident_batch_packet_plan, checked_buffer_read, checked_buffer_slice,
    classic_cod_block_style_from_flags, classic_encode_code_blocks_pipeline,
    classic_encode_output_capacity_for_mode, classic_encode_segment_capacity,
    classic_packet_output_capacity, classic_resident_style_flags_from_env,
    classic_tier1_gpu_token_pack_supported, codestream_progression_order_code,
    commit_and_wait_metal, copied_recyclable_shared_slice_buffer, copied_slice_buffer,
    decode_ht_status_error, finish_resident_encode_split_command_buffer,
    finish_resident_encode_split_command_buffer_timed, ht_encode_output_capacity,
    ht_packet_output_capacity_for_mode, lossless_codestream_assembly_capacity,
    new_blit_command_encoder, new_command_buffer, new_compute_command_encoder, new_private_buffer,
    new_resident_encode_command_buffer, new_shared_buffer, packet_tree_node_count,
    prepared_lossless_batch_tiles, take_recyclable_private_buffer, with_runtime,
    with_runtime_for_session, zeroed_recyclable_shared_buffer, zeroed_shared_buffer, Buffer,
    ComputeCommandEncoderRef, Error, J2kClassicEncodeOutputCapacityMode,
    J2kHtPacketOutputCapacityMode, J2kLosslessCodestreamAssemblyJob,
    J2kLosslessCodestreamBlockCodingMode, J2kPacketizationBlockCodingMode,
    J2kPacketizationEncodeJob, J2kPendingResidentLosslessCodestream,
    J2kPendingResidentLosslessCodestreamBatch, J2kResidentBatchEncodeItem,
    J2kResidentEncodeGpuStage, J2kResidentEncodeGpuStageCommandBuffer, J2kResidentEncodeStageStats,
    J2kResidentLosslessCodestream, J2kResidentPacketizationEncodeJob, MetalRuntime,
    ResidentBatchPacketPlan, ResidentBatchPacketPlanParams,
};

mod batch_reporting;
mod classic_labels;
mod ht_cleanup;
use self::batch_reporting::collect_prepared_batch_retention;
use self::classic_labels::{
    CLASSIC_TIER1_ARITHMETIC_PACK_LABEL, CLASSIC_TIER1_DENSITY_LABEL,
    CLASSIC_TIER1_PASS_PLAN_LABEL, CLASSIC_TIER1_RAW_PACK_LABEL,
    CLASSIC_TIER1_SPLIT_TOKEN_EMIT_LABEL, CLASSIC_TIER1_SYMBOL_PLAN_LABEL,
    CLASSIC_TIER1_TOKEN_EMIT_LABEL,
};
pub(super) use self::ht_cleanup::{
    dispatch_ht_cleanup, dispatch_ht_cleanup_batched,
    dispatch_ht_cleanup_batched_in_encoder_with_status_offset,
    dispatch_ht_cleanup_repeated_batched_in_encoder_with_status_offset, supports_packed_ht_details,
    HtCleanupBatchDispatch, HtCleanupRepeatedBatchDispatch,
};

mod classic_packet;
mod classic_profile;
mod classic_tier1;
mod ht_packet;
mod ht_tier1;
mod packet_descriptors;
mod resident_single;
mod tier2_packetization;

pub(crate) use self::classic_packet::submit_lossless_codestream_buffers_from_prepared_classic_batch;
use self::classic_profile::{
    classic_profile_stages_from_env, dispatch_classic_tier1_profiles, ClassicTier1ProfileRequest,
    ClassicTier1ProfileResult,
};
use self::classic_tier1::{prepare_classic_tier1, ClassicTier1Prepared};
pub(crate) use self::ht_packet::submit_lossless_codestream_buffers_from_prepared_ht_batch;
use self::ht_tier1::{prepare_ht_tier1, HtTier1Prepared};
pub(crate) use self::resident_single::encode_lossless_codestream_buffer_from_resident_tier1;
pub(crate) use self::tier2_packetization::encode_tier2_packetization;

impl ResidentBatchPacketPlan {
    fn resident_dispatch_geometry(
        &self,
        tier1_job_count: u32,
        family: &str,
    ) -> Result<(J2kResidentPacketBlockParams, u64), Error> {
        let block_count =
            u32::try_from(self.resident_blocks.len()).map_err(|_| Error::MetalKernel {
                message: format!("{family} Metal batch resident block count exceeds u32"),
            })?;
        let tile_count = u64::try_from(self.packet_jobs.len()).map_err(|_| Error::MetalKernel {
            message: format!("{family} Metal batch tile count exceeds u64"),
        })?;
        Ok((
            J2kResidentPacketBlockParams {
                block_count,
                tier1_job_count,
            },
            tile_count,
        ))
    }

    fn max_packet_output_capacity(&self, family: &str) -> Result<usize, Error> {
        let largest = self
            .packet_jobs
            .iter()
            .map(|job| job.output_capacity)
            .max()
            .unwrap_or(0);
        usize::try_from(largest).map_err(|_| Error::MetalKernel {
            message: format!("{family} Metal batch max packet output capacity exceeds usize"),
        })
    }
}

/// Private working buffers kept until the packet and payload-copy commands finish.
struct PacketWorkspace {
    payload_copy_jobs: Buffer,
    header: Buffer,
    scratch: Buffer,
}

impl PacketWorkspace {
    fn allocate(
        runtime: &MetalRuntime,
        recyclable: &mut Vec<crate::buffer_pool::PooledBuffer>,
        plan: &ResidentBatchPacketPlan,
        family: &str,
    ) -> Result<Self, Error> {
        let job_bytes = plan
            .packet_payload_copy_job_capacity_total
            .max(1)
            .checked_mul(size_of::<J2kPacketPayloadCopyJob>())
            .ok_or_else(|| Error::MetalKernel {
                message: format!("{family} Metal batch packet payload-copy buffer size overflow"),
            })?;
        let payload_copy_jobs = take_recyclable_private_buffer(runtime, job_bytes, recyclable)?;
        let header =
            take_recyclable_private_buffer(runtime, plan.header_capacity_total.max(1), recyclable)?;
        let scratch_bytes = plan
            .scratch_words_total
            .max(1)
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| Error::MetalKernel {
                message: format!("{family} Metal batch packet scratch size overflow"),
            })?;
        let scratch = take_recyclable_private_buffer(runtime, scratch_bytes, recyclable)?;
        Ok(Self {
            payload_copy_jobs,
            header,
            scratch,
        })
    }
}

struct ResidentPacketBuffers {
    packet_resolution: Buffer,
    packet_subband: Buffer,
    resident_block: Buffer,
    packet_block: Option<Buffer>,
    packet_descriptor: Buffer,
    state_block: Buffer,
    workspace: PacketWorkspace,
    packet_job: Buffer,
    codestream_job: Buffer,
}

impl ResidentPacketBuffers {
    fn retain_in(self, retained: &mut Vec<Buffer>, packet_status: &Buffer) {
        retained.push(self.packet_resolution);
        retained.push(self.packet_subband);
        retained.push(self.resident_block);
        retained.extend(self.packet_block);
        retained.push(self.packet_descriptor);
        retained.push(self.state_block);
        retained.push(self.workspace.payload_copy_jobs);
        retained.push(self.workspace.header);
        retained.push(self.workspace.scratch);
        retained.push(self.packet_job);
        retained.push(packet_status.clone());
        retained.push(self.codestream_job);
    }
}

#[derive(Default)]
struct ClassicPacketResults {
    segment: Option<Buffer>,
    raw_pack: Option<Buffer>,
    arithmetic_pack: Option<Buffer>,
    density: Option<super::resident_tier1::J2kResidentClassicTier1DensityReadback>,
    symbols: Option<super::resident_tier1::J2kResidentClassicTier1SymbolPlanReadback>,
    passes: Option<super::resident_tier1::J2kResidentClassicTier1PassPlanReadback>,
    tokens: Option<super::resident_tier1::J2kResidentClassicTier1TokenEmitReadback>,
    split_tokens: Option<super::resident_tier1::J2kResidentClassicTier1SplitTokenBuffers>,
    gpu_token_pack: bool,
}

/// Device resources still needed after the packet plan's host vectors can be released.
struct PacketSubmission {
    command: crate::metal_types::CommandBuffer,
    tier1_buffers: [Buffer; 4],
    recyclable_private_buffers: Vec<crate::buffer_pool::PooledBuffer>,
    recyclable_shared_buffers: Vec<crate::buffer_pool::PooledBuffer>,
    gpu_stage_command_buffers: Vec<J2kResidentEncodeGpuStageCommandBuffer>,
    codestream_buffer: Buffer,
    codestream_offsets: Vec<usize>,
    codestream_capacities: Vec<usize>,
    codestream_status_buffer: Buffer,
    packet_status_buffer: Buffer,
    tier1_status_readback: Option<super::resident_tier1::J2kResidentTier1StatusReadback>,
    packet_buffers: ResidentPacketBuffers,
    stage_stats: J2kResidentEncodeStageStats,
    classic: ClassicPacketResults,
}

impl PacketSubmission {
    fn finish(
        mut self,
        session: &crate::MetalBackendSession,
        prepared_tiles: Vec<super::resident_packet_plan::PreparedLosslessBatchTile>,
        profile_stages: bool,
    ) -> Result<J2kPendingResidentLosslessCodestreamBatch, Error> {
        let (retained_command_buffers, mut retained_buffers) = collect_prepared_batch_retention(
            profile_stages,
            prepared_tiles,
            &mut self.gpu_stage_command_buffers,
            &mut self.recyclable_private_buffers,
        )?;
        let classic = self.classic;
        let (status_stage, length_error, capacity_error) = if classic.segment.is_some() {
            (
                "J2K batched codestream assembly",
                "J2K Metal batched codestream output length exceeds usize",
                "J2K Metal batched codestream output length exceeds buffer",
            )
        } else {
            (
                "HTJ2K batched codestream assembly",
                "HTJ2K Metal batched codestream output length exceeds usize",
                "HTJ2K Metal batched codestream output length exceeds buffer",
            )
        };
        retained_buffers.extend(self.tier1_buffers);
        retained_buffers.extend(classic.segment);
        retained_buffers.extend(classic.raw_pack);
        retained_buffers.extend(classic.arithmetic_pack);
        self.packet_buffers
            .retain_in(&mut retained_buffers, &self.packet_status_buffer);
        Ok(J2kPendingResidentLosslessCodestreamBatch {
            runtime: session.runtime()?,
            buffer: self.codestream_buffer,
            byte_offsets: self.codestream_offsets,
            capacities: self.codestream_capacities,
            status_buffer: self.codestream_status_buffer,
            packet_status_buffer: self.packet_status_buffer,
            tier1_status_readback: self.tier1_status_readback,
            classic_tier1_density_readback: classic.density,
            classic_tier1_symbol_plan_readback: classic.symbols,
            classic_tier1_pass_plan_readback: classic.passes,
            classic_tier1_token_emit_readback: classic.tokens,
            classic_tier1_split_token_emit_readback: classic.split_tokens,
            classic_gpu_token_pack_used: classic.gpu_token_pack,
            command_buffer: self.command,
            retained_command_buffers,
            _retained_buffers: retained_buffers,
            recyclable_private_buffers: self.recyclable_private_buffers,
            recyclable_shared_buffers: self.recyclable_shared_buffers,
            gpu_stage_command_buffers: self.gpu_stage_command_buffers,
            stage_stats: self.stage_stats,
            status_stage,
            length_error,
            capacity_error,
        })
    }
}

struct AssemblyBuffers<'a> {
    codestream: &'a Buffer,
    packet_status: &'a Buffer,
    jobs: &'a Buffer,
    status: &'a Buffer,
    packet_blocks: &'a Buffer,
    packet_jobs: &'a Buffer,
}

fn assemble_codestreams(
    runtime: &MetalRuntime,
    command: &super::CommandBufferRef,
    label: &str,
    tile_count: u64,
    buffers: &AssemblyBuffers<'_>,
) -> Result<(), Error> {
    use crate::metal_types::prelude::*;
    let encoder = new_compute_command_encoder(command)?;
    label_compute_encoder(&encoder, label);
    let pipeline = &runtime.encode()?.lossless_codestream_assemble_batched;
    encoder.setComputePipelineState(pipeline);
    encoder.set_buffer(0, Some(buffers.codestream), 0);
    encoder.set_buffer(1, Some(buffers.packet_status), 0);
    encoder.set_buffer(2, Some(buffers.codestream), 0);
    encoder.set_buffer(3, Some(buffers.jobs), 0);
    encoder.set_buffer(4, Some(buffers.status), 0);
    encoder.set_buffer(5, Some(buffers.packet_blocks), 0);
    encoder.set_buffer(6, Some(buffers.packet_jobs), 0);
    dispatch_1d_pipeline(&encoder, pipeline, tile_count);
    encoder.endEncoding();
    Ok(())
}
