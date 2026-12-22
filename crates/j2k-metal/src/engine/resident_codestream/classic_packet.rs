// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;

use super::super::resident_packet_plan::PreparedLosslessBatchTile;

use super::{
    build_resident_batch_packet_plan, classic_cod_block_style_from_flags,
    classic_packet_output_capacity, copied_slice_buffer, dispatch_batched_packet_payload_copy,
    finish_resident_encode_split_command_buffer_timed, hybrid_stage_signpost, label_command_buffer,
    label_compute_encoder, metal_profile_stages_enabled, new_compute_command_encoder,
    new_shared_buffer, prepare_classic_tier1, prepared_lossless_batch_tiles,
    schedule_resident_tier1_status_readback, size_of, with_runtime_for_session,
    zeroed_recyclable_shared_buffer, zeroed_shared_buffer, ClassicTier1Prepared, Duration, Error,
    Instant, J2kBatchedPacketPayloadCopyDispatch, J2kClassicEncodeOutputCapacityMode,
    J2kCodestreamAssemblyStatus, J2kPacketBlock, J2kPacketEncodeStatus,
    J2kPendingResidentLosslessCodestreamBatch, J2kResidentBatchEncodeItem,
    J2kResidentEncodeGpuStage, J2kResidentEncodeStageStats, J2kResidentPacketBlockParams,
    MetalRuntime, PacketWorkspace, ResidentBatchPacketPlanParams, ResidentPacketBuffers,
    ResidentTier1StatusReadbackRequest, PACKET_PAYLOAD_COPY_STRIPES_PER_JOB,
    SIGNPOST_ENCODE_HYBRID_CLASSIC_CODESTREAM_ASSEMBLY_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_CLASSIC_PACKETIZATION_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_CLASSIC_PACKET_BUFFER_SETUP, SIGNPOST_ENCODE_HYBRID_CLASSIC_PACKET_PLAN,
    SIGNPOST_ENCODE_HYBRID_CLASSIC_PAYLOAD_COPY_COMMAND_ENCODE,
};

#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_lines,
    reason = "resident packet submission preserves fixed command and resource order"
)]
fn submit_classic_packet_stages(
    runtime: &MetalRuntime,
    prepared_tiles: &[PreparedLosslessBatchTile],
    output_capacity_mode: J2kClassicEncodeOutputCapacityMode,
    profile_stages: bool,
) -> Result<super::PacketSubmission, Error> {
    let mut classic_packet_plan_duration = Duration::ZERO;
    let mut classic_packet_buffer_setup_duration = Duration::ZERO;
    let packet_block_prep_duration = Duration::ZERO;
    let mut packetization_duration = Duration::ZERO;
    let mut codestream_assembly_duration = Duration::ZERO;
    let ClassicTier1Prepared {
        mut command_buffer,
        coefficient_buffer,
        tier1_jobs,
        tier1_job_count,
        tier1_job_buffer,
        tier1_output_buffer,
        tier1_status_buffer,
        tier1_segment_buffer,
        tile_tier1_job_bases,
        tile_tier1_output_capacities,
        tier1_output_capacity_total,
        max_tier1_output_capacity,
        tier1_segment_capacity_total,
        mut recyclable_private_buffers,
        mut recyclable_shared_buffers,
        mut gpu_stage_command_buffers,
        classic_tier1_density_readback,
        classic_tier1_raw_pack_buffer,
        classic_tier1_arithmetic_pack_buffer,
        classic_tier1_symbol_plan_readback,
        classic_tier1_pass_plan_readback,
        classic_tier1_token_emit_readback,
        classic_tier1_split_token_emit_readback,
        classic_gpu_token_pack_used,
        classic_resident_style_flags,
        classic_tier1_setup_duration,
        classic_block_encode_duration,
        mut classic_command_buffer_commit_duration,
    } = prepare_classic_tier1(
        runtime,
        prepared_tiles,
        output_capacity_mode,
        profile_stages,
    )?;
    let classic_packet_plan_started = profile_stages.then(Instant::now);
    let classic_packet_plan_signpost =
        hybrid_stage_signpost(SIGNPOST_ENCODE_HYBRID_CLASSIC_PACKET_PLAN);
    let plan = build_resident_batch_packet_plan(
        prepared_tiles,
        &tile_tier1_job_bases,
        ResidentBatchPacketPlanParams {
            family_name: "J2K",
            block_coding_mode: 0,
            high_throughput: 0,
            code_block_style: classic_cod_block_style_from_flags(classic_resident_style_flags),
        },
        |tile_index, tile, header_capacity| {
            classic_packet_output_capacity(
                tile_tier1_output_capacities[tile_index],
                header_capacity,
                tile.packet_descriptors.len().max(tile.resolutions.len()),
                tile.codestream,
            )
        },
    )?;
    drop(classic_packet_plan_signpost);
    if let Some(started) = classic_packet_plan_started {
        classic_packet_plan_duration = started.elapsed();
    }

    let classic_packet_buffer_setup_started = profile_stages.then(Instant::now);
    let classic_packet_buffer_setup_signpost =
        hybrid_stage_signpost(SIGNPOST_ENCODE_HYBRID_CLASSIC_PACKET_BUFFER_SETUP);
    let packet_resolution_buffer = copied_slice_buffer(&runtime.device, &plan.packet_resolutions)?;
    let packet_subband_buffer = copied_slice_buffer(&runtime.device, &plan.packet_subbands)?;
    let resident_block_buffer = copied_slice_buffer(&runtime.device, &plan.resident_blocks)?;
    let packet_descriptor_buffer = copied_slice_buffer(&runtime.device, &plan.packet_descriptors)?;
    let state_block_buffer = copied_slice_buffer(&runtime.device, &plan.state_blocks)?;
    let workspace =
        PacketWorkspace::allocate(runtime, &mut recyclable_private_buffers, &plan, "J2K")?;
    let packet_job_buffer = copied_slice_buffer(&runtime.device, &plan.packet_jobs)?;
    let packet_status_buffer = zeroed_recyclable_shared_buffer(
        runtime,
        plan.packet_jobs.len().max(1) * size_of::<J2kPacketEncodeStatus>(),
        &mut recyclable_shared_buffers,
    )?;
    let codestream_job_buffer = copied_slice_buffer(&runtime.device, &plan.assembly_jobs)?;
    let codestream_buffer =
        new_shared_buffer(&runtime.device, plan.codestream_capacity_total.max(1))?;
    let codestream_status_buffer = zeroed_shared_buffer(
        &runtime.device,
        plan.assembly_jobs.len() * size_of::<J2kCodestreamAssemblyStatus>(),
    )?;
    drop(classic_packet_buffer_setup_signpost);
    if let Some(started) = classic_packet_buffer_setup_started {
        classic_packet_buffer_setup_duration = started.elapsed();
    }

    let (resident_block_params, tile_count) =
        plan.resident_dispatch_geometry(tier1_job_count, "J2K")?;
    let command_encode_started = profile_stages.then(Instant::now);
    let signpost =
        hybrid_stage_signpost(SIGNPOST_ENCODE_HYBRID_CLASSIC_PACKETIZATION_COMMAND_ENCODE);
    let encoder = new_compute_command_encoder(&command_buffer)?;
    label_compute_encoder(&encoder, "J2K packetization");
    encoder.setComputePipelineState(&runtime.encode()?.packet_encode_resident_classic_batched);
    encoder.set_buffer(0, Some(&packet_resolution_buffer), 0);
    encoder.set_buffer(1, Some(&packet_subband_buffer), 0);
    encoder.set_buffer(2, Some(&resident_block_buffer), 0);
    encoder.set_buffer(3, Some(&tier1_output_buffer), 0);
    encoder.set_buffer(4, Some(&codestream_buffer), 0);
    encoder.set_buffer(5, Some(&workspace.header), 0);
    encoder.set_buffer(6, Some(&workspace.scratch), 0);
    encoder.set_buffer(7, Some(&packet_job_buffer), 0);
    encoder.set_buffer(8, Some(&packet_status_buffer), 0);
    encoder.set_buffer(9, Some(&packet_descriptor_buffer), 0);
    encoder.set_buffer(10, Some(&state_block_buffer), 0);
    encoder.set_buffer(11, Some(&workspace.payload_copy_jobs), 0);
    encoder.set_buffer(12, Some(&tier1_job_buffer), 0);
    encoder.set_buffer(13, Some(&tier1_status_buffer), 0);
    encoder.set_buffer(14, Some(&tier1_segment_buffer), 0);
    encoder.set_bytes::<J2kResidentPacketBlockParams>(15, &resident_block_params);
    encoder.dispatch_threads(
        j2k_metal_support::mtl_size(tile_count, 1, 1),
        j2k_metal_support::mtl_size(
            runtime
                .encode()?
                .packet_encode_resident_classic_batched
                .threadExecutionWidth()
                .max(1) as u64,
            1,
            1,
        ),
    );
    encoder.endEncoding();
    drop(signpost);
    if let Some(started) = command_encode_started {
        packetization_duration = packetization_duration.saturating_add(started.elapsed());
    }
    // Commit each classic stage separately so the long Tier-1 kernel runs
    // while CPU packet metadata for the following stages is built.
    command_buffer = finish_resident_encode_split_command_buffer_timed(
        command_buffer,
        runtime,
        J2kResidentEncodeGpuStage::Packetization,
        "j2k classic resident packet payload copy",
        &mut gpu_stage_command_buffers,
        profile_stages,
        &mut classic_command_buffer_commit_duration,
    )?;
    let packet_payload_copy_dispatched = dispatch_batched_packet_payload_copy(
        runtime,
        &command_buffer,
        J2kBatchedPacketPayloadCopyDispatch {
            payload_buffer: &tier1_output_buffer,
            packet_output_buffer: &codestream_buffer,
            packet_job_buffer: &packet_job_buffer,
            packet_status_buffer: &packet_status_buffer,
            packet_payload_copy_job_buffer: &workspace.payload_copy_jobs,
            tile_count,
            max_payload_copy_jobs_per_tile: plan.max_payload_copy_jobs_per_tile as u64,
            label: "J2K packetization payload copy",
            signpost_name: SIGNPOST_ENCODE_HYBRID_CLASSIC_PAYLOAD_COPY_COMMAND_ENCODE,
        },
    )?;
    if packet_payload_copy_dispatched {
        command_buffer = finish_resident_encode_split_command_buffer_timed(
            command_buffer,
            runtime,
            J2kResidentEncodeGpuStage::PacketPayloadCopy,
            "j2k classic resident codestream assembly",
            &mut gpu_stage_command_buffers,
            profile_stages,
            &mut classic_command_buffer_commit_duration,
        )?;
    } else {
        label_command_buffer(&command_buffer, "j2k classic resident codestream assembly");
    }

    let max_packet_output_capacity = plan.max_packet_output_capacity("J2K")?;
    let command_encode_started = profile_stages.then(Instant::now);
    let signpost =
        hybrid_stage_signpost(SIGNPOST_ENCODE_HYBRID_CLASSIC_CODESTREAM_ASSEMBLY_COMMAND_ENCODE);
    // Only HT tiles read the packet blocks (for the CAP marker); classic
    // tiles never do. The slot still needs one whole block: the resident
    // blocks are smaller, and Metal API validation rejects a binding
    // shorter than one element.
    let unread_packet_blocks = zeroed_shared_buffer(&runtime.device, size_of::<J2kPacketBlock>())?;
    super::assemble_codestreams(
        runtime,
        &command_buffer,
        "J2K codestream assembly",
        tile_count,
        &super::AssemblyBuffers {
            codestream: &codestream_buffer,
            packet_status: &packet_status_buffer,
            jobs: &codestream_job_buffer,
            status: &codestream_status_buffer,
            packet_blocks: &unread_packet_blocks,
            packet_jobs: &packet_job_buffer,
        },
    )?;
    drop(signpost);
    command_buffer = finish_resident_encode_split_command_buffer_timed(
        command_buffer,
        runtime,
        J2kResidentEncodeGpuStage::CodestreamAssembly,
        "j2k classic resident result readback",
        &mut gpu_stage_command_buffers,
        profile_stages,
        &mut classic_command_buffer_commit_duration,
    )?;
    if let Some(started) = command_encode_started {
        codestream_assembly_duration =
            codestream_assembly_duration.saturating_add(started.elapsed());
    }
    let tier1_status_readback =
        schedule_resident_tier1_status_readback(ResidentTier1StatusReadbackRequest::classic(
            runtime,
            &command_buffer,
            &tier1_status_buffer,
            classic_resident_style_flags,
            &tier1_jobs,
            profile_stages,
        ))?;
    let final_commit_started = profile_stages.then(Instant::now);
    command_buffer.commit();
    if let Some(started) = final_commit_started {
        classic_command_buffer_commit_duration =
            classic_command_buffer_commit_duration.saturating_add(started.elapsed());
    }

    let packet_job_count = plan.packet_jobs.len();
    let packet_buffers = ResidentPacketBuffers {
        packet_resolution: packet_resolution_buffer,
        packet_subband: packet_subband_buffer,
        resident_block: resident_block_buffer,
        packet_descriptor: packet_descriptor_buffer,
        packet_block: None,
        state_block: state_block_buffer,
        workspace,
        packet_job: packet_job_buffer,
        codestream_job: codestream_job_buffer,
    };

    let stage_stats = J2kResidentEncodeStageStats {
        classic_tier1_setup_duration,
        classic_block_encode_duration,
        classic_packet_plan_duration,
        classic_packet_buffer_setup_duration,
        classic_command_buffer_commit_duration,
        packet_block_prep_duration,
        packetization_duration,
        codestream_assembly_duration,
        packet_payload_copy_job_capacity_total: plan.packet_payload_copy_job_capacity_total,
        max_packet_payload_copy_jobs_per_tile: plan.max_payload_copy_jobs_per_tile,
        packet_payload_copy_launched_stripe_count_total: packet_job_count
            .saturating_mul(plan.max_payload_copy_jobs_per_tile)
            .saturating_mul(PACKET_PAYLOAD_COPY_STRIPES_PER_JOB as usize),
        tier1_output_capacity_total,
        max_tier1_output_capacity,
        tier1_segment_capacity_total,
        max_tier1_segment_capacity_per_block: tier1_jobs
            .iter()
            .map(|job| job.segment_capacity as usize)
            .max()
            .unwrap_or(0),
        packet_output_capacity_total: plan.packet_output_capacity_total,
        max_packet_output_capacity,
        codestream_payload_copy_launched_thread_count_total: 0,
        code_block_count: tier1_jobs.len(),
        ..J2kResidentEncodeStageStats::default()
    };

    Ok(super::PacketSubmission {
        command: command_buffer,
        tier1_buffers: [
            coefficient_buffer,
            tier1_job_buffer,
            tier1_output_buffer,
            tier1_status_buffer,
        ],
        recyclable_private_buffers,
        recyclable_shared_buffers,
        gpu_stage_command_buffers,
        classic: super::ClassicPacketResults {
            segment: Some(tier1_segment_buffer),
            raw_pack: classic_tier1_raw_pack_buffer,
            arithmetic_pack: classic_tier1_arithmetic_pack_buffer,
            density: classic_tier1_density_readback,
            symbols: classic_tier1_symbol_plan_readback,
            passes: classic_tier1_pass_plan_readback,
            tokens: classic_tier1_token_emit_readback,
            split_tokens: classic_tier1_split_token_emit_readback,
            gpu_token_pack: classic_gpu_token_pack_used,
        },
        codestream_buffer,
        codestream_offsets: plan.codestream_offsets,
        codestream_capacities: plan.codestream_capacities,
        codestream_status_buffer,
        packet_status_buffer,
        tier1_status_readback,
        packet_buffers,
        stage_stats,
    })
}

#[cfg(target_os = "macos")]
pub(crate) fn submit_lossless_codestream_buffers_from_prepared_classic_batch(
    session: &crate::MetalBackendSession,
    items: Vec<J2kResidentBatchEncodeItem>,
    output_capacity_mode: J2kClassicEncodeOutputCapacityMode,
) -> Result<J2kPendingResidentLosslessCodestreamBatch, Error> {
    if items.is_empty() {
        return Err(Error::MetalKernel {
            message: "J2K Metal resident batch encode requires at least one tile".to_string(),
        });
    }

    let prepared_tiles = prepared_lossless_batch_tiles(items)?;
    with_runtime_for_session(session, |runtime| {
        let profile_stages = metal_profile_stages_enabled();
        let submitted = submit_classic_packet_stages(
            runtime,
            &prepared_tiles,
            output_capacity_mode,
            profile_stages,
        )?;
        submitted.finish(session, prepared_tiles, profile_stages)
    })
}
