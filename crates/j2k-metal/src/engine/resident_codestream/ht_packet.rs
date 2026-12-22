// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;

use super::super::resident_packet_plan::PreparedLosslessBatchTile;

use super::{
    build_resident_batch_packet_plan, copied_recyclable_shared_slice_buffer,
    dispatch_batched_packet_payload_copy, finish_resident_encode_split_command_buffer,
    ht_packet_output_capacity_for_mode, hybrid_stage_signpost, label_command_buffer,
    label_compute_encoder, metal_profile_stages_enabled, new_compute_command_encoder,
    new_shared_buffer, prepare_ht_tier1, prepared_lossless_batch_tiles,
    schedule_resident_tier1_status_readback, size_of, take_recyclable_private_buffer,
    with_runtime_for_session, zeroed_recyclable_shared_buffer, Duration, Error, HtTier1Prepared,
    Instant, J2kBatchedPacketPayloadCopyDispatch, J2kCodestreamAssemblyStatus,
    J2kHtPacketOutputCapacityMode, J2kPacketBlock, J2kPacketEncodeStatus,
    J2kPendingResidentLosslessCodestreamBatch, J2kResidentBatchEncodeItem,
    J2kResidentEncodeGpuStage, J2kResidentEncodeStageStats, J2kResidentPacketBlockParams,
    MetalRuntime, PacketWorkspace, ResidentBatchPacketPlanParams, ResidentPacketBuffers,
    ResidentTier1StatusReadbackRequest, PACKET_PAYLOAD_COPY_STRIPES_PER_JOB,
    SIGNPOST_ENCODE_HYBRID_HT_CODESTREAM_ASSEMBLY_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_HT_PACKETIZATION_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_HT_PACKET_BLOCK_PREP_COMMAND_ENCODE,
    SIGNPOST_ENCODE_HYBRID_HT_PACKET_BUFFER_SETUP, SIGNPOST_ENCODE_HYBRID_HT_PACKET_PLAN,
    SIGNPOST_ENCODE_HYBRID_HT_PAYLOAD_COPY_COMMAND_ENCODE,
};

#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_lines,
    reason = "resident HT packet submission preserves fixed command and resource order"
)]
fn submit_ht_packet_stages(
    runtime: &MetalRuntime,
    prepared_tiles: &[PreparedLosslessBatchTile],
    packet_capacity_mode: J2kHtPacketOutputCapacityMode,
    profile_stages: bool,
) -> Result<super::PacketSubmission, Error> {
    let mut packet_block_prep_duration = Duration::ZERO;
    let mut packetization_duration = Duration::ZERO;
    let mut codestream_assembly_duration = Duration::ZERO;
    let mut ht_buffer_allocation_duration = Duration::ZERO;
    let HtTier1Prepared {
        mut command_buffer,
        coefficient_buffer,
        tier1_jobs,
        tier1_job_count,
        tier1_job_buffer,
        tier1_output_buffer,
        tier1_status_buffer,
        tile_tier1_job_bases,
        tier1_output_capacity_total,
        max_tier1_output_capacity,
        mut recyclable_private_buffers,
        mut recyclable_shared_buffers,
        mut gpu_stage_command_buffers,
        mut ht_table_build_duration,
        ht_block_encode_duration,
    } = prepare_ht_tier1(runtime, prepared_tiles, profile_stages)?;
    let mut ht_table_build_started = profile_stages.then(Instant::now);
    let ht_packet_plan_signpost = hybrid_stage_signpost(SIGNPOST_ENCODE_HYBRID_HT_PACKET_PLAN);
    let plan = build_resident_batch_packet_plan(
        prepared_tiles,
        &tile_tier1_job_bases,
        ResidentBatchPacketPlanParams {
            family_name: "HTJ2K",
            block_coding_mode: 1,
            high_throughput: 1,
            code_block_style: 0x40,
        },
        |_tile_index, tile, header_capacity| {
            ht_packet_output_capacity_for_mode(
                tile.code_blocks.len(),
                header_capacity,
                tile.packet_descriptors.len().max(tile.resolutions.len()),
                tile.codestream,
                packet_capacity_mode,
            )
        },
    )?;

    drop(ht_packet_plan_signpost);
    if let Some(started) = ht_table_build_started.take() {
        ht_table_build_duration = ht_table_build_duration.saturating_add(started.elapsed());
    }
    let ht_buffer_allocation_started = profile_stages.then(Instant::now);
    let ht_packet_buffer_setup_signpost =
        hybrid_stage_signpost(SIGNPOST_ENCODE_HYBRID_HT_PACKET_BUFFER_SETUP);
    let packet_resolution_buffer = copied_recyclable_shared_slice_buffer(
        runtime,
        &plan.packet_resolutions,
        &mut recyclable_shared_buffers,
    )?;
    let packet_subband_buffer = copied_recyclable_shared_slice_buffer(
        runtime,
        &plan.packet_subbands,
        &mut recyclable_shared_buffers,
    )?;
    let resident_block_buffer = copied_recyclable_shared_slice_buffer(
        runtime,
        &plan.resident_blocks,
        &mut recyclable_shared_buffers,
    )?;
    let packet_block_buffer = take_recyclable_private_buffer(
        runtime,
        plan.resident_blocks.len().max(1) * size_of::<J2kPacketBlock>(),
        &mut recyclable_private_buffers,
    )?;
    let packet_descriptor_buffer = copied_recyclable_shared_slice_buffer(
        runtime,
        &plan.packet_descriptors,
        &mut recyclable_shared_buffers,
    )?;
    let state_block_buffer = copied_recyclable_shared_slice_buffer(
        runtime,
        &plan.state_blocks,
        &mut recyclable_shared_buffers,
    )?;
    let workspace =
        PacketWorkspace::allocate(runtime, &mut recyclable_private_buffers, &plan, "HTJ2K")?;
    let packet_job_buffer = copied_recyclable_shared_slice_buffer(
        runtime,
        &plan.packet_jobs,
        &mut recyclable_shared_buffers,
    )?;
    let packet_status_buffer = zeroed_recyclable_shared_buffer(
        runtime,
        plan.packet_jobs.len().max(1) * size_of::<J2kPacketEncodeStatus>(),
        &mut recyclable_shared_buffers,
    )?;
    let codestream_job_buffer = copied_recyclable_shared_slice_buffer(
        runtime,
        &plan.assembly_jobs,
        &mut recyclable_shared_buffers,
    )?;
    let codestream_buffer =
        new_shared_buffer(&runtime.device, plan.codestream_capacity_total.max(1))?;
    let codestream_status_buffer = zeroed_recyclable_shared_buffer(
        runtime,
        plan.assembly_jobs.len() * size_of::<J2kCodestreamAssemblyStatus>(),
        &mut recyclable_shared_buffers,
    )?;
    drop(ht_packet_buffer_setup_signpost);
    if let Some(started) = ht_buffer_allocation_started {
        ht_buffer_allocation_duration = started.elapsed();
    }

    let (resident_block_params, tile_count) =
        plan.resident_dispatch_geometry(tier1_job_count, "HTJ2K")?;
    if plan.resident_blocks.is_empty() {
        label_command_buffer(&command_buffer, "j2k htj2k resident packetization");
    } else {
        let command_encode_started = profile_stages.then(Instant::now);
        let signpost =
            hybrid_stage_signpost(SIGNPOST_ENCODE_HYBRID_HT_PACKET_BLOCK_PREP_COMMAND_ENCODE);
        let encoder = new_compute_command_encoder(&command_buffer)?;
        label_compute_encoder(&encoder, "HTJ2K packet block prep");
        encoder.setComputePipelineState(&runtime.encode()?.packet_block_prepare_resident_ht);
        encoder.set_buffer(0, Some(&resident_block_buffer), 0);
        encoder.set_buffer(1, Some(&tier1_job_buffer), 0);
        encoder.set_buffer(2, Some(&tier1_status_buffer), 0);
        encoder.set_buffer(3, Some(&packet_block_buffer), 0);
        encoder.set_bytes::<J2kResidentPacketBlockParams>(4, &resident_block_params);
        encoder.dispatch_threads(
            j2k_metal_support::mtl_size(plan.resident_blocks.len() as u64, 1, 1),
            j2k_metal_support::mtl_size(
                runtime
                    .encode()?
                    .packet_block_prepare_resident_ht
                    .threadExecutionWidth()
                    .max(1) as u64,
                1,
                1,
            ),
        );
        encoder.endEncoding();
        drop(signpost);
        if let Some(started) = command_encode_started {
            packet_block_prep_duration =
                packet_block_prep_duration.saturating_add(started.elapsed());
        }
        command_buffer = finish_resident_encode_split_command_buffer(
            command_buffer,
            runtime,
            J2kResidentEncodeGpuStage::PacketBlockPrep,
            "j2k htj2k resident packetization",
            &mut gpu_stage_command_buffers,
        )?;
    }
    let command_encode_started = profile_stages.then(Instant::now);
    let signpost = hybrid_stage_signpost(SIGNPOST_ENCODE_HYBRID_HT_PACKETIZATION_COMMAND_ENCODE);
    let encoder = new_compute_command_encoder(&command_buffer)?;
    label_compute_encoder(&encoder, "HTJ2K packetization");
    encoder.setComputePipelineState(&runtime.encode()?.packet_encode_batched);
    encoder.set_buffer(0, Some(&packet_resolution_buffer), 0);
    encoder.set_buffer(1, Some(&packet_subband_buffer), 0);
    encoder.set_buffer(2, Some(&packet_block_buffer), 0);
    encoder.set_buffer(3, Some(&tier1_output_buffer), 0);
    encoder.set_buffer(4, Some(&codestream_buffer), 0);
    encoder.set_buffer(5, Some(&workspace.header), 0);
    encoder.set_buffer(6, Some(&workspace.scratch), 0);
    encoder.set_buffer(7, Some(&packet_job_buffer), 0);
    encoder.set_buffer(8, Some(&packet_status_buffer), 0);
    encoder.set_buffer(9, Some(&packet_descriptor_buffer), 0);
    encoder.set_buffer(10, Some(&state_block_buffer), 0);
    encoder.set_buffer(11, Some(&workspace.payload_copy_jobs), 0);
    encoder.dispatch_threads(
        j2k_metal_support::mtl_size(tile_count, 1, 1),
        j2k_metal_support::mtl_size(
            runtime
                .encode()?
                .packet_encode_batched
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
    command_buffer = finish_resident_encode_split_command_buffer(
        command_buffer,
        runtime,
        J2kResidentEncodeGpuStage::Packetization,
        "j2k htj2k resident packet payload copy",
        &mut gpu_stage_command_buffers,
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
            label: "HTJ2K packetization payload copy",
            signpost_name: SIGNPOST_ENCODE_HYBRID_HT_PAYLOAD_COPY_COMMAND_ENCODE,
        },
    )?;
    if packet_payload_copy_dispatched {
        command_buffer = finish_resident_encode_split_command_buffer(
            command_buffer,
            runtime,
            J2kResidentEncodeGpuStage::PacketPayloadCopy,
            "j2k htj2k resident codestream assembly",
            &mut gpu_stage_command_buffers,
        )?;
    } else {
        label_command_buffer(&command_buffer, "j2k htj2k resident codestream assembly");
    }

    let command_encode_started = profile_stages.then(Instant::now);
    let signpost =
        hybrid_stage_signpost(SIGNPOST_ENCODE_HYBRID_HT_CODESTREAM_ASSEMBLY_COMMAND_ENCODE);
    super::assemble_codestreams(
        runtime,
        &command_buffer,
        "HTJ2K codestream assembly",
        tile_count,
        &super::AssemblyBuffers {
            codestream: &codestream_buffer,
            packet_status: &packet_status_buffer,
            jobs: &codestream_job_buffer,
            status: &codestream_status_buffer,
            packet_blocks: &packet_block_buffer,
            packet_jobs: &packet_job_buffer,
        },
    )?;
    drop(signpost);
    let max_packet_output_capacity = plan.max_packet_output_capacity("HTJ2K")?;
    command_buffer = finish_resident_encode_split_command_buffer(
        command_buffer,
        runtime,
        J2kResidentEncodeGpuStage::CodestreamAssembly,
        "j2k htj2k resident result readback",
        &mut gpu_stage_command_buffers,
    )?;
    if let Some(started) = command_encode_started {
        codestream_assembly_duration =
            codestream_assembly_duration.saturating_add(started.elapsed());
    }
    let tier1_status_readback = schedule_resident_tier1_status_readback(
        ResidentTier1StatusReadbackRequest::high_throughput(
            runtime,
            &command_buffer,
            &tier1_status_buffer,
            tier1_jobs.len(),
            profile_stages,
        ),
    )?;
    command_buffer.commit();

    let packet_job_count = plan.packet_jobs.len();
    let packet_buffers = ResidentPacketBuffers {
        packet_resolution: packet_resolution_buffer,
        packet_subband: packet_subband_buffer,
        resident_block: resident_block_buffer,
        packet_block: Some(packet_block_buffer),
        packet_descriptor: packet_descriptor_buffer,
        state_block: state_block_buffer,
        workspace,
        packet_job: packet_job_buffer,
        codestream_job: codestream_job_buffer,
    };

    let stage_stats = J2kResidentEncodeStageStats {
        ht_buffer_allocation_duration,
        ht_table_build_duration,
        ht_block_encode_duration,
        packet_block_prep_duration,
        packetization_duration,
        codestream_assembly_duration,
        ht_command_encode_duration: ht_block_encode_duration
            .saturating_add(packet_block_prep_duration)
            .saturating_add(packetization_duration)
            .saturating_add(codestream_assembly_duration),
        packet_payload_copy_job_capacity_total: plan.packet_payload_copy_job_capacity_total,
        max_packet_payload_copy_jobs_per_tile: plan.max_payload_copy_jobs_per_tile,
        packet_payload_copy_launched_stripe_count_total: packet_job_count
            .saturating_mul(plan.max_payload_copy_jobs_per_tile)
            .saturating_mul(PACKET_PAYLOAD_COPY_STRIPES_PER_JOB as usize),
        tier1_output_capacity_total,
        max_tier1_output_capacity,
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
        classic: super::ClassicPacketResults::default(),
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
pub(crate) fn submit_lossless_codestream_buffers_from_prepared_ht_batch(
    session: &crate::MetalBackendSession,
    items: Vec<J2kResidentBatchEncodeItem>,
    packet_capacity_mode: J2kHtPacketOutputCapacityMode,
) -> Result<J2kPendingResidentLosslessCodestreamBatch, Error> {
    if items.is_empty() {
        return Err(Error::MetalKernel {
            message: "HTJ2K Metal resident batch encode requires at least one tile".to_string(),
        });
    }

    let prepared_tiles = prepared_lossless_batch_tiles(items)?;
    with_runtime_for_session(session, |runtime| {
        let profile_stages = metal_profile_stages_enabled();
        let submitted = submit_ht_packet_stages(
            runtime,
            &prepared_tiles,
            packet_capacity_mode,
            profile_stages,
        )?;
        submitted.finish(session, prepared_tiles, profile_stages)
    })
}
