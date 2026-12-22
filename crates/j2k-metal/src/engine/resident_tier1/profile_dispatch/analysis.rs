// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;

use super::super::{
    classic_encode_code_blocks_pipeline_kind, label_compute_encoder,
    metal_profile_classic_tier1_arithmetic_pack_enabled,
    metal_profile_classic_tier1_density_enabled, metal_profile_classic_tier1_pass_plan_enabled,
    metal_profile_classic_tier1_raw_pack_enabled, metal_profile_classic_tier1_symbol_plan_enabled,
    metal_profile_classic_tier1_token_emit_enabled, new_compute_command_encoder,
    new_private_buffer, new_shared_buffer, size_of, Buffer, CommandBufferRef, Error,
    J2kClassicEncodeBatchJob, J2kClassicEncodePipelineKind, J2kClassicTier1DensityCounters,
    J2kClassicTier1PassPlanCounters, J2kClassicTier1SymbolPlanCounters,
    J2kResidentClassicTier1DensityReadback, J2kResidentClassicTier1PassPlanReadback,
    J2kResidentClassicTier1SymbolPlanReadback, J2kResidentClassicTier1TokenEmitReadback,
    MetalRuntime, CLASSIC_TIER1_TOKEN_ARENA_BYTES, CLASSIC_TIER1_TOKEN_SEGMENT_CAPACITY,
};

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_density_profile(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    tier1_jobs: &[J2kClassicEncodeBatchJob],
) -> Result<Option<J2kResidentClassicTier1DensityReadback>, Error> {
    if !profile_enabled(
        tier1_jobs,
        metal_profile_classic_tier1_density_enabled(),
        "density",
    )? {
        return Ok(None);
    }

    let counter_buffer = profile_counter_buffer::<J2kClassicTier1DensityCounters>(
        runtime,
        tier1_jobs.len(),
        "density",
    )?;
    let job_count = profile_job_count(tier1_jobs.len(), "density")?;
    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, "J2K classic Tier-1 density profile");
    dispatch_profile_jobs(
        &encoder,
        &runtime.profile()?.density,
        coefficient_buffer,
        tier1_job_buffer,
        &counter_buffer,
        job_count,
    );
    Ok(Some(J2kResidentClassicTier1DensityReadback {
        buffer: counter_buffer,
        count: tier1_jobs.len(),
    }))
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_raw_pack_profile(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    tier1_jobs: &[J2kClassicEncodeBatchJob],
    tier1_output_capacity_total: usize,
) -> Result<Option<Buffer>, Error> {
    if !profile_enabled(
        tier1_jobs,
        metal_profile_classic_tier1_raw_pack_enabled(),
        "raw-pack",
    )? {
        return Ok(None);
    }

    let raw_output_buffer =
        new_private_buffer(&runtime.device, tier1_output_capacity_total.max(1))?;
    let job_count = profile_job_count(tier1_jobs.len(), "raw-pack")?;
    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, "J2K classic Tier-1 raw-pack profile");
    dispatch_profile_jobs(
        &encoder,
        &runtime.profile()?.raw_pack,
        coefficient_buffer,
        tier1_job_buffer,
        &raw_output_buffer,
        job_count,
    );
    Ok(Some(raw_output_buffer))
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_arithmetic_pack_profile(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    tier1_jobs: &[J2kClassicEncodeBatchJob],
    tier1_output_capacity_total: usize,
) -> Result<Option<Buffer>, Error> {
    if !profile_enabled(
        tier1_jobs,
        metal_profile_classic_tier1_arithmetic_pack_enabled(),
        "arithmetic-pack",
    )? {
        return Ok(None);
    }

    let arithmetic_output_buffer =
        new_private_buffer(&runtime.device, tier1_output_capacity_total.max(1))?;
    let job_count = profile_job_count(tier1_jobs.len(), "arithmetic-pack")?;
    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, "J2K classic Tier-1 arithmetic-pack profile");
    dispatch_profile_jobs(
        &encoder,
        &runtime.profile()?.arithmetic_pack,
        coefficient_buffer,
        tier1_job_buffer,
        &arithmetic_output_buffer,
        job_count,
    );
    Ok(Some(arithmetic_output_buffer))
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_symbol_plan_profile(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    tier1_jobs: &[J2kClassicEncodeBatchJob],
) -> Result<Option<J2kResidentClassicTier1SymbolPlanReadback>, Error> {
    if !profile_enabled(
        tier1_jobs,
        metal_profile_classic_tier1_symbol_plan_enabled(),
        "symbol-plan",
    )? {
        return Ok(None);
    }

    let counter_buffer = profile_counter_buffer::<J2kClassicTier1SymbolPlanCounters>(
        runtime,
        tier1_jobs.len(),
        "symbol",
    )?;
    let job_count = profile_job_count(tier1_jobs.len(), "symbol-plan")?;
    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, "J2K classic Tier-1 symbol plan");
    dispatch_profile_jobs(
        &encoder,
        &runtime.profile()?.symbol_plan,
        coefficient_buffer,
        tier1_job_buffer,
        &counter_buffer,
        job_count,
    );
    Ok(Some(J2kResidentClassicTier1SymbolPlanReadback {
        buffer: counter_buffer,
        count: tier1_jobs.len(),
    }))
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_pass_plan_profile(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    tier1_jobs: &[J2kClassicEncodeBatchJob],
) -> Result<Option<J2kResidentClassicTier1PassPlanReadback>, Error> {
    if !profile_enabled(
        tier1_jobs,
        metal_profile_classic_tier1_pass_plan_enabled(),
        "pass-plan",
    )? {
        return Ok(None);
    }

    let counter_buffer = profile_counter_buffer::<J2kClassicTier1PassPlanCounters>(
        runtime,
        tier1_jobs.len(),
        "pass",
    )?;
    let job_count = profile_job_count(tier1_jobs.len(), "pass-plan")?;
    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, "J2K classic Tier-1 pass plan");
    dispatch_profile_jobs(
        &encoder,
        &runtime.profile()?.pass_plan,
        coefficient_buffer,
        tier1_job_buffer,
        &counter_buffer,
        job_count,
    );
    Ok(Some(J2kResidentClassicTier1PassPlanReadback {
        buffer: counter_buffer,
        count: tier1_jobs.len(),
    }))
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_token_emit_profile(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    tier1_jobs: &[J2kClassicEncodeBatchJob],
) -> Result<Option<J2kResidentClassicTier1TokenEmitReadback>, Error> {
    if !profile_enabled(
        tier1_jobs,
        metal_profile_classic_tier1_token_emit_enabled(),
        "token-emitter",
    )? {
        return Ok(None);
    }

    let counter_buffer = profile_counter_buffer::<J2kClassicTier1SymbolPlanCounters>(
        runtime,
        tier1_jobs.len(),
        "token",
    )?;
    let buffers = super::tokens::emit_tokens(
        runtime,
        command_buffer,
        coefficient_buffer,
        tier1_job_buffer,
        tier1_jobs.len(),
        counter_buffer,
        |bytes| new_shared_buffer(&runtime.device, bytes),
    )?;
    Ok(Some(J2kResidentClassicTier1TokenEmitReadback {
        counter_buffer: buffers.counter_buffer,
        token_buffer: Some(buffers.token_buffer),
        segment_buffer: Some(buffers.segment_buffer),
        token_stride_bytes: CLASSIC_TIER1_TOKEN_ARENA_BYTES,
        token_segment_stride: CLASSIC_TIER1_TOKEN_SEGMENT_CAPACITY,
        count: tier1_jobs.len(),
    }))
}

fn profile_enabled(
    jobs: &[J2kClassicEncodeBatchJob],
    enabled: bool,
    stage: &str,
) -> Result<bool, Error> {
    if !enabled || jobs.is_empty() {
        return Ok(false);
    }
    if classic_encode_code_blocks_pipeline_kind(jobs) != J2kClassicEncodePipelineKind::BypassU16_32
    {
        return Err(Error::MetalKernel {
            message: format!(
                "J2K Metal classic Tier-1 {stage} profiling currently supports only bypass_u16_32 resident jobs"
            ),
        });
    }
    Ok(true)
}

fn profile_counter_buffer<T>(
    runtime: &MetalRuntime,
    count: usize,
    stage: &str,
) -> Result<Buffer, Error> {
    let bytes = count
        .max(1)
        .checked_mul(size_of::<T>())
        .ok_or_else(|| Error::MetalKernel {
            message: format!("J2K Metal classic Tier-1 {stage} counter size overflow"),
        })?;
    new_shared_buffer(&runtime.device, bytes)
}

fn profile_job_count(count: usize, stage: &str) -> Result<u32, Error> {
    u32::try_from(count).map_err(|_| Error::MetalKernel {
        message: format!("J2K Metal classic Tier-1 {stage} job count exceeds u32"),
    })
}

fn dispatch_profile_jobs(
    encoder: &crate::metal_types::ComputeCommandEncoderRef,
    pipeline: &crate::metal_types::ComputePipelineState,
    coefficients: &Buffer,
    jobs: &Buffer,
    output: &Buffer,
    count: u32,
) {
    encoder.setComputePipelineState(pipeline);
    encoder.set_buffer(0, Some(coefficients), 0);
    encoder.set_buffer(1, Some(jobs), 0);
    encoder.set_buffer(2, Some(output), 0);
    encoder.set_bytes::<u32>(3, &count);
    j2k_metal_support::dispatch_1d_pipeline(encoder, pipeline, u64::from(count));
    encoder.endEncoding();
}
