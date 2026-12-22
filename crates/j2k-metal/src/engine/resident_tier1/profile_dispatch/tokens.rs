// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;

#[cfg(test)]
use super::super::test_counters;
use super::super::{
    classic_tier1_gpu_token_pack_supported, dispatch_1d_pipeline, label_compute_encoder,
    metal_profile_classic_tier1_split_token_emit_enabled,
    metal_profile_classic_tier1_token_pack_enabled, new_blit_command_encoder,
    new_compute_command_encoder, new_shared_buffer, size_of, take_recyclable_private_buffer,
    Buffer, CommandBufferRef, Error, J2kClassicEncodeBatchJob, J2kClassicTier1SymbolPlanCounters,
    J2kClassicTier1TokenSegment, J2kResidentClassicTier1GpuTokenBuffers,
    J2kResidentClassicTier1SplitTokenBuffers, J2kResidentClassicTier1TokenEmitReadback,
    MetalRuntime, CLASSIC_TIER1_MQ_BYTE_TOKEN_ARENA_BYTES, CLASSIC_TIER1_TOKEN_ARENA_BYTES,
    CLASSIC_TIER1_TOKEN_SEGMENT_CAPACITY,
};

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_split_token_emit_for_cpu_pack(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    tier1_jobs: &[J2kClassicEncodeBatchJob],
) -> Result<J2kResidentClassicTier1SplitTokenBuffers, Error> {
    if !classic_tier1_gpu_token_pack_supported(tier1_jobs) {
        return Err(Error::MetalKernel {
            message: "J2K Metal classic split-token route currently supports only bypass_u16_32 resident jobs".to_string(),
        });
    }

    dispatch_split_tokens(
        runtime,
        command_buffer,
        coefficient_buffer,
        tier1_job_buffer,
        tier1_jobs.len(),
        SplitTokenStorage::Cpu,
    )
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_split_token_emit_profile(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    tier1_jobs: &[J2kClassicEncodeBatchJob],
) -> Result<Option<J2kResidentClassicTier1SplitTokenBuffers>, Error> {
    if !metal_profile_classic_tier1_split_token_emit_enabled() || tier1_jobs.is_empty() {
        return Ok(None);
    }
    dispatch_classic_tier1_split_token_emit_for_cpu_pack(
        runtime,
        command_buffer,
        coefficient_buffer,
        tier1_job_buffer,
        tier1_jobs,
    )
    .map(Some)
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_split_token_emit_for_gpu_pack(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    tier1_jobs: &[J2kClassicEncodeBatchJob],
    recyclable_private_buffers: &mut Vec<crate::buffer_pool::PooledBuffer>,
    use_mq_byte_emit: bool,
) -> Result<J2kResidentClassicTier1SplitTokenBuffers, Error> {
    if !classic_tier1_gpu_token_pack_supported(tier1_jobs) {
        return Err(Error::MetalKernel {
            message: "J2K Metal classic split GPU token-pack route currently supports only bypass_u16_32 resident jobs".to_string(),
        });
    }
    #[cfg(test)]
    if use_mq_byte_emit {
        test_counters::record_classic_split_mq_byte_gpu_token_pack_dispatch();
    }

    dispatch_split_tokens(
        runtime,
        command_buffer,
        coefficient_buffer,
        tier1_job_buffer,
        tier1_jobs.len(),
        SplitTokenStorage::Gpu {
            pool: recyclable_private_buffers,
            mq_bytes: use_mq_byte_emit,
        },
    )
}

enum SplitTokenStorage<'a> {
    Cpu,
    Gpu {
        pool: &'a mut Vec<crate::buffer_pool::PooledBuffer>,
        mq_bytes: bool,
    },
}

fn dispatch_split_tokens(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    count: usize,
    mut storage: SplitTokenStorage<'_>,
) -> Result<J2kResidentClassicTier1SplitTokenBuffers, Error> {
    let (stage, counter_name) = match storage {
        SplitTokenStorage::Cpu => ("split-token", "counter"),
        SplitTokenStorage::Gpu { .. } => ("split GPU token", "counter buffer"),
    };
    let use_mq_byte_emit = matches!(storage, SplitTokenStorage::Gpu { mq_bytes: true, .. });
    let mq_stride = if use_mq_byte_emit {
        CLASSIC_TIER1_MQ_BYTE_TOKEN_ARENA_BYTES
    } else {
        CLASSIC_TIER1_TOKEN_ARENA_BYTES
    };
    let mut allocate = |stride: usize, name: &str| {
        let bytes = count
            .max(1)
            .checked_mul(stride)
            .ok_or_else(|| Error::MetalKernel {
                message: format!("J2K Metal classic {stage} {name} size overflow"),
            })?;
        match &mut storage {
            SplitTokenStorage::Cpu => new_shared_buffer(&runtime.device, bytes),
            SplitTokenStorage::Gpu { pool, .. } => {
                take_recyclable_private_buffer(runtime, bytes, pool)
            }
        }
    };
    let counter_buffer = allocate(size_of::<J2kClassicTier1SymbolPlanCounters>(), counter_name)?;
    let mq_token_buffer = allocate(mq_stride, "MQ buffer")?;
    let raw_token_buffer = allocate(CLASSIC_TIER1_TOKEN_ARENA_BYTES, "raw buffer")?;
    let segment_buffer = allocate(
        CLASSIC_TIER1_TOKEN_SEGMENT_CAPACITY * size_of::<J2kClassicTier1TokenSegment>(),
        "segment buffer",
    )?;
    let as_u32 = |value, name| {
        u32::try_from(value).map_err(|_| Error::MetalKernel {
            message: format!("J2K Metal classic {stage} {name} exceeds u32"),
        })
    };
    let job_count = as_u32(count, "job count")?;
    let mq_token_stride_bytes = as_u32(mq_stride, "MQ arena stride")?;
    let raw_token_stride_bytes = as_u32(CLASSIC_TIER1_TOKEN_ARENA_BYTES, "raw arena stride")?;
    let token_segment_stride = as_u32(CLASSIC_TIER1_TOKEN_SEGMENT_CAPACITY, "segment stride")?;
    let emit_pipeline = if use_mq_byte_emit {
        &runtime.profile()?.split_mq_byte_token_emit
    } else {
        &runtime.profile()?.split_token_emit
    };

    let encoder = new_compute_command_encoder(command_buffer)?;
    if use_mq_byte_emit {
        label_compute_encoder(&encoder, "J2K classic Tier-1 split MQ-byte token emit");
    } else {
        label_compute_encoder(&encoder, "J2K classic Tier-1 split token emit");
    }
    encoder.setComputePipelineState(emit_pipeline);
    encoder.set_buffer(0, Some(coefficient_buffer), 0);
    encoder.set_buffer(1, Some(tier1_job_buffer), 0);
    encoder.set_buffer(2, Some(&counter_buffer), 0);
    encoder.set_buffer(3, Some(&mq_token_buffer), 0);
    encoder.set_buffer(4, Some(&raw_token_buffer), 0);
    encoder.set_buffer(5, Some(&segment_buffer), 0);
    encoder.set_bytes::<u32>(6, &mq_token_stride_bytes);
    encoder.set_bytes::<u32>(7, &raw_token_stride_bytes);
    encoder.set_bytes::<u32>(8, &token_segment_stride);
    encoder.set_bytes::<u32>(9, &job_count);
    dispatch_1d_pipeline(&encoder, emit_pipeline, u64::from(job_count));
    encoder.endEncoding();

    Ok(J2kResidentClassicTier1SplitTokenBuffers {
        counter_buffer,
        mq_token_buffer,
        raw_token_buffer,
        segment_buffer,
        job_count,
        mq_token_stride_bytes,
        raw_token_stride_bytes,
        token_segment_stride,
    })
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_token_emit_for_gpu_pack(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    tier1_jobs: &[J2kClassicEncodeBatchJob],
    recyclable_private_buffers: &mut Vec<crate::buffer_pool::PooledBuffer>,
) -> Result<J2kResidentClassicTier1GpuTokenBuffers, Error> {
    if !classic_tier1_gpu_token_pack_supported(tier1_jobs) {
        return Err(Error::MetalKernel {
            message: "J2K Metal classic GPU token-pack route currently supports only bypass_u16_32 resident jobs".to_string(),
        });
    }

    let counter_buffer = take_recyclable_private_buffer(
        runtime,
        tier1_jobs
            .len()
            .max(1)
            .checked_mul(size_of::<J2kClassicTier1SymbolPlanCounters>())
            .ok_or_else(|| Error::MetalKernel {
                message: "J2K Metal classic Tier-1 token counter buffer size overflow".to_string(),
            })?,
        recyclable_private_buffers,
    )?;
    emit_tokens(
        runtime,
        command_buffer,
        coefficient_buffer,
        tier1_job_buffer,
        tier1_jobs.len(),
        counter_buffer,
        |bytes| take_recyclable_private_buffer(runtime, bytes, recyclable_private_buffers),
    )
}

pub(super) fn emit_tokens(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    coefficient_buffer: &Buffer,
    tier1_job_buffer: &Buffer,
    count: usize,
    counter_buffer: Buffer,
    mut allocate: impl FnMut(usize) -> Result<Buffer, Error>,
) -> Result<J2kResidentClassicTier1GpuTokenBuffers, Error> {
    let token_buffer_len = count
        .max(1)
        .checked_mul(CLASSIC_TIER1_TOKEN_ARENA_BYTES)
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K Metal classic Tier-1 token buffer size overflow".to_string(),
        })?;
    let token_buffer = allocate(token_buffer_len)?;
    let segment_buffer_len = count
        .max(1)
        .checked_mul(CLASSIC_TIER1_TOKEN_SEGMENT_CAPACITY)
        .and_then(|count| count.checked_mul(size_of::<J2kClassicTier1TokenSegment>()))
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K Metal classic Tier-1 token segment buffer size overflow".to_string(),
        })?;
    let segment_buffer = allocate(segment_buffer_len)?;
    let job_count = u32::try_from(count).map_err(|_| Error::MetalKernel {
        message: "J2K Metal classic Tier-1 token-emitter job count exceeds u32".to_string(),
    })?;
    let token_stride_bytes =
        u32::try_from(CLASSIC_TIER1_TOKEN_ARENA_BYTES).map_err(|_| Error::MetalKernel {
            message: "J2K Metal classic Tier-1 token arena stride exceeds u32".to_string(),
        })?;
    let token_segment_stride =
        u32::try_from(CLASSIC_TIER1_TOKEN_SEGMENT_CAPACITY).map_err(|_| Error::MetalKernel {
            message: "J2K Metal classic Tier-1 token segment stride exceeds u32".to_string(),
        })?;

    let encoder = new_compute_command_encoder(command_buffer)?;
    label_compute_encoder(&encoder, "J2K classic Tier-1 token emit");
    encoder.setComputePipelineState(&runtime.profile()?.token_emit);
    encoder.set_buffer(0, Some(coefficient_buffer), 0);
    encoder.set_buffer(1, Some(tier1_job_buffer), 0);
    encoder.set_buffer(2, Some(&counter_buffer), 0);
    encoder.set_buffer(3, Some(&token_buffer), 0);
    encoder.set_buffer(4, Some(&segment_buffer), 0);
    encoder.set_bytes::<u32>(5, &token_stride_bytes);
    encoder.set_bytes::<u32>(6, &token_segment_stride);
    encoder.set_bytes::<u32>(7, &job_count);
    encoder.dispatch_threads(
        j2k_metal_support::mtl_size(u64::from(job_count), 1, 1),
        j2k_metal_support::mtl_size(
            runtime.profile()?.token_emit.threadExecutionWidth().max(1) as u64,
            1,
            1,
        ),
    );
    encoder.endEncoding();

    Ok(J2kResidentClassicTier1GpuTokenBuffers {
        counter_buffer,
        token_buffer,
        segment_buffer,
        job_count,
        token_stride_bytes,
        token_segment_stride,
    })
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
enum ClassicTier1TokenPackBuffers<'a> {
    Combined(&'a J2kResidentClassicTier1GpuTokenBuffers),
    Split(&'a J2kResidentClassicTier1SplitTokenBuffers),
}

#[cfg(target_os = "macos")]
fn dispatch_classic_tier1_token_pack_from_buffers(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    tier1_job_buffer: &Buffer,
    token_buffers: ClassicTier1TokenPackBuffers<'_>,
    tier1_output_buffer: &Buffer,
    tier1_status_buffer: &Buffer,
    tier1_segment_buffer: &Buffer,
) -> Result<(), Error> {
    #[cfg(test)]
    test_counters::record_classic_gpu_token_pack_dispatch();

    let encoder = new_compute_command_encoder(command_buffer)?;
    let (pipeline, job_count) = match token_buffers {
        ClassicTier1TokenPackBuffers::Combined(token_buffers) => {
            let pipeline = &runtime.profile()?.token_pack;
            label_compute_encoder(&encoder, "J2K classic Tier-1 token pack");
            encoder.setComputePipelineState(pipeline);
            encoder.set_buffer(0, Some(tier1_job_buffer), 0);
            encoder.set_buffer(1, Some(&token_buffers.counter_buffer), 0);
            encoder.set_buffer(2, Some(&token_buffers.token_buffer), 0);
            encoder.set_buffer(3, Some(&token_buffers.segment_buffer), 0);
            encoder.set_buffer(4, Some(tier1_output_buffer), 0);
            encoder.set_buffer(5, Some(tier1_status_buffer), 0);
            encoder.set_buffer(6, Some(tier1_segment_buffer), 0);
            encoder.set_bytes::<u32>(7, &token_buffers.token_stride_bytes);
            encoder.set_bytes::<u32>(8, &token_buffers.token_segment_stride);
            encoder.set_bytes::<u32>(9, &token_buffers.job_count);
            (pipeline, token_buffers.job_count)
        }
        ClassicTier1TokenPackBuffers::Split(token_buffers) => {
            let pipeline = &runtime.profile()?.split_token_pack;
            label_compute_encoder(&encoder, "J2K classic Tier-1 split token pack");
            encoder.setComputePipelineState(pipeline);
            encoder.set_buffer(0, Some(tier1_job_buffer), 0);
            encoder.set_buffer(1, Some(&token_buffers.counter_buffer), 0);
            encoder.set_buffer(2, Some(&token_buffers.mq_token_buffer), 0);
            encoder.set_buffer(3, Some(&token_buffers.raw_token_buffer), 0);
            encoder.set_buffer(4, Some(&token_buffers.segment_buffer), 0);
            encoder.set_buffer(5, Some(tier1_output_buffer), 0);
            encoder.set_buffer(6, Some(tier1_status_buffer), 0);
            encoder.set_buffer(7, Some(tier1_segment_buffer), 0);
            encoder.set_bytes::<u32>(8, &token_buffers.mq_token_stride_bytes);
            encoder.set_bytes::<u32>(9, &token_buffers.raw_token_stride_bytes);
            encoder.set_bytes::<u32>(10, &token_buffers.token_segment_stride);
            encoder.set_bytes::<u32>(11, &token_buffers.job_count);
            (pipeline, token_buffers.job_count)
        }
    };
    encoder.dispatch_threads(
        j2k_metal_support::mtl_size(u64::from(job_count), 1, 1),
        j2k_metal_support::mtl_size(pipeline.threadExecutionWidth().max(1) as u64, 1, 1),
    );
    encoder.endEncoding();
    Ok(())
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_token_pack_from_gpu_tokens(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    tier1_job_buffer: &Buffer,
    token_buffers: &J2kResidentClassicTier1GpuTokenBuffers,
    tier1_output_buffer: &Buffer,
    tier1_status_buffer: &Buffer,
    tier1_segment_buffer: &Buffer,
) -> Result<(), Error> {
    dispatch_classic_tier1_token_pack_from_buffers(
        runtime,
        command_buffer,
        tier1_job_buffer,
        ClassicTier1TokenPackBuffers::Combined(token_buffers),
        tier1_output_buffer,
        tier1_status_buffer,
        tier1_segment_buffer,
    )
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn dispatch_classic_tier1_split_token_pack_from_gpu_tokens(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    tier1_job_buffer: &Buffer,
    token_buffers: &J2kResidentClassicTier1SplitTokenBuffers,
    tier1_output_buffer: &Buffer,
    tier1_status_buffer: &Buffer,
    tier1_segment_buffer: &Buffer,
) -> Result<(), Error> {
    dispatch_classic_tier1_token_pack_from_buffers(
        runtime,
        command_buffer,
        tier1_job_buffer,
        ClassicTier1TokenPackBuffers::Split(token_buffers),
        tier1_output_buffer,
        tier1_status_buffer,
        tier1_segment_buffer,
    )
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn schedule_classic_tier1_gpu_token_pack_readback(
    runtime: &MetalRuntime,
    command_buffer: &CommandBufferRef,
    token_buffers: &J2kResidentClassicTier1GpuTokenBuffers,
    profile_stages: bool,
) -> Result<Option<J2kResidentClassicTier1TokenEmitReadback>, Error> {
    if !profile_stages || token_buffers.job_count == 0 {
        return Ok(None);
    }

    let count = usize::try_from(token_buffers.job_count).map_err(|_| Error::MetalKernel {
        message: "J2K Metal classic GPU token-pack readback job count exceeds usize".to_string(),
    })?;
    let token_stride_bytes =
        usize::try_from(token_buffers.token_stride_bytes).map_err(|_| Error::MetalKernel {
            message: "J2K Metal classic GPU token-pack token stride exceeds usize".to_string(),
        })?;
    let token_segment_stride =
        usize::try_from(token_buffers.token_segment_stride).map_err(|_| Error::MetalKernel {
            message: "J2K Metal classic GPU token-pack segment stride exceeds usize".to_string(),
        })?;
    let counter_byte_len = count
        .checked_mul(size_of::<J2kClassicTier1SymbolPlanCounters>())
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K Metal classic GPU token-pack counter readback size overflow".to_string(),
        })?;
    let counter_readback = new_shared_buffer(&runtime.device, counter_byte_len.max(1))?;

    let copy_token_payloads = metal_profile_classic_tier1_token_pack_enabled();
    let (token_readback, token_byte_len) = if copy_token_payloads {
        let byte_len = count
            .checked_mul(token_stride_bytes)
            .ok_or_else(|| Error::MetalKernel {
                message: "J2K Metal classic GPU token-pack token readback size overflow"
                    .to_string(),
            })?;
        (
            Some(new_shared_buffer(&runtime.device, byte_len.max(1))?),
            byte_len,
        )
    } else {
        (None, 0)
    };
    let (segment_readback, segment_byte_len) = if copy_token_payloads {
        let byte_len = count
            .checked_mul(token_segment_stride)
            .and_then(|segment_count| {
                segment_count.checked_mul(size_of::<J2kClassicTier1TokenSegment>())
            })
            .ok_or_else(|| Error::MetalKernel {
                message: "J2K Metal classic GPU token-pack segment readback size overflow"
                    .to_string(),
            })?;
        (
            Some(new_shared_buffer(&runtime.device, byte_len.max(1))?),
            byte_len,
        )
    } else {
        (None, 0)
    };

    let blit = new_blit_command_encoder(command_buffer)?;
    blit.copy_from_buffer(
        &token_buffers.counter_buffer,
        0,
        &counter_readback,
        0,
        counter_byte_len as u64,
    )?;
    if let Some(token_readback) = token_readback.as_ref() {
        blit.copy_from_buffer(
            &token_buffers.token_buffer,
            0,
            token_readback,
            0,
            token_byte_len as u64,
        )?;
    }
    if let Some(segment_readback) = segment_readback.as_ref() {
        blit.copy_from_buffer(
            &token_buffers.segment_buffer,
            0,
            segment_readback,
            0,
            segment_byte_len as u64,
        )?;
    }
    blit.endEncoding();

    Ok(Some(J2kResidentClassicTier1TokenEmitReadback {
        counter_buffer: counter_readback,
        token_buffer: token_readback,
        segment_buffer: segment_readback,
        token_stride_bytes,
        token_segment_stride,
        count,
    }))
}
