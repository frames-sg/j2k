// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k::{
    EncodedHtJ2kCodeBlock, EncodedHtJ2kCodeBlockSet, J2kEncodeStageError, J2kHtCodeBlockEncodeJob,
    J2kHtCodeBlockSetEncodeJob, J2kHtSubbandEncodeJob, J2kResidentHtj2kTileEncodeJob,
};
use j2k_cuda_j2k_engine::{
    CudaHtj2kEncodeCodeBlockJob, CudaHtj2kEncodeCodeBlockRegionJob, CudaHtj2kEncodeResources,
    CudaHtj2kEncodeTables, CudaJ2kQuantizeJob, CudaJ2kQuantizeSubbandRegionJob,
};
use j2k_cuda_runtime::{CudaBufferPool, CudaContext, CudaDeviceBuffer};

use crate::allocation::{try_vec_push, try_vec_with_capacity, HostPhaseBudget};
use crate::encode::stage_error::{arithmetic_overflow, runtime_error, CudaStageResult};

use super::super::{time_cuda_stage, CudaEncodeStageTimings};
use super::htj2k_allocation_error;
use super::types::{
    CudaEncodedHtSubband, CudaEncodedHtj2kSubband, CudaHtj2kEncodeRuntime,
    CudaHtj2kTileEncodeStats, CudaTileSubbandKind, CudaTileSubbandRegion,
};

#[cfg(feature = "cuda-runtime")]
pub(in crate::encode) fn cuda_encode_ht_code_block(
    context: &CudaContext,
    resources: &CudaHtj2kEncodeResources,
    job: J2kHtCodeBlockEncodeJob<'_>,
) -> CudaStageResult<j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlocks> {
    encode_sets(
        context,
        resources,
        &mut core::iter::once(down_to_bitplane_0(&job)),
        (1, job.coefficients.len()),
        "encode CUDA HTJ2K code block",
    )
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::encode) fn cuda_encode_ht_code_blocks(
    context: &CudaContext,
    resources: &CudaHtj2kEncodeResources,
    jobs: &[J2kHtCodeBlockEncodeJob<'_>],
) -> CudaStageResult<j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlocks> {
    let coefficients = coefficient_count(jobs.iter().map(|job| job.coefficients))?;
    encode_sets(
        context,
        resources,
        &mut jobs.iter().map(down_to_bitplane_0),
        (jobs.len(), coefficients),
        "encode CUDA HTJ2K code-block batch",
    )
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::encode) fn cuda_encode_ht_code_block_sets(
    context: &CudaContext,
    resources: &CudaHtj2kEncodeResources,
    jobs: &[J2kHtCodeBlockSetEncodeJob<'_>],
) -> CudaStageResult<Option<j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlocks>> {
    let supported = |job: &J2kHtCodeBlockSetEncodeJob<'_>| {
        let passes = (job.cleanup_bitplane, job.target_coding_passes);
        matches!(passes, (0, 1) | (1, 2) | (1 | 2, 3))
            && job.total_bitplanes.saturating_add(kernel_shift(job)) <= 31
    };
    let coefficients = coefficient_count(jobs.iter().map(|job| job.coefficients))?;
    if !jobs.iter().all(supported) {
        return Ok(None);
    }
    encode_sets(
        context,
        resources,
        &mut jobs.iter().copied(),
        (jobs.len(), coefficients),
        "encode CUDA HT candidate sets",
    )
    .map(Some)
}

/// The set whose last pass codes bit-plane 0, as on the CPU. A single
/// bit-plane has none to refine.
#[cfg(feature = "cuda-runtime")]
fn down_to_bitplane_0<'a>(job: &J2kHtCodeBlockEncodeJob<'a>) -> J2kHtCodeBlockSetEncodeJob<'a> {
    let (cleanup_bitplane, target_coding_passes) =
        if job.total_bitplanes > 1 && job.target_coding_passes > 1 {
            (1, job.target_coding_passes)
        } else {
            (0, 1)
        };
    J2kHtCodeBlockSetEncodeJob {
        coefficients: job.coefficients,
        width: job.width,
        height: job.height,
        total_bitplanes: job.total_bitplanes,
        cleanup_bitplane,
        target_coding_passes,
    }
}

/// The kernel's cleanup pass codes bit-plane `target_coding_passes - 1`. A
/// set that starts lower goes in with its samples shifted up by the
/// difference, and with as many bit-planes more.
#[cfg(feature = "cuda-runtime")]
fn kernel_shift(job: &J2kHtCodeBlockSetEncodeJob<'_>) -> u8 {
    job.target_coding_passes
        .saturating_sub(1)
        .saturating_sub(job.cleanup_bitplane)
}

#[cfg(feature = "cuda-runtime")]
fn coefficient_count<'a>(mut blocks: impl Iterator<Item = &'a [i32]>) -> CudaStageResult<usize> {
    blocks.try_fold(0usize, |count, block| {
        count
            .checked_add(block.len())
            .ok_or_else(|| arithmetic_overflow("CUDA HTJ2K code-block batch coefficient count"))
    })
}

/// Encodes `jobs`, of which there are `counts.0` with `counts.1` coefficients
/// together, in one launch.
#[cfg(feature = "cuda-runtime")]
fn encode_sets(
    context: &CudaContext,
    resources: &CudaHtj2kEncodeResources,
    jobs: &mut dyn Iterator<Item = J2kHtCodeBlockSetEncodeJob<'_>>,
    counts: (usize, usize),
    operation: &'static str,
) -> CudaStageResult<j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlocks> {
    let mut host_budget = HostPhaseBudget::new("j2k CUDA HTJ2K batch staging");
    let mut coefficients = host_budget
        .try_vec_with_capacity(counts.1)
        .map_err(htj2k_allocation_error)?;
    let mut cuda_jobs = host_budget
        .try_vec_with_capacity(counts.0)
        .map_err(htj2k_allocation_error)?;
    for job in jobs {
        let coefficient_len = (job.width as usize)
            .checked_mul(job.height as usize)
            .ok_or_else(|| arithmetic_overflow("CUDA HTJ2K code-block batch coefficient count"))?;
        if coefficient_len != job.coefficients.len() {
            return Err(J2kEncodeStageError::invalid_request(
                "CUDA HTJ2K code-block encode job has invalid coefficient length",
            ));
        }
        let coefficient_offset = u32::try_from(coefficients.len())
            .map_err(|_| arithmetic_overflow("CUDA HTJ2K code-block batch coefficient offset"))?;
        host_budget
            .try_vec_extend_from_slice(&mut coefficients, job.coefficients)
            .map_err(htj2k_allocation_error)?;
        let shift = kernel_shift(&job);
        if shift > 0 {
            for coefficient in &mut coefficients[coefficient_offset as usize..] {
                *coefficient <<= shift;
            }
        }
        host_budget
            .try_vec_push(
                &mut cuda_jobs,
                CudaHtj2kEncodeCodeBlockJob {
                    coefficient_offset,
                    width: job.width,
                    height: job.height,
                    total_bitplanes: job.total_bitplanes.saturating_add(shift),
                    target_coding_passes: job.target_coding_passes,
                },
            )
            .map_err(htj2k_allocation_error)?;
    }

    j2k_cuda_j2k_engine::J2kCudaEngine::new(context)
        .encode_htj2k_codeblocks_with_resources_and_live_host_bytes(
            &coefficients,
            &cuda_jobs,
            resources,
            host_budget.live_bytes(),
        )
        .map_err(|error| runtime_error(operation, error))
}

#[cfg(feature = "cuda-runtime")]
pub(super) fn cuda_ht_region_jobs(
    width: u32,
    height: u32,
    code_block_width: u32,
    code_block_height: u32,
    total_bitplanes: u8,
) -> CudaStageResult<Vec<CudaHtj2kEncodeCodeBlockRegionJob>> {
    if code_block_width == 0 || code_block_height == 0 {
        return Err(J2kEncodeStageError::invalid_request(
            "CUDA HTJ2K encode job has invalid code-block dimensions",
        ));
    }
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }

    let num_cbs_x = width.div_ceil(code_block_width);
    let num_cbs_y = height.div_ceil(code_block_height);
    let count = (num_cbs_x as usize)
        .checked_mul(num_cbs_y as usize)
        .ok_or_else(|| arithmetic_overflow("CUDA HTJ2K code-block count"))?;
    let mut cuda_jobs = try_vec_with_capacity(count, "j2k CUDA HTJ2K region jobs")
        .map_err(htj2k_allocation_error)?;
    for cby in 0..num_cbs_y {
        for cbx in 0..num_cbs_x {
            let x0 = cbx
                .checked_mul(code_block_width)
                .ok_or_else(|| arithmetic_overflow("CUDA HTJ2K code-block x offset"))?;
            let y0 = cby
                .checked_mul(code_block_height)
                .ok_or_else(|| arithmetic_overflow("CUDA HTJ2K code-block y offset"))?;
            let block_width = (x0 + code_block_width).min(width) - x0;
            let block_height = (y0 + code_block_height).min(height) - y0;
            let offset = (y0 as usize)
                .checked_mul(width as usize)
                .and_then(|row| row.checked_add(x0 as usize))
                .ok_or_else(|| arithmetic_overflow("CUDA HTJ2K code-block offset"))?;
            try_vec_push(
                &mut cuda_jobs,
                CudaHtj2kEncodeCodeBlockRegionJob {
                    coefficient_offset: u32::try_from(offset).map_err(|_| {
                        arithmetic_overflow("CUDA HTJ2K code-block offset exceeds u32")
                    })?,
                    coefficient_stride: width,
                    width: block_width,
                    height: block_height,
                    total_bitplanes,
                    target_coding_passes: 1,
                },
                "j2k CUDA HTJ2K region jobs",
            )
            .map_err(htj2k_allocation_error)?;
        }
    }
    Ok(cuda_jobs)
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::encode) fn cuda_encode_ht_subband(
    context: &CudaContext,
    encode_resources: &CudaHtj2kEncodeResources,
    pool: &CudaBufferPool,
    job: J2kHtSubbandEncodeJob<'_>,
    collect_profile: bool,
) -> CudaStageResult<CudaEncodedHtSubband> {
    let expected_len = (job.width as usize)
        .checked_mul(job.height as usize)
        .ok_or_else(|| arithmetic_overflow("CUDA HTJ2K subband coefficient count"))?;
    if expected_len != job.coefficients.len() {
        return Err(J2kEncodeStageError::invalid_request(
            "CUDA HTJ2K subband encode job has invalid coefficient length",
        ));
    }
    if job.code_block_width == 0 || job.code_block_height == 0 {
        return Err(J2kEncodeStageError::invalid_request(
            "CUDA HTJ2K subband encode job has invalid code-block dimensions",
        ));
    }

    let sample_buffer = context
        .upload_f32_pinned(job.coefficients)
        .map_err(|error| runtime_error("upload CUDA HTJ2K subband", error))?;
    let (quantized, quantize_us) = time_cuda_stage(
        "j2k.htj2k.encode.subband.quantize",
        context,
        collect_profile,
        || {
            j2k_cuda_j2k_engine::J2kCudaEngine::new(context).j2k_quantize_subband_resident(
                &sample_buffer,
                job.coefficients.len(),
                CudaJ2kQuantizeJob {
                    step_exponent: job.step_exponent,
                    step_mantissa: job.step_mantissa,
                    range_bits: job.range_bits,
                    reversible: job.reversible,
                },
            )
        },
    )
    .map_err(|error| runtime_error("quantize CUDA HTJ2K subband", error))?;
    let cuda_jobs = cuda_ht_subband_region_jobs(job)?;
    let mut host_budget = HostPhaseBudget::new("j2k CUDA HTJ2K resident subband jobs");
    host_budget
        .account_vec(&cuda_jobs)
        .map_err(htj2k_allocation_error)?;
    let encoded = j2k_cuda_j2k_engine::J2kCudaEngine::new(context)
        .encode_htj2k_codeblock_regions_resident_with_resources_and_pool_and_live_host_bytes(
            quantized.buffer(),
            quantized.coefficient_count(),
            &cuda_jobs,
            encode_resources,
            pool,
            host_budget.live_bytes(),
        )
        .map_err(|error| runtime_error("encode CUDA HTJ2K resident subband", error))?;

    Ok(CudaEncodedHtSubband {
        quantize_dispatches: quantized.execution().kernel_dispatches(),
        timings: CudaEncodeStageTimings {
            quantize_us,
            ht_encode_us: encoded.stage_timings().ht_encode_us,
            ..CudaEncodeStageTimings::default()
        },
        encode: encoded,
    })
}

#[cfg(feature = "cuda-runtime")]
fn cuda_ht_subband_region_jobs(
    job: J2kHtSubbandEncodeJob<'_>,
) -> CudaStageResult<Vec<CudaHtj2kEncodeCodeBlockRegionJob>> {
    cuda_ht_region_jobs(
        job.width,
        job.height,
        job.code_block_width,
        job.code_block_height,
        job.total_bitplanes,
    )
}

/// Quantizes the sub-band `regions` of one resident tile component back to back
/// into one buffer and codes their blocks in bounded dispatches. Sub-bands share
/// dispatches when their combined jobs fit the scratch budget.
#[cfg(feature = "cuda-runtime")]
pub(super) fn cuda_encode_tile_subband_regions(
    runtime: CudaHtj2kEncodeRuntime<'_>,
    source: &CudaDeviceBuffer,
    regions: &[CudaTileSubbandRegion],
    job: J2kResidentHtj2kTileEncodeJob<'_>,
    stats: &mut CudaHtj2kTileEncodeStats,
) -> CudaStageResult<Vec<CudaEncodedHtj2kSubband>> {
    let mut jobs = CudaTileRegionJobs::new();
    jobs.append(regions, job)?;
    if jobs.code_blocks.is_empty() {
        let mut subbands = try_vec_with_capacity(regions.len(), "j2k CUDA HTJ2K empty subbands")
            .map_err(htj2k_allocation_error)?;
        subbands.extend(regions.iter().map(|_| CudaEncodedHtj2kSubband {
            code_blocks: Vec::new(),
            num_cbs_x: 0,
            num_cbs_y: 0,
        }));
        return Ok(subbands);
    }

    let (quantized, quantize_us) = time_cuda_stage(
        "j2k.htj2k.encode.tile.quantize",
        runtime.context,
        stats.collect_profile,
        || {
            j2k_cuda_j2k_engine::J2kCudaEngine::new(runtime.context)
                .j2k_quantize_subband_regions_resident(source, &jobs.quantize, runtime.pool)
        },
    )
    .map_err(|error| runtime_error("quantize CUDA HTJ2K tile subband", error))?;
    stats.quantize_jobs = stats.quantize_jobs.saturating_add(jobs.quantize.len());
    stats.quantize_dispatches = stats
        .quantize_dispatches
        .saturating_add(quantized.execution().kernel_dispatches());
    stats.timings.quantize_us = stats.timings.quantize_us.saturating_add(quantize_us);

    let encoded = cuda_encode_tile_region_jobs(runtime, quantized.buffer(), &jobs, stats)?;
    // The encode read the coefficients synchronously, so the buffer is idle.
    runtime
        .pool
        .recycle(quantized.into_buffer())
        .map_err(|error| runtime_error("recycle CUDA HTJ2K tile subband", error))?;
    cuda_split_tile_subbands(regions, &jobs.counts, encoded, job, stats)
}

/// Quantizes `regions` of `source` into `coefficients`, after the
/// coefficients of the regions already in `jobs`, and appends their jobs.
#[cfg(feature = "cuda-runtime")]
pub(super) fn cuda_quantize_tile_regions_into(
    runtime: CudaHtj2kEncodeRuntime<'_>,
    source: &CudaDeviceBuffer,
    regions: &[CudaTileSubbandRegion],
    coefficients: &CudaDeviceBuffer,
    jobs: &mut CudaTileRegionJobs,
    job: J2kResidentHtj2kTileEncodeJob<'_>,
    stats: &mut CudaHtj2kTileEncodeStats,
) -> CudaStageResult<()> {
    let offset = jobs.next_coefficient as usize;
    let quantize_start = jobs.quantize.len();
    jobs.append(regions, job)?;
    let quantize_jobs = &jobs.quantize[quantize_start..];
    let (dispatches, quantize_us) = time_cuda_stage(
        "j2k.htj2k.encode.tile.quantize",
        runtime.context,
        stats.collect_profile,
        || {
            j2k_cuda_j2k_engine::J2kCudaEngine::new(runtime.context)
                .j2k_quantize_subband_regions_resident_into(
                    source,
                    quantize_jobs,
                    coefficients,
                    offset,
                )
        },
    )
    .map_err(|error| runtime_error("quantize CUDA HTJ2K tile subband", error))?;
    stats.quantize_jobs = stats.quantize_jobs.saturating_add(quantize_jobs.len());
    stats.quantize_dispatches = stats.quantize_dispatches.saturating_add(dispatches);
    stats.timings.quantize_us = stats.timings.quantize_us.saturating_add(quantize_us);
    Ok(())
}

/// Encodes every code block in `jobs` from `coefficients` in bounded dispatches.
#[cfg(feature = "cuda-runtime")]
pub(super) fn cuda_encode_tile_region_jobs(
    runtime: CudaHtj2kEncodeRuntime<'_>,
    coefficients: &CudaDeviceBuffer,
    jobs: &CudaTileRegionJobs,
    stats: &mut CudaHtj2kTileEncodeStats,
) -> CudaStageResult<j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlocks> {
    stats.ht_code_block_jobs = stats
        .ht_code_block_jobs
        .saturating_add(jobs.code_blocks.len());
    let encoded = j2k_cuda_j2k_engine::J2kCudaEngine::new(runtime.context)
        .encode_htj2k_codeblock_regions_resident_with_resources_and_pool_and_live_host_bytes(
            coefficients,
            jobs.next_coefficient as usize,
            &jobs.code_blocks,
            runtime.resources,
            runtime.pool,
            jobs.host_budget.live_bytes(),
        )
        .map_err(|error| runtime_error("encode CUDA HTJ2K tile code blocks", error))?;
    stats.ht_code_block_dispatches = stats
        .ht_code_block_dispatches
        .saturating_add(encoded.execution().kernel_dispatches());
    stats.timings.ht_encode_us = stats
        .timings
        .ht_encode_us
        .saturating_add(encoded.stage_timings().ht_encode_us);
    Ok(encoded)
}

/// Quantize and code-block jobs of tile sub-band regions whose coefficients
/// are stored back to back, and each region's code-block count.
#[cfg(feature = "cuda-runtime")]
pub(super) struct CudaTileRegionJobs {
    host_budget: HostPhaseBudget,
    quantize: Vec<CudaJ2kQuantizeSubbandRegionJob>,
    code_blocks: Vec<CudaHtj2kEncodeCodeBlockRegionJob>,
    counts: Vec<usize>,
    next_coefficient: u32,
}

#[cfg(feature = "cuda-runtime")]
impl CudaTileRegionJobs {
    pub(super) fn new() -> Self {
        Self {
            host_budget: HostPhaseBudget::new("j2k CUDA HTJ2K tile region jobs"),
            quantize: Vec::new(),
            code_blocks: Vec::new(),
            counts: Vec::new(),
            next_coefficient: 0,
        }
    }

    pub(super) fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// Appends the jobs of `regions`, whose coefficients follow those of the
    /// regions already added; empty regions get no jobs.
    fn append(
        &mut self,
        regions: &[CudaTileSubbandRegion],
        job: J2kResidentHtj2kTileEncodeJob<'_>,
    ) -> CudaStageResult<()> {
        self.host_budget
            .try_vec_reserve(&mut self.quantize, regions.len())
            .map_err(htj2k_allocation_error)?;
        self.host_budget
            .try_vec_reserve(&mut self.counts, regions.len())
            .map_err(htj2k_allocation_error)?;
        for region in regions {
            if region.width == 0 || region.height == 0 {
                self.counts.push(0);
                continue;
            }
            let (step_exponent, step_mantissa) = region.quantization_step;
            let step_exponent_u8 = u8::try_from(step_exponent).map_err(|_| {
                J2kEncodeStageError::invalid_request(
                    "CUDA HTJ2K tile quantization exponent exceeds u8",
                )
            })?;
            let total_bitplanes = job
                .guard_bits
                .saturating_add(step_exponent_u8)
                .saturating_sub(1);
            self.quantize.push(CudaJ2kQuantizeSubbandRegionJob {
                x0: region.x0,
                y0: region.y0,
                width: region.width,
                height: region.height,
                stride: region.stride,
                quantization: CudaJ2kQuantizeJob {
                    step_exponent,
                    step_mantissa,
                    range_bits: cuda_tile_subband_range_bits(job.input.bit_depth(), region.kind),
                    reversible: job.reversible,
                },
            });
            let mut jobs = cuda_ht_region_jobs(
                region.width,
                region.height,
                job.code_block_width,
                job.code_block_height,
                total_bitplanes,
            )?;
            for code_block in &mut jobs {
                code_block.coefficient_offset = code_block
                    .coefficient_offset
                    .checked_add(self.next_coefficient)
                    .ok_or_else(|| {
                        arithmetic_overflow("CUDA HTJ2K code-block offset exceeds u32")
                    })?;
            }
            self.next_coefficient = region
                .width
                .checked_mul(region.height)
                .and_then(|count| self.next_coefficient.checked_add(count))
                .ok_or_else(|| {
                    arithmetic_overflow("CUDA HTJ2K tile sub-band offset exceeds u32")
                })?;
            self.counts.push(jobs.len());
            self.host_budget
                .try_vec_extend_from_slice(&mut self.code_blocks, &jobs)
                .map_err(htj2k_allocation_error)?;
        }
        Ok(())
    }
}

/// Hands each region its `job_counts` code blocks, in order, and folds each
/// non-empty region's magnitude bound into `stats`.
#[cfg(feature = "cuda-runtime")]
pub(super) fn cuda_split_tile_subbands(
    regions: &[CudaTileSubbandRegion],
    job_counts: &[usize],
    encoded: j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlocks,
    job: J2kResidentHtj2kTileEncodeJob<'_>,
    stats: &mut CudaHtj2kTileEncodeStats,
) -> CudaStageResult<Vec<CudaEncodedHtj2kSubband>> {
    let mut conversion_budget =
        HostPhaseBudget::new("j2k CUDA HTJ2K encoded code-block conversion");
    conversion_budget
        .account_bytes(encoded.host_capacity_bytes())
        .map_err(htj2k_allocation_error)?;
    let mut code_blocks = encoded.into_code_blocks().into_iter();
    let mut subbands = conversion_budget
        .try_vec_with_capacity(regions.len())
        .map_err(htj2k_allocation_error)?;
    for (region, &count) in regions.iter().zip(job_counts) {
        let mut blocks = conversion_budget
            .try_vec_with_capacity(count)
            .map_err(htj2k_allocation_error)?;
        let mut maximum_cleanup_magnitude = 0;
        for block in code_blocks.by_ref().take(count) {
            maximum_cleanup_magnitude =
                maximum_cleanup_magnitude.max(u64::from(block.status().detail));
            blocks.push(encoded_ht_code_block_from_cuda(block));
        }
        if count == 0 {
            subbands.push(CudaEncodedHtj2kSubband {
                code_blocks: blocks,
                num_cbs_x: 0,
                num_cbs_y: 0,
            });
            continue;
        }
        let required_ht_magnitude_bound = j2k_native::htj2k_required_magnitude_bound(
            maximum_cleanup_magnitude,
            job.reversible,
            region.decomposition_level,
        );
        stats.required_ht_magnitude_bound = Some(
            stats
                .required_ht_magnitude_bound
                .map_or(required_ht_magnitude_bound, |current| {
                    current.max(required_ht_magnitude_bound)
                }),
        );
        subbands.push(CudaEncodedHtj2kSubband {
            code_blocks: blocks,
            num_cbs_x: region.width.div_ceil(job.code_block_width),
            num_cbs_y: region.height.div_ceil(job.code_block_height),
        });
    }
    Ok(subbands)
}

#[cfg(feature = "cuda-runtime")]
fn cuda_tile_subband_range_bits(bit_depth: u8, subband_kind: CudaTileSubbandKind) -> u8 {
    let log_gain = match subband_kind {
        CudaTileSubbandKind::LowLow => 0,
        CudaTileSubbandKind::HighLow | CudaTileSubbandKind::LowHigh => 1,
        CudaTileSubbandKind::HighHigh => 2,
    };
    bit_depth.saturating_add(log_gain)
}

#[cfg(feature = "cuda-runtime")]
fn encoded_ht_code_block_from_cuda(
    encoded: j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlock,
) -> EncodedHtJ2kCodeBlock {
    let (data, cleanup_length, refinement_length, num_coding_passes, num_zero_bitplanes) =
        encoded.into_parts();
    EncodedHtJ2kCodeBlock {
        data,
        cleanup_length,
        refinement_length,
        num_coding_passes,
        num_zero_bitplanes,
    }
}

#[cfg(feature = "cuda-runtime")]
fn encoded_ht_code_block_set_from_cuda(
    encoded: j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlock,
) -> EncodedHtJ2kCodeBlockSet {
    let (
        data,
        cleanup_length,
        sigprop_length,
        magref_length,
        num_coding_passes,
        num_zero_bitplanes,
    ) = encoded.into_exact_parts();
    EncodedHtJ2kCodeBlockSet {
        data,
        cleanup_length,
        sigprop_length,
        magref_length,
        num_coding_passes,
        num_zero_bitplanes,
    }
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::encode) fn encoded_ht_code_blocks_from_cuda(
    encoded: j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlocks,
    jobs: &[J2kHtCodeBlockEncodeJob<'_>],
) -> CudaStageResult<Vec<EncodedHtJ2kCodeBlock>> {
    convert_encoded_ht_blocks(
        encoded,
        "j2k CUDA HTJ2K encoded code-block conversion",
        |index, block| {
            let mut block = encoded_ht_code_block_from_cuda(block);
            if let (0, Some(job)) = (block.num_coding_passes, jobs.get(index)) {
                block.num_zero_bitplanes = job.total_bitplanes;
            }
            block
        },
    )
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::encode) fn encoded_ht_code_block_sets_from_cuda(
    encoded: j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlocks,
    jobs: &[J2kHtCodeBlockSetEncodeJob<'_>],
) -> CudaStageResult<Vec<EncodedHtJ2kCodeBlockSet>> {
    convert_encoded_ht_blocks(
        encoded,
        "j2k CUDA encoded HT candidate conversion",
        |index, block| {
            let mut block = encoded_ht_code_block_set_from_cuda(block);
            if let (0, Some(job)) = (block.num_coding_passes, jobs.get(index)) {
                block.num_zero_bitplanes = job.total_bitplanes;
            }
            block
        },
    )
}

/// `convert` also gets the index of the block. All bit-planes of a block
/// without passes are empty: those of its job, but the kernel counts the ones
/// that [`kernel_shift`] added as well.
#[cfg(feature = "cuda-runtime")]
fn convert_encoded_ht_blocks<T>(
    encoded: j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlocks,
    phase: &'static str,
    convert: impl Fn(usize, j2k_cuda_j2k_engine::CudaHtj2kEncodedCodeBlock) -> T,
) -> CudaStageResult<Vec<T>> {
    let mut host_budget = HostPhaseBudget::new(phase);
    host_budget
        .account_bytes(encoded.host_capacity_bytes())
        .map_err(htj2k_allocation_error)?;
    let code_blocks = encoded.into_code_blocks();
    let mut outputs = host_budget
        .try_vec_with_capacity(code_blocks.len())
        .map_err(htj2k_allocation_error)?;
    for (index, code_block) in code_blocks.into_iter().enumerate() {
        outputs.push(convert(index, code_block));
    }
    Ok(outputs)
}

#[cfg(feature = "cuda-runtime")]
pub(crate) fn cuda_htj2k_encode_tables() -> CudaHtj2kEncodeTables<'static> {
    CudaHtj2kEncodeTables {
        vlc_table0: j2k_native::ht_vlc_encode_table0(),
        vlc_table1: j2k_native::ht_vlc_encode_table1(),
        uvlc_table: j2k_native::ht_uvlc_encode_table_bytes(),
    }
}
