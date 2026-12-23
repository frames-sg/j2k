// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    add_roi_shift_to_bitplanes, internal_j2k_code_block_style, internal_j2k_sub_band_type, j2c,
    profile, DecodingError, J2kCodeBlockDecodeJob, J2kSubBandDecodeJob, Result,
    MAX_CLASSIC_DECODE_BITPLANES,
};
use crate::measures::Dimensions;

/// Adapter scalar classic J2K decoder helper for backend experimentation.
#[doc(hidden)]
pub fn decode_j2k_code_block_scalar(
    job: J2kCodeBlockDecodeJob<'_>,
    output: &mut [f32],
) -> Result<()> {
    let mut workspace = J2kCodeBlockDecodeWorkspace::default();
    decode_j2k_code_block_scalar_with_workspace(job, output, &mut workspace)
}

/// Reusable scratch for scalar classic J2K code-block decoding.
#[derive(Default)]
#[doc(hidden)]
pub struct J2kCodeBlockDecodeWorkspace {
    block: j2c::bitplane::ClassicBlockWorkspace,
}

impl core::fmt::Debug for J2kCodeBlockDecodeWorkspace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("J2kCodeBlockDecodeWorkspace")
            .field("allocated_bytes", &self.allocated_bytes().ok())
            .finish_non_exhaustive()
    }
}

impl J2kCodeBlockDecodeWorkspace {
    pub(crate) const fn empty() -> Self {
        Self {
            block: j2c::bitplane::ClassicBlockWorkspace::empty(),
        }
    }

    pub(crate) fn prepare(&mut self, width: u32, height: u32) -> Result<()> {
        self.block.prepare(width, height)
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize> {
        self.block.allocated_bytes()
    }
}

/// Adapter scalar classic J2K decoder helper that reuses caller-provided scratch.
#[doc(hidden)]
pub fn decode_j2k_code_block_scalar_with_workspace(
    job: J2kCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut J2kCodeBlockDecodeWorkspace,
) -> Result<()> {
    decode_j2k_code_block_scalar_with_workspace_inner(job, output, workspace, false)
}

/// Adapter scalar classic J2K decoder helper using irreversible midpoint reconstruction.
#[doc(hidden)]
pub fn decode_j2k_code_block_scalar_with_workspace_midpoint(
    job: J2kCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut J2kCodeBlockDecodeWorkspace,
) -> Result<()> {
    decode_j2k_code_block_scalar_with_workspace_inner(job, output, workspace, true)
}

fn block_header(job: &J2kCodeBlockDecodeJob<'_>) -> Result<j2c::bitplane::Part1BlockToDecode> {
    Ok(j2c::bitplane::Part1BlockToDecode {
        size: Dimensions {
            width: job.width,
            height: job.height,
        },
        zero_bit_planes: job.missing_bit_planes,
        pass_count: job.number_of_coding_passes,
        magnitude_bit_planes: add_roi_shift_to_bitplanes(
            job.total_bitplanes,
            job.roi_shift,
            MAX_CLASSIC_DECODE_BITPLANES,
        )?,
        sub_band_kind: internal_j2k_sub_band_type(job.sub_band_type),
        style: internal_j2k_code_block_style(job.style),
        damage_is_error: job.strict,
    })
}

fn decode_j2k_code_block_scalar_with_workspace_inner(
    job: J2kCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut J2kCodeBlockDecodeWorkspace,
    irreversible_midpoint: bool,
) -> Result<()> {
    let layout =
        checked_code_block_output_layout(job.width, job.height, job.output_stride, output.len())?;

    j2c::bitplane::decode_job(
        job.data,
        job.segments,
        &block_header(&job)?,
        &mut workspace.block,
    )?;

    write_j2k_code_block_output(
        &mut workspace.block,
        job,
        layout,
        output,
        irreversible_midpoint,
    )?;

    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CodeBlockOutputLayout {
    pub(super) stride: usize,
}

pub(super) fn checked_code_block_output_layout(
    width: u32,
    height: u32,
    output_stride: usize,
    output_len: usize,
) -> Result<CodeBlockOutputLayout> {
    let stride = usize::try_from(width).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
    let height = height as usize;
    let required_len = if height == 0 {
        0
    } else {
        output_stride
            .checked_mul(height - 1)
            .and_then(|prefix| prefix.checked_add(stride))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?
    };
    if output_len < required_len {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(CodeBlockOutputLayout { stride })
}

fn write_j2k_code_block_output(
    block: &mut j2c::bitplane::ClassicBlockWorkspace,
    job: J2kCodeBlockDecodeJob<'_>,
    layout: CodeBlockOutputLayout,
    output: &mut [f32],
    irreversible_midpoint: bool,
) -> Result<()> {
    let midpoint = block.midpoint_reconstructor(job.number_of_coding_passes, job.roi_shift);
    block.try_for_each_row(0..job.height as usize, |index, coefficients| {
        midpoint.reconstruct_row(
            coefficients,
            &mut output[index * job.output_stride..][..layout.stride],
            job.dequantization_step,
            irreversible_midpoint,
        );
        Ok(())
    })
}

/// Adapter scalar classic J2K pass timings for backend experimentation.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
#[doc(hidden)]
pub struct J2kCodeBlockDecodeProfile {
    /// Significance propagation pass elapsed time in microseconds.
    pub sigprop_us: u128,
    /// Magnitude refinement pass elapsed time in microseconds.
    pub magref_us: u128,
    /// Cleanup pass elapsed time in microseconds.
    pub cleanup_us: u128,
    /// Raw bypass pass elapsed time in microseconds.
    pub bypass_us: u128,
    /// Coefficient output conversion elapsed time in microseconds.
    pub output_convert_us: u128,
}

impl J2kCodeBlockDecodeProfile {
    /// Create an empty profile accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn add_native_stats(&mut self, stats: j2c::bitplane::J2kBlockDecodeStats) {
        self.sigprop_us += stats.sigprop_us;
        self.magref_us += stats.magref_us;
        self.cleanup_us += stats.cleanup_us;
        self.bypass_us += stats.bypass_us;
    }
}

/// Adapter scalar classic J2K decoder helper that records pass timings.
#[doc(hidden)]
pub fn decode_j2k_code_block_scalar_profiled(
    job: J2kCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    profile: &mut J2kCodeBlockDecodeProfile,
) -> Result<()> {
    let mut workspace = J2kCodeBlockDecodeWorkspace::default();
    decode_j2k_code_block_scalar_with_workspace_profiled(job, output, &mut workspace, profile)
}

/// Adapter scalar classic J2K decoder helper that records pass timings and reuses scratch.
#[doc(hidden)]
pub fn decode_j2k_code_block_scalar_with_workspace_profiled(
    job: J2kCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut J2kCodeBlockDecodeWorkspace,
    profile: &mut J2kCodeBlockDecodeProfile,
) -> Result<()> {
    decode_j2k_code_block_scalar_with_workspace_profiled_inner(
        job, output, workspace, profile, false,
    )
}

/// Profiled scalar classic J2K decode using irreversible midpoint reconstruction.
#[doc(hidden)]
pub fn decode_j2k_code_block_scalar_with_workspace_midpoint_profiled(
    job: J2kCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut J2kCodeBlockDecodeWorkspace,
    profile: &mut J2kCodeBlockDecodeProfile,
) -> Result<()> {
    decode_j2k_code_block_scalar_with_workspace_profiled_inner(
        job, output, workspace, profile, true,
    )
}

fn decode_j2k_code_block_scalar_with_workspace_profiled_inner(
    job: J2kCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut J2kCodeBlockDecodeWorkspace,
    profile: &mut J2kCodeBlockDecodeProfile,
    irreversible_midpoint: bool,
) -> Result<()> {
    let layout =
        checked_code_block_output_layout(job.width, job.height, job.output_stride, output.len())?;
    let mut stats = j2c::bitplane::J2kBlockDecodeStats::default();

    j2c::bitplane::decode_job_profiled(
        job.data,
        job.segments,
        &block_header(&job)?,
        &mut workspace.block,
        &mut stats,
        true,
    )?;
    profile.add_native_stats(stats);

    let output_convert_started = profile::profile_now(true);
    write_j2k_code_block_output(
        &mut workspace.block,
        job,
        layout,
        output,
        irreversible_midpoint,
    )?;
    profile.output_convert_us += profile::elapsed_us(output_convert_started);

    Ok(())
}

/// Adapter scalar classic J2K batched decoder helper for backend experimentation.
#[doc(hidden)]
pub fn decode_j2k_sub_band_scalar(job: J2kSubBandDecodeJob<'_>, output: &mut [f32]) -> Result<()> {
    let required_len = if job.height == 0 {
        0
    } else {
        usize::try_from(job.width)
            .ok()
            .and_then(|width| width.checked_mul(job.height as usize))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?
    };
    if output.len() < required_len {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }

    let sub_band_width =
        usize::try_from(job.width).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;

    for batch_job in job.jobs {
        let code_block = batch_job.code_block;
        if code_block.output_stride != sub_band_width {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        if batch_job
            .output_x
            .checked_add(code_block.width)
            .is_none_or(|x1| x1 > job.width)
            || batch_job
                .output_y
                .checked_add(code_block.height)
                .is_none_or(|y1| y1 > job.height)
        {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }

        let base_idx = usize::try_from(batch_job.output_y)
            .ok()
            .and_then(|y| y.checked_mul(sub_band_width))
            .and_then(|row| row.checked_add(batch_job.output_x as usize))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let block_output_len = if code_block.height == 0 {
            0
        } else {
            code_block
                .output_stride
                .checked_mul(code_block.height as usize - 1)
                .and_then(|prefix| prefix.checked_add(code_block.width as usize))
                .ok_or(DecodingError::CodeBlockDecodeFailure)?
        };
        let end_idx = base_idx
            .checked_add(block_output_len)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        if end_idx > output.len() {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }

        decode_j2k_code_block_scalar(code_block, &mut output[base_idx..end_idx])?;
    }

    Ok(())
}
