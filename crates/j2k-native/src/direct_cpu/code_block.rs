// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decode a planned block using the payload and destination supplied by its caller.

use crate::error::Result;
use crate::scalar::{
    decode_ht_code_block_scalar_with_workspace,
    decode_ht_code_block_scalar_with_workspace_midpoint,
    decode_j2k_code_block_scalar_with_workspace,
    decode_j2k_code_block_scalar_with_workspace_midpoint,
};
use crate::{
    HtCodeBlockDecodeJob, HtCodeBlockDecodeWorkspace, HtOwnedCodeBlockBatchJob,
    J2kCodeBlockDecodeJob, J2kCodeBlockDecodeWorkspace, J2kOwnedCodeBlockBatchJob,
};

pub(super) fn decode_classic(
    job: &J2kOwnedCodeBlockBatchJob,
    data: &[u8],
    irreversible_midpoint: bool,
    output: &mut [f32],
    workspace: &mut J2kCodeBlockDecodeWorkspace,
) -> Result<()> {
    let block = J2kCodeBlockDecodeJob {
        data,
        segments: &job.segments,
        width: job.width,
        height: job.height,
        output_stride: job.output_stride,
        missing_bit_planes: job.missing_bit_planes,
        number_of_coding_passes: job.number_of_coding_passes,
        total_bitplanes: job.total_bitplanes,
        roi_shift: job.roi_shift,
        sub_band_type: job.sub_band_type,
        style: job.style,
        strict: job.strict,
        dequantization_step: job.dequantization_step,
    };
    if irreversible_midpoint {
        decode_j2k_code_block_scalar_with_workspace_midpoint(block, output, workspace)
    } else {
        decode_j2k_code_block_scalar_with_workspace(block, output, workspace)
    }
}

pub(super) fn decode_ht(
    job: &HtOwnedCodeBlockBatchJob,
    data: &[u8],
    irreversible_midpoint: bool,
    output: &mut [f32],
    workspace: &mut HtCodeBlockDecodeWorkspace,
) -> Result<()> {
    let block = HtCodeBlockDecodeJob {
        data,
        cleanup_length: job.cleanup_length,
        refinement_length: job.refinement_length,
        width: job.width,
        height: job.height,
        output_stride: job.output_stride,
        missing_bit_planes: job.missing_bit_planes,
        number_of_coding_passes: job.number_of_coding_passes,
        num_bitplanes: job.num_bitplanes,
        roi_shift: job.roi_shift,
        stripe_causal: job.stripe_causal,
        strict: job.strict,
        dequantization_step: job.dequantization_step,
    };
    if irreversible_midpoint {
        decode_ht_code_block_scalar_with_workspace_midpoint(block, output, workspace)
    } else {
        decode_ht_code_block_scalar_with_workspace(block, output, workspace)
    }
}
