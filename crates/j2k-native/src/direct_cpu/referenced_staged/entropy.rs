// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::{DecodingError, Result};
use crate::{
    HtCodeBlockPayloadRanges, J2kDirectGrayscaleStep, J2kReferencedClassicPlan,
    J2kReferencedHtj2kPlan,
};

use super::super::referenced::payload_slice;
use super::super::{
    checked_sub_band_job_output_range, code_block, DirectComponentBandScratch, DirectCpuBand,
    J2kDirectCpuScratch, StagedDirectRoute, SubBandJobOutputRange,
};
use super::state::validate_active_tile;
use super::{J2kDirectCodeBlockIndex, J2kDirectCpuEntropyWorkspace};
use crate::direct_cpu::plan_view::ReferencedPlanView;

/// Execute one flattened HT code block into its prepared image coefficient owner.
#[doc(hidden)]
pub fn execute_referenced_htj2k_entropy_job(
    plan: &J2kReferencedHtj2kPlan,
    index: J2kDirectCodeBlockIndex,
    payload_arena: &[u8],
    payload: HtCodeBlockPayloadRanges,
    image_scratch: &mut J2kDirectCpuScratch,
    worker_workspace: &mut J2kDirectCpuEntropyWorkspace,
) -> Result<()> {
    validate_active_tile(image_scratch, StagedDirectRoute::Htj2k, index.tile)?;
    let components = ReferencedPlanView::Htj2k(plan).tile_components(index.tile)?;
    let component_plan = components
        .get(index.component)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let Some(J2kDirectGrayscaleStep::HtSubBand(sub_band)) = component_plan.steps.get(index.step)
    else {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    let job = sub_band
        .jobs
        .get(index.code_block)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    if payload.cleanup.length != job.cleanup_length as usize
        || payload.refinement.map_or(0, |range| range.length) != job.refinement_length as usize
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let data = contiguous_ht_payload(payload_arena, payload)?;
    let output = code_block_output(
        image_scratch,
        index.component,
        sub_band.band_id,
        sub_band.width,
        sub_band.height,
        job.output_x,
        job.output_y,
        job.output_stride,
        job.width,
        job.height,
    )?;
    code_block::decode_ht(
        job,
        data,
        sub_band.irreversible_midpoint,
        output,
        &mut worker_workspace.ht,
    )
}

/// Execute one flattened classic code block into its prepared image coefficient owner.
#[doc(hidden)]
pub fn execute_referenced_classic_entropy_job(
    plan: &J2kReferencedClassicPlan,
    index: J2kDirectCodeBlockIndex,
    payload_arena: &[u8],
    payload: crate::J2kCodestreamRange,
    image_scratch: &mut J2kDirectCpuScratch,
    worker_workspace: &mut J2kDirectCpuEntropyWorkspace,
) -> Result<()> {
    validate_active_tile(image_scratch, StagedDirectRoute::Classic, index.tile)?;
    let components = ReferencedPlanView::Classic(plan).tile_components(index.tile)?;
    let component_plan = components
        .get(index.component)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let Some(J2kDirectGrayscaleStep::ClassicSubBand(sub_band)) =
        component_plan.steps.get(index.step)
    else {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    let job = sub_band
        .jobs
        .get(index.code_block)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    if !job.data.is_empty() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let data = payload_slice(payload_arena, payload)?;
    let output = code_block_output(
        image_scratch,
        index.component,
        sub_band.band_id,
        sub_band.width,
        sub_band.height,
        job.output_x,
        job.output_y,
        job.output_stride,
        job.width,
        job.height,
    )?;
    code_block::decode_classic(
        job,
        data,
        sub_band.irreversible_midpoint,
        output,
        &mut worker_workspace.classic,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the code-block destination is validated against both sub-band and block geometry"
)]
fn code_block_output(
    scratch: &mut J2kDirectCpuScratch,
    component: usize,
    band_id: crate::J2kDirectBandId,
    band_width: u32,
    band_height: u32,
    output_x: u32,
    output_y: u32,
    output_stride: usize,
    width: u32,
    height: u32,
) -> Result<&mut [f32]> {
    let bands = scratch
        .component_band_sets
        .get_mut(component)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let band = find_active_band_mut(bands, band_id)?;
    let sub_band_width =
        usize::try_from(band_width).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
    let output_range = checked_sub_band_job_output_range(&SubBandJobOutputRange {
        output_x,
        output_y,
        output_stride,
        width,
        height,
        sub_band_width,
        plan_width: band_width,
        plan_height: band_height,
        output_len: band.coefficients.len(),
    })?;
    Ok(&mut band.coefficients[output_range])
}

fn find_active_band_mut(
    bands: &mut DirectComponentBandScratch,
    band_id: crate::J2kDirectBandId,
) -> Result<&mut DirectCpuBand> {
    bands.bands[..bands.active_len]
        .iter_mut()
        .find(|band| band.band_id == band_id)
        .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}

fn contiguous_ht_payload(input: &[u8], payload: HtCodeBlockPayloadRanges) -> Result<&[u8]> {
    let Some(refinement) = payload.refinement else {
        return payload_slice(input, payload.cleanup);
    };
    if payload.cleanup.end() != Some(refinement.offset) {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let length = payload
        .cleanup
        .length
        .checked_add(refinement.length)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    payload_slice(
        input,
        crate::J2kCodestreamRange {
            offset: payload.cleanup.offset,
            length,
        },
    )
}
