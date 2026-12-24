// SPDX-License-Identifier: MIT OR Apache-2.0

//! HT and classic code-block payload construction for one direct-plan sub-band.

use super::super::{
    add_roi_shift_to_bitplanes, classic_decode_job_parameters, code_block_required_by_index,
    collect_classic_code_block_data, collect_referenced_classic_code_block_data,
    count_classic_code_blocks, count_ht_code_blocks, ht_block_decode,
    ht_code_block_has_decodable_passes, sub_band_decode_parameters, ClassicPayloadCollector,
    ComponentParameters, DecodeAllocationBudget, DecodingError, HtCodeBlockPayloadRanges,
    HtOwnedCodeBlockBatchJob, HtOwnedSubBandPlan, J2kClassicCodeBlockPayload, J2kCodestreamRange,
    J2kDirectBandId, J2kDirectGrayscalePlan, J2kDirectGrayscaleStep, J2kOwnedCodeBlockBatchJob,
    J2kOwnedSubBandPlan, J2kRect, MainHeader, PayloadRangeOwner, Result, SubBandDecodeParameters,
    SubBandRecord, TileRecords, ValidationError, Vec,
};
use crate::j2c::build::CodeBlockRecord;
use crate::j2c::decode::state::code_blocks_of;
use crate::measures::BlockCoder;
use crate::{J2kCodeBlockSegment, J2kCodeBlockStyle, J2kSubBandType};

mod ht;
use self::ht::build_ht_sub_band_step;

#[expect(
    clippy::too_many_arguments,
    reason = "the sub-band boundary keeps validated band identity, storage, and payload collectors explicit"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the ordered mixed-codec branch keeps one validated sub-band decision atomic"
)]
pub(super) fn build_grayscale_sub_band_steps(
    payload_range_owner: PayloadRangeOwner<'_>,
    sub_band: &SubBandRecord,
    sub_band_index: usize,
    band_id: J2kDirectBandId,
    resolution: u8,
    component: &ComponentParameters,
    records: &TileRecords<'_>,
    main_header: &MainHeader<'_>,
    budget: &mut DecodeAllocationBudget,
    ht_payloads: Option<&mut Vec<HtCodeBlockPayloadRanges>>,
    classic_payloads: Option<&mut ClassicPayloadCollector<'_>>,
) -> Result<[Option<J2kDirectGrayscaleStep>; 2]> {
    let SubBandDecodeParameters {
        dequantization_step,
        irreversible_midpoint,
        num_bitplanes,
    } = sub_band_decode_parameters(sub_band, resolution, component)?;

    let code_block_style = component.coding.parameters.code_block_style;
    if code_block_style.mixed() {
        let classic_count = count_classic_code_blocks(sub_band_index, sub_band, records)?;
        let ht_count = count_ht_code_blocks(sub_band_index, sub_band, records)?;
        if classic_count > 0 && ht_count > 0 {
            let classic = build_classic_sub_band_step(
                payload_range_owner,
                sub_band,
                sub_band_index,
                band_id,
                component,
                records,
                main_header,
                budget,
                classic_payloads,
                dequantization_step,
                irreversible_midpoint,
                num_bitplanes,
            )?;
            let ht = build_ht_sub_band_step(
                payload_range_owner,
                sub_band,
                sub_band_index,
                band_id,
                component,
                records,
                main_header,
                budget,
                ht_payloads,
                dequantization_step,
                irreversible_midpoint,
                num_bitplanes,
            )?;
            return Ok([Some(classic), Some(ht)]);
        }
        if ht_count > 0 {
            return build_ht_sub_band_step(
                payload_range_owner,
                sub_band,
                sub_band_index,
                band_id,
                component,
                records,
                main_header,
                budget,
                ht_payloads,
                dequantization_step,
                irreversible_midpoint,
                num_bitplanes,
            )
            .map(|step| [Some(step), None]);
        }
        return build_classic_sub_band_step(
            payload_range_owner,
            sub_band,
            sub_band_index,
            band_id,
            component,
            records,
            main_header,
            budget,
            classic_payloads,
            dequantization_step,
            irreversible_midpoint,
            num_bitplanes,
        )
        .map(|step| [Some(step), None]);
    }

    if code_block_style.high_throughput() {
        build_ht_sub_band_step(
            payload_range_owner,
            sub_band,
            sub_band_index,
            band_id,
            component,
            records,
            main_header,
            budget,
            ht_payloads,
            dequantization_step,
            irreversible_midpoint,
            num_bitplanes,
        )
        .map(|step| [Some(step), None])
    } else {
        build_classic_sub_band_step(
            payload_range_owner,
            sub_band,
            sub_band_index,
            band_id,
            component,
            records,
            main_header,
            budget,
            classic_payloads,
            dequantization_step,
            irreversible_midpoint,
            num_bitplanes,
        )
        .map(|step| [Some(step), None])
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "classic job construction needs the validated band geometry, decode parameters, range owner, and shared budget"
)]
fn build_classic_sub_band_step(
    payload_range_owner: PayloadRangeOwner<'_>,
    sub_band: &SubBandRecord,
    sub_band_index: usize,
    band_id: J2kDirectBandId,
    component: &ComponentParameters,
    records: &TileRecords<'_>,
    main_header: &MainHeader<'_>,
    budget: &mut DecodeAllocationBudget,
    mut classic_payloads: Option<&mut ClassicPayloadCollector<'_>>,
    dequantization_step: f32,
    irreversible_midpoint: bool,
    num_bitplanes: u8,
) -> Result<J2kDirectGrayscaleStep> {
    let (sub_band_type, style) = classic_decode_job_parameters(sub_band.kind, component);
    let job_capacity = direct_sub_band_job_capacity(sub_band, records)?;
    let mut jobs = Vec::new();
    budget.reserve_new(&mut jobs, job_capacity)?;

    for code_block in code_blocks_of(&records.precincts, &records.code_blocks, sub_band) {
        if code_block.block_coder != Some(BlockCoder::Part1)
            || !code_block_required_by_index(records, sub_band_index, code_block)
        {
            continue;
        }
        jobs.push(build_classic_code_block_job(
            payload_range_owner,
            code_block,
            sub_band,
            component,
            records,
            main_header,
            budget,
            classic_payloads.as_deref_mut(),
            sub_band_type,
            style,
            dequantization_step,
            num_bitplanes,
        )?);
    }

    Ok(J2kDirectGrayscaleStep::ClassicSubBand(
        J2kOwnedSubBandPlan {
            band_id,
            rect: J2kRect::from(sub_band.area),
            width: sub_band.area.width(),
            height: sub_band.area.height(),
            irreversible_midpoint,
            jobs,
        },
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "the classic job record combines codec metadata with its selected owned or referenced payload representation"
)]
fn build_classic_code_block_job(
    payload_range_owner: PayloadRangeOwner<'_>,
    code_block: &CodeBlockRecord,
    sub_band: &SubBandRecord,
    component: &ComponentParameters,
    records: &TileRecords<'_>,
    main_header: &MainHeader<'_>,
    budget: &mut DecodeAllocationBudget,
    classic_payloads: Option<&mut ClassicPayloadCollector<'_>>,
    sub_band_kind: J2kSubBandType,
    style: J2kCodeBlockStyle,
    dequantization_step: f32,
    num_bitplanes: u8,
) -> Result<J2kOwnedCodeBlockBatchJob> {
    let (data, segments) = collect_classic_payload(
        payload_range_owner,
        code_block,
        component,
        records,
        budget,
        classic_payloads,
    )?;
    Ok(J2kOwnedCodeBlockBatchJob {
        output_x: code_block.area.x.start() - sub_band.area.x.start(),
        output_y: code_block.area.y.start() - sub_band.area.y.start(),
        data,
        segments,
        width: code_block.area.width(),
        height: code_block.area.height(),
        output_stride: sub_band.area.width() as usize,
        missing_bit_planes: code_block.zero_bit_planes,
        number_of_coding_passes: code_block.passes_to_decode,
        total_bitplanes: num_bitplanes,
        roi_shift: component.roi_shift,
        sub_band_type: sub_band_kind,
        style,
        strict: main_header.damage_is_error,
        dequantization_step,
    })
}

fn collect_classic_payload(
    payload_range_owner: PayloadRangeOwner<'_>,
    code_block: &CodeBlockRecord,
    component: &ComponentParameters,
    records: &TileRecords<'_>,
    budget: &mut DecodeAllocationBudget,
    classic_payloads: Option<&mut ClassicPayloadCollector<'_>>,
) -> Result<(Vec<u8>, Vec<J2kCodeBlockSegment>)> {
    let Some(collector) = classic_payloads else {
        return collect_classic_code_block_data(
            code_block,
            &component.coding.parameters.code_block_style,
            records,
            budget,
        );
    };

    let first_range = collector.ranges.len();
    let (range_count, combined_length, segments) = collect_referenced_classic_code_block_data(
        code_block,
        &component.coding.parameters.code_block_style,
        records,
        budget,
        |fragment| collector.push_range(encoded_input_range(payload_range_owner, fragment)?),
    )?;
    collector.push_payload(J2kClassicCodeBlockPayload {
        first_range,
        range_count,
        combined_length,
    })?;
    Ok((Vec::new(), segments))
}

/// Checks that `payloads` covers every HT job's cleanup and refinement bytes,
/// in plan order, and returns how many records the plan consumed.
pub(in crate::j2c::decode::direct_plan) fn validate_ht_payload_records(
    plan: &J2kDirectGrayscalePlan,
    payloads: &[HtCodeBlockPayloadRanges],
) -> Result<usize> {
    let mut next_record = 0_usize;
    for step in &plan.steps {
        match step {
            J2kDirectGrayscaleStep::HtSubBand(sub_band) => {
                for job in &sub_band.jobs {
                    let first = *payloads
                        .get(next_record)
                        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                    next_record = next_record
                        .checked_add(1)
                        .ok_or(ValidationError::ImageTooLarge)?;
                    if first.cleanup.length != job.cleanup_length as usize {
                        return Err(DecodingError::CodeBlockDecodeFailure.into());
                    }
                    let expected_refinement = job.refinement_length as usize;
                    let mut refinement = first.refinement.map_or(0, |range| range.length);
                    if refinement > expected_refinement {
                        return Err(DecodingError::CodeBlockDecodeFailure.into());
                    }
                    while refinement < expected_refinement {
                        let continuation = *payloads
                            .get(next_record)
                            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                        next_record = next_record
                            .checked_add(1)
                            .ok_or(ValidationError::ImageTooLarge)?;
                        let length = continuation
                            .refinement
                            .ok_or(DecodingError::CodeBlockDecodeFailure)?
                            .length;
                        if continuation.cleanup.length != 0 || length == 0 {
                            return Err(DecodingError::CodeBlockDecodeFailure.into());
                        }
                        refinement = refinement
                            .checked_add(length)
                            .ok_or(ValidationError::ImageTooLarge)?;
                        if refinement > expected_refinement {
                            return Err(DecodingError::CodeBlockDecodeFailure.into());
                        }
                    }
                }
            }
            J2kDirectGrayscaleStep::ClassicSubBand(_)
            | J2kDirectGrayscaleStep::Idwt(_)
            | J2kDirectGrayscaleStep::Store(_) => {}
        }
    }
    Ok(next_record)
}

pub(in crate::j2c::decode::direct_plan) fn strip_classic_payload_owners(
    plan: &mut J2kDirectGrayscalePlan,
) -> Result<usize> {
    let mut job_count = 0usize;
    for step in &mut plan.steps {
        match step {
            J2kDirectGrayscaleStep::ClassicSubBand(sub_band) => {
                job_count = job_count
                    .checked_add(sub_band.jobs.len())
                    .ok_or(ValidationError::ImageTooLarge)?;
                for job in &mut sub_band.jobs {
                    job.data = Vec::new();
                }
            }
            J2kDirectGrayscaleStep::HtSubBand(_)
            | J2kDirectGrayscaleStep::Idwt(_)
            | J2kDirectGrayscaleStep::Store(_) => {}
        }
    }
    Ok(job_count)
}

fn encoded_input_range(owner: PayloadRangeOwner<'_>, payload: &[u8]) -> Result<J2kCodestreamRange> {
    let encoded_input_start = owner.encoded_input.as_ptr() as usize;
    let codestream_start = owner.codestream.as_ptr() as usize;
    let codestream_offset = codestream_start
        .checked_sub(encoded_input_start)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let codestream_end = codestream_offset
        .checked_add(owner.codestream.len())
        .ok_or(ValidationError::ImageTooLarge)?;
    if codestream_end > owner.encoded_input.len() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let payload_start = payload.as_ptr() as usize;
    let payload_offset = payload_start
        .checked_sub(codestream_start)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let payload_end = payload_offset
        .checked_add(payload.len())
        .ok_or(ValidationError::ImageTooLarge)?;
    if payload_end > owner.codestream.len() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let offset = codestream_offset
        .checked_add(payload_offset)
        .ok_or(ValidationError::ImageTooLarge)?;
    let end = offset
        .checked_add(payload.len())
        .ok_or(ValidationError::ImageTooLarge)?;
    if end > owner.encoded_input.len() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(J2kCodestreamRange {
        offset,
        length: payload.len(),
    })
}

fn direct_sub_band_job_capacity(
    sub_band: &SubBandRecord,
    records: &TileRecords<'_>,
) -> Result<usize> {
    sub_band
        .precincts
        .clone()
        .map(|idx| records.precincts[idx].code_blocks.len())
        .try_fold(0_usize, |total, count| {
            total
                .checked_add(count)
                .ok_or(ValidationError::ImageTooLarge.into())
        })
}

#[cfg(test)]
mod tests;
