// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    add_roi_shift_to_bitplanes, direct_sub_band_job_capacity, encoded_input_range, ht_block_decode,
    ht_code_block_has_decodable_passes, ComponentParameters, DecodeAllocationBudget,
    HtCodeBlockPayloadRanges, HtOwnedCodeBlockBatchJob, HtOwnedSubBandPlan, J2kCodestreamRange,
    J2kDirectBandId, J2kDirectGrayscaleStep, J2kRect, MainHeader, PayloadRangeOwner, Result,
    SubBandRecord, TileRecords, Vec,
};
use crate::error::DecodingError;
use crate::j2c::decode::state::code_blocks_of;
use crate::measures::BlockCoder;

#[expect(
    clippy::too_many_arguments,
    reason = "HT job construction needs the validated band geometry, decode parameters, range owner, and shared budget"
)]
pub(super) fn build_ht_sub_band_step(
    payload_range_owner: PayloadRangeOwner<'_>,
    sub_band: &SubBandRecord,
    sub_band_index: usize,
    band_id: J2kDirectBandId,
    component: &ComponentParameters,
    records: &TileRecords<'_>,
    main_header: &MainHeader<'_>,
    budget: &mut DecodeAllocationBudget,
    mut ht_payloads: Option<&mut Vec<HtCodeBlockPayloadRanges>>,
    dequantization_step: f32,
    irreversible_midpoint: bool,
    num_bitplanes: u8,
) -> Result<J2kDirectGrayscaleStep> {
    let coded_bitplanes = add_roi_shift_to_bitplanes(num_bitplanes, component.roi_shift, 31)?;
    let stripe_causal = component
        .coding
        .parameters
        .code_block_style
        .vertically_causal();
    let job_capacity = direct_sub_band_job_capacity(sub_band, records)?;
    let mut jobs = Vec::new();
    budget.reserve_new(&mut jobs, job_capacity)?;

    for code_block in code_blocks_of(&records.precincts, &records.code_blocks, sub_band) {
        if code_block.block_coder != Some(BlockCoder::HighThroughput)
            || !records.code_block_required(sub_band_index, code_block)
            || !ht_code_block_has_decodable_passes(
                code_block,
                coded_bitplanes,
                main_header.damage_is_error,
            )?
        {
            continue;
        }

        let (data, cleanup_length, refinement_length) = if let Some(payloads) =
            ht_payloads.as_deref_mut()
        {
            append_referenced_payload_records(
                payloads,
                payload_range_owner,
                code_block,
                records,
                budget,
            )?;
            // Referenced jobs read through payload ranges and carry no owned copy.
            let (cleanup, refinement) =
                ht_block_decode::selected_code_block_segment_lengths(code_block, records)?;
            (
                Vec::new(),
                u32::try_from(cleanup).map_err(|_| DecodingError::CodeBlockDecodeFailure)?,
                u32::try_from(refinement).map_err(|_| DecodingError::CodeBlockDecodeFailure)?,
            )
        } else {
            let combined = ht_block_decode::collect_code_block_data(code_block, records, budget)?;
            (
                combined.bytes,
                combined.lengths.cleanup,
                combined.lengths.refinement,
            )
        };
        jobs.push(HtOwnedCodeBlockBatchJob {
            output_x: code_block.area.x.start() - sub_band.area.x.start(),
            output_y: code_block.area.y.start() - sub_band.area.y.start(),
            data,
            cleanup_length,
            refinement_length,
            width: code_block.area.width(),
            height: code_block.area.height(),
            output_stride: sub_band.area.width() as usize,
            missing_bit_planes: code_block.zero_bit_planes,
            number_of_coding_passes: code_block.passes_to_decode,
            num_bitplanes,
            roi_shift: component.roi_shift,
            stripe_causal,
            strict: main_header.damage_is_error,
            dequantization_step,
        });
    }

    Ok(J2kDirectGrayscaleStep::HtSubBand(HtOwnedSubBandPlan {
        band_id,
        rect: J2kRect::from(sub_band.area),
        width: sub_band.area.width(),
        height: sub_band.area.height(),
        irreversible_midpoint,
        jobs,
    }))
}

fn append_referenced_payload_records(
    payloads: &mut Vec<HtCodeBlockPayloadRanges>,
    payload_range_owner: PayloadRangeOwner<'_>,
    code_block: &crate::j2c::build::CodeBlockRecord,
    records: &TileRecords<'_>,
    budget: &mut DecodeAllocationBudget,
) -> Result<()> {
    let first_record = payloads.len();
    ht_block_decode::visit_code_block_segments(code_block, records, |kind, data| {
        let range = encoded_input_range(payload_range_owner, data)?;
        match kind {
            ht_block_decode::HtCodeBlockSegmentKind::Cleanup => {
                budget.reserve_additional(payloads, 1)?;
                payloads.push(HtCodeBlockPayloadRanges {
                    cleanup: range,
                    refinement: None,
                });
            }
            ht_block_decode::HtCodeBlockSegmentKind::Refinement => {
                // An empty refinement piece carries no bytes; recording it
                // would add a payload record the decode cursor has no length
                // for, so the block's payloads fail to add up.
                if range.length == 0 {
                    return Ok(());
                }
                let first = payloads
                    .get_mut(first_record)
                    .ok_or(crate::DecodingError::CodeBlockDecodeFailure)?;
                if first.refinement.is_none() {
                    first.refinement = Some(range);
                } else {
                    budget.reserve_additional(payloads, 1)?;
                    payloads.push(HtCodeBlockPayloadRanges {
                        cleanup: J2kCodestreamRange {
                            offset: range.offset,
                            length: 0,
                        },
                        refinement: Some(range),
                    });
                }
            }
        }
        Ok(())
    })
}
