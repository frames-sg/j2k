// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fallible collection of owned code-block inputs for batched decoding.

use super::{
    add_roi_shift_to_bitplanes, code_block_required_by_index, collect_classic_code_block_data,
    ht_block_decode, ht_code_block_has_decodable_passes, stored_placement, BlockPlacement,
    ComponentParameters, DecodeAllocationBudget, MainHeader, Result, SubBandRecord, TileRecords,
    Vec,
};
use crate::error::ValidationError;
use crate::j2c::decode::state::code_blocks_of;
use crate::measures::BlockCoder;
use crate::J2kCodeBlockSegment;

pub(super) struct PendingHtBlock {
    pub(super) combined: ht_block_decode::JoinedHtSegments,
    pub(super) placement: BlockPlacement,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) zero_bit_planes: u8,
    pub(super) number_of_coding_passes: u8,
}

pub(super) struct PendingClassicBlock {
    pub(super) combined_data: Vec<u8>,
    pub(super) segments: Vec<J2kCodeBlockSegment>,
    pub(super) placement: BlockPlacement,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) zero_bit_planes: u8,
    pub(super) number_of_coding_passes: u8,
}

fn count_code_blocks(
    sub_band_index: usize,
    sub_band: &SubBandRecord,
    records: &TileRecords<'_>,
    coding: BlockCoder,
    additional: impl Fn(&crate::j2c::build::CodeBlockRecord) -> bool,
) -> Result<usize> {
    let mut count = 0usize;
    for code_block in code_blocks_of(&records.precincts, &records.code_blocks, sub_band) {
        if code_block.block_coder == Some(coding)
            && code_block_required_by_index(records, sub_band_index, code_block)
            && additional(code_block)
        {
            count = count.checked_add(1).ok_or(ValidationError::ImageTooLarge)?;
        }
    }
    Ok(count)
}

pub(in crate::j2c::decode) fn count_classic_code_blocks(
    sub_band_index: usize,
    sub_band: &SubBandRecord,
    records: &TileRecords<'_>,
) -> Result<usize> {
    count_code_blocks(sub_band_index, sub_band, records, BlockCoder::Part1, |_| {
        true
    })
}

pub(in crate::j2c::decode) fn count_ht_code_blocks(
    sub_band_index: usize,
    sub_band: &SubBandRecord,
    records: &TileRecords<'_>,
) -> Result<usize> {
    count_code_blocks(
        sub_band_index,
        sub_band,
        records,
        BlockCoder::HighThroughput,
        |block| block.passes_to_decode > 0,
    )
}

#[derive(Clone, Copy)]
struct PendingBlockSource<'a, 'input> {
    sub_band_idx: usize,
    sub_band: &'a SubBandRecord,
    storage: &'a TileRecords<'input>,
    coding: BlockCoder,
    count: usize,
}

fn collect_pending_blocks<T>(
    source: PendingBlockSource<'_, '_>,
    budget: &mut DecodeAllocationBudget,
    mut eligible: impl FnMut(&crate::j2c::build::CodeBlockRecord) -> Result<bool>,
    mut collect: impl FnMut(
        &crate::j2c::build::CodeBlockRecord,
        &mut DecodeAllocationBudget,
    ) -> Result<T>,
) -> Result<Vec<T>> {
    let PendingBlockSource {
        sub_band_idx,
        sub_band,
        storage,
        coding,
        count,
    } = source;
    let mut pending = Vec::new();
    budget.reserve_new(&mut pending, count)?;
    for code_block in code_blocks_of(&storage.precincts, &storage.code_blocks, sub_band) {
        if code_block.block_coder == Some(coding)
            && code_block_required_by_index(storage, sub_band_idx, code_block)
            && eligible(code_block)?
        {
            pending.push(collect(code_block, budget)?);
        }
    }
    Ok(pending)
}

pub(super) fn collect_pending_classic_blocks(
    sub_band_index: usize,
    sub_band: &SubBandRecord,
    component: &ComponentParameters,
    records: &TileRecords<'_>,
    budget: &mut DecodeAllocationBudget,
) -> Result<Vec<PendingClassicBlock>> {
    let count = count_classic_code_blocks(sub_band_index, sub_band, records)?;
    collect_pending_blocks(
        PendingBlockSource {
            sub_band_idx: sub_band_index,
            sub_band,
            storage: records,
            coding: BlockCoder::Part1,
            count,
        },
        budget,
        |_| Ok(true),
        |code_block, budget| {
            let (combined_data, segments) = collect_classic_code_block_data(
                code_block,
                &component.coding.parameters.code_block_style,
                records,
                budget,
            )?;
            Ok(PendingClassicBlock {
                combined_data,
                segments,
                placement: stored_placement(code_block, sub_band),
                width: code_block.area.width(),
                height: code_block.area.height(),
                zero_bit_planes: code_block.zero_bit_planes,
                number_of_coding_passes: code_block.passes_to_decode,
            })
        },
    )
}

pub(super) fn collect_pending_ht_blocks(
    sub_band_index: usize,
    sub_band: &SubBandRecord,
    records: &TileRecords<'_>,
    main_header: &MainHeader<'_>,
    num_bitplanes: u8,
    roi_shift: u8,
    budget: &mut DecodeAllocationBudget,
) -> Result<Vec<PendingHtBlock>> {
    let coded_bitplanes = add_roi_shift_to_bitplanes(num_bitplanes, roi_shift, 31)?;
    let count = count_ht_code_blocks(sub_band_index, sub_band, records)?;
    collect_pending_blocks(
        PendingBlockSource {
            sub_band_idx: sub_band_index,
            sub_band,
            storage: records,
            coding: BlockCoder::HighThroughput,
            count,
        },
        budget,
        |code_block| {
            ht_code_block_has_decodable_passes(
                code_block,
                coded_bitplanes,
                main_header.damage_is_error,
            )
        },
        |code_block, budget| {
            Ok(PendingHtBlock {
                combined: ht_block_decode::collect_code_block_data(code_block, records, budget)?,
                placement: stored_placement(code_block, sub_band),
                width: code_block.area.width(),
                height: code_block.area.height(),
                zero_bit_planes: code_block.zero_bit_planes,
                number_of_coding_passes: code_block.passes_to_decode,
            })
        },
    )
}
