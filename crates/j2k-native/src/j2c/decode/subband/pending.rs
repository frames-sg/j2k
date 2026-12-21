// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fallible collection of owned code-block inputs for batched decoding.

use super::{
    add_roi_shift_to_bitplanes, code_block_required_by_index, collect_classic_code_block_data,
    ht_block_decode, ht_code_block_has_decodable_passes, stored_placement, BlockPlacement,
    ComponentInfo, DecodeAllocationBudget, DecompositionStorage, Header, Result, SubBand, Vec,
};
use crate::error::ValidationError;
use crate::j2c::build::CodeBlockCoding;
use crate::J2kCodeBlockSegment;

pub(super) struct PendingHtBlock {
    pub(super) combined: ht_block_decode::CombinedCodeBlockData,
    pub(super) placement: BlockPlacement,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) missing_bit_planes: u8,
    pub(super) number_of_coding_passes: u8,
}

pub(super) struct PendingClassicBlock {
    pub(super) combined_data: Vec<u8>,
    pub(super) segments: Vec<J2kCodeBlockSegment>,
    pub(super) placement: BlockPlacement,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) missing_bit_planes: u8,
    pub(super) number_of_coding_passes: u8,
}

fn count_code_blocks(
    sub_band_idx: usize,
    sub_band: &SubBand,
    storage: &DecompositionStorage<'_>,
    coding: CodeBlockCoding,
    additional: impl Fn(&crate::j2c::build::CodeBlock) -> bool,
) -> Result<usize> {
    let mut count = 0usize;
    for precinct in sub_band
        .precincts
        .clone()
        .map(|idx| &storage.precincts[idx])
    {
        for code_block_idx in precinct.code_blocks.clone() {
            let code_block = &storage.code_blocks[code_block_idx];
            if code_block.coding == Some(coding)
                && code_block_required_by_index(storage, sub_band_idx, code_block)
                && additional(code_block)
            {
                count = count.checked_add(1).ok_or(ValidationError::ImageTooLarge)?;
            }
        }
    }
    Ok(count)
}

pub(in crate::j2c::decode) fn count_classic_code_blocks(
    sub_band_idx: usize,
    sub_band: &SubBand,
    storage: &DecompositionStorage<'_>,
) -> Result<usize> {
    count_code_blocks(
        sub_band_idx,
        sub_band,
        storage,
        CodeBlockCoding::Classic,
        |_| true,
    )
}

pub(in crate::j2c::decode) fn count_ht_code_blocks(
    sub_band_idx: usize,
    sub_band: &SubBand,
    storage: &DecompositionStorage<'_>,
) -> Result<usize> {
    count_code_blocks(
        sub_band_idx,
        sub_band,
        storage,
        CodeBlockCoding::HighThroughput,
        |block| block.number_of_coding_passes > 0,
    )
}

#[derive(Clone, Copy)]
struct PendingBlockSource<'a, 'input> {
    sub_band_idx: usize,
    sub_band: &'a SubBand,
    storage: &'a DecompositionStorage<'input>,
    coding: CodeBlockCoding,
    count: usize,
}

fn collect_pending_blocks<T>(
    source: PendingBlockSource<'_, '_>,
    budget: &mut DecodeAllocationBudget,
    mut eligible: impl FnMut(&crate::j2c::build::CodeBlock) -> Result<bool>,
    mut collect: impl FnMut(&crate::j2c::build::CodeBlock, &mut DecodeAllocationBudget) -> Result<T>,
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
    for precinct in sub_band
        .precincts
        .clone()
        .map(|idx| &storage.precincts[idx])
    {
        for code_block in precinct
            .code_blocks
            .clone()
            .map(|idx| &storage.code_blocks[idx])
        {
            if code_block.coding == Some(coding)
                && code_block_required_by_index(storage, sub_band_idx, code_block)
                && eligible(code_block)?
            {
                pending.push(collect(code_block, budget)?);
            }
        }
    }
    Ok(pending)
}

pub(super) fn collect_pending_classic_blocks(
    sub_band_idx: usize,
    sub_band: &SubBand,
    component_info: &ComponentInfo,
    storage: &DecompositionStorage<'_>,
    budget: &mut DecodeAllocationBudget,
) -> Result<Vec<PendingClassicBlock>> {
    let count = count_classic_code_blocks(sub_band_idx, sub_band, storage)?;
    collect_pending_blocks(
        PendingBlockSource {
            sub_band_idx,
            sub_band,
            storage,
            coding: CodeBlockCoding::Classic,
            count,
        },
        budget,
        |_| Ok(true),
        |code_block, budget| {
            let (combined_data, segments) = collect_classic_code_block_data(
                code_block,
                &component_info.coding_style.parameters.code_block_style,
                storage,
                budget,
            )?;
            Ok(PendingClassicBlock {
                combined_data,
                segments,
                placement: stored_placement(code_block, sub_band),
                width: code_block.rect.width(),
                height: code_block.rect.height(),
                missing_bit_planes: code_block.missing_bit_planes,
                number_of_coding_passes: code_block.number_of_coding_passes,
            })
        },
    )
}

pub(super) fn collect_pending_ht_blocks(
    sub_band_idx: usize,
    sub_band: &SubBand,
    storage: &DecompositionStorage<'_>,
    header: &Header<'_>,
    num_bitplanes: u8,
    roi_shift: u8,
    budget: &mut DecodeAllocationBudget,
) -> Result<Vec<PendingHtBlock>> {
    let coded_bitplanes = add_roi_shift_to_bitplanes(num_bitplanes, roi_shift, 31)?;
    let count = count_ht_code_blocks(sub_band_idx, sub_band, storage)?;
    collect_pending_blocks(
        PendingBlockSource {
            sub_band_idx,
            sub_band,
            storage,
            coding: CodeBlockCoding::HighThroughput,
            count,
        },
        budget,
        |code_block| ht_code_block_has_decodable_passes(code_block, coded_bitplanes, header.strict),
        |code_block, budget| {
            Ok(PendingHtBlock {
                combined: ht_block_decode::collect_code_block_data(code_block, storage, budget)?,
                placement: stored_placement(code_block, sub_band),
                width: code_block.rect.width(),
                height: code_block.rect.height(),
                missing_bit_planes: code_block.missing_bit_planes,
                number_of_coding_passes: code_block.number_of_coding_passes,
            })
        },
    )
}
