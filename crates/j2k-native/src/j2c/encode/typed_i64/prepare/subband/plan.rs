// SPDX-License-Identifier: MIT OR Apache-2.0

//! Validated packed-subband geometry and prepared-output metadata.

use alloc::vec::Vec;

use super::PackedSubbandRequest;
use crate::j2c::encode::{
    NativeEncodePipelineError, NativeEncodePipelineResult, PreparedEncodeCodeBlock,
    PreparedEncodeSubband,
};

#[derive(Clone, Copy)]
pub(super) struct PackedSubbandPlan {
    pub(super) origin: (u32, u32),
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) total_bitplanes: u8,
    pub(super) blocks_across: u32,
    pub(super) blocks_down: u32,
    pub(super) block_count: usize,
}

impl PackedSubbandPlan {
    pub(super) fn try_new(
        request: &PackedSubbandRequest<'_, '_>,
    ) -> NativeEncodePipelineResult<Self> {
        let exponent = u8::try_from(request.step_size.exponent).map_err(|_| {
            NativeEncodePipelineError::internal_invariant(
                "quantization exponent exceeds supported range",
            )
        })?;
        let total_bitplanes = request
            .settings
            .guard_bits
            .saturating_add(exponent)
            .saturating_sub(1)
            .checked_add(request.settings.roi_shift)
            .ok_or_else(|| {
                NativeEncodePipelineError::unsupported(
                    "ROI maxshift exceeds supported coded bitplane count",
                )
            })?;
        let width = request.view.width();
        let height = request.view.height();
        let blocks_across = crate::j2c::encode::tile_grid::block_count(
            request.origin.0,
            width,
            request.settings.cb_width,
        )?;
        let blocks_down = crate::j2c::encode::tile_grid::block_count(
            request.origin.1,
            height,
            request.settings.cb_height,
        )?;
        let block_count = usize::try_from(blocks_across)
            .map_err(|_| {
                NativeEncodePipelineError::arithmetic_overflow("code-block count exceeds usize")
            })?
            .checked_mul(usize::try_from(blocks_down).map_err(|_| {
                NativeEncodePipelineError::arithmetic_overflow("code-block count exceeds usize")
            })?)
            .ok_or_else(|| NativeEncodePipelineError::arithmetic_overflow("code-block count"))?;
        Ok(Self {
            origin: request.origin,
            width,
            height,
            total_bitplanes,
            blocks_across,
            blocks_down,
            block_count,
        })
    }
}

pub(super) fn empty_prepared_subband(
    request: &PackedSubbandRequest<'_, '_>,
) -> PreparedEncodeSubband {
    PreparedEncodeSubband {
        origin: request.origin,
        code_blocks: Vec::new(),
        preencoded_ht_code_blocks: None,
        preencoded_ht_maximum_cleanup_magnitude: None,
        blocks_across: 0,
        blocks_down: 0,
        code_block_width: request.settings.cb_width,
        code_block_height: request.settings.cb_height,
        width: request.view.width(),
        height: request.view.height(),
        sub_band_kind: request.sub_band_kind,
        total_bitplanes: 0,
        block_coding_mode: request.settings.block_coding_mode,
        ht_target_coding_passes: request.settings.ht_target_coding_passes,
    }
}

pub(super) fn prepared_subband(
    request: &PackedSubbandRequest<'_, '_>,
    plan: PackedSubbandPlan,
    code_blocks: Vec<PreparedEncodeCodeBlock>,
) -> PreparedEncodeSubband {
    PreparedEncodeSubband {
        origin: request.origin,
        code_blocks,
        preencoded_ht_code_blocks: None,
        preencoded_ht_maximum_cleanup_magnitude: None,
        blocks_across: plan.blocks_across,
        blocks_down: plan.blocks_down,
        code_block_width: request.settings.cb_width,
        code_block_height: request.settings.cb_height,
        width: plan.width,
        height: plan.height,
        sub_band_kind: request.sub_band_kind,
        total_bitplanes: plan.total_bitplanes,
        block_coding_mode: request.settings.block_coding_mode,
        ht_target_coding_passes: request.settings.ht_target_coding_passes,
    }
}
