// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multi-layer rate-control model and focused assignment/contribution modules.

use super::{bitplane_encode, CodeBlockStyle, Vec};

mod assignment;
pub(super) use assignment::{assign_segment_layers, enforce_segment_layer_monotonicity};
mod contributions;
pub(super) use contributions::{
    classic_layer_contributions_accounted, classic_unbudgeted_segment_layers_accounted,
    ht_layer_contributions_accounted, ht_segment_count, ht_segment_rate,
    ht_unbudgeted_segment_layers_accounted,
};

pub(super) fn classic_multilayer_code_block_style() -> CodeBlockStyle {
    CodeBlockStyle::TERMINATE_EACH_PASS
}

pub(super) struct LayeredPreparedPacket {
    pub(super) component: u16,
    pub(super) resolution: u32,
    pub(super) precinct: u64,
    pub(super) subbands: Vec<LayeredPreparedSubband>,
}

pub(super) struct LayeredPreparedSubband {
    pub(super) blocks_across: u32,
    pub(super) blocks_down: u32,
    pub(super) blocks: Vec<LayeredPreparedBlock>,
}

pub(super) enum LayeredPreparedBlock {
    Classic {
        encoded: bitplane_encode::EncodedPart1Block,
        segment_layers: Vec<usize>,
    },
    HighThroughput {
        encoded: bitplane_encode::EncodedBlock,
        segment_layers: Vec<usize>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct SegmentAssignmentCandidate {
    pub(super) block_index: usize,
    pub(super) segment_index: usize,
    pub(super) rate: u64,
    pub(super) distortion_delta: f64,
}

#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::struct_field_names,
    reason = "the repeated _idx suffix distinguishes every nested packet location coordinate"
)]
pub(super) struct SegmentLocation {
    pub(super) packet_idx: usize,
    pub(super) subband_idx: usize,
    pub(super) block_idx: usize,
    pub(super) segment_idx: usize,
}

struct ClassicLayerBudgetAllocator {
    cumulative_targets: Vec<u64>,
    cumulative_used: Vec<u64>,
}

impl ClassicLayerBudgetAllocator {
    fn is_budgeted(&self) -> bool {
        !self.cumulative_targets.is_empty()
    }

    fn assign_segment(
        &mut self,
        min_layer: usize,
        data_length: u64,
    ) -> Result<usize, &'static str> {
        if !self.is_budgeted() {
            return Ok(min_layer);
        }

        let rate = data_length;
        let last_layer = self
            .cumulative_targets
            .len()
            .checked_sub(1)
            .ok_or("quality layer target count underflow")?;
        for layer_idx in min_layer..last_layer {
            if self.layer_can_accept(layer_idx, rate)? {
                self.record_segment(layer_idx, rate)?;
                return Ok(layer_idx);
            }
        }
        self.record_segment(last_layer, rate)?;
        Ok(last_layer)
    }

    fn layer_can_accept(&self, layer_idx: usize, rate: u64) -> Result<bool, &'static str> {
        for cumulative_idx in layer_idx..self.cumulative_targets.len() {
            let used = self.cumulative_used[cumulative_idx]
                .checked_add(rate)
                .ok_or("quality layer byte budget overflow")?;
            if used > self.cumulative_targets[cumulative_idx] {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn record_segment(&mut self, layer_idx: usize, rate: u64) -> Result<(), &'static str> {
        for used in &mut self.cumulative_used[layer_idx..] {
            *used = used
                .checked_add(rate)
                .ok_or("quality layer byte budget overflow")?;
        }
        Ok(())
    }
}

pub(super) fn classic_rate_target_tolerance(target: u64) -> u64 {
    (target / 100).max(512)
}
