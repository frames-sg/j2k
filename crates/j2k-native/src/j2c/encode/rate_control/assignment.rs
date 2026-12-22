// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared ordering and monotonicity rules for layer assignment.

use super::super::{
    BlockCodingMode, NativeEncodePipelineError, NativeEncodePipelineResult, Ordering,
};
use super::{LayeredPreparedBlock, LayeredPreparedPacket, SegmentAssignmentCandidate};

mod accounted;
pub(in crate::j2c::encode) use accounted::assign_segment_layers;
#[cfg(test)]
mod legacy;
#[cfg(test)]
pub(in crate::j2c::encode) use legacy::{
    assign_classic_segment_layers_by_slope, assign_ht_segment_layers_by_budget,
};

fn ordered_candidate_block_count(
    positions: impl IntoIterator<Item = (usize, usize)>,
    invalid_order: &'static str,
) -> NativeEncodePipelineResult<usize> {
    let mut previous: Option<(usize, usize)> = None;
    for position @ (block_index, segment_index) in positions {
        let valid = match previous {
            None => segment_index == 0,
            Some((previous_block, previous_segment)) if block_index == previous_block => {
                previous_segment.checked_add(1) == Some(segment_index)
            }
            Some((previous_block, _)) => block_index > previous_block && segment_index == 0,
        };
        if !valid {
            return Err(NativeEncodePipelineError::internal_invariant(invalid_order));
        }
        previous = Some(position);
    }
    previous.map_or(Ok(0), |(block_index, _)| {
        block_index.checked_add(1).ok_or_else(|| {
            NativeEncodePipelineError::arithmetic_overflow("PCRD candidate block count")
        })
    })
}

fn compare_segment_candidates(
    candidates: &[SegmentAssignmentCandidate],
    left: usize,
    right: usize,
) -> Ordering {
    let left_candidate = candidates[left];
    let right_candidate = candidates[right];
    pcrd_slope(right_candidate.rate, right_candidate.distortion_delta)
        .partial_cmp(&pcrd_slope(
            left_candidate.rate,
            left_candidate.distortion_delta,
        ))
        .unwrap_or(Ordering::Equal)
        .then_with(|| left_candidate.block_index.cmp(&right_candidate.block_index))
        .then_with(|| {
            left_candidate
                .segment_index
                .cmp(&right_candidate.segment_index)
        })
}

#[expect(
    clippy::cast_precision_loss,
    reason = "PCRD rates are bounded payload sizes and f64 provides stable ordering for the supported block limits"
)]
fn pcrd_slope(rate: u64, distortion_delta: f64) -> f64 {
    if rate == 0 {
        return f64::INFINITY;
    }
    distortion_delta / rate as f64
}

fn enforce_assignment_monotonicity(
    candidates: &[SegmentAssignmentCandidate],
    assignments: &mut [usize],
) {
    for candidate_idx in 0..candidates.len() {
        let candidate = candidates[candidate_idx];
        let min_layer = candidates
            .iter()
            .enumerate()
            .filter(|(_, prior)| {
                prior.block_index == candidate.block_index
                    && prior.segment_index <= candidate.segment_index
            })
            .map(|(prior_idx, _)| assignments[prior_idx])
            .max()
            .unwrap_or(0);
        assignments[candidate_idx] = assignments[candidate_idx].max(min_layer);
    }
}

pub(in crate::j2c::encode) fn enforce_segment_layer_monotonicity(
    layered_packets: &mut [LayeredPreparedPacket],
    mode: BlockCodingMode,
) {
    for packet in layered_packets {
        for subband in &mut packet.subbands {
            for block in &mut subband.blocks {
                let ((
                    BlockCodingMode::Classic,
                    LayeredPreparedBlock::Classic { segment_layers, .. },
                )
                | (
                    BlockCodingMode::HighThroughput,
                    LayeredPreparedBlock::HighThroughput { segment_layers, .. },
                )) = (mode, block)
                else {
                    continue;
                };
                let mut minimum = 0;
                for layer in segment_layers {
                    minimum = minimum.max(*layer);
                    *layer = minimum;
                }
            }
        }
    }
}
