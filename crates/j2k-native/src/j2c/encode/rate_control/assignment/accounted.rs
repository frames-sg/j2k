// SPDX-License-Identifier: MIT OR Apache-2.0

//! Session-accounted candidate workspaces and segment assignments.

use super::super::super::allocation::{checked_add_bytes, checked_element_bytes};
use super::super::super::options::encode_rule_error;
use super::super::super::tier1_allocation::Tier1PhaseTracker;
use super::super::super::{NativeEncodePipelineError, NativeEncodePipelineResult, Vec};
use super::super::{
    classic_rate_target_tolerance, ClassicLayerBudgetAllocator, SegmentAssignmentCandidate,
};
use super::{
    compare_segment_candidates, enforce_assignment_monotonicity, ordered_candidate_block_count,
};

use crate::j2c::codestream_write::BlockCodingMode;

// Allocation diagnostics carry the codec name without allocating a string.
macro_rules! phase {
    ($mode:expr, $phase:literal) => {
        match $mode {
            BlockCodingMode::Classic => concat!("classic PCRD ", $phase),
            BlockCodingMode::HighThroughput => concat!("HT PCRD ", $phase),
        }
    };
}

struct AssignmentWorkspace {
    allocator: ClassicLayerBudgetAllocator,
    assignments: Vec<usize>,
    block_frontiers: Vec<Option<usize>>,
    block_min_layers: Vec<usize>,
}

impl AssignmentWorkspace {
    fn assign_frontiers(
        &mut self,
        candidates: &[SegmentAssignmentCandidate],
        underflow: &'static str,
        block_mismatch: &'static str,
    ) -> NativeEncodePipelineResult<()> {
        for _ in 0..candidates.len() {
            let candidate_idx = self
                .block_frontiers
                .iter()
                .filter_map(|candidate| *candidate)
                .min_by(|&left, &right| compare_segment_candidates(candidates, left, right))
                .ok_or_else(|| NativeEncodePipelineError::internal_invariant(underflow))?;
            let SegmentAssignmentCandidate {
                block_index, rate, ..
            } = candidates[candidate_idx];
            let min_layer = *self
                .block_min_layers
                .get(block_index)
                .ok_or_else(|| NativeEncodePipelineError::internal_invariant(block_mismatch))?;
            let layer = self
                .allocator
                .assign_segment(min_layer, rate)
                .map_err(NativeEncodePipelineError::arithmetic_overflow)?;
            self.assignments[candidate_idx] = layer;
            self.block_min_layers[block_index] = layer;
            self.block_frontiers[block_index] = candidate_idx.checked_add(1).filter(|&next| {
                candidates
                    .get(next)
                    .is_some_and(|candidate| candidate.block_index == block_index)
            });
        }
        Ok(())
    }
}

pub(in crate::j2c::encode) fn assign_segment_layers(
    mode: BlockCodingMode,
    candidates: &[SegmentAssignmentCandidate],
    candidate_capacity: usize,
    layer_count: usize,
    cumulative_targets: &[u64],
    tracker: &mut Tier1PhaseTracker<'_, '_>,
    retained_live_bytes: usize,
) -> NativeEncodePipelineResult<Vec<usize>> {
    let block_count = validate_assignment_inputs(
        mode,
        candidates,
        candidate_capacity,
        layer_count,
        cumulative_targets,
    )?;
    if mode == BlockCodingMode::Classic && candidates.is_empty() {
        return Ok(Vec::new());
    }
    let mut workspace = try_assignment_workspace(
        mode,
        candidates,
        candidate_capacity,
        (layer_count, cumulative_targets),
        block_count,
        tracker,
        retained_live_bytes,
    )?;
    workspace.assign_frontiers(
        candidates,
        if mode == BlockCodingMode::Classic {
            "classic PCRD candidate queue underflow"
        } else {
            "HTJ2K PCRD candidate queue underflow"
        },
        if mode == BlockCodingMode::Classic {
            "classic PCRD block index mismatch"
        } else {
            "HTJ2K segment candidate block index mismatch"
        },
    )?;
    enforce_assignment_monotonicity(candidates, &mut workspace.assignments);
    Ok(workspace.assignments)
}

fn validate_assignment_inputs(
    mode: BlockCodingMode,
    candidates: &[SegmentAssignmentCandidate],
    candidate_capacity: usize,
    layer_count: usize,
    cumulative_targets: &[u64],
) -> NativeEncodePipelineResult<usize> {
    if !cumulative_targets.is_empty() && cumulative_targets.len() != layer_count {
        return Err(NativeEncodePipelineError::invalid_input(
            "quality layer byte target count must match quality layer count",
        ));
    }
    crate::encode_rules::validate_quality_layer_targets(cumulative_targets)
        .map_err(encode_rule_error)?;
    if candidate_capacity < candidates.len() {
        return Err(NativeEncodePipelineError::internal_invariant(phase!(
            mode,
            "candidate capacity is smaller than its length"
        )));
    }
    ordered_candidate_block_count(
        candidates
            .iter()
            .map(|candidate| (candidate.block_index, candidate.segment_index)),
        if mode == BlockCodingMode::Classic {
            "classic PCRD candidates are not grouped in segment order"
        } else {
            "HTJ2K PCRD candidates are not grouped in segment order"
        },
    )
}

fn try_assignment_workspace(
    mode: BlockCodingMode,
    candidates: &[SegmentAssignmentCandidate],
    candidate_capacity: usize,
    layers: (usize, &[u64]),
    block_count: usize,
    tracker: &mut Tier1PhaseTracker<'_, '_>,
    retained_live_bytes: usize,
) -> NativeEncodePipelineResult<AssignmentWorkspace> {
    let (layer_count, cumulative_targets) = layers;
    let candidate_bytes = checked_element_bytes::<SegmentAssignmentCandidate>(
        candidate_capacity,
        phase!(mode, "candidates"),
    )?;
    let fixed = checked_add_bytes(
        retained_live_bytes,
        candidate_bytes,
        phase!(mode, "retained owners"),
    )?;
    let (mut targets, target_bytes) = tracker.try_vec::<u64>(
        cumulative_targets.len(),
        [fixed],
        phase!(mode, "cumulative targets"),
    )?;
    for &target in cumulative_targets {
        targets.push(target.saturating_add(classic_rate_target_tolerance(target)));
    }
    let (mut used, used_bytes) = tracker.try_vec::<u64>(
        cumulative_targets.len(),
        [fixed, target_bytes],
        phase!(mode, "cumulative usage"),
    )?;
    used.resize(cumulative_targets.len(), 0);
    let allocator = ClassicLayerBudgetAllocator {
        cumulative_targets: targets,
        cumulative_used: used,
    };
    let base = [fixed, target_bytes, used_bytes];
    // Keep the codec's original reservation order and charge allocator-returned capacities.
    let reserve_frontiers = |tracker: &mut Tier1PhaseTracker<'_, '_>, extra| {
        tracker.try_vec::<Option<usize>>(
            block_count,
            base.into_iter().chain([extra]),
            phase!(mode, "block frontiers"),
        )
    };
    let reserve_minimums = |tracker: &mut Tier1PhaseTracker<'_, '_>, extra| {
        tracker.try_vec::<usize>(
            block_count,
            base.into_iter().chain([extra]),
            phase!(mode, "block minimum layers"),
        )
    };
    let ((mut block_frontiers, frontier_bytes), (mut block_min_layers, minimum_bytes)) = match mode
    {
        BlockCodingMode::Classic => {
            let frontiers = reserve_frontiers(tracker, 0)?;
            let minimums = reserve_minimums(tracker, frontiers.1)?;
            (frontiers, minimums)
        }
        BlockCodingMode::HighThroughput => {
            let minimums = reserve_minimums(tracker, 0)?;
            let frontiers = reserve_frontiers(tracker, minimums.1)?;
            (frontiers, minimums)
        }
    };
    block_frontiers.resize(block_count, None);
    block_min_layers.resize(block_count, 0);
    for (candidate_index, candidate) in candidates.iter().enumerate() {
        if candidate.segment_index == 0 {
            block_frontiers[candidate.block_index] = Some(candidate_index);
        }
    }
    let live = [
        fixed,
        target_bytes,
        used_bytes,
        frontier_bytes,
        minimum_bytes,
    ];
    let (mut assignments, assignment_bytes) =
        tracker.try_vec::<usize>(candidates.len(), live, phase!(mode, "segment assignments"))?;
    assignments.resize(candidates.len(), layer_count.saturating_sub(1));
    tracker.check(
        live.into_iter().chain([assignment_bytes]),
        phase!(mode, "workspace"),
    )?;
    Ok(AssignmentWorkspace {
        allocator,
        assignments,
        block_frontiers,
        block_min_layers,
    })
}
