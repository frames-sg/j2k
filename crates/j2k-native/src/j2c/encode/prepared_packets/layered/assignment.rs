// SPDX-License-Identifier: MIT OR Apache-2.0

//! Application of budget-solver results to layered packet state.

use super::super::super::tier1_allocation::Tier1PhaseTracker;
use super::super::super::{
    assign_segment_layers, enforce_segment_layer_monotonicity, LayeredPreparedPacket,
    NativeEncodePipelineError, NativeEncodePipelineResult,
};
use super::ownership::{checked_sum, layered_packets_ownership};
use super::state::LayeredRateControlState;

mod location;
use crate::j2c::codestream_write::BlockCodingMode;
use location::segment_layer_mut;

pub(super) fn apply_budget_assignments(
    layered_packets: &mut [LayeredPreparedPacket],
    layered_packet_capacity: usize,
    rate_control: &LayeredRateControlState,
    layer_count: usize,
    quality_layer_byte_targets: &[u64],
    tracker: &mut Tier1PhaseTracker<'_, '_>,
) -> NativeEncodePipelineResult<()> {
    if quality_layer_byte_targets.is_empty() {
        return Ok(());
    }
    let layered_bytes = layered_packets_ownership(layered_packets, layered_packet_capacity)?;
    for mode in [BlockCodingMode::Classic, BlockCodingMode::HighThroughput] {
        let (candidates, locations, other_candidates, retained_phase, location_mismatch) =
            match mode {
                BlockCodingMode::Classic => (
                    &rate_control.classic_candidates,
                    &rate_control.classic_locations,
                    rate_control.ht_candidate_bytes,
                    "classic PCRD retained owners",
                    "classic PCRD assignment location mismatch",
                ),
                BlockCodingMode::HighThroughput => (
                    &rate_control.ht_candidates,
                    &rate_control.ht_locations,
                    rate_control.classic_candidate_bytes,
                    "HT PCRD retained owners",
                    "HTJ2K segment assignment location mismatch",
                ),
            };
        let retained = checked_sum(
            [
                layered_bytes,
                rate_control.classic_location_bytes,
                rate_control.ht_location_bytes,
                other_candidates,
            ],
            retained_phase,
        )?;
        let assignments = assign_segment_layers(
            mode,
            candidates,
            candidates.capacity(),
            layer_count,
            quality_layer_byte_targets,
            tracker,
            retained,
        )?;
        if assignments.len() != locations.len() {
            return Err(NativeEncodePipelineError::internal_invariant(
                location_mismatch,
            ));
        }
        for (location, layer) in locations.iter().zip(assignments) {
            *segment_layer_mut(layered_packets, location, mode)? = layer;
        }
        enforce_segment_layer_monotonicity(layered_packets, mode);
    }
    Ok(())
}
