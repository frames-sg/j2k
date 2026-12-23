// SPDX-License-Identifier: MIT OR Apache-2.0

//! Peak decode workspace, sampled at stage boundaries for tests and profiling.

use core::mem::size_of;

use super::{TileRecords, TileWorkspace};
use crate::Result;

/// Decode workspace bytes live at one sampled point, by owner.
///
/// Covers what the decoder context owns, plus allocations a stage holds
/// outside it that the caller adds in (the windowed IDWT's level buffers, the
/// region precinct selection and the tile-wide Tier-1 plan). The parsed
/// codestream graph and the caller's output buffer are not included.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkspaceBytes {
    /// Sub-band coefficient storage.
    pub(crate) coefficients: usize,
    /// Decoded component planes (`component_planes`).
    pub(crate) channels: usize,
    /// IDWT output, scratch and window buffers.
    pub(crate) idwt: usize,
    /// Tier-1 code-block decode workspaces.
    pub(crate) tier1: usize,
    /// Decomposition, precinct, code-block, layer, segment and tag-tree storage.
    pub(crate) structure: usize,
}

impl WorkspaceBytes {
    pub(crate) fn sample(workspace: &TileWorkspace, records: &TileRecords<'_>) -> Result<Self> {
        Ok(Self {
            coefficients: capacity_bytes::<f32>(records.coefficients_f32.capacity())
                .saturating_add(capacity_bytes::<i64>(records.coefficients_i64.capacity())),
            channels: workspace.retained_channel_bytes()?,
            idwt: workspace.idwt_capacity_bytes()?,
            tier1: workspace.tier1_capacity_bytes()?,
            structure: structure_bytes(records),
        })
    }

    pub(crate) fn with_idwt(self, bytes: usize) -> Self {
        Self {
            idwt: self.idwt.saturating_add(bytes),
            ..self
        }
    }

    pub(crate) fn with_structure(self, bytes: usize) -> Self {
        Self {
            structure: self.structure.saturating_add(bytes),
            ..self
        }
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn with_tier1(self, bytes: usize) -> Self {
        Self {
            tier1: self.tier1.saturating_add(bytes),
            ..self
        }
    }

    /// The per-owner sum of two samples live at the same time.
    #[cfg(feature = "parallel")]
    pub(crate) fn plus(self, other: Self) -> Self {
        Self {
            coefficients: self.coefficients.saturating_add(other.coefficients),
            channels: self.channels.saturating_add(other.channels),
            idwt: self.idwt.saturating_add(other.idwt),
            tier1: self.tier1.saturating_add(other.tier1),
            structure: self.structure.saturating_add(other.structure),
        }
    }

    pub(crate) fn total(self) -> usize {
        self.coefficients
            .saturating_add(self.channels)
            .saturating_add(self.idwt)
            .saturating_add(self.tier1)
            .saturating_add(self.structure)
    }
}

/// Keeps the sample with the largest total seen during one decode.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkspacePeak(WorkspaceBytes);

impl WorkspacePeak {
    pub(crate) fn record(&mut self, sample: WorkspaceBytes) {
        if sample.total() > self.0.total() {
            self.0 = sample;
        }
    }

    pub(crate) fn bytes(self) -> WorkspaceBytes {
        self.0
    }
}

/// Samples the context and storage, adding `extra_structure_bytes` held
/// outside them, into the decode's peak.
pub(crate) fn record_workspace(
    workspace: &mut TileWorkspace,
    records: &TileRecords<'_>,
    extra_structure_bytes: usize,
) -> Result<()> {
    let sample = WorkspaceBytes::sample(workspace, records)?.with_structure(extra_structure_bytes);
    workspace.debug_counters.workspace_peak.record(sample);
    Ok(())
}

fn structure_bytes(records: &TileRecords<'_>) -> usize {
    [
        capacity_bytes::<super::SegmentShareRecord<'_>>(records.segment_shares.capacity()),
        capacity_bytes::<super::LayerRecord>(records.layers.capacity()),
        capacity_bytes::<super::CodeBlockRecord>(records.code_blocks.capacity()),
        capacity_bytes::<super::PrecinctRecord>(records.precincts.capacity()),
        capacity_bytes::<super::TagTreeNode>(records.tag_tree_nodes.capacity()),
        capacity_bytes::<super::SubBandRecord>(records.sub_bands.capacity()),
        capacity_bytes::<super::DecompositionLevelRecord>(records.decomposition_levels.capacity()),
        capacity_bytes::<super::TileComponentRecord>(records.tile_components.capacity()),
    ]
    .into_iter()
    .fold(0, usize::saturating_add)
}

fn capacity_bytes<T>(capacity: usize) -> usize {
    capacity.saturating_mul(size_of::<T>())
}
