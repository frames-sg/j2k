// SPDX-License-Identifier: MIT OR Apache-2.0

//! Aggregate planning and reusable-capacity policy for decomposition storage.

use super::{
    CodeBlockRecord, DecompositionLevelRecord, LayerRecord, PrecinctRecord, SegmentShareRecord,
    SubBandRecord, SCRATCH_PRECINCTS,
};
use crate::error::{DecodingError, Result, ValidationError};
use crate::j2c::decode::{TileComponentRecord, TileRecords};
use crate::j2c::tag_tree::TagTreeNode;
use crate::j2c::tile::TileToDecode;
use crate::tiles::Rect;
use crate::DEFAULT_MAX_DECODE_BYTES;
use core::mem::size_of;

mod plan;
mod reuse;

pub(super) use plan::tag_tree_node_count;
pub(in crate::j2c) use plan::{global_code_block_count, IdwtWorkspaceTracker};
pub(super) use reuse::push_preallocated;

/// How sub-band coefficient ranges share [`TileRecords::coefficients_f32`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CoefficientLayout {
    /// Every component has its own ranges, and all are live together.
    #[default]
    Tile,
    /// Each component's ranges start at zero in one buffer sized to the
    /// largest component. A component's Tier-1, IDWT and store must finish
    /// before the next component is decoded into the buffer.
    Component,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BuildWorkspace {
    DecodePixels {
        skipped_resolution_levels: u8,
        coefficient_layout: CoefficientLayout,
    },
    CoefficientsOnly,
    /// Plans code blocks without allocating coefficient storage. Sub-band
    /// coefficient ranges are logical only; nothing may index storage by them.
    MetadataOnly,
}

impl BuildWorkspace {
    pub(super) fn active_decomposition_count(self, total_count: usize) -> Option<usize> {
        match self {
            Self::DecodePixels {
                skipped_resolution_levels,
                ..
            } => Some(total_count.saturating_sub(usize::from(skipped_resolution_levels))),
            Self::CoefficientsOnly | Self::MetadataOnly => None,
        }
    }

    pub(crate) fn coefficient_layout(self) -> CoefficientLayout {
        match self {
            Self::DecodePixels {
                coefficient_layout, ..
            } => coefficient_layout,
            Self::CoefficientsOnly | Self::MetadataOnly => CoefficientLayout::Tile,
        }
    }
}

/// Logical counts of the records every built tile owns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::j2c) struct RecordCounts {
    pub(in crate::j2c) tile_decompositions: usize,
    pub(in crate::j2c) decompositions: usize,
    pub(in crate::j2c) sub_bands: usize,
    pub(in crate::j2c) precincts: usize,
    pub(in crate::j2c) code_blocks: usize,
    pub(in crate::j2c) layers: usize,
    pub(in crate::j2c) tag_tree_nodes: usize,
}

impl RecordCounts {
    /// These records' exact bytes, independent of the decode allocation cap.
    pub(in crate::j2c) fn checked_bytes(self) -> Result<usize> {
        let mut total = 0usize;
        let mut include = |size: usize, count: usize| -> Result<()> {
            total = size
                .checked_mul(count)
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or(ValidationError::ImageTooLarge)?;
            Ok(())
        };
        include(size_of::<TileComponentRecord>(), self.tile_decompositions)?;
        include(size_of::<DecompositionLevelRecord>(), self.decompositions)?;
        include(size_of::<SubBandRecord>(), self.sub_bands)?;
        include(size_of::<PrecinctRecord>(), self.precincts)?;
        include(size_of::<CodeBlockRecord>(), self.code_blocks)?;
        include(size_of::<LayerRecord>(), self.layers)?;
        include(size_of::<TagTreeNode>(), self.tag_tree_nodes)?;
        Ok(total)
    }
}

pub(super) struct DecompositionAllocationPlan {
    retained_baseline_bytes: usize,
    pub(super) total_bytes: usize,
    pub(super) coefficients: usize,
    pub(super) tile_decompositions: usize,
    pub(super) decompositions: usize,
    pub(super) sub_bands: usize,
    pub(super) precincts: usize,
    pub(super) code_blocks: usize,
    pub(super) layers: usize,
    /// Layer records of the code-blocks a region decode only parses. They are
    /// never built but are charged like built ones, so the budget rejects a
    /// tile exactly where building every code-block's layers would.
    pub(super) parse_only_layers: usize,
    pub(super) tag_tree_nodes: usize,
    /// Code-blocks and tag-tree nodes of the precincts a region decode
    /// parses in scratch. Like `parse_only_layers`, they are charged but
    /// never built, except for the scratch moved to the built counts.
    pub(super) parse_only_code_blocks: usize,
    pub(super) parse_only_tag_tree_nodes: usize,
    /// The largest precinct parsed in each scratch slot: its code-blocks,
    /// and the nodes of one tag tree, zero when the slot is unused.
    /// LL and HL use slot 0, LH slot 1, and HH slot 2.
    pub(super) scratch_code_blocks: [usize; SCRATCH_PRECINCTS],
    pub(super) scratch_tree_nodes: [usize; SCRATCH_PRECINCTS],
    /// Precincts a region decode never parses. They get no precinct record
    /// or tag-tree roots, but both are charged, so the budget rejects a
    /// tile where storing every precinct would.
    pub(super) unbuilt_precincts: usize,
    exact_integer_decode: bool,
    include_roi_workspace: bool,
    /// Region decode plans coefficients and the whole-plane IDWT workspace
    /// after the ROI plan, so neither is part of this structural plan.
    defer_coefficients: bool,
    workspace: BuildWorkspace,
}

impl DecompositionAllocationPlan {
    fn new(
        retained_baseline_bytes: usize,
        exact_integer_decode: bool,
        include_roi_workspace: bool,
        workspace: BuildWorkspace,
    ) -> Result<Self> {
        if retained_baseline_bytes > DEFAULT_MAX_DECODE_BYTES {
            return Err(ValidationError::ImageTooLarge.into());
        }
        Ok(Self {
            retained_baseline_bytes,
            total_bytes: retained_baseline_bytes,
            coefficients: 0,
            tile_decompositions: 0,
            decompositions: 0,
            sub_bands: 0,
            precincts: 0,
            code_blocks: 0,
            layers: 0,
            parse_only_layers: 0,
            tag_tree_nodes: 0,
            parse_only_code_blocks: 0,
            parse_only_tag_tree_nodes: 0,
            scratch_code_blocks: [0; SCRATCH_PRECINCTS],
            scratch_tree_nodes: [0; SCRATCH_PRECINCTS],
            unbuilt_precincts: 0,
            exact_integer_decode,
            include_roi_workspace,
            defer_coefficients: include_roi_workspace
                && matches!(workspace, BuildWorkspace::DecodePixels { .. }),
            workspace,
        })
    }

    pub(super) fn coefficient_storage_len(&self) -> usize {
        if self.workspace == BuildWorkspace::MetadataOnly || self.defer_coefficients {
            0
        } else {
            self.coefficients
        }
    }

    /// Coefficient capacity reserved for `storage.coefficients`. In the
    /// component layout, rounding up to `SIMD_WIDTH` (at most 7 floats) lets
    /// `PaddedSamples::adopt_samples` / `swap_samples` adopt the coefficient buffer
    /// zero-copy even when `width * height` is not a multiple of `SIMD_WIDTH`.
    pub(super) fn coefficient_storage_capacity(&self) -> usize {
        let len = self.coefficient_storage_len();
        if self.workspace.coefficient_layout() == CoefficientLayout::Component
            && !self.exact_integer_decode
        {
            len.checked_next_multiple_of(crate::math::SIMD_WIDTH)
                .unwrap_or(len)
        } else {
            len
        }
    }

    fn plans_idwt_workspace(&self) -> bool {
        matches!(self.workspace, BuildWorkspace::DecodePixels { .. }) && !self.defer_coefficients
    }

    /// Plan one component's `count` coefficients under the layout.
    fn add_component_coefficients(&mut self, count: usize) -> Result<()> {
        self.coefficients = match self.workspace.coefficient_layout() {
            CoefficientLayout::Tile => self
                .coefficients
                .checked_add(count)
                .ok_or(ValidationError::ImageTooLarge)?,
            CoefficientLayout::Component => self.coefficients.max(count),
        };
        Ok(())
    }

    fn checked_add_count(target_count: &mut usize, added_count: usize) -> Result<()> {
        *target_count = target_count
            .checked_add(added_count)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(())
    }

    fn record_counts(&self) -> RecordCounts {
        RecordCounts {
            tile_decompositions: self.tile_decompositions,
            decompositions: self.decompositions,
            sub_bands: self.sub_bands,
            precincts: self.precincts,
            code_blocks: self.code_blocks,
            layers: self.layers,
            tag_tree_nodes: self.tag_tree_nodes,
        }
    }

    /// Charge the unbuilt precincts' records and tag-tree roots.
    fn include_unbuilt_precincts(&self, total_bytes: &mut usize) -> Result<()> {
        checked_include_elements::<PrecinctRecord>(total_bytes, self.unbuilt_precincts)?;
        let roots = self
            .unbuilt_precincts
            .checked_mul(2)
            .ok_or(ValidationError::ImageTooLarge)?;
        checked_include_elements::<TagTreeNode>(total_bytes, roots)
    }

    /// The bytes of precincts, code-blocks, layers and tag trees, whether
    /// built or only charged.
    fn packet_structure_bytes(&self) -> Result<usize> {
        let mut total_bytes = self.record_counts().checked_bytes()?;
        checked_include_elements::<LayerRecord>(&mut total_bytes, self.parse_only_layers)?;
        checked_include_elements::<CodeBlockRecord>(&mut total_bytes, self.parse_only_code_blocks)?;
        checked_include_elements::<TagTreeNode>(&mut total_bytes, self.parse_only_tag_tree_nodes)?;
        self.include_unbuilt_precincts(&mut total_bytes)?;
        Ok(total_bytes)
    }

    /// Reject a logically impossible request before walking every precinct.
    fn validate_minimum_live_workspace(&self, idwt_workspace_elements: usize) -> Result<()> {
        let mut total_bytes = self.retained_baseline_bytes;
        checked_include_elements::<u8>(&mut total_bytes, self.packet_structure_bytes()?)?;
        checked_include_elements::<f32>(&mut total_bytes, self.coefficient_storage_capacity())?;
        if self.exact_integer_decode {
            checked_include_elements::<i64>(&mut total_bytes, self.coefficient_storage_len())?;
        }

        if self.include_roi_workspace {
            checked_include_elements::<Option<Rect>>(&mut total_bytes, self.sub_bands)?;
            checked_include_elements::<Option<Rect>>(&mut total_bytes, self.decompositions)?;
            checked_include_elements::<Option<Rect>>(&mut total_bytes, self.tile_decompositions)?;
        }

        if self.plans_idwt_workspace() {
            if self.exact_integer_decode {
                checked_include_elements::<i64>(&mut total_bytes, idwt_workspace_elements)?;
            } else {
                checked_include_elements::<f32>(&mut total_bytes, idwt_workspace_elements)?;
            }
        }
        Ok(())
    }

    fn account_live_workspace(
        &mut self,
        records: &TileRecords<'_>,
        idwt_workspace_elements: usize,
    ) -> Result<()> {
        let mut total_bytes = self.retained_baseline_bytes;
        checked_include_reusable_elements::<TileComponentRecord>(
            &mut total_bytes,
            records.tile_components.capacity(),
            self.tile_decompositions,
        )?;
        checked_include_reusable_elements::<DecompositionLevelRecord>(
            &mut total_bytes,
            records.decomposition_levels.capacity(),
            self.decompositions,
        )?;
        checked_include_reusable_elements::<SubBandRecord>(
            &mut total_bytes,
            records.sub_bands.capacity(),
            self.sub_bands,
        )?;
        checked_include_reusable_elements::<PrecinctRecord>(
            &mut total_bytes,
            records.precincts.capacity(),
            self.precincts,
        )?;
        checked_include_reusable_elements::<CodeBlockRecord>(
            &mut total_bytes,
            records.code_blocks.capacity(),
            self.code_blocks,
        )?;
        checked_include_reusable_elements::<LayerRecord>(
            &mut total_bytes,
            records.layers.capacity(),
            self.layers,
        )?;
        checked_include_elements::<LayerRecord>(&mut total_bytes, self.parse_only_layers)?;
        checked_include_reusable_elements::<TagTreeNode>(
            &mut total_bytes,
            records.tag_tree_nodes.capacity(),
            self.tag_tree_nodes,
        )?;
        checked_include_elements::<CodeBlockRecord>(&mut total_bytes, self.parse_only_code_blocks)?;
        checked_include_elements::<TagTreeNode>(&mut total_bytes, self.parse_only_tag_tree_nodes)?;
        self.include_unbuilt_precincts(&mut total_bytes)?;
        checked_include_reusable_elements::<f32>(
            &mut total_bytes,
            records.coefficients_f32.capacity(),
            self.coefficient_storage_capacity(),
        )?;
        checked_include_reusable_elements::<i64>(
            &mut total_bytes,
            records.coefficients_i64.capacity(),
            usize::from(self.exact_integer_decode) * self.coefficient_storage_len(),
        )?;

        if self.include_roi_workspace {
            if let Some(roi_plan) = records.region_plan.as_ref() {
                total_bytes = total_bytes
                    .checked_add(roi_plan.owned_bytes()?)
                    .filter(|bytes| *bytes <= DEFAULT_MAX_DECODE_BYTES)
                    .ok_or(ValidationError::ImageTooLarge)?;
            } else {
                checked_include_elements::<Option<Rect>>(&mut total_bytes, self.sub_bands)?;
                checked_include_elements::<Option<Rect>>(&mut total_bytes, self.decompositions)?;
                checked_include_elements::<Option<Rect>>(
                    &mut total_bytes,
                    self.tile_decompositions,
                )?;
            }
        }

        if self.plans_idwt_workspace() {
            if self.exact_integer_decode {
                checked_include_elements::<i64>(&mut total_bytes, idwt_workspace_elements)?;
            } else {
                checked_include_elements::<f32>(&mut total_bytes, idwt_workspace_elements)?;
            }
        }

        // The packet parser owns segment growth under the remaining budget.
        // Validate retained capacity once, but keep it outside the structural
        // total so downstream phases add this owner exactly once.
        let mut total_with_segments = total_bytes;
        checked_include_elements::<SegmentShareRecord<'_>>(
            &mut total_with_segments,
            records.segment_shares.capacity(),
        )?;
        self.total_bytes = total_bytes;
        Ok(())
    }
}

pub(super) fn prepare_decomposition_storage(
    tile: &TileToDecode<'_>,
    records: &mut TileRecords<'_>,
    retained_baseline_bytes: usize,
    include_roi_workspace: bool,
    workspace: BuildWorkspace,
    selection: Option<&super::PrecinctSelection>,
) -> Result<DecompositionAllocationPlan> {
    let (mut plan, idwt_workspace_elements) = plan::build_allocation_plan(
        tile,
        retained_baseline_bytes,
        records.decodes_integers,
        include_roi_workspace,
        workspace,
        selection,
        // A selection always comes with the ROI plan it was made from.
        selection.and(records.region_plan.as_ref()),
    )?;
    records
        .structure_work
        .charge(plan.packet_structure_bytes()?)?;

    // Capacity retention must never make a smaller valid tile fail in a later
    // phase. Keep exact/current-size buffers, discard stale excess, and start
    // packet metadata empty because its target is not known until parsing.
    reuse::discard_stale_capacity(records, &plan);
    plan.account_live_workspace(records, idwt_workspace_elements)?;
    reuse::reserve_decomposition_storage(&plan, records, retained_baseline_bytes)?;
    plan.account_live_workspace(records, idwt_workspace_elements)?;
    records.deferred_idwt_workspace_elements =
        plan.defer_coefficients.then_some(idwt_workspace_elements);
    records.roi_idwt_charge_elements = idwt_workspace_elements;
    Ok(plan)
}

/// Add the integer IDWT workspace before a tile whose header selected the
/// float path switches to exact reconstruction after inspecting its
/// coefficients. The planned `f32` workspace stays live: after the integer
/// reconstruction, its output is rounded into the float output beside it.
pub(crate) fn charge_data_checked_integer_idwt(records: &mut TileRecords<'_>) -> Result<()> {
    if records.data_checked_integer_idwt_charged {
        return Ok(());
    }
    let additional = records
        .roi_idwt_charge_elements
        .checked_mul(size_of::<i64>())
        .ok_or(ValidationError::ImageTooLarge)?;
    let mut budget = super::super::decode::DecodeAllocationBudget::for_storage(records)?;
    budget.include_bytes(additional)?;
    records.structural_workspace_bytes = records
        .structural_workspace_bytes
        .checked_add(additional)
        .ok_or(ValidationError::ImageTooLarge)?;
    records.data_checked_integer_idwt_charged = true;
    Ok(())
}

/// Allocate coefficient storage that region decode deferred until its ROI
/// plan was built.
///
/// With a plan, each sub-band stores only the union of the code-blocks the
/// plan requires; every other code-block would be left zero anyway, and
/// [`super::SubBandRecord::stored_area`] readers treat samples outside the stored
/// rectangle as zero. With `clip_to_idwt_windows`, that union is further
/// clipped to the window the IDWT reads, so code-blocks on the window's edge
/// keep only the samples inside it. A code-block decoder hook writes whole
/// code-blocks, so hooked decodes keep the whole union. The windowed IDWT's
/// peak buffers are charged in place of the whole-plane workspace. Without a
/// plan, the whole tile is stored and the whole-plane IDWT workspace is
/// charged as an ordinary decode would.
///
/// Like the whole-plane workspace, the windowed IDWT charge stays in
/// `structural_workspace_bytes` for the rest of the tile, so packet parsing
/// and Tier-1 budget against it before any IDWT buffer exists.
pub(crate) fn allocate_deferred_coefficients(
    records: &mut TileRecords<'_>,
    skipped_resolution_levels: u8,
    clip_to_idwt_windows: bool,
) -> Result<()> {
    let Some(idwt_workspace_elements) = records.deferred_idwt_workspace_elements.take() else {
        return Ok(());
    };
    let mut live_bytes = records.structural_workspace_bytes;
    let idwt_sample_bytes = if records.decodes_integers {
        size_of::<i64>()
    } else {
        size_of::<f32>()
    };
    let idwt_bytes = |elements: usize| {
        elements
            .checked_mul(idwt_sample_bytes)
            .ok_or(ValidationError::ImageTooLarge)
    };
    let coefficient_count = if records.region_plan.is_some() {
        let idwt_elements =
            crate::j2c::idwt::roi_idwt_peak_elements(records, skipped_resolution_levels)?;
        records.roi_idwt_charge_elements = idwt_elements;
        checked_include_elements::<u8>(&mut live_bytes, idwt_bytes(idwt_elements)?)?;
        lay_out_region_coefficients(records, clip_to_idwt_windows, skipped_resolution_levels)?
    } else {
        checked_include_elements::<u8>(&mut live_bytes, idwt_bytes(idwt_workspace_elements)?)?;
        records
            .sub_bands
            .iter()
            .map(|sub_band| sub_band.coefficients.end)
            .max()
            .unwrap_or(0)
    };
    let mut budget = reuse::ReallocationBudget::from_live_bytes(live_bytes)?;
    budget.reserve_zeroed(&mut records.coefficients_f32, coefficient_count)?;
    crate::try_zero_fill_decode_elements(&mut records.coefficients_f32, coefficient_count)?;
    if records.decodes_integers {
        budget.reserve_zeroed(&mut records.coefficients_i64, coefficient_count)?;
        crate::try_zero_fill_decode_elements(&mut records.coefficients_i64, coefficient_count)?;
    }
    records.structural_workspace_bytes = budget.live_bytes();
    Ok(())
}

/// Band slots each sub-band of the finest active level holds when Tier-1
/// decodes bands ahead of the streamed IDWT on the worker pool, and each
/// sub-band of the other levels. The finest level's bands are the most work
/// and are each read for the shortest time, so they need the deepest ring.
pub(crate) const FINEST_LEVEL_BAND_SLOTS: u32 = 3;
pub(crate) const OTHER_LEVEL_BAND_SLOTS: u32 = 2;

/// Band slots of each level with `deep_band_rings`: one more band of
/// lookahead for the pool's workers, held in place of a second batch of
/// reconstructed rows.
const DEEP_RING_EXTRA_SLOTS: u32 = 1;

/// Band slots each sub-band of the finest active level holds with
/// `shallow_band_rings`: one fewer, as the pool's threads split their bands
/// into parts instead of waiting for whole bands further ahead.
const SHALLOW_FINEST_LEVEL_BAND_SLOTS: u32 = 2;

/// The band slots of each sub-band's ring with parallel bands, at the
/// finest active level and at the others. With `shared_pool_band_rings` the
/// finest level holds the shallow rings (and no ring the deep rings' extra
/// band, which needs a larger pool): pool threads that find no band of the
/// image to start take another image's bands instead of bands further ahead.
fn pool_band_slots(records: &TileRecords<'_>) -> (u32, u32) {
    let finest = if records.shallow_band_rings || records.shared_pool_band_rings {
        SHALLOW_FINEST_LEVEL_BAND_SLOTS
    } else {
        FINEST_LEVEL_BAND_SLOTS
    };
    let extra = if records.deep_band_rings {
        DEEP_RING_EXTRA_SLOTS
    } else {
        0
    };
    (finest + extra, OTHER_LEVEL_BAND_SLOTS + extra)
}

/// Give each sub-band of a region decode the coefficient range for its
/// stored rectangle: the required code-blocks, clipped to the IDWT windows
/// unless `clip_to_idwt_windows` is false. With banded Tier-1, a range holds
/// one band of the rectangle's rows, and with parallel bands as many bands as
/// the sub-band has slots. Returns the coefficients the ranges need.
fn lay_out_region_coefficients(
    records: &mut TileRecords<'_>,
    clip_to_idwt_windows: bool,
    skipped_resolution_levels: u8,
) -> Result<usize> {
    let Some(roi_plan) = records.region_plan.as_ref() else {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    };
    let mut coefficient_count = 0usize;
    let (finest_slots, other_slots) = pool_band_slots(records);
    // Build stores each component's sub-bands together, starting with its
    // LL band, so a component starts where its LL band does.
    let per_component = records.coefficient_layout == CoefficientLayout::Component;
    let mut component_starts = records
        .tile_components
        .iter()
        .map(|component| component.ll_sub_band)
        .peekable();
    let mut next_offset = 0usize;
    for (sub_band_idx, sub_band) in records.sub_bands.iter_mut().enumerate() {
        if component_starts.next_if_eq(&sub_band_idx).is_some() && per_component {
            next_offset = 0;
        }
        let mut stored: Option<Rect> = None;
        for precinct in &records.precincts[sub_band.precincts.clone()] {
            for code_block in &records.code_blocks[precinct.code_blocks.clone()] {
                if roi_plan.code_block_required(sub_band_idx, code_block.area) {
                    stored =
                        Some(stored.map_or(code_block.area, |rect| rect.union(code_block.area)));
                }
            }
        }
        let stored = stored
            .and_then(|stored| {
                if !clip_to_idwt_windows {
                    return Some(stored);
                }
                roi_plan
                    .sub_band_window(sub_band_idx)
                    .filter(|window| window.intersects(stored))
                    .map(|window| window.intersect(stored))
            })
            .unwrap_or_else(|| {
                Rect::with_size(sub_band.area.x.start(), sub_band.area.y.start(), 0, 0)
            });
        // Banded Tier-1 holds one band of code-block rows at a time: as
        // many rows as any band shares with the stored rectangle. Parallel
        // bands hold a ring of such bands.
        let slots = if records.parallel_bands {
            let finest = records.tile_components.iter().any(|component| {
                let active = component
                    .decomposition_levels
                    .len()
                    .saturating_sub(usize::from(skipped_resolution_levels));
                active > 0
                    && records.decomposition_levels
                        [component.decomposition_levels.start + active - 1]
                        .sub_bands
                        .contains(&sub_band_idx)
            });
            if finest {
                finest_slots
            } else {
                other_slots
            }
        } else {
            1
        };
        let rows = if records.banded_tier1 || records.parallel_bands {
            let band_rows = records.precincts[sub_band.precincts.clone()]
                .iter()
                .flat_map(|precinct| &records.code_blocks[precinct.code_blocks.clone()])
                .map(|code_block| {
                    code_block
                        .area
                        .y
                        .end()
                        .min(stored.y.end())
                        .saturating_sub(code_block.area.y.start().max(stored.y.start()))
                })
                .max()
                .unwrap_or(0);
            // A ring never holds more rows than the whole window.
            band_rows
                .checked_mul(slots)
                .ok_or(ValidationError::ImageTooLarge)?
                .min(stored.height().max(band_rows))
        } else {
            stored.height()
        };
        let count = (stored.width() as usize)
            .checked_mul(rows as usize)
            .ok_or(ValidationError::ImageTooLarge)?;
        let end = next_offset
            .checked_add(count)
            .ok_or(ValidationError::ImageTooLarge)?;
        sub_band.coefficients = next_offset..end;
        sub_band.stored_area = stored;
        next_offset = end;
        coefficient_count = coefficient_count.max(end);
    }
    Ok(coefficient_count)
}

/// After a banded Tier-1 failed, or parallel bands declined, store every
/// sub-band's whole rectangle again, within the cap, so Tier-1 can run the
/// old way.
pub(crate) fn lay_out_whole_region_coefficients(records: &mut TileRecords<'_>) -> Result<()> {
    records.banded_tier1 = false;
    records.parallel_bands = false;
    records.deep_band_rings = false;
    records.shallow_band_rings = false;
    records.shared_pool_band_rings = false;
    let coefficient_count = lay_out_region_coefficients(records, true, 0)?;
    let mut budget =
        reuse::ReallocationBudget::from_live_bytes(records.structural_workspace_bytes)?;
    budget.reserve_zeroed(&mut records.coefficients_f32, coefficient_count)?;
    crate::try_zero_fill_decode_elements(&mut records.coefficients_f32, coefficient_count)?;
    records.structural_workspace_bytes = budget.live_bytes();
    Ok(())
}

/// Hold the tile's coefficients as integers beside the floats, within the
/// cap, for a component whose decoded coefficients need the exact
/// reversible transforms (see `decode::reversible_exact`). The integer
/// storage stays for the rest of the tile; the next tile's build releases it.
pub(crate) fn convert_coefficients_to_integers(records: &mut TileRecords<'_>) -> Result<()> {
    let length = records.coefficients_f32.len();
    let mut budget =
        reuse::ReallocationBudget::from_live_bytes(records.structural_workspace_bytes)?;
    budget.reserve_zeroed(&mut records.coefficients_i64, length)?;
    records.structural_workspace_bytes = budget.live_bytes();
    records.coefficients_i64.clear();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "reversible coefficients are integers below 2^24, which convert exactly"
    )]
    records
        .coefficients_i64
        .extend(records.coefficients_f32.iter().map(|&value| value as i64));
    Ok(())
}

pub(crate) fn release_unused_roi_workspace(
    records: &mut TileRecords<'_>,
    component_count: usize,
) -> Result<()> {
    let roi_bytes = roi_workspace_bytes(
        records.sub_bands.len(),
        records.decomposition_levels.len(),
        component_count,
    )?;
    release_roi_workspace_bytes(&mut records.structural_workspace_bytes, roi_bytes)
}

fn roi_workspace_bytes(
    sub_band_count: usize,
    decomposition_count: usize,
    component_count: usize,
) -> Result<usize> {
    let mut roi_bytes = 0usize;
    checked_include_elements::<Option<Rect>>(&mut roi_bytes, sub_band_count)?;
    checked_include_elements::<Option<Rect>>(&mut roi_bytes, decomposition_count)?;
    checked_include_elements::<Option<Rect>>(&mut roi_bytes, component_count)?;
    Ok(roi_bytes)
}

fn release_roi_workspace_bytes(
    structural_workspace_bytes: &mut usize,
    roi_bytes: usize,
) -> Result<()> {
    *structural_workspace_bytes = structural_workspace_bytes
        .checked_sub(roi_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    Ok(())
}

pub(super) fn checked_include_elements<T>(total_bytes: &mut usize, count: usize) -> Result<()> {
    let bytes = size_of::<T>()
        .checked_mul(count)
        .ok_or(ValidationError::ImageTooLarge)?;
    *total_bytes = total_bytes
        .checked_add(bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    if *total_bytes > DEFAULT_MAX_DECODE_BYTES {
        return Err(ValidationError::ImageTooLarge.into());
    }
    Ok(())
}

fn checked_include_reusable_elements<T>(
    total_bytes: &mut usize,
    retained_capacity: usize,
    target_count: usize,
) -> Result<()> {
    checked_include_elements::<T>(total_bytes, retained_capacity.max(target_count))
}

#[cfg(test)]
mod tests;
