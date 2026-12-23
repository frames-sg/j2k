//! The parts of a tile: its levels, sub-bands, precincts and code-blocks.

use super::decode::{TileComponentRecord, TileRecords};
use super::roi::RoiPlan;
use super::tag_tree::{TagTree, TagTreeNode};
use super::tile::{ResolutionLevelView, TileToDecode};
use crate::error::{DecodingError, Result, ValidationError};
use crate::measures::BlockCoder;
use crate::tiles::CodeBlockGrid;
use crate::tiles::Rect;
use crate::{try_resize_decode_elements, try_zero_fill_decode_elements};
use core::ops::Range;

mod allocation;
mod selection;
pub(crate) use allocation::{
    allocate_deferred_coefficients, charge_data_checked_integer_idwt,
    convert_coefficients_to_integers, lay_out_whole_region_coefficients,
    release_unused_roi_workspace, BuildWorkspace, CoefficientLayout,
};
pub(in crate::j2c) use allocation::{global_code_block_count, IdwtWorkspaceTracker, RecordCounts};
use allocation::{
    prepare_decomposition_storage, push_preallocated, tag_tree_node_count,
    DecompositionAllocationPlan,
};
pub(crate) use selection::{
    select_region_precincts, select_whole_image_precincts, PrecinctSelection, PrecinctUse,
};

/// Fill the empty `storage` with the sub-bands, precincts and code-blocks of
/// `tile`, with room for what its packets say about them.
pub(crate) fn build(
    tile: &TileToDecode<'_>,
    records: &mut TileRecords<'_>,
    retained_baseline_bytes: usize,
    include_roi_workspace: bool,
    workspace: BuildWorkspace,
    selection: Option<&PrecinctSelection>,
) -> Result<()> {
    if !build_storage_is_empty(records) {
        return Err(DecodingError::InvalidPrecinct.into());
    }

    let plan = prepare_decomposition_storage(
        tile,
        records,
        retained_baseline_bytes,
        include_roi_workspace,
        workspace,
        selection,
    )?;
    resize_planned_coefficients(records, &plan)?;
    // Building reads the ROI plan while it fills the rest of storage, so it
    // is held aside until the components are built.
    let roi_plan = records.region_plan.take();
    let built = build_components(
        tile,
        records,
        &plan,
        workspace,
        selection,
        selection.and(roi_plan.as_ref()),
    );
    records.region_plan = roi_plan;
    let coefficient_extent = built?;
    build_scratch_precincts(records, &plan)?;

    validate_built_storage(&plan, records, coefficient_extent)?;
    records.structural_workspace_bytes = plan.total_bytes;
    Ok(())
}

/// Build each component's sub-bands, precincts and code-blocks in decode
/// order, and return the end of the furthest coefficient range. With
/// `region_plan`, only the code-blocks it requires get layer records.
fn build_components(
    tile: &TileToDecode<'_>,
    records: &mut TileRecords<'_>,
    plan: &DecompositionAllocationPlan,
    workspace: BuildWorkspace,
    selection: Option<&PrecinctSelection>,
    roi_plan: Option<&RoiPlan>,
) -> Result<usize> {
    records.coefficient_layout = workspace.coefficient_layout();
    let mut builder = SubBandBuilder {
        tile,
        selection,
        roi_plan,
        resolution_run: 0,
        next_coefficient: 0,
        coefficient_extent: 0,
        most_coefficients: plan.coefficients,
    };
    for component_tile in tile.component_tiles() {
        let component_tile = component_tile?;
        if records.coefficient_layout == CoefficientLayout::Component {
            builder.next_coefficient = 0;
        }
        // A decode that skips resolution levels stores no coefficients for
        // the sub-bands of the levels it skips, which nothing reads.
        let parameters = &component_tile.parameters.coding.parameters;
        let stored_levels =
            workspace.active_decomposition_count(parameters.decomposition_levels.into());

        let first_decomposition = records.decomposition_levels.len();
        let mut resolutions = component_tile.resolution_tiles();
        let lowest = resolutions.next().ok_or(DecodingError::InvalidPrecinct)?;
        let [first_ll_sub_band] = builder.resolution(records, &lowest, [SubBandKind::LL], true)?;
        for (level, resolution) in resolutions.enumerate() {
            let bands = [SubBandKind::HL, SubBandKind::LH, SubBandKind::HH];
            let stored = stored_levels.is_none_or(|levels| level < levels);
            let decomposition = DecompositionLevelRecord {
                sub_bands: builder.resolution(records, &resolution, bands, stored)?,
                combined_area: resolution.area,
            };
            push_preallocated(&mut records.decomposition_levels, decomposition)?;
        }
        let decompositions = first_decomposition..records.decomposition_levels.len();
        push_preallocated(
            &mut records.tile_components,
            TileComponentRecord {
                ll_sub_band: first_ll_sub_band,
                decomposition_levels: decompositions,
            },
        )?;
    }
    Ok(builder.coefficient_extent)
}

/// Where [`build_components`] is.
struct SubBandBuilder<'a> {
    tile: &'a TileToDecode<'a>,
    selection: Option<&'a PrecinctSelection>,
    roi_plan: Option<&'a RoiPlan>,
    /// How many resolutions, of all components, have been built. The precinct
    /// selection goes by this number.
    resolution_run: usize,
    /// Where the coefficients of the next sub-band start.
    next_coefficient: usize,
    /// The end of the furthest coefficient range.
    coefficient_extent: usize,
    /// The coefficients that the storage was sized for.
    most_coefficients: usize,
}

impl SubBandBuilder<'_> {
    /// Build the sub-bands `bands` of a resolution, and return their indices.
    /// Unless `stored`, they get no coefficients.
    fn resolution<const N: usize>(
        &mut self,
        records: &mut TileRecords<'_>,
        resolution: &ResolutionLevelView,
        bands: [SubBandKind; N],
        stored: bool,
    ) -> Result<[usize; N]> {
        let keep = selected_precincts(self.selection, self.resolution_run)?;
        self.resolution_run += 1;
        let mut indices = [0; N];
        for (index, band) in indices.iter_mut().zip(bands) {
            let rect = resolution.sub_band_area(band);
            let precincts = build_precincts(
                resolution,
                rect,
                self.tile,
                keep,
                self.selection
                    .is_some_and(PrecinctSelection::parsed_in_scratch),
                self.roi_plan,
                records,
            )?;
            let stored_area = if stored {
                rect
            } else {
                Rect::with_size(rect.x.start(), rect.y.start(), 0, 0)
            };
            *index = records.sub_bands.len();
            let sub_band = SubBandRecord {
                kind: band,
                area: rect,
                precincts,
                coefficients: self.coefficients(stored_area)?,
                stored_area,
            };
            push_preallocated(&mut records.sub_bands, sub_band)?;
        }
        Ok(indices)
    }

    /// The next coefficients, one for each sample of `rect`.
    fn coefficients(&mut self, rect: Rect) -> Result<Range<usize>> {
        let start = self.next_coefficient;
        let end = (rect.width() as usize)
            .checked_mul(rect.height() as usize)
            .and_then(|samples| start.checked_add(samples))
            .ok_or(ValidationError::ImageTooLarge)?;
        if end > self.most_coefficients {
            return Err(DecodingError::InvalidPrecinct.into());
        }
        self.next_coefficient = end;
        self.coefficient_extent = self.coefficient_extent.max(end);
        Ok(start..end)
    }
}

fn resize_planned_coefficients(
    records: &mut TileRecords<'_>,
    plan: &DecompositionAllocationPlan,
) -> Result<()> {
    // Coefficients the reservation left unzeroed are zeroed while the
    // packets are parsed (see `TileRecords::unzeroed_coefficients`).
    if records.unzeroed_coefficients == 0 {
        try_zero_fill_decode_elements(
            &mut records.coefficients_f32,
            plan.coefficient_storage_len(),
        )?;
    }
    if records.decodes_integers {
        try_resize_decode_elements(
            &mut records.coefficients_i64,
            plan.coefficient_storage_len(),
            0,
        )?;
    }
    Ok(())
}

/// The precinct uses for the `run`-th resolution, when region decode selected
/// precincts.
fn selected_precincts(
    selection: Option<&PrecinctSelection>,
    run: usize,
) -> Result<Option<&[PrecinctUse]>> {
    selection
        .map(|selection| {
            selection
                .run(run)
                .ok_or(DecodingError::InvalidPrecinct.into())
        })
        .transpose()
}

fn build_storage_is_empty(records: &TileRecords<'_>) -> bool {
    records.segment_shares.is_empty()
        && records.layers.is_empty()
        && records.code_blocks.is_empty()
        && records.precincts.is_empty()
        && records.tag_tree_nodes.is_empty()
        && records.coefficients_f32.is_empty()
        && records.coefficients_i64.is_empty()
        && records.sub_bands.is_empty()
        && records.decomposition_levels.is_empty()
        && records.tile_components.is_empty()
}

fn validate_built_storage(
    plan: &DecompositionAllocationPlan,
    records: &TileRecords<'_>,
    coefficient_count: usize,
) -> Result<()> {
    let stored_coefficients = plan.coefficient_storage_len();
    let coefficient_lengths_match = coefficient_count == plan.coefficients
        && stored_coefficients == records.coefficients_f32.len() + records.unzeroed_coefficients
        && records.coefficients_i64.len()
            == usize::from(records.decodes_integers) * stored_coefficients;
    let structural_lengths_match = records.tile_components.len() == plan.tile_decompositions
        && records.decomposition_levels.len() == plan.decompositions
        && records.sub_bands.len() == plan.sub_bands
        && records.precincts.len() == plan.precincts
        && records.code_blocks.len() == plan.code_blocks
        && records.layers.len() == plan.layers
        && records.tag_tree_nodes.len() == plan.tag_tree_nodes;
    if !coefficient_lengths_match || !structural_lengths_match {
        return Err(DecodingError::InvalidPrecinct.into());
    }
    Ok(())
}

fn build_precincts(
    resolution_tile: &ResolutionLevelView,
    sub_band_rect: Rect,
    tile: &TileToDecode<'_>,
    keep: Option<&[PrecinctUse]>,
    parsed_in_scratch: bool,
    roi_plan: Option<&RoiPlan>,
    records: &mut TileRecords<'_>,
) -> Result<Range<usize>> {
    let start = records.precincts.len();
    // The sub-band is pushed after its precincts, at this index.
    let sub_band_index = records.sub_bands.len();
    let required =
        |rect: Rect| roi_plan.is_none_or(|plan| plan.code_block_required(sub_band_index, rect));

    let precinct_count = usize::try_from(resolution_tile.precinct_count())
        .map_err(|_| ValidationError::ImageTooLarge)?;
    for precinct_idx in 0..precinct_count {
        tile.check_cancelled()?;
        let precinct_use = keep.and_then(|keep| keep.get(precinct_idx).copied());
        if precinct_use == Some(PrecinctUse::Unused) {
            // Region decode never parses this precinct's packets, so it gets
            // no record. The parser finds the others through the selection.
            continue;
        }
        let grid = resolution_tile.code_blocks(sub_band_rect, precinct_idx)?;
        if precinct_use == Some(PrecinctUse::Parsed) && parsed_in_scratch {
            // Its packets are parsed in a scratch precinct, which only needs
            // its code-block grid.
            let start = records.code_blocks.len();
            push_preallocated(
                &mut records.precincts,
                PrecinctRecord {
                    code_blocks: start..start,
                    first_layer_tree: TagTree::unplaced(grid.columns(), grid.rows()),
                    zero_planes_tree: TagTree::unplaced(grid.columns(), grid.rows()),
                },
            )?;
            continue;
        }

        let blocks = build_code_blocks(&grid, tile, &required, records)?;

        let tree_node_count = tag_tree_node_count(grid.columns(), grid.rows())?;
        let tree_nodes_end = tree_node_count
            .checked_mul(2)
            .and_then(|count| records.tag_tree_nodes.len().checked_add(count))
            .ok_or(ValidationError::ImageTooLarge)?;
        if tree_nodes_end > records.tag_tree_nodes.capacity() {
            return Err(DecodingError::HostAllocationFailed.into());
        }
        let code_inclusion_tree =
            TagTree::new(grid.columns(), grid.rows(), &mut records.tag_tree_nodes);
        let zero_bitplane_tree =
            TagTree::new(grid.columns(), grid.rows(), &mut records.tag_tree_nodes);
        if records.tag_tree_nodes.len() != tree_nodes_end {
            return Err(DecodingError::InvalidPrecinct.into());
        }

        push_preallocated(
            &mut records.precincts,
            PrecinctRecord {
                code_blocks: blocks,
                first_layer_tree: code_inclusion_tree,
                zero_planes_tree: zero_bitplane_tree,
            },
        )?;
    }

    let end = records.precincts.len();

    Ok(start..end)
}

/// Build the code-blocks of a precinct in one sub-band. Only those that
/// `required` keeps get layer records: packet parsing reads the contributions
/// to the others only to skip them.
fn build_code_blocks(
    grid: &CodeBlockGrid,
    tile: &TileToDecode<'_>,
    required: &dyn Fn(Rect) -> bool,
    records: &mut TileRecords<'_>,
) -> Result<Range<usize>> {
    let start = records.code_blocks.len();
    for row in 0..grid.rows() {
        tile.check_cancelled()?;
        for column in 0..grid.columns() {
            let rect = grid
                .code_block(column, row)
                .ok_or(DecodingError::InvalidPrecinct)?;
            let layer_count = if required(rect) {
                usize::from(tile.layer_count)
            } else {
                0
            };
            let first_layer = records.layers.len();
            let layers_end = first_layer
                .checked_add(layer_count)
                .ok_or(ValidationError::ImageTooLarge)?;
            if layers_end > records.layers.capacity() {
                return Err(DecodingError::HostAllocationFailed.into());
            }
            // Each layer is updated once its packet's segments are read.
            records.layers.resize(layers_end, LayerRecord::UNREAD);
            push_preallocated(
                &mut records.code_blocks,
                CodeBlockRecord::new(rect, column, row, first_layer..layers_end),
            )?;
        }
    }
    Ok(start..records.code_blocks.len())
}

/// One decomposition level of a tile-component.
pub(crate) struct DecompositionLevelRecord {
    /// HL, LH and HH.
    pub(crate) sub_bands: [usize; 3],
    /// What these three and the LL of this level give together.
    pub(crate) combined_area: Rect,
}

/// A sub-band.
#[derive(Clone)]
pub(crate) struct SubBandRecord {
    pub(crate) kind: SubBandKind,
    pub(crate) area: Rect,
    /// In [`TileRecords::precincts`].
    pub(crate) precincts: Range<usize>,
    /// Row-major coefficients of `stored_area`, in the tile's coefficients.
    pub(crate) coefficients: Range<usize>,
    /// The part of `area` held in `coefficients`. It is the whole sub-band,
    /// except in region decode, where it covers only the code-blocks the
    /// region needs.
    pub(crate) stored_area: Rect,
}

/// The four kinds of sub-band. The first letter is the horizontal filter: HL is
/// horizontally high-pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubBandKind {
    LL = 0,
    HL = 1,
    LH = 2,
    HH = 3,
}

impl SubBandKind {
    /// How many more bits than the image its samples can have: `log2` of the
    /// gain in T.800 Table E.1.
    pub(crate) const fn gain_bits(self) -> u8 {
        // One for each direction in which it is high-pass.
        matches!(self, Self::HL | Self::HH) as u8 + matches!(self, Self::LH | Self::HH) as u8
    }
}

/// A precinct of a sub-band.
#[derive(Clone)]
pub(crate) struct PrecinctRecord {
    /// In [`TileRecords::code_blocks`].
    pub(crate) code_blocks: Range<usize>,
    /// In which layer each code-block is first included (B.10.4).
    pub(crate) first_layer_tree: TagTree,
    /// Zero bit-planes of each code-block (B.10.5).
    pub(crate) zero_planes_tree: TagTree,
}

/// A code-block, and what packet headers have said about it up to now.
#[derive(Clone)]
pub(crate) struct CodeBlockRecord {
    pub(crate) area: Rect,
    /// Column in the precinct, counted in code-blocks.
    pub(crate) column: u32,
    /// Row in the precinct, counted in code-blocks.
    pub(crate) row: u32,
    /// In [`TileRecords::layers`].
    pub(crate) layers: Range<usize>,
    /// Whether a packet has included it yet.
    pub(crate) included: bool,
    pub(crate) zero_bit_planes: u8,
    pub(crate) passes_to_decode: u8,
    /// Passes that packet headers announced, for HT with those of skipped sets
    /// and with placeholders.
    pub(crate) passes_announced: u8,
    /// HT: the first pass whose cleanup segment is not empty.
    pub(crate) first_filled_cleanup: Option<u8>,
    /// HT: number of the set that is decoded, from 0.
    pub(crate) decoded_set: Option<u8>,
    /// `None` until a packet header settles it.
    pub(crate) block_coder: Option<BlockCoder>,
    /// The state variable of B.10.7.1.
    pub(crate) lblock: u32,
    /// How many layers gave it data.
    pub(crate) contributing_layers: u8,
}

impl CodeBlockRecord {
    /// A code-block before any packet has included it.
    fn new(area: Rect, column: u32, row: u32, layers: Range<usize>) -> Self {
        Self {
            column,
            row,
            area,
            included: false,
            zero_bit_planes: 0,
            lblock: 3,
            passes_to_decode: 0,
            passes_announced: 0,
            first_filled_cleanup: None,
            decoded_set: None,
            block_coder: None,
            layers,
            contributing_layers: 0,
        }
    }
}

/// Scratch precincts a region decode's parsed-only precincts borrow, one per
/// sub-band of a packet, at the end of the code-block and tag-tree storage.
///
/// In progressions that read all of a precinct's layers in a row, a
/// precinct whose code-blocks the region doesn't use is parsed only to reach
/// later packets, and its parsing state is dead after its last packet. Such
/// precincts are built with no code-blocks or tag-tree nodes, and while their
/// packets are parsed, they borrow a scratch precinct, which starts afresh for
/// each. After parsing, every precinct has given its scratch back.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ParseScratch {
    /// The first code-block of each scratch precinct.
    code_block_start: [usize; SCRATCH_PRECINCTS],
    /// Code-blocks per scratch precinct.
    code_blocks: [usize; SCRATCH_PRECINCTS],
    /// The first tag-tree node of each scratch precinct.
    node_start: [usize; SCRATCH_PRECINCTS],
    /// Tag-tree nodes per scratch precinct, for both of its trees.
    nodes: [usize; SCRATCH_PRECINCTS],
    /// The precinct, as an index into the storage's precincts, that borrows
    /// each scratch precinct.
    borrowers: [Option<usize>; SCRATCH_PRECINCTS],
}

/// One scratch precinct per sub-band of a packet.
pub(crate) const SCRATCH_PRECINCTS: usize = 3;

impl ParseScratch {
    /// Lend scratch precinct `slot` to `precinct`, unless it already has it.
    /// The precinct that held it gives it back, and its state is gone, so
    /// a precinct can only borrow scratch for its first packet, at `layer` 0.
    pub(crate) fn lend(
        &mut self,
        slot: usize,
        precinct: usize,
        layer: u8,
        precincts: &mut [PrecinctRecord],
        code_blocks: &mut [CodeBlockRecord],
        tag_tree_nodes: &mut [TagTreeNode],
    ) -> Option<()> {
        let borrower = self.borrowers.get_mut(slot)?;
        if *borrower == Some(precinct) {
            return Some(());
        }
        if layer != 0 {
            return None;
        }
        if let Some(previous) = borrower.take() {
            give_back(precincts.get_mut(previous)?, self.code_block_start[slot]);
        }

        let target = precincts.get_mut(precinct)?;
        let columns = target.first_layer_tree.width();
        let count = (columns as usize).checked_mul(target.first_layer_tree.height() as usize)?;
        let inclusion_nodes = target.first_layer_tree.node_count();
        let zero_bitplane_nodes = target.zero_planes_tree.node_count();
        if count > self.code_blocks[slot]
            || inclusion_nodes.checked_add(zero_bitplane_nodes)? > self.nodes[slot]
        {
            return None;
        }
        let start = self.code_block_start[slot];
        let blocks = code_blocks.get_mut(start..start.checked_add(count)?)?;
        // A rectangle that meets no window: no scratch code-block is read.
        let unread = Rect::default();
        // Row-major over the grid: code-block `index` sits at
        // (`index % columns`, `index / columns`).
        if columns != 0 {
            for (row, y_idx) in blocks.chunks_exact_mut(columns as usize).zip(0u32..) {
                for (block, x_idx) in row.iter_mut().zip(0u32..) {
                    *block = CodeBlockRecord::new(unread, x_idx, y_idx, 0..0);
                }
            }
        }
        let root = self.node_start[slot];
        target
            .first_layer_tree
            .place(root, inclusion_nodes, tag_tree_nodes)?;
        target.zero_planes_tree.place(
            root.checked_add(inclusion_nodes)?,
            zero_bitplane_nodes,
            tag_tree_nodes,
        )?;
        target.code_blocks = start..start + count;
        *borrower = Some(precinct);
        Some(())
    }

    /// Have every borrowing precinct give its scratch back.
    pub(crate) fn give_all_back(&mut self, precincts: &mut [PrecinctRecord]) {
        for (slot, borrower) in self.borrowers.iter_mut().enumerate() {
            if let Some(precinct) = borrower.take().and_then(|index| precincts.get_mut(index)) {
                give_back(precinct, self.code_block_start[slot]);
            }
        }
    }

    /// The most code-blocks a borrowing precinct can have.
    pub(crate) fn code_blocks(&self) -> usize {
        self.code_blocks.iter().copied().max().unwrap_or(0)
    }
}

/// Leave `precinct` with no code-blocks and unplaced tag trees, as built.
fn give_back(precinct: &mut PrecinctRecord, code_block_start: usize) {
    precinct.code_blocks = code_block_start..code_block_start;
    precinct.first_layer_tree.unplace();
    precinct.zero_planes_tree.unplace();
}

/// Append the scratch precincts the plan sized, when precincts are parsed in
/// scratch.
fn build_scratch_precincts(
    records: &mut TileRecords<'_>,
    plan: &DecompositionAllocationPlan,
) -> Result<()> {
    records.parse_scratch = None;
    if plan.scratch_tree_nodes == [0; SCRATCH_PRECINCTS] {
        return Ok(());
    }
    let mut code_block_start = [0; SCRATCH_PRECINCTS];
    let mut node_start = [0; SCRATCH_PRECINCTS];
    let mut nodes = [0; SCRATCH_PRECINCTS];
    let mut code_block_end = records.code_blocks.len();
    let mut node_end = records.tag_tree_nodes.len();
    for slot in 0..SCRATCH_PRECINCTS {
        code_block_start[slot] = code_block_end;
        node_start[slot] = node_end;
        nodes[slot] = plan.scratch_tree_nodes[slot]
            .checked_mul(2)
            .ok_or(ValidationError::ImageTooLarge)?;
        code_block_end = code_block_end
            .checked_add(plan.scratch_code_blocks[slot])
            .ok_or(ValidationError::ImageTooLarge)?;
        node_end = node_end
            .checked_add(nodes[slot])
            .ok_or(ValidationError::ImageTooLarge)?;
    }
    if code_block_end > records.code_blocks.capacity()
        || node_end > records.tag_tree_nodes.capacity()
    {
        return Err(DecodingError::HostAllocationFailed.into());
    }
    let unread = CodeBlockRecord::new(Rect::default(), 0, 0, 0..0);
    records.code_blocks.resize(code_block_end, unread);
    records
        .tag_tree_nodes
        .resize(node_end, TagTreeNode::default());
    records.parse_scratch = Some(ParseScratch {
        code_block_start,
        code_blocks: plan.scratch_code_blocks,
        node_start,
        nodes,
        borrowers: [None; SCRATCH_PRECINCTS],
    });
    Ok(())
}

/// What one packet adds to one codeword segment of a code-block.
pub(crate) struct SegmentShareRecord<'a> {
    /// Number of the segment in the code-block.
    pub(crate) segment_index: u8,
    pub(crate) pass_count: u8,
    /// Length from the packet header, known before the bytes are read.
    pub(crate) byte_count: u32,
    pub(crate) bytes: &'a [u8],
}

/// What one layer adds to one code-block.
#[derive(Clone, Copy)]
pub(crate) struct LayerRecord {
    start: u32,
    /// The range's length, or [`LayerRecord::UNREAD_LEN`] before the packet is
    /// read.
    len: u32,
}

impl LayerRecord {
    const UNREAD_LEN: u32 = u32::MAX;

    /// A layer whose packet has not been read.
    pub(crate) const UNREAD: Self = Self {
        start: 0,
        len: Self::UNREAD_LEN,
    };

    /// A layer that contributed the segments `range`, or `None` when the
    /// range does not fit the record.
    pub(crate) fn with_segments(range: Range<usize>) -> Option<Self> {
        let start = u32::try_from(range.start).ok()?;
        let len = u32::try_from(range.end.checked_sub(range.start)?)
            .ok()
            .filter(|len| *len != Self::UNREAD_LEN)?;
        start.checked_add(len)?;
        Some(Self { start, len })
    }

    /// The segments the layer contributed, once its packet has been read.
    pub(crate) fn segment_shares(self) -> Option<Range<usize>> {
        (self.len != Self::UNREAD_LEN).then(|| {
            let start = self.start as usize;
            start..start + self.len as usize
        })
    }
}
