// SPDX-License-Identifier: MIT OR Apache-2.0

//! Owned tile decode state and its allocation accounting.

use alloc::vec::Vec;
use core::mem::size_of;
use core::ops::Range;

#[cfg(feature = "parallel")]
use super::workspace;
use super::{DecodeDebugCounters, WantedOutput};
use crate::error::{DecodeError, Result, ValidationError};
use crate::j2c::bitplane::{ClassicBlockWorkspace, JoinedSegments};
use crate::j2c::build::{
    self, CodeBlockRecord, DecompositionLevelRecord, LayerRecord, PrecinctRecord,
    SegmentShareRecord, SubBandRecord,
};
use crate::j2c::ht_block_decode::HtBlockDecodeContext;
use crate::j2c::idwt::{self, ReconstructedComponent};
use crate::j2c::mct;
use crate::j2c::roi::RoiPlan;
use crate::j2c::tag_tree::TagTreeNode;
use crate::j2c::work::StructureWork;
use crate::j2c::DecodedComponentPlane;
#[cfg(feature = "parallel")]
use crate::J2kCodeBlockDecodeWorkspace;

/// The sub-bands of one tile-component.
#[derive(Clone)]
pub(crate) struct TileComponentRecord {
    /// In [`TileRecords::sub_bands`].
    pub(crate) ll_sub_band: usize,
    /// In [`TileRecords::decomposition_levels`], the lowest resolution first.
    pub(crate) decomposition_levels: Range<usize>,
}

impl TileComponentRecord {
    /// The indices of the sub-bands that `resolution` adds: LL for the lowest
    /// one, and HL, LH and HH for each other.
    pub(crate) fn sub_bands_added(
        &self,
        resolution: u8,
        decompositions: &[DecompositionLevelRecord],
    ) -> impl Iterator<Item = usize> + Clone + use<> {
        let bands = match usize::from(resolution).checked_sub(1) {
            None => [Some(self.ll_sub_band), None, None],
            Some(level) => decompositions[self.decomposition_levels.clone()][level]
                .sub_bands
                .map(Some),
        };
        bands.into_iter().flatten()
    }
}

/// Owned decomposition workspace for one active tile.
///
/// Within an image, reset retains capacities and the next build counts them in
/// its live baseline. Crossing to a new image drops every retained allocation.
#[derive(Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the integer, data-checked integer workspace, stale-plane, deferred-zeroing, in-channel last level, row-streamed IDWT and banded Tier-1 switches are independent"
)]
pub(crate) struct TileRecords<'a> {
    pub(crate) segment_shares: Vec<SegmentShareRecord<'a>>,
    pub(crate) layers: Vec<LayerRecord>,
    pub(crate) code_blocks: Vec<CodeBlockRecord>,
    pub(crate) precincts: Vec<PrecinctRecord>,
    pub(crate) tag_tree_nodes: Vec<TagTreeNode>,
    pub(crate) coefficients_f32: Vec<f32>,
    pub(crate) coefficients_i64: Vec<i64>,
    pub(crate) sub_bands: Vec<SubBandRecord>,
    pub(crate) decomposition_levels: Vec<DecompositionLevelRecord>,
    pub(crate) tile_components: Vec<TileComponentRecord>,
    /// The structure this decode has built, over all tiles.
    pub(crate) structure_work: StructureWork,
    /// Set if only a region of the image is decoded.
    pub(crate) region_plan: Option<RoiPlan>,
    /// Whether the tile uses `coefficients_i64`.
    pub(crate) decodes_integers: bool,
    /// Whether a data-dependent exact decode has widened this tile's planned
    /// IDWT workspace charge from `f32` to `i64`.
    pub(crate) data_checked_integer_idwt_charged: bool,
    /// How the built sub-bands' coefficient ranges share `coefficients`.
    pub(crate) coefficient_layout: build::CoefficientLayout,
    /// Whether `coefficients` still holds the previous component's samples.
    /// Tier-1 must zero what it does not decode before the IDWT reads it.
    pub(crate) stale_coefficients: bool,
    /// Whether `build` may only reserve `coefficients`, leaving the tile
    /// decode to zero the `unzeroed_coefficients` it reserved on another pool
    /// thread while this one parses the packets, which never read them.
    pub(crate) defer_coefficient_zeroing: bool,
    pub(crate) unzeroed_coefficients: usize,
    /// Whether the region IDWT writes each component's last level into the
    /// padding of its `component_planes` plane, for `store` to compact in place.
    pub(crate) last_idwt_level_in_channels: bool,
    /// Whether the region IDWT streams this tile's levels a row at a time.
    pub(crate) line_region_idwt: bool,
    /// Whether Tier-1 decodes each component in bands of code-block rows as
    /// the streamed IDWT reaches them. Each sub-band's `coefficients` then
    /// hold one band of its stored rectangle's rows.
    pub(crate) banded_tier1: bool,
    /// Whether Tier-1 decodes each component's bands ahead of the streamed
    /// IDWT on the worker pool (see [`parallel_bands`]). Each sub-band's
    /// `coefficients` then hold a ring of bands.
    pub(crate) parallel_bands: bool,
    /// Whether the band rings of `parallel_bands` hold one band more at
    /// every level, for a classic tile that streams whole rows at full
    /// resolution from a reader per component (see
    /// [`parallel_bands::deep_rings`] and [`parallel_bands::reads_whole_rows`]).
    pub(crate) deep_band_rings: bool,
    /// Whether the finest level's band rings of `parallel_bands` hold one
    /// band fewer, for a classic tile that streams full-width rows from a
    /// reader per component without deep rings (see
    /// [`parallel_bands::shallow_rings`]).
    pub(crate) shallow_band_rings: bool,
    /// Whether the band rings of `parallel_bands` hold two bands at every
    /// level and their bands stay whole, for a decode whose pool other images
    /// share, on a pool too small for deep rings (see
    /// [`parallel_bands::shared_rings`]).
    pub(crate) shared_pool_band_rings: bool,
    /// Whether a tile streaming its rows from `parallel_bands` reconstructs
    /// them through one reader whatever its pool's workers (see
    /// [`parallel_bands::one_reader`]), which finishes each row in the IDWT's
    /// rings and holds no batch of rows.
    pub(crate) one_synthesis_reader: bool,
    /// Whether every component's IDWT rings are live at once, because the
    /// tile streams its rows to a sink, finishing them in the rings.
    pub(crate) lockstep_lines: bool,
    /// How the component the streamed IDWT reconstructs next, one component
    /// at a time, checks its transform values (see `reversible_exact`).
    pub(crate) line_check: super::reversible_exact::LineCheck,
    /// IDWT workspace elements charged for this tile, in its active sample type.
    pub(crate) roi_idwt_charge_elements: usize,
    /// While a band is decoded, the first row of its code-blocks: Tier-1
    /// decodes only the code-blocks that start there, into the rows the
    /// sub-band's `stored_area` then names.
    pub(crate) tier1_band: Option<u32>,
    /// While a band is decoded without zeroing it first, the band's columns,
    /// from its first, that Tier-1 has written or zeroed: the band still
    /// holds the previous band's samples, so each code-block the serial
    /// Tier-1 writes first zeroes the columns between these and its own
    /// (see `subband::cover_band_block`), and the band decode zeroes the
    /// rest. `None` when Tier-1 writes into zeroed storage.
    pub(crate) tier1_band_columns: Option<u32>,
    /// Planned non-segment live bytes for the active tile and future decode scratch.
    pub(crate) structural_workspace_bytes: usize,
    /// Set when region decode deferred coefficient storage until the ROI
    /// plan is known. Holds the whole-plane IDWT workspace the plan left out,
    /// which must be charged if decode falls back to the whole tile.
    pub(crate) deferred_idwt_workspace_elements: Option<usize>,
    /// Allocation/cap failure raised from the option-based packet parser.
    pub(crate) packet_workspace_error: Option<DecodeError>,
    /// The scratch precincts parsed-only precincts borrow during parsing.
    pub(crate) parse_scratch: Option<build::ParseScratch>,
}

/// The code-blocks of `sub_band`, one precinct after the other. It takes the
/// two lists by themselves, so that the coefficients can change meanwhile.
pub(crate) fn code_blocks_of<'s>(
    precincts: &'s [PrecinctRecord],
    code_blocks: &'s [CodeBlockRecord],
    sub_band: &SubBandRecord,
) -> impl Iterator<Item = &'s CodeBlockRecord> {
    precincts[sub_band.precincts.clone()]
        .iter()
        .flat_map(|precinct| &code_blocks[precinct.code_blocks.clone()])
}

impl TileRecords<'_> {
    pub(in crate::j2c) fn code_block_required(
        &self,
        sub_band_index: usize,
        block: &CodeBlockRecord,
    ) -> bool {
        self.region_plan
            .as_ref()
            .is_none_or(|plan| plan.code_block_required(sub_band_index, block.area))
    }

    pub(crate) fn reset_for_next_tile(&mut self) {
        self.segment_shares.clear();
        self.layers.clear();
        self.code_blocks.clear();
        self.precincts.clear();
        self.tag_tree_nodes.clear();
        self.coefficients_f32.clear();
        self.coefficients_i64.clear();
        self.sub_bands.clear();
        self.decomposition_levels.clear();
        self.tile_components.clear();
        self.region_plan = None;
        self.decodes_integers = false;
        self.data_checked_integer_idwt_charged = false;
        self.coefficient_layout = build::CoefficientLayout::Tile;
        self.stale_coefficients = false;
        self.defer_coefficient_zeroing = false;
        self.unzeroed_coefficients = 0;
        self.last_idwt_level_in_channels = false;
        self.line_region_idwt = false;
        self.banded_tier1 = false;
        self.parallel_bands = false;
        self.deep_band_rings = false;
        self.shallow_band_rings = false;
        self.shared_pool_band_rings = false;
        self.one_synthesis_reader = false;
        self.lockstep_lines = false;
        self.line_check = super::reversible_exact::LineCheck::default();
        self.roi_idwt_charge_elements = 0;
        self.tier1_band = None;
        self.tier1_band_columns = None;
        self.structural_workspace_bytes = 0;
        self.deferred_idwt_workspace_elements = None;
        self.packet_workspace_error = None;
        self.parse_scratch = None;
    }

    /// Empty records of a decode that counts its structure in `work`.
    pub(crate) fn counted_in(work: &StructureWork) -> Self {
        Self {
            structure_work: work.clone(),
            ..Self::default()
        }
    }

    /// Drop every buffer. What the decode has built so far still counts.
    pub(crate) fn release_all_allocations(&mut self) {
        *self = Self::counted_in(&self.structure_work);
    }

    /// Release everything, keeping the lifetime-free owners' capacity in
    /// `owners` for the next image. Segments, which borrow the input, and the
    /// per-image ROI plan and parse scratch are dropped.
    pub(crate) fn release_into(&mut self, owners: &mut DecompositionOwners) {
        let records = core::mem::take(self);
        owners.keep_larger(records);
    }

    /// Take over `owners`' cleared buffers wherever they hold more capacity
    /// than this storage. Called once the decode's baseline has charged
    /// them, before the first tile is built; the build then counts them by
    /// capacity, as it counts a previous tile's buffers.
    pub(crate) fn adopt(&mut self, owners: &mut DecompositionOwners) {
        let owned = core::mem::take(owners);
        adopt_larger(&mut self.layers, owned.layers);
        adopt_larger(&mut self.code_blocks, owned.code_blocks);
        adopt_larger(&mut self.precincts, owned.precincts);
        adopt_larger(&mut self.tag_tree_nodes, owned.tag_tree_nodes);
        adopt_larger(&mut self.coefficients_f32, owned.coefficients);
        adopt_larger(&mut self.coefficients_i64, owned.coefficients_i64);
        adopt_larger(&mut self.sub_bands, owned.sub_bands);
        adopt_larger(&mut self.decomposition_levels, owned.decompositions);
        adopt_larger(&mut self.tile_components, owned.tile_decompositions);
    }

    pub(crate) fn retained_capacity_bytes(&self) -> Result<usize> {
        let mut bytes = 0_usize;
        include_capacity::<SegmentShareRecord<'_>>(&mut bytes, self.segment_shares.capacity())?;
        include_capacity::<LayerRecord>(&mut bytes, self.layers.capacity())?;
        include_capacity::<CodeBlockRecord>(&mut bytes, self.code_blocks.capacity())?;
        include_capacity::<PrecinctRecord>(&mut bytes, self.precincts.capacity())?;
        include_capacity::<TagTreeNode>(&mut bytes, self.tag_tree_nodes.capacity())?;
        include_capacity::<f32>(&mut bytes, self.coefficients_f32.capacity())?;
        include_capacity::<i64>(&mut bytes, self.coefficients_i64.capacity())?;
        include_capacity::<SubBandRecord>(&mut bytes, self.sub_bands.capacity())?;
        include_capacity::<DecompositionLevelRecord>(
            &mut bytes,
            self.decomposition_levels.capacity(),
        )?;
        include_capacity::<TileComponentRecord>(&mut bytes, self.tile_components.capacity())?;
        Ok(bytes)
    }
}

/// The lifetime-free buffers of [`TileRecords`], kept between
/// images by a reusable decoder workspace so that a batch of similar images
/// does not allocate, zero-fill and page-fault its coefficient storage and
/// code-block records again for every image.
///
/// Every buffer is empty; only capacity is kept. A decode charges it as
/// retained scratch until the storage adopts it, and a capacity retry or a
/// decode that streams rows releases it like the other retained scratch.
#[derive(Default)]
pub(crate) struct DecompositionOwners {
    layers: Vec<LayerRecord>,
    code_blocks: Vec<CodeBlockRecord>,
    precincts: Vec<PrecinctRecord>,
    tag_tree_nodes: Vec<TagTreeNode>,
    coefficients: Vec<f32>,
    coefficients_i64: Vec<i64>,
    sub_bands: Vec<SubBandRecord>,
    decompositions: Vec<DecompositionLevelRecord>,
    tile_decompositions: Vec<TileComponentRecord>,
}

impl DecompositionOwners {
    /// Keep `storage`'s buffers, cleared, where they hold more capacity than
    /// the ones already kept.
    fn keep_larger(&mut self, storage: TileRecords<'_>) {
        adopt_larger(&mut self.layers, storage.layers);
        adopt_larger(&mut self.code_blocks, storage.code_blocks);
        adopt_larger(&mut self.precincts, storage.precincts);
        adopt_larger(&mut self.tag_tree_nodes, storage.tag_tree_nodes);
        adopt_larger(&mut self.coefficients, storage.coefficients_f32);
        adopt_larger(&mut self.coefficients_i64, storage.coefficients_i64);
        adopt_larger(&mut self.sub_bands, storage.sub_bands);
        adopt_larger(&mut self.decompositions, storage.decomposition_levels);
        adopt_larger(&mut self.tile_decompositions, storage.tile_components);
    }

    /// The kept sub-band coefficient buffer's address and capacity.
    #[cfg(test)]
    pub(crate) fn coefficient_owner_for_test(&self) -> (*const f32, usize) {
        (self.coefficients.as_ptr(), self.coefficients.capacity())
    }

    /// Keep an empty coefficient buffer of `capacity`, as a decode would.
    #[cfg(test)]
    pub(crate) fn keep_coefficients_for_test(&mut self, capacity: usize) {
        self.coefficients = Vec::with_capacity(capacity);
    }

    /// The bytes of capacity kept, checked against the decode cap.
    pub(crate) fn capacity_bytes(&self) -> Result<usize> {
        let mut bytes = 0_usize;
        include_capacity::<LayerRecord>(&mut bytes, self.layers.capacity())?;
        include_capacity::<CodeBlockRecord>(&mut bytes, self.code_blocks.capacity())?;
        include_capacity::<PrecinctRecord>(&mut bytes, self.precincts.capacity())?;
        include_capacity::<TagTreeNode>(&mut bytes, self.tag_tree_nodes.capacity())?;
        include_capacity::<f32>(&mut bytes, self.coefficients.capacity())?;
        include_capacity::<i64>(&mut bytes, self.coefficients_i64.capacity())?;
        include_capacity::<SubBandRecord>(&mut bytes, self.sub_bands.capacity())?;
        include_capacity::<DecompositionLevelRecord>(&mut bytes, self.decompositions.capacity())?;
        include_capacity::<TileComponentRecord>(&mut bytes, self.tile_decompositions.capacity())?;
        Ok(bytes)
    }
}

/// Replace `kept` with `offered`, cleared, when `offered` has more capacity;
/// the smaller buffer is freed. Stale values are never kept: both are empty
/// afterwards.
fn adopt_larger<T>(kept: &mut Vec<T>, mut offered: Vec<T>) {
    if offered.capacity() > kept.capacity() {
        offered.clear();
        *kept = offered;
    } else {
        kept.clear();
    }
}

fn include_capacity<T>(bytes: &mut usize, capacity: usize) -> Result<()> {
    let additional = capacity
        .checked_mul(size_of::<T>())
        .ok_or(ValidationError::ImageTooLarge)?;
    *bytes = bytes
        .checked_add(additional)
        .ok_or(ValidationError::ImageTooLarge)?;
    if *bytes > crate::DEFAULT_MAX_DECODE_BYTES {
        return Err(ValidationError::ImageTooLarge.into());
    }
    Ok(())
}

/// What decoding a tile needs besides the tile itself. Buffers and settings
/// stay for the next tile, the rest is set again for each one.
#[derive(Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the rounding, deferred-MCT and row-streamed IDWT switches are independent, and test builds add switches that pin the per-sub-band HT, whole-code-block storage, separate last-level IDWT and staged RGB8 pack paths"
)]
pub(crate) struct TileWorkspace {
    /// Current operation policy; it is cleared before retaining a workspace.
    pub(crate) operation_control: crate::DecodeOperationControl,
    /// The samples of the component that was transformed last.
    pub(crate) reconstructed: ReconstructedComponent,
    /// A scratch buffer used during IDWT.
    pub(crate) wavelet_scratch: Vec<f32>,
    /// Per-worker band buffers for the row-banded IDWT.
    pub(crate) idwt_band_scratch: Vec<f32>,
    /// A scratch buffer used during exact reversible integer IDWT.
    pub(crate) idwt_scratch_buffer_i64: Vec<i64>,
    /// The rings of rows the row-streamed region IDWT keeps for each level.
    pub(crate) idwt_line_rings: Vec<f32>,
    /// Buffers of the Part 1 block decoder.
    pub(crate) classic_block: ClassicBlockWorkspace,
    /// Reusable buffers for decoding bitplanes.
    pub(crate) classic_segments: JoinedSegments,
    /// Buffers of the HTJ2K block decoder.
    pub(crate) ht_block_decode_context: HtBlockDecodeContext,
    /// Scratch an HTJ2K code-block that the sub-band stores only part of
    /// decodes into before its stored part is copied out, sized with the
    /// serial Tier-1 workspace.
    pub(crate) ht_clipped_block_scratch: Vec<f32>,
    #[cfg(feature = "parallel")]
    pub(in crate::j2c::decode) ht_task_workspaces: Vec<workspace::HtTaskWorkspace>,
    /// One classic workspace per worker of the tile-wide route.
    #[cfg(feature = "parallel")]
    pub(in crate::j2c::decode) classic_task_workspaces:
        Vec<workspace::TaskWorkspace<J2kCodeBlockDecodeWorkspace>>,
    #[cfg(feature = "parallel")]
    pub(in crate::j2c::decode) parallel_coefficients: Vec<f32>,
    /// Test-only switch that keeps tiles off the tile-wide route, on the
    /// per-sub-band path, so its slab and bank behavior stays covered.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) force_per_sub_band: bool,
    /// One-shot fault injection after a tile route has written coefficients.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) tile_route_post_decode: Option<fn(&mut TileRecords<'_>) -> Result<()>>,
    /// Test-only switch that stores whole code-blocks in region decode, as a
    /// hooked decode does, so clipped storage can be compared against it.
    #[cfg(test)]
    pub(crate) store_whole_code_blocks: bool,
    /// Test-only switch that decodes Tier-1 over whole windows before the
    /// streamed IDWT, as a parallel decode does, so banded Tier-1 can be
    /// compared against it.
    #[cfg(test)]
    pub(crate) whole_window_tier1: bool,
    /// Test-only: the first band task started, by a pool worker or by a
    /// reader decoding bands itself, is abandoned, so the band is left
    /// running with nobody to finish it.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) strand_pool_band: bool,
    /// Test-only: with `strand_pool_band`, the band task started after this
    /// many others is the one abandoned.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) strand_pool_band_after: usize,
    /// Test-only: a streamed tile's band decode after this many fails as a
    /// corrupt code-block's would, on serial and pool bands.
    #[cfg(test)]
    pub(crate) fail_band_after: Option<usize>,
    /// Test-only: each pool band splits into this many parts, as far as its
    /// blocks allow, whatever the pool's size.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) band_parts: Option<usize>,
    /// Test-only: the average work per band below which a component's
    /// bands decode over whole windows instead of on the pool; zero, so
    /// unit tests' tiny fixtures take the pool, unless a test sets it.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) band_work_cutoff: usize,
    /// Test-only capacity failure when building the optional band row index.
    #[cfg(test)]
    pub(crate) reject_band_index: bool,
    /// Test-only: a serial band decode fills its band with a value no
    /// coefficient of the test images takes, so a sample Tier-1 neither
    /// writes nor zeroes shows in the output, and zeroes only the columns
    /// Tier-1 leaves unwritten on every target (see
    /// `banded_tier1::schedule::ZERO_UNWRITTEN_COLUMNS_ONLY`).
    #[cfg(test)]
    pub(crate) poison_tier1_bands: bool,
    /// Test-only switch that keeps the region IDWT's last level in its own
    /// window, as a hooked decode does, so writing it into `component_planes`
    /// can be compared against it.
    #[cfg(test)]
    pub(crate) separate_last_idwt_level: bool,
    /// Test-only switch that keeps the last IDWT level of an RGB8 or
    /// single-component decode and its pack apart, so the fused pass can be
    /// compared against them.
    #[cfg(test)]
    pub(crate) staged_rgb8_pack: bool,
    /// Test-only switch that lets an `Auto` decode of a small image run
    /// serially, as every other build does. Tests leave it off so their
    /// small fixtures still exercise the parallel routes.
    #[cfg(test)]
    pub(crate) serial_small_decodes: bool,
    /// Test-only switch that lets a parallel `decode_into` called from outside
    /// the pool move onto it, as every other build does. Tests leave it off so
    /// their per-thread counters see the decode.
    #[cfg(test)]
    pub(crate) enter_pool: bool,
    /// Test-only decode budget for the component planes, in place of the
    /// default: `reset` charges them against it, and a region decode
    /// compares them with it when it chooses whether its rows stream from
    /// serial bands (see `choose_region_idwt`).
    #[cfg(test)]
    pub(crate) planes_budget: Option<usize>,
    /// The planes of all components.
    pub(crate) component_planes: Vec<DecodedComponentPlane>,
    /// Optional output window for region-local decode storage.
    pub(crate) wanted_output: Option<WantedOutput>,
    /// Whether irreversible samples are being decoded for an integer output.
    pub(crate) round_irreversible_output: bool,
    /// Whether the inverse MCT is left to the caller's RGB8 pack, set
    /// around a decode like `round_irreversible_output`.
    pub(crate) defer_mct: bool,
    /// Whether a single-component grayscale decode may leave its final IDWT
    /// level to the caller's native sample pack.
    pub(crate) defer_native_last_level: bool,
    /// Whether this context's decodes share their pool with other images
    /// decoding at the same time (see `DecoderContext::set_shared_pool`).
    pub(crate) shared_pool: bool,
    /// The inverse MCT this decode left to the caller.
    pub(crate) deferred_mct: Option<mct::DeferredMct>,
    /// The final IDWT level and shift a single-component grayscale decode left
    /// to the caller's native sample pack.
    pub(crate) deferred_native_last_level: Option<(idwt::LastLevel, mct::NativePackTransform)>,
    /// Tiles whose inverse RCT runs in integers: their samples' bounds
    /// don't show the `f32` transform exact (see `reversible_exact`).
    pub(crate) exact_rct_tiles: Vec<super::reversible_exact::ExactRctTile>,
    /// What the last checked component's streamed IDWT wrote into its
    /// plane, for the tile's colour transform (see `reversible_exact`).
    pub(crate) checked_line_samples: Option<super::reversible_exact::StreamedSamples>,
    /// The last IDWT level this decode leaves to the RGB8 pack with the
    /// deferred MCT: the IDWT stops one level short, at the level's LL band,
    /// and each plane receives the level's other sub-bands instead of samples.
    pub(crate) fused_last_level: Option<idwt::LastLevel>,
    /// Samples, over all components, that `store` must write because the
    /// planes were reused without zeroing; zero when the planes were zeroed.
    pub(crate) unzeroed_plane_samples: usize,
    /// Component-plane samples `store` wrote during the current decode.
    pub(crate) stored_plane_samples: usize,
    /// The sample count of the last component's plane when `reset` left it
    /// unallocated for a fused RGB8 decode to fill with its coefficients.
    pub(crate) deferred_plane: Option<usize>,
    /// Set for a region decode whose component planes reserve room for this
    /// padded size, so a tile covering the whole region can write its last
    /// IDWT level into them.
    pub(crate) last_idwt_level_padding: Option<(u32, u32)>,
    /// Whether the current call may use the row-streamed region IDWT. Set
    /// around a decode by the outputs that allow it, like `wanted_output`.
    pub(crate) line_region_idwt_permitted: bool,
    /// Whether this decode streams the region IDWT a row at a time.
    pub(crate) line_region_idwt: bool,
    /// Whether this decode hands the region's samples to a row sink as the
    /// streamed IDWT finishes them, with no component planes.
    pub(crate) stream_rows: bool,
    /// Whether decoded output undoes premultiplied alpha in source code
    /// values before colour conversion, scoped around one decode.
    pub(crate) straight_alpha_output: bool,
    /// Samples, over all components, handed to the row sink this decode.
    pub(crate) streamed_samples: usize,
    /// Debug counters for tests and ROI instrumentation.
    pub(crate) debug_counters: DecodeDebugCounters,
    /// Decomposition buffers kept from the previous image, charged as
    /// retained scratch until the next decode's storage adopts them.
    pub(crate) decomposition_owners: DecompositionOwners,
}

impl TileWorkspace {
    pub(super) fn release_all_allocations(&mut self) {
        let operation_control = core::mem::take(&mut self.operation_control);
        let output_region = self.wanted_output;
        let round_irreversible_output = self.round_irreversible_output;
        let defer_mct = self.defer_mct;
        let defer_native_last_level = self.defer_native_last_level;
        let line_region_idwt_permitted = self.line_region_idwt_permitted;
        #[cfg(all(test, feature = "parallel"))]
        let force_per_sub_band = self.force_per_sub_band;
        #[cfg(all(test, feature = "parallel"))]
        let tile_route_post_decode = self.tile_route_post_decode;
        #[cfg(test)]
        let store_whole_code_blocks = self.store_whole_code_blocks;
        #[cfg(test)]
        let whole_window_tier1 = self.whole_window_tier1;
        #[cfg(test)]
        let reject_band_index = self.reject_band_index;
        #[cfg(test)]
        let poison_tier1_bands = self.poison_tier1_bands;
        #[cfg(test)]
        let separate_last_idwt_level = self.separate_last_idwt_level;
        #[cfg(test)]
        let staged_rgb8_pack = self.staged_rgb8_pack;
        #[cfg(test)]
        let serial_small_decodes = self.serial_small_decodes;
        #[cfg(test)]
        let enter_pool = self.enter_pool;
        #[cfg(test)]
        let planes_budget = self.planes_budget;
        *self = Self::default();
        self.operation_control = operation_control;
        self.wanted_output = output_region;
        self.round_irreversible_output = round_irreversible_output;
        self.defer_mct = defer_mct;
        self.defer_native_last_level = defer_native_last_level;
        self.line_region_idwt_permitted = line_region_idwt_permitted;
        #[cfg(all(test, feature = "parallel"))]
        {
            self.force_per_sub_band = force_per_sub_band;
            self.tile_route_post_decode = tile_route_post_decode;
        }
        #[cfg(test)]
        {
            self.store_whole_code_blocks = store_whole_code_blocks;
            self.whole_window_tier1 = whole_window_tier1;
            self.reject_band_index = reject_band_index;
            self.poison_tier1_bands = poison_tier1_bands;
            self.separate_last_idwt_level = separate_last_idwt_level;
            self.staged_rgb8_pack = staged_rgb8_pack;
            self.serial_small_decodes = serial_small_decodes;
            self.enter_pool = enter_pool;
            self.planes_budget = planes_budget;
        }
    }

    pub(super) fn release_tile_scratch_allocations(&mut self) {
        self.release_idwt_allocations();
        self.release_tier1_allocations();
    }

    pub(super) fn release_tier1_allocations(&mut self) {
        self.decomposition_owners = DecompositionOwners::default();
        self.classic_block = ClassicBlockWorkspace::default();
        self.classic_segments = JoinedSegments::default();
        self.ht_block_decode_context = HtBlockDecodeContext::default();
        self.ht_clipped_block_scratch = Vec::new();
        #[cfg(feature = "parallel")]
        {
            self.ht_task_workspaces = Vec::new();
            self.classic_task_workspaces = Vec::new();
            self.parallel_coefficients = Vec::new();
        }
    }

    pub(crate) fn serial_tier1_capacity_bytes(&self) -> Result<usize> {
        let classic_bytes = self.classic_block.allocated_bytes()?;
        let buffer_bytes = self.classic_segments.allocated_bytes()?;
        let ht_bytes = self.ht_block_decode_context.allocated_bytes()?;
        let clipped_bytes = self
            .ht_clipped_block_scratch
            .capacity()
            .checked_mul(size_of::<f32>())
            .ok_or(ValidationError::ImageTooLarge)?;
        classic_bytes
            .checked_add(buffer_bytes)
            .and_then(|bytes| bytes.checked_add(ht_bytes))
            .and_then(|bytes| bytes.checked_add(clipped_bytes))
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    pub(crate) fn tier1_capacity_bytes(&self) -> Result<usize> {
        let serial_bytes = self.serial_tier1_capacity_bytes()?;
        #[cfg(feature = "parallel")]
        {
            let classic_bytes = workspace::task_workspace_bytes(&self.classic_task_workspaces)?;
            serial_bytes
                .checked_add(workspace::task_workspace_bytes(&self.ht_task_workspaces)?)
                .and_then(|bytes| bytes.checked_add(classic_bytes))
                .and_then(|bytes| {
                    self.parallel_coefficients
                        .capacity()
                        .checked_mul(size_of::<f32>())
                        .and_then(|coefficient_bytes| bytes.checked_add(coefficient_bytes))
                })
                .ok_or(ValidationError::ImageTooLarge.into())
        }
        #[cfg(not(feature = "parallel"))]
        {
            Ok(serial_bytes)
        }
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn ht_parallel_workspace_count(&self) -> usize {
        self.ht_task_workspaces.len()
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn ht_parallel_workspace_bytes(&self) -> Result<usize> {
        workspace::task_workspace_bytes(&self.ht_task_workspaces)
    }

    pub(crate) fn idwt_capacity_bytes(&self) -> Result<usize> {
        let mut bytes = 0_usize;
        include_capacity::<f32>(&mut bytes, self.reconstructed.samples_f32.capacity())?;
        include_capacity::<i64>(&mut bytes, self.reconstructed.samples_i64.capacity())?;
        include_capacity::<f32>(&mut bytes, self.wavelet_scratch.capacity())?;
        include_capacity::<f32>(&mut bytes, self.idwt_band_scratch.capacity())?;
        include_capacity::<i64>(&mut bytes, self.idwt_scratch_buffer_i64.capacity())?;
        include_capacity::<f32>(&mut bytes, self.idwt_line_rings.capacity())?;
        bytes
            .checked_add(super::reversible_exact::retained_capacity_bytes(
                &self.exact_rct_tiles,
                self.checked_line_samples.as_ref(),
            )?)
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    /// Tier-1 scratch, and the decomposition buffers (sub-band coefficients
    /// and code-block records) kept from the previous image, which a decode
    /// moves into its storage before the first tile: what a workspace
    /// reports as its retained Tier-1 bytes.
    pub(crate) fn retained_tier1_bytes(&self) -> Result<usize> {
        self.tier1_capacity_bytes()?
            .checked_add(self.decomposition_owners.capacity_bytes()?)
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    pub(crate) fn retained_scratch_bytes(&self) -> Result<usize> {
        self.retained_tier1_bytes()?
            .checked_add(self.idwt_capacity_bytes()?)
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    fn release_idwt_allocations(&mut self) {
        self.reconstructed = ReconstructedComponent::default();
        self.wavelet_scratch = Vec::new();
        self.idwt_band_scratch = Vec::new();
        self.idwt_scratch_buffer_i64 = Vec::new();
        self.idwt_line_rings = Vec::new();
        self.exact_rct_tiles = Vec::new();
        self.checked_line_samples = None;
    }
}
