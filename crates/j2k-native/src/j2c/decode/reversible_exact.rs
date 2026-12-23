// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact reversible transforms for tiles whose headers don't prove the
//! `f32` transforms exact.
//!
//! The `f32` reversible transforms are exact while every value they compute
//! is an integer of magnitude at most 2^24, so they run whenever a bound
//! shows that. Most headers do (see `reversible_range`). For a tile whose
//! header doesn't, each component's bound is computed again from its decoded
//! coefficients, after Tier-1 and before its IDWT. A component that bound
//! doesn't cover runs its IDWT in integers from the same coefficients, which
//! convert exactly, and a tile whose sample bounds don't cover its colour
//! transform runs that in integers too, at the end of the decode. Nothing is
//! decoded twice.
//!
//! The row-streamed region IDWT reads its bands a row at a time, so it
//! bounds each level from the rows it has read, before every row, and
//! switches a level and every finer one to integers once that bound passes
//! the `f32` range (see `idwt::lines_exact`). Its colour transform is
//! checked row by row where the rows stream to a sink, and per tile from the
//! samples written where they go to planes.

use alloc::vec::Vec;
use core::{mem::size_of, ops::Range};

use super::super::build::{self, SubBandKind};
use super::super::codestream::{ComponentParameters, MainHeader, Transformation};
use super::super::idwt::{self, largest_magnitude};
use super::super::reversible_range::{
    self, header_band_bounds, rct_fits, sample_bound, tile_applies_rct, F32_EXACT_INTEGER_LIMIT,
};
use super::super::tile::TileToDecode;
use super::store::{mct_tile_rect, plane_rect_and_stride};
use super::{DecodeAllocationBudget, TileRecords, TileWorkspace};
use crate::error::{DecodingError, Result, ValidationError};
use crate::tiles::Rect;
use crate::{try_reserve_decode_elements, HtCodeBlockDecoder};

/// Reserve one new exact-sample sidecar against every owner already live for
/// `storage`, then keep its actual capacity in the structural baseline for
/// the rest of the tile.
fn reserve_wide_samples(
    records: &mut TileRecords<'_>,
    wide: &mut Vec<i64>,
    count: usize,
) -> Result<()> {
    let mut budget = DecodeAllocationBudget::for_storage(records)?;
    budget.reserve_new(wide, count)?;
    let bytes = wide
        .capacity()
        .checked_mul(size_of::<i64>())
        .ok_or(ValidationError::ImageTooLarge)?;
    records.structural_workspace_bytes = records
        .structural_workspace_bytes
        .checked_add(bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    Ok(())
}

/// Set by tests to keep the samples of every integer component that a
/// colour transform follows, and to run those tiles' transform in integers,
/// whatever the samples' bounds. Tile workers read it, so it is shared by
/// every thread; it changes no decoded sample. Tests set it through
/// [`keeping_wide_samples`], one at a time.
#[cfg(test)]
static KEEP_WIDE_SAMPLES: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Serializes the tests that set [`KEEP_WIDE_SAMPLES`].
#[cfg(test)]
static KEEP_WIDE_SAMPLES_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Run `decode` with [`KEEP_WIDE_SAMPLES`] set, while no other test sets it.
#[cfg(test)]
pub(crate) fn keeping_wide_samples<R>(decode: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            KEEP_WIDE_SAMPLES.store(false, core::sync::atomic::Ordering::Relaxed);
        }
    }
    let _lock = KEEP_WIDE_SAMPLES_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    KEEP_WIDE_SAMPLES.store(true, core::sync::atomic::Ordering::Relaxed);
    let _reset = Reset;
    decode()
}

#[cfg(test)]
fn keep_wide_samples() -> bool {
    KEEP_WIDE_SAMPLES.load(core::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(test))]
const fn keep_wide_samples() -> bool {
    false
}

/// How a component's row-streamed IDWT checks its transform values.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LineCheck {
    /// The levels its header proves exact, which need no check, when its
    /// levels bound what they read and switch to integers.
    pub(crate) checked: Option<reversible_range::HeaderLevels>,
    /// Whether the inverse RCT follows it, which needs its samples past
    /// 2^24 exactly.
    pub(crate) colour: bool,
    /// Whether its levels may lift in `i32` lanes instead, unchecked (see
    /// [`integer_lanes`]), where their windows allow it.
    pub(crate) lanes: bool,
}

/// How component `component_index` of `tile` checks its streamed IDWT: a
/// reversible component of a tile that needs the data check, from the first
/// level its header doesn't prove exact, unless it lifts in `i32` lanes.
pub(crate) fn line_check(tile: &TileToDecode<'_>, component_index: usize) -> LineCheck {
    let info = tile.components.get(component_index);
    let checked = info
        .filter(|info| reversible_range::is_reversible(info) && tile_needs_data_check(tile))
        .map(reversible_range::header_levels);
    LineCheck {
        checked,
        colour: checked.is_some() && component_index < 3 && tile_applies_rct(tile),
        lanes: info.is_some_and(|info| integer_lanes(tile, info)),
    }
}

/// Whether component `info` of `tile` may run its inverse 5/3 transform in
/// `i32` lanes (see `idwt::integer`) with no data check: its header bounds
/// every value within `i32`, and no inverse RCT follows. The RCT runs in
/// `f32`, so its tiles would turn every row into values before it; on an
/// Apple M5 Max that made 8-bit RGB images decode up to 5% slower with a
/// worker per core, and they keep the `f32` transforms.
pub(crate) fn integer_lanes(tile: &TileToDecode<'_>, info: &ComponentParameters) -> bool {
    lanes_enabled() && !tile_applies_rct(tile) && reversible_range::header_fits_i32(info)
}

/// Set by tests to keep every component off the `i32` lanes, so that the
/// `f32` transforms and their data check run as they would without them.
/// Tile workers read it, so it is shared by every thread; it changes no
/// decoded sample. Tests set it through [`with_integer_lanes`].
#[cfg(test)]
static INTEGER_LANES_OFF: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Serializes the tests that choose whether components take the lanes.
#[cfg(test)]
static INTEGER_LANES_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
std::thread_local! {
    /// Whether this thread holds [`INTEGER_LANES_LOCK`], so that a choice
    /// made inside another one keeps it instead of waiting for itself.
    static HOLDS_INTEGER_LANES_LOCK: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Run `decode` with the `i32` lanes on or off, while no other test
/// chooses, then restore the choice made before.
#[cfg(test)]
pub(crate) fn with_integer_lanes<R>(on: bool, decode: impl FnOnce() -> R) -> R {
    use core::sync::atomic::Ordering;
    struct Restore {
        off: bool,
        lock: Option<std::sync::MutexGuard<'static, ()>>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            INTEGER_LANES_OFF.store(self.off, Ordering::Relaxed);
            if self.lock.take().is_some() {
                HOLDS_INTEGER_LANES_LOCK.with(|holds| holds.set(false));
            }
        }
    }
    let lock = (!HOLDS_INTEGER_LANES_LOCK.with(core::cell::Cell::get)).then(|| {
        let lock = INTEGER_LANES_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        HOLDS_INTEGER_LANES_LOCK.with(|holds| holds.set(true));
        lock
    });
    let _restore = Restore {
        off: INTEGER_LANES_OFF.swap(!on, Ordering::Relaxed),
        lock,
    };
    decode()
}

#[cfg(test)]
fn lanes_enabled() -> bool {
    !INTEGER_LANES_OFF.load(core::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(test))]
const fn lanes_enabled() -> bool {
    true
}

/// Whether the inverse RCT of a streamed row, whose first three
/// components' rows are `rows`, with their integers where their last level
/// runs in integers and the bounds their reconstructions give, must run in
/// integers: neither the bounds nor the rows' own largest magnitudes show
/// the `f32` transform exact.
pub(crate) fn streamed_rct_needs_integers(
    rows: [&[f32]; 3],
    integers: [Option<&[i32]>; 3],
    bounds: [Option<u64>; 3],
) -> bool {
    if keep_wide_samples() && integers.iter().any(Option::is_some) {
        return true;
    }
    if let [Some(y), Some(cb), Some(cr)] = bounds {
        if rct_fits([y, cb, cr]) {
            return false;
        }
    }
    let largest = |index: usize| {
        integers[index].map_or_else(
            || idwt::largest_magnitude(rows[index]),
            idwt::largest_integer_magnitude,
        )
    };
    !rct_fits([largest(0), largest(1), largest(2)])
}

/// Whether bounds on the samples of a tile's first three components show
/// its `f32` inverse RCT exact.
pub(crate) fn bounds_fit_rct(bounds: &[Option<u64>]) -> bool {
    match bounds {
        [Some(y), Some(cb), Some(cr), ..] => rct_fits([*y, *cb, *cr]),
        _ => false,
    }
}

/// Whether a streamed row whose last level runs in integers keeps those
/// integers for the inverse RCT: `f32` can't hold some of its samples.
#[cfg(feature = "parallel")]
pub(crate) fn row_keeps_integers(integers: &[i32]) -> bool {
    keep_wide_samples() || idwt::past_f32(idwt::largest_integer_magnitude(integers))
}

/// Keep `integers` in `out` as their bits, which [`integer_bits`] reads
/// back.
#[cfg(feature = "parallel")]
pub(crate) fn store_integer_bits(integers: &[i32], out: &mut [f32]) {
    for (out, &value) in out.iter_mut().zip(integers) {
        *out = f32::from_bits(value.cast_unsigned());
    }
}

/// The integers [`store_integer_bits`] kept in `row`.
#[cfg(feature = "parallel")]
pub(crate) use crate::math::stored_i32_bits as integer_bits;

/// Round the integers [`store_integer_bits`] kept in `row` to `f32` in
/// place: exact up to 2^24, where an integer output clamps what lies past
/// it.
#[cfg(feature = "parallel")]
pub(crate) fn round_integer_bits(row: &mut [f32]) {
    for sample in row {
        #[expect(
            clippy::cast_precision_loss,
            reason = "samples past 2^24 round once; integer outputs clamp them"
        )]
        let value = sample.to_bits().cast_signed() as f32;
        *sample = value;
    }
}

/// What a checked component's streamed IDWT writes into its plane: a bound
/// on its samples and, when the inverse RCT follows and a row holds samples
/// `f32` can't, every row of `rect` as integers, for the transform after
/// them. Rows written before that one hold samples `f32` holds, and are read
/// back from the plane. While the last level runs in `f32`, its rows take
/// their bound from the reconstruction rather than from a pass over them.
#[derive(Debug)]
pub(crate) struct StreamedSamples {
    component: usize,
    colour: bool,
    /// The rows and columns the reconstruction writes, on the plane's grid.
    rect: Rect,
    largest: u64,
    /// Whether `largest` is the reconstruction's bound rather than the
    /// samples' own largest magnitude.
    estimated: bool,
    wide: Vec<i64>,
    /// The live budget at the start of this component. Stored and pooled
    /// readers have allocated everything else already; on-demand readers
    /// replace this with their current storage budget when the sidecar grows.
    budget: DecodeAllocationBudget,
    /// Whether the row reader already put `wide` in storage's live baseline.
    wide_charged: bool,
    /// Rows of `rect` written so far, and of those, the first ones, written
    /// while the last level ran in `f32`.
    rows: usize,
    float_rows: usize,
}

impl StreamedSamples {
    pub(crate) fn new(
        component: usize,
        colour: bool,
        rect: Rect,
        budget: DecodeAllocationBudget,
    ) -> Self {
        Self {
            component,
            colour,
            rect,
            largest: 0,
            estimated: false,
            wide: Vec::new(),
            budget,
            wide_charged: false,
            rows: 0,
            float_rows: 0,
        }
    }

    /// Bound the rows written in `f32` once every row is written, with
    /// `bound`, the reconstruction's bound on its rows while its last level
    /// runs in `f32`, or else from the plane, `plane_width` samples a row
    /// over `region`, whose rows hold them exactly.
    pub(crate) fn close(
        &mut self,
        bound: Option<u64>,
        (plane, plane_width): (&[f32], usize),
        region: Rect,
    ) -> Result<()> {
        if self.float_rows == 0 {
            return Ok(());
        }
        if let Some(bound) = bound.filter(|_| self.float_rows == self.rows) {
            self.largest = self.largest.max(bound);
            self.estimated = true;
            return Ok(());
        }
        let width = self.rect.width() as usize;
        for y in (self.rect.y.start()..).take(self.float_rows) {
            let start = (y - region.y.start()) as usize * plane_width
                + (self.rect.x.start() - region.x.start()) as usize;
            let row = plane
                .get(start..start + width)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            self.largest = self.largest.max(idwt::largest_magnitude(row));
        }
        Ok(())
    }

    /// Take the next row of `rect` before it is written into `plane`, the
    /// samples of `region` with rows `plane_width` apart.
    pub(crate) fn take_row(
        &mut self,
        row: &idwt::StreamedRow<'_>,
        (plane, plane_width): (&[f32], usize),
        region: Rect,
        rows: &mut dyn idwt::SubBandRows,
    ) -> Result<()> {
        let width = self.rect.width() as usize;
        let expected_y = u32::try_from(self.rows)
            .ok()
            .and_then(|rows| self.rect.y.start().checked_add(rows));
        if row.samples.len() != width || Some(row.y) != expected_y {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let largest = match row.integers {
            Some(integers) => idwt::largest_integer_magnitude(integers),
            // Its bound comes when every row is written (see `close`).
            None if self.float_rows == self.rows => {
                self.float_rows += 1;
                0
            }
            None => idwt::largest_magnitude(row.samples),
        };
        self.largest = self.largest.max(largest);
        if self.colour
            && self.wide.is_empty()
            && (idwt::past_f32(largest) || (keep_wide_samples() && row.integers.is_some()))
        {
            self.start_wide((plane, plane_width), region, rows)?;
        }
        if self.wide.capacity() > 0 {
            match row.integers {
                Some(integers) => self
                    .wide
                    .extend(integers.iter().map(|&sample| i64::from(sample))),
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "f32 samples of a row without integers are integers it holds"
                )]
                None => self
                    .wide
                    .extend(row.samples.iter().map(|&sample| sample as i64)),
            }
        }
        self.rows += 1;
        Ok(())
    }

    /// Reserve the integers of every row of `rect`, and take the rows
    /// written before this one back from the plane.
    fn start_wide(
        &mut self,
        (plane, plane_width): (&[f32], usize),
        region: Rect,
        rows: &mut dyn idwt::SubBandRows,
    ) -> Result<()> {
        let width = self.rect.width() as usize;
        let count = width
            .checked_mul(self.rect.height() as usize)
            .ok_or(ValidationError::ImageTooLarge)?;
        self.wide_charged =
            rows.reserve_wide_samples(&mut self.wide, count.max(1), &mut self.budget)?;
        for y in (self.rect.y.start()..).take(self.rows) {
            let start = (y - region.y.start()) as usize * plane_width
                + (self.rect.x.start() - region.x.start()) as usize;
            let earlier = plane
                .get(start..start + width)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "rows before the first wide one hold integers f32 holds"
            )]
            self.wide
                .extend(earlier.iter().map(|&sample| sample as i64));
        }
        Ok(())
    }

    /// Put a sidecar not already charged by its row reader in the structural
    /// baseline before it moves into the tile's deferred colour transform.
    fn charge_wide(&mut self, records: &mut TileRecords<'_>) -> Result<()> {
        if self.wide_charged || self.wide.capacity() == 0 {
            return Ok(());
        }
        let bytes = self
            .wide
            .capacity()
            .checked_mul(size_of::<i64>())
            .ok_or(ValidationError::ImageTooLarge)?;
        let mut budget = DecodeAllocationBudget::for_storage(records)?;
        budget.include_bytes(bytes)?;
        records.structural_workspace_bytes = records
            .structural_workspace_bytes
            .checked_add(bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        self.wide_charged = true;
        Ok(())
    }
}

/// Whether `tile` takes the `f32` reversible transforms though its header
/// doesn't prove them exact, so that its decoded coefficients are checked
/// before each component's transform.
pub(crate) fn tile_needs_data_check(tile: &TileToDecode<'_>) -> bool {
    reversible_range::tile_reversible_route(tile) == reversible_range::ReversibleRoute::DataChecked
}

/// A tile whose inverse RCT runs in integers.
#[derive(Debug)]
pub(crate) struct ExactRctTile {
    pub(crate) tile: u32,
    /// For each of the first three components, its samples over the tile's
    /// MCT rectangle (see `store::mct_tile_rect`) when `f32` can't hold
    /// them, else nothing: its plane holds them.
    wide: [Vec<i64>; 3],
}

impl ExactRctTile {
    /// Row `range` of each component's wide samples, where it has them.
    pub(crate) fn wide_rows(&self, range: &Range<usize>) -> Result<[Option<&[i64]>; 3]> {
        let mut rows = [None; 3];
        for (row, wide) in rows.iter_mut().zip(&self.wide) {
            if !wide.is_empty() {
                *row = Some(
                    wide.get(range.clone())
                        .ok_or(DecodingError::CodeBlockDecodeFailure)?,
                );
            }
        }
        Ok(rows)
    }
}

/// The sample bounds of a tile's first three components as their
/// transforms finish, and their samples `f32` can't hold, for the colour
/// transform after them.
#[derive(Default)]
pub(super) struct TileSampleBounds {
    bounds: [Option<u64>; 3],
    /// Which bounds are a streamed reconstruction's rather than the
    /// samples' own largest magnitudes, which the planes then hold.
    estimated: [bool; 3],
    wide: [Vec<i64>; 3],
}

impl TileSampleBounds {
    /// Record what a checked component's streamed IDWT wrote, whose samples
    /// must cover the tile's MCT rectangle when it keeps them as integers.
    pub(super) fn record_streamed(
        &mut self,
        samples: StreamedSamples,
        tile: &TileToDecode<'_>,
        main_header: &MainHeader<'_>,
        workspace: &TileWorkspace,
        records: &mut TileRecords<'_>,
    ) -> Result<()> {
        let mut samples = samples;
        samples.charge_wide(records)?;
        let Some(bound) = self.bounds.get_mut(samples.component) else {
            return Ok(());
        };
        *bound = Some(samples.largest);
        self.estimated[samples.component] = samples.estimated;
        if samples.wide.capacity() > 0 {
            let (plane_rect, _) = plane_rect_and_stride(main_header, workspace);
            if mct_tile_rect(tile, main_header, plane_rect)? != samples.rect
                || samples.wide.len() != samples.rect.width() as usize * samples.rows
                || samples.rows != samples.rect.height() as usize
            {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            self.wide[samples.component] = samples.wide;
        }
        Ok(())
    }

    /// Records that `tile` transforms its colour in integers when its
    /// sample bounds don't show the `f32` transform exact.
    pub(super) fn finish(
        mut self,
        tile: &TileToDecode<'_>,
        main_header: &MainHeader<'_>,
        workspace: &mut TileWorkspace,
        records: &mut TileRecords<'_>,
    ) -> Result<()> {
        if !tile_applies_rct(tile) {
            return Ok(());
        }
        let kept_wide = keep_wide_samples() && self.wide.iter().any(|wide| !wide.is_empty());
        if !kept_wide && !bounds_fit_rct(&self.bounds) && self.estimated.contains(&true) {
            self.tighten(tile, main_header, workspace)?;
        }
        let fits = bounds_fit_rct(&self.bounds) && !kept_wide;
        if !fits {
            #[cfg(test)]
            {
                workspace.debug_counters.integer_rct_tiles += 1;
            }
            let old_capacity = workspace.exact_rct_tiles.capacity();
            let mut budget = DecodeAllocationBudget::for_storage(records)?;
            budget.reserve_additional(&mut workspace.exact_rct_tiles, 1)?;
            let added = workspace
                .exact_rct_tiles
                .capacity()
                .checked_sub(old_capacity)
                .and_then(|count| count.checked_mul(size_of::<ExactRctTile>()))
                .ok_or(ValidationError::ImageTooLarge)?;
            records.structural_workspace_bytes = records
                .structural_workspace_bytes
                .checked_add(added)
                .ok_or(ValidationError::ImageTooLarge)?;
            workspace.exact_rct_tiles.push(ExactRctTile {
                tile: tile.index,
                wide: self.wide,
            });
            super::record_workspace(workspace, records, 0)?;
        }
        Ok(())
    }

    /// Replace the bounds a streamed reconstruction gave by the largest
    /// magnitudes of the samples in the planes, over the tile's MCT
    /// rectangle, which they hold exactly.
    fn tighten(
        &mut self,
        tile: &TileToDecode<'_>,
        main_header: &MainHeader<'_>,
        workspace: &TileWorkspace,
    ) -> Result<()> {
        let (plane_rect, stride) = plane_rect_and_stride(main_header, workspace);
        let rect = mct_tile_rect(tile, main_header, plane_rect)?;
        let width = rect.width() as usize;
        for (component, bound) in self.bounds.iter_mut().enumerate() {
            if !self.estimated[component] {
                continue;
            }
            let plane = &workspace
                .component_planes
                .get(component)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?
                .samples_f32;
            let mut largest = 0;
            for y in rect.y.start()..rect.y.end() {
                let start = (y - plane_rect.y.start()) as usize * stride
                    + (rect.x.start() - plane_rect.x.start()) as usize;
                let row = plane
                    .get(start..start + width)
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                largest = largest.max(largest_magnitude(row));
            }
            *bound = Some(largest);
            self.estimated[component] = false;
        }
        Ok(())
    }
}

/// The IDWT of component `component_index` of a tile that needs the data
/// check: in `f32` when the bound from its decoded coefficients shows that
/// exact, else in integers. Records the component's sample bound.
#[expect(
    clippy::too_many_arguments,
    reason = "the checked IDWT takes idwt::apply's inputs and the tile's bounds"
)]
pub(super) fn apply_idwt(
    tile: &TileToDecode<'_>,
    component_index: usize,
    main_header: &MainHeader<'_>,
    workspace: &mut TileWorkspace,
    records: &mut TileRecords<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    parallel: bool,
    bounds: &mut TileSampleBounds,
) -> Result<()> {
    let info = &tile.components[component_index];
    let transform = info.transformation();
    let colour_transform_follows = tile_applies_rct(tile) && component_index < 3;
    // A colour transform after the IDWT needs a tighter bound: the bands are
    // scanned until the samples' bound shows its sums exact too, if they do.
    let fits = |bound: u64| !colour_transform_follows || rct_fits([bound; 3]);
    let data_bound = if reversible_range::is_reversible(info) {
        data_sample_bound(records, component_index, info, main_header, fits)?
    } else {
        Some(0)
    };
    let bound = if let Some(bound) = data_bound {
        idwt::apply(
            records,
            workspace,
            component_index,
            main_header,
            transform,
            ht_decoder,
            parallel,
            false,
            crate::j2c::mct::SampleShift::Copy,
        )?;
        // A bound too loose for the colour transform is replaced by the
        // samples' own largest magnitude: they are exact integers, and real
        // samples sit far below any bound that follows the coefficients.
        if fits(bound) {
            bound
        } else {
            largest_output_sample(workspace).unwrap_or(bound)
        }
    } else {
        let (largest, wide) = exact_idwt(
            tile,
            records,
            workspace,
            component_index,
            main_header,
            colour_transform_follows,
        )?;
        if let Some(slot) = bounds.wide.get_mut(component_index) {
            *slot = wide;
        }
        largest
    };
    if let Some(slot) = bounds.bounds.get_mut(component_index) {
        *slot = Some(bound);
    }
    Ok(())
}

/// The bound on component `component_index`'s reconstructed samples from its
/// decoded coefficients, or `None` when it doesn't show the `f32` IDWT
/// exact. Bands are scanned from the coarsest level up until the bound is
/// `tight_enough`, and the header bounds stand in for the levels not scanned
/// yet: the coarse levels alone often prove the transform, and they hold
/// few coefficients.
fn data_sample_bound(
    records: &TileRecords<'_>,
    component_index: usize,
    info: &ComponentParameters,
    main_header: &MainHeader<'_>,
    tight_enough: impl Fn(u64) -> bool,
) -> Result<Option<u64>> {
    let composition = &records.tile_components[component_index];
    let decompositions = &records.decomposition_levels[composition.decomposition_levels.clone()];
    let levels = decompositions
        .len()
        .saturating_sub(usize::from(main_header.omitted_resolutions));
    let levels_u8 = u8::try_from(levels).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
    let low = band_max(records, composition.ll_sub_band)?;
    let mut scanned = Vec::new();
    try_reserve_decode_elements(&mut scanned, levels)?;
    loop {
        let bound = sample_bound(low, levels_u8, |resolution| {
            match scanned.get(usize::from(resolution) - 1) {
                Some(&bands) => Ok(Some(bands)),
                None => header_band_bounds(info, resolution),
            }
        })?;
        if bound.is_some_and(&tight_enough) || scanned.len() == levels {
            return Ok(bound);
        }
        let mut bands = [0_u64; 3];
        for &index in &decompositions[scanned.len()].sub_bands {
            let slot = match records.sub_bands[index].kind {
                SubBandKind::HL => 0,
                SubBandKind::LH => 1,
                SubBandKind::HH => 2,
                SubBandKind::LL => continue,
            };
            bands[slot] = band_max(records, index)?;
        }
        scanned.push(bands);
    }
}

/// The largest coefficient magnitude of sub-band `index`. The coefficients
/// are integers of at most 24 bits (see
/// `ComponentParameters::needs_integer_decoding`).
fn band_max(records: &TileRecords<'_>, index: usize) -> Result<u64> {
    let range = records.sub_bands[index].coefficients.clone();
    records
        .coefficients_f32
        .get(range)
        .map(largest_magnitude)
        .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}

/// The largest magnitude of the `f32` IDWT output's samples, which are
/// integers of at most 2^24 (see [`data_sample_bound`]), or `None` when a
/// region decode left the last level in the component's plane.
fn largest_output_sample(workspace: &TileWorkspace) -> Option<u64> {
    let output = &workspace.reconstructed;
    (output.placement == idwt::IdwtPlacement::Coefficients)
        .then(|| largest_magnitude(&output.samples_f32))
}

/// The IDWT of component `component_index` in integers. Returns the largest
/// sample magnitude, and when a colour transform follows and `f32` can't
/// hold every sample, the samples over the tile's MCT rectangle. The `f32`
/// output the store reads holds every sample rounded once.
fn exact_idwt(
    tile: &TileToDecode<'_>,
    records: &mut TileRecords<'_>,
    workspace: &mut TileWorkspace,
    component_index: usize,
    main_header: &MainHeader<'_>,
    colour_transform_follows: bool,
) -> Result<(u64, Vec<i64>)> {
    #[cfg(test)]
    {
        workspace.debug_counters.integer_idwt_components += 1;
    }
    // The coefficient layout may hold every component, or only this one;
    // all of them are integers below 2^24 and convert exactly.
    build::charge_data_checked_integer_idwt(records)?;
    build::convert_coefficients_to_integers(records)?;
    records.decodes_integers = true;
    let transformed = idwt::apply(
        records,
        workspace,
        component_index,
        main_header,
        Transformation::Reversible53,
        &mut None,
        false,
        false,
        crate::j2c::mct::SampleShift::Copy,
    );
    records.decodes_integers = false;
    transformed?;

    let output = &mut workspace.reconstructed;
    let samples = core::mem::take(&mut output.samples_i64);
    let largest = samples
        .iter()
        .map(|sample| sample.unsigned_abs())
        .max()
        .unwrap_or(0);
    output.samples_f32.clear();
    try_reserve_decode_elements(&mut output.samples_f32, samples.len())?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "samples past 2^24 round once; the wide samples keep them for the colour transform"
    )]
    output
        .samples_f32
        .extend(samples.iter().map(|&sample| sample as f32));
    let wide =
        if colour_transform_follows && (largest > F32_EXACT_INTEGER_LIMIT || keep_wide_samples()) {
            wide_samples(tile, main_header, workspace, records, &samples)?
        } else {
            Vec::new()
        };
    output_samples_returned(workspace, samples);
    Ok((largest, wide))
}

/// Hand the integer IDWT output's buffer back for the next exact component.
fn output_samples_returned(workspace: &mut TileWorkspace, mut samples: Vec<i64>) {
    samples.clear();
    workspace.reconstructed.samples_i64 = samples;
}

/// The samples of the IDWT output `samples`, which covers
/// `workspace.reconstructed.area`, over the tile's MCT rectangle, row by row.
fn wide_samples(
    tile: &TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    workspace: &TileWorkspace,
    records: &mut TileRecords<'_>,
    samples: &[i64],
) -> Result<Vec<i64>> {
    let (plane_rect, _) = plane_rect_and_stride(main_header, workspace);
    let rect = mct_tile_rect(tile, main_header, plane_rect)?;
    let source = workspace.reconstructed.area;
    if rect.intersect(source) != rect {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let width = rect.width() as usize;
    let count = width
        .checked_mul(rect.height() as usize)
        .ok_or(ValidationError::ImageTooLarge)?;
    let mut wide = Vec::new();
    reserve_wide_samples(records, &mut wide, count)?;
    let source_width = source.width() as usize;
    for y in rect.y.start()..rect.y.end() {
        let start = (y - source.y.start()) as usize * source_width
            + (rect.x.start() - source.x.start()) as usize;
        wide.extend_from_slice(
            samples
                .get(start..start + width)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?,
        );
    }
    Ok(wide)
}

/// Exact-RCT owners kept in the decoder context while the tile store waits
/// to apply the colour transform. They are IDWT scratch for worker and reuse
/// accounting purposes.
pub(crate) fn retained_capacity_bytes(
    tiles: &Vec<ExactRctTile>,
    checked: Option<&StreamedSamples>,
) -> Result<usize> {
    let mut bytes = tiles
        .capacity()
        .checked_mul(size_of::<ExactRctTile>())
        .ok_or(ValidationError::ImageTooLarge)?;
    for wide in tiles.iter().flat_map(|tile| &tile.wide) {
        bytes = bytes
            .checked_add(
                wide.capacity()
                    .checked_mul(size_of::<i64>())
                    .ok_or(ValidationError::ImageTooLarge)?,
            )
            .ok_or(ValidationError::ImageTooLarge)?;
    }
    if let Some(samples) = checked {
        bytes = bytes
            .checked_add(
                samples
                    .wide
                    .capacity()
                    .checked_mul(size_of::<i64>())
                    .ok_or(ValidationError::ImageTooLarge)?,
            )
            .ok_or(ValidationError::ImageTooLarge)?;
    }
    Ok(bytes)
}

#[cfg(test)]
mod allocation_tests {
    use super::*;
    use crate::error::{DecodeError, ValidationError};
    use crate::DEFAULT_MAX_DECODE_BYTES;

    #[test]
    fn exact_sample_sidecars_share_the_live_decode_budget() {
        let mut records = TileRecords {
            structural_workspace_bytes: DEFAULT_MAX_DECODE_BYTES - 1,
            ..TileRecords::default()
        };
        let mut wide = Vec::new();
        let error = reserve_wide_samples(&mut records, &mut wide, 1)
            .expect_err("one i64 cannot fit in the last byte");
        assert!(matches!(
            error,
            DecodeError::Validation(ValidationError::ImageTooLarge)
        ));
        assert_eq!(wide.capacity(), 0);

        records.structural_workspace_bytes = 17;
        reserve_wide_samples(&mut records, &mut wide, 3).expect("small sidecar");
        assert_eq!(
            records.structural_workspace_bytes,
            17 + wide.capacity() * size_of::<i64>()
        );
    }

    #[test]
    fn exact_colour_sidecars_count_as_retained_idwt_scratch() {
        let tiles = Vec::from([ExactRctTile {
            tile: 0,
            wide: [Vec::from([1, 2, 3]), Vec::new(), Vec::from([4])],
        }]);
        let records = TileRecords::default();
        let budget = DecodeAllocationBudget::for_storage(&records).expect("empty live baseline");
        let mut checked = StreamedSamples::new(0, true, Rect::with_size(0, 0, 2, 1), budget);
        checked.wide = Vec::from([5, 6]);
        let expected = retained_capacity_bytes(&tiles, Some(&checked)).expect("capacity bytes");

        let mut context = TileWorkspace {
            exact_rct_tiles: tiles,
            checked_line_samples: Some(checked),
            ..TileWorkspace::default()
        };
        assert_eq!(context.idwt_capacity_bytes().unwrap(), expected);
        context.release_tile_scratch_allocations();
        assert_eq!(context.idwt_capacity_bytes().unwrap(), 0);
    }
}
