// SPDX-License-Identifier: MIT OR Apache-2.0

//! Metal decodes of multi-tile codestreams, a rectangle of tiles at a time:
//! full, region and reduced-resolution requests, RGBA8 output of RGB images,
//! and `decode_into_metal`.
//!
//! The single-tile builders in `direct_paths` reject multi-tile images, which
//! otherwise decode tile by tile through the native decoder's hooks: each
//! sub-band is its own Metal command buffer, committed and waited on before
//! the next, so a 2048x2048 image of 256x256 tiles takes thousands of round
//! trips. This route plans many tiles at once with the referenced classic or
//! HTJ2K planner, merges their code blocks into one Tier-1 dispatch per
//! component, and decodes them in one command buffer.
//!
//! A command buffer holds every buffer it uses until it completes, so the
//! tiles are split into groups whose working set fits one Metal allocation's
//! cap (512 MiB) and what a runtime's buffer pool keeps for reuse (an eighth
//! of the device's recommended working set, from 256 MiB to 1 GiB). An
//! image that fits decodes as one group straight into its surface, and its
//! plan is kept for later calls. A larger one is planned, decoded and copied
//! into the output a group at a time, each group waiting for the last so
//! that its scratch buffers come back from the pool; a single tile that
//! doesn't fit is an error, as an oversized allocation is for a single-tile
//! image. An output larger than one allocation is kept in bands of rows,
//! each in its own buffer.
//!
//! A region request plans only the tiles it covers, each group pruned to
//! what its stores read, and a reduced one plans the tiles of the reduced
//! image. RGBA8 output decodes RGB8 groups and makes them opaque as they are
//! copied, and a destination receives every group's copy in place of a new
//! output.
//!
//! A group whose code blocks the Metal kernels reject decodes alone through
//! the native decoder's hooks, and the other groups keep this route: the
//! hooks hold the components of what they decode on the host, so a whole
//! large image would pass the native decoder's working-memory limit. A
//! destination takes only the direct route, so its decode returns
//! `MetalDirectFallback` instead.

mod batch;
mod groups;
mod output;
mod plan;

use std::sync::Arc;

use objc2_metal::MTLDevice as _;

use j2k_core::PixelFormat;
use j2k_metal_support::MetalImageDestination;
use j2k_native::{DecoderContext as NativeDecoderContext, Image as NativeImage};

pub(crate) use self::batch::{
    add_dispatches, decode_tiled_batch_image, BatchTiledImage, BatchTiledTarget,
};
use self::groups::{TileGrid, TileGroup, TileRect};
#[cfg(test)]
pub(crate) use self::output::set_output_band_bytes_for_test;
use self::output::TiledOutput;
use self::plan::{build_prepared_tiled_color_plan, build_prepared_tiled_gray_plan, TiledPlanScope};
use super::direct_paths::{is_direct_runtime_fallback_error, referenced_payload_copy_is_bounded};
use super::J2kDecoder;
use crate::engine::{PreparedDirectColorPlan, PreparedDirectGrayscalePlan};
use crate::error::{adapter_backend_error, native_decode_error};
use crate::{Error, MetalBackendSession, Surface};

/// Device bytes per sample and component that a group's Tier-1 coefficients
/// (4) and inverse-transform levels (at most 6, as each level is a quarter
/// of the next) take, besides its coded input.
const COMPUTE_BYTES_PER_SAMPLE: usize = 10;
/// The full-size float plane each colour component's tile stores assemble
/// before the colour transform and pack.
const COLOR_PLANE_BYTES_PER_SAMPLE: usize = 4;
/// The padded 66 x 66 coefficient and state block each classic code block
/// decodes in: about 5.3 bytes per sample of a 64 x 64 block, and more for
/// the smaller blocks of coarse sub-bands.
const CLASSIC_SCRATCH_BYTES_PER_SAMPLE: usize = 8;

/// A prepared multi-tile plan and the device it was prepared on.
struct TiledPlan<P> {
    device_registry_id: u64,
    plan: Arc<P>,
}

/// The whole-image multi-tile plans a decoder keeps between calls. They are
/// kept apart from the single-tile plans because only the full-image surface
/// executors used here assemble one output from several tile stores.
#[derive(Default)]
pub(crate) struct TiledPlans {
    gray: Option<TiledPlan<PreparedDirectGrayscalePlan>>,
    color: Option<TiledPlan<PreparedDirectColorPlan>>,
}

#[cfg(test)]
impl TiledPlans {
    pub(crate) fn gray_plan_for_test(&self) -> Option<Arc<PreparedDirectGrayscalePlan>> {
        self.gray.as_ref().map(|cached| cached.plan.clone())
    }
}

impl<P> TiledPlan<P> {
    fn for_device(slot: Option<&Self>, device_registry_id: u64) -> Option<Arc<P>> {
        slot.filter(|cached| cached.device_registry_id == device_registry_id)
            .map(|cached| cached.plan.clone())
    }
}

#[cfg(test)]
std::thread_local! {
    static GROUP_BUDGET_FOR_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    static TILE_GROUPS_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PLANNED_GROUP_BYTES_FOR_TEST: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static HOOK_GROUPS_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static GROUP_ATTEMPTS_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REJECTED_GROUP_FOR_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Makes the `index`th tile group a decode of several groups runs on this
/// thread, counted from 0 since the last reset, fail as one whose code
/// blocks the Metal kernels reject does.
#[cfg(test)]
pub(crate) fn set_rejected_tile_group_for_test(index: Option<usize>) {
    REJECTED_GROUP_FOR_TEST.with(|cell| cell.set(index));
}

/// Tile groups decoded through the native decoder's hooks on this thread
/// since the last reset.
#[cfg(test)]
pub(crate) fn hook_tile_groups_for_test() -> usize {
    HOOK_GROUPS_FOR_TEST.with(std::cell::Cell::get)
}

/// Whether a test made the group about to run fail as a rejected one.
#[cfg(test)]
fn rejected_for_test() -> bool {
    let attempt = GROUP_ATTEMPTS_FOR_TEST.with(|count| {
        let attempt = count.get();
        count.set(attempt.saturating_add(1));
        attempt
    });
    REJECTED_GROUP_FOR_TEST.with(|cell| cell.get() == Some(attempt))
}

#[cfg(not(test))]
const fn rejected_for_test() -> bool {
    false
}

/// Overrides the device-byte budget of a tile group on this thread.
#[cfg(test)]
pub(crate) fn set_tile_group_budget_for_test(budget: Option<usize>) {
    GROUP_BUDGET_FOR_TEST.with(|cell| cell.set(budget));
}

#[cfg(test)]
pub(crate) fn reset_tile_groups_for_test() {
    TILE_GROUPS_FOR_TEST.with(|count| count.set(0));
    PLANNED_GROUP_BYTES_FOR_TEST.with(|bytes| bytes.set(0));
    HOOK_GROUPS_FOR_TEST.with(|count| count.set(0));
    GROUP_ATTEMPTS_FOR_TEST.with(|count| count.set(0));
}

/// The most device bytes a decoded group's plan was charged on this thread
/// since the last reset: what groups are split by, and an upper bound of
/// what their command buffers hold.
#[cfg(test)]
pub(crate) fn planned_group_bytes_for_test() -> usize {
    PLANNED_GROUP_BYTES_FOR_TEST.with(std::cell::Cell::get)
}

/// Tile groups decoded on this thread since the last reset.
#[cfg(test)]
pub(crate) fn tile_groups_for_test() -> usize {
    TILE_GROUPS_FOR_TEST.with(std::cell::Cell::get)
}

fn record_tile_group() {
    #[cfg(test)]
    TILE_GROUPS_FOR_TEST.with(|count| count.set(count.get().saturating_add(1)));
}

fn record_hook_group() {
    #[cfg(test)]
    HOOK_GROUPS_FOR_TEST.with(|count| count.set(count.get().saturating_add(1)));
}

/// Records the device bytes of a group's plan that fits its budget.
fn record_planned_group_bytes(bytes: usize) {
    #[cfg(test)]
    PLANNED_GROUP_BYTES_FOR_TEST.with(|planned| planned.set(planned.get().max(bytes)));
    #[cfg(not(test))]
    let _ = bytes;
}

/// Device bytes one group of tiles may hold until its command buffer
/// completes: no more than one Metal allocation may be (the 512 MiB a
/// decode's working memory is limited to), and no more than one of the
/// runtime's buffer pools keeps for reuse, so the next group takes its
/// scratch back from the pool. A batch's command buffers keep to it too.
pub(crate) fn tile_group_budget(device: &crate::metal_types::Device) -> usize {
    #[cfg(test)]
    if let Some(budget) = GROUP_BUDGET_FOR_TEST.with(std::cell::Cell::get) {
        return budget;
    }
    crate::buffer_pool::pool_retained_bytes_for_device(device)
        .min(device.maxBufferLength())
        .min(j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES)
}

/// The error for a tile that needs more device memory than a group may hold,
/// of the kind an oversized allocation returns for a single-tile image.
fn tile_over_budget(requested: usize, cap: usize) -> Error {
    crate::error::metal_kernel_support_error(
        "J2K Metal tiled decode: one tile needs more device memory than a tile group may hold",
        j2k_metal_support::MetalSupportError::BufferAllocationTooLarge { requested, cap },
    )
}

fn accounting_error(reason: &'static str) -> Error {
    Error::MetalStateInvariant {
        state: "J2K Metal tile group device accounting",
        reason,
    }
}

/// Bytes of a `rect`-sized surface in `fmt`.
fn surface_bytes((_, _, width, height): TileRect, fmt: PixelFormat) -> Result<usize, Error> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|samples| samples.checked_mul(fmt.bytes_per_pixel()))
        .ok_or_else(|| accounting_error("surface size overflows usize"))
}

/// A prepared plan of some tiles.
enum TiledGroupPlan {
    Gray(Arc<PreparedDirectGrayscalePlan>),
    Color(Arc<PreparedDirectColorPlan>),
}

impl TiledGroupPlan {
    /// Device bytes its execution holds, with a surface of `rect` in `fmt`.
    fn device_bytes(&self, rect: TileRect, fmt: PixelFormat) -> Result<usize, Error> {
        let plan = match self {
            Self::Gray(plan) => plan.execution_device_bytes(),
            Self::Color(plan) => plan.execution_device_bytes(),
        }
        .map_err(accounting_error)?;
        plan.checked_add(surface_bytes(rect, fmt)?)
            .ok_or_else(|| accounting_error("group bytes overflow usize"))
    }

    /// Decodes the plan into a new surface, or `None` when the Metal kernels
    /// reject its code blocks before any command is committed.
    fn execute(
        &self,
        fmt: PixelFormat,
        session: Option<&MetalBackendSession>,
    ) -> Result<Option<Surface>, Error> {
        let surface = match (self, session) {
            (Self::Gray(plan), Some(session)) => {
                crate::engine::execute_prepared_direct_grayscale_plan_sharing_tier1_with_device(
                    plan,
                    fmt,
                    session.device_handle(),
                )
            }
            (Self::Gray(plan), None) => {
                crate::engine::execute_prepared_direct_grayscale_plan_sharing_tier1(plan, fmt)
            }
            (Self::Color(plan), Some(session)) => {
                crate::engine::execute_prepared_direct_color_plan_with_device(
                    plan.clone(),
                    fmt,
                    session.device_handle(),
                )
            }
            (Self::Color(plan), None) => {
                crate::engine::execute_prepared_direct_color_plan(plan.clone(), fmt)
            }
        };
        match surface {
            Ok(surface) => {
                record_tile_group();
                Ok(Some(surface))
            }
            Err(error) if is_direct_runtime_fallback_error(&error) => Ok(None),
            Err(error) => Err(error),
        }
    }
}

/// What a tiled decode writes: `region` of the image at `reduction`
/// resolution levels, in `fmt`.
#[derive(Clone, Copy)]
pub(super) struct TiledRequest {
    pub(super) fmt: PixelFormat,
    pub(super) reduction: u8,
    /// The output rectangle on the reduced image, or `None` for all of it.
    pub(super) region: Option<j2k_core::Rect>,
}

impl TiledRequest {
    pub(super) const fn full(fmt: PixelFormat) -> Self {
        Self {
            fmt,
            reduction: 0,
            region: None,
        }
    }
}

/// The part of `tile` inside `region`, if any.
fn clip(tile: TileRect, region: TileRect) -> Option<TileRect> {
    let x0 = tile.0.max(region.0);
    let y0 = tile.1.max(region.1);
    let x1 = tile
        .0
        .saturating_add(tile.2)
        .min(region.0.saturating_add(region.2));
    let y1 = tile
        .1
        .saturating_add(tile.3)
        .min(region.1.saturating_add(region.3));
    (x0 < x1 && y0 < y1).then(|| (x0, y0, x1 - x0, y1 - y0))
}

/// An estimate of the device bytes per output pixel of a plan of tiles
/// with `components` (one, or three for colour) decoded into `fmt`, besides
/// their coded input.
pub(crate) fn working_bytes_per_pixel(components: usize, ht: bool, fmt: PixelFormat) -> usize {
    let classic_scratch = if ht {
        0
    } else {
        CLASSIC_SCRATCH_BYTES_PER_SAMPLE
    };
    let color_plane = if components > 1 {
        COLOR_PLANE_BYTES_PER_SAMPLE
    } else {
        0
    };
    components * (COMPUTE_BYTES_PER_SAMPLE + color_plane + classic_scratch) + fmt.bytes_per_pixel()
}

/// An estimate of the device bytes per output pixel of a group of `image`'s
/// tiles decoded into `fmt`, from `coded_bytes` of codestream.
fn group_bytes_per_pixel(
    image: &NativeImage<'_>,
    coded_bytes: usize,
    fmt: PixelFormat,
    color: bool,
) -> usize {
    let components = if color { 3 } else { 1 };
    let samples = (image.width() as usize)
        .saturating_mul(image.height() as usize)
        .saturating_mul(components)
        .max(1);
    // Coded bytes are charged at the image's average rate; each group's
    // plan is checked against the budget once it is built.
    working_bytes_per_pixel(components, image.uses_high_throughput_block_coding(), fmt)
        + components * coded_bytes.div_ceil(samples)
}

/// Plans the groups of one tiled decode.
struct GroupPlanner<'s, 'a> {
    image: &'s NativeImage<'a>,
    context: &'s mut NativeDecoderContext<'a>,
    bytes: &'a [u8],
    session: Option<&'s MetalBackendSession>,
    color: bool,
    /// Whether the plans store a region that doesn't cover whole tiles, and
    /// so drop the coefficients and transform rows outside it.
    prune: bool,
    /// The codestream copy every HTJ2K group's payload ranges point into.
    shared_input: Option<Arc<[u8]>>,
    /// Whether a group whose code blocks the Metal kernels reject decodes
    /// through the native decoder's hooks; not into a caller's destination,
    /// which takes only the direct route.
    hooks_fallback: bool,
}

impl GroupPlanner<'_, '_> {
    /// Decodes `rect` of the image in `fmt` through the native decoder's
    /// hooks, as the image would decode without this route, for a group
    /// whose code blocks the Metal kernels reject. Only the group's tiles
    /// decode, so the host holds its components and not the whole image's.
    fn decode_through_hooks(&mut self, rect: TileRect, fmt: PixelFormat) -> Result<Surface, Error> {
        let roi = j2k_core::Rect {
            x: rect.0,
            y: rect.1,
            w: rect.2,
            h: rect.3,
        };
        let (image, context) = (self.image, &mut *self.context);
        let surface = match self.session {
            Some(session) => crate::engine::with_runtime_for_session(session, |_| {
                crate::engine::decode_image_region_to_surface(image, context, fmt, roi)
            })?,
            None => crate::engine::decode_image_region_to_surface(image, context, fmt, roi)?,
        };
        record_hook_group();
        Ok(surface)
    }

    /// The prepared plan of `rect`, or `None` when the image can't take
    /// this route.
    fn plan(&mut self, rect: TileRect) -> Result<Option<TiledGroupPlan>, Error> {
        if self.shared_input.is_none() && self.image.uses_high_throughput_block_coding() {
            if !referenced_payload_copy_is_bounded(self.bytes.len()) {
                return Ok(None);
            }
            self.shared_input = Some(Arc::from(self.bytes));
        }
        let scope = TiledPlanScope::Tiles {
            rect,
            input: self.shared_input.as_ref(),
        };
        let (image, context, bytes, prune) =
            (self.image, &mut *self.context, self.bytes, self.prune);
        let mut build = || {
            Ok(if self.color {
                build_prepared_tiled_color_plan(image, context, bytes, scope, prune)?
                    .map(|plan| TiledGroupPlan::Color(Arc::new(plan)))
            } else {
                build_prepared_tiled_gray_plan(image, context, bytes, scope, prune)?
                    .map(|plan| TiledGroupPlan::Gray(Arc::new(plan)))
            })
        };
        match self.session {
            Some(session) => crate::engine::with_runtime_for_session(session, |_| build()),
            None => build(),
        }
    }
}

impl J2kDecoder<'_> {
    /// Whether the codestream has more than one tile.
    pub(super) fn is_multi_tile(&mut self) -> Result<bool, Error> {
        self.ensure_native_image()?;
        Ok(self
            .native_image
            .as_ref()
            .is_some_and(|image| image.tile_count() > 1))
    }

    /// Decodes `request` of a multi-tile image into a new surface, whole
    /// groups of tiles at a time.
    ///
    /// Returns `None` for a single-tile image, for a format the direct
    /// executors don't write, and for an image the referenced planners or the
    /// Metal kernels don't support, which then take the per-tile route.
    pub(super) fn decode_tiled_direct_to_surface(
        &mut self,
        request: TiledRequest,
        session: Option<&MetalBackendSession>,
    ) -> Result<Option<Surface>, Error> {
        Ok(match self.decode_tiled(request, None, session)? {
            TiledDecode::Surface(surface) => Some(surface),
            TiledDecode::Declined | TiledDecode::Written => None,
        })
    }

    /// Decodes a multi-tile image into the caller's `destination`, already
    /// validated for the image in its format. Returns whether it did; see
    /// [`Self::decode_tiled_direct_to_surface`] for when it doesn't.
    pub(super) fn decode_tiled_direct_into(
        &mut self,
        destination: &MetalImageDestination,
        session: Option<&MetalBackendSession>,
    ) -> Result<bool, Error> {
        let request = TiledRequest::full(destination.layout().pixel_format());
        Ok(matches!(
            self.decode_tiled(request, Some(destination), session)?,
            TiledDecode::Written
        ))
    }

    /// Decodes `request` into `destination`, or into a new surface.
    fn decode_tiled(
        &mut self,
        request: TiledRequest,
        destination: Option<&MetalImageDestination>,
        session: Option<&MetalBackendSession>,
    ) -> Result<TiledDecode, Error> {
        // RGBA output of an RGB image decodes as RGB, made opaque as it is
        // copied into the output.
        let (color, plan_fmt) = match request.fmt {
            PixelFormat::Gray8 | PixelFormat::Gray16 => (false, request.fmt),
            PixelFormat::Rgb8 | PixelFormat::Rgb16 => (true, request.fmt),
            PixelFormat::Rgba8 => (true, PixelFormat::Rgb8),
            _ => return Ok(TiledDecode::Declined),
        };
        if !self.is_multi_tile()? {
            return Ok(TiledDecode::Declined);
        }
        let reduced = match request.reduction {
            0 => None,
            levels => Some(
                NativeImage::new_with_reduction(
                    self.bytes,
                    &j2k_native::DecodeSettings::default(),
                    levels,
                )
                .map_err(native_decode_error)?,
            ),
        };
        let Some(image) = reduced.as_ref().or(self.native_image.as_ref()) else {
            return Err(Error::Decode(adapter_backend_error(
                "native image cache missing".to_string(),
            )));
        };
        let full = (0, 0, image.width(), image.height());
        let region = request
            .region
            .map_or(full, |rect| (rect.x, rect.y, rect.w, rect.h));
        let tiles = region_tiles(image, full, region)?;
        if tiles.is_empty() {
            return Ok(TiledDecode::Declined);
        }
        let device = target_device(session, destination)?;
        let budget = tile_group_budget(&device);
        let per_pixel = group_bytes_per_pixel(image, self.bytes.len(), plan_fmt, color);
        let grid = TileGrid::new(&tiles)?;
        let cost = |&(_, _, width, height): &TileRect| {
            (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(per_pixel)
        };
        let mut groups = grid.groups(cost, budget)?;
        let mut planner = GroupPlanner {
            image,
            context: &mut self.native_context,
            bytes: self.bytes,
            session,
            color,
            prune: region != full,
            shared_input: None,
            hooks_fallback: destination.is_none(),
        };
        let mut prepared = None;
        if let [whole] = groups.as_slice() {
            // The decoder keeps the plan of a whole full-resolution image.
            let cache = (region == full && reduced.is_none())
                .then_some((&mut self.tiled_plans, device.registryID()));
            let direct = destination.is_none() && plan_fmt == request.fmt;
            match decode_sole_group(&mut planner, cache, &grid, whole, budget, plan_fmt, direct)? {
                SoleGroup::Declined => return Ok(TiledDecode::Declined),
                SoleGroup::Decoded(surface) => return Ok(TiledDecode::Surface(surface)),
                SoleGroup::Prepared(plan) => prepared = Some(plan),
                SoleGroup::Split(halves) => {
                    self.tiled_plans = TiledPlans::default();
                    groups.clear();
                    groups.extend(halves);
                }
            }
        }
        let dimensions = (region.2, region.3);
        let output = match destination {
            Some(destination) => TiledOutput::destination(destination, dimensions, request.fmt),
            None => TiledOutput::allocate(&device, dimensions, request.fmt)?,
        };
        if !decode_tile_groups(
            &mut planner,
            &grid,
            groups,
            prepared,
            budget,
            plan_fmt,
            (region.0, region.1),
            &output,
        )? {
            return Ok(TiledDecode::Declined);
        }
        Ok(match output.finish()? {
            Some(surface) => TiledDecode::Surface(surface),
            None => TiledDecode::Written,
        })
    }
}

/// The outcome of a tiled decode.
enum TiledDecode {
    /// The image doesn't take this route.
    Declined,
    /// The new surface it decoded.
    Surface(Surface),
    /// It wrote the caller's destination.
    Written,
}

/// The tiles of `image` (whose rectangle is `full`) inside `region`, each
/// clipped to it, or none when `region` isn't inside the image.
fn region_tiles(
    image: &NativeImage<'_>,
    full: TileRect,
    region: TileRect,
) -> Result<Vec<TileRect>, Error> {
    if clip(region, full) != Some(region) {
        return Ok(Vec::new());
    }
    let mut tiles = crate::batch_allocation::try_vec(
        image.tile_count() as usize,
        "J2K Metal tiled decode tile rectangles",
    )?;
    tiles.extend(
        image
            .output_tile_rects()
            .map_err(native_decode_error)?
            .into_iter()
            .filter_map(|tile| clip(tile, region)),
    );
    Ok(tiles)
}

/// The device a tiled decode runs on, which a destination must belong to.
fn target_device(
    session: Option<&MetalBackendSession>,
    destination: Option<&MetalImageDestination>,
) -> Result<crate::metal_types::Device, Error> {
    let device = match session {
        Some(session) => session.device_handle().clone(),
        None => crate::engine::current_runtime()?.device().clone(),
    };
    if let Some(destination) = destination {
        destination.validate_device(&device).map_err(|source| {
            crate::error::metal_kernel_support_error(
                "J2K Metal decode destination validation failed",
                source,
            )
        })?;
    }
    Ok(device)
}

/// What becomes of an image whose tiles form one group.
enum SoleGroup {
    /// The image doesn't take this route.
    Declined,
    /// The group decoded straight into its surface.
    Decoded(Surface),
    /// The group's plan fits the budget, for a decode into another output.
    Prepared(TiledGroupPlan),
    /// The group's coded data took it over the budget; decode its halves.
    Split([TileGroup; 2]),
}

/// Plans the one group `whole`, from the decoder's `cache` of the whole
/// image's plan when there is one, and when `direct` decodes it straight
/// into its surface in `fmt` if it fits the budget.
fn decode_sole_group(
    planner: &mut GroupPlanner<'_, '_>,
    cache: Option<(&mut TiledPlans, u64)>,
    grid: &TileGrid<'_>,
    whole: &TileGroup,
    budget: usize,
    fmt: PixelFormat,
    direct: bool,
) -> Result<SoleGroup, Error> {
    let rect = grid.rect(whole);
    let plan = match cache {
        Some((plans, device_registry_id)) => {
            cached_whole_image_plan(plans, planner, device_registry_id)?
        }
        None => planner.plan(rect)?,
    };
    let Some(plan) = plan else {
        return Ok(SoleGroup::Declined);
    };
    let bytes = plan.device_bytes(rect, fmt)?;
    if bytes > budget {
        // The codestream carries more coded data than the estimate: decode
        // it in two groups instead, without keeping the plan.
        let (first, second) = whole
            .split()
            .ok_or_else(|| tile_over_budget(bytes, budget))?;
        return Ok(SoleGroup::Split([first, second]));
    }
    record_planned_group_bytes(bytes);
    if !direct {
        return Ok(SoleGroup::Prepared(plan));
    }
    Ok(match plan.execute(fmt, planner.session)? {
        Some(surface) => SoleGroup::Decoded(surface),
        None => SoleGroup::Declined,
    })
}

/// The decoder's whole-image plan, built and kept on first use.
fn cached_whole_image_plan(
    plans: &mut TiledPlans,
    planner: &mut GroupPlanner<'_, '_>,
    device_registry_id: u64,
) -> Result<Option<TiledGroupPlan>, Error> {
    if planner.color {
        if let Some(plan) = TiledPlan::for_device(plans.color.as_ref(), device_registry_id) {
            return Ok(Some(TiledGroupPlan::Color(plan)));
        }
    } else if let Some(plan) = TiledPlan::for_device(plans.gray.as_ref(), device_registry_id) {
        return Ok(Some(TiledGroupPlan::Gray(plan)));
    }
    let (image, context, bytes, color) = (
        planner.image,
        &mut *planner.context,
        planner.bytes,
        planner.color,
    );
    let mut build = || {
        Ok(if color {
            build_prepared_tiled_color_plan(image, context, bytes, TiledPlanScope::Image, false)?
                .map(|plan| TiledGroupPlan::Color(Arc::new(plan)))
        } else {
            build_prepared_tiled_gray_plan(image, context, bytes, TiledPlanScope::Image, false)?
                .map(|plan| TiledGroupPlan::Gray(Arc::new(plan)))
        })
    };
    let plan = match planner.session {
        Some(session) => crate::engine::with_runtime_for_session(session, |_| build())?,
        None => build()?,
    };
    match &plan {
        Some(TiledGroupPlan::Color(plan)) => {
            plans.color = Some(TiledPlan {
                device_registry_id,
                plan: plan.clone(),
            });
        }
        Some(TiledGroupPlan::Gray(plan)) => {
            plans.gray = Some(TiledPlan {
                device_registry_id,
                plan: plan.clone(),
            });
        }
        None => {}
    }
    Ok(plan)
}

/// Decodes `groups` one after another into `output`, which starts at
/// `origin` of the image. Each group is planned (the first may come
/// `prepared`), checked against `budget` (and split when its coded data
/// makes it larger), decoded in `fmt` into its own surface, through the
/// native decoder's hooks when the Metal kernels reject its code blocks and
/// the planner allows it, and copied into place before the next is planned.
/// Returns `false` when a group can't take this route.
#[expect(
    clippy::too_many_arguments,
    reason = "the groups, their planner and their output are one decode's state"
)]
fn decode_tile_groups(
    planner: &mut GroupPlanner<'_, '_>,
    grid: &TileGrid<'_>,
    mut groups: Vec<TileGroup>,
    mut prepared: Option<TiledGroupPlan>,
    budget: usize,
    fmt: PixelFormat,
    origin: (u32, u32),
    output: &TiledOutput<'_>,
) -> Result<bool, Error> {
    // A stack of the groups left, first on top. A split replaces one group
    // by two of its tiles, so there are never more groups than tiles, the
    // vector's capacity.
    groups.reverse();
    while let Some(group) = groups.pop() {
        let rect = grid.rect(&group);
        let plan = match prepared.take() {
            Some(plan) => plan,
            None => match planner.plan(rect)? {
                Some(plan) => plan,
                None => return Ok(false),
            },
        };
        let bytes = plan.device_bytes(rect, fmt)?;
        if bytes > budget {
            let (first, second) = group
                .split()
                .ok_or_else(|| tile_over_budget(bytes, budget))?;
            groups.extend([second, first]);
            continue;
        }
        record_planned_group_bytes(bytes);
        let executed = if rejected_for_test() {
            None
        } else {
            plan.execute(fmt, planner.session)?
        };
        drop(plan);
        let surface = match executed {
            Some(surface) => surface,
            None if planner.hooks_fallback => planner.decode_through_hooks(rect, fmt)?,
            None => return Ok(false),
        };
        let (Some(x), Some(y)) = (rect.0.checked_sub(origin.0), rect.1.checked_sub(origin.1))
        else {
            return Err(accounting_error("a group lies outside the decoded region"));
        };
        let placed = (x, y, rect.2, rect.3);
        output.write_group(planner.session, &surface, placed)?;
    }
    Ok(true)
}
