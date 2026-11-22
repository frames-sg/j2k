// SPDX-License-Identifier: MIT OR Apache-2.0

//! Full-image Metal decode of multi-tile codestreams, a rectangle of whole
//! tiles at a time.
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
//! into one output buffer a group at a time, each group waiting for the
//! last so that its scratch buffers come back from the pool; a single tile
//! that doesn't fit is an error, as an oversized allocation is for a
//! single-tile image.

mod groups;
mod plan;

use std::sync::Arc;

use objc2_metal::MTLDevice as _;

use j2k_core::PixelFormat;
use j2k_native::{DecoderContext as NativeDecoderContext, Image as NativeImage};

use self::groups::{TileGrid, TileGroup, TileRect};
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
}

/// Overrides the device-byte budget of a tile group on this thread.
#[cfg(test)]
pub(crate) fn set_tile_group_budget_for_test(budget: Option<usize>) {
    GROUP_BUDGET_FOR_TEST.with(|cell| cell.set(budget));
}

#[cfg(test)]
pub(crate) fn reset_tile_groups_for_test() {
    TILE_GROUPS_FOR_TEST.with(|count| count.set(0));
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

/// Device bytes one group of tiles may hold until its command buffer
/// completes: no more than one Metal allocation may be (the 512 MiB a
/// decode's working memory is limited to), and no more than one of the
/// runtime's buffer pools keeps for reuse, so the next group takes its
/// scratch back from the pool.
fn tile_group_budget(device: &crate::metal_types::Device) -> usize {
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
                crate::engine::execute_prepared_direct_grayscale_plan_with_device(
                    plan,
                    fmt,
                    session.device_handle(),
                )
            }
            (Self::Gray(plan), None) => {
                crate::engine::execute_prepared_direct_grayscale_plan(plan, fmt)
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

impl J2kDecoder<'_> {
    /// Whether the codestream has more than one tile.
    pub(super) fn is_multi_tile(&mut self) -> Result<bool, Error> {
        self.ensure_native_image()?;
        Ok(self
            .native_image
            .as_ref()
            .is_some_and(|image| image.tile_count() > 1))
    }

    /// Decodes a multi-tile image into a new surface, whole groups of tiles
    /// at a time.
    ///
    /// Returns `None` for a single-tile image, for a format the direct
    /// executors don't write, and for an image the referenced planners or the
    /// Metal kernels don't support, which then take the per-tile route.
    pub(super) fn decode_tiled_direct_to_surface(
        &mut self,
        fmt: PixelFormat,
        session: Option<&MetalBackendSession>,
    ) -> Result<Option<Surface>, Error> {
        // RGBA output of an RGB plan takes another route, as for one tile.
        let color = match fmt {
            PixelFormat::Gray8 | PixelFormat::Gray16 => false,
            PixelFormat::Rgb8 | PixelFormat::Rgb16 => true,
            _ => return Ok(None),
        };
        if !self.is_multi_tile()? {
            return Ok(None);
        }
        let device = match session {
            Some(session) => session.device_handle().clone(),
            None => crate::engine::current_runtime()?.device().clone(),
        };
        let budget = tile_group_budget(&device);
        let (tiles, per_pixel) = self.tile_rects_and_cost(fmt, color)?;
        let grid = TileGrid::new(&tiles)?;
        let cost = |&(_, _, width, height): &TileRect| {
            (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(per_pixel)
        };
        let mut groups = grid.groups(cost, budget)?;
        if let [whole] = groups.as_slice() {
            let whole = whole.clone();
            let Some(plan) = self.whole_image_plan(color, device.registryID(), session)? else {
                return Ok(None);
            };
            let bytes = plan.device_bytes(grid.rect(&whole), fmt)?;
            if bytes <= budget {
                return plan.execute(fmt, session);
            }
            // The codestream carries more coded data than the estimate:
            // decode it in two groups instead, without keeping the plan.
            self.tiled_plans = TiledPlans::default();
            let (first, second) = whole
                .split()
                .ok_or_else(|| tile_over_budget(bytes, budget))?;
            groups.clear();
            groups.extend([first, second]);
        }
        self.decode_tile_groups(fmt, color, session, &grid, groups, budget)
    }

    /// The image's tile rectangles, and an estimate of the device bytes per
    /// pixel of a group of them.
    fn tile_rects_and_cost(
        &mut self,
        fmt: PixelFormat,
        color: bool,
    ) -> Result<(Vec<TileRect>, usize), Error> {
        let Some(image) = self.native_image.as_ref() else {
            return Err(Error::Decode(adapter_backend_error(
                "native image cache missing".to_string(),
            )));
        };
        let tiles = image.output_tile_rects().map_err(native_decode_error)?;
        let components = if color { 3 } else { 1 };
        let samples = (image.width() as usize)
            .saturating_mul(image.height() as usize)
            .saturating_mul(components)
            .max(1);
        // Coded bytes are charged at the image's average rate; each group's
        // plan is checked against the budget once it is built.
        let classic_scratch = if image.uses_high_throughput_block_coding() {
            0
        } else {
            CLASSIC_SCRATCH_BYTES_PER_SAMPLE
        };
        let color_plane = if color {
            COLOR_PLANE_BYTES_PER_SAMPLE
        } else {
            0
        };
        let per_sample = COMPUTE_BYTES_PER_SAMPLE
            + color_plane
            + classic_scratch
            + self.bytes.len().div_ceil(samples);
        Ok((tiles, components * per_sample + fmt.bytes_per_pixel()))
    }

    /// The decoder's whole-image plan, built and kept on first use.
    fn whole_image_plan(
        &mut self,
        color: bool,
        device_registry_id: u64,
        session: Option<&MetalBackendSession>,
    ) -> Result<Option<TiledGroupPlan>, Error> {
        if color {
            if let Some(plan) =
                TiledPlan::for_device(self.tiled_plans.color.as_ref(), device_registry_id)
            {
                return Ok(Some(TiledGroupPlan::Color(plan)));
            }
            let plan = self.build_tiled_plan(session, |image, context, bytes| {
                build_prepared_tiled_color_plan(image, context, bytes, TiledPlanScope::Image)
            })?;
            self.tiled_plans.color = plan.clone().map(|plan| TiledPlan {
                device_registry_id,
                plan,
            });
            return Ok(plan.map(TiledGroupPlan::Color));
        }
        if let Some(plan) =
            TiledPlan::for_device(self.tiled_plans.gray.as_ref(), device_registry_id)
        {
            return Ok(Some(TiledGroupPlan::Gray(plan)));
        }
        let plan = self.build_tiled_plan(session, |image, context, bytes| {
            build_prepared_tiled_gray_plan(image, context, bytes, TiledPlanScope::Image)
        })?;
        self.tiled_plans.gray = plan.clone().map(|plan| TiledPlan {
            device_registry_id,
            plan,
        });
        Ok(plan.map(TiledGroupPlan::Gray))
    }

    /// Decodes `groups` one after another into one output buffer. Each group
    /// is planned, checked against `budget` (and split when its coded data
    /// makes it larger), decoded into its own surface, and copied into place
    /// before the next is planned.
    fn decode_tile_groups(
        &mut self,
        fmt: PixelFormat,
        color: bool,
        session: Option<&MetalBackendSession>,
        grid: &TileGrid<'_>,
        mut groups: Vec<TileGroup>,
        budget: usize,
    ) -> Result<Option<Surface>, Error> {
        let Some(image) = self.native_image.as_ref() else {
            return Err(Error::Decode(adapter_backend_error(
                "native image cache missing".to_string(),
            )));
        };
        let dimensions = (image.width(), image.height());
        let ht = image.uses_high_throughput_block_coding();
        let pitch_bytes = (dimensions.0 as usize)
            .checked_mul(fmt.bytes_per_pixel())
            .ok_or_else(|| accounting_error("output pitch overflows usize"))?;
        let output_bytes = surface_bytes((0, 0, dimensions.0, dimensions.1), fmt)?;
        let output = match session {
            Some(session) => crate::engine::with_runtime_for_session(session, |runtime| {
                runtime.new_output_buffer(output_bytes)
            })?,
            None => crate::engine::current_runtime()?.new_output_buffer(output_bytes)?,
        };
        // HTJ2K payload ranges point into one copy of the codestream that
        // every group's plan shares.
        let shared_input: Option<Arc<[u8]>> = if ht {
            if !referenced_payload_copy_is_bounded(self.bytes.len()) {
                return Ok(None);
            }
            Some(Arc::from(self.bytes))
        } else {
            None
        };
        // A stack of the groups left, first on top. A split replaces one
        // group by two of its tiles, so there are never more groups than
        // tiles, the vector's capacity.
        groups.reverse();
        while let Some(group) = groups.pop() {
            let rect = grid.rect(&group);
            let scope = TiledPlanScope::Tiles {
                rect,
                input: shared_input.as_ref(),
            };
            let plan = if color {
                self.build_tiled_plan(session, |image, context, bytes| {
                    build_prepared_tiled_color_plan(image, context, bytes, scope)
                })?
                .map(TiledGroupPlan::Color)
            } else {
                self.build_tiled_plan(session, |image, context, bytes| {
                    build_prepared_tiled_gray_plan(image, context, bytes, scope)
                })?
                .map(TiledGroupPlan::Gray)
            };
            let Some(plan) = plan else {
                return Ok(None);
            };
            let bytes = plan.device_bytes(rect, fmt)?;
            if bytes > budget {
                let (first, second) = group
                    .split()
                    .ok_or_else(|| tile_over_budget(bytes, budget))?;
                groups.extend([second, first]);
                continue;
            }
            let Some(surface) = plan.execute(fmt, session)? else {
                return Ok(None);
            };
            drop(plan);
            let offset_bytes = (rect.1 as usize)
                .checked_mul(pitch_bytes)
                .and_then(|row| row.checked_add((rect.0 as usize) * fmt.bytes_per_pixel()))
                .ok_or_else(|| accounting_error("group offset overflows usize"))?;
            let window = crate::engine::SurfaceWindow {
                buffer: &output,
                offset_bytes,
                pitch_bytes,
            };
            match session {
                Some(session) => crate::engine::with_runtime_for_session(session, |_| {
                    crate::engine::copy_surface_into_window(&surface, &window)
                })?,
                None => crate::engine::copy_surface_into_window(&surface, &window)?,
            }
        }
        Surface::from_metal_buffer(output, dimensions, fmt).map(Some)
    }
}

impl<'a> J2kDecoder<'a> {
    fn build_tiled_plan<P>(
        &mut self,
        session: Option<&MetalBackendSession>,
        build: impl FnOnce(
            &NativeImage<'a>,
            &mut NativeDecoderContext<'a>,
            &'a [u8],
        ) -> Result<Option<P>, Error>,
    ) -> Result<Option<Arc<P>>, Error> {
        let bytes = self.bytes;
        let (Some(image), native_context) = (self.native_image.as_ref(), &mut self.native_context)
        else {
            return Err(Error::Decode(adapter_backend_error(
                "native image cache missing".to_string(),
            )));
        };
        let plan = match session {
            Some(session) => crate::engine::with_runtime_for_session(session, |_| {
                build(image, native_context, bytes)
            })?,
            None => build(image, native_context, bytes)?,
        };
        Ok(plan.map(Arc::new))
    }
}
