// SPDX-License-Identifier: MIT OR Apache-2.0

//! A batch image decoded a group of tiles at a time.
//!
//! A batch group's command buffer holds every one of its images' working
//! sets until it completes, so a tiled image larger than the device budget
//! is decoded as the single-image route decodes it: its tiles are split
//! into groups that fit the budget, and each group is planned, decoded and
//! copied into the image's place in the batch output before the next is
//! planned. Each group decodes through the batch's own exact store, into
//! the batch layout and sample format, and its rows (or, for planar
//! output, each plane's rows) are copied into place.

use std::num::NonZeroUsize;
use std::sync::Arc;

use j2k::BatchLayout;
use j2k_core::{PixelFormat, Rect};
use j2k_metal_support::{MetalImageDestination, MetalImageLayout};
use j2k_native::{DecoderContext as NativeDecoderContext, Image as NativeImage};

use super::groups::{TileGrid, TileRect};
use super::{
    accounting_error, group_bytes_per_pixel, record_planned_group_bytes, record_tile_group,
    region_tiles, surface_bytes, tile_group_budget, tile_over_budget, GroupPlanner, TiledGroupPlan,
};
use crate::engine::{BufferRowsCopy, DirectDestinationConsumerOrdering, MetalRuntime};
use crate::error::native_decode_error;
use crate::metal_types::Buffer;
use crate::{Error, MetalBackendSession, MetalDecodeDispatchReport};

/// One batch image to decode a group of tiles at a time.
pub(crate) struct BatchTiledImage<'a> {
    pub(crate) bytes: &'a Arc<[u8]>,
    pub(crate) settings: j2k_native::DecodeSettings,
    /// Resolution levels the decode discards.
    pub(crate) reduction: u8,
    /// The output rectangle on the reduced image.
    pub(crate) region: Rect,
    /// Whether the image is RGB rather than grayscale.
    pub(crate) color: bool,
}

/// Where a [`BatchTiledImage`] goes: image `index` of the dense group
/// `destination`, in `layout` and `fmt`.
pub(crate) struct BatchTiledTarget<'d> {
    pub(crate) destination: &'d MetalImageDestination,
    pub(crate) index: usize,
    pub(crate) fmt: PixelFormat,
    pub(crate) layout: BatchLayout,
    /// The image's index in the caller's batch, which status errors name.
    pub(crate) source_index: usize,
    /// CPU workers a classic RGB8 group may decode its Tier-1 code blocks on.
    pub(crate) automatic_cpu_workers: Option<NonZeroUsize>,
}

/// The error for an image the tile-group route can't plan.
fn no_tiled_route() -> Error {
    Error::capability_rejected(j2k_core::CapabilityRejection::unsupported_operation(
        "J2K Metal batch: a tiled image larger than the device budget has no tile-group plan",
    ))
}

/// Decodes `image` into `target` a group of tiles at a time on `session`,
/// each group's plan within the device budget and each group complete
/// before the next is planned. Returns the groups' dispatches.
///
/// A tile that alone needs more than the budget fails with the
/// allocation-size error, as it does for a single image.
pub(crate) fn decode_tiled_batch_image(
    session: &MetalBackendSession,
    image: &BatchTiledImage<'_>,
    target: &BatchTiledTarget<'_>,
) -> Result<MetalDecodeDispatchReport, Error> {
    let bytes: &[u8] = image.bytes;
    let mut native = match image.reduction {
        0 => NativeImage::new(bytes, &image.settings),
        levels => NativeImage::new_with_reduction(bytes, &image.settings, levels),
    }
    .map_err(native_decode_error)?;
    let full = (0, 0, native.width(), native.height());
    let region = (
        image.region.x,
        image.region.y,
        image.region.w,
        image.region.h,
    );
    let mut context = NativeDecoderContext::default();
    let source = super::PlanSource::Separate(native.tile_operation(), &mut context);
    let tiles = region_tiles(&source, full, region)?;
    if tiles.is_empty() {
        return Err(accounting_error(
            "a batch image's output lies outside its tiles",
        ));
    }
    let budget = tile_group_budget(session.device_handle());
    let per_pixel = group_bytes_per_pixel(&source, bytes.len(), target.fmt, image.color);
    let grid = TileGrid::new(&tiles)?;
    let cost = |&(_, _, width, height): &TileRect| {
        (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(per_pixel)
    };
    let mut groups = grid.groups(cost, budget)?;
    let mut planner = GroupPlanner {
        image: source,
        bytes,
        session: Some(session),
        color: image.color,
        prune: region != full,
        shared_input: Some(image.bytes.clone()),
        // A batch group fills the batch's own output, so a group the Metal
        // kernels reject fails the batch group rather than taking the hooks.
        hooks_fallback: false,
    };
    let runtime = session.runtime()?;
    let mut report = MetalDecodeDispatchReport::new();
    // A stack of the groups left, first on top; a split replaces a group by
    // its halves, so there are never more groups than tiles.
    groups.reverse();
    while let Some(group) = groups.pop() {
        let rect = grid.rect(&group);
        let plan = planner.plan(rect)?.ok_or_else(no_tiled_route)?;
        let group_bytes = plan.device_bytes(rect, target.fmt)?;
        if group_bytes > budget {
            let (first, second) = group
                .split()
                .ok_or_else(|| tile_over_budget(group_bytes, budget))?;
            groups.extend([second, first]);
            continue;
        }
        record_planned_group_bytes(group_bytes);
        let (decoded, dispatches) = decode_group(&runtime, session, &plan, rect, target)?;
        record_tile_group();
        add_dispatches(&mut report, dispatches);
        drop(plan);
        let (Some(x), Some(y)) = (rect.0.checked_sub(region.0), rect.1.checked_sub(region.1))
        else {
            return Err(accounting_error("a group lies outside the decoded region"));
        };
        copy_into_place(&runtime, &decoded, (x, y, rect.2, rect.3), target)?;
    }
    Ok(report)
}

/// Decodes `plan` of the group `rect` into a new dense buffer of one image
/// in the target's layout and format, and waits for it.
fn decode_group(
    runtime: &Arc<MetalRuntime>,
    session: &MetalBackendSession,
    plan: &TiledGroupPlan,
    rect: TileRect,
    target: &BatchTiledTarget<'_>,
) -> Result<(Buffer, MetalDecodeDispatchReport), Error> {
    let row_bytes = (rect.2 as usize)
        .checked_mul(target.fmt.bytes_per_pixel())
        .ok_or_else(|| accounting_error("group row size overflows usize"))?;
    let image_bytes = surface_bytes(rect, target.fmt)?;
    let buffer = j2k_metal_support::checked_shared_buffer(session.device_handle(), image_bytes)
        .map_err(|source| {
            crate::error::metal_kernel_support_error(
                "J2K Metal batch tile group output allocation",
                source,
            )
        })?;
    let layout =
        MetalImageLayout::new_batch(0, (rect.2, rect.3), row_bytes, target.fmt, 1, image_bytes)
            .map_err(|source| {
                crate::error::metal_kernel_support_error(
                    "J2K Metal batch tile group layout",
                    source,
                )
            })?;
    // SAFETY: `buffer` is a new allocation that only this group's command
    // buffer writes, and it is read only after `wait` below returns.
    let destination =
        unsafe { MetalImageDestination::from_exclusive_buffer(buffer.clone(), layout) }.map_err(
            |source| {
                crate::error::metal_kernel_support_error(
                    "J2K Metal batch tile group destination",
                    source,
                )
            },
        )?;
    let sources = [target.source_index];
    let submission = match plan {
        TiledGroupPlan::Gray(plan) => {
            crate::engine::submit_prepared_direct_grayscale_plan_batch_into_group(
                runtime.clone(),
                std::slice::from_ref(plan),
                target.fmt,
                &destination,
                Some(&sources),
                DirectDestinationConsumerOrdering::HostCompletionOnly,
            )?
        }
        TiledGroupPlan::Color(plan) => {
            crate::engine::submit_prepared_direct_color_plan_batch_into_group(
                runtime.clone(),
                std::slice::from_ref(plan),
                target.fmt,
                target.layout,
                &destination,
                Some(&sources),
                DirectDestinationConsumerOrdering::HostCompletionOnly,
                target.automatic_cpu_workers,
            )?
        }
    };
    let dispatches = submission.wait()?;
    drop(destination);
    Ok((buffer, dispatches))
}

/// Copies a decoded group, a dense image of `placed`'s size, to `placed`
/// within the target image: its rows, or for planar colour output each
/// plane's rows.
fn copy_into_place(
    runtime: &MetalRuntime,
    decoded: &Buffer,
    placed: TileRect,
    target: &BatchTiledTarget<'_>,
) -> Result<(), Error> {
    let layout = target.destination.layout();
    let (width, height) = layout.dimensions();
    let (x, y, group_width, group_height) = placed;
    if x.checked_add(group_width).is_none_or(|end| end > width)
        || y.checked_add(group_height).is_none_or(|end| end > height)
    {
        return Err(accounting_error(
            "a group does not fit its rectangle of the output",
        ));
    }
    let image_offset = layout
        .image_offset_bytes(target.index)
        .and_then(|offset| offset.checked_add(layout.byte_offset()))
        .ok_or_else(|| accounting_error("the batch image offset overflows usize"))?;
    let pixel_bytes = target.fmt.bytes_per_pixel();
    let channels = target.fmt.channels();
    // Planar output keeps each channel in a plane of `width` samples a row.
    let planes = if target.layout == BatchLayout::Nchw && channels > 1 {
        channels
    } else {
        1
    };
    let element_bytes = pixel_bytes / planes;
    let (pitch, plane_bytes) = if planes > 1 {
        let pitch = (width as usize) * element_bytes;
        (pitch, pitch * height as usize)
    } else {
        (layout.pitch_bytes(), 0)
    };
    let row_bytes = (group_width as usize) * element_bytes;
    let group_plane_bytes = row_bytes * group_height as usize;
    let mut copies =
        crate::batch_allocation::try_vec(planes, "J2K Metal batch group plane copies")?;
    for plane in 0..planes {
        let dst_offset = (y as usize)
            .checked_mul(pitch)
            .and_then(|offset| offset.checked_add((x as usize) * element_bytes))
            .and_then(|offset| offset.checked_add(plane * plane_bytes))
            .and_then(|offset| offset.checked_add(image_offset))
            .ok_or_else(|| accounting_error("a group's output offset overflows usize"))?;
        copies.push(BufferRowsCopy {
            src_offset: plane * group_plane_bytes,
            src_pitch: row_bytes,
            dst_offset,
            dst_pitch: pitch,
            row_bytes,
            rows: group_height as usize,
        });
    }
    // SAFETY: the group destination is exclusively this decode's until its
    // submission completes, the copies write only rows of image
    // `target.index` within its layout, and `copy_buffer_rows` waits for
    // them before returning.
    let output = unsafe { target.destination.raw_buffer() };
    crate::engine::copy_buffer_rows(runtime, decoded, output, &copies)
}

/// Adds the counts of `more` to `report`.
pub(crate) fn add_dispatches(
    report: &mut MetalDecodeDispatchReport,
    more: MetalDecodeDispatchReport,
) {
    report.tier1 = report.tier1.saturating_add(more.tier1);
    report.ht_tier1 = report.ht_tier1.saturating_add(more.ht_tier1);
    report.ht_refinement = report.ht_refinement.saturating_add(more.ht_refinement);
    report.classic_tier1 = report.classic_tier1.saturating_add(more.classic_tier1);
    report.cpu_tier1_images = report
        .cpu_tier1_images
        .saturating_add(more.cpu_tier1_images);
    report.dequantization = report.dequantization.saturating_add(more.dequantization);
    report.idwt = report.idwt.saturating_add(more.idwt);
    report.mct = report.mct.saturating_add(more.mct);
    report.color_output = report.color_output.saturating_add(more.color_output);
    report.host_to_device = report.host_to_device.saturating_add(more.host_to_device);
}
