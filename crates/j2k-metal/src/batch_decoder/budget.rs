// SPDX-License-Identifier: MIT OR Apache-2.0

//! A command buffer retains every image's working set until completion. Split
//! over-budget groups into sequential runs. Split a single oversized tiled
//! image into tile groups.

use std::num::NonZeroUsize;
use std::sync::Arc;

use objc2::Message as _;

use super::resident::{GroupImage, ResidentGroupView};
use super::{
    BatchColor, BatchGroupInfo, Error, MetalBatchDecoder, MetalImageDestination, MetalImageLayout,
    PixelFormat,
};
use crate::engine::MetalRuntime;
use crate::engine::{
    DirectDestinationConsumerOrdering, PreparedDirectColorPlan, PreparedDirectGrayscalePlan,
    SubmittedDirectDestination,
};
use crate::MetalDecodeDispatchReport;

pub(super) enum BudgetedRun<P> {
    /// Consecutive images from position `start` whose plans fit the budget
    /// together, in one command buffer.
    Whole { start: usize, plans: Vec<Arc<P>> },
    /// Position of an over-budget image decoded in tile groups.
    Tiles(usize),
}

pub(super) enum BudgetedGroup {
    Gray(Vec<BudgetedRun<PreparedDirectGrayscalePlan>>),
    Color(Vec<BudgetedRun<PreparedDirectColorPlan>>),
}

pub(super) enum BudgetedImage<P> {
    /// Its plan, and the device bytes it holds with its output.
    Whole(Arc<P>, usize),
    Tiles,
}

pub(super) enum GroupBudget<P> {
    Fits(Vec<Arc<P>>),
    Runs(Vec<BudgetedRun<P>>),
}

pub(super) trait PlanDeviceBytes {
    fn execution_device_bytes(&self) -> Result<usize, &'static str>;
}

impl PlanDeviceBytes for PreparedDirectGrayscalePlan {
    fn execution_device_bytes(&self) -> Result<usize, &'static str> {
        Self::execution_device_bytes(self)
    }
}

impl PlanDeviceBytes for PreparedDirectColorPlan {
    fn execution_device_bytes(&self) -> Result<usize, &'static str> {
        Self::execution_device_bytes(self)
    }
}

fn accounting_error(reason: &'static str) -> Error {
    Error::MetalStateInvariant {
        state: "J2K Metal batch device accounting",
        reason,
    }
}

fn unsplittable_image_over_budget(requested: usize, cap: usize) -> Error {
    crate::error::metal_kernel_support_error(
        "J2K Metal batch: a single-tile image needs more device memory than its tiled group may hold",
        j2k_metal_support::MetalSupportError::BufferAllocationTooLarge { requested, cap },
    )
}

/// `None` for a group without a tiled image, which keeps one command buffer.
pub(super) fn tiled_group_budget(
    session: &crate::MetalBackendSession,
    group: ResidentGroupView<'_>,
) -> Option<usize> {
    group
        .images()
        .any(GroupImage::is_multi_tile)
        .then(|| crate::decoder::tile_group_budget(session.device_handle()))
}

/// A tiled image builds its whole-image `plan` only when its estimate fits
/// `budget`.
pub(super) fn budgeted_image<P: PlanDeviceBytes>(
    info: &BatchGroupInfo,
    image: GroupImage<'_>,
    fmt: PixelFormat,
    budget: usize,
    plan: impl FnOnce() -> Result<Arc<P>, Error>,
) -> Result<BudgetedImage<P>, Error> {
    let tiled = image.is_multi_tile();
    if tiled && whole_image_estimate(info, image, fmt) > budget {
        return Ok(BudgetedImage::Tiles);
    }
    let plan = plan()?;
    let bytes = whole_image_bytes(&*plan, image, fmt)?;
    if bytes > budget {
        return if tiled {
            Ok(BudgetedImage::Tiles)
        } else {
            Err(unsplittable_image_over_budget(bytes, budget))
        };
    }
    Ok(BudgetedImage::Whole(plan, bytes))
}

/// Bound the working set using the output and all coded bytes before building
/// a tiled image's full plan. Once built, use the plan's actual size.
fn whole_image_estimate(info: &BatchGroupInfo, image: GroupImage<'_>, fmt: PixelFormat) -> usize {
    let rect = image.output_rect();
    let components = if info.color == BatchColor::Gray {
        1
    } else {
        fmt.channels()
    };
    let per_pixel =
        crate::decoder::working_bytes_per_pixel(components, image.htj2k_plan().is_some(), fmt);
    (rect.w as usize)
        .saturating_mul(rect.h as usize)
        .saturating_mul(per_pixel)
        .saturating_add(image.bytes().len())
}

fn whole_image_bytes<P: PlanDeviceBytes>(
    plan: &P,
    image: GroupImage<'_>,
    fmt: PixelFormat,
) -> Result<usize, Error> {
    let rect = image.output_rect();
    let output = (rect.w as usize)
        .checked_mul(rect.h as usize)
        .and_then(|pixels| pixels.checked_mul(fmt.bytes_per_pixel()))
        .ok_or_else(|| accounting_error("image output size overflows usize"))?;
    plan.execution_device_bytes()
        .map_err(accounting_error)?
        .checked_add(output)
        .ok_or_else(|| accounting_error("image device bytes overflow usize"))
}

pub(super) fn group_budget<P>(
    images: Vec<BudgetedImage<P>>,
    budget: usize,
) -> Result<GroupBudget<P>, Error> {
    let total = images.iter().try_fold(0usize, |total, image| match image {
        BudgetedImage::Whole(_, bytes) => Some(total.saturating_add(*bytes)),
        BudgetedImage::Tiles => None,
    });
    if total.is_some_and(|total| total <= budget) {
        let mut plans = crate::batch_allocation::try_vec(images.len(), "J2K Metal group plans")?;
        plans.extend(images.into_iter().filter_map(|image| match image {
            BudgetedImage::Whole(plan, _) => Some(plan),
            BudgetedImage::Tiles => None,
        }));
        return Ok(GroupBudget::Fits(plans));
    }
    let mut runs = crate::batch_allocation::try_vec(images.len(), "J2K Metal group runs")?;
    let mut gathered: Option<(usize, Vec<Arc<P>>, usize)> = None;
    for (position, image) in images.into_iter().enumerate() {
        match image {
            BudgetedImage::Tiles => {
                if let Some((start, plans, _)) = gathered.take() {
                    runs.push(BudgetedRun::Whole { start, plans });
                }
                runs.push(BudgetedRun::Tiles(position));
            }
            BudgetedImage::Whole(plan, bytes) => match &mut gathered {
                Some((_, plans, run_bytes)) if run_bytes.saturating_add(bytes) <= budget => {
                    crate::batch_allocation::try_reserve_for_push(plans, "J2K Metal run plans")?;
                    plans.push(plan);
                    *run_bytes = run_bytes.saturating_add(bytes);
                }
                _ => {
                    if let Some((start, plans, _)) = gathered.take() {
                        runs.push(BudgetedRun::Whole { start, plans });
                    }
                    let mut plans = crate::batch_allocation::try_vec(1, "J2K Metal run plans")?;
                    plans.push(plan);
                    gathered = Some((position, plans, bytes));
                }
            },
        }
    }
    if let Some((start, plans, _)) = gathered {
        runs.push(BudgetedRun::Whole { start, plans });
    }
    Ok(GroupBudget::Runs(runs))
}

fn image_range(
    destination: &MetalImageDestination,
    start: usize,
    count: usize,
) -> Result<MetalImageDestination, Error> {
    let layout = destination.layout();
    let offset = layout
        .image_offset_bytes(start)
        .and_then(|offset| offset.checked_add(layout.byte_offset()))
        .ok_or_else(|| accounting_error("run offset overflows usize"))?;
    let part = MetalImageLayout::new_batch(
        offset,
        layout.dimensions(),
        layout.pitch_bytes(),
        layout.pixel_format(),
        count,
        layout.image_stride_bytes(),
    )
    .map_err(|source| {
        crate::error::metal_kernel_support_error("J2K Metal batch run layout", source)
    })?;
    // SAFETY: the group destination holds exclusive write access to its
    // whole layout until the group's submission completes. The part covers
    // only images of that layout and is written only by this run, which
    // completes before the next run starts and before the group's
    // submission is returned.
    let buffer = unsafe { destination.raw_buffer() }.retain();
    // SAFETY: as above; no other writer or reader overlaps the part while
    // the run holds it.
    unsafe { MetalImageDestination::from_exclusive_buffer(buffer, part) }.map_err(|source| {
        crate::error::metal_kernel_support_error("J2K Metal batch run destination", source)
    })
}

pub(super) struct BudgetedTarget<'d> {
    pub(super) fmt: PixelFormat,
    pub(super) destination: &'d MetalImageDestination,
    pub(super) consumer_ordering: DirectDestinationConsumerOrdering,
    pub(super) automatic_cpu_workers: Option<NonZeroUsize>,
}

impl MetalBatchDecoder {
    /// Waits for every run and returns an already complete submission that
    /// orders the group's consumers after it.
    pub(super) fn decode_budgeted_group(
        &self,
        group: ResidentGroupView<'_>,
        budgeted: &BudgetedGroup,
        target: BudgetedTarget<'_>,
    ) -> Result<SubmittedDirectDestination, Error> {
        let runtime = self.backend_session().runtime()?;
        let report = self.decode_budgeted_runs(group, budgeted, &target, &runtime);
        // A failed run leaves the runs before it decoded: clear them too.
        let report = crate::engine::fail_destination_closed(&runtime, target.destination, report)?;
        crate::engine::submit_completed_direct_destination(
            runtime,
            target.destination,
            report,
            target.consumer_ordering,
        )
    }

    fn decode_budgeted_runs(
        &self,
        group: ResidentGroupView<'_>,
        budgeted: &BudgetedGroup,
        target: &BudgetedTarget<'_>,
        runtime: &Arc<MetalRuntime>,
    ) -> Result<MetalDecodeDispatchReport, Error> {
        let mut report = MetalDecodeDispatchReport::new();
        match budgeted {
            BudgetedGroup::Gray(runs) => {
                for run in runs {
                    group.check_cancelled()?;
                    let dispatches = match run {
                        BudgetedRun::Whole { start, plans } => {
                            let part = image_range(target.destination, *start, plans.len())?;
                            crate::engine::submit_prepared_direct_grayscale_plan_batch_into_group(
                                runtime.clone(),
                                plans,
                                target.fmt,
                                &part,
                                Some(run_sources(group, *start, plans.len())?),
                                DirectDestinationConsumerOrdering::HostCompletionOnly,
                            )?
                            .wait()?
                        }
                        BudgetedRun::Tiles(position) => {
                            self.decode_tiled_image(group, *position, target)?
                        }
                    };
                    crate::decoder::add_dispatches(&mut report, dispatches);
                }
            }
            BudgetedGroup::Color(runs) => {
                for run in runs {
                    group.check_cancelled()?;
                    let dispatches = match run {
                        BudgetedRun::Whole { start, plans } => {
                            let part = image_range(target.destination, *start, plans.len())?;
                            crate::engine::submit_prepared_direct_color_plan_batch_into_group(
                                runtime.clone(),
                                plans,
                                target.fmt,
                                group.info.layout,
                                &part,
                                Some(run_sources(group, *start, plans.len())?),
                                DirectDestinationConsumerOrdering::HostCompletionOnly,
                                target.automatic_cpu_workers,
                            )?
                            .wait()?
                        }
                        BudgetedRun::Tiles(position) => {
                            self.decode_tiled_image(group, *position, target)?
                        }
                    };
                    crate::decoder::add_dispatches(&mut report, dispatches);
                }
            }
        }
        Ok(report)
    }

    fn decode_tiled_image(
        &self,
        group: ResidentGroupView<'_>,
        position: usize,
        target: &BudgetedTarget<'_>,
    ) -> Result<MetalDecodeDispatchReport, Error> {
        let (Some(image), Some(&source_index)) = (
            group.images().nth(position),
            group.source_indices.get(position),
        ) else {
            return Err(accounting_error("a run names an image outside its group"));
        };
        crate::decoder::decode_tiled_batch_image(
            self.backend_session(),
            &crate::decoder::BatchTiledImage {
                bytes: image.bytes(),
                settings: image.native_settings(),
                reduction: image.reduction_levels(),
                region: image.output_rect(),
                color: group.info.color != BatchColor::Gray,
            },
            &crate::decoder::BatchTiledTarget {
                destination: target.destination,
                index: position,
                fmt: target.fmt,
                layout: group.info.layout,
                source_index,
                automatic_cpu_workers: target.automatic_cpu_workers,
            },
        )
    }
}

fn run_sources(
    group: ResidentGroupView<'_>,
    start: usize,
    count: usize,
) -> Result<&[usize], Error> {
    start
        .checked_add(count)
        .and_then(|end| group.source_indices.get(start..end))
        .ok_or_else(|| accounting_error("a run names images outside its group"))
}
