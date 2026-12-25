// SPDX-License-Identifier: MIT OR Apache-2.0

use super::restart::McuPosition;
use super::{PreparedComponentPlan, PreparedDecodePlan};
use crate::backend::Rgb420Crop;
use crate::color::scaled_sampling::ScaledSampling;
use crate::info::{ColorSpace, DownscaleFactor, Rect};

#[derive(Clone, Copy)]
pub(crate) struct StripeRegionLayout {
    pub(crate) stripe_mcu_start: u32,
    pub(crate) stripe_mcus_per_row: u32,
    pub(crate) source_x0: u32,
    pub(crate) source_width: u32,
}

impl StripeRegionLayout {
    fn new(full_width: u32, mcu_width_px: u32, output_rect: Rect) -> Self {
        let source_x0 = (output_rect.x / mcu_width_px) * mcu_width_px;
        let source_x1 = output_rect
            .x
            .saturating_add(output_rect.w)
            .div_ceil(mcu_width_px)
            .saturating_mul(mcu_width_px)
            .min(full_width);
        let stripe_mcu_start = source_x0 / mcu_width_px;
        let stripe_mcu_end = source_x1.div_ceil(mcu_width_px);
        Self {
            stripe_mcu_start,
            stripe_mcus_per_row: stripe_mcu_end.saturating_sub(stripe_mcu_start),
            source_x0,
            source_width: source_x1.saturating_sub(source_x0),
        }
    }

    pub(super) const fn source_width_usize(self) -> usize {
        self.source_width as usize
    }
}

#[inline]
pub(super) fn scan_codes_at_least(scan_bytes: usize, coded_mcus: u64, bytes_per_mcu: u64) -> bool {
    let scan_bytes = u64::try_from(scan_bytes).unwrap_or(u64::MAX);
    scan_bytes >= coded_mcus.saturating_mul(bytes_per_mcu)
}

/// MCU columns outside the stripe are entropy-skipped.
#[derive(Clone, Copy)]
pub(super) struct McuColumns {
    pub(super) mcus_per_row: u32,
    pub(super) mcu_rows: u32,
    pub(super) stripe_mcu_start: u32,
    pub(super) stripe_mcus_per_row: u32,
}

impl McuColumns {
    /// `count` MCU columns from column `first` in a scan of
    /// `(mcus_per_row, mcu_rows)` MCUs.
    pub(super) const fn new((mcus_per_row, mcu_rows): (u32, u32), first: u32, count: u32) -> Self {
        Self {
            mcus_per_row,
            mcu_rows,
            stripe_mcu_start: first,
            stripe_mcus_per_row: count,
        }
    }

    pub(super) const fn whole_rows(grid: (u32, u32)) -> Self {
        Self::new(grid, 0, grid.0)
    }

    pub(super) const fn for_region(grid: (u32, u32), region: StripeRegionLayout) -> Self {
        Self::new(grid, region.stripe_mcu_start, region.stripe_mcus_per_row)
    }

    #[inline]
    pub(super) const fn contains(self, mcu_x: u32) -> bool {
        mcu_x >= self.stripe_mcu_start && mcu_x < self.stripe_mcu_start + self.stripe_mcus_per_row
    }

    #[inline]
    pub(super) const fn local(self, mcu_x: u32) -> u32 {
        mcu_x.saturating_sub(self.stripe_mcu_start)
    }

    #[inline]
    pub(super) const fn mcu_position(self, mcu_x: u32, mcu_y: u32) -> McuPosition {
        McuPosition {
            current: mcu_y * self.mcus_per_row + mcu_x,
            total: self.mcu_rows * self.mcus_per_row,
        }
    }

    /// Whether a scan of `scan_bytes` holds at least `bytes_per_mcu` for each
    /// MCU of the grid. The row kernels that decode an MCU at a time take the
    /// scans this holds for; sparser scans use the coefficient loop shared
    /// between blocks. Like the wide lookup, the estimate counts
    /// restart stuffing and any trailer, and changes only the strategy, never
    /// a decoded value.
    #[inline]
    pub(super) fn codes_at_least(self, scan_bytes: usize, bytes_per_mcu: u64) -> bool {
        let coded_mcus = u64::from(self.mcus_per_row) * u64::from(self.mcu_rows);
        scan_codes_at_least(scan_bytes, coded_mcus, bytes_per_mcu)
    }

    pub(super) const fn is_whole_row(self) -> bool {
        self.stripe_mcu_start == 0 && self.stripe_mcus_per_row == self.mcus_per_row
    }
}

#[derive(Clone, Copy)]
pub(super) struct CropWindow {
    pub(super) row_width: usize,
    pub(super) crop: Rgb420Crop,
}

impl CropWindow {
    pub(super) const fn new(region: StripeRegionLayout, roi: Rect) -> Self {
        Self {
            row_width: region.source_width_usize(),
            crop: Rgb420Crop::new((roi.x - region.source_x0) as usize, roi.w as usize),
        }
    }

    pub(super) const fn columns(self) -> core::ops::Range<usize> {
        self.crop.start..self.crop.start + self.crop.width
    }

    pub(super) const fn is_full_width(self) -> bool {
        self.crop.start == 0 && self.crop.width == self.row_width
    }

    pub(super) const fn chroma_width(self) -> usize {
        self.row_width.div_ceil(2)
    }
}

pub(crate) fn stripe_region_layout(
    plan: &PreparedDecodePlan,
    downscale: DownscaleFactor,
    output_rect: Rect,
) -> StripeRegionLayout {
    let (scaled_width, scaled_height) = scaled_dimensions(plan.dimensions, downscale);
    let expanded_rect = expanded_output_rect(output_rect, scaled_width, scaled_height);
    let mcu_width_px = downscale.output_block_size() * u32::from(plan.sampling.max_h);
    StripeRegionLayout::new(scaled_width, mcu_width_px, expanded_rect)
}

#[inline]
pub(super) fn last_mcu_row_for_rect(rect: Rect, mcu_height_px: u32, mcu_rows: u32) -> u32 {
    let last_y = rect.y.saturating_add(rect.h).saturating_sub(1);
    (last_y / mcu_height_px).min(mcu_rows.saturating_sub(1))
}

#[inline]
pub(super) fn first_mcu_row_for_rect(rect: Rect, mcu_height_px: u32) -> u32 {
    rect.y / mcu_height_px
}

#[inline]
pub(super) fn first_decode_mcu_row_for_rect(
    full_output_rect: bool,
    rect: Rect,
    mcu_height_px: u32,
) -> u32 {
    if full_output_rect {
        0
    } else {
        first_mcu_row_for_rect(rect, mcu_height_px).saturating_sub(1)
    }
}

#[inline]
pub(super) fn decode_mcu_row_end_for_rect(
    full_output_rect: bool,
    rect: Rect,
    mcu_height_px: u32,
    mcu_rows: u32,
) -> u32 {
    if full_output_rect {
        return mcu_rows;
    }
    let last_output_mcu_row = last_mcu_row_for_rect(rect, mcu_height_px, mcu_rows);
    if last_output_mcu_row + 1 < mcu_rows {
        last_output_mcu_row + 2
    } else {
        mcu_rows
    }
}

#[inline]
pub(super) fn fast420_first_decode_mcu_row(roi: Rect, mcu_height_px: u32) -> u32 {
    let first_row = first_mcu_row_for_rect(roi, mcu_height_px);
    if roi.y.is_multiple_of(mcu_height_px) {
        first_row.saturating_sub(1)
    } else {
        first_row
    }
}

/// `trailing_rows` is how many of an MCU row's last output rows are emitted
/// with the next MCU row. Stripe-at-a-time emission needs one.
#[inline]
pub(super) fn fast420_decode_mcu_row_end(
    roi: Rect,
    mcu_height_px: u32,
    mcu_rows: u32,
    trailing_rows: u32,
) -> u32 {
    let last_row = last_mcu_row_for_rect(roi, mcu_height_px, mcu_rows);
    let last_local_y = (roi.y + roi.h - 1) % mcu_height_px;
    let needs_next_row = last_local_y >= mcu_height_px.saturating_sub(trailing_rows);
    if needs_next_row && last_row + 1 < mcu_rows {
        last_row + 2
    } else {
        last_row + 1
    }
}

#[inline]
pub(super) fn mcu_row_intersects_rect(stripe_index: u32, mcu_height_px: u32, rect: Rect) -> bool {
    let y0 = stripe_index * mcu_height_px;
    let y1 = y0 + mcu_height_px;
    let rect_y1 = rect.y + rect.h;
    y0 < rect_y1 && y1 > rect.y
}

/// Whether the dedicated 4:2:0 smoothing emitters produce this decode: coded
/// 4:2:0 YCbCr at a scale where libjpeg-turbo still upsamples its chroma with
/// `h2v2_fancy_upsample`.
pub(super) fn uses_fancy_420_emit(plan: &PreparedDecodePlan, scaled: &ScaledSampling) -> bool {
    is_ycbcr_420(plan) && scaled.is_fancy_420()
}

fn is_ycbcr_420(plan: &PreparedDecodePlan) -> bool {
    plan.color_space == ColorSpace::YCbCr
        && plan.sampling.max_h == 2
        && plan.sampling.max_v == 2
        && plan.sampling.components() == [(2, 2), (1, 1), (1, 1)]
}

pub(super) fn scaled_dimensions(dims: (u32, u32), downscale: DownscaleFactor) -> (u32, u32) {
    let denom = downscale.denominator();
    (dims.0.div_ceil(denom), dims.1.div_ceil(denom))
}

pub(super) fn expanded_output_rect(rect: Rect, width: u32, height: u32) -> Rect {
    let x = rect.x.saturating_sub(2);
    let y = rect.y.saturating_sub(2);
    let x_end = rect.x.saturating_add(rect.w).saturating_add(2).min(width);
    let y_end = rect.y.saturating_add(rect.h).saturating_add(2).min(height);
    Rect {
        x,
        y,
        w: x_end.saturating_sub(x),
        h: y_end.saturating_sub(y),
    }
}

#[derive(Clone, Copy)]
pub(super) struct ComponentBlockPosition {
    pub(super) mcu_x: u32,
    pub(super) mcu_y: u32,
    pub(super) block_x: u32,
    pub(super) block_y: u32,
}

pub(super) fn component_block_intersects_rect(
    plan: &PreparedDecodePlan,
    comp: &PreparedComponentPlan,
    downscale: DownscaleFactor,
    block: ComponentBlockPosition,
    rect: Rect,
) -> bool {
    let block_size = downscale.output_block_size();
    let h_ratio = u32::from(plan.sampling.max_h / comp.h);
    let v_ratio = u32::from(plan.sampling.max_v / comp.v);
    let x0 = block.mcu_x * u32::from(plan.sampling.max_h) * block_size
        + block.block_x * h_ratio * block_size;
    let y0 = block.mcu_y * u32::from(plan.sampling.max_v) * block_size
        + block.block_y * v_ratio * block_size;
    let w = h_ratio * block_size;
    let h = v_ratio * block_size;
    let x1 = x0 + w;
    let y1 = y0 + h;
    let rect_x1 = rect.x + rect.w;
    let rect_y1 = rect.y + rect.h;
    x0 < rect_x1 && x1 > rect.x && y0 < rect_y1 && y1 > rect.y
}
