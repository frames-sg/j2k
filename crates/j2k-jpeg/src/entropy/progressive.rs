// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use crate::backend::Backend;
use crate::color::scaled_sampling::ScaledSampling;
use crate::error::{JpegError, Warning};
use crate::info::{ColorSpace, DownscaleFactor, Rect};
use crate::output::OutputWriter;

mod allocation;
mod model;
mod render;
mod scan;
mod terminal;

pub(crate) use self::allocation::COMPONENT_IMAGE_METADATA_BYTES;
pub(crate) use self::model::{
    PreparedProgressiveComponentPlan, PreparedProgressivePlan, PreparedProgressiveScan,
    PreparedProgressiveScanComponent, ProgressiveDctBlocks,
};
pub(crate) use self::render::{dequantize_block, natural_order_quant};
pub(crate) use self::scan::decode_progressive_dct_blocks;

use self::allocation::checked_phase_capacity;
use self::render::{render_progressive, RenderLayout, RenderRows};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProgressiveRows {
    Components,
    /// For YCbCr images, Y rows as gray rows. Other images behave as
    /// [`Self::Components`].
    Luma,
}

/// Every scan is decoded, but only output rows covering the source rectangle
/// `decoded` are written.
pub(crate) fn decode_progressive<W: OutputWriter>(
    plan: &PreparedProgressivePlan,
    backend: Backend,
    bytes: &[u8],
    writer: &mut W,
    external_live_bytes: usize,
    (downscale, decoded, output_rows): (DownscaleFactor, Rect, ProgressiveRows),
) -> Result<Vec<Warning>, JpegError> {
    let scaled = ScaledSampling::new(plan.sampling, downscale, plan.dimensions);
    let layout = RenderLayout {
        scaled: &scaled,
        luma_only: output_rows == ProgressiveRows::Luma
            && plan.color_space == ColorSpace::YCbCr
            && plan.components.len() == 3,
    };
    let denominator = downscale.denominator();
    let (width, height) = (
        plan.dimensions.0.div_ceil(denominator),
        plan.dimensions.1.div_ceil(denominator),
    );
    let rows_end = decoded
        .y
        .checked_add(decoded.h)
        .map_or(height, |end| end.div_ceil(denominator).min(height));
    let rows = RenderRows {
        rows: (decoded.y / denominator).min(rows_end)..rows_end,
        width,
    };
    let dct_blocks = decode_progressive_dct_blocks(plan, bytes, external_live_bytes)?;
    let coefficient_live_bytes = checked_phase_capacity(
        external_live_bytes,
        dct_blocks.capacity_bytes()?,
        plan.scratch_bytes,
    )?;
    render_progressive(
        plan,
        backend,
        layout,
        rows,
        &dct_blocks,
        (external_live_bytes, coefficient_live_bytes),
        writer,
    )?;
    Ok(Vec::new())
}

#[cfg(test)]
mod tests;
