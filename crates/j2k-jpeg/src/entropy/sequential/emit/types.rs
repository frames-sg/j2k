// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{scaled_dimensions, PreparedDecodePlan, StripeBuffer};
use crate::{
    color::scaled_sampling::ScaledSampling,
    error::JpegError,
    info::{ColorSpace, DownscaleFactor},
};

#[derive(Clone, Copy)]
pub(in crate::entropy::sequential) struct StripeEmit<'a> {
    pub(in crate::entropy::sequential) prev: Option<&'a StripeBuffer>,
    pub(in crate::entropy::sequential) curr: &'a StripeBuffer,
    pub(in crate::entropy::sequential) next: Option<&'a StripeBuffer>,
    pub(in crate::entropy::sequential) stripe_index: u32,
    pub(in crate::entropy::sequential) source_width: usize,
    pub(in crate::entropy::sequential) downscale: DownscaleFactor,
    pub(in crate::entropy::sequential) scaled: &'a ScaledSampling,
}

#[derive(Clone, Copy)]
pub(in crate::entropy::sequential) struct StripeNeighbors<'a> {
    pub(in crate::entropy::sequential) prev: Option<&'a StripeBuffer>,
    pub(in crate::entropy::sequential) curr: &'a StripeBuffer,
    pub(in crate::entropy::sequential) next: Option<&'a StripeBuffer>,
}

pub(super) struct StripeContext<'a> {
    pub(super) curr: &'a StripeBuffer,
    pub(super) y_start: u32,
    pub(super) stripe_rows: usize,
    pub(super) width: usize,
    pub(super) neighbors: StripeNeighbors<'a>,
    pub(super) scaled: &'a ScaledSampling,
}

pub(super) fn stripe_context<'a>(
    plan: &PreparedDecodePlan,
    emit: StripeEmit<'a>,
) -> Result<Option<StripeContext<'a>>, JpegError> {
    let StripeEmit {
        prev,
        curr,
        next,
        stripe_index,
        source_width,
        downscale,
        scaled,
    } = emit;
    let mcu_height = downscale.output_block_size() * u32::from(plan.sampling.max_v);
    let y_start = stripe_index * mcu_height;
    let (_, scaled_height) = scaled_dimensions(plan.dimensions, downscale);
    let stripe_rows = ((y_start + mcu_height).min(scaled_height) - y_start) as usize;
    if stripe_rows == 0 {
        return Ok(None);
    }
    ensure_color_components(plan)?;
    Ok(Some(StripeContext {
        curr,
        y_start,
        stripe_rows,
        width: source_width,
        neighbors: StripeNeighbors { prev, curr, next },
        scaled,
    }))
}

/// Rejects a plan with fewer components than its color space's emitters read
/// (three for YCbCr and RGB, four for CMYK and YCCK).
pub(in crate::entropy::sequential) fn ensure_color_components(
    plan: &PreparedDecodePlan,
) -> Result<(), JpegError> {
    let needed = match plan.color_space {
        ColorSpace::Grayscale => 1,
        ColorSpace::YCbCr | ColorSpace::Rgb => 3,
        ColorSpace::Cmyk | ColorSpace::Ycck => 4,
    };
    if plan.sampling.len() < needed {
        return Err(JpegError::UnsupportedComponentCount {
            count: u8::try_from(plan.sampling.len()).unwrap_or(u8::MAX),
        });
    }
    Ok(())
}
