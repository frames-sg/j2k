// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::backend::{ColorSpace, Image};
use crate::J2kError;
use j2k_core::Rect;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeRoute {
    Planes,
    Rows,
}

/// Packing keeps the `f32` planes and packed samples live together. Count only
/// color and alpha for a lower bound. The 16-bit pack is working memory. Native
/// component planes are output. Retained scratch can be released before a
/// retry.
pub(in crate::decode) fn planes_pack_floor(image: &Image<'_>, bytes_per_sample: usize) -> usize {
    region_pack_floor(
        image,
        Rect::full((image.width(), image.height())),
        bytes_per_sample,
    )
}

fn region_pack_floor(image: &Image<'_>, roi: Rect, bytes_per_sample: usize) -> usize {
    let components = usize::from(image.color_space().num_channels())
        .saturating_add(usize::from(image.has_alpha()));
    (roi.w as usize)
        .saturating_mul(roi.h as usize)
        .saturating_mul(components)
        .saturating_mul(bytes_per_sample.saturating_add(size_of::<f32>()))
}

/// Stream native rows when the planes route or its simultaneous pack would
/// exceed the budget. Rows must preserve native precision. Leave planning
/// errors to the planes route so it reports the original error.
pub(crate) fn native_components_route(
    image: &Image<'_>,
    planes_budget: usize,
    parallelism: j2k_native::CpuDecodeParallelism,
) -> NativeRoute {
    let Some(precision) = image.streamed_rows_native_precision() else {
        return NativeRoute::Planes;
    };
    let pack_floor = planes_pack_floor(image, usize::from(precision).div_ceil(8));
    match image.full_decode_planes_floor(planes_budget, parallelism) {
        Ok(Some(floor)) if floor.max(pack_floor) > planes_budget => NativeRoute::Rows,
        _ => NativeRoute::Planes,
    }
}

/// Prefer streaming for RGB or when planes and packed samples exceed the
/// budget. For grayscale, a single row offers too little Tier-1 work to fill a
/// large pool.
pub(in crate::decode) fn region_rows_preferred(
    image: &Image<'_>,
    roi: Rect,
    bytes_per_sample: usize,
) -> bool {
    matches!(image.color_space(), ColorSpace::RGB)
        || region_pack_floor(image, roi, bytes_per_sample) > j2k_native::DEFAULT_MAX_DECODE_BYTES
}

/// Streaming native samples directly into component planes avoids region-sized
/// `f32` buffers. If the decoder may need those buffers, plan and charge the
/// planes route.
pub(crate) fn native_region_components_route(image: &Image<'_>, roi: Rect) -> NativeRoute {
    match image.streamed_rows_native_precision() {
        Some(precision)
            if image.region_decode_streams_rows()
                && region_rows_preferred(image, roi, usize::from(precision).div_ceil(8)) =>
        {
            NativeRoute::Rows
        }
        _ => NativeRoute::Planes,
    }
}

pub(crate) fn decode_native_components_with_native_context<'a>(
    image: &Image<'a>,
    native_context: &mut j2k_native::DecoderContext<'a>,
    roi: Option<Rect>,
    route: NativeRoute,
) -> Result<j2k_native::DecodedNativeComponents, J2kError> {
    match (roi, route) {
        (None, NativeRoute::Planes) => image.decode_native_components_with_context(native_context),
        (Some(roi), NativeRoute::Planes) => image.decode_native_region_components_with_context(
            (roi.x, roi.y, roi.w, roi.h),
            native_context,
        ),
        (roi, NativeRoute::Rows) => {
            let roi = roi.unwrap_or_else(|| Rect::full((image.width(), image.height())));
            image.decode_native_region_components_rows_with_context(
                (roi.x, roi.y, roi.w, roi.h),
                native_context,
            )
        }
    }
    .map_err(J2kError::from_native_decode_error)
}
