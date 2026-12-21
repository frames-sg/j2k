// SPDX-License-Identifier: MIT OR Apache-2.0

//! JPEG 2000 decode requests, routing, execution, and codec adapters.

mod adapters;
mod core;
#[cfg(target_os = "macos")]
mod destination;
mod direct_paths;
#[cfg(target_os = "macos")]
mod plan_source;
#[cfg(target_os = "macos")]
pub(crate) use plan_source::RegionSource;
mod request;
mod routes;
mod surface;
#[cfg(target_os = "macos")]
mod tiled;

#[cfg(target_os = "macos")]
use std::sync::Arc;

#[cfg(target_os = "macos")]
use j2k_core::PixelFormat;

#[cfg(target_os = "macos")]
use crate::{Error, MetalBackendSession, MetalDirectFallbackReason};

pub use adapters::Codec;
pub use core::J2kDecoder;
pub use request::{
    DecodeOperation, DecodeRouteReport, DecodeSurfaceWithReport, MetalDecodeOp, MetalDecodeRequest,
};

#[cfg(target_os = "macos")]
pub(crate) use direct_paths::{
    decode_full_color_batch_direct_to_device_routed,
    decode_full_grayscale_batch_direct_to_device_routed, is_direct_runtime_fallback_error,
};
#[cfg(target_os = "macos")]
pub(crate) use routes::{output_layout_is_rejected, Srgb8Output};
#[cfg(target_os = "macos")]
pub(crate) use tiled::{
    add_dispatches, decode_tiled_batch_image, tile_group_budget, working_bytes_per_pixel,
    BatchTiledImage, BatchTiledTarget,
};
#[cfg(all(test, target_os = "macos"))]
pub(crate) use tiled::{
    planned_group_bytes_for_test, reset_tile_groups_for_test, set_tile_group_budget_for_test,
    tile_groups_for_test,
};
#[cfg(target_os = "macos")]
pub(crate) fn prepare_full_grayscale_direct_plan_with_session(
    input: &[u8],
    fmt: PixelFormat,
    session: &MetalBackendSession,
) -> Result<Arc<crate::engine::PreparedDirectGrayscalePlan>, Error> {
    let mut decoder = J2kDecoder::new(input)?;
    match decoder.ensure_prepared_direct_gray_plan_with_session(fmt, session)? {
        Some(plan) => Ok(plan),
        // A multi-tile image takes no plan here; one whose transforms aren't
        // proven exact takes no Metal route at all.
        None if decoder.transforms_not_proven_exact() => {
            Err(crate::routing::reversible_transforms_rejection())
        }
        None => Err(Error::MetalDirectFallback {
            message: format!(
                "explicit J2K MetalDirect destination could not build a full grayscale plan; fmt={fmt:?}"
            ),
            reason: MetalDirectFallbackReason::UnsupportedPlan,
        }),
    }
}

#[cfg(test)]
mod tests;
