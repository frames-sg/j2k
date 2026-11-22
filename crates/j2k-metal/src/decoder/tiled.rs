// SPDX-License-Identifier: MIT OR Apache-2.0

//! Full-image Metal decode of multi-tile codestreams through one plan that
//! covers every tile.
//!
//! The single-tile builders in `direct_paths` reject multi-tile images, which
//! otherwise decode tile by tile through the native decoder's hooks: each
//! sub-band is its own Metal command buffer, committed and waited on before
//! the next, so a 2048x2048 image of 256x256 tiles takes thousands of round
//! trips. This route plans all tiles at once with the referenced classic or
//! HTJ2K planner, merges the tiles' code blocks into one Tier-1 dispatch per
//! component, and encodes the whole image into one command buffer.
//!
//! The device memory it holds until the command buffer completes is that of
//! a single-tile image of the same size.

use std::sync::Arc;

use objc2_metal::MTLDevice as _;

use j2k_core::PixelFormat;
use j2k_native::{
    DecodeErrorClass, DecoderContext as NativeDecoderContext, Image as NativeImage,
    J2kDirectGrayscalePlan as NativeGrayscalePlan, J2kReferencedClassicPlan,
    J2kReferencedHtj2kPlan, J2kReferencedTilePlan,
};

use super::direct_paths::{
    build_referenced_plan_copying_codestream, is_direct_runtime_fallback_error,
    referenced_payload_copy_is_bounded,
};
use super::J2kDecoder;
use crate::engine::{PreparedDirectColorPlan, PreparedDirectGrayscalePlan};
use crate::error::{adapter_backend_error, native_decode_error};
use crate::{Error, MetalBackendSession, Surface};

/// A prepared multi-tile plan and the device it was prepared on.
struct TiledPlan<P> {
    device_registry_id: u64,
    plan: Arc<P>,
}

/// The multi-tile plans a decoder keeps between calls. They are kept apart
/// from the single-tile plans because only the full-image surface executors
/// below assemble one output from several tile stores.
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

impl J2kDecoder<'_> {
    /// Whether the codestream has more than one tile.
    pub(super) fn is_multi_tile(&mut self) -> Result<bool, Error> {
        self.ensure_native_image()?;
        Ok(self
            .native_image
            .as_ref()
            .is_some_and(|image| image.tile_count() > 1))
    }

    /// Decodes a multi-tile image into a new surface through one prepared plan
    /// of all its tiles.
    ///
    /// Returns `None` for a single-tile image, for a format the direct
    /// executors don't write, and for an image the referenced planners or the
    /// Metal kernels don't support, which then take the per-tile route.
    pub(super) fn decode_tiled_direct_to_surface(
        &mut self,
        fmt: PixelFormat,
        session: Option<&MetalBackendSession>,
    ) -> Result<Option<Surface>, Error> {
        let gray = matches!(fmt, PixelFormat::Gray8 | PixelFormat::Gray16);
        // RGBA output of an RGB plan takes another route, as for one tile.
        let color = matches!(fmt, PixelFormat::Rgb8 | PixelFormat::Rgb16);
        if !gray && !color || !self.is_multi_tile()? {
            return Ok(None);
        }
        let device_registry_id = match session {
            Some(session) => session.device().registryID(),
            None => crate::engine::current_runtime_device_registry_id()?,
        };
        let surface = if gray {
            let Some(plan) = self.tiled_gray_plan(device_registry_id, session)? else {
                return Ok(None);
            };
            match session {
                Some(session) => crate::engine::execute_prepared_direct_grayscale_plan_with_device(
                    &plan,
                    fmt,
                    session.device_handle(),
                ),
                None => crate::engine::execute_prepared_direct_grayscale_plan(&plan, fmt),
            }
        } else {
            let Some(plan) = self.tiled_color_plan(device_registry_id, session)? else {
                return Ok(None);
            };
            match session {
                Some(session) => crate::engine::execute_prepared_direct_color_plan_with_device(
                    plan,
                    fmt,
                    session.device_handle(),
                ),
                None => crate::engine::execute_prepared_direct_color_plan(plan, fmt),
            }
        };
        match surface {
            Ok(surface) => Ok(Some(surface)),
            // A pre-execution rejection of the plan's code blocks, before any
            // command is committed: the per-tile route handles them.
            Err(error) if is_direct_runtime_fallback_error(&error) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn tiled_gray_plan(
        &mut self,
        device_registry_id: u64,
        session: Option<&MetalBackendSession>,
    ) -> Result<Option<Arc<PreparedDirectGrayscalePlan>>, Error> {
        if let Some(plan) =
            TiledPlan::for_device(self.tiled_plans.gray.as_ref(), device_registry_id)
        {
            return Ok(Some(plan));
        }
        let plan = self.build_tiled_plan(session, build_prepared_tiled_gray_plan)?;
        self.tiled_plans.gray = plan.clone().map(|plan| TiledPlan {
            device_registry_id,
            plan,
        });
        Ok(plan)
    }

    fn tiled_color_plan(
        &mut self,
        device_registry_id: u64,
        session: Option<&MetalBackendSession>,
    ) -> Result<Option<Arc<PreparedDirectColorPlan>>, Error> {
        if let Some(plan) =
            TiledPlan::for_device(self.tiled_plans.color.as_ref(), device_registry_id)
        {
            return Ok(Some(plan));
        }
        let plan = self.build_tiled_plan(session, build_prepared_tiled_color_plan)?;
        self.tiled_plans.color = plan.clone().map(|plan| TiledPlan {
            device_registry_id,
            plan,
        });
        Ok(plan)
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

/// The planner's result, or `None` for an error that means the image can't
/// take the multi-tile route rather than that the codestream is invalid.
fn planned<T>(plan: j2k_native::Result<T>) -> Result<Option<T>, Error> {
    match plan {
        Ok(plan) => Ok(Some(plan)),
        Err(error)
            if crate::direct::is_unsupported_direct_plan_error(&error)
                || matches!(error.classify(), DecodeErrorClass::Unsupported { .. }) =>
        {
            Ok(None)
        }
        Err(error) => Err(native_decode_error(error)),
    }
}

/// The referenced plan of every tile, with the codestream copy its HTJ2K
/// payload ranges point into.
enum TiledReferencedPlan {
    Classic(J2kReferencedClassicPlan),
    Htj2k(J2kReferencedHtj2kPlan, Arc<[u8]>),
}

impl TiledReferencedPlan {
    fn build<'a>(
        image: &NativeImage<'a>,
        context: &mut NativeDecoderContext<'a>,
        bytes: &'a [u8],
    ) -> Result<Option<Self>, Error> {
        if !image.uses_high_throughput_block_coding() {
            let region = (0, 0, image.width(), image.height());
            return Ok(planned(
                image.build_referenced_classic_plan_region_with_context(context, region),
            )?
            .map(Self::Classic));
        }
        if !referenced_payload_copy_is_bounded(bytes.len()) {
            return Ok(None);
        }
        let (plan, shared) = build_referenced_plan_copying_codestream(image, context, bytes);
        Ok(planned(plan)?.map(|plan| Self::Htj2k(plan, shared)))
    }

    fn tiles(&self) -> &[J2kReferencedTilePlan] {
        match self {
            Self::Classic(plan) => plan.tiles(),
            Self::Htj2k(plan, _) => plan.tiles(),
        }
    }
}

fn same_component(first: &NativeGrayscalePlan, tile: &NativeGrayscalePlan) -> bool {
    tile.dimensions == first.dimensions
        && tile.bit_depth == first.bit_depth
        && tile.signed == first.signed
}

/// Whether every tile is grayscale with the first tile's output geometry and
/// precision, as one plan of all tiles needs.
fn tiles_share_gray_geometry(tiles: &[J2kReferencedTilePlan]) -> bool {
    let mut geometries = tiles.iter().map(J2kReferencedTilePlan::grayscale_geometry);
    let Some(Some(first)) = geometries.next() else {
        return false;
    };
    geometries.all(|tile| tile.is_some_and(|tile| same_component(first, tile)))
}

/// Whether every tile is RGB with the first tile's output geometry,
/// precisions and colour transform, as one plan of all tiles needs. A
/// codestream may change its coding style from tile to tile.
fn tiles_share_color_geometry(tiles: &[J2kReferencedTilePlan]) -> bool {
    let mut geometries = tiles.iter().map(J2kReferencedTilePlan::color_geometry);
    let Some(Some(first)) = geometries.next() else {
        return false;
    };
    geometries.all(|tile| {
        tile.is_some_and(|tile| {
            tile.dimensions == first.dimensions
                && tile.bit_depths == first.bit_depths
                && tile.mct == first.mct
                && tile.transform == first.transform
                && tile.component_plans.len() == first.component_plans.len()
                && first
                    .component_plans
                    .iter()
                    .zip(&tile.component_plans)
                    .all(|(first, tile)| same_component(first, tile))
        })
    })
}

/// The prepared plan with its tiles' Tier-1 steps merged, or `None` when its
/// preparation rejected the image before any GPU work.
fn merged<P>(
    prepared: Result<P, Error>,
    merge: impl FnOnce(&mut P) -> Result<(), Error>,
) -> Result<Option<P>, Error> {
    match prepared {
        Ok(mut plan) => {
            merge(&mut plan)?;
            Ok(Some(plan))
        }
        Err(Error::UnsupportedMetalRequest { .. }) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Builds and prepares one grayscale plan of every tile, or `None` when the
/// image can't take this route.
fn build_prepared_tiled_gray_plan<'a>(
    image: &NativeImage<'a>,
    context: &mut NativeDecoderContext<'a>,
    bytes: &'a [u8],
) -> Result<Option<PreparedDirectGrayscalePlan>, Error> {
    if !matches!(image.color_space(), j2k_native::ColorSpace::Gray) || image.has_alpha() {
        return Ok(None);
    }
    let Some(plan) = TiledReferencedPlan::build(image, context, bytes)? else {
        return Ok(None);
    };
    if !tiles_share_gray_geometry(plan.tiles()) {
        return Ok(None);
    }
    let prepared = match &plan {
        TiledReferencedPlan::Classic(plan) => {
            crate::engine::prepare_referenced_classic_grayscale_plan(plan, bytes)
        }
        TiledReferencedPlan::Htj2k(plan, shared) => {
            crate::engine::prepare_referenced_htj2k_grayscale_plan(plan, shared)
        }
    };
    merged(prepared, crate::engine::merge_tile_tier1_steps)
}

/// Builds and prepares one RGB plan of every tile, or `None` when the image
/// can't take this route.
fn build_prepared_tiled_color_plan<'a>(
    image: &NativeImage<'a>,
    context: &mut NativeDecoderContext<'a>,
    bytes: &'a [u8],
) -> Result<Option<PreparedDirectColorPlan>, Error> {
    if !matches!(image.color_space(), j2k_native::ColorSpace::RGB) || image.has_alpha() {
        return Ok(None);
    }
    let Some(plan) = TiledReferencedPlan::build(image, context, bytes)? else {
        return Ok(None);
    };
    if !tiles_share_color_geometry(plan.tiles()) {
        return Ok(None);
    }
    let prepared = match &plan {
        TiledReferencedPlan::Classic(plan) => {
            crate::engine::prepare_referenced_classic_color_plan(plan, bytes)
        }
        TiledReferencedPlan::Htj2k(plan, shared) => {
            crate::engine::prepare_referenced_htj2k_color_plan(plan, shared)
        }
    };
    merged(prepared, crate::engine::merge_color_tile_tier1_steps)
}
