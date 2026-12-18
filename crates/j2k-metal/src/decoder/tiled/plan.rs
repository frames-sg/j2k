// SPDX-License-Identifier: MIT OR Apache-2.0

//! Building one prepared plan of a rectangle of whole tiles.

use std::sync::Arc;

use j2k_native::{
    DecodeErrorClass, DecoderContext as NativeDecoderContext, Image as NativeImage,
    J2kDirectGrayscalePlan as NativeGrayscalePlan, J2kReferencedClassicPlan,
    J2kReferencedHtj2kPlan, J2kReferencedTilePlan,
};

use super::super::direct_paths::{
    build_referenced_plan_copying_codestream, referenced_payload_copy_is_bounded,
};
use super::groups::TileRect;
use crate::engine::{PreparedDirectColorPlan, PreparedDirectGrayscalePlan};
use crate::error::native_decode_error;
use crate::Error;

/// What a plan covers, and where its HTJ2K payload ranges point.
#[derive(Clone, Copy)]
pub(super) enum TiledPlanScope<'s> {
    /// The whole image, planned while a pool worker copies the codestream.
    Image,
    /// A rectangle of whole tiles, whose payloads point into `input`, a
    /// copy of the codestream shared by every rectangle's plan.
    Tiles {
        rect: TileRect,
        input: Option<&'s Arc<[u8]>>,
    },
}

/// The planner's result, or `None` for an error that means the image can't
/// take the multi-tile route rather than that the codestream is invalid. A
/// stream whose `f32` reversible transforms its header doesn't prove exact
/// takes no Metal route, so its refusal is returned.
fn planned<T>(plan: j2k_native::Result<T>) -> Result<Option<T>, Error> {
    match plan {
        Ok(plan) => Ok(Some(plan)),
        Err(error)
            if !crate::routing::is_native_transforms_not_exact(&error)
                && (crate::direct::is_unsupported_direct_plan_error(&error)
                    || matches!(error.classify(), DecodeErrorClass::Unsupported { .. })) =>
        {
            Ok(None)
        }
        Err(error) => Err(native_decode_error(error)),
    }
}

/// The referenced plan of the scope's tiles, with the codestream copy its
/// HTJ2K payload ranges point into.
enum TiledReferencedPlan {
    Classic(J2kReferencedClassicPlan),
    Htj2k(J2kReferencedHtj2kPlan, Arc<[u8]>),
}

impl TiledReferencedPlan {
    fn build<'a>(
        image: &NativeImage<'a>,
        context: &mut NativeDecoderContext<'a>,
        bytes: &'a [u8],
        scope: TiledPlanScope<'_>,
    ) -> Result<Option<Self>, Error> {
        let region = match scope {
            TiledPlanScope::Image => (0, 0, image.width(), image.height()),
            TiledPlanScope::Tiles { rect, .. } => rect,
        };
        if !image.uses_high_throughput_block_coding() {
            return Ok(planned(
                image.build_referenced_classic_plan_region_with_context(context, region),
            )?
            .map(Self::Classic));
        }
        let (plan, shared) = match scope {
            TiledPlanScope::Image => {
                if !referenced_payload_copy_is_bounded(bytes.len()) {
                    return Ok(None);
                }
                build_referenced_plan_copying_codestream(image, context, bytes)
            }
            TiledPlanScope::Tiles { input, .. } => {
                let shared = match input {
                    Some(input) => input.clone(),
                    None if referenced_payload_copy_is_bounded(bytes.len()) => Arc::from(bytes),
                    None => return Ok(None),
                };
                (
                    image.build_referenced_htj2k_plan_region_with_context(context, region),
                    shared,
                )
            }
        };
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

/// A pass over a prepared plan.
type PlanPass<P> = fn(&mut P) -> Result<(), Error>;

/// The prepared plan, pruned to its stores when `prune` is set, with its
/// tiles' Tier-1 steps merged, or `None` when its preparation rejected the
/// image before any GPU work.
fn merged<P>(
    prepared: Result<P, Error>,
    prune: Option<PlanPass<P>>,
    merge: impl FnOnce(&mut P) -> Result<(), Error>,
) -> Result<Option<P>, Error> {
    match prepared {
        Ok(mut plan) => {
            if let Some(prune) = prune {
                prune(&mut plan)?;
            }
            merge(&mut plan)?;
            Ok(Some(plan))
        }
        Err(Error::UnsupportedMetalRequest { .. }) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Builds and prepares one grayscale plan of the scope's tiles, or `None`
/// when the image can't take this route. A plan whose rectangle doesn't
/// cover whole tiles is pruned to what its stores read when `prune` is set.
pub(super) fn build_prepared_tiled_gray_plan<'a>(
    image: &NativeImage<'a>,
    context: &mut NativeDecoderContext<'a>,
    bytes: &'a [u8],
    scope: TiledPlanScope<'_>,
    prune: bool,
) -> Result<Option<PreparedDirectGrayscalePlan>, Error> {
    if !matches!(image.color_space(), j2k_native::ColorSpace::Gray) || image.has_alpha() {
        return Ok(None);
    }
    let Some(plan) = TiledReferencedPlan::build(image, context, bytes, scope)? else {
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
    let prune = prune.then_some(
        crate::engine::prune_prepared_direct_grayscale_plan_to_stores
            as PlanPass<PreparedDirectGrayscalePlan>,
    );
    merged(prepared, prune, crate::engine::merge_tile_tier1_steps)
}

/// Builds and prepares one RGB plan of the scope's tiles, or `None` when the
/// image can't take this route. Pruned as
/// [`build_prepared_tiled_gray_plan`] is.
pub(super) fn build_prepared_tiled_color_plan<'a>(
    image: &NativeImage<'a>,
    context: &mut NativeDecoderContext<'a>,
    bytes: &'a [u8],
    scope: TiledPlanScope<'_>,
    prune: bool,
) -> Result<Option<PreparedDirectColorPlan>, Error> {
    if !matches!(image.color_space(), j2k_native::ColorSpace::RGB) || image.has_alpha() {
        return Ok(None);
    }
    let Some(plan) = TiledReferencedPlan::build(image, context, bytes, scope)? else {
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
    let prune = prune.then_some(
        crate::engine::prune_prepared_direct_color_plan_to_stores
            as PlanPass<PreparedDirectColorPlan>,
    );
    merged(prepared, prune, crate::engine::merge_color_tile_tier1_steps)
}
