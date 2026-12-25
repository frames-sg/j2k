// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use j2k_native::{
    DecodeErrorClass, J2kDirectGrayscalePlan as NativeGrayscalePlan, J2kReferencedClassicPlan,
    J2kReferencedHtj2kPlan, J2kReferencedTilePlan,
};

use super::super::direct_paths::{
    build_referenced_plan_copying_codestream, referenced_payload_copy_is_bounded,
};
use super::groups::TileRect;
use super::PlanSource;
use crate::engine::{PreparedDirectColorPlan, PreparedDirectGrayscalePlan};
use crate::error::native_decode_error;
use crate::Error;

#[derive(Clone, Copy)]
pub(super) enum TiledPlanScope<'s> {
    /// The whole image, planned while a pool worker copies the codestream.
    Image,
    /// `input` is a codestream copy shared by every rectangle's plan.
    Tiles {
        rect: TileRect,
        input: Option<&'s Arc<[u8]>>,
    },
}

/// `None` means the image cannot take the multi-tile route. A stream whose
/// header does not prove its `f32` reversible transforms exact takes no Metal
/// route, so that refusal is returned as an error.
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

/// HTJ2K payload ranges point into the accompanying codestream copy.
enum TiledReferencedPlan {
    Classic(J2kReferencedClassicPlan),
    Htj2k(J2kReferencedHtj2kPlan, Arc<[u8]>),
}

impl TiledReferencedPlan {
    fn build<'a>(
        image: &mut PlanSource<'_, 'a>,
        bytes: &'a [u8],
        scope: TiledPlanScope<'_>,
    ) -> Result<Option<Self>, Error> {
        let region = match scope {
            TiledPlanScope::Image => {
                let (width, height) = image.dimensions();
                (0, 0, width, height)
            }
            TiledPlanScope::Tiles { rect, .. } => rect,
        };
        if !image.uses_ht_blocks() {
            return Ok(planned(image.referenced_classic(region)?)?.map(Self::Classic));
        }
        let (plan, shared) = match scope {
            TiledPlanScope::Image => {
                if !referenced_payload_copy_is_bounded(bytes.len()) {
                    return Ok(None);
                }
                build_referenced_plan_copying_codestream(image, bytes)?
            }
            TiledPlanScope::Tiles { input, .. } => {
                let shared = match input {
                    Some(input) => input.clone(),
                    None if referenced_payload_copy_is_bounded(bytes.len()) => Arc::from(bytes),
                    None => return Ok(None),
                };
                (image.referenced_ht(region)?, shared)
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

fn tiles_share_gray_geometry(tiles: &[J2kReferencedTilePlan]) -> bool {
    let mut geometries = tiles.iter().map(J2kReferencedTilePlan::grayscale_geometry);
    let Some(Some(first)) = geometries.next() else {
        return false;
    };
    geometries.all(|tile| tile.is_some_and(|tile| same_component(first, tile)))
}

/// A codestream may change its coding style from tile to tile.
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

type PlanPass<P> = fn(&mut P) -> Result<(), Error>;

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

pub(super) fn build_prepared_tiled_gray_plan<'a>(
    image: &mut PlanSource<'_, 'a>,
    bytes: &'a [u8],
    scope: TiledPlanScope<'_>,
    prune: bool,
) -> Result<Option<PreparedDirectGrayscalePlan>, Error> {
    if !image.opaque_gray() {
        return Ok(None);
    }
    let Some(plan) = TiledReferencedPlan::build(image, bytes, scope)? else {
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

pub(super) fn build_prepared_tiled_color_plan<'a>(
    image: &mut PlanSource<'_, 'a>,
    bytes: &'a [u8],
    scope: TiledPlanScope<'_>,
    prune: bool,
) -> Result<Option<PreparedDirectColorPlan>, Error> {
    if !image.opaque_rgb() {
        return Ok(None);
    }
    let Some(plan) = TiledReferencedPlan::build(image, bytes, scope)? else {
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
