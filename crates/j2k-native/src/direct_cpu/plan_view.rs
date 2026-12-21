// SPDX-License-Identifier: MIT OR Apache-2.0

//! Geometry shared by classic and HT direct CPU execution.

use crate::error::{DecodingError, Result};
use crate::{
    J2kDirectGrayscalePlan, J2kReferencedClassicPlan, J2kReferencedHtj2kPlan,
    J2kReferencedImageGeometry, J2kReferencedTilePlan, J2kWaveletTransform,
};

#[derive(Clone, Copy)]
pub(super) enum ReferencedPlanView<'a> {
    Htj2k(&'a J2kReferencedHtj2kPlan),
    Classic(&'a J2kReferencedClassicPlan),
}

impl<'a> ReferencedPlanView<'a> {
    pub(super) const fn staged_route(self) -> super::StagedDirectRoute {
        match self {
            Self::Htj2k(_) => super::StagedDirectRoute::Htj2k,
            Self::Classic(_) => super::StagedDirectRoute::Classic,
        }
    }

    pub(super) const fn component_count(self) -> usize {
        match self {
            Self::Htj2k(J2kReferencedHtj2kPlan::Grayscale { .. })
            | Self::Classic(J2kReferencedClassicPlan::Grayscale { .. }) => 1,
            Self::Htj2k(J2kReferencedHtj2kPlan::Color { .. })
            | Self::Classic(J2kReferencedClassicPlan::Color { .. }) => 3,
            Self::Htj2k(J2kReferencedHtj2kPlan::Rgba { .. })
            | Self::Classic(J2kReferencedClassicPlan::Rgba { .. }) => 4,
        }
    }

    pub(super) const fn geometry(self) -> J2kReferencedImageGeometry<'a> {
        match self {
            Self::Htj2k(plan) => plan.image_geometry(),
            Self::Classic(plan) => plan.image_geometry(),
        }
    }

    pub(super) fn tile_count(self) -> usize {
        self.geometry().tiles().len()
    }

    pub(super) fn output_dimensions(self) -> (u32, u32) {
        let rect = self.geometry().output_rect();
        (rect.width(), rect.height())
    }

    pub(super) fn tile(self, index: usize) -> Result<&'a J2kReferencedTilePlan> {
        self.geometry()
            .tiles()
            .get(index)
            .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
    }

    fn component_plans(self, tile_index: usize) -> Result<&'a [J2kDirectGrayscalePlan]> {
        let tile = self.tile(tile_index)?;
        match self.component_count() {
            1 => tile.grayscale_geometry().map(core::slice::from_ref),
            3 => tile.color_geometry().map(|g| g.component_plans.as_slice()),
            4 => tile.rgba_geometry().map(|g| g.component_plans.as_slice()),
            _ => None,
        }
        .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
    }

    pub(super) fn component_plan(
        self,
        tile_index: usize,
        component_index: usize,
    ) -> Result<&'a J2kDirectGrayscalePlan> {
        self.component_plans(tile_index)?
            .get(component_index)
            .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
    }

    pub(super) fn tile_components(self, tile_index: usize) -> Result<&'a [J2kDirectGrayscalePlan]> {
        let components = self.component_plans(tile_index)?;
        if components.len() != self.component_count() {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        Ok(components)
    }

    pub(super) fn tile_color_transform(
        self,
        tile_index: usize,
    ) -> Result<Option<([u8; 3], bool, J2kWaveletTransform)>> {
        let tile = self.tile(tile_index)?;
        match self.component_count() {
            1 if tile.grayscale_geometry().is_some() => return Ok(None),
            3 => tile
                .color_geometry()
                .map(|g| (g.bit_depths, g.mct, g.transform)),
            4 => tile.rgba_geometry().map(|g| {
                (
                    [g.bit_depths[0], g.bit_depths[1], g.bit_depths[2]],
                    g.mct,
                    g.transform,
                )
            }),
            _ => None,
        }
        .map(Some)
        .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
    }
}
