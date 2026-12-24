// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct device-plan construction without host component materialization.

use crate::j2c;
use crate::{
    ColorSpace, DecoderContext, DecodingError, DirectPlanUnsupportedReason, J2kDirectColorPlan,
    J2kDirectGrayscalePlan, Result,
};

use super::Image;

mod referenced;

#[derive(Clone, Copy)]
enum DirectPlanLayout {
    Gray,
    Color,
}

impl Image<'_> {
    /// Refuses a plan of this image for its colour space or alpha, `reason`,
    /// unless its header doesn't prove the `f32` reversible transforms exact:
    /// no plan takes such a stream, whatever its layout, and the plan
    /// builders report that first. An image whose tiles don't parse keeps the
    /// layout refusal.
    fn refuse_plan_layout<T>(&self, reason: DirectPlanUnsupportedReason) -> Result<T> {
        if self.reversible_transforms_fit_f32().is_ok_and(|fits| !fits) {
            return Err(DecodingError::UnsupportedFeature(j2c::PLAN_TRANSFORMS_NOT_EXACT).into());
        }
        Err(DecodingError::DirectPlanUnsupported(reason).into())
    }
}

impl<'a> Image<'a> {
    fn build_direct_plan<T>(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        layout: DirectPlanLayout,
        output_region: Option<(u32, u32, u32, u32)>,
        build: impl Fn(&mut DecoderContext<'a>, usize) -> Result<T>,
    ) -> Result<T> {
        self.with_packet_cache_retry(|| {
            let valid_layout = match layout {
                DirectPlanLayout::Gray => matches!(self.colour_space, ColorSpace::Gray),
                DirectPlanLayout::Color => matches!(self.colour_space, ColorSpace::RGB),
            } && !self.last_channel_alpha;
            if !valid_layout {
                let reason = match layout {
                    DirectPlanLayout::Gray => {
                        DirectPlanUnsupportedReason::GrayscaleImageWithoutAlpha
                    }
                    DirectPlanLayout::Color => {
                        DirectPlanUnsupportedReason::ColorRgbImageWithoutAlpha
                    }
                };
                return self.refuse_plan_layout(reason);
            }
            let retained = decoder_context
                .operation_control()
                .baseline(self.retained_planning_bytes()?)?;
            decoder_context.set_output_region(output_region);
            let result = build(decoder_context, retained);
            decoder_context.set_output_region(None);
            result
        })
    }

    /// Build full-image RGB component plans on their native sampling grids.
    ///
    /// Unlike the full-resolution color plan, each component's output dimensions
    /// are its sampled dimensions. The returned sampling factors map those
    /// planes to the image grid by sample replication. The caller must perform
    /// that expansion before interleaving RGB output.
    ///
    /// Supports a single unsigned origin-zero tile without MCT, alpha, or resolution
    /// reduction. Other geometry returns a direct-plan capability error.
    ///
    /// # Errors
    ///
    /// Returns a direct-plan capability error for unrepresented geometry, or
    /// the underlying packet-validation/allocation error while constructing the
    /// coefficient graph. Planning retains compressed payloads and metadata;
    /// it does not decode coefficients or allocate expanded image planes.
    #[doc(hidden)]
    pub fn build_component_grid_color_plan_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<(J2kDirectColorPlan, [(u8, u8); 3])> {
        self.build_direct_plan(
            decoder_context,
            DirectPlanLayout::Color,
            None,
            |decoder_context, retained| {
                j2c::build_component_grid_color_plan(
                    self.tile_part_bytes,
                    &self.main_header,
                    retained,
                    decoder_context,
                )
            },
        )
    }

    /// Build an adapter grayscale direct device plan without materializing host component planes.
    #[doc(hidden)]
    pub fn build_direct_grayscale_plan_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<J2kDirectGrayscalePlan> {
        self.build_direct_plan(
            decoder_context,
            DirectPlanLayout::Gray,
            None,
            |decoder_context, retained| {
                j2c::build_direct_grayscale_plan(
                    self.tile_part_bytes,
                    &self.main_header,
                    retained,
                    decoder_context,
                )
            },
        )
    }

    /// Build an adapter grayscale direct device plan for an output-space region.
    #[doc(hidden)]
    pub fn build_direct_grayscale_plan_region_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        output_region: (u32, u32, u32, u32),
    ) -> Result<J2kDirectGrayscalePlan> {
        self.build_direct_plan(
            decoder_context,
            DirectPlanLayout::Gray,
            Some(output_region),
            |decoder_context, retained| {
                j2c::build_direct_grayscale_plan(
                    self.tile_part_bytes,
                    &self.main_header,
                    retained,
                    decoder_context,
                )
            },
        )
    }

    /// Build an adapter RGB direct device plan without materializing host component planes.
    #[doc(hidden)]
    pub fn build_direct_color_plan_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<J2kDirectColorPlan> {
        self.build_direct_plan(
            decoder_context,
            DirectPlanLayout::Color,
            None,
            |decoder_context, retained| {
                j2c::build_direct_color_plan(
                    self.tile_part_bytes,
                    &self.main_header,
                    retained,
                    decoder_context,
                )
            },
        )
    }

    /// Build an adapter RGB direct device plan for an output-space region.
    #[doc(hidden)]
    pub fn build_direct_color_plan_region_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        output_region: (u32, u32, u32, u32),
    ) -> Result<J2kDirectColorPlan> {
        self.build_direct_plan(
            decoder_context,
            DirectPlanLayout::Color,
            Some(output_region),
            |decoder_context, retained| {
                j2c::build_direct_color_plan(
                    self.tile_part_bytes,
                    &self.main_header,
                    retained,
                    decoder_context,
                )
            },
        )
    }
}
