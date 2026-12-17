// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct device-plan construction without host component materialization.

use crate::error::bail;
use crate::j2c;
use crate::{
    ColorSpace, DecoderContext, DecodingError, DirectPlanUnsupportedReason, J2kDirectColorPlan,
    J2kDirectGrayscalePlan, Result,
};

use super::Image;

mod referenced;

impl<'a> Image<'a> {
    /// A precision limit applies to every plan, even when the caller
    /// requested the wrong layout. Use the caller's memory and cancellation
    /// limits for this check on the rejection path.
    fn refuse_plan_layout<T>(
        &self,
        context: &DecoderContext<'a>,
        reason: DirectPlanUnsupportedReason,
    ) -> Result<T> {
        let control = context.operation_control();
        if !j2c::reversible_transforms_fit_f32(
            self.codestream,
            &self.header,
            control.baseline(self.retained_planning_bytes()?)?,
            control,
        )? {
            bail!(DecodingError::UnsupportedFeature(
                j2c::PLAN_TRANSFORMS_NOT_EXACT
            ));
        }
        bail!(DecodingError::DirectPlanUnsupported(reason));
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
        self.with_packet_cache_retry(|| {
            if !matches!(self.color_space, ColorSpace::RGB) || self.has_alpha {
                return self.refuse_plan_layout(
                    decoder_context,
                    DirectPlanUnsupportedReason::ColorRgbImageWithoutAlpha,
                );
            }
            j2c::build_component_grid_color_plan(
                self.codestream,
                &self.header,
                decoder_context
                    .operation_control()
                    .baseline(self.retained_planning_bytes()?)?,
                decoder_context,
            )
        })
    }

    /// Build an adapter grayscale direct device plan without materializing host component planes.
    #[doc(hidden)]
    pub fn build_direct_grayscale_plan_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<J2kDirectGrayscalePlan> {
        self.with_packet_cache_retry(|| {
            if !matches!(self.color_space, ColorSpace::Gray) || self.has_alpha {
                return self.refuse_plan_layout(
                    decoder_context,
                    DirectPlanUnsupportedReason::GrayscaleImageWithoutAlpha,
                );
            }

            j2c::build_direct_grayscale_plan(
                self.codestream,
                &self.header,
                decoder_context
                    .operation_control()
                    .baseline(self.retained_planning_bytes()?)?,
                decoder_context,
            )
        })
    }

    /// Build an adapter grayscale direct device plan for an output-space region.
    #[doc(hidden)]
    pub fn build_direct_grayscale_plan_region_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        output_region: (u32, u32, u32, u32),
    ) -> Result<J2kDirectGrayscalePlan> {
        self.with_packet_cache_retry(|| {
            if !matches!(self.color_space, ColorSpace::Gray) || self.has_alpha {
                return self.refuse_plan_layout(
                    decoder_context,
                    DirectPlanUnsupportedReason::GrayscaleImageWithoutAlpha,
                );
            }

            let retained_planning_bytes = decoder_context
                .operation_control()
                .baseline(self.retained_planning_bytes()?)?;
            decoder_context.set_output_region(Some(output_region));
            let result = j2c::build_direct_grayscale_plan(
                self.codestream,
                &self.header,
                retained_planning_bytes,
                decoder_context,
            );
            decoder_context.set_output_region(None);
            result
        })
    }

    /// Build an adapter RGB direct device plan without materializing host component planes.
    #[doc(hidden)]
    pub fn build_direct_color_plan_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<J2kDirectColorPlan> {
        self.with_packet_cache_retry(|| {
            if !matches!(self.color_space, ColorSpace::RGB) || self.has_alpha {
                return self.refuse_plan_layout(
                    decoder_context,
                    DirectPlanUnsupportedReason::ColorRgbImageWithoutAlpha,
                );
            }

            j2c::build_direct_color_plan(
                self.codestream,
                &self.header,
                decoder_context
                    .operation_control()
                    .baseline(self.retained_planning_bytes()?)?,
                decoder_context,
            )
        })
    }

    /// Build an adapter RGB direct device plan for an output-space region.
    #[doc(hidden)]
    pub fn build_direct_color_plan_region_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        output_region: (u32, u32, u32, u32),
    ) -> Result<J2kDirectColorPlan> {
        self.with_packet_cache_retry(|| {
            if !matches!(self.color_space, ColorSpace::RGB) || self.has_alpha {
                return self.refuse_plan_layout(
                    decoder_context,
                    DirectPlanUnsupportedReason::ColorRgbImageWithoutAlpha,
                );
            }

            let retained_planning_bytes = decoder_context
                .operation_control()
                .baseline(self.retained_planning_bytes()?)?;
            decoder_context.set_output_region(Some(output_region));
            let result = j2c::build_direct_color_plan(
                self.codestream,
                &self.header,
                retained_planning_bytes,
                decoder_context,
            );
            decoder_context.set_output_region(None);
            result
        })
    }
}
