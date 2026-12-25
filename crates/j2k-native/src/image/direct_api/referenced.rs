// SPDX-License-Identifier: MIT OR Apache-2.0

//! Referenced HTJ2K and classic plans whose compressed payloads remain in
//! caller-owned input.

use crate::j2c;
use crate::{
    ColorSpace, DecoderContext, DirectPlanUnsupportedReason, J2kReferencedClassicPlan,
    J2kReferencedHtj2kPlan, Result,
};

use super::super::Image;

impl<'a> Image<'a> {
    /// Build owned execution geometry whose classic compressed payload fragments
    /// are ranges into this image's borrowed encoded input rather than copied buffers.
    #[doc(hidden)]
    pub fn build_referenced_classic_plan_region_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        output_region: (u32, u32, u32, u32),
    ) -> Result<J2kReferencedClassicPlan> {
        self.with_referenced_plan(decoder_context, output_region, |input, ctx| {
            input.classic(ctx)
        })
    }

    /// Build owned execution geometry whose HT compressed payloads are ranges
    /// into this image's borrowed raw codestream rather than copied buffers.
    #[doc(hidden)]
    pub fn build_referenced_htj2k_plan_region_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        output_region: (u32, u32, u32, u32),
    ) -> Result<J2kReferencedHtj2kPlan> {
        self.with_referenced_plan(decoder_context, output_region, |input, ctx| {
            input.htj2k(ctx)
        })
    }

    fn with_referenced_plan<T>(
        &self,
        ctx: &mut DecoderContext<'a>,
        output_region: (u32, u32, u32, u32),
        build: impl Fn(j2c::BlocksInFileRequest<'_, 'a>, &mut DecoderContext<'a>) -> Result<T>,
    ) -> Result<T> {
        self.with_packet_cache_retry(|| {
            let layout = self.referenced_layout()?;
            let retained_image_bytes = ctx
                .operation_control()
                .baseline(self.retained_planning_bytes()?)?;
            ctx.set_output_region(Some(output_region));
            let result = build(
                j2c::BlocksInFileRequest {
                    codestream_bytes: self.tile_part_bytes,
                    file_bytes: self.file_bytes,
                    main_header: &self.main_header,
                    memory_held: retained_image_bytes,
                    plan_kind: layout,
                },
                ctx,
            );
            ctx.set_output_region(None);
            result
        })
    }
}

impl Image<'_> {
    fn referenced_layout(&self) -> Result<j2c::ReferencedLayout> {
        match (&self.colour_space, self.last_channel_alpha) {
            (ColorSpace::Gray, false) => return Ok(j2c::ReferencedLayout::Grayscale),
            (ColorSpace::RGB, false) => return Ok(j2c::ReferencedLayout::Rgb),
            (ColorSpace::RGB, true) => return Ok(j2c::ReferencedLayout::Rgba),
            _ => {}
        }
        let reason = if self.last_channel_alpha {
            DirectPlanUnsupportedReason::RgbaRgbImageWithAlpha
        } else {
            DirectPlanUnsupportedReason::ColorRgbImageWithoutAlpha
        };
        self.refuse_plan_layout(reason)
    }
}
