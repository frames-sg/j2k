// SPDX-License-Identifier: MIT OR Apache-2.0

//! Device planning from the decoder's already validated image at the requested reduction.

use super::J2kDecoder;
use crate::{DecodeSettings, NativeBackendError};
use j2k_core::{Downscale, Rect};
use j2k_native::{ColorSpace, DecoderContext, TileOperation};
use j2k_types::{J2kDirectColorPlan, J2kDirectGrayscalePlan, J2kReferencedHtj2kPlan};

/// A short-lived borrow of the image backing a strict decoder. Adapters
/// receive shared plan types and never own the private codec state.
#[doc(hidden)]
pub struct DevicePlanSource<'s, 'a> {
    image: TileOperation<'s, 'a>,
    context: &'s mut DecoderContext<'a>,
}

impl<'a> J2kDecoder<'a> {
    /// Borrow a strict, complete image at exactly the requested reduction.
    /// A miss leaves the current CPU image and its workspace intact.
    #[doc(hidden)]
    pub fn cached_device_source(&mut self, scale: Downscale) -> Option<DevicePlanSource<'_, 'a>> {
        if self.settings != DecodeSettings::strict()
            || u32::from(self.image_reduction_levels) != scale.denominator().trailing_zeros()
        {
            return None;
        }
        Some(DevicePlanSource {
            image: self.image.as_mut()?.tile_operation(),
            context: &mut self.native_context,
        })
    }
}

impl DevicePlanSource<'_, '_> {
    /// Actual retained bytes to charge to the adapter's planning budget.
    pub fn retained_bytes(&self) -> Result<usize, NativeBackendError> {
        self.image
            .retained_allocation_bytes()
            .map_err(NativeBackendError::decode)
    }

    /// Whether every reversible transform is exact on a floating-point device.
    pub fn transforms_fit_f32(&self) -> Result<bool, NativeBackendError> {
        self.image
            .reversible_transforms_fit_f32()
            .map_err(NativeBackendError::decode)
    }

    /// Whether the main coding default selects HT code blocks.
    #[must_use]
    pub fn uses_ht_blocks(&self) -> bool {
        self.image.uses_high_throughput_block_coding()
    }

    /// Whether the decoder resolves the source color space to RGB.
    #[must_use]
    pub fn is_rgb(&self) -> bool {
        matches!(self.image.color_space(), ColorSpace::RGB)
    }

    /// Whether decoding produces an alpha channel.
    #[must_use]
    pub fn has_alpha(&self) -> bool {
        self.image.has_alpha()
    }

    /// Whether the source is single-channel grayscale.
    #[must_use]
    pub fn is_gray(&self) -> bool {
        matches!(self.image.color_space(), ColorSpace::Gray) && !self.image.has_alpha()
    }

    /// Three-channel ICC profile, borrowed for the packed-output check.
    #[must_use]
    pub fn rgb_profile(&self) -> Option<&[u8]> {
        match self.image.color_space() {
            ColorSpace::Icc {
                profile,
                num_channels: 3,
            } => Some(profile),
            _ => None,
        }
    }

    /// Verify the component precisions before interleaved device output.
    pub fn validate_samples(&self) -> Result<(), NativeBackendError> {
        self.image
            .validate_region_sample_layout(false)
            .map_err(NativeBackendError::decode)
    }

    /// Output dimensions at this reduction.
    #[must_use]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.image.width(), self.image.height())
    }

    /// The output rectangles of the image's tiles at this resolution.
    pub fn tile_rects(&self) -> Result<Vec<(u32, u32, u32, u32)>, NativeBackendError> {
        self.image
            .output_tile_rects()
            .map_err(NativeBackendError::decode)
    }

    /// Plan classic code blocks as ranges into the original input.
    pub fn referenced_classic(
        &mut self,
        region: (u32, u32, u32, u32),
    ) -> Result<j2k_types::J2kReferencedClassicPlan, NativeBackendError> {
        if self.image.tile_count() > 1 {
            self.image
                .prepare_groups(self.context)
                .map_err(NativeBackendError::decode)?;
        }
        self.image
            .build_referenced_classic_plan_region_with_context(self.context, region)
            .map_err(NativeBackendError::decode)
    }

    /// Plan a grayscale image or output region.
    pub fn grayscale(
        &mut self,
        roi: Option<Rect>,
    ) -> Result<J2kDirectGrayscalePlan, NativeBackendError> {
        match roi {
            Some(r) => self.image.build_direct_grayscale_plan_region_with_context(
                self.context,
                (r.x, r.y, r.w, r.h),
            ),
            None => self
                .image
                .build_direct_grayscale_plan_with_context(self.context),
        }
        .map_err(NativeBackendError::decode)
    }

    /// Plan an RGB image or output region.
    pub fn color(&mut self, roi: Option<Rect>) -> Result<J2kDirectColorPlan, NativeBackendError> {
        match roi {
            Some(r) => self
                .image
                .build_direct_color_plan_region_with_context(self.context, (r.x, r.y, r.w, r.h)),
            None => self
                .image
                .build_direct_color_plan_with_context(self.context),
        }
        .map_err(NativeBackendError::decode)
    }

    /// Plan RGB components on their own sampling grids.
    pub fn sampled_color(
        &mut self,
    ) -> Result<(J2kDirectColorPlan, [(u8, u8); 3]), NativeBackendError> {
        self.image
            .build_component_grid_color_plan_with_context(self.context)
            .map_err(NativeBackendError::decode)
    }

    /// Plan HT code blocks as ranges into the original input.
    pub fn referenced_ht(
        &mut self,
        region: (u32, u32, u32, u32),
    ) -> Result<J2kReferencedHtj2kPlan, NativeBackendError> {
        if self.image.tile_count() > 1 {
            self.image
                .prepare_groups(self.context)
                .map_err(NativeBackendError::decode)?;
        }
        self.image
            .build_referenced_htj2k_plan_region_with_context(self.context, region)
            .map_err(NativeBackendError::decode)
    }
}
