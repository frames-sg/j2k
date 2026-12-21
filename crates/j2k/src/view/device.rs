// SPDX-License-Identifier: MIT OR Apache-2.0

//! Device planning from the decoder's already validated image at the requested reduction.

use super::J2kDecoder;
use crate::{DecodeSettings, NativeBackendError};
use j2k_core::{Downscale, Rect};
use j2k_native::{DecoderContext, Image};
use j2k_types::{J2kDirectColorPlan, J2kDirectGrayscalePlan};

/// A short-lived borrow of the image backing a strict decoder. Adapters
/// receive shared plan types and never own the private codec state.
#[doc(hidden)]
pub struct DevicePlanSource<'s, 'a> {
    image: &'s Image<'a>,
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
            image: self.image.as_ref()?,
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

    /// Output dimensions at this reduction.
    #[must_use]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.image.width(), self.image.height())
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
}
