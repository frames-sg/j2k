// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-image planning. The CPU decoder lends a matching, strict image.
//! Reduced, separately budgeted and batch images keep their own parse.

use crate::Error;
use j2k_native::{DecoderContext, Image};

pub(super) enum PlanSource<'s, 'a> {
    Shared {
        source: j2k::DevicePlanSource<'s, 'a>,
        hooks: &'s mut Option<Image<'a>>,
        context: &'s mut DecoderContext<'a>,
    },
    Separate(&'s Image<'a>, &'s mut DecoderContext<'a>),
}

/// Preserve native decline and exactness classifications at the adapter boundary.
pub(super) fn plan_result<T>(
    result: Result<T, j2k::NativeBackendError>,
) -> Result<j2k_native::Result<T>, Error> {
    use std::error::Error as _;
    match result {
        Ok(plan) => Ok(Ok(plan)),
        Err(error) => match error
            .source()
            .and_then(|source| source.downcast_ref::<j2k_native::DecodeError>())
        {
            Some(source) => Ok(Err(*source)),
            None => Err(Error::Decode(j2k::J2kError::NativeDecode {
                context: "device planning failed",
                source: error,
            })),
        },
    }
}

impl<'s, 'a> PlanSource<'s, 'a> {
    pub(super) fn full(
        decoder: &'s mut j2k::J2kDecoder<'a>,
        bytes: &'a [u8],
        hooks: &'s mut Option<Image<'a>>,
        context: &'s mut DecoderContext<'a>,
    ) -> Result<Self, Error> {
        match decoder.cached_device_source(j2k_core::Downscale::None) {
            Some(source) => Ok(Self::Shared {
                source,
                hooks,
                context,
            }),
            None => Ok(Self::Separate(
                super::direct_paths::strict_image(bytes, hooks)?,
                context,
            )),
        }
    }

    pub(super) fn for_hooks(
        &mut self,
        bytes: &'a [u8],
    ) -> Result<(&Image<'a>, &mut DecoderContext<'a>), Error> {
        match self {
            Self::Shared { hooks, context, .. } => {
                Ok((super::direct_paths::strict_image(bytes, hooks)?, context))
            }
            Self::Separate(image, context) => Ok((image, context)),
        }
    }

    pub(super) fn opaque_gray(&self) -> bool {
        match self {
            Self::Shared { source, .. } => source.is_gray(),
            Self::Separate(image, _) => {
                matches!(image.color_space(), j2k_native::ColorSpace::Gray) && !image.has_alpha()
            }
        }
    }

    pub(super) fn tile_rects(&self) -> Result<Vec<(u32, u32, u32, u32)>, Error> {
        match self {
            Self::Shared { source, .. } => plan_result(source.tile_rects())?,
            Self::Separate(image, _) => image.output_tile_rects(),
        }
        .map_err(crate::error::native_decode_error)
    }

    pub(super) fn referenced_classic(
        &mut self,
        region: (u32, u32, u32, u32),
    ) -> Result<j2k_native::Result<j2k_native::J2kReferencedClassicPlan>, Error> {
        match self {
            Self::Shared { source, .. } => plan_result(source.referenced_classic(region)),
            Self::Separate(image, ctx) => {
                Ok(image.build_referenced_classic_plan_region_with_context(ctx, region))
            }
        }
    }

    pub(super) fn uses_ht_blocks(&self) -> bool {
        match self {
            Self::Shared { source, .. } => source.uses_ht_blocks(),
            Self::Separate(image, _) => image.uses_high_throughput_block_coding(),
        }
    }

    pub(super) fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Shared { source, .. } => source.dimensions(),
            Self::Separate(image, _) => (image.width(), image.height()),
        }
    }

    pub(super) fn opaque_rgb(&self) -> bool {
        match self {
            Self::Shared { source, .. } => source.is_rgb() && !source.has_alpha(),
            Self::Separate(image, _) => {
                matches!(image.color_space(), j2k_native::ColorSpace::RGB) && !image.has_alpha()
            }
        }
    }

    pub(super) fn referenced_ht(
        &mut self,
        region: (u32, u32, u32, u32),
    ) -> Result<j2k_native::Result<j2k_native::J2kReferencedHtj2kPlan>, Error> {
        match self {
            Self::Shared { source, .. } => plan_result(source.referenced_ht(region)),
            Self::Separate(image, ctx) => {
                Ok(image.build_referenced_htj2k_plan_region_with_context(ctx, region))
            }
        }
    }
}
