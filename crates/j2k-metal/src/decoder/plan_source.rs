// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-image planning. The CPU decoder lends a matching, strict image.
//! Reduced, separately budgeted and batch images keep their own parse.

use crate::Error;
use j2k_core::{Downscale, Rect};
use j2k_native::{DecoderContext, Image};

pub(crate) enum PlanSource<'s, 'a> {
    Shared {
        source: j2k::DevicePlanSource<'s, 'a>,
        hooks: &'s mut Option<(Downscale, Image<'a>)>,
        context: &'s mut DecoderContext<'a>,
        scale: Downscale,
    },
    Separate(
        j2k_native::TileOperation<'s, 'a>,
        &'s mut DecoderContext<'a>,
    ),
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
        hooks: &'s mut Option<(Downscale, Image<'a>)>,
        context: &'s mut DecoderContext<'a>,
    ) -> Result<Self, Error> {
        Self::at_scale(decoder, bytes, hooks, context, Downscale::None)
    }

    pub(super) fn at_scale(
        decoder: &'s mut j2k::J2kDecoder<'a>,
        bytes: &'a [u8],
        hooks: &'s mut Option<(Downscale, Image<'a>)>,
        context: &'s mut DecoderContext<'a>,
        scale: Downscale,
    ) -> Result<Self, Error> {
        match decoder.cached_device_source(scale) {
            Some(source) => Ok(Self::Shared {
                source,
                hooks,
                context,
                scale,
            }),
            None => Ok(Self::Separate(
                super::direct_paths::strict_image_at_scale(bytes, hooks, scale)?.tile_operation(),
                context,
            )),
        }
    }

    pub(super) fn for_hooks(
        &mut self,
        bytes: &'a [u8],
    ) -> Result<(&Image<'a>, &mut DecoderContext<'a>), Error> {
        match self {
            Self::Shared {
                hooks,
                context,
                scale,
                ..
            } => Ok((
                super::direct_paths::strict_image_at_scale(bytes, hooks, *scale)?,
                context,
            )),
            Self::Separate(image, context) => Ok((image, context)),
        }
    }

    pub(crate) fn color(
        &mut self,
        roi: Option<Rect>,
    ) -> Result<j2k_native::Result<j2k_native::J2kDirectColorPlan>, Error> {
        match self {
            Self::Shared { source, .. } => plan_result(source.color(roi)),
            Self::Separate(image, context) => Ok(match roi {
                Some(r) => {
                    image.build_direct_color_plan_region_with_context(context, (r.x, r.y, r.w, r.h))
                }
                None => image.build_direct_color_plan_with_context(context),
            }),
        }
    }

    pub(crate) fn grayscale(
        &mut self,
        roi: Option<Rect>,
    ) -> Result<j2k_native::Result<j2k_native::J2kDirectGrayscalePlan>, Error> {
        match self {
            Self::Shared { source, .. } => plan_result(source.grayscale(roi)),
            Self::Separate(image, context) => Ok(match roi {
                Some(r) => image
                    .build_direct_grayscale_plan_region_with_context(context, (r.x, r.y, r.w, r.h)),
                None => image.build_direct_grayscale_plan_with_context(context),
            }),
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
                if image.tile_count() > 1 {
                    image
                        .prepare_groups(ctx)
                        .map_err(crate::error::native_decode_error)?;
                }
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
                if image.tile_count() > 1 {
                    image
                        .prepare_groups(ctx)
                        .map_err(crate::error::native_decode_error)?;
                }
                Ok(image.build_referenced_htj2k_plan_region_with_context(ctx, region))
            }
        }
    }
}

/// Resolve only on a plan-cache miss. Standalone batch items have no
/// decoder to borrow. Single-image requests already have a reference grid.
pub(crate) enum RegionSource<'s, 'a> {
    Decoder(&'s mut super::J2kDecoder<'a>),
    Bytes(&'a [u8]),
}

impl<'a> RegionSource<'_, 'a> {
    pub(crate) fn bytes(&self) -> &'a [u8] {
        match self {
            Self::Decoder(d) => d.bytes,
            Self::Bytes(bytes) => bytes,
        }
    }

    pub(crate) fn build<T>(
        self,
        roi: Rect,
        scale: Downscale,
        f: impl FnOnce(&mut PlanSource<'_, 'a>, Rect) -> Result<T, Error>,
    ) -> Result<T, Error> {
        match self {
            Self::Decoder(d) => {
                let rect = d.output_region(roi, scale)?;
                let mut source = PlanSource::at_scale(
                    &mut d.inner,
                    d.bytes,
                    &mut d.strict_fallback,
                    &mut d.native_context,
                    scale,
                )?;
                f(&mut source, rect)
            }
            Self::Bytes(bytes) => {
                let (mut image, rect) = crate::engine::reduced_image_and_region(bytes, roi, scale)?;
                let mut context = DecoderContext::default();
                let mut source = PlanSource::Separate(image.tile_operation(), &mut context);
                f(&mut source, rect)
            }
        }
    }
}
