// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k::DeviceDecodePlan;
use j2k_core::{BackendRequest, Downscale, PixelFormat, Rect};

use super::surface::{allocate_cpu_surface, upload_surface};
use super::J2kDecoder;
use super::{MetalDecodeOp, MetalDecodeRequest};
use crate::{routing, Error, MetalBackendSession, Surface};

impl J2kDecoder<'_> {
    pub(super) fn decode_to_cpu_surface(&mut self, fmt: PixelFormat) -> Result<Surface, Error> {
        // The grid the decode writes: smaller than the image area when every
        // component shares one sampling other than (1, 1).
        let dims = DeviceDecodePlan::for_reference_grid(
            self.inner.reference_grid(),
            j2k::DeviceDecodeRequest::Full,
        )?
        .output_dims();
        let (mut out, stride) = allocate_cpu_surface(dims, fmt)?;
        self.inner
            .decode_into_with_scratch(&mut self.pool, &mut out, stride, fmt)?;
        upload_surface(out, dims, fmt, BackendRequest::Cpu)
    }

    pub(super) fn decode_region_to_cpu_surface(
        &mut self,
        fmt: PixelFormat,
        plan: DeviceDecodePlan,
    ) -> Result<Surface, Error> {
        let dims = plan.output_dims();
        let (mut out, stride) = allocate_cpu_surface(dims, fmt)?;
        self.inner
            .decode_region_into(&mut self.pool, &mut out, stride, fmt, plan.source_rect())?;
        upload_surface(out, dims, fmt, BackendRequest::Cpu)
    }

    pub(super) fn decode_scaled_to_cpu_surface(
        &mut self,
        fmt: PixelFormat,
        scale: Downscale,
        plan: DeviceDecodePlan,
    ) -> Result<Surface, Error> {
        let dims = plan.output_dims();
        let (mut out, stride) = allocate_cpu_surface(dims, fmt)?;
        self.inner
            .decode_scaled_into(&mut self.pool, &mut out, stride, fmt, scale)?;
        upload_surface(out, dims, fmt, BackendRequest::Cpu)
    }

    pub(super) fn decode_region_scaled_to_cpu_surface(
        &mut self,
        fmt: PixelFormat,
        roi: Rect,
        scale: Downscale,
        plan: DeviceDecodePlan,
    ) -> Result<Surface, Error> {
        let dims = plan.output_dims();
        let (mut out, stride) = allocate_cpu_surface(dims, fmt)?;
        self.inner
            .decode_region_scaled_into(&mut self.pool, &mut out, stride, fmt, roi, scale)?;
        upload_surface(out, dims, fmt, BackendRequest::Cpu)
    }

    /// Decodes `roi` at `scale` of a multi-tile image a group of tiles at a
    /// time, or returns `None` for an image that doesn't take that route.
    #[cfg(target_os = "macos")]
    fn decode_tiled_region_scaled_to_metal_surface(
        &mut self,
        fmt: PixelFormat,
        roi: Rect,
        scale: Downscale,
        session: Option<&MetalBackendSession>,
    ) -> Result<Option<Surface>, Error> {
        if !self.is_multi_tile() {
            return Ok(None);
        }
        let region = self.output_region(roi, scale)?;
        self.decode_tiled_direct_to_surface(
            super::tiled::TiledRequest {
                fmt,
                scale,
                region: Some(region),
            },
            session,
        )
    }

    #[cfg(target_os = "macos")]
    pub(super) fn output_region(&self, roi: Rect, scale: Downscale) -> Result<Rect, Error> {
        let device_request = if scale == Downscale::None {
            j2k::DeviceDecodeRequest::Region { roi }
        } else {
            j2k::DeviceDecodeRequest::RegionScaled { roi, scale }
        };
        Ok(
            DeviceDecodePlan::for_reference_grid(self.inner.reference_grid(), device_request)?
                .output_rect(),
        )
    }

    #[cfg(target_os = "macos")]
    fn region_with_hooks(
        &mut self,
        fmt: PixelFormat,
        roi: Rect,
        scale: Downscale,
    ) -> Result<Surface, Error> {
        let output = self.output_region(roi, scale)?;
        let image = super::direct_paths::strict_image_at_scale(
            self.bytes,
            &mut self.strict_fallback,
            scale,
        )?;
        crate::engine::decode_image_region_to_surface(image, &mut self.native_context, fmt, output)
    }

    #[cfg(target_os = "macos")]
    fn decode_region_scaled_to_metal_surface(
        &mut self,
        fmt: PixelFormat,
        roi: Rect,
        scale: Downscale,
    ) -> Result<Surface, Error> {
        if let Some(surface) =
            self.decode_tiled_region_scaled_to_metal_surface(fmt, roi, scale, None)?
        {
            return Ok(surface);
        }
        if let Some(surface) = crate::hybrid::decode_region_scaled_direct_to_surface(
            super::RegionSource::Decoder(self),
            fmt,
            roi,
            scale,
        )? {
            return Ok(surface);
        }
        self.region_with_hooks(fmt, roi, scale)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn decode_region_scaled_to_metal_surface_with_session(
        &mut self,
        fmt: PixelFormat,
        roi: Rect,
        scale: Downscale,
        session: &MetalBackendSession,
    ) -> Result<Surface, Error> {
        if let Some(surface) = crate::engine::with_runtime_for_session(session, |_| {
            self.decode_tiled_region_scaled_to_metal_surface(fmt, roi, scale, Some(session))
        })? {
            return Ok(surface);
        }
        if let Some(surface) = crate::hybrid::decode_region_scaled_direct_to_surface_with_session(
            super::RegionSource::Decoder(self),
            fmt,
            roi,
            scale,
            session,
        )? {
            return Ok(surface);
        }
        crate::engine::with_runtime_for_session(session, |_| {
            self.region_with_hooks(fmt, roi, scale)
        })
    }

    /// Direct plans require untagged RGB. Use the native hooks and the
    /// request's already computed output rectangle for an equivalent ICC profile.
    #[cfg(target_os = "macos")]
    fn decode_tagged_rgb(
        &mut self,
        plan: DeviceDecodePlan,
        output: Srgb8Output,
        session: Option<&MetalBackendSession>,
    ) -> Result<Surface, Error> {
        let image = super::direct_paths::strict_image_at_scale(
            self.bytes,
            &mut self.strict_fallback,
            plan.scale(),
        )?;
        let mut decode = || {
            crate::engine::decode_tagged_rgb_region(
                image,
                &mut self.native_context,
                plan.output_rect(),
                output,
            )
        };
        match session {
            Some(session) => crate::engine::with_runtime_for_session(session, |_| decode()),
            None => decode(),
        }
    }

    /// Rejects a Metal decode into `fmt` that the CPU decoder rejects for the
    /// image's component precisions or colour space, with the CPU's error,
    /// before any Metal work. An image of many components would otherwise
    /// decode every one of them on the GPU before the final pack refuses
    /// them, and 16-bit output of components of different precisions would
    /// succeed where the CPU refuses it.
    #[cfg(target_os = "macos")]
    fn check_output_layout(&mut self, fmt: PixelFormat) -> Result<Option<Srgb8Output>, Error> {
        if let Some(source) = self.inner.cached_device_source(Downscale::None) {
            if fmt.bytes_per_sample() == 2 {
                super::plan_source::plan_result(source.validate_samples())?
                    .map_err(cpu_native_error)?;
            }
            return check_color_layout(
                fmt,
                source.is_gray(),
                source.is_rgb(),
                source.rgb_profile(),
            );
        }
        let image = super::direct_paths::strict_image(self.bytes, &mut self.strict_fallback)?;
        check_cpu_output_layout(image, fmt)
    }

    /// Whether this image's header doesn't prove the device's `f32`
    /// reversible transforms exact (see
    /// [`routing::reversible_transforms_proven_exact`]): automatic selection
    /// keeps it on the CPU, and explicit Metal rejects it. An image that
    /// doesn't parse counts as proven, so that its route reports the error.
    #[cfg(target_os = "macos")]
    pub(super) fn transforms_not_proven_exact(&mut self) -> bool {
        if let Some(source) = self.inner.cached_device_source(Downscale::None) {
            return source.transforms_fit_f32().is_ok_and(|proven| !proven);
        }
        super::direct_paths::strict_image(self.bytes, &mut self.strict_fallback).is_ok_and(
            |image| routing::reversible_transforms_proven_exact(image).is_ok_and(|proven| !proven),
        )
    }

    pub(crate) fn decode_op_to_surface_impl(
        &mut self,
        request: MetalDecodeRequest,
    ) -> Result<Surface, Error> {
        self.decode_op_to_surface_impl_with_session(request, None)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "backend selection, supplied-session execution and permitted fallback stay in one route decision"
    )]
    pub(super) fn decode_op_to_surface_impl_with_session(
        &mut self,
        request: MetalDecodeRequest,
        session: Option<&MetalBackendSession>,
    ) -> Result<Surface, Error> {
        #[cfg(not(target_os = "macos"))]
        let _ = session;
        let plan = DeviceDecodePlan::for_reference_grid(
            self.inner.reference_grid(),
            request.op.device_request(),
        )?;

        // The routing measurements cover single-tile codestreams only, so
        // `Auto` keeps multi-tile RGB8 and half-size decodes on the CPU.
        #[cfg(target_os = "macos")]
        let single_tile = self
            .inner
            .info()
            .tile_layout
            .is_some_and(|grid| grid.tiles_x == 1 && grid.tiles_y == 1);
        #[cfg(target_os = "macos")]
        let selected = match request.op {
            MetalDecodeOp::Full
                if request.backend == BackendRequest::Auto
                    && (request.fmt != PixelFormat::Rgb8 || single_tile)
                    && self
                        .routing_info
                        .is_some_and(|(transfer_syntax, payload_kind)| {
                            routing::auto_full_decode_uses_metal(
                                plan.output_dims(),
                                self.inner.info().components,
                                request.fmt,
                                transfer_syntax,
                                payload_kind,
                            )
                        }) =>
            {
                BackendRequest::Metal
            }
            MetalDecodeOp::Scaled(scale)
                if request.backend == BackendRequest::Auto
                    && single_tile
                    && self
                        .routing_info
                        .is_some_and(|(transfer_syntax, payload_kind)| {
                            routing::auto_scaled_decode_uses_metal(
                                plan.output_dims(),
                                self.inner.info().components,
                                request.fmt,
                                transfer_syntax,
                                payload_kind,
                                scale,
                            )
                        }) =>
            {
                BackendRequest::Metal
            }
            _ => request.backend,
        };
        #[cfg(not(target_os = "macos"))]
        let selected = request.backend;
        // Metal declines components wider than it decodes exactly: Auto stays
        // on the CPU despite the promotion above, and explicit Metal is
        // rejected.
        let max_precision = self.inner.info().bit_depth;
        let selected = if request.backend == BackendRequest::Auto
            && max_precision > routing::MAX_METAL_DECODE_PRECISION
        {
            BackendRequest::Auto
        } else {
            selected
        };
        let route = routing::decide_route_for_precision(selected, request.fmt, max_precision);
        if let Some(error) = routing::decision_error(route) {
            return Err(error);
        }
        #[cfg(target_os = "macos")]
        if route == routing::RouteDecision::MetalKernel {
            require_samples(plan.output_rect())?;
        }
        #[cfg(target_os = "macos")]
        let srgb = if route == routing::RouteDecision::MetalKernel {
            self.check_output_layout(request.fmt)?
        } else {
            None
        };

        #[cfg(not(target_os = "macos"))]
        let srgb = None::<()>;
        let mut decode = |route| match (route, session, srgb) {
            (routing::RouteDecision::CpuHost, _, _) => match request.op {
                MetalDecodeOp::Full => self.decode_to_cpu_surface(request.fmt),
                MetalDecodeOp::Region(_) => self.decode_region_to_cpu_surface(request.fmt, plan),
                MetalDecodeOp::Scaled(scale) => {
                    self.decode_scaled_to_cpu_surface(request.fmt, scale, plan)
                }
                MetalDecodeOp::RegionScaled { scale, .. } => self
                    .decode_region_scaled_to_cpu_surface(
                        request.fmt,
                        plan.source_rect(),
                        scale,
                        plan,
                    ),
            },
            #[cfg(target_os = "macos")]
            (routing::RouteDecision::MetalKernel, session, Some(output)) => {
                self.decode_tagged_rgb(plan, output, session)
            }
            #[cfg(target_os = "macos")]
            (routing::RouteDecision::MetalKernel, Some(session), None) => match request.op {
                MetalDecodeOp::Full => crate::engine::with_runtime_for_session(session, |_| {
                    self.decode_direct_to_surface_with_session(request.fmt, session)?
                        .map_or_else(
                            || {
                                self.decode_full_to_metal_surface_with_device(
                                    request.fmt,
                                    session.device_handle(),
                                )
                            },
                            Ok,
                        )
                }),
                MetalDecodeOp::Region(_) => self
                    .decode_region_scaled_to_metal_surface_with_session(
                        request.fmt,
                        plan.source_rect(),
                        Downscale::None,
                        session,
                    ),
                MetalDecodeOp::Scaled(scale) | MetalDecodeOp::RegionScaled { scale, .. } => self
                    .decode_region_scaled_to_metal_surface_with_session(
                        request.fmt,
                        plan.source_rect(),
                        scale,
                        session,
                    ),
            },
            #[cfg(target_os = "macos")]
            (routing::RouteDecision::MetalKernel, None, None) => match request.op {
                MetalDecodeOp::Full => self
                    .decode_direct_to_surface(request.fmt)?
                    .map_or_else(|| self.decode_full_to_metal_surface(request.fmt), Ok),
                MetalDecodeOp::Region(_) => self.decode_region_scaled_to_metal_surface(
                    request.fmt,
                    plan.source_rect(),
                    Downscale::None,
                ),
                MetalDecodeOp::Scaled(scale) | MetalDecodeOp::RegionScaled { scale, .. } => self
                    .decode_region_scaled_to_metal_surface(request.fmt, plan.source_rect(), scale),
            },
            (
                routing::RouteDecision::RejectExplicitMetal { .. }
                | routing::RouteDecision::RejectUnsupportedBackend { .. },
                _,
                _,
            ) => {
                unreachable!("handled by decision_error")
            }
            #[cfg(not(target_os = "macos"))]
            (routing::RouteDecision::MetalUnavailable, _, _) => {
                unreachable!("handled by decision_error")
            }
        };
        let result = decode(route);
        // The plan already parsed the tile headers. Route only this precise
        // refusal back to the CPU, without parsing every good input twice.
        #[cfg(target_os = "macos")]
        if request.backend == BackendRequest::Auto
            && route == routing::RouteDecision::MetalKernel
            && result.as_ref().is_err_and(routing::needs_integer_decode)
        {
            return decode(routing::RouteDecision::CpuHost);
        }
        result
    }
}

/// Rejects a request whose `output` holds no sample of the grid decodes
/// write, such as one column between two sampled columns of an image whose
/// components all share one subsampling, with the CPU decoder's error and
/// before any Metal work.
#[cfg(target_os = "macos")]
pub(crate) fn require_samples(output: Rect) -> Result<(), Error> {
    if output.w == 0 || output.h == 0 {
        return Err(Error::Decode(
            j2k_core::Unsupported {
                what: "region has no samples at the requested reduction",
            }
            .into(),
        ));
    }
    Ok(())
}

/// Proof that this request can pack its ICC-tagged samples unchanged.
/// Only the CPU decoder's equivalence test can produce it.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(crate) struct Srgb8Output(PixelFormat);

#[cfg(target_os = "macos")]
impl Srgb8Output {
    pub(crate) const fn format(self) -> PixelFormat {
        self.0
    }
}

#[cfg(target_os = "macos")]
fn check_color_layout(
    fmt: PixelFormat,
    opaque_gray: bool,
    rgb: bool,
    rgb_profile: Option<&[u8]>,
) -> Result<Option<Srgb8Output>, Error> {
    match fmt {
        PixelFormat::Gray8 | PixelFormat::Gray16 if opaque_gray => Ok(None),
        PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Rgb16 | PixelFormat::Rgba16
            if rgb =>
        {
            Ok(None)
        }
        PixelFormat::Rgb8 | PixelFormat::Rgba8
            if rgb_profile.is_some_and(j2k::is_srgb_equivalent_icc_profile) =>
        {
            Ok(Some(Srgb8Output(fmt)))
        }
        _ => Err(unmappable_layout_error(fmt)),
    }
}

/// The CPU decoder's error for an image whose colour space it can't write
/// in `fmt`.
#[cfg(target_os = "macos")]
fn unmappable_layout_error(fmt: PixelFormat) -> Error {
    let what = if fmt.bytes_per_sample() == 2 {
        "backend color space cannot be mapped to requested 16-bit pixel format"
    } else {
        "backend color space cannot be mapped to requested 8-bit pixel format"
    };
    Error::Decode(j2k_core::Unsupported { what }.into())
}

/// A native decode error as the CPU decoder reports an unsupported one.
#[cfg(target_os = "macos")]
fn cpu_native_error(error: j2k_native::DecodeError) -> Error {
    match error.classify() {
        j2k_native::DecodeErrorClass::Unsupported { what } => {
            Error::Decode(j2k_core::Unsupported { what }.into())
        }
        _ => crate::error::native_decode_error(error),
    }
}

/// The CPU decoder's rejection of `image` decoded into `fmt`, if it rejects
/// it for its component precisions or colour space.
#[cfg(target_os = "macos")]
fn check_cpu_output_layout(
    image: &j2k_native::Image<'_>,
    fmt: PixelFormat,
) -> Result<Option<Srgb8Output>, Error> {
    if fmt.bytes_per_sample() == 2 {
        // The CPU writes 16-bit output from the native interleaved samples,
        // which need one precision for every component.
        image
            .validate_region_sample_layout(false)
            .map_err(cpu_native_error)?;
    }
    let color = image.color_space();
    check_color_layout(
        fmt,
        matches!(color, j2k_native::ColorSpace::Gray) && !image.has_alpha(),
        matches!(color, j2k_native::ColorSpace::RGB),
        match color {
            j2k_native::ColorSpace::Icc {
                num_channels: 3,
                profile,
            } => Some(profile),
            _ => None,
        },
    )
}

/// Whether a Metal decode of `input` into `fmt` fails the check of
/// [`J2kDecoder::check_output_layout`], or `input` doesn't parse. The grouped
/// tile-batch routes don't make that check, so such a request decodes on its
/// own route.
#[cfg(target_os = "macos")]
pub(crate) fn output_layout_is_rejected(input: &[u8], fmt: PixelFormat) -> bool {
    j2k_native::Image::new(input, &j2k_native::DecodeSettings::default())
        .map_or(true, |image| check_cpu_output_layout(&image, fmt).is_err())
}
