// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_core::{BackendRequest, PixelFormat};

use crate::Error;

use super::{
    availability::metal_is_compiled,
    eligibility::supports_metal_format,
    rejection::{unsupported_metal_format, ExplicitMetalRejection},
    telemetry,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RouteDecision {
    CpuHost,
    #[cfg(target_os = "macos")]
    MetalKernel,
    RejectExplicitMetal {
        reason: ExplicitMetalRejection,
    },
    RejectUnsupportedBackend {
        request: BackendRequest,
    },
    #[cfg(not(target_os = "macos"))]
    MetalUnavailable,
}

/// The widest component precision Metal decodes. The transforms and stores
/// run in f32, which holds every integer only below 2^24, and the 5/3 and
/// RCT sums of wider planes leave that range; the output scales also assume
/// samples of at most 16 bits.
pub(crate) const MAX_METAL_DECODE_PRECISION: u8 = 16;

/// Whether a codestream has a component wider than Metal decodes.
pub(crate) fn exceeds_metal_decode_precision(bytes: &[u8]) -> bool {
    j2k::J2kDecoder::inspect_support(bytes).is_ok_and(|support| {
        support
            .components
            .iter()
            .any(|component| component.bit_depth > MAX_METAL_DECODE_PRECISION)
    })
}

/// [`decide_route`] for an image whose widest component has
/// `max_precision` bits: Metal declines planes wider than
/// [`MAX_METAL_DECODE_PRECISION`], rejecting an explicit Metal request and
/// leaving Auto on the CPU.
pub(crate) fn decide_route_for_precision(
    backend: BackendRequest,
    fmt: PixelFormat,
    max_precision: u8,
) -> RouteDecision {
    if max_precision <= MAX_METAL_DECODE_PRECISION || backend != BackendRequest::Metal {
        return decide_route(backend, fmt);
    }
    let decision = RouteDecision::RejectExplicitMetal {
        reason: ExplicitMetalRejection::PrecisionAboveSixteen,
    };
    telemetry::observe(backend, fmt, decision);
    decision
}

pub(crate) fn decide_route(backend: BackendRequest, fmt: PixelFormat) -> RouteDecision {
    let decision = match backend {
        BackendRequest::Cpu | BackendRequest::Auto => RouteDecision::CpuHost,
        BackendRequest::Metal if !supports_metal_format(fmt) => {
            RouteDecision::RejectExplicitMetal {
                reason: unsupported_metal_format(fmt),
            }
        }
        BackendRequest::Metal if metal_is_compiled() => {
            #[cfg(target_os = "macos")]
            {
                RouteDecision::MetalKernel
            }
            #[cfg(not(target_os = "macos"))]
            unreachable!("compile-time availability must match the target")
        }
        BackendRequest::Metal => {
            #[cfg(not(target_os = "macos"))]
            {
                RouteDecision::MetalUnavailable
            }
            #[cfg(target_os = "macos")]
            unreachable!("compile-time availability must match the target")
        }
        BackendRequest::Cuda => RouteDecision::RejectUnsupportedBackend {
            request: BackendRequest::Cuda,
        },
    };
    telemetry::observe(backend, fmt, decision);
    decision
}

/// The capability rejection for a component wider than
/// [`MAX_METAL_DECODE_PRECISION`].
#[cfg(target_os = "macos")]
pub(crate) fn precision_rejection() -> Error {
    ExplicitMetalRejection::PrecisionAboveSixteen.error()
}

/// What `j2k_native` plan builders refuse a reversible stream with when its
/// header doesn't prove the `f32` 5/3 and colour transforms exact: the
/// image decoder then decodes it with integers, or checks its decoded
/// coefficients, and the device transforms would return other samples.
/// The native error carries it as an unsupported feature, which is not a
/// `DirectPlanUnsupported` reason to try another route.
#[cfg(any(test, target_os = "macos"))]
const NATIVE_PLAN_TRANSFORMS_NOT_EXACT: &str =
    "reversible transform values may exceed 2^24; the f32 plan transforms are not exact for this stream";

/// Whether `error` is a native plan builder's refusal of a stream whose
/// `f32` reversible transforms its header doesn't prove exact.
#[cfg(any(test, target_os = "macos"))]
pub(crate) fn is_native_transforms_not_exact(error: &j2k_native::DecodeError) -> bool {
    matches!(
        error,
        j2k_native::DecodeError::Decoding(j2k_native::DecodingError::UnsupportedFeature(what))
            if *what == NATIVE_PLAN_TRANSFORMS_NOT_EXACT
    )
}

#[cfg(any(test, target_os = "macos"))]
const INEXACT_TRANSFORM_REASON: &str = "J2K Metal decode: reversible transform values may exceed 2^24; the device transforms are not exact for this stream";

/// The capability rejection of an explicit Metal decode of a reversible
/// stream whose header doesn't prove the device's `f32` transforms exact.
#[cfg(any(test, target_os = "macos"))]
pub(crate) fn reversible_transforms_rejection() -> Error {
    Error::capability_rejected(j2k_core::CapabilityRejection::unsupported_bit_depth(
        INEXACT_TRANSFORM_REASON,
    ))
}

/// Only a refusal before GPU execution can select CPU decoding in Auto.
#[cfg(target_os = "macos")]
pub(crate) fn needs_integer_decode(error: &Error) -> bool {
    matches!(error, Error::UnsupportedMetalRequest { reason } if *reason == INEXACT_TRANSFORM_REASON)
}

/// Whether the header of `image` proves every `f32` reversible transform
/// value of every tile exact, as decode plans require: `false` when the CPU
/// decoder would decode a tile with integers or check its coefficients.
/// Automatic selection keeps such images on the CPU, and the routes that
/// don't build a plan reject them for an explicit Metal request.
///
/// # Errors
/// Returns the tile-header parse error.
#[cfg(target_os = "macos")]
pub(crate) fn reversible_transforms_proven_exact(
    image: &j2k_native::Image<'_>,
) -> Result<bool, Error> {
    image
        .reversible_transforms_fit_f32()
        .map_err(crate::error::native_decode_error)
}

/// [`reversible_transforms_proven_exact`] of `bytes`, `true` when they
/// don't parse: the decode then reports the error.
#[cfg(target_os = "macos")]
pub(crate) fn input_transforms_proven_exact(bytes: &[u8]) -> bool {
    j2k_native::Image::new(bytes, &j2k_native::DecodeSettings::default())
        .ok()
        .and_then(|image| image.reversible_transforms_fit_f32().ok())
        .unwrap_or(true)
}

pub(crate) fn decision_error(decision: RouteDecision) -> Option<Error> {
    match decision {
        RouteDecision::RejectExplicitMetal { reason } => Some(reason.error()),
        RouteDecision::RejectUnsupportedBackend { request } => {
            Some(Error::UnsupportedBackend { request })
        }
        #[cfg(not(target_os = "macos"))]
        RouteDecision::MetalUnavailable => Some(Error::MetalUnavailable),
        #[cfg(target_os = "macos")]
        RouteDecision::CpuHost | RouteDecision::MetalKernel => None,
        #[cfg(not(target_os = "macos"))]
        RouteDecision::CpuHost => None,
    }
}
