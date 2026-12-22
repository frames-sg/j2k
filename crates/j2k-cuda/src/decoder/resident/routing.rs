// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(feature = "cuda-runtime")]
use super::super::cached_plan::{CachedPlan, FlatPlan};
#[cfg(all(test, feature = "cuda-runtime"))]
use super::super::color_batch::CUDA_HTJ2K_BATCH_DECODE_CALLS;
#[cfg(feature = "cuda-runtime")]
use super::super::color_batch::{
    decode_color_cuda_resident_batch_surfaces_with_profile,
    decode_color_cuda_resident_surface_with_plans_profile, offset_color_batch_error,
    COLOR_BATCH_CHUNK_IMAGES,
};
#[cfg(feature = "cuda-runtime")]
use super::super::decode_profile::add_decode_report;
#[cfg(feature = "cuda-runtime")]
use super::super::grayscale_batch::decode_grayscale_cuda_resident_batch_surfaces_with_profile;
#[cfg(feature = "cuda-runtime")]
use super::super::{precision_rejection, MAX_CUDA_DECODE_PRECISION};
use super::super::{
    profile, CudaHtj2kProfileReport, CudaSession, DeviceDecodePlan, DeviceDecodeRequest, Downscale,
    Error, J2kDecoder, PixelFormat, Rect, Surface, SurfaceResidency,
    CUDA_HTJ2K_OUTPUT_FORMAT_UNSUPPORTED,
};
#[cfg(feature = "cuda-runtime")]
use super::surface::decode_grayscale_cuda_resident_surface_with_plan_profile;
#[cfg(feature = "cuda-runtime")]
use crate::allocation::try_vec_with_capacity;

/// Reject a decoder whose widest component CUDA cannot decode exactly.
#[cfg(feature = "cuda-runtime")]
fn check_precision(decoder: &J2kDecoder<'_>) -> Result<(), Error> {
    if decoder.inner.info().bit_depth > MAX_CUDA_DECODE_PRECISION {
        return Err(precision_rejection());
    }
    Ok(())
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::decoder) fn decode_to_cuda_resident_surface_impl(
    decoder: &mut J2kDecoder<'_>,
    session: &mut CudaSession,
    fmt: PixelFormat,
) -> Result<Surface, Error> {
    decode_to_cuda_resident_surface_with_profile_control(decoder, session, fmt, false)
        .map(|(surface, _report)| surface)
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::decoder) fn decode_to_cuda_resident_surface_with_profile_impl(
    decoder: &mut J2kDecoder<'_>,
    session: &mut CudaSession,
    fmt: PixelFormat,
) -> Result<(Surface, CudaHtj2kProfileReport), Error> {
    decode_to_cuda_resident_surface_with_profile_control(decoder, session, fmt, true)
}

#[cfg(feature = "cuda-runtime")]
fn decode_to_cuda_resident_surface_with_profile_control(
    decoder: &mut J2kDecoder<'_>,
    session: &mut CudaSession,
    fmt: PixelFormat,
    collect_stage_timings: bool,
) -> Result<(Surface, CudaHtj2kProfileReport), Error> {
    check_precision(decoder)?;
    decode_single(
        decoder,
        session,
        fmt,
        Downscale::None,
        None,
        collect_stage_timings,
    )
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::decoder) fn decode_batch_to_cuda_resident_surface_with_profile_control(
    inputs: &[&[u8]],
    session: &mut CudaSession,
    fmt: PixelFormat,
    collect_stage_timings: bool,
) -> Result<(Vec<Surface>, CudaHtj2kProfileReport), Error> {
    #[cfg(all(test, feature = "cuda-runtime"))]
    CUDA_HTJ2K_BATCH_DECODE_CALLS.with(|calls| calls.set(calls.get().saturating_add(1)));

    let collect_stage_timings = collect_stage_timings || profile::profile_stages_enabled();
    if inputs.is_empty() {
        return Ok((
            Vec::new(),
            CudaHtj2kProfileReport {
                residency: SurfaceResidency::CudaResidentDecode,
                ..CudaHtj2kProfileReport::default()
            },
        ));
    }
    // Inputs that fail to parse are reported by the decode below.
    let distinct = if crate::routing::inputs_repeat_one_slice(inputs) {
        &inputs[..1]
    } else {
        inputs
    };
    if distinct.iter().any(|input| {
        j2k::J2kDecoder::inspect_support(input)
            .is_ok_and(|support| support.info.bit_depth > MAX_CUDA_DECODE_PRECISION)
    }) {
        return Err(precision_rejection());
    }
    match fmt {
        PixelFormat::Gray8 | PixelFormat::Gray16 | PixelFormat::GrayI16 => {
            decode_grayscale_cuda_resident_batch_surfaces_with_profile(
                inputs,
                session,
                fmt,
                collect_stage_timings,
            )
        }
        PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Rgb16 | PixelFormat::Rgba16 => {
            decode_color_cuda_resident_batch_surfaces_bounded(
                inputs,
                session,
                fmt,
                collect_stage_timings,
            )
        }
        _ => Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::unsupported_format(CUDA_HTJ2K_OUTPUT_FORMAT_UNSUPPORTED),
        )),
    }
}

#[cfg(feature = "cuda-runtime")]
fn decode_color_cuda_resident_batch_surfaces_bounded(
    inputs: &[&[u8]],
    session: &mut CudaSession,
    fmt: PixelFormat,
    collect_stage_timings: bool,
) -> Result<(Vec<Surface>, CudaHtj2kProfileReport), Error> {
    if inputs.len() <= COLOR_BATCH_CHUNK_IMAGES {
        return decode_color_cuda_resident_batch_surfaces_with_profile(
            inputs,
            session,
            fmt,
            collect_stage_timings,
        );
    }

    let wall_started = profile::profile_now(collect_stage_timings);
    let mut surfaces = try_vec_with_capacity(inputs.len(), "chunked CUDA surface batch output")?;
    let mut aggregate = CudaHtj2kProfileReport {
        residency: SurfaceResidency::CudaResidentDecode,
        ..CudaHtj2kProfileReport::default()
    };
    for (chunk_index, inputs) in inputs.chunks(COLOR_BATCH_CHUNK_IMAGES).enumerate() {
        let source_index_base = chunk_index.saturating_mul(COLOR_BATCH_CHUNK_IMAGES);
        let ht_job_index_base = aggregate.ht_block_count;
        let classic_job_index_base = aggregate.classic_block_count;
        let (mut chunk_surfaces, report) = decode_color_cuda_resident_batch_surfaces_with_profile(
            inputs,
            session,
            fmt,
            collect_stage_timings,
        )
        .map_err(|error| {
            offset_color_batch_error(
                error,
                source_index_base,
                ht_job_index_base,
                classic_job_index_base,
            )
        })?;
        add_decode_report(&mut aggregate, &report);
        surfaces.append(&mut chunk_surfaces);
    }
    aggregate.detail.wall_total_us = profile::elapsed_us(wall_started);
    profile::finalize_decode_total_us(&mut aggregate);
    Ok((surfaces, aggregate))
}

/// `region`, a planned output rectangle, unless it holds no samples: a
/// region between two samples of a grid every component shares returns the
/// CPU decode's unsupported error, before any CUDA work.
#[cfg(feature = "cuda-runtime")]
fn region_with_samples(region: Rect) -> Result<Rect, Error> {
    if region.w == 0 || region.h == 0 {
        let what = "region has no samples at the requested reduction";
        return Err(Error::Decode(j2k_core::Unsupported { what }.into()));
    }
    Ok(region)
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::decoder) fn decode_region_to_cuda_resident_surface_impl(
    decoder: &mut J2kDecoder<'_>,
    session: &mut CudaSession,
    fmt: PixelFormat,
    roi: Rect,
) -> Result<Surface, Error> {
    check_precision(decoder)?;
    let plan = DeviceDecodePlan::for_reference_grid(
        decoder.inner.reference_grid(),
        DeviceDecodeRequest::Region { roi },
    )?;
    if plan.is_full_frame() {
        return decode_to_cuda_resident_surface_impl(decoder, session, fmt);
    }
    // The samples the region holds on the grid the decode writes: the
    // region itself unless every component shares a sampling other than
    // (1, 1), when it is that component grid's rectangle.
    let region = region_with_samples(plan.output_rect())?;

    decode_single(decoder, session, fmt, Downscale::None, Some(region), false)
        .map(|(surface, _)| surface)
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::decoder) fn decode_scaled_to_cuda_resident_surface_impl(
    decoder: &mut J2kDecoder<'_>,
    session: &mut CudaSession,
    fmt: PixelFormat,
    scale: Downscale,
) -> Result<Surface, Error> {
    check_precision(decoder)?;
    if scale == Downscale::None {
        return decode_to_cuda_resident_surface_impl(decoder, session, fmt);
    }
    DeviceDecodePlan::for_reference_grid(
        decoder.inner.reference_grid(),
        DeviceDecodeRequest::Scaled { scale },
    )?;

    decode_single(decoder, session, fmt, scale, None, false).map(|(surface, _)| surface)
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::decoder) fn decode_region_scaled_to_cuda_resident_surface_impl(
    decoder: &mut J2kDecoder<'_>,
    session: &mut CudaSession,
    fmt: PixelFormat,
    roi: Rect,
    scale: Downscale,
) -> Result<Surface, Error> {
    check_precision(decoder)?;
    if scale == Downscale::None {
        return decode_region_to_cuda_resident_surface_impl(decoder, session, fmt, roi);
    }
    let plan = DeviceDecodePlan::for_reference_grid(
        decoder.inner.reference_grid(),
        DeviceDecodeRequest::RegionScaled { roi, scale },
    )?;
    let scaled_roi = region_with_samples(plan.output_rect())?;

    decode_single(decoder, session, fmt, scale, Some(scaled_roi), false).map(|(surface, _)| surface)
}

#[cfg(feature = "cuda-runtime")]
fn decode_single(
    decoder: &mut J2kDecoder<'_>,
    session: &mut CudaSession,
    fmt: PixelFormat,
    scale: Downscale,
    region: Option<Rect>,
    collect: bool,
) -> Result<(Surface, CudaHtj2kProfileReport), Error> {
    let collect = collect || profile::profile_stages_enabled();
    let start = profile::profile_now(collect);
    let mut cached = CachedPlan::take_or_build(decoder, fmt, scale, region)?;
    let result = match &mut cached.plan {
        FlatPlan::Gray(plan, report) => decode_grayscale_cuda_resident_surface_with_plan_profile(
            session, fmt, plan, report, start, collect,
        ),
        FlatPlan::Color(color) => decode_color_cuda_resident_surface_with_plans_profile(
            session, fmt, color, start, collect,
        ),
    }?;
    cached.retain_after_success(decoder, &result.1);
    Ok(result)
}

#[cfg(not(feature = "cuda-runtime"))]
pub(in crate::decoder) fn decode_to_cuda_resident_surface_impl(
    _decoder: &mut J2kDecoder<'_>,
    _session: &mut CudaSession,
    _fmt: PixelFormat,
) -> Result<Surface, Error> {
    Err(Error::CudaUnavailable)
}

#[cfg(not(feature = "cuda-runtime"))]
pub(in crate::decoder) fn decode_to_cuda_resident_surface_with_profile_impl(
    _decoder: &mut J2kDecoder<'_>,
    _session: &mut CudaSession,
    _fmt: PixelFormat,
) -> Result<(Surface, CudaHtj2kProfileReport), Error> {
    Err(Error::CudaUnavailable)
}

#[cfg(not(feature = "cuda-runtime"))]
pub(in crate::decoder) fn decode_region_to_cuda_resident_surface_impl(
    _decoder: &mut J2kDecoder<'_>,
    _session: &mut CudaSession,
    _fmt: PixelFormat,
    _roi: Rect,
) -> Result<Surface, Error> {
    Err(Error::CudaUnavailable)
}

#[cfg(not(feature = "cuda-runtime"))]
pub(in crate::decoder) fn decode_scaled_to_cuda_resident_surface_impl(
    _decoder: &mut J2kDecoder<'_>,
    _session: &mut CudaSession,
    _fmt: PixelFormat,
    _scale: Downscale,
) -> Result<Surface, Error> {
    Err(Error::CudaUnavailable)
}

#[cfg(not(feature = "cuda-runtime"))]
pub(in crate::decoder) fn decode_region_scaled_to_cuda_resident_surface_impl(
    _decoder: &mut J2kDecoder<'_>,
    _session: &mut CudaSession,
    _fmt: PixelFormat,
    _roi: Rect,
    _scale: Downscale,
) -> Result<Surface, Error> {
    Err(Error::CudaUnavailable)
}

#[cfg(not(feature = "cuda-runtime"))]
pub(in crate::decoder) fn decode_batch_to_cuda_resident_surface_with_profile_control(
    _inputs: &[&[u8]],
    _session: &mut CudaSession,
    _fmt: PixelFormat,
    _collect_stage_timings: bool,
) -> Result<(Vec<Surface>, CudaHtj2kProfileReport), Error> {
    Err(Error::CudaUnavailable)
}
