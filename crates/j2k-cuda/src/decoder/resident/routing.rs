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
use super::super::plan::map_cached_error;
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

/// Reject, before any device work, a decoder whose widest component CUDA
/// cannot decode exactly, and 16-bit output the CPU decoder refuses.
#[cfg(feature = "cuda-runtime")]
fn check_precision(decoder: &mut J2kDecoder<'_>, fmt: PixelFormat) -> Result<(), Error> {
    if decoder.inner.info().bit_depth > MAX_CUDA_DECODE_PRECISION {
        return Err(precision_rejection());
    }
    if fmt.bytes_per_sample() == 2 {
        if let Some(source) = decoder.inner.cached_device_source(Downscale::None) {
            return source
                .validate_samples()
                .map_err(|error| map_cached_error(error, cpu_native_error));
        }
    }
    check_cpu_sample_layout(decoder.bytes, fmt)
}

/// The CPU decoder's rejection of `input` decoded into `fmt`, if it rejects
/// it for its component precisions: the CPU writes 16-bit output from the
/// native interleaved samples, which need one precision for every component.
/// The decode itself reports an input that doesn't parse.
#[cfg(feature = "cuda-runtime")]
fn check_cpu_sample_layout(input: &[u8], fmt: PixelFormat) -> Result<(), Error> {
    if fmt.bytes_per_sample() != 2 {
        return Ok(());
    }
    j2k_native::Image::new(input, &j2k_native::DecodeSettings::default()).map_or(Ok(()), |image| {
        image
            .validate_region_sample_layout(false)
            .map_err(cpu_native_error)
    })
}

/// A native decode error as the CPU decoder reports an unsupported one.
#[cfg(feature = "cuda-runtime")]
fn cpu_native_error(error: j2k_native::DecodeError) -> Error {
    match error.classify() {
        j2k_native::DecodeErrorClass::Unsupported { what } => {
            Error::Decode(j2k_core::Unsupported { what }.into())
        }
        _ => crate::error::native_decode_error(error),
    }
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
    check_precision(decoder, fmt)?;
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
    for input in distinct {
        check_cpu_sample_layout(input, fmt)?;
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
    check_precision(decoder, fmt)?;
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
    check_precision(decoder, fmt)?;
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
    check_precision(decoder, fmt)?;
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

#[cfg(all(test, feature = "cuda-runtime"))]
mod tests {
    use super::{check_precision, J2kDecoder, PixelFormat};
    use crate::Error;

    /// The check runs on the host: 16-bit output of components of 12, 10 and
    /// 12 bits is the CPU decoder's own error, with and without a cached
    /// image, and 8-bit output, which scales each component by its own
    /// precision, passes.
    #[test]
    fn sixteen_bit_output_of_mixed_precision_is_the_cpu_error() {
        let samples = [0_u8; 16 * 16 * 2];
        let planes = [12_u8, 10, 12].map(|bit_depth| j2k_native::EncodeTypedComponentPlane {
            data: &samples,
            x_rsiz: 1,
            y_rsiz: 1,
            bit_depth,
            signed: false,
        });
        let bytes = j2k_native::encode_typed_component_planes_53(
            &planes,
            16,
            16,
            &j2k_native::EncodeOptions::default(),
        )
        .expect("encode mixed-precision source");
        let mut output = [0_u8; 16 * 16 * 6];
        let expected = j2k::J2kDecoder::new(&bytes)
            .expect("CPU decoder")
            .decode_into(&mut output, 16 * 6, PixelFormat::Rgb16)
            .expect_err("the CPU refuses RGB16 of mixed precisions");

        let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
        for _ in 0..2 {
            match check_precision(&mut decoder, PixelFormat::Rgb16) {
                Err(Error::Decode(error)) => assert_eq!(error, expected),
                other => panic!("expected the CPU's error, got {other:?}"),
            }
            assert!(check_precision(&mut decoder, PixelFormat::Rgb8).is_ok());
            // A reduced decode replaces the cached full-resolution image.
            let mut reduced = [0_u8; 16 * 16 * 3];
            decoder
                .inner
                .decode_scaled_into(
                    &mut j2k::J2kScratchPool::new(),
                    &mut reduced,
                    16 * 3,
                    PixelFormat::Rgb8,
                    super::Downscale::Half,
                )
                .expect("reduced CPU decode");
        }
    }
}
