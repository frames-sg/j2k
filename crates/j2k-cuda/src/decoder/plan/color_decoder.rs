// SPDX-License-Identifier: MIT OR Apache-2.0

//! Region and reduced-resolution color planning on the decoder facade.

use super::color::color_plan_report;
use super::{
    build_cuda_htj2k_color_plans_from_bytes_with_profile, flatten_cuda_color_components,
    native_decode_error, profile, rgba_bit_depths_from_rgb, CudaHtj2kColorDecodePlans,
    CudaHtj2kDecodePlan, CudaHtj2kTransform, Downscale, Error, J2kDecoder, NativeDecoderContext,
    PixelFormat, Rect,
};

impl J2kDecoder<'_> {
    #[cfg(feature = "cuda-runtime")]
    fn build_cuda_color_op_with_profile(
        &mut self,
        fmt: PixelFormat,
        scale: Downscale,
        region: Option<Rect>,
    ) -> Result<CudaHtj2kColorDecodePlans, Error> {
        let total_start = profile::profile_now(true);
        let parse_start = profile::profile_now(true);
        let (native_plan, parse_us, plan_us) =
            if let Some(mut source) = self.inner.cached_device_source(scale) {
                let start = profile::profile_now(true);
                let plan = source.color(region).map_err(super::cached_plan_error)?;
                (plan, 0, profile::elapsed_us(start))
            } else {
                let image = super::parse_at_scale(
                    self.bytes,
                    &j2k_native::DecodeSettings::default(),
                    scale,
                    0,
                )?;
                let parse_us = profile::elapsed_us(parse_start);
                let plan_start = profile::profile_now(true);
                let mut native_context = NativeDecoderContext::default();
                let plan = match region {
                    Some(roi) => image.build_direct_color_plan_region_with_context(
                        &mut native_context,
                        (roi.x, roi.y, roi.w, roi.h),
                    ),
                    None => image.build_direct_color_plan_with_context(&mut native_context),
                }
                .map_err(native_decode_error)?;

                (plan, parse_us, profile::elapsed_us(plan_start))
            };
        let flatten_start = profile::profile_now(true);
        let region_plan = region.map(|roi| ((roi.x, roi.y), (roi.w, roi.h)));
        let (payload, components) = flatten_cuda_color_components(
            &native_plan,
            fmt,
            region_plan,
            match (region, scale) {
                (None, _) => "j2k CUDA scaled color decode plans",
                (Some(_), Downscale::None) => "j2k CUDA region color decode plans",
                (Some(_), _) => "j2k CUDA scaled region color decode plans",
            },
        )?;
        let flatten_us = profile::elapsed_us(flatten_start);
        let report = color_plan_report(
            &components,
            payload.len(),
            total_start,
            parse_us,
            plan_us,
            flatten_us,
        );
        report.emit("plan");
        Ok(CudaHtj2kColorDecodePlans {
            output_index: 0,
            dimensions: region.map_or(native_plan.dimensions, |roi| (roi.w, roi.h)),
            mct_dimensions: region.map_or(native_plan.dimensions, |_| {
                final_band_dimensions(&components)
            }),
            bit_depths: rgba_bit_depths_from_rgb(native_plan.bit_depths),
            mct: native_plan.mct,
            transform: CudaHtj2kTransform::from_native(native_plan.transform),
            payload,
            components,
            report,
        })
    }

    /// Build flat CUDA HTJ2K RGB component plans and return stage timings.
    #[cfg(feature = "cuda-runtime")]
    pub(in crate::decoder) fn build_cuda_htj2k_color_plans_with_profile(
        &mut self,
        fmt: PixelFormat,
    ) -> Result<CudaHtj2kColorDecodePlans, Error> {
        if let Some(mut source) = self.inner.cached_device_source(Downscale::None) {
            let start = profile::profile_now(true);
            let budget = super::cached_budget(&source, "j2k CUDA bounded color planning")?;
            let plan_start = profile::profile_now(true);
            let plan = source.color(None).map_err(super::cached_plan_error)?;
            return super::color::finish_color_plan(
                &plan,
                fmt,
                j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES,
                budget,
                start,
                0,
                profile::elapsed_us(plan_start),
            );
        }
        let mut native_context = NativeDecoderContext::default();
        build_cuda_htj2k_color_plans_from_bytes_with_profile(self.bytes, fmt, &mut native_context)
    }

    #[cfg(feature = "cuda-runtime")]
    pub(in crate::decoder) fn build_cuda_htj2k_color_scaled_plans_with_profile(
        &mut self,
        fmt: PixelFormat,
        scale: Downscale,
    ) -> Result<CudaHtj2kColorDecodePlans, Error> {
        self.build_cuda_color_op_with_profile(fmt, scale, None)
    }

    #[cfg(feature = "cuda-runtime")]
    pub(in crate::decoder) fn build_cuda_htj2k_color_region_plans_with_profile(
        &mut self,
        fmt: PixelFormat,
        roi: Rect,
    ) -> Result<CudaHtj2kColorDecodePlans, Error> {
        self.build_cuda_color_op_with_profile(fmt, Downscale::None, Some(roi))
    }

    #[cfg(feature = "cuda-runtime")]
    pub(in crate::decoder) fn build_cuda_htj2k_color_region_scaled_plans_with_profile(
        &mut self,
        fmt: PixelFormat,
        scaled_roi: Rect,
        scale: Downscale,
    ) -> Result<CudaHtj2kColorDecodePlans, Error> {
        self.build_cuda_color_op_with_profile(fmt, scale, Some(scaled_roi))
    }
}

/// Dimensions of the reconstructed component planes the colour stores read: a
/// region plan's native dimensions are the region, not the planes.
#[cfg(feature = "cuda-runtime")]
fn final_band_dimensions(components: &[CudaHtj2kDecodePlan]) -> (u32, u32) {
    components
        .first()
        .and_then(|component| component.store_steps().first())
        .map_or((0, 0), |store| {
            (
                store.input_rect.x1.saturating_sub(store.input_rect.x0),
                store.input_rect.y1.saturating_sub(store.input_rect.y0),
            )
        })
}

#[cfg(test)]
mod reduction_tests {
    use super::*;
    use crate::decoder::plan::build_cuda_color_plan_from_bytes_for_device_plan_with_profile;
    use j2k::{DeviceDecodePlan, DeviceDecodeRequest};
    use j2k_test_support::{OPENJPEG_ORIGIN_23X17_AT_3_5, OPENJPH_ORIGIN_23X17_AT_3_5};

    #[test]
    fn scaled_color_plan_preserves_reference_grid_reduction() {
        for bytes in [OPENJPEG_ORIGIN_23X17_AT_3_5, OPENJPH_ORIGIN_23X17_AT_3_5] {
            let mut decoder = J2kDecoder::new(bytes).expect("origin fixture");
            for (scale, dimensions) in [
                (Downscale::Half, (11, 8)),
                (Downscale::Quarter, (6, 4)),
                (Downscale::Eighth, (3, 2)),
            ] {
                let full = decoder
                    .build_cuda_htj2k_color_scaled_plans_with_profile(PixelFormat::Rgb8, scale)
                    .expect("scaled plan");
                assert_eq!(full.dimensions, dimensions);
                assert_eq!(full.mct_dimensions, dimensions);
                for component in &full.components {
                    assert_eq!(component.dimensions(), dimensions);
                }
                for request in [
                    DeviceDecodeRequest::Scaled { scale },
                    DeviceDecodeRequest::RegionScaled {
                        roi: Rect {
                            x: 15,
                            y: 9,
                            w: 8,
                            h: 8,
                        },
                        scale,
                    },
                ] {
                    let request_plan = DeviceDecodePlan::for_reference_grid(
                        decoder.inner.reference_grid(),
                        request,
                    )
                    .expect("geometry plan");
                    let prepared = build_cuda_color_plan_from_bytes_for_device_plan_with_profile(
                        bytes,
                        PixelFormat::Rgb8,
                        request_plan,
                        j2k_native::DecodeSettings::default(),
                        &mut NativeDecoderContext::default(),
                    )
                    .expect("prepared plan");
                    assert_eq!(prepared.dimensions, request_plan.output_dims());
                    assert_eq!(prepared.mct_dimensions, dimensions);
                    if let DeviceDecodeRequest::RegionScaled { .. } = request {
                        let region = decoder
                            .build_cuda_htj2k_color_region_scaled_plans_with_profile(
                                PixelFormat::Rgb8,
                                request_plan.output_rect(),
                                scale,
                            )
                            .expect("scaled edge region");
                        assert_eq!(region.dimensions, request_plan.output_dims());
                    }
                }
            }
        }
    }
}
