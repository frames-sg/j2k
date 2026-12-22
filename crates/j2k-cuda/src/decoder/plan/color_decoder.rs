// SPDX-License-Identifier: MIT OR Apache-2.0

//! Region and reduced-resolution color planning on the decoder facade.

use super::color::color_plan_report;
use super::{
    build_cuda_htj2k_color_plans_from_bytes_with_profile, flatten_cuda_color_components,
    native_decode_error, profile, rgba_bit_depths_from_rgb, CudaHtj2kColorDecodePlans,
    CudaHtj2kDecodePlan, CudaHtj2kTransform, Downscale, Error, J2kDecoder, NativeDecoderContext,
    PixelFormat, Rect, UNIT_COMPONENT_SAMPLING,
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
            sampling: UNIT_COMPONENT_SAMPLING,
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
        // Only this whole-image decode replicates subsampled components, so
        // only it plans components that differ in sampling, each on its own
        // grid.
        if self.differing_sampling {
            return self.build_cuda_sampled_color_plans_with_profile(fmt);
        }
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
                UNIT_COMPONENT_SAMPLING,
            );
        }
        let mut native_context = NativeDecoderContext::default();
        build_cuda_htj2k_color_plans_from_bytes_with_profile(self.bytes, fmt, &mut native_context)
    }

    /// Plan each component of an image whose components differ in sampling
    /// on its own grid. The decode replicates the subsampled planes onto the
    /// image grid before its store.
    #[cfg(feature = "cuda-runtime")]
    fn build_cuda_sampled_color_plans_with_profile(
        &mut self,
        fmt: PixelFormat,
    ) -> Result<CudaHtj2kColorDecodePlans, Error> {
        let start = profile::profile_now(true);
        let host_cap = j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES;
        let (plan, sampling, budget, parse_us, plan_us) = if let Some(mut source) =
            self.inner.cached_device_source(Downscale::None)
        {
            let budget = super::cached_budget(&source, "j2k CUDA sampled color planning")?;
            let plan_start = profile::profile_now(true);
            let (plan, sampling) = source.sampled_color().map_err(super::cached_plan_error)?;
            (plan, sampling, budget, 0, profile::elapsed_us(plan_start))
        } else {
            let (image, budget) = super::parse_with_host_cap(
                self.bytes,
                &j2k_native::DecodeSettings::default(),
                None,
                host_cap,
                "j2k CUDA sampled color planning",
            )?;
            let parse_us = profile::elapsed_us(start);
            let plan_start = profile::profile_now(true);
            let (plan, sampling) = image
                .build_component_grid_color_plan_with_context(&mut NativeDecoderContext::default())
                .map_err(native_decode_error)?;
            let plan_us = profile::elapsed_us(plan_start);
            (plan, sampling, budget, parse_us, plan_us)
        };
        super::color::check_component_grid(&plan, sampling)?;
        super::color::finish_color_plan(
            &plan, fmt, host_cap, budget, start, parse_us, plan_us, sampling,
        )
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

#[cfg(test)]
mod component_grid_tests {
    use j2k_core::{CodecError as _, Downscale, PixelFormat, Rect};
    use j2k_native::{encode_typed_component_planes_53, EncodeOptions, EncodeTypedComponentPlane};

    use super::super::sampled_dimensions;
    use super::{J2kDecoder, UNIT_COMPONENT_SAMPLING};

    const SIZE: (u32, u32) = (45, 38);

    /// A lossless 45x38 image of three 8-bit components with `samplings`.
    fn fixture(samplings: [(u8, u8); 3], ht: bool) -> Vec<u8> {
        let samples = samplings.map(|sampling| {
            let grid = sampled_dimensions(SIZE, sampling);
            (0..grid.0 * grid.1)
                .map(|index| u8::try_from(index * 37 % 251).expect("sample"))
                .collect::<Vec<_>>()
        });
        let planes = [0, 1, 2].map(|component: usize| EncodeTypedComponentPlane {
            data: &samples[component],
            x_rsiz: samplings[component].0,
            y_rsiz: samplings[component].1,
            bit_depth: 8,
            signed: false,
        });
        encode_typed_component_planes_53(
            &planes,
            SIZE.0,
            SIZE.1,
            &EncodeOptions {
                num_decomposition_levels: 2,
                use_mct: false,
                use_ht_block_coding: ht,
                ..EncodeOptions::default()
            },
        )
        .expect("encode fixture")
    }

    /// Components that differ in sampling are planned on their own grids for
    /// a whole-image decode, from the decoder's cached image and from the
    /// input's bytes: each stores its whole plane, of the size its sampling
    /// gives it, which is what the replication onto the image grid reads. A
    /// region and a reduced decode, which don't replicate, stay unsupported.
    #[test]
    fn components_that_differ_in_sampling_are_planned_on_their_own_grids() {
        let roi = Rect {
            x: 4,
            y: 2,
            w: 16,
            h: 12,
        };
        for samplings in [
            [(1, 1), (2, 2), (2, 2)],
            [(1, 1), (2, 1), (1, 2)],
            [(3, 2), (1, 1), (4, 4)],
        ] {
            for ht in [false, true] {
                let bytes = fixture(samplings, ht);
                let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
                for cached in [true, false] {
                    if !cached {
                        // A reduced decode replaces the cached image.
                        let mut out = [0_u8; SIZE.0 as usize * SIZE.1 as usize * 3];
                        decoder
                            .inner
                            .decode_scaled_into(
                                &mut j2k::J2kScratchPool::new(),
                                &mut out,
                                SIZE.0 as usize * 3,
                                PixelFormat::Rgb8,
                                Downscale::Half,
                            )
                            .expect("reduced CPU decode");
                        assert!(decoder
                            .inner
                            .cached_device_source(Downscale::None)
                            .is_none());
                    }
                    let color = decoder
                        .build_cuda_htj2k_color_plans_with_profile(PixelFormat::Rgb8)
                        .expect("component-grid plans");
                    assert_eq!(color.sampling, samplings);
                    assert_eq!(color.dimensions, SIZE);
                    assert!(!color.mct);
                    for (component, sampling) in color.components.iter().zip(samplings) {
                        let plane = sampled_dimensions(SIZE, sampling);
                        let [store] = component.store_steps() else {
                            panic!("{samplings:?}: one store step per component");
                        };
                        assert_eq!(
                            (
                                store.input_rect.x1 - store.input_rect.x0,
                                store.input_rect.y1 - store.input_rect.y0
                            ),
                            plane,
                            "{samplings:?}"
                        );
                        assert_eq!((store.source_x, store.source_y), (0, 0));
                        assert_eq!((store.output_x, store.output_y), (0, 0));
                        assert_eq!((store.copy_width, store.copy_height), plane);
                        assert_eq!((store.output_width, store.output_height), plane);
                    }
                }
                for (scale, region) in [
                    (Downscale::None, Some(roi)),
                    (Downscale::Half, None),
                    (Downscale::Half, Some(roi)),
                ] {
                    let error = decoder
                        .build_cuda_color_op_with_profile(PixelFormat::Rgb8, scale, region)
                        .err()
                        .expect("no image-grid plan");
                    assert!(error.is_unsupported(), "{samplings:?}: {error}");
                }
            }
        }
    }

    /// Images whose components share one sampling keep the image-grid plan:
    /// without subsampling on the image grid, and with a shared subsampling
    /// on the grid of that sampling.
    #[test]
    fn components_that_share_a_sampling_keep_the_image_grid_plan() {
        for (sampling, dimensions) in [((1, 1), SIZE), ((2, 2), sampled_dimensions(SIZE, (2, 2)))] {
            let bytes = fixture([sampling; 3], false);
            let color = J2kDecoder::new(&bytes)
                .expect("decoder")
                .build_cuda_htj2k_color_plans_with_profile(PixelFormat::Rgb8)
                .expect("image-grid plans");
            assert_eq!(color.sampling, UNIT_COMPONENT_SAMPLING, "{sampling:?}");
            assert_eq!(color.dimensions, dimensions, "{sampling:?}");
            for component in &color.components {
                assert_eq!(component.dimensions(), dimensions, "{sampling:?}");
            }
        }
    }
}
