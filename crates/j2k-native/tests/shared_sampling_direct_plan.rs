// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct plans of images whose components all share one sampling other
//! than `(1, 1)` describe the grid those components lie on, which is the
//! grid the decoder writes. The GPU decoders execute these plans.

use j2k_native::{
    encode_typed_component_planes_53, execute_direct_color_plan_rgb8_into, DecodeSettings,
    DecoderContext, EncodeOptions, EncodeTypedComponentPlane, Image, J2kDirectCpuScratch, J2kRect,
};

/// A lossless `size` image of three 8-bit components that all share
/// `sampling`, with two decomposition levels.
fn fixture(sampling: (u8, u8), size: (u32, u32), ht: bool, mct: bool) -> Vec<u8> {
    let grid = (
        size.0.div_ceil(u32::from(sampling.0)),
        size.1.div_ceil(u32::from(sampling.1)),
    );
    let samples = (0..3_u32)
        .map(|component| {
            (0..grid.0 * grid.1)
                .map(|index| {
                    u8::try_from((index * 37 + component * 91 + index / grid.0 * 11) % 256)
                        .expect("sample fits u8")
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let planes = samples
        .iter()
        .map(|data| EncodeTypedComponentPlane {
            data,
            x_rsiz: sampling.0,
            y_rsiz: sampling.1,
            bit_depth: 8,
            signed: false,
        })
        .collect::<Vec<_>>();
    encode_typed_component_planes_53(
        &planes,
        size.0,
        size.1,
        &EncodeOptions {
            num_decomposition_levels: 2,
            use_mct: mct,
            use_ht_block_coding: ht,
            ..EncodeOptions::default()
        },
    )
    .expect("encode shared-sampling fixture")
}

/// `plan` executed on the CPU for `region` of the grid it writes.
fn execute(plan: &j2k_native::J2kDirectColorPlan, region: (u32, u32, u32, u32)) -> Vec<u8> {
    let mut out = vec![0_u8; (region.2 * region.3 * 3) as usize];
    execute_direct_color_plan_rgb8_into(
        plan,
        J2kRect {
            x0: region.0,
            y0: region.1,
            x1: region.0 + region.2,
            y1: region.1 + region.3,
        },
        &mut J2kDirectCpuScratch::new(),
        &mut out,
        region.2 as usize * 3,
    )
    .expect("execute direct plan");
    out
}

/// A direct colour plan of such an image has the component grid's
/// dimensions, and executing it gives the decoder's samples, for the whole
/// image and for a region of that grid, with classic and HTJ2K block coding
/// and with and without the reversible colour transform. The planner once
/// refused every component whose sampling isn't `(1, 1)`.
#[test]
fn direct_colour_plans_of_shared_sampling_write_the_component_grid() {
    for sampling in [(2_u8, 1_u8), (1, 2), (2, 2), (3, 2), (4, 4)] {
        for ht in [false, true] {
            for mct in [false, true] {
                let label = format!("{sampling:?} ht={ht} mct={mct}");
                let bytes = fixture(sampling, (45, 38), ht, mct);
                let image = Image::new(&bytes, &DecodeSettings::default()).expect("image");
                let native = image.decode_native().expect("decode");
                let (width, height) = (native.width, native.height);
                assert_eq!(
                    (width, height),
                    (
                        45_u32.div_ceil(u32::from(sampling.0)),
                        38_u32.div_ceil(u32::from(sampling.1))
                    ),
                    "{label}"
                );

                let plan = image
                    .build_direct_color_plan_with_context(&mut DecoderContext::default())
                    .unwrap_or_else(|error| panic!("{label}: plan: {error:?}"));
                assert_eq!(plan.dimensions, (width, height), "{label}");
                assert!(
                    execute(&plan, (0, 0, width, height)) == native.data,
                    "{label}: the plan's samples differ from the decode"
                );

                let region = (2, 1, width - 5, height - 4);
                let expected = image
                    .decode_native_region_with_context(region, &mut DecoderContext::default())
                    .expect("region decode");
                let plan = image
                    .build_direct_color_plan_region_with_context(
                        &mut DecoderContext::default(),
                        region,
                    )
                    .unwrap_or_else(|error| panic!("{label}: region plan: {error:?}"));
                assert!(
                    execute(&plan, region) == expected.data,
                    "{label}: the region plan's samples differ from the decode"
                );
            }
        }
    }
}

/// Components that differ in sampling still have no direct plan: the
/// planner writes one grid, and such components lie on several.
#[test]
fn direct_plans_still_decline_components_that_differ_in_sampling() {
    let luma = vec![128_u8; 16 * 16];
    let chroma = vec![96_u8; 8 * 8];
    let planes = [(&luma, 1_u8), (&chroma, 2), (&chroma, 2)].map(|(data, sampling)| {
        EncodeTypedComponentPlane {
            data,
            x_rsiz: sampling,
            y_rsiz: sampling,
            bit_depth: 8,
            signed: false,
        }
    });
    let bytes = encode_typed_component_planes_53(
        &planes,
        16,
        16,
        &EncodeOptions {
            num_decomposition_levels: 1,
            use_mct: false,
            ..EncodeOptions::default()
        },
    )
    .expect("encode mixed-sampling fixture");
    let image = Image::new(&bytes, &DecodeSettings::default()).expect("image");
    let error = image
        .build_direct_color_plan_with_context(&mut DecoderContext::default())
        .expect_err("mixed sampling has no direct plan");
    assert!(error.to_string().contains("unit-sampled"), "{error}");
}
