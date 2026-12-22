// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

#[test]
fn passthrough_is_disabled_only_when_lenient_parsing_needed_recovery() {
    let data = j2k_native::encode(
        &[7],
        1,
        1,
        1,
        8,
        false,
        &j2k_native::EncodeOptions::default(),
    )
    .unwrap();
    let mut file = j2k_test_support::wrap_jp2_codestream(&data, 1, 1, 1, 8, 17);
    let settings = DecodeSettings::lenient();
    let intact = J2kView::parse_with_settings(&file, settings).unwrap();
    assert!(intact.passthrough_candidate().is_some());
    drop(intact);
    file.extend_from_slice(&[0, 0, 0, 16, b'x', b'm', b'l', b' ']);
    assert!(J2kView::parse(&file).is_err());
    let recovered = J2kView::parse_with_settings(&file, settings).unwrap();
    assert!(recovered.passthrough_candidate().is_none());
    assert!(recovered.support_info().is_some());
}

#[test]
fn device_planning_reuses_only_complete_strict_images_at_the_requested_scale() {
    let data = j2k_native::encode(
        &[7; 64],
        8,
        8,
        1,
        8,
        false,
        &j2k_native::EncodeOptions::default(),
    )
    .unwrap();
    let mut decoder = J2kDecoder::new(&data).unwrap();
    assert!(decoder.cached_device_source(Downscale::Half).is_none());
    let mut source = decoder
        .cached_device_source(Downscale::None)
        .expect("full image");
    assert_eq!(source.grayscale(None).unwrap().dimensions, (8, 8));
    drop(source);
    decoder.ensure_image_at_reduction(1).unwrap();
    assert!(decoder.cached_device_source(Downscale::None).is_none());
    assert_eq!(
        decoder
            .cached_device_source(Downscale::Half)
            .unwrap()
            .dimensions(),
        (4, 4)
    );
    decoder.set_preparation_cache_limit_bytes(0);
    assert!(decoder.cached_device_source(Downscale::Half).is_none());
    for settings in [
        DecodeSettings::lenient(),
        DecodeSettings::strict().with_partial_codestream(true),
    ] {
        let mut decoder = J2kDecoder::new_with_settings(&data, settings).unwrap();
        assert!(decoder.cached_device_source(Downscale::None).is_none());
    }
}

#[test]
fn fresh_native_context_preserves_configured_parallelism() {
    let mut decoder = J2kDecoder {
        bytes: &[],
        native_output: Err(crate::BatchItemError::NonRepresentableBatchOutput {
            reason: crate::NonRepresentableReason::UnsupportedColor,
        }),
        info: Info {
            dimensions: (1, 1),
            components: 1,
            colorspace: j2k_core::Colorspace::SGray,
            bit_depth: 8,
            tile_layout: None,
            coded_unit_layout: None,
            restart_interval: None,
            resolution_levels: 1,
        },
        reference_grid: crate::J2kReferenceGrid::at_origin((1, 1)),
        image: None,
        image_reduction_levels: 0,
        source_max_reduction_levels: None,
        preparation_cache_limit_bytes: j2k_native::DEFAULT_MAX_DECODE_BYTES,
        preparation_cache_stats: j2k_core::CacheStats::default(),
        settings: DecodeSettings::strict(),
        native_context: j2k_native::DecoderContext::default(),
        full_decode_planes_budget: None,
    };
    decoder.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);

    let native_context = decoder.fresh_native_context();

    assert_eq!(
        native_context.cpu_decode_parallelism(),
        CpuDecodeParallelism::Serial.to_native()
    );
}

#[test]
fn region_decode_leaves_no_decode_buffers_in_the_decoder() {
    let pixels: Vec<u8> = (0..32 * 32 * 3)
        .map(|index| u8::try_from((index * 7 + 3) & 0xFF).expect("masked fixture byte"))
        .collect();
    let options = j2k_native::EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        ..j2k_native::EncodeOptions::default()
    };
    let codestream = j2k_native::encode(&pixels, 32, 32, 3, 8, false, &options).expect("encode");
    let mut decoder = J2kDecoder::new(&codestream).expect("decoder");
    let roi = Rect {
        x: 5,
        y: 3,
        w: 17,
        h: 20,
    };
    let stride = roi.w as usize * 3;
    let mut out = vec![0_u8; stride * roi.h as usize];

    decoder
        .decode_region_into(
            &mut J2kScratchPool::new(),
            &mut out,
            stride,
            PixelFormat::Rgb8,
            roi,
        )
        .expect("region decode");

    let stats = decoder.native_context.workspace_stats();
    assert_eq!(stats.retained_component_bytes(), 0);
    assert_eq!(stats.retained_scratch_bytes(), 0);

    // Explicit normalized output retains native scratch. A following legacy
    // decode at the same cached level must release it before local scratch.
    for operation in 0..3 {
        decoder
            .decode_region_srgb8_at_reduction(Rect::full((32, 32)), 1)
            .unwrap();
        assert!(decoder.native_context.retained_allocation_bytes().unwrap() > 0);
        let mut reduced = vec![0; 16 * 16 * 3];
        match operation {
            0 => {
                decoder
                    .decode_scaled_into(
                        &mut J2kScratchPool::new(),
                        &mut reduced,
                        16 * 3,
                        PixelFormat::Rgb8,
                        Downscale::Half,
                    )
                    .unwrap();
            }
            1 => {
                decoder
                    .decode_region_scaled_pow2_into(
                        &mut J2kScratchPool::new(),
                        &mut reduced,
                        16 * 3,
                        PixelFormat::Rgb8,
                        Rect::full((32, 32)),
                        1,
                    )
                    .unwrap();
            }
            _ => {
                decoder.decode_native_components_at_reduction(1).unwrap();
            }
        }
        assert_eq!(
            decoder.native_context.retained_allocation_bytes().unwrap(),
            0
        );
    }
}

/// Callers may hold a decoder across `catch_unwind`, as 0.15.0 allowed.
#[test]
fn a_decoder_can_cross_catch_unwind() {
    fn check<T: core::panic::UnwindSafe + core::panic::RefUnwindSafe>() {}
    check::<J2kDecoder<'static>>();
}
