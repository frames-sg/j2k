// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;

#[cfg(target_os = "macos")]
use std::sync::Arc;

use j2k::DeviceDecodeRequest;
use j2k_core::{
    BackendKind, BackendRequest, CodecError, DeviceSurface, Downscale, PixelFormat, Rect,
};

#[cfg(target_os = "macos")]
use super::is_direct_runtime_fallback_error;
use super::surface::upload_surface;
#[cfg(target_os = "macos")]
use super::J2kDecoder;
use super::{DecodeOperation, MetalDecodeRequest};
use crate::{batch, Error, Storage, Surface, SurfaceResidency};
#[cfg(target_os = "macos")]
use crate::{hybrid, MetalBackendSession, MetalDirectFallbackReason};

#[cfg(target_os = "macos")]
mod output_layout;
#[cfg(target_os = "macos")]
mod region_scaled_routing;
#[cfg(target_os = "macos")]
mod session_routing;
#[cfg(target_os = "macos")]
mod tiled;

#[cfg(target_os = "macos")]
fn should_run_metal_runtime() -> bool {
    j2k_test_support::metal_runtime_gate(module_path!())
}

#[cfg(target_os = "macos")]
#[test]
fn direct_runtime_fallback_classification_uses_structured_variant() {
    let fallback = Error::MetalDirectFallback {
        message: "arbitrary fallback text".to_string(),
        reason: MetalDirectFallbackReason::UnsupportedPlan,
    };
    assert!(is_direct_runtime_fallback_error(&fallback));

    let completed_kernel_rejection = Error::MetalDirectFallback {
        message: "GPU rejected runtime input".to_string(),
        reason: MetalDirectFallbackReason::UnsupportedRuntimeInput,
    };
    assert!(!is_direct_runtime_fallback_error(
        &completed_kernel_rejection
    ));

    let message_only = Error::MetalKernel {
        message: "unsupported classic kernel input in direct component plan".to_string(),
    };
    assert!(!is_direct_runtime_fallback_error(&message_only));
}

#[cfg(target_os = "macos")]
#[test]
fn direct_color_preflight_rejection_allows_another_route_without_commands() {
    let bytes = j2k_native::encode(
        &[128; 2 * 2 * 3],
        2,
        2,
        3,
        8,
        false,
        &j2k_native::EncodeOptions::default(),
    )
    .expect("encode RGB fixture");
    let image = j2k_native::Image::new(&bytes, &j2k_native::DecodeSettings::default())
        .expect("parse RGB fixture");
    let native = image
        .build_direct_color_plan_with_context(&mut j2k_native::DecoderContext::default())
        .expect("direct RGB plan");
    let prepared =
        Arc::new(crate::engine::prepare_direct_color_plan(&native).expect("prepare RGB"));
    crate::engine::reset_metal_command_buffers_for_test();
    let error = crate::engine::execute_prepared_direct_color_plan(prepared, PixelFormat::Rgba8)
        .err()
        .expect("three-component direct plan needs another RGBA route");

    assert!(matches!(
        error,
        Error::MetalDirectFallback {
            reason: MetalDirectFallbackReason::UnsupportedPlan,
            ..
        }
    ));
    assert!(is_direct_runtime_fallback_error(&error));
    assert_eq!(crate::engine::metal_command_buffers_for_test(), 0);
}

#[cfg(target_os = "macos")]
#[test]
fn direct_gray_preflight_rejects_oversized_ht_blocks_without_commands() {
    // 512 x 8 code-blocks (COD exponents 7 and 1) exceed the HT kernels'
    // 256-sample width; the host must reject them before dispatch so the
    // caller can take another route.
    let pixels: Vec<u8> = (0..=u8::MAX).cycle().take(512 * 8).collect();
    let bytes = j2k_native::encode_htj2k(
        &pixels,
        512,
        8,
        1,
        8,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 0,
            code_block_width_exp: 7,
            code_block_height_exp: 1,
            guard_bits: 2,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode HTJ2K with 512-wide code-blocks");
    let image = j2k_native::Image::new(&bytes, &j2k_native::DecodeSettings::default())
        .expect("parse gray fixture");
    let native = image
        .build_direct_grayscale_plan_with_context(&mut j2k_native::DecoderContext::default())
        .expect("direct gray plan");
    let prepared = crate::engine::prepare_direct_grayscale_plan(&native).expect("prepare gray");
    crate::engine::reset_metal_command_buffers_for_test();
    let error =
        crate::engine::execute_prepared_direct_grayscale_plan(&prepared, PixelFormat::Gray8)
            .err()
            .expect("oversized HT code-blocks need another route");

    assert!(matches!(
        error,
        Error::MetalDirectFallback {
            reason: MetalDirectFallbackReason::UnsupportedPlan,
            ..
        }
    ));
    assert!(is_direct_runtime_fallback_error(&error));
    assert_eq!(crate::engine::metal_command_buffers_for_test(), 0);
}

#[cfg(target_os = "macos")]
#[test]
fn referenced_payload_copy_respects_host_allocation_boundary() {
    let cap = j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES;
    assert!(super::direct_paths::referenced_payload_copy_is_bounded(cap));
    assert!(!super::direct_paths::referenced_payload_copy_is_bounded(
        cap + 1
    ));
}

#[test]
fn metal_decode_request_maps_geometry_to_report_and_batch_ops() {
    let roi = Rect {
        x: 1,
        y: 2,
        w: 3,
        h: 4,
    };
    let requests = [
        (
            MetalDecodeRequest::full(PixelFormat::Gray8, BackendRequest::Auto),
            DecodeOperation::Full,
            batch::BatchOp::Full,
        ),
        (
            MetalDecodeRequest::region(PixelFormat::Gray8, roi, BackendRequest::Auto),
            DecodeOperation::Region,
            batch::BatchOp::Region(roi),
        ),
        (
            MetalDecodeRequest::scaled(PixelFormat::Gray8, Downscale::Half, BackendRequest::Auto),
            DecodeOperation::Scaled,
            batch::BatchOp::Scaled(Downscale::Half),
        ),
        (
            MetalDecodeRequest::region_scaled(
                PixelFormat::Gray8,
                roi,
                Downscale::Quarter,
                BackendRequest::Auto,
            ),
            DecodeOperation::RegionScaled,
            batch::BatchOp::RegionScaled {
                roi,
                scale: Downscale::Quarter,
            },
        ),
    ];

    for (request, report_operation, batch_op) in requests {
        assert_eq!(request.op.report_operation(), report_operation);
        assert_eq!(request.op.batch_op(), batch_op);
    }
}

#[test]
fn metal_decode_operation_lowers_once_to_shared_device_geometry() {
    let roi = Rect {
        x: 1,
        y: 2,
        w: 3,
        h: 4,
    };
    for (operation, expected) in [
        (super::MetalDecodeOp::Full, DeviceDecodeRequest::Full),
        (
            super::MetalDecodeOp::Region(roi),
            DeviceDecodeRequest::Region { roi },
        ),
        (
            super::MetalDecodeOp::Scaled(Downscale::Half),
            DeviceDecodeRequest::Scaled {
                scale: Downscale::Half,
            },
        ),
        (
            super::MetalDecodeOp::RegionScaled {
                roi,
                scale: Downscale::Quarter,
            },
            DeviceDecodeRequest::RegionScaled {
                roi,
                scale: Downscale::Quarter,
            },
        ),
    ] {
        assert_eq!(operation.device_request(), expected);
    }
}

#[test]
fn metal_runtime_failures_are_not_unsupported_errors() {
    for err in [
        Error::MetalRuntime {
            message: "runtime".to_string(),
        },
        Error::MetalKernel {
            message: "kernel".to_string(),
        },
        Error::MetalStatePoisoned {
            state: "J2K Metal session",
        },
    ] {
        assert!(!err.is_unsupported(), "{err:?}");
    }
}

#[test]
fn cpu_uploaded_surface_reports_host_residency() {
    let surface = upload_surface(
        vec![1, 2, 3],
        (1, 1),
        PixelFormat::Rgb8,
        BackendRequest::Cpu,
    )
    .expect("create CPU surface");

    assert_eq!(surface.backend_kind(), BackendKind::Cpu);
    assert_eq!(surface.residency(), SurfaceResidency::Host);
    #[cfg(target_os = "macos")]
    assert!(surface.metal_buffer_trusted().is_none());
}

#[test]
fn download_into_reports_inconsistent_surface_storage_range() {
    let surface = Surface {
        backend: BackendKind::Cpu,
        residency: SurfaceResidency::Host,
        dimensions: (2, 1),
        fmt: PixelFormat::Gray8,
        pitch_bytes: 2,
        byte_offset: 0,
        storage: Storage::from_host(vec![7]),
    };
    let mut out = [0_u8; 2];

    let err = surface
        .download_into(&mut out, 2)
        .expect_err("inconsistent surface storage should be reported");

    assert!(matches!(
        err,
        Error::MetalKernel { message }
            if message == "J2K Metal surface byte range 0..2 exceeds storage length 1"
    ));
}

#[cfg(target_os = "macos")]
#[test]
fn metal_backend_sessions_own_distinct_direct_plan_caches() {
    if !should_run_metal_runtime() {
        return;
    }

    let Ok(device) = j2k_metal_support::system_default_device() else {
        j2k_test_support::metal_device_unavailable_is_skip(module_path!());
        return;
    };

    let first = MetalBackendSession::new(device.clone());
    let second = MetalBackendSession::new(device);

    assert_ne!(
        crate::session::direct_plan_cache::direct_cache_ids_for_test(&first),
        crate::session::direct_plan_cache::direct_cache_ids_for_test(&second)
    );
}

#[cfg(target_os = "macos")]
#[test]
fn fresh_direct_plan_preparation_builds_no_tier1_buffers_on_any_runtime() {
    if !should_run_metal_runtime() {
        return;
    }

    let Ok(device) = j2k_metal_support::system_default_device() else {
        j2k_test_support::metal_device_unavailable_is_skip(module_path!());
        return;
    };
    let pixels = j2k_test_support::gradient_u8(32, 32, 1);
    let bytes = j2k_native::encode(
        &pixels,
        32,
        32,
        1,
        8,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode classic grayscale session-runtime fixture");
    let session = MetalBackendSession::new(device.clone());

    crate::engine::reset_direct_tier1_input_buffer_prepares_for_test();
    crate::engine::with_isolated_runtime_for_device_for_test(&device, || {
        let mut decoder = J2kDecoder::new(&bytes)?;
        let prepared =
            decoder.ensure_prepared_direct_gray_plan_with_session(PixelFormat::Gray8, &session)?;
        assert!(prepared.is_some());
        Ok(())
    })
    .expect("prepare direct plan with explicit session");

    assert_eq!(
        crate::engine::direct_tier1_input_buffer_runtime_for_test(),
        0,
        "preparation must leave classic Tier-1 input buffers to the first dispatch, \
         which builds them on the runtime encoding it"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn decoder_local_prepared_binding_is_revalidated_for_session_device() {
    if !should_run_metal_runtime() {
        return;
    }

    let Ok(device) = j2k_metal_support::system_default_device() else {
        j2k_test_support::metal_device_unavailable_is_skip(module_path!());
        return;
    };
    let pixels = j2k_test_support::gradient_u8(32, 32, 1);
    let bytes = j2k_native::encode(
        &pixels,
        32,
        32,
        1,
        8,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode classic grayscale device-identity fixture");
    let session = MetalBackendSession::new(device);
    let expected_device = session.device().registryID();
    let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
    let first = decoder
        .ensure_prepared_direct_gray_plan_with_session(PixelFormat::Gray8, &session)
        .expect("first prepared plan")
        .expect("supported first prepared plan");

    decoder.native_prepared_direct_gray_device_registry_id = Some(u64::MAX);
    let second = decoder
        .ensure_prepared_direct_gray_plan_with_session(PixelFormat::Gray8, &session)
        .expect("device-scoped prepared plan")
        .expect("supported device-scoped prepared plan");

    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(
        decoder.native_prepared_direct_gray_device_registry_id,
        Some(expected_device)
    );
}

#[cfg(target_os = "macos")]
#[test]
fn htj2k_direct_plans_reference_one_copy_of_the_codestream() {
    if !should_run_metal_runtime() {
        return;
    }

    let Ok(device) = j2k_metal_support::system_default_device() else {
        j2k_test_support::metal_device_unavailable_is_skip(module_path!());
        return;
    };
    let options = j2k_native::EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        ..j2k_native::EncodeOptions::default()
    };
    let encode = |components: u16, ht: bool| {
        let pixels = j2k_test_support::gradient_u8(64, 48, usize::from(components));
        if ht {
            j2k_native::encode_htj2k(&pixels, 64, 48, components, 8, false, &options)
        } else {
            j2k_native::encode(&pixels, 64, 48, components, 8, false, &options)
        }
        .expect("encode direct-plan fixture")
    };
    let session = MetalBackendSession::new(device);

    for ht in [true, false] {
        let gray = encode(1, ht);
        let prepared = J2kDecoder::new(&gray)
            .expect("gray decoder")
            .ensure_prepared_direct_gray_plan_with_session(PixelFormat::Gray8, &session)
            .expect("gray prepared plan")
            .expect("supported gray prepared plan");
        let expected = if ht { gray.len() } else { 0 };
        assert_eq!(
            prepared.referenced_input_bytes(),
            Ok(expected),
            "gray ht={ht}"
        );

        let rgb = encode(3, ht);
        let prepared = J2kDecoder::new(&rgb)
            .expect("RGB decoder")
            .ensure_prepared_direct_color_plan_with_session(PixelFormat::Rgb8, &session)
            .expect("RGB prepared plan")
            .expect("supported RGB prepared plan");
        let expected = if ht { rgb.len() } else { 0 };
        assert_eq!(
            prepared.referenced_input_bytes(),
            Ok(expected),
            "RGB ht={ht}"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn repeated_session_hits_share_prepared_plan_owners() {
    if !should_run_metal_runtime() {
        return;
    }

    let Ok(device) = j2k_metal_support::system_default_device() else {
        j2k_test_support::metal_device_unavailable_is_skip(module_path!());
        return;
    };
    let pixels = j2k_test_support::gradient_u8(32, 32, 3);
    let bytes = j2k_native::encode(
        &pixels,
        32,
        32,
        3,
        8,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode RGB cache fixture");
    let session = MetalBackendSession::new(device);
    let request = MetalDecodeRequest::full(PixelFormat::Rgb8, BackendRequest::Metal);

    let mut first = J2kDecoder::new(&bytes).expect("first decoder");
    first
        .decode_request_to_device_with_session(request, &session)
        .expect("first session decode");
    let first_prepared = first
        .native_prepared_direct_color_plan
        .as_ref()
        .expect("first prepared plan")
        .clone();

    let mut second = J2kDecoder::new(&bytes).expect("second decoder");
    second
        .decode_request_to_device_with_session(request, &session)
        .expect("cached session decode");
    let second_prepared = second
        .native_prepared_direct_color_plan
        .as_ref()
        .expect("cached prepared plan");

    assert!(Arc::ptr_eq(&first_prepared, second_prepared));
}

#[cfg(target_os = "macos")]
#[test]
fn explicit_metal_request_does_not_stage_cpu_pixels() {
    if !should_run_metal_runtime() {
        return;
    }

    if j2k_metal_support::system_default_device().is_err() {
        j2k_test_support::metal_device_unavailable_is_skip(module_path!());
        return;
    }

    let result = upload_surface(
        vec![1, 2, 3],
        (1, 1),
        PixelFormat::Rgb8,
        BackendRequest::Metal,
    );

    assert!(matches!(
        result,
        Err(Error::UnsupportedMetalRequest { reason })
            if reason.contains("CPU-staged")
                && reason.contains("explicit")
                && reason.contains("Metal")
    ));
}

#[cfg(target_os = "macos")]
#[test]
fn repeated_region_scaled_color_batch_reuses_prepared_plan() {
    if !should_run_metal_runtime() {
        return;
    }

    if j2k_metal_support::system_default_device().is_err() {
        j2k_test_support::metal_device_unavailable_is_skip(module_path!());
        return;
    }

    let pixels = j2k_test_support::gradient_u8(64, 64, 3);
    let options = j2k_native::EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        ..j2k_native::EncodeOptions::default()
    };
    let input = Arc::<[u8]>::from(
        j2k_native::encode(&pixels, 64, 64, 3, 8, false, &options).expect("encode rgb8"),
    );
    let roi = Rect {
        x: 8,
        y: 8,
        w: 32,
        h: 32,
    };
    let scale = Downscale::Quarter;
    let requests = vec![(input.clone(), roi, scale); 4];
    let _guard = hybrid::region_scaled_color_plan_test_lock_for_test();
    hybrid::reset_region_scaled_color_plan_builds_for_test();

    let surfaces =
        hybrid::decode_region_scaled_color_batch_direct_to_device(&requests, PixelFormat::Rgb8)
            .expect("repeated RGB region-scaled batch");

    assert_eq!(surfaces.len(), requests.len());
    assert_eq!(
        hybrid::region_scaled_color_plan_builds_for_test(),
        1,
        "repeated RGB ROI+scaled batches should build and crop one prepared direct color plan"
    );
}

#[cfg(target_os = "macos")]
mod sampled;

#[cfg(target_os = "macos")]
#[test]
fn auto_full_decode_keeps_tiled_ht_rgb8_on_cpu() {
    use PixelFormat::{Gray8, Rgb8};

    if !should_run_metal_runtime() {
        return;
    }

    // Single-tile RGB8 qualifies from 1024x1024 lossless and 2048x2048 lossy;
    // Gray8 qualifies at 2048x2048 whatever its tiling.
    for (width, height, format, tile_size, reversible, auto_resident) in [
        (1023, 1024, Rgb8, None, true, false),
        (1024, 1024, Rgb8, None, true, true),
        (1024, 1024, Rgb8, Some((1024, 1024)), true, true),
        (1024, 1024, Rgb8, Some((512, 1024)), true, false),
        (1024, 1024, Rgb8, Some((1024, 512)), true, false),
        (1025, 1025, Rgb8, Some((513, 513)), true, false),
        (1024, 1024, Rgb8, None, false, false),
        (2048, 2048, Rgb8, None, false, true),
        (2048, 2048, Rgb8, Some((1024, 2048)), false, false),
        (2048, 2048, Gray8, None, true, true),
        (2048, 2048, Gray8, Some((1024, 2048)), true, true),
    ] {
        let components: u16 = if format == Gray8 { 1 } else { 3 };
        let pixels = j2k_test_support::gradient_u8(width, height, usize::from(components));
        let bytes = j2k_native::encode_htj2k(
            &pixels,
            width,
            height,
            components,
            8,
            false,
            &j2k_native::EncodeOptions {
                reversible,
                tile_size,
                num_decomposition_levels: 2,
                ..j2k_native::EncodeOptions::default()
            },
        )
        .expect("encode routing fixture");
        let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
        let reference = decoder
            .decode_request_to_device(MetalDecodeRequest::full(format, BackendRequest::Cpu))
            .expect("CPU reference");
        for backend in [BackendRequest::Auto, BackendRequest::Metal] {
            let surface = decoder
                .decode_request_to_device(MetalDecodeRequest::full(format, backend))
                .expect("decode");
            let resident = backend == BackendRequest::Metal || auto_resident;
            assert_eq!(
                surface.residency(),
                if resident {
                    SurfaceResidency::MetalResidentDecode
                } else {
                    SurfaceResidency::Host
                },
                "{width}x{height} {format:?} tile={tile_size:?} reversible={reversible} backend={backend:?}"
            );
            assert_eq!(
                surface.backend_kind(),
                if resident {
                    BackendKind::Metal
                } else {
                    BackendKind::Cpu
                }
            );
            assert!(
                surface.as_bytes().expect("output") == reference.as_bytes().expect("reference"),
                "{width}x{height} {format:?} tile={tile_size:?} reversible={reversible} backend={backend:?}"
            );
        }
    }
}
