// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

fn auto_selected_backend(codestream: &[u8], request: MetalDecodeRequest) -> (BackendKind, Vec<u8>) {
    let mut decoder = J2kDecoder::new(codestream).expect("Auto decoder");
    let routed = decoder
        .decode_request_to_device_with_report(request)
        .expect("Auto decode");
    let bytes = routed.surface.as_bytes().expect("Auto bytes").into_owned();
    (routed.report.selected_backend, bytes)
}

fn cpu_bytes(codestream: &[u8], request: MetalDecodeRequest) -> Vec<u8> {
    J2kDecoder::new(codestream)
        .expect("CPU decoder")
        .decode_request_to_device(MetalDecodeRequest {
            backend: BackendRequest::Cpu,
            ..request
        })
        .expect("CPU decode")
        .as_bytes()
        .expect("CPU bytes")
        .into_owned()
}

#[test]
fn auto_routes_ht_full_and_half_scale_decodes_from_the_measured_sizes() {
    if !should_run_metal_runtime() {
        return;
    }

    let encode = |(width, height), reversible| {
        let pixels = j2k_test_support::gradient_u8(width, height, 3);
        encode_htj2k(
            &pixels,
            width,
            height,
            3,
            8,
            false,
            &EncodeOptions {
                reversible,
                num_decomposition_levels: 6,
                ..EncodeOptions::default()
            },
        )
        .expect("encode HTJ2K routing fixture")
    };
    let full = MetalDecodeRequest::full(PixelFormat::Rgb8, BackendRequest::Auto);
    let half = MetalDecodeRequest::scaled(PixelFormat::Rgb8, Downscale::Half, BackendRequest::Auto);

    // Lossless full decodes qualify from 1024x1024 and half-scale decodes
    // from a 1024x1024 output, so a 1024x1024 image decodes fully on Metal
    // and at half scale on the CPU. Lossy (9/7) images qualify for both at
    // 2048x2048 and stay on the CPU at 1024x1024. Every route matches the
    // CPU byte for byte.
    for (dimensions, reversible, full_backend, half_backend) in [
        ((1024, 1024), true, BackendKind::Metal, BackendKind::Cpu),
        ((1024, 1024), false, BackendKind::Cpu, BackendKind::Cpu),
        ((2048, 2048), false, BackendKind::Metal, BackendKind::Metal),
    ] {
        let codestream = encode(dimensions, reversible);
        for (request, expected) in [(full, full_backend), (half, half_backend)] {
            let (backend, actual) = auto_selected_backend(&codestream, request);
            assert_eq!(
                backend, expected,
                "{dimensions:?} reversible={reversible} {request:?}"
            );
            assert_eq!(
                actual,
                cpu_bytes(&codestream, request),
                "{dimensions:?} reversible={reversible} {request:?}"
            );
        }
    }
}
