// SPDX-License-Identifier: MIT OR Apache-2.0

//! Explicit Metal decodes the CPU decoder refuses fail with the CPU's error,
//! before any Metal work.

use super::*;
use j2k::{J2kDecoder as CpuDecoder, J2kError, J2kScratchPool};

const ROI: Rect = Rect {
    x: 2,
    y: 2,
    w: 9,
    h: 7,
};

fn encode_components(components: u16) -> Vec<u8> {
    let (width, height) = (17, 13);
    let pixels: Vec<u8> = (0..width * height * u32::from(components))
        .map(|index| u8::try_from(index % 251).expect("sample fits u8"))
        .collect();
    j2k_native::encode(
        &pixels,
        width,
        height,
        components,
        8,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode layout fixture")
}

fn requests(fmt: PixelFormat) -> [MetalDecodeRequest; 3] {
    [
        MetalDecodeRequest::full(fmt, BackendRequest::Metal),
        MetalDecodeRequest::region(fmt, ROI, BackendRequest::Metal),
        MetalDecodeRequest::scaled(fmt, Downscale::Half, BackendRequest::Metal),
    ]
}

/// The CPU decoder's error for `request`, or `None` when it decodes it.
fn cpu_error(bytes: &[u8], request: MetalDecodeRequest) -> Option<J2kError> {
    let mut decoder = CpuDecoder::new(bytes).expect("CPU decoder");
    let fmt = request.fmt;
    let plan = j2k::DeviceDecodePlan::for_reference_grid(
        decoder.reference_grid(),
        request.op.device_request(),
    )
    .expect("device plan");
    let (width, height) = plan.output_dims();
    let stride = width as usize * fmt.bytes_per_pixel();
    let mut out = vec![0; stride * height as usize];
    let mut pool = J2kScratchPool::new();
    match request.op {
        super::super::MetalDecodeOp::Full => decoder.decode_into(&mut out, stride, fmt).err(),
        super::super::MetalDecodeOp::Region(_) => decoder
            .decode_region_into(&mut pool, &mut out, stride, fmt, plan.source_rect())
            .err(),
        super::super::MetalDecodeOp::Scaled(scale) => decoder
            .decode_scaled_into(&mut pool, &mut out, stride, fmt, scale)
            .err(),
        super::super::MetalDecodeOp::RegionScaled { .. } => unreachable!("not requested"),
    }
}

/// Every request in `formats` fails on the CPU, and explicit Metal fails
/// with the same error without encoding a command buffer.
fn assert_rejected_like_cpu(bytes: &[u8], formats: &[PixelFormat], case: &str) {
    let session = MetalBackendSession::system_default().expect("Metal session");
    for &fmt in formats {
        for request in requests(fmt) {
            let cpu = cpu_error(bytes, request)
                .unwrap_or_else(|| panic!("{case}: the CPU decodes {request:?}"));
            crate::engine::reset_metal_command_buffers_for_test();
            let metal = J2kDecoder::new(bytes)
                .expect("Metal decoder")
                .decode_request_to_device_with_session(request, &session)
                .err()
                .unwrap_or_else(|| panic!("{case}: explicit Metal decoded {request:?}"));
            assert!(
                matches!(&metal, Error::Decode(error) if *error == cpu),
                "{case} {request:?}: Metal {metal:?}, CPU {cpu:?}"
            );
            assert_eq!(
                crate::engine::metal_command_buffers_for_test(),
                0,
                "{case} {request:?}: rejected after Metal work"
            );
        }
    }
}

#[test]
fn colour_the_cpu_cannot_write_is_rejected_before_metal_work() {
    if !should_run_metal_runtime() {
        return;
    }
    // Sixteen components have no colour space a packed format holds; Metal
    // used to decode every one of them before its pack refused them.
    assert_rejected_like_cpu(
        &encode_components(16),
        &[
            PixelFormat::Gray8,
            PixelFormat::Gray16,
            PixelFormat::Rgb8,
            PixelFormat::Rgba8,
            PixelFormat::Rgb16,
        ],
        "16 components",
    );
    assert_rejected_like_cpu(
        &encode_components(3),
        &[PixelFormat::Gray8, PixelFormat::Gray16],
        "RGB as gray",
    );
    assert_rejected_like_cpu(
        &encode_components(1),
        &[PixelFormat::Rgb8, PixelFormat::Rgba8, PixelFormat::Rgb16],
        "gray as RGB",
    );
}
