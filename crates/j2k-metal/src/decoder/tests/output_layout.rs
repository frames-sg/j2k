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

#[test]
fn non_srgb_rgb_profile_is_rejected_before_metal_work() {
    if !should_run_metal_runtime() {
        return;
    }
    // ROMM RGB resolves to a three-channel ProPhoto ICC profile.
    let bytes = j2k_test_support::wrap_jp2_codestream(&encode_components(3), 17, 13, 3, 8, 21);
    let formats = [PixelFormat::Rgb8, PixelFormat::Rgba8];
    for fmt in formats {
        assert!(super::super::output_layout_is_rejected(&bytes, fmt));
    }
    assert_rejected_like_cpu(&bytes, &formats, "ROMM RGB");
}

#[test]
fn srgb_profile_keeps_rgb_samples_on_metal() {
    if !should_run_metal_runtime() {
        return;
    }
    let profile = moxcms::ColorProfile::new_srgb().encode().unwrap();
    let session = MetalBackendSession::system_default().unwrap();
    for side in [32_u32, 1024] {
        let pixels: Vec<_> = (0..side * side * 3)
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        let stream = j2k_native::encode_htj2k(
            &pixels,
            side,
            side,
            3,
            8,
            false,
            &j2k_native::EncodeOptions {
                reversible: true,
                num_decomposition_levels: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let file = j2k::wrap_j2k_codestream(
            &stream,
            j2k::J2kFileWrapOptions::jph().with_color(j2k::J2kFileColorSpec::IccProfile(&profile)),
        )
        .unwrap();
        let mut metal = J2kDecoder::new(&file).unwrap();
        let mut cpu = CpuDecoder::new(&file).unwrap();
        let mut pool = J2kScratchPool::new();
        for fmt in [PixelFormat::Rgb8, PixelFormat::Rgba8] {
            for mut request in requests(fmt) {
                if side == 1024 {
                    if fmt != PixelFormat::Rgb8
                        || !matches!(request.op, super::super::MetalDecodeOp::Full)
                    {
                        continue;
                    }
                    request.backend = BackendRequest::Auto;
                }
                let plan = j2k::DeviceDecodePlan::for_reference_grid(
                    cpu.reference_grid(),
                    request.op.device_request(),
                )
                .unwrap();
                let (w, h) = plan.output_dims();
                let stride = w as usize * fmt.bytes_per_pixel();
                let mut expected = vec![0; stride * h as usize];
                match request.op {
                    super::super::MetalDecodeOp::Full => {
                        cpu.decode_into(&mut expected, stride, fmt).unwrap()
                    }
                    super::super::MetalDecodeOp::Region(roi) => cpu
                        .decode_region_into(&mut pool, &mut expected, stride, fmt, roi)
                        .unwrap(),
                    super::super::MetalDecodeOp::Scaled(scale) => cpu
                        .decode_scaled_into(&mut pool, &mut expected, stride, fmt, scale)
                        .unwrap(),
                    super::super::MetalDecodeOp::RegionScaled { .. } => {
                        unreachable!("not requested")
                    }
                };
                let surface = metal
                    .decode_request_to_device_with_session(request, &session)
                    .unwrap();
                assert_eq!(surface.backend_kind(), BackendKind::Metal);
                let mut actual = vec![0; expected.len()];
                surface.download_into(&mut actual, stride).unwrap();
                assert_eq!(actual, expected, "{request:?}");
            }
        }
    }
}

/// Three lossless components of 12, 10 and 12 bits. The component encoder
/// writes one tile only, so a tiled image is a 12-bit one whose SIZ marker
/// says its second component has 10 bits.
fn mixed_precision(ht: bool, tile_size: Option<(u32, u32)>, offset: u16) -> Vec<u8> {
    let (width, height) = (24_u32, 20_u32);
    let depths = [12_u8, if tile_size.is_some() { 12 } else { 10 }, 12];
    let data: Vec<Vec<u8>> = depths
        .iter()
        .enumerate()
        .map(|(component, &depth)| {
            let mask = (1_u32 << depth) - 1;
            (0..width * height)
                .flat_map(|index| {
                    let component = u32::try_from(component).expect("component fits u32");
                    let value = (index * 37 + component * 500 + u32::from(offset)) & mask;
                    u16::try_from(value).expect("sample fits u16").to_le_bytes()
                })
                .collect()
        })
        .collect();
    let options = j2k_native::EncodeOptions {
        reversible: true,
        num_decomposition_levels: 2,
        use_ht_block_coding: ht,
        tile_size,
        ..j2k_native::EncodeOptions::default()
    };
    if tile_size.is_some() {
        let pixels: Vec<u8> = (0..data[0].len() / 2)
            .flat_map(|sample| {
                data.iter()
                    .flat_map(move |plane| [plane[2 * sample], plane[2 * sample + 1]])
            })
            .collect();
        let mut bytes = j2k_native::encode(&pixels, width, height, 3, 12, false, &options)
            .expect("encode tiled fixture");
        let siz = bytes
            .windows(2)
            .position(|marker| marker == [0xff, 0x51])
            .expect("SIZ");
        // Ssiz of component 1: precision minus one.
        bytes[siz + 43] = 9;
        return bytes;
    }
    let planes: Vec<_> = data
        .iter()
        .zip(depths)
        .map(|(data, bit_depth)| j2k_native::EncodeTypedComponentPlane {
            data,
            x_rsiz: 1,
            y_rsiz: 1,
            bit_depth,
            signed: false,
        })
        .collect();
    j2k_native::encode_typed_component_planes_53(&planes, width, height, &options)
        .expect("encode mixed-precision fixture")
}

#[test]
fn sixteen_bit_output_of_mixed_precision_is_rejected_before_metal_work() {
    if !should_run_metal_runtime() {
        return;
    }
    for ht in [false, true] {
        for tile_size in [None, Some((16, 16))] {
            let case = format!("mixed precision ht={ht} tiles={tile_size:?}");
            let bytes = mixed_precision(ht, tile_size, 0);
            assert_rejected_like_cpu(&bytes, &[PixelFormat::Gray16, PixelFormat::Rgb16], &case);

            // Batched tile requests take the direct color routes: a
            // repeated input, and two distinct inputs.
            let other = mixed_precision(ht, tile_size, 1);
            for second in [&bytes, &other] {
                for request in requests(PixelFormat::Rgb16) {
                    let cpu = cpu_error(&bytes, request).expect("the CPU rejects 16-bit output");
                    let mut batch = crate::MetalTileBatch::new();
                    for input in [&bytes, second] {
                        batch
                            .push_shared_tile_request(Arc::from(input.as_slice()), request)
                            .expect("queue tile request");
                    }
                    let metal = batch
                        .decode_all()
                        .err()
                        .unwrap_or_else(|| panic!("{case}: tile batch decoded {request:?}"));
                    assert!(
                        matches!(&metal, Error::Decode(error) if *error == cpu),
                        "{case} tile batch {request:?}: Metal {metal:?}, CPU {cpu:?}"
                    );
                }
            }

            // Eight-bit output scales each component by its own precision,
            // as the CPU does.
            let session = MetalBackendSession::system_default().expect("Metal session");
            for fmt in [PixelFormat::Rgb8, PixelFormat::Rgba8] {
                for request in requests(fmt) {
                    assert!(cpu_error(&bytes, request).is_none(), "{case} {request:?}");
                    let surface = J2kDecoder::new(&bytes)
                        .expect("Metal decoder")
                        .decode_request_to_device_with_session(request, &session)
                        .unwrap_or_else(|error| panic!("{case} {request:?}: {error:?}"));
                    let cpu = J2kDecoder::new(&bytes)
                        .expect("decoder")
                        .decode_request_to_host_surface(MetalDecodeRequest {
                            backend: BackendRequest::Cpu,
                            ..request
                        })
                        .expect("CPU decode");
                    assert_eq!(surface.residency(), SurfaceResidency::MetalResidentDecode);
                    assert!(
                        surface.as_bytes().expect("Metal bytes")
                            == cpu.as_bytes().expect("CPU bytes"),
                        "{case} {request:?}: Metal differs from the CPU"
                    );
                }
            }
        }
    }
}
