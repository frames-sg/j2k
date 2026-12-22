// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use j2k_native::{encode_with_roi_regions, EncodeRoiRegion};

#[test]
fn reversible_htj2k_roi_decode_uses_metal_and_matches_cpu_exactly() {
    if !should_run_metal_runtime() {
        return;
    }

    let width = 64_u32;
    let height = 64_u32;
    let pixels = j2k_test_support::gradient_u8(width, height, 1);
    let bytes = encode_with_roi_regions(
        &pixels,
        width,
        height,
        1,
        8,
        false,
        &EncodeOptions {
            reversible: true,
            use_ht_block_coding: true,
            num_decomposition_levels: 1,
            ..EncodeOptions::default()
        },
        &[EncodeRoiRegion {
            component: 0,
            x: 8,
            y: 12,
            width: 40,
            height: 36,
            shift: 12,
        }],
    )
    .expect("encode reversible HTJ2K ROI fixture");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let mut host = vec![0_u8; (width * height) as usize];
    host_decoder
        .decode_into(&mut host, width as usize, PixelFormat::Gray8)
        .expect("host decode");

    let options = {
        let mut options = BatchDecodeOptions::default();
        options.layout = BatchLayout::Nhwc;
        options
    };
    let mut decoder =
        MetalBatchDecoder::system_default_with_options(options).expect("Metal decoder");
    let batch = decoder
        .decode_batch(vec![EncodedImage::full(Arc::from(bytes))])
        .expect("Metal decode");

    assert!(batch.errors().is_empty(), "{:?}", batch.errors());
    assert!(
        batch.group_errors().is_empty(),
        "{:?}",
        batch.group_errors()
    );
    let group = &batch.groups()[0];
    assert!(
        group.dispatch_report().tier1 > 0,
        "ROI fixture must execute Metal Tier-1"
    );
    assert_eq!(
        group.surfaces()[0]
            .as_bytes()
            .expect("decoded surface bytes"),
        host
    );
}

#[test]
fn single_image_htj2k_roi_with_rgn_matches_cpu_on_metal() {
    if !should_run_metal_runtime() {
        return;
    }

    let bytes = fixture_ht_roi_rgb();
    let roi = Rect {
        x: 0,
        y: 0,
        w: 1,
        h: 2,
    };
    let session = MetalBackendSession::system_default().expect("Metal session");
    let mut cpu_decoder = J2kDecoder::new(&bytes).expect("CPU decoder");
    let cpu = cpu_decoder
        .decode_request_to_device_with_session(
            MetalDecodeRequest::region(PixelFormat::Rgb8, roi, BackendRequest::Cpu),
            &session,
        )
        .expect("CPU ROI decode");
    let mut metal_decoder = J2kDecoder::new(&bytes).expect("Metal decoder");
    let metal = metal_decoder
        .decode_request_to_device_with_session(
            MetalDecodeRequest::region(PixelFormat::Rgb8, roi, BackendRequest::Metal),
            &session,
        )
        .expect("generic Metal ROI fallback");

    assert_eq!(metal.backend_kind(), BackendKind::Metal);
    assert_eq!(
        metal.as_bytes().expect("Metal ROI output"),
        cpu.as_bytes().expect("CPU ROI output")
    );
}

/// A ROI shift of 16 gives the HH band of a 13-bit image 31 bitplanes, which
/// an HT block codes in one cleanup pass down to bitplane 0: 30 missing MSBs,
/// the `MagSgn` case of `p == 0` and 32-bit sample widths. Metal decodes it as
/// the CPU does, single-image and batched.
#[test]
fn htj2k_roi_with_31_bitplanes_decodes_on_metal_as_on_the_cpu() {
    if !should_run_metal_runtime() {
        return;
    }

    let (width, height) = (32_u32, 32_u32);
    let samples: Vec<u16> = (0..width * height)
        .map(|index| {
            let (x, y) = (index % width, index / width);
            // Alternating extremes give the high-pass bands their largest
            // coefficients.
            let value = if (x + y) % 2 == 0 {
                8191 - (x * 7 + y)
            } else {
                x * 3 + y * 5
            };
            u16::try_from(value).expect("13-bit sample")
        })
        .collect();
    let pixels: Vec<u8> = samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    let bytes = encode_with_roi_regions(
        &pixels,
        width,
        height,
        1,
        13,
        false,
        &EncodeOptions {
            reversible: true,
            use_ht_block_coding: true,
            num_decomposition_levels: 1,
            ..EncodeOptions::default()
        },
        &[EncodeRoiRegion {
            component: 0,
            x: 4,
            y: 4,
            width: 20,
            height: 20,
            shift: 16,
        }],
    )
    .expect("encode 31-bitplane HTJ2K ROI fixture");

    let mut host_decoder = J2kDecoder::new(&bytes).expect("host decoder");
    let stride = width as usize * 2;
    let mut host = vec![0_u8; stride * height as usize];
    host_decoder
        .decode_into(&mut host, stride, PixelFormat::Gray16)
        .expect("host decode");

    let session = MetalBackendSession::system_default().expect("Metal session");
    let mut decoder = J2kDecoder::new(&bytes).expect("Metal decoder");
    let surface = decoder
        .decode_request_to_device_with_session(
            MetalDecodeRequest::full(PixelFormat::Gray16, BackendRequest::Metal),
            &session,
        )
        .expect("explicit Metal decode of 31 bitplanes");
    assert_eq!(surface.backend_kind(), BackendKind::Metal);
    assert_eq!(surface.as_bytes().expect("Metal samples").as_ref(), host);

    let options = {
        let mut options = BatchDecodeOptions::default();
        options.layout = BatchLayout::Nhwc;
        options
    };
    let batch = MetalBatchDecoder::system_default_with_options(options)
        .expect("Metal batch decoder")
        .decode_batch(vec![EncodedImage::full(Arc::from(bytes))])
        .expect("Metal batch decode");
    assert!(batch.errors().is_empty(), "{:?}", batch.errors());
    assert!(
        batch.group_errors().is_empty(),
        "{:?}",
        batch.group_errors()
    );
    assert_eq!(
        batch.groups()[0].surfaces()[0]
            .as_bytes()
            .expect("Metal batch samples")
            .as_ref(),
        host
    );
}
