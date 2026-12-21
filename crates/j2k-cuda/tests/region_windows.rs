// SPDX-License-Identifier: MIT OR Apache-2.0

//! CUDA region decodes that reconstruct only windows of each band return the
//! CPU decoder's samples, wherever the region sits in the image.

#![cfg(feature = "cuda-runtime")]

use j2k_core::{
    BackendRequest, DeviceSurface, Downscale, ImageDecode, ImageDecodeDevice, PixelFormat, Rect,
};
use j2k_cuda::{J2kDecoder, J2kScratchPool, SurfaceResidency};
use j2k_native::{encode, encode_htj2k, EncodeOptions};
use j2k_test_support::cuda_runtime_and_strict_oxide_gate;

const WIDTH: u32 = 600;
const HEIGHT: u32 = 440;

#[test]
fn cuda_scaled_origin_images_and_edge_regions_match_reference_pixels() {
    use j2k::{DeviceDecodePlan, DeviceDecodeRequest};
    use j2k_test_support::{
        OPENJPEG_ORIGIN_23X17_AT_3_5, OPENJPH_ORIGIN_23X17_AT_3_5, ORIGIN_REDUCED_RGB,
    };
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let roi = Rect {
        x: 15,
        y: 9,
        w: 8,
        h: 8,
    };
    for bytes in [OPENJPEG_ORIGIN_23X17_AT_3_5, OPENJPH_ORIGIN_23X17_AT_3_5] {
        let mut device = J2kDecoder::new(bytes).expect("device decoder");
        let mut cpu = j2k::J2kDecoder::new(bytes).expect("CPU decoder");
        for (scale, (dimensions, expected)) in
            [Downscale::Half, Downscale::Quarter, Downscale::Eighth]
                .into_iter()
                .zip(ORIGIN_REDUCED_RGB)
        {
            let surface = device
                .decode_scaled_to_device(PixelFormat::Rgb8, scale, BackendRequest::Cuda)
                .expect("exact scaled surface");
            assert_eq!(surface.dimensions(), dimensions);
            assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
            let mut actual = vec![0; expected.len()];
            surface
                .download_into(&mut actual, dimensions.0 as usize * 3)
                .expect("download");
            assert_eq!(actual, expected);

            let plan = DeviceDecodePlan::for_reference_grid(
                cpu.reference_grid(),
                DeviceDecodeRequest::RegionScaled { roi, scale },
            )
            .expect("edge geometry");
            let dimensions = plan.output_dims();
            let stride = dimensions.0 as usize * 3;
            let mut expected = vec![0; stride * dimensions.1 as usize];
            cpu.decode_region_scaled_into(
                &mut J2kScratchPool::new(),
                &mut expected,
                stride,
                PixelFormat::Rgb8,
                roi,
                scale,
            )
            .expect("CPU edge region");
            let surface = device
                .decode_region_scaled_to_device(PixelFormat::Rgb8, roi, scale, BackendRequest::Cuda)
                .expect("exact scaled edge surface");
            assert_eq!(surface.dimensions(), dimensions);
            assert_eq!(surface.residency(), SurfaceResidency::CudaResidentDecode);
            let mut actual = vec![0; expected.len()];
            surface
                .download_into(&mut actual, stride)
                .expect("download edge");
            assert_eq!(actual, expected);
        }
    }
}

fn codestream(components: u16, reversible: bool, ht: bool) -> Vec<u8> {
    let mut pixels = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            for c in 0..u32::from(components) {
                pixels.push((x * 7 + y * 13 + c * 50 + (x * y) / 97).to_le_bytes()[0]);
            }
        }
    }
    let options = EncodeOptions {
        reversible,
        num_decomposition_levels: 4,
        code_block_width_exp: 3,
        code_block_height_exp: 3,
        ..EncodeOptions::default()
    };
    let encoder = if ht { encode_htj2k } else { encode };
    encoder(&pixels, WIDTH, HEIGHT, components, 8, false, &options).expect("encode source")
}

/// CPU and CUDA decodes of `roi` at `scale`, and the CUDA surface residency.
fn decode_both(
    bytes: &[u8],
    format: PixelFormat,
    channels: usize,
    roi: Rect,
    scale: Downscale,
) -> (Vec<u8>, Vec<u8>, SurfaceResidency) {
    let output = if scale == Downscale::None {
        roi
    } else {
        roi.scaled_covering(scale)
    };
    let stride = output.w as usize * channels;
    let mut cpu = vec![0u8; stride * output.h as usize];
    let mut host = J2kDecoder::new(bytes).expect("host decoder");
    let mut pool = J2kScratchPool::new();
    let mut device = J2kDecoder::new(bytes).expect("decoder");
    let surface = if scale == Downscale::None {
        host.decode_region_into(&mut pool, &mut cpu, stride, format, roi)
            .expect("CPU region decode");
        device.decode_region_to_device(format, roi, BackendRequest::Cuda)
    } else {
        host.decode_region_scaled_into(&mut pool, &mut cpu, stride, format, roi, scale)
            .expect("CPU scaled region decode");
        device.decode_region_scaled_to_device(format, roi, scale, BackendRequest::Cuda)
    }
    .expect("CUDA region decode");
    let mut cuda = vec![0u8; cpu.len()];
    surface
        .download_into(&mut cuda, stride)
        .expect("download region");
    (cpu, cuda, surface.residency())
}

#[test]
fn cuda_region_decodes_match_cpu_wherever_the_region_sits() {
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }

    let rect = |x, y, w, h| Rect { x, y, w, h };
    let regions = [
        (rect(0, 0, 64, 48), Downscale::None),
        (rect(257, 131, 101, 77), Downscale::None),
        (rect(471, 333, 129, 107), Downscale::None),
        (rect(300, 0, 1, 440), Downscale::None),
        (rect(0, 219, 600, 3), Downscale::None),
        (rect(75, 55, 61, 47), Downscale::Half),
    ];
    let mut mismatches = Vec::new();
    for (components, format) in [(1, PixelFormat::Gray8), (3, PixelFormat::Rgb8)] {
        for reversible in [true, false] {
            for ht in [false, true] {
                let bytes = codestream(components, reversible, ht);
                for (roi, scale) in regions {
                    let (cpu, cuda, residency) =
                        decode_both(&bytes, format, usize::from(components), roi, scale);
                    if cuda != cpu || residency != SurfaceResidency::CudaResidentDecode {
                        let differing = cpu.iter().zip(&cuda).filter(|(a, b)| a != b).count();
                        mismatches.push(format!(
                            "{format:?} reversible={reversible} ht={ht} {roi:?} {scale:?}: \
                             {residency:?}, {differing} bytes differ"
                        ));
                    }
                }
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn reused_plans_keep_outputs_and_profile_counts_per_request() {
    use j2k::DeviceDecodeRequest;
    if !cuda_runtime_and_strict_oxide_gate(module_path!()) {
        return;
    }
    let mut session = j2k_cuda::CudaSession::default();
    for (channels, fmt) in [(1, PixelFormat::Gray8), (3, PixelFormat::Rgb8)] {
        let bytes = codestream(channels, true, true);
        let mut decoder = J2kDecoder::new(&bytes).unwrap();
        let mut cpu = j2k::J2kDecoder::new(&bytes).unwrap();
        let mut pool = J2kScratchPool::new();
        let stride = WIDTH as usize * fmt.bytes_per_pixel();
        let mut expected = vec![0; HEIGHT as usize * stride];
        cpu.decode_into(&mut expected, stride, fmt).unwrap();
        let mut counts = None;
        for round in 0..3 {
            let (surface, report) = decoder
                .decode_to_device_with_session_and_profile(fmt, &mut session)
                .unwrap();
            let mut actual = vec![0; expected.len()];
            surface.download_into(&mut actual, stride).unwrap();
            assert_eq!(actual, expected);
            let current = (
                report.block_count,
                report.payload_bytes,
                report.dispatch_count,
            );
            assert!(report.block_count > 0 && report.payload_bytes > 0);
            assert_eq!(*counts.get_or_insert(current), current);
            if round == 1 {
                assert_eq!((report.plan_us, report.flatten_us), (0, 0));
                for x in [11, 11, 29] {
                    let roi = Rect {
                        x,
                        y: 13,
                        w: 64,
                        h: 48,
                    };
                    let crop = decoder
                        .decode_request_to_device_with_session(
                            fmt,
                            DeviceDecodeRequest::Region { roi },
                            &mut session,
                        )
                        .unwrap();
                    let pitch = roi.w as usize * fmt.bytes_per_pixel();
                    let mut pixels = vec![0; roi.h as usize * pitch];
                    let mut reference = vec![0; pixels.len()];
                    crop.download_into(&mut pixels, pitch).unwrap();
                    cpu.decode_region_into(&mut pool, &mut reference, pitch, fmt, roi)
                        .unwrap();
                    assert_eq!(pixels, reference);
                }
            }
        }
    }
}
