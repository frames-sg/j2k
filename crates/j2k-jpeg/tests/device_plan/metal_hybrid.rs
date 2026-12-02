// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hybrid Metal decode eligibility: explicit Metal accepts exactly what CPU
//! decode accepts, resolving to the fast-packet kernels where they apply and
//! to hybrid decode everywhere else.

use j2k_core::BackendRequest;
use j2k_jpeg::{
    metal_hybrid_eligibility, Decoder, JpegCapabilityReport, JpegCapabilityRequest, JpegDecodeOp,
    JpegResolvedDecodePath,
};

use super::support::{Downscale, PixelFormat, Rect, BASELINE_420};

fn report(input: &[u8], op: JpegDecodeOp, fmt: PixelFormat) -> JpegCapabilityReport {
    JpegCapabilityReport::inspect(input, JpegCapabilityRequest { op, fmt })
        .expect("capability report")
}

#[test]
fn fast_packet_jpeg_resolves_to_the_metal_fast_path() {
    let report = report(BASELINE_420, JpegDecodeOp::Full, PixelFormat::Rgb8);

    assert!(report.metal_fast.eligible);
    assert!(report.metal_hybrid().eligible);
    assert_eq!(
        report.resolve_path(BackendRequest::Metal),
        JpegResolvedDecodePath::MetalFast
    );
}

/// Identity-RGB 4:4:4 takes the same 4:4:4 fast packet as YCbCr: its kernels
/// skip the color transform (`PlaneMode::Rgb`).
#[test]
fn identity_rgb_444_jpeg_resolves_to_the_metal_fast_path() {
    let input = j2k_test_support::rgb_app14_8x8_jpeg();
    let report = report(&input, JpegDecodeOp::Full, PixelFormat::Rgb8);

    assert!(report.device.matches_fast_444);
    assert!(report.metal_fast.eligible);
    assert_eq!(
        report.resolve_path(BackendRequest::Metal),
        JpegResolvedDecodePath::MetalFast
    );
}

#[test]
fn jpeg_classes_outside_the_fast_path_resolve_to_hybrid_metal_decode() {
    let lossless = j2k_test_support::lossless_matrix_cases()
        .into_iter()
        .find(|case| case.is_gray() && case.precision == 16 && case.restart_rows == 0)
        .expect("16-bit grayscale lossless case")
        .jpeg;
    let cases: [(&str, Vec<u8>, PixelFormat); 5] = [
        (
            "grayscale",
            j2k_test_support::baseline_grayscale_jpeg(37, 29),
            PixelFormat::Gray8,
        ),
        (
            "progressive",
            j2k_test_support::progressive_8x8_jpeg(),
            PixelFormat::Rgba8,
        ),
        (
            "cmyk",
            j2k_test_support::cmyk_16x16_420_jpeg(),
            PixelFormat::Rgb8,
        ),
        (
            "12-bit",
            j2k_test_support::extended_12bit_ycbcr_420_32x32_jpeg(),
            PixelFormat::Rgb16,
        ),
        ("lossless", lossless.to_vec(), PixelFormat::Gray16),
    ];
    let ops = [
        JpegDecodeOp::Full,
        JpegDecodeOp::Scaled(Downscale::Quarter),
        JpegDecodeOp::RegionScaled {
            roi: Rect {
                x: 1,
                y: 2,
                w: 5,
                h: 4,
            },
            scale: Downscale::Half,
        },
    ];
    for (name, input, fmt) in &cases {
        for op in ops {
            let report = report(input, op, *fmt);

            assert!(report.cpu.eligible, "{name} {op:?}");
            assert!(!report.metal_fast.eligible, "{name} {op:?}");
            assert!(report.metal_hybrid().eligible, "{name} {op:?}");
            assert_eq!(
                report.resolve_path(BackendRequest::Metal),
                JpegResolvedDecodePath::MetalHybrid,
                "{name} {op:?}"
            );
            // Auto stays on the CPU until measured workload evidence promotes it.
            assert_eq!(
                report.resolve_path(BackendRequest::Auto),
                JpegResolvedDecodePath::CpuHost,
                "{name} {op:?}"
            );
        }
    }
}

#[test]
fn hybrid_metal_rejects_what_cpu_decode_rejects_with_metal_wording() {
    let cases = [
        (
            j2k_test_support::progressive_8x8_jpeg(),
            PixelFormat::Rgb16,
            "for 8-bit JPEG",
        ),
        (
            j2k_test_support::extended_12bit_rgb_8x8_jpeg(),
            PixelFormat::Rgb8,
            "for 12-bit JPEG",
        ),
        (
            j2k_test_support::extended_12bit_ycbcr_8x8_jpeg(),
            PixelFormat::Gray16,
            "for 12-bit JPEG",
        ),
    ];
    for (input, fmt, wording) in cases {
        let report = report(&input, JpegDecodeOp::Full, fmt);

        assert!(!report.cpu.eligible, "{fmt:?}");
        let hybrid = report.metal_hybrid();
        assert!(!hybrid.eligible, "{fmt:?}");
        let reason = hybrid.reason.expect("rejection reason");
        assert!(
            reason.starts_with("JPEG Metal") && reason.contains(wording),
            "{reason}"
        );
        assert_eq!(
            report.resolve_path(BackendRequest::Metal),
            JpegResolvedDecodePath::Rejected {
                backend: BackendRequest::Metal,
                reason,
            }
        );
    }
}

#[test]
fn hybrid_metal_eligibility_matches_cpu_eligibility_across_the_matrices() {
    let formats = [
        PixelFormat::Gray8,
        PixelFormat::Rgb8,
        PixelFormat::Rgba8,
        PixelFormat::Gray16,
        PixelFormat::Rgb16,
        PixelFormat::Rgba16,
    ];
    let inputs = j2k_test_support::scaled_matrix_cases()
        .into_iter()
        .map(|case| case.jpeg)
        .chain(
            j2k_test_support::lossless_matrix_cases()
                .into_iter()
                .map(|case| case.jpeg),
        );
    for input in inputs {
        let Ok(decoder) = Decoder::new(input) else {
            continue;
        };
        for fmt in formats {
            let request = JpegCapabilityRequest {
                op: JpegDecodeOp::Full,
                fmt,
            };
            let report = JpegCapabilityReport::for_decoder(&decoder, request);
            assert_eq!(
                metal_hybrid_eligibility(decoder.info(), request).eligible,
                report.cpu.eligible,
                "{:?} {fmt:?}",
                decoder.info().sof_kind
            );
        }
    }
}

/// `jpeg` damaged one way at a time: each restart marker (up to twelve)
/// renumbered, and the scan cut at each eighth and closed with EOI.
fn damaged_variants(jpeg: &[u8]) -> Vec<Vec<u8>> {
    let sos = jpeg
        .windows(2)
        .position(|marker| marker == [0xff, 0xda])
        .expect("SOS");
    let scan_start = sos + 2 + usize::from(u16::from_be_bytes([jpeg[sos + 2], jpeg[sos + 3]]));
    let scan_end = jpeg.len() - 2;
    let mut variants = Vec::new();
    for at in (scan_start..scan_end)
        .filter(|&at| jpeg[at] == 0xff && (0xd0..=0xd7).contains(&jpeg[at + 1]))
        .take(12)
    {
        let mut bytes = jpeg.to_vec();
        bytes[at + 1] = 0xd0 | ((bytes[at + 1] + 1) & 0x07);
        variants.push(bytes);
    }
    for eighth in 1..8 {
        let mut cut = scan_start + (scan_end - scan_start) * eighth / 8;
        if jpeg[cut - 1] == 0xff {
            cut -= 1;
        }
        let mut bytes = jpeg[..cut].to_vec();
        bytes.extend_from_slice(&[0xff, 0xd9]);
        variants.push(bytes);
    }
    variants
}

/// The device coefficient decode of a request reads exactly the MCUs CPU
/// decode of the same request reads, so a damaged stream fails one exactly
/// when it fails the other: regions above or below the damage decode, and
/// regions that read it fail, on every route (fast RGB rows, generic RGB
/// and component rows, scaled).
/// Restart-coded and plain images of each fast-packet layout, and restart-coded
/// grayscale.
fn request_parity_seeds() -> Vec<(&'static str, Vec<u8>)> {
    use j2k_jpeg::{
        encode_jpeg_baseline, JpegBackend, JpegEncodeOptions, JpegSamples, JpegSubsampling,
    };
    let encode = |subsampling, (width, height), restart_interval| {
        let rgb = j2k_test_support::gpu_bench_rgb8(width, height);
        encode_jpeg_baseline(
            JpegSamples::Rgb8 {
                data: &rgb,
                width,
                height,
            },
            JpegEncodeOptions {
                quality: 85,
                subsampling,
                restart_interval,
                backend: JpegBackend::Cpu,
            },
        )
        .expect("encode")
        .data
    };
    vec![
        (
            "422_restart1",
            encode(JpegSubsampling::Ybr422, (48, 32), Some(1)),
        ),
        (
            "420_restart2",
            encode(JpegSubsampling::Ybr420, (64, 48), Some(2)),
        ),
        (
            "444_restart",
            j2k_test_support::JPEG_BASELINE_444_RESTART_67X45.to_vec(),
        ),
        ("444", encode(JpegSubsampling::Ybr444, (48, 40), None)),
        ("420", encode(JpegSubsampling::Ybr420, (64, 48), None)),
        (
            "gray_restart",
            j2k_test_support::restart_coded_grayscale_jpeg(41, 23),
        ),
    ]
}

/// The middle half, the top and bottom thirds, and the bottom-right pixel.
const fn parity_regions((w, h): (u32, u32)) -> [Rect; 4] {
    [
        Rect {
            x: w / 4,
            y: h / 4,
            w: w / 2,
            h: h / 2,
        },
        Rect {
            x: 0,
            y: 0,
            w,
            h: h / 3,
        },
        Rect {
            x: w / 3,
            y: h - h / 3,
            w: w - w / 3,
            h: h / 3,
        },
        Rect {
            x: w - 1,
            y: h - 1,
            w: 1,
            h: 1,
        },
    ]
}

/// The device coefficient decode of a request reads exactly the MCUs CPU
/// decode of the same request reads, so a damaged stream fails one exactly
/// when it fails the other: regions above or below the damage decode, and
/// regions that read it fail, on every route (fast RGB rows, generic RGB
/// and component rows, scaled).
#[test]
fn device_request_decode_accepts_exactly_what_cpu_decode_accepts() {
    use j2k_jpeg::adapter::{decode_device_dct_request_into, device_dct_layout};
    use j2k_jpeg::DecodeRequest;
    let (mut compared, mut damaged_but_decoded) = (0, 0);
    for (name, jpeg) in request_parity_seeds() {
        let regions = parity_regions(Decoder::new(&jpeg).expect("seed").info().dimensions);
        for (index, bytes) in damaged_variants(&jpeg).iter().enumerate() {
            let Ok(decoder) = Decoder::new(bytes) else {
                continue;
            };
            let blocks = device_dct_layout(&decoder)
                .and_then(|layout| layout.total_blocks())
                .expect("layout");
            for fmt in [PixelFormat::Rgb8, PixelFormat::Rgba8, PixelFormat::Gray8] {
                for scale in [Downscale::None, Downscale::Half] {
                    for roi in regions {
                        let cpu = decoder.decode_request(DecodeRequest {
                            fmt,
                            region: Some(roi),
                            scale,
                        });
                        let request = JpegCapabilityRequest {
                            op: JpegDecodeOp::RegionScaled { roi, scale },
                            fmt,
                        };
                        let mut storage = vec![[0_i16; 64]; blocks];
                        let device =
                            decode_device_dct_request_into(&decoder, request, None, &mut storage);
                        assert_eq!(
                            cpu.is_ok(),
                            device.is_ok(),
                            "{name} variant {index} {fmt:?} {scale:?} {roi:?}: cpu {:?}, device {device:?}",
                            cpu.as_ref().err()
                        );
                        compared += 1;
                        damaged_but_decoded += usize::from(cpu.is_ok());
                    }
                }
            }
        }
    }
    assert!(compared > 1000, "compared {compared}");
    assert!(
        damaged_but_decoded > 100,
        "only {damaged_but_decoded} damaged requests decoded"
    );
}
