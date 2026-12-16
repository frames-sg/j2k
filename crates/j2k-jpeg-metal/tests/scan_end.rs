// SPDX-License-Identifier: MIT OR Apache-2.0

//! What may follow a JPEG scan's last MCU, decoded on Metal under the strict
//! and lenient policies. Explicit Metal decodes, single and batched, must
//! accept exactly what CPU decode with the same policy accepts and return
//! its bytes, for fast-packet and hybrid images alike. Fast-packet images
//! that CPU decode accepts without a recovery, fill bytes before EOI or the
//! end of the input included, decode on the GPU-only route.
#![cfg(target_os = "macos")]

use j2k_core::{
    BackendRequest, DeviceSubmission, Downscale, PixelFormat, Rect, SurfaceResidency,
    TileBatchDecodeSubmit,
};
use j2k_jpeg::adapter::JpegCachedPlan;
use j2k_jpeg::{DecodeOptions, DecodeRequest, DecoderContext, JpegView};
use j2k_jpeg_metal::{
    Codec, Decoder, MetalBackendSession, MetalDecodeRequest, MetalSession, ScratchPool,
};
use j2k_test_support::{jpeg_scan_tail_cases, with_jpeg_scan_tail, ScanTailOutcome};

fn should_run_metal_runtime() -> bool {
    j2k_test_support::metal_runtime_gate(module_path!())
}

fn seed(subsampling: j2k_jpeg::JpegSubsampling, size: (u32, u32), restart: Option<u16>) -> Vec<u8> {
    let (width, height) = size;
    let rgb = j2k_test_support::gpu_bench_rgb8(width, height);
    let gray = rgb.iter().step_by(3).copied().collect::<Vec<_>>();
    let samples = if subsampling == j2k_jpeg::JpegSubsampling::Gray {
        j2k_jpeg::JpegSamples::Gray8 {
            data: &gray,
            width,
            height,
        }
    } else {
        j2k_jpeg::JpegSamples::Rgb8 {
            data: &rgb,
            width,
            height,
        }
    };
    j2k_jpeg::encode_jpeg_baseline(
        samples,
        j2k_jpeg::JpegEncodeOptions {
            quality: 85,
            subsampling,
            restart_interval: restart,
            backend: j2k_jpeg::JpegBackend::Cpu,
        },
    )
    .expect("encode seed")
    .data
}

/// Seeds on the fast-packet kernels (4:2:0, 4:2:2, 4:4:4, with and without
/// restart intervals) and on the hybrid route (grayscale), with whether
/// they have a fast packet.
fn seeds() -> Vec<(&'static str, Vec<u8>, PixelFormat, bool)> {
    use j2k_jpeg::JpegSubsampling::{Gray, Ybr420, Ybr422, Ybr444};
    vec![
        ("420", seed(Ybr420, (64, 48), None), PixelFormat::Rgb8, true),
        (
            "420-restart2",
            seed(Ybr420, (64, 48), Some(2)),
            PixelFormat::Rgb8,
            true,
        ),
        (
            "422-restart1",
            seed(Ybr422, (48, 32), Some(1)),
            PixelFormat::Rgb8,
            true,
        ),
        (
            "444-restart3",
            seed(Ybr444, (48, 40), Some(3)),
            PixelFormat::Rgb8,
            true,
        ),
        (
            "gray",
            seed(Gray, (40, 24), None),
            PixelFormat::Gray8,
            false,
        ),
    ]
}

/// Whether explicit Metal decodes `bytes` on its GPU-only route, the
/// fast-packet kernels, rather than the hybrid route of CPU entropy decode
/// and Metal reconstruction. Metal decoders, sessions and tile batches keep
/// the packet of the plan `JpegCachedPlan` builds for the input when any
/// decoder may decode it, and send a Gray8, Rgb8 or Rgba8 request with a
/// packet to the kernels; an image whose scan end needs a recovery has no
/// such packet.
fn on_gpu_only_route(bytes: &[u8]) -> bool {
    JpegView::parse(bytes)
        .ok()
        .and_then(|view| JpegCachedPlan::build_from_view_with_decoder(view, 0).ok())
        .is_some_and(|(plan, _)| plan.fast_packet().is_some())
}

fn requests(fmt: PixelFormat, (width, height): (u32, u32)) -> Vec<DecodeRequest> {
    let rect = |x, y, w, h| j2k_jpeg::Rect { x, y, w, h };
    vec![
        DecodeRequest::full(fmt),
        DecodeRequest::region(fmt, rect(0, 0, width / 2, 8)),
        DecodeRequest::region(fmt, rect(width / 4, height - 4, width / 2, 4)),
        DecodeRequest::scaled(fmt, Downscale::Half),
    ]
}

fn metal_request(request: DecodeRequest) -> MetalDecodeRequest {
    match request.region {
        None => MetalDecodeRequest::scaled(request.fmt, request.scale, BackendRequest::Metal),
        Some(roi) => MetalDecodeRequest::region_scaled(
            request.fmt,
            Rect {
                x: roi.x,
                y: roi.y,
                w: roi.w,
                h: roi.h,
            },
            request.scale,
            BackendRequest::Metal,
        ),
    }
}

fn options(strict: bool) -> DecodeOptions {
    DecodeOptions::default().with_strict(strict)
}

fn cpu_decode(
    bytes: &[u8],
    strict: bool,
    request: DecodeRequest,
) -> Result<Vec<u8>, j2k_jpeg::JpegError> {
    let view = JpegView::parse_with_options(bytes, options(strict))?;
    j2k_jpeg::Decoder::from_view(view)
        .and_then(|decoder| decoder.decode_request(request))
        .map(|(pixels, _)| pixels)
}

fn metal_bytes(surface: &j2k_jpeg_metal::Surface) -> Result<Vec<u8>, String> {
    if surface.residency() != SurfaceResidency::MetalResidentDecode {
        return Err(format!("residency {:?}", surface.residency()));
    }
    surface
        .as_bytes()
        .map(std::borrow::Cow::into_owned)
        .map_err(|error| error.to_string())
}

/// Record a failure unless Metal accepted exactly what CPU decode accepted,
/// with the same bytes. Returns whether CPU decode accepted it.
fn compare(
    label: &str,
    cpu: Result<Vec<u8>, j2k_jpeg::JpegError>,
    metal: Result<Vec<u8>, String>,
    failures: &mut Vec<String>,
) -> bool {
    match (cpu, metal) {
        (Ok(expected), Ok(actual)) => {
            if expected != actual {
                failures.push(format!("{label}: Metal bytes differ from CPU decode"));
            }
            true
        }
        (Ok(_), Err(error)) => {
            failures.push(format!("{label}: CPU decodes, Metal failed: {error}"));
            true
        }
        (Err(error), Ok(_)) => {
            failures.push(format!("{label}: CPU rejects ({error}), Metal decoded"));
            false
        }
        (Err(_), Err(_)) => false,
    }
}

fn batch_rgb8(bytes: &[u8], session: &MetalBackendSession) -> Result<Vec<u8>, String> {
    let mut tiles = MetalSession::with_backend_session(session.clone());
    let mut ctx = DecoderContext::default();
    let mut pool = ScratchPool::default();
    <Codec as TileBatchDecodeSubmit>::submit_tile_to_device(
        &mut ctx,
        &mut tiles,
        &mut pool,
        bytes,
        PixelFormat::Rgb8,
        BackendRequest::Metal,
    )
    .and_then(DeviceSubmission::wait)
    .map_err(|error| error.to_string())
    .and_then(|surface| metal_bytes(&surface))
}

/// Every tail after the last MCU, under both policies, on full, region and
/// scaled requests, through the session decode and the RGB8 tile batch:
/// explicit Metal accepts and rejects what CPU decode does, with its bytes.
/// On the fast-packet seeds, EOI and the end of the input, after fill bytes
/// or not, take the GPU-only route, and every other tail the hybrid one.
#[test]
fn explicit_metal_judges_what_follows_the_last_mcu_as_cpu_decode_does() {
    if !should_run_metal_runtime() {
        return;
    }
    let session = MetalBackendSession::system_default().expect("Metal session");
    let mut failures = Vec::new();
    let (mut accepted, mut rejected, mut gpu_only) = (0_usize, 0_usize, 0_usize);
    for (name, clean, fmt, fast_packet) in seeds() {
        let dimensions = j2k_jpeg::Decoder::new(&clean)
            .expect("seed")
            .info()
            .dimensions;
        for case in jpeg_scan_tail_cases() {
            let bytes = with_jpeg_scan_tail(&clean, &case.tail);
            let expect_gpu_only = fast_packet
                && matches!(
                    case.outcome,
                    ScanTailOutcome::Accepted | ScanTailOutcome::MissingEoi
                );
            if on_gpu_only_route(&bytes) != expect_gpu_only {
                failures.push(format!(
                    "{name} {}: GPU-only route is {}, expected {expect_gpu_only}",
                    case.name, !expect_gpu_only
                ));
            }
            gpu_only += usize::from(expect_gpu_only);
            for strict in [true, false] {
                let view = |bytes| JpegView::parse_with_options(bytes, options(strict));
                for request in requests(fmt, dimensions) {
                    let label = format!("{name} {} strict={strict} {request:?}", case.name);
                    let metal = view(&bytes)
                        .map_err(|error| error.to_string())
                        .and_then(|view| Decoder::from_view(view).map_err(|e| e.to_string()))
                        .and_then(|mut decoder| {
                            decoder
                                .decode_request_to_device(metal_request(request))
                                .map_err(|error| error.to_string())
                        })
                        .and_then(|surface| metal_bytes(&surface));
                    let cpu = cpu_decode(&bytes, strict, request);
                    if compare(&label, cpu, metal, &mut failures) {
                        accepted += 1;
                    } else {
                        rejected += 1;
                    }
                }
                let label = format!("{name} {} strict={strict} session", case.name);
                let metal = view(&bytes)
                    .map_err(|error| error.to_string())
                    .and_then(|view| Decoder::from_view(view).map_err(|e| e.to_string()))
                    .and_then(|mut decoder| {
                        decoder
                            .decode_to_device_with_session(fmt, &session)
                            .map_err(|error| error.to_string())
                    })
                    .and_then(|surface| metal_bytes(&surface));
                let cpu = cpu_decode(&bytes, strict, DecodeRequest::full(fmt));
                compare(&label, cpu, metal, &mut failures);
            }
            // Tile batches decode with the default, strict options.
            let label = format!("{name} {} batch", case.name);
            let cpu = cpu_decode(&bytes, true, DecodeRequest::full(PixelFormat::Rgb8));
            compare(&label, cpu, batch_rgb8(&bytes, &session), &mut failures);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(
        accepted > 500 && rejected > 500,
        "{accepted} accepted, {rejected} rejected"
    );
    assert_eq!(
        gpu_only, 40,
        "the ten tails that end in EOI or the end of the input, after fill and APPn or COM segments, on 4 seeds"
    );
}

/// Lossless frames coded in several scans: what follows each scan's last
/// MCU is judged on Metal as CPU decode judges it, under both policies.
/// Metal reconstructs the samples from differences the host entropy pass
/// decodes, and that pass judges the end of each scan.
#[test]
fn explicit_metal_judges_the_scan_ends_of_split_lossless_frames_as_cpu_decode_does() {
    if !should_run_metal_runtime() {
        return;
    }
    let session = MetalBackendSession::system_default().expect("Metal session");
    let metal_decode = |bytes: &[u8], strict: bool, fmt: PixelFormat| {
        JpegView::parse_with_options(bytes, options(strict))
            .map_err(|error| error.to_string())
            .and_then(|view| Decoder::from_view(view).map_err(|e| e.to_string()))
            .and_then(|mut decoder| {
                decoder
                    .decode_to_device_with_session(fmt, &session)
                    .map_err(|error| error.to_string())
            })
            .and_then(|surface| metal_bytes(&surface))
    };
    let mut failures = Vec::new();
    let (mut seeds, mut accepted, mut rejected) = (0_usize, 0_usize, 0_usize);
    for seed in j2k_test_support::lossless_matrix_cases() {
        if seed.scans.is_none() || seed.reference_samples().is_none() {
            continue;
        }
        let fmt = if seed.precision > 8 {
            PixelFormat::Rgb16
        } else {
            PixelFormat::Rgb8
        };
        // Frames Metal declines unmodified are not this test's.
        if metal_decode(seed.jpeg, true, fmt).is_err() {
            continue;
        }
        seeds += 1;
        let body = seed.jpeg.strip_suffix(&[0xff, 0xd9]).expect("clean seed");
        let sos = body
            .windows(2)
            .position(|pair| pair == [0xff, 0xda])
            .expect("SOS");
        let length = usize::from(u16::from_be_bytes([body[sos + 2], body[sos + 3]]));
        let first_end = (sos + 2 + length..body.len() - 1)
            .find(|&at| body[at] == 0xff && !matches!(body[at + 1], 0x00 | 0xd0..=0xd7))
            .expect("the marker after the first scan");
        let mut inputs = jpeg_scan_tail_cases()
            .into_iter()
            .map(|case| (case.name, with_jpeg_scan_tail(seed.jpeg, &case.tail)))
            .collect::<Vec<_>>();
        for (name, inserted) in [
            ("first-scan-fill", &[0xff, 0xff][..]),
            ("first-scan-junk", &[0x12, 0x34, 0x56]),
            ("first-scan-restart", &[0xff, 0xd3]),
        ] {
            inputs.push((
                name.to_string(),
                [
                    &body[..first_end],
                    inserted,
                    &body[first_end..],
                    &[0xff, 0xd9],
                ]
                .concat(),
            ));
        }
        for (name, bytes) in inputs {
            for strict in [true, false] {
                let label = format!("{} {name} strict={strict}", seed.name);
                let cpu = cpu_decode(&bytes, strict, DecodeRequest::full(fmt));
                if compare(
                    &label,
                    cpu,
                    metal_decode(&bytes, strict, fmt),
                    &mut failures,
                ) {
                    accepted += 1;
                } else {
                    rejected += 1;
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(
        seeds > 0 && accepted > 50 && rejected > 50,
        "{seeds} seeds, {accepted} accepted, {rejected} rejected"
    );
}

#[test]
fn metal_decodes_maximum_frame_sides_without_padded_pixels() {
    use j2k_jpeg::JpegSubsampling::{Ybr420, Ybr444};

    if !should_run_metal_runtime() {
        return;
    }
    let session = MetalBackendSession::system_default().expect("Metal session");
    for size in [(65_535, 9), (9, 65_535)] {
        for sampling in [Ybr420, Ybr444] {
            let bytes = seed(sampling, size, Some(7));
            let expected = cpu_decode(&bytes, true, DecodeRequest::full(PixelFormat::Rgb8))
                .expect("CPU decode");
            let pixels = batch_rgb8(&bytes, &session).expect("Metal decode");
            assert_eq!(pixels.len(), size.0 as usize * size.1 as usize * 3);
            assert!(pixels == expected, "{size:?} {sampling:?}");
        }
    }
}
