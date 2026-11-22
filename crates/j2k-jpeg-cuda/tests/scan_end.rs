// SPDX-License-Identifier: MIT OR Apache-2.0

//! What may follow a JPEG scan's last MCU, decoded on CUDA under the strict
//! and lenient policies. Explicit CUDA decodes, single and batched, must
//! accept exactly what CPU decode with the same policy accepts and return
//! its bytes.
//!
//! ```text
//! J2K_REQUIRE_CUDA_RUNTIME=1 cargo test -p j2k-jpeg-cuda --features cuda-runtime --test scan_end
//! ```
#![cfg(feature = "cuda-runtime")]

use j2k_core::{
    BackendRequest, DeviceSubmission, DeviceSurface, ImageDecode, ImageDecodeSubmit, PixelFormat,
};
use j2k_jpeg::{DecodeOptions, DecodeRequest, JpegError, JpegView};
use j2k_jpeg_cuda::{Codec, CudaSession, Decoder, Surface};
use j2k_test_support::{jpeg_scan_tail_cases, with_jpeg_scan_tail, ScanTailOutcome};

fn seed(subsampling: j2k_jpeg::JpegSubsampling, size: (u32, u32), restart: Option<u16>) -> Vec<u8> {
    let (width, height) = size;
    let rgb = j2k_test_support::gpu_bench_rgb8(width, height);
    j2k_jpeg::encode_jpeg_baseline(
        j2k_jpeg::JpegSamples::Rgb8 {
            data: &rgb,
            width,
            height,
        },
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

fn options(strict: bool) -> DecodeOptions {
    DecodeOptions::default().with_strict(strict)
}

fn cpu_decode(bytes: &[u8], strict: bool) -> Result<Vec<u8>, JpegError> {
    let view = JpegView::parse_with_options(bytes, options(strict))?;
    j2k_jpeg::Decoder::from_view(view)
        .and_then(|decoder| decoder.decode_request(DecodeRequest::full(PixelFormat::Rgb8)))
        .map(|(pixels, _)| pixels)
}

/// Whether CPU decode of an input that ends straight after the scan's data,
/// without EOI, failed because its last Huffman code's lookahead passed the
/// end of the input. The restart-coded CPU routes do; CUDA, which walks the
/// scan with EOI appended, decodes such inputs. That difference predates the
/// rule for what follows the last MCU and is not this test's.
fn lookahead_passes_the_input(cpu: &Result<Vec<u8>, JpegError>, outcome: ScanTailOutcome) -> bool {
    outcome == ScanTailOutcome::MissingEoi
        && matches!(
            cpu,
            Err(JpegError::HuffmanDecode {
                reason: j2k_jpeg::HuffmanFailure::TableExhausted,
                ..
            })
        )
}

fn surface_bytes(surface: &Surface) -> Result<Vec<u8>, String> {
    if surface.cuda_surface().is_none() {
        return Err("the surface is not CUDA-resident".to_string());
    }
    let (width, _) = surface.dimensions();
    let stride = width as usize * surface.pixel_format().bytes_per_pixel();
    let mut out = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut out, stride)
        .map_err(|error| format!("download CUDA surface: {error}"))?;
    Ok(out)
}

fn cuda_decode(bytes: &[u8], strict: bool, session: &mut CudaSession) -> Result<Vec<u8>, String> {
    let view = JpegView::parse_with_options(bytes, options(strict)).map_err(|e| e.to_string())?;
    let mut decoder = <Decoder as ImageDecode>::from_view(view).map_err(|e| e.to_string())?;
    decoder
        .submit_to_device(session, PixelFormat::Rgb8, BackendRequest::Cuda)
        .and_then(DeviceSubmission::wait)
        .map_err(|error| error.to_string())
        .and_then(|surface| surface_bytes(&surface))
}

fn cuda_batch(bytes: &[u8], session: &mut CudaSession) -> Result<Vec<u8>, String> {
    let inputs: [&[u8]; 1] = [bytes];
    let batch = Codec::decode_tiles_to_device_with_session(
        &inputs,
        PixelFormat::Rgb8,
        BackendRequest::Cuda,
        session,
    )
    .map_err(|error| error.to_string())?;
    let surface = batch.as_slice().first().ok_or("no surface")?;
    surface_bytes(surface)
}

fn compare(
    label: &str,
    cpu: Result<Vec<u8>, JpegError>,
    cuda: Result<Vec<u8>, String>,
    failures: &mut Vec<String>,
) {
    match (cpu, cuda) {
        (Ok(expected), Ok(actual)) if expected != actual => {
            failures.push(format!("{label}: CUDA bytes differ from CPU decode"));
        }
        (Ok(_), Err(error)) => failures.push(format!("{label}: CPU decodes, CUDA failed: {error}")),
        (Err(error), Ok(_)) => {
            failures.push(format!("{label}: CPU rejects ({error}), CUDA decoded"));
        }
        _ => {}
    }
}

/// Every tail after the last MCU of 4:2:0, 4:2:2 and 4:4:4 images, with and
/// without restart intervals, under both policies and in a tile batch:
/// explicit CUDA RGB8 decode accepts and rejects what CPU decode does, with
/// its bytes.
#[test]
fn explicit_cuda_judges_what_follows_the_last_mcu_as_cpu_decode_does() {
    use j2k_jpeg::JpegSubsampling::{Ybr420, Ybr422, Ybr444};
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }
    let seeds = [
        ("420", seed(Ybr420, (64, 48), None)),
        ("420-restart2", seed(Ybr420, (64, 48), Some(2))),
        ("422-restart1", seed(Ybr422, (48, 32), Some(1))),
        ("444-restart3", seed(Ybr444, (48, 40), Some(3))),
    ];
    let mut session = CudaSession::default();
    let mut failures = Vec::new();
    for (name, clean) in &seeds {
        for case in jpeg_scan_tail_cases() {
            let bytes = with_jpeg_scan_tail(clean, &case.tail);
            for strict in [true, false] {
                let cpu = cpu_decode(&bytes, strict);
                if lookahead_passes_the_input(&cpu, case.outcome) {
                    continue;
                }
                let label = format!("{name} {} strict={strict}", case.name);
                compare(
                    &label,
                    cpu,
                    cuda_decode(&bytes, strict, &mut session),
                    &mut failures,
                );
            }
            // Tile batches decode with the default, strict options.
            let cpu = cpu_decode(&bytes, true);
            if !lookahead_passes_the_input(&cpu, case.outcome) {
                let label = format!("{name} {} batch", case.name);
                compare(&label, cpu, cuda_batch(&bytes, &mut session), &mut failures);
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
