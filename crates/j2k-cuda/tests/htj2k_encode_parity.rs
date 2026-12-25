#[cfg(feature = "cuda-runtime")]
use j2k_cuda_j2k_engine::{CudaJ2kQuantizeJob, CudaJ2kStridedInterleavedPixels, J2kCudaEngine};
#[cfg(feature = "cuda-runtime")]
use j2k_cuda_runtime::CudaContext;
#[cfg(feature = "cuda-runtime")]
use j2k_native::{
    forward_rct_reference, quantize_reversible_reference, try_deinterleave_reference,
};

#[cfg(feature = "cuda-runtime")]
use j2k::{
    encode_j2k_lossless, EncodeBackendPreference, J2kBlockCodingMode, J2kEncodeStageError,
    J2kEncodeValidation, J2kLosslessEncodeOptions, J2kLosslessSamples,
};
#[cfg(feature = "cuda-runtime")]
use j2k_cuda::encode_j2k_lossless_with_cuda;
#[cfg(feature = "cuda-runtime")]
use j2k_native::{DecodeSettings, Image};

use j2k_test_support::cuda_oxide_ptx_missing_is_skip;
#[cfg(feature = "cuda-runtime")]
use j2k_test_support::cuda_runtime_gate;

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_forward_rct_matches_native_reference_when_required() {
    if !cuda_runtime_gate(module_path!()) {
        return;
    }

    let plane0: Vec<f32> = (0u8..12).map(|i| f32::from(i) * 10.0).collect();
    let plane1: Vec<f32> = (0u8..12).map(|i| f32::from(i) * 5.0 + 20.0).collect();
    let plane2: Vec<f32> = (0u8..12).map(|i| 120.0 - f32::from(i) * 8.0).collect();

    let native = forward_rct_reference(vec![plane0.clone(), plane1.clone(), plane2.clone()]);

    let mut cuda_plane0 = plane0.clone();
    let mut cuda_plane1 = plane1.clone();
    let mut cuda_plane2 = plane2.clone();
    let runtime = CudaContext::system_default().expect("CUDA context");
    let engine = J2kCudaEngine::new(&runtime);
    let stats = engine
        .j2k_forward_rct(&mut cuda_plane0, &mut cuda_plane1, &mut cuda_plane2)
        .expect("CUDA forward RCT");

    assert_eq!(stats.kernel_dispatches(), 1);
    assert_eq!(cuda_plane0, native[0], "plane 0 (Y) mismatch");
    assert_eq!(cuda_plane1, native[1], "plane 1 (Cb) mismatch");
    assert_eq!(cuda_plane2, native[2], "plane 2 (Cr) mismatch");
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_quantize_reversible_matches_native_reference_when_required() {
    if !cuda_runtime_gate(module_path!()) {
        return;
    }

    let coefficients: Vec<f32> = vec![
        0.0, 3.7, -8.2, 1.0, -0.5, 10.0, -1.5, 2.5, -3.0, 7.0, -4.4, 0.9, 5.6, -6.1, 1.2, -2.3,
    ];
    let step_exponent: u16 = 8;
    let step_mantissa: u16 = 0;
    let range_bits: u8 = 8;

    let native = quantize_reversible_reference(
        &coefficients,
        step_exponent,
        step_mantissa,
        range_bits,
        true,
    );

    let runtime = CudaContext::system_default().expect("CUDA context");
    let engine = J2kCudaEngine::new(&runtime);
    let cuda_out = engine
        .j2k_quantize_subband(
            &coefficients,
            CudaJ2kQuantizeJob {
                step_exponent,
                step_mantissa,
                range_bits,
                reversible: true,
            },
        )
        .expect("CUDA reversible quantize");

    assert_eq!(cuda_out.execution().kernel_dispatches(), 1);
    assert_eq!(cuda_out.coefficients(), native.as_slice());
}

#[cfg(feature = "cuda-runtime")]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "deinterleave matrix keeps all supported sample formats in one parity contract"
)]
fn cuda_deinterleave_matches_native_reference_when_required() {
    if !cuda_runtime_gate(module_path!()) {
        return;
    }

    let runtime = CudaContext::system_default().expect("CUDA context");
    let engine = J2kCudaEngine::new(&runtime);

    {
        let pixels: Vec<u8> = vec![
            10, 20, 30, // pixel 0
            40, 50, 60, // pixel 1
            70, 80, 90, // pixel 2
            100, 110, 120, // pixel 3
        ];
        let num_pixels = 4usize;
        let num_components = 3u8;
        let bit_depth = 8u8;
        let signed = false;

        let native = try_deinterleave_reference(
            &pixels,
            num_pixels,
            u16::from(num_components),
            bit_depth,
            signed,
        )
        .expect("valid native deinterleave reference input");
        let cuda_out = engine
            .j2k_deinterleave_to_f32(&pixels, num_pixels, num_components, bit_depth, signed)
            .expect("CUDA deinterleave 8-bit unsigned RGB");

        assert_eq!(
            cuda_out.execution().kernel_dispatches(),
            1,
            "8-bit unsigned kernel_dispatches"
        );
        assert_eq!(
            cuda_out.components(),
            native.as_slice(),
            "8-bit unsigned deinterleave mismatch"
        );
    }

    {
        let pixels: Vec<u8> = (0u8..6).collect();
        let num_pixels = 6usize;
        let num_components = 1u8;
        let bit_depth = 8u8;
        let signed = true;

        let native = try_deinterleave_reference(
            &pixels,
            num_pixels,
            u16::from(num_components),
            bit_depth,
            signed,
        )
        .expect("valid native deinterleave reference input");
        let cuda_out = engine
            .j2k_deinterleave_to_f32(&pixels, num_pixels, num_components, bit_depth, signed)
            .expect("CUDA deinterleave 8-bit signed gray");

        assert_eq!(
            cuda_out.components(),
            native.as_slice(),
            "8-bit signed grayscale deinterleave mismatch"
        );
    }

    {
        let values: &[u16] = &[0x0010, 0x0080, 0x00FF, 0x0100, 0x0800, 0x0FFF];
        let mut pixels: Vec<u8> = Vec::with_capacity(values.len() * 2);
        for v in values {
            // Native deinterleave reads u16::from_le_bytes and the CUDA kernel
            // reads little-endian explicitly, so pack little-endian regardless
            // of host endianness.
            pixels.extend_from_slice(&v.to_le_bytes());
        }
        let num_pixels = 2usize;
        let num_components = 3u8;
        let bit_depth = 16u8;
        let signed = false;

        let native = try_deinterleave_reference(
            &pixels,
            num_pixels,
            u16::from(num_components),
            bit_depth,
            signed,
        )
        .expect("valid native deinterleave reference input");
        let cuda_out = engine
            .j2k_deinterleave_to_f32(&pixels, num_pixels, num_components, bit_depth, signed)
            .expect("CUDA deinterleave 16-bit unsigned RGB");

        assert_eq!(
            cuda_out.components(),
            native.as_slice(),
            "16-bit unsigned deinterleave mismatch"
        );
    }

    {
        let values: &[i16] = &[-32768, -1, 0, 32767];
        let mut pixels: Vec<u8> = Vec::with_capacity(values.len() * 2);
        for v in values {
            pixels.extend_from_slice(&v.to_le_bytes());
        }
        let num_pixels = 4usize;
        let num_components = 1u8;
        let bit_depth = 16u8;
        let signed = true;

        let native = try_deinterleave_reference(
            &pixels,
            num_pixels,
            u16::from(num_components),
            bit_depth,
            signed,
        )
        .expect("valid native deinterleave reference input");
        let cuda_out = engine
            .j2k_deinterleave_to_f32(&pixels, num_pixels, num_components, bit_depth, signed)
            .expect("CUDA deinterleave 16-bit signed gray");

        assert_eq!(
            cuda_out.components(),
            native.as_slice(),
            "16-bit signed deinterleave mismatch"
        );
    }

    {
        let values: &[u16] = &[0x0800, 0x0fff, 0x0000, 0x07ff];
        let mut pixels: Vec<u8> = Vec::with_capacity(values.len() * 2);
        for value in values {
            pixels.extend_from_slice(&value.to_le_bytes());
        }
        let num_pixels = values.len();
        let num_components = 1u8;
        let bit_depth = 12u8;
        let signed = true;

        let native = try_deinterleave_reference(
            &pixels,
            num_pixels,
            u16::from(num_components),
            bit_depth,
            signed,
        )
        .expect("valid native 12-bit signed deinterleave input");
        let cuda_out = engine
            .j2k_deinterleave_to_f32(&pixels, num_pixels, num_components, bit_depth, signed)
            .expect("CUDA deinterleave 12-bit signed gray");

        assert_eq!(
            cuda_out.components(),
            native.as_slice(),
            "12-bit signed deinterleave mismatch"
        );
    }

    // Unused bits in a DICOM sample word can be set. Both kernels must ignore them.
    for bit_depth in [10u8, 12, 14] {
        for num_components in [1u8, 3] {
            let (width, height) = (37u32, 5u32);
            let num_pixels = usize::try_from(width * height).expect("pixel count fits usize");
            let pixels =
                padded_unsigned_samples(num_pixels * usize::from(num_components), bit_depth);
            let native = try_deinterleave_reference(
                &pixels,
                num_pixels,
                u16::from(num_components),
                bit_depth,
                false,
            )
            .expect("valid native padded deinterleave input");
            let label = format!("{bit_depth}-bit unsigned, {num_components} components");

            let host = engine
                .j2k_deinterleave_to_f32(&pixels, num_pixels, num_components, bit_depth, false)
                .expect("CUDA deinterleave padded unsigned samples");
            assert_f32_planes_bit_exact(host.components(), &native, &format!("host {label}"));

            let row_bytes =
                usize::try_from(width).expect("width fits usize") * usize::from(num_components) * 2;
            let pitch_bytes = row_bytes + 6;
            let byte_offset = 4usize;
            let rows = usize::try_from(height).expect("height fits usize");
            let mut device_bytes = vec![0xffu8; byte_offset + pitch_bytes * rows];
            for (row, source) in pixels.chunks_exact(row_bytes).enumerate() {
                let start = byte_offset + row * pitch_bytes;
                device_bytes[start..start + row_bytes].copy_from_slice(source);
            }
            let buffer = runtime
                .upload(&device_bytes)
                .expect("upload strided pixels");
            let strided = engine
                .j2k_deinterleave_strided_to_f32_resident(CudaJ2kStridedInterleavedPixels {
                    buffer: &buffer,
                    byte_offset,
                    width,
                    height,
                    pitch_bytes,
                    num_components,
                    bit_depth,
                    signed: false,
                })
                .expect("CUDA strided deinterleave padded unsigned samples")
                .download_components()
                .expect("download strided deinterleave output");
            assert_f32_planes_bit_exact(&strided, &native, &format!("strided {label}"));
        }
    }
}

/// Little-endian u16 samples of `bit_depth` bits whose padding bits above the
/// precision are set, wholly or partly, in most words.
#[cfg(feature = "cuda-runtime")]
fn padded_unsigned_samples(count: usize, bit_depth: u8) -> Vec<u8> {
    let mask = (1u32 << bit_depth) - 1;
    let padding = 0xffff & !mask;
    (0..count)
        .flat_map(|index| {
            let index = u32::try_from(index).expect("sample index fits u32");
            let value = (index.wrapping_mul(2_654_435_761) >> 9) & mask;
            let high = match index % 4 {
                0 => padding,
                1 => 0xf800 & padding,
                2 => 0,
                _ => padding & (padding << 1),
            };
            u16::try_from(value | high)
                .expect("sample fits u16")
                .to_le_bytes()
        })
        .collect()
}

#[cfg(feature = "cuda-runtime")]
fn assert_f32_planes_bit_exact(actual: &[Vec<f32>], expected: &[Vec<f32>], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: component count");
    for (component, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label}: component {component} length"
        );
        if let Some(index) = actual
            .iter()
            .zip(expected)
            .position(|(actual, expected)| actual.to_bits() != expected.to_bits())
        {
            panic!(
                "{label}: component {component} sample {index}: CPU={} CUDA={}",
                expected[index], actual[index]
            );
        }
    }
}

#[test]
fn cuda_runtime_required_implies_feature_compiled() {
    let cuda_runtime_required = std::env::var_os("J2K_REQUIRE_CUDA_RUNTIME").is_some();
    let cuda_runtime_feature_enabled = cfg!(feature = "cuda-runtime");
    assert!(
        !cuda_runtime_required || cuda_runtime_feature_enabled,
        "J2K_REQUIRE_CUDA_RUNTIME is set but the cuda-runtime feature is not compiled — \
         gated CUDA parity tests would silently skip and false-green"
    );
}

#[cfg(feature = "cuda-runtime")]
#[derive(Debug, Clone, Copy)]
struct ParityCell {
    w: u32,
    h: u32,
    comps: u8,
    depth: u8,
    signed: bool,
    levels: u8,
}

// The native encoder reads 16-bit samples in little-endian order on every host.
#[cfg(feature = "cuda-runtime")]
fn synthesize_pixels(cell: &ParityCell) -> Vec<u8> {
    let npixels = cell.w as usize * cell.h as usize;
    let nsamples = npixels * cell.comps as usize;

    if cell.depth <= 8 {
        (0..nsamples)
            .map(|i| u8::try_from((i * 31 + 17) % 256).expect("modulo value fits u8"))
            .collect()
    } else {
        let modulus: u64 = 1u64 << cell.depth;
        let mut buf = Vec::with_capacity(nsamples * 2);
        for i in 0..nsamples {
            // The product exceeds u32::MAX at sample index 4295.
            let idx = u64::try_from(i).expect("fixture index fits u64");
            let v = u16::try_from((idx * 1_000_003 + 7) % modulus).expect("modulo value fits u16");
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }
}

#[cfg(feature = "cuda-runtime")]
fn cell_encode_options(cell: &ParityCell) -> J2kLosslessEncodeOptions {
    J2kLosslessEncodeOptions::default()
        .with_block_coding_mode(J2kBlockCodingMode::HighThroughput)
        .with_max_decomposition_levels(Some(cell.levels))
        .with_validation(J2kEncodeValidation::External)
}

#[cfg(feature = "cuda-runtime")]
const MATRIX_COMPS: &[u8] = &[1, 3, 4];
#[cfg(feature = "cuda-runtime")]
const MATRIX_DEPTHS: &[u8] = &[8, 16];
#[cfg(feature = "cuda-runtime")]
const MATRIX_SIGNED: &[bool] = &[false, true];
#[cfg(feature = "cuda-runtime")]
const MATRIX_LEVELS: &[u8] = &[0, 1, 3];

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_independent_encoders_match_native_concurrently_when_required() {
    use j2k_core::BackendKind;
    use j2k_cuda::CudaLosslessEncoder;
    use std::sync::Barrier;

    if !cuda_runtime_gate(module_path!()) {
        return;
    }
    let cell = ParityCell {
        w: 4096,
        h: 2048,
        comps: 3,
        depth: 8,
        signed: false,
        levels: 5,
    };
    let pixels = synthesize_pixels(&cell);
    let samples = J2kLosslessSamples::new(&pixels, cell.w, cell.h, 3, 8, false)
        .expect("valid concurrent encode samples");
    let options = cell_encode_options(&cell);
    let expected = encode_j2k_lossless(
        samples,
        &options.with_backend(EncodeBackendPreference::CpuOnly),
    )
    .expect("native reference");
    let options = options.with_backend(EncodeBackendPreference::RequireDevice);
    let barrier = Barrier::new(4);
    let results = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    let mut encoder = CudaLosslessEncoder::new();
                    barrier.wait();
                    let result = encoder.encode(samples, &options);
                    // Joined results retain all contexts until every worker finishes.
                    (encoder, result)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("encoder worker"))
            .collect::<Vec<_>>()
    });
    for (_encoder, result) in results {
        let result = result.expect("concurrent device encode");
        assert_eq!(result.actual_backend(), BackendKind::Cuda);
        assert_eq!(result.encoded().codestream, expected.codestream);
    }
}

#[cfg(feature = "cuda-runtime")]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "facade matrix is one release parity contract across component and sample modes"
)]
fn cuda_facade_byte_matches_native_across_matrix_when_required() {
    if !cuda_runtime_gate(module_path!()) {
        return;
    }

    let w: u32 = 64;
    let h: u32 = 48;

    let mut failures: Vec<String> = Vec::new();

    for &comps in MATRIX_COMPS {
        for &depth in MATRIX_DEPTHS {
            for &signed in MATRIX_SIGNED {
                for &levels in MATRIX_LEVELS {
                    let cell = ParityCell {
                        w,
                        h,
                        comps,
                        depth,
                        signed,
                        levels,
                    };
                    let pixels = synthesize_pixels(&cell);
                    let opts = cell_encode_options(&cell);

                    let samples = J2kLosslessSamples::new(
                        pixels.as_slice(),
                        cell.w,
                        cell.h,
                        u16::from(cell.comps),
                        cell.depth,
                        cell.signed,
                    )
                    .unwrap_or_else(|err| {
                        panic!("cell={cell:?}: J2kLosslessSamples::new rejected an in-scope cell: {err}")
                    });

                    let cuda_result = encode_j2k_lossless_with_cuda(samples, &opts);

                    let cpu_opts = opts.with_backend(EncodeBackendPreference::CpuOnly);
                    let cpu_result = encode_j2k_lossless(samples, &cpu_opts);

                    match (cuda_result, cpu_result) {
                        (Err(cuda_err), Err(cpu_err)) => {
                            failures.push(format!(
                                "cell={cell:?}: both encoders rejected an in-scope cell: \
                                 cuda_err={cuda_err} cpu_err={cpu_err}"
                            ));
                        }
                        (Err(cuda_err), Ok(_)) => {
                            failures.push(format!(
                                "cell={cell:?}: CUDA encode failed but CPU succeeded: \
                                 {cuda_err}"
                            ));
                        }
                        (Ok(_), Err(cpu_err)) => {
                            failures.push(format!(
                                "cell={cell:?}: CPU encode failed but CUDA succeeded: \
                                 {cpu_err}"
                            ));
                        }
                        (Ok(bytes_cuda), Ok(bytes_native)) => {
                            if bytes_cuda.codestream != bytes_native.codestream {
                                let differing_offsets = bytes_cuda
                                    .codestream
                                    .iter()
                                    .zip(&bytes_native.codestream)
                                    .enumerate()
                                    .filter_map(|(offset, (cuda, cpu))| {
                                        (cuda != cpu).then_some((offset, *cuda, *cpu))
                                    })
                                    .take(8)
                                    .collect::<Vec<_>>();
                                failures.push(format!(
                                    "cell={cell:?}: codestream byte mismatch \
                                     (cuda={} bytes, cpu={} bytes, first_differences={differing_offsets:?})",
                                    bytes_cuda.codestream.len(),
                                    bytes_native.codestream.len()
                                ));
                                continue;
                            }

                            let image = match Image::new(
                                &bytes_cuda.codestream,
                                &DecodeSettings::default(),
                            ) {
                                Ok(img) => img,
                                Err(e) => {
                                    failures.push(format!(
                                        "cell={cell:?}: CUDA codestream parse failed: {e}"
                                    ));
                                    continue;
                                }
                            };

                            let decoded = match image.decode_native() {
                                Ok(bmp) => bmp,
                                Err(e) => {
                                    failures.push(format!(
                                        "cell={cell:?}: CUDA codestream decode failed: {e}"
                                    ));
                                    continue;
                                }
                            };

                            if cell.signed {
                                let expected_len = pixels.len();
                                if decoded.data.len() != expected_len {
                                    failures.push(format!(
                                        "cell={cell:?}: signed decode produced wrong-sized \
                                         buffer (decoded={} bytes, expected={expected_len})",
                                        decoded.data.len()
                                    ));
                                }
                            } else if decoded.data != pixels {
                                failures.push(format!(
                                    "cell={cell:?}: round-trip pixel mismatch \
                                     (decoded={} bytes, original={} bytes)",
                                    decoded.data.len(),
                                    pixels.len()
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    assert!(
        failures.is_empty(),
        "facade parity matrix failures:\n{}",
        failures.join("\n")
    );
}

// The lossless facade has no subsampling option, so exercise the accelerator hook directly.

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_htj2k_tile_encode_hook_rejects_subsampling_with_typed_err_when_cuda_runtime_required() {
    use j2k::{
        J2kEncodeStageAccelerator as _, J2kHtj2kTileEncodeJob, J2kPacketizationProgressionOrder,
    };
    use j2k_cuda::CudaEncodeStageAccelerator;

    if !cuda_runtime_gate(module_path!()) {
        return;
    }

    let pixels: Vec<u8> = (0u8..16).collect();
    let quantization_steps = [(8u16, 0u16)]; // num_decomposition_levels=0 → 1 step
    let sampling = [(2u8, 1u8)];

    let mut accelerator = CudaEncodeStageAccelerator::default();
    let result = accelerator.encode_htj2k_tile(J2kHtj2kTileEncodeJob {
        pixels: &pixels,
        width: 4,
        height: 4,
        num_components: 1,
        bit_depth: 8,
        signed: false,
        reversible: true,
        use_mct: false,
        num_decomposition_levels: 0,
        guard_bits: 1,
        code_block_width: 4,
        code_block_height: 4,
        quantization_steps: &quantization_steps,
        component_sampling: &sampling,
        progression_order: J2kPacketizationProgressionOrder::Lrcp,
    });

    let err = result.expect_err(
        "encode_htj2k_tile must return Err for subsampling != (1,1) when CUDA is available",
    );
    assert!(matches!(
        err,
        J2kEncodeStageError::Unsupported {
            what: "CUDA HTJ2K tile encode does not support component subsampling != (1, 1)"
        }
    ));
}

#[test]
fn lossless_facade_in_scope_input_never_hits_ok_none_fallback() {
    use j2k::{
        J2kBlockCodingMode, J2kEncodeValidation, J2kLosslessEncodeOptions, J2kLosslessSamples,
    };
    use j2k_core::{BackendKind, CodecError as _};
    use j2k_cuda::encode_j2k_lossless_with_cuda;

    let pixels: Vec<u8> = (0u8..64).collect();
    let samples =
        J2kLosslessSamples::new(&pixels, 8, 8, 1, 8, false).expect("valid in-scope samples");
    let options = J2kLosslessEncodeOptions::default()
        .with_block_coding_mode(J2kBlockCodingMode::HighThroughput)
        .with_max_decomposition_levels(Some(0))
        .with_validation(J2kEncodeValidation::External);

    let result = encode_j2k_lossless_with_cuda(samples, &options);

    match result {
        Ok(encoded) => {
            assert_eq!(
                encoded.backend,
                BackendKind::Cuda,
                "encode_j2k_lossless_with_cuda must not silently fall back to CPU backend for in-scope inputs"
            );
        }
        Err(err) => {
            assert!(
                err.is_unsupported() || cuda_oxide_ptx_missing_is_skip(&err, module_path!()),
                "rejection for an in-scope input must be a typed unsupported error, not an internal panic or silent fallback: {err}"
            );
        }
    }
}
