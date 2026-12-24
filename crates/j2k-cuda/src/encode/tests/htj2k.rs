// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(feature = "cuda-runtime")]
use super::{
    cuda_htj2k_encode_tables, CudaContext, CudaHtj2kEncodeCodeBlockJob,
    CudaHtj2kEncodeCodeBlockRegionJob, CudaJ2kQuantizeJob, J2kHtCodeBlockEncodeJob,
    J2kHtCodeBlockSetEncodeJob,
};

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_htj2k_multi_tile_origins_match_source_and_cpu_reconstruction() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }
    let (width, height) = (130, 99);
    let pixels = j2k_test_support::patterned_rgb8(width, height);
    for reversible in [true, false] {
        let options = EncodeOptions {
            reversible,
            use_ht_block_coding: true,
            num_decomposition_levels: 3,
            tile_size: Some((39, 35)),
            code_block_width_exp: 1,
            code_block_height_exp: 1,
            precinct_exponents: vec![(3, 3), (4, 4), (4, 4), (4, 4)],
            progression_order: j2k_native::EncodeProgressionOrder::Pcrl,
            ..EncodeOptions::default()
        };
        let mut accelerator = CudaEncodeStageAccelerator::default();
        let bytes = j2k_native::encode_with_accelerator(
            &pixels,
            width,
            height,
            3,
            8,
            false,
            &options,
            &mut accelerator,
        )
        .expect("CUDA encode with absolute tile origins");
        let decoded = Image::new(&bytes, &DecodeSettings::strict())
            .and_then(|image| image.decode())
            .expect("decode CUDA tiled output");
        if reversible {
            assert!(decoded == pixels, "lossless CUDA pixels");
            assert!(accelerator.forward_dwt53_dispatches() > 0);
        } else {
            let cpu = j2k_native::encode(&pixels, width, height, 3, 8, false, &options)
                .expect("CPU encode");
            let expected = Image::new(&cpu, &DecodeSettings::strict())
                .and_then(|image| image.decode())
                .expect("CPU reconstruction");
            assert_eq!(decoded.len(), expected.len());
            for (index, (&actual, &reference)) in decoded.iter().zip(&expected).enumerate() {
                assert!(
                    actual.abs_diff(reference) <= 1,
                    "9/7 sample {index}: CUDA={actual}, CPU={reference}"
                );
            }
            assert!(accelerator.forward_dwt97_dispatches() > 0);
        }
        assert!(accelerator.ht_code_block_dispatches() > 0);
        assert!(accelerator.packetization_dispatches() > 0);
    }
}
#[cfg(feature = "cuda-runtime")]
use super::{
    encode_with_cuda_test_accelerator, CudaEncodeStageAccelerator, CudaTestEncodeRequest,
    DecodeSettings, EncodeOptions, Image, J2kEncodeStageAccelerator,
};

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_htj2k_codeblock_dispatches_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }

    let pixels: Vec<u8> = (0u16..8 * 8)
        .map(|i| u8::try_from((i * 11 + 3) & 0xFF).expect("masked value fits in u8"))
        .collect();
    let options = EncodeOptions {
        reversible: true,
        use_ht_block_coding: true,
        num_decomposition_levels: 0,
        code_block_width_exp: 2,
        code_block_height_exp: 2,
        ..EncodeOptions::default()
    };
    let mut accelerator = CudaEncodeStageAccelerator::default();

    let codestream = encode_with_cuda_test_accelerator(CudaTestEncodeRequest {
        pixels: &pixels,
        width: 8,
        height: 8,
        components: 1,
        bit_depth: 8,
        signed: false,
        options: &options,
        accelerator: &mut accelerator,
    })
    .expect("encode HTJ2K with CUDA HT codeblock kernel");
    let decoded = Image::new(&codestream, &DecodeSettings::default())
        .expect("codestream parses")
        .decode_native()
        .expect("codestream decodes");

    assert_eq!(decoded.data, pixels);
    assert!(accelerator.ht_code_block_attempts() > 0);
    assert!(accelerator.ht_code_block_dispatches() > 0);
    assert!(accelerator.ht_code_block_dispatches() <= accelerator.ht_code_block_attempts());
    assert_eq!(
        accelerator.dispatch_report().ht_code_block,
        accelerator.ht_code_block_dispatches()
    );
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_htj2k_codeblock_preserves_requested_refinement_passes_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }

    let coefficients = [0, 3, -5, 3, 5, 0, -3, 3, 7, -3, 0, 3, 0, 0, 5, -5];
    let mut accelerator = CudaEncodeStageAccelerator::default();

    let encoded = accelerator
        .encode_ht_code_block(J2kHtCodeBlockEncodeJob {
            coefficients: &coefficients,
            width: 4,
            height: 4,
            total_bitplanes: 4,
            target_coding_passes: 2,
        })
        .expect("CUDA HTJ2K code-block encode hook")
        .expect("CUDA HTJ2K code-block encode output");

    assert_eq!(encoded.num_coding_passes, 2);
    assert_eq!(encoded.num_zero_bitplanes, 2);
    assert_eq!(encoded.refinement_length, 1);
    assert_eq!(
        encoded.cleanup_length + encoded.refinement_length,
        u32::try_from(encoded.data.len()).expect("test payload length fits u32")
    );
    assert_eq!(accelerator.ht_code_block_dispatches(), 1);
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_htj2k_codeblock_candidates_preserve_exact_pass_boundaries_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }

    let coefficients = [0, 7, -6, 3, 5, 2, -1, 4, 6, -3, 0, 1, 2, 0, 5, -7];
    let jobs = [
        J2kHtCodeBlockSetEncodeJob {
            coefficients: &coefficients,
            width: 4,
            height: 4,
            total_bitplanes: 6,
            cleanup_bitplane: 2,
            target_coding_passes: 3,
        },
        J2kHtCodeBlockSetEncodeJob {
            coefficients: &coefficients,
            width: 4,
            height: 4,
            total_bitplanes: 6,
            cleanup_bitplane: 1,
            target_coding_passes: 3,
        },
    ];
    let mut accelerator = CudaEncodeStageAccelerator::default();

    let encoded = accelerator
        .encode_ht_code_block_sets(&jobs)
        .expect("CUDA HT candidate hook")
        .expect("CUDA HT candidate output");

    assert_eq!(encoded.len(), 2);
    for (candidate, missing) in encoded.iter().zip([3, 4]) {
        assert_eq!(candidate.num_coding_passes, 3);
        assert_eq!(candidate.num_zero_bitplanes, missing);
        assert_eq!(
            candidate.cleanup_length + candidate.sigprop_length + candidate.magref_length,
            u32::try_from(candidate.data.len()).expect("candidate payload fits u32")
        );
        assert!(candidate.sigprop_length > 0);
    }
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_htj2k_refinement_decodes_like_scalar_across_column_groups_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }

    for (width, height) in [(4_u32, 64_u32), (8, 4), (8, 8), (33, 19), (64, 64)] {
        let coefficients: Vec<i32> = (0..width * height)
            .map(|idx| {
                let mix = idx.wrapping_mul(0x9E37_79B1) >> 16;
                let magnitude = match mix & 7 {
                    0..=2 => 0,
                    3..=6 => 1,
                    _ => i32::try_from((mix >> 3) & 15).expect("four bits"),
                };
                if (mix >> 8) & 1 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect();
        let decode = |data: &[u8], cleanup_length, refinement_length, missing_bit_planes| {
            let mut decoded = vec![0.0; coefficients.len()];
            j2k_native::decode_ht_code_block_scalar(
                j2k_native::HtCodeBlockDecodeJob {
                    data,
                    cleanup_length,
                    refinement_length,
                    width,
                    height,
                    output_stride: width as usize,
                    missing_bit_planes,
                    number_of_coding_passes: 3,
                    num_bitplanes: 5,
                    roi_shift: 0,
                    stripe_causal: false,
                    strict: true,
                    dequantization_step: 1.0,
                },
                &mut decoded,
            )
            .expect("decode refinement");
            decoded
        };
        let gpu = CudaEncodeStageAccelerator::default()
            .encode_ht_code_block_sets(&[J2kHtCodeBlockSetEncodeJob {
                coefficients: &coefficients,
                width,
                height,
                total_bitplanes: 5,
                cleanup_bitplane: 1,
                target_coding_passes: 3,
            }])
            .expect("CUDA refinement dispatch")
            .expect("CUDA refinement output");
        let cpu =
            j2k_native::encode_ht_code_block_scalar_with_passes(&coefficients, width, height, 5, 3)
                .expect("scalar refinement encode");
        assert_eq!(gpu[0].data, cpu.data, "{width}x{height}");
        assert_eq!(
            decode(
                &gpu[0].data,
                gpu[0].cleanup_length,
                gpu[0].sigprop_length + gpu[0].magref_length,
                gpu[0].num_zero_bitplanes,
            ),
            decode(
                &cpu.data,
                cpu.cleanup_length,
                cpu.refinement_length,
                cpu.num_zero_bitplanes,
            ),
            "{width}x{height}"
        );
    }
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_ht_code_blocks_match_cpu_bytes_with_one_to_three_passes_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }
    j2k_test_support::ht_parity::assert_ht_blocks_match_cpu(|jobs| {
        let mut accelerator = CudaEncodeStageAccelerator::default();
        let batch = accelerator
            .encode_ht_code_blocks(jobs)
            .expect("CUDA HT batch encode")
            .expect("CUDA HT batch output");
        // A batch of one, for some of them.
        for (job, expected) in jobs.iter().zip(&batch).step_by(7) {
            let single = accelerator
                .encode_ht_code_block(*job)
                .expect("CUDA HT encode")
                .expect("CUDA HT output");
            assert_eq!(single.data, expected.data);
            assert_eq!(single.refinement_length, expected.refinement_length);
            assert_eq!(single.num_zero_bitplanes, expected.num_zero_bitplanes);
        }
        batch
    });
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_layered_htj2k_files_match_cpu_bytes_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }
    j2k_test_support::ht_parity::assert_layered_files_match_cpu(
        CudaEncodeStageAccelerator::default,
        |accelerator| accelerator.ht_code_block_dispatches() > 0,
    );
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_htj2k_codeblock_batch_uses_single_dispatch_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }

    let pixels: Vec<u8> = (0u16..32 * 32)
        .map(|i| u8::try_from((i * 17 + 9) & 0xFF).expect("masked value fits in u8"))
        .collect();
    let options = EncodeOptions {
        reversible: true,
        use_ht_block_coding: true,
        num_decomposition_levels: 0,
        code_block_width_exp: 2,
        code_block_height_exp: 2,
        ..EncodeOptions::default()
    };
    let mut accelerator = CudaEncodeStageAccelerator::default();

    let codestream = encode_with_cuda_test_accelerator(CudaTestEncodeRequest {
        pixels: &pixels,
        width: 32,
        height: 32,
        components: 1,
        bit_depth: 8,
        signed: false,
        options: &options,
        accelerator: &mut accelerator,
    })
    .expect("encode HTJ2K with CUDA HT batch codeblock kernel");
    let decoded = Image::new(&codestream, &DecodeSettings::default())
        .expect("codestream parses")
        .decode_native()
        .expect("codestream decodes");

    assert_eq!(decoded.data, pixels);
    assert!(accelerator.ht_code_block_attempts() > 1);
    assert_eq!(accelerator.ht_code_block_dispatches(), 1);
    assert!(
        accelerator.ht_code_block_dispatches() < accelerator.ht_code_block_attempts(),
        "batch encode must not launch one kernel per codeblock"
    );
    assert_eq!(
        accelerator.dispatch_report().ht_code_block,
        accelerator.ht_code_block_dispatches()
    );
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_resident_quantized_subband_feeds_resident_ht_batch_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }

    let samples = [-3.6f32, -2.5, -0.4, 0.0, 0.49, 1.5, 3.2, 9.9];
    let context = CudaContext::system_default().expect("CUDA context");
    let sample_buffer = context.upload_f32(&samples).expect("resident samples");
    let quantization = CudaJ2kQuantizeJob {
        step_exponent: 8,
        step_mantissa: 0,
        range_bits: 8,
        reversible: true,
    };
    let resident_quantized = j2k_cuda_j2k_engine::J2kCudaEngine::new(&context)
        .j2k_quantize_subband_resident(&sample_buffer, samples.len(), quantization)
        .expect("resident quantization");
    let host_quantized = j2k_cuda_j2k_engine::J2kCudaEngine::new(&context)
        .j2k_quantize_subband(&samples, quantization)
        .expect("host-staged quantization");
    let jobs = [CudaHtj2kEncodeCodeBlockJob {
        coefficient_offset: 0,
        width: 4,
        height: 2,
        total_bitplanes: 5,
        target_coding_passes: 1,
    }];

    let resident_encoded = j2k_cuda_j2k_engine::J2kCudaEngine::new(&context)
        .encode_htj2k_codeblocks_resident(
            resident_quantized.buffer(),
            resident_quantized.coefficient_count(),
            &jobs,
            cuda_htj2k_encode_tables(),
        )
        .expect("resident HTJ2K encode");
    let staged_encoded = j2k_cuda_j2k_engine::J2kCudaEngine::new(&context)
        .encode_htj2k_codeblocks(
            host_quantized.coefficients(),
            &jobs,
            cuda_htj2k_encode_tables(),
        )
        .expect("host-staged HTJ2K encode");

    assert_eq!(resident_quantized.coefficient_count(), samples.len());
    assert_eq!(resident_encoded.execution().kernel_dispatches(), 1);
    assert_eq!(
        resident_encoded.code_blocks().len(),
        staged_encoded.code_blocks().len()
    );
    for (resident, staged) in resident_encoded
        .code_blocks()
        .iter()
        .zip(staged_encoded.code_blocks())
    {
        assert_eq!(resident.data(), staged.data());
        assert_eq!(resident.cleanup_length(), staged.cleanup_length());
        assert_eq!(resident.refinement_length(), staged.refinement_length());
        assert_eq!(resident.num_coding_passes(), staged.num_coding_passes());
        assert_eq!(resident.num_zero_bitplanes(), staged.num_zero_bitplanes());
    }
}

#[cfg(feature = "cuda-runtime")]
#[test]
fn cuda_resident_strided_codeblock_region_matches_host_gather_when_runtime_required() {
    if !j2k_test_support::cuda_runtime_gate(module_path!()) {
        return;
    }

    let samples: Vec<f32> = (0u16..16).map(|value| f32::from(value) - 8.0).collect();
    let context = CudaContext::system_default().expect("CUDA context");
    let sample_buffer = context.upload_f32(&samples).expect("resident samples");
    let quantization = CudaJ2kQuantizeJob {
        step_exponent: 8,
        step_mantissa: 0,
        range_bits: 8,
        reversible: true,
    };
    let resident_quantized = j2k_cuda_j2k_engine::J2kCudaEngine::new(&context)
        .j2k_quantize_subband_resident(&sample_buffer, samples.len(), quantization)
        .expect("resident quantization");
    let quantized = resident_quantized
        .download_coefficients()
        .expect("download quantized coefficients");
    let gathered_codeblock = vec![quantized[5], quantized[6], quantized[9], quantized[10]];
    let region_jobs = [CudaHtj2kEncodeCodeBlockRegionJob {
        coefficient_offset: 5,
        coefficient_stride: 4,
        width: 2,
        height: 2,
        total_bitplanes: 5,
        target_coding_passes: 1,
    }];
    let contiguous_jobs = [CudaHtj2kEncodeCodeBlockJob {
        coefficient_offset: 0,
        width: 2,
        height: 2,
        total_bitplanes: 5,
        target_coding_passes: 1,
    }];

    let resident_encoded = j2k_cuda_j2k_engine::J2kCudaEngine::new(&context)
        .encode_htj2k_codeblock_regions_resident(
            resident_quantized.buffer(),
            resident_quantized.coefficient_count(),
            &region_jobs,
            cuda_htj2k_encode_tables(),
        )
        .expect("resident strided HTJ2K encode");
    let staged_encoded = j2k_cuda_j2k_engine::J2kCudaEngine::new(&context)
        .encode_htj2k_codeblocks(
            &gathered_codeblock,
            &contiguous_jobs,
            cuda_htj2k_encode_tables(),
        )
        .expect("host-gathered HTJ2K encode");

    assert_eq!(resident_encoded.execution().kernel_dispatches(), 1);
    assert_eq!(resident_encoded.code_blocks().len(), 1);
    assert_eq!(
        resident_encoded.code_blocks()[0].data(),
        staged_encoded.code_blocks()[0].data()
    );
    assert_eq!(
        resident_encoded.code_blocks()[0].num_zero_bitplanes(),
        staged_encoded.code_blocks()[0].num_zero_bitplanes()
    );
}
