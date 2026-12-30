// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_core::{BackendRequest, PixelFormat};
use j2k_native::{encode_htj2k, EncodeOptions};

use super::runtime::should_run_metal_runtime;
use crate::engine::test_counters::{
    fused_idwt_stores_for_test, reset_fused_idwt_stores_for_test,
    take_ht_coefficient_packing_for_test,
};
use crate::{J2kDecoder, MetalDecodeRequest};

fn image(width: u32, height: u32, bit_depth: u8, signed: bool, reversible: bool) -> Vec<u8> {
    seeded_image(width, height, bit_depth, signed, reversible, 0)
}

fn seeded_image(
    width: u32,
    height: u32,
    bit_depth: u8,
    signed: bool,
    reversible: bool,
    seed: u32,
) -> Vec<u8> {
    let range = 1_i32 << bit_depth;
    let mut state = 0x2545_F491_u32 ^ seed.wrapping_mul(0x9E37_79B9);
    let mut samples = Vec::with_capacity(width as usize * height as usize * 2);
    for y in 0..height {
        for x in 0..width {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let smooth = i32::try_from((x * 13 + y * 7 + seed * 31) % 251).expect("fits i32");
            let noise = i32::try_from(state % 17).expect("fits i32");
            let value = (smooth * range / 251 + noise).rem_euclid(range);
            let value = if signed { value - range / 2 } else { value };
            if bit_depth <= 8 {
                samples.push(value.to_le_bytes()[0]);
            } else {
                samples.extend_from_slice(&value.to_le_bytes()[..2]);
            }
        }
    }
    let options = EncodeOptions {
        reversible,
        num_decomposition_levels: 3,
        ..EncodeOptions::default()
    };
    encode_htj2k(&samples, width, height, 1, bit_depth, signed, &options).expect("encode")
}

#[test]
fn fused_last_level_stores_match_the_cpu_for_every_gray_output() {
    if !should_run_metal_runtime() {
        return;
    }
    let (width, height) = (157_u32, 93_u32);
    for reversible in [true, false] {
        for (bit_depth, signed, fmt) in [
            (7, false, PixelFormat::Gray8),
            (7, false, PixelFormat::Gray16),
            (7, true, PixelFormat::Gray16),
            (8, false, PixelFormat::Gray8),
            (9, false, PixelFormat::Gray8),
            (9, false, PixelFormat::Gray16),
            (9, true, PixelFormat::Gray16),
            (16, false, PixelFormat::Gray8),
            (16, false, PixelFormat::Gray16),
            (16, true, PixelFormat::Gray16),
            (8, false, PixelFormat::Gray16),
            (12, false, PixelFormat::Gray16),
            (12, true, PixelFormat::Gray16),
            (12, true, PixelFormat::Gray8),
            (8, true, PixelFormat::Gray16),
        ] {
            let label = format!("{bit_depth}-bit signed={signed} {fmt:?} reversible={reversible}");
            let bytes = image(width, height, bit_depth, signed, reversible);
            let row_bytes = width as usize * fmt.bytes_per_pixel();
            let mut expected = vec![0; row_bytes * height as usize];
            j2k::J2kDecoder::new(&bytes)
                .expect("CPU decoder")
                .decode_into(&mut expected, row_bytes, fmt)
                .expect("CPU decode");

            reset_fused_idwt_stores_for_test();
            let surface = J2kDecoder::new(&bytes)
                .expect("decoder")
                .decode_request_to_device(MetalDecodeRequest::full(fmt, BackendRequest::Metal))
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            assert_eq!(
                fused_idwt_stores_for_test(),
                1,
                "{label}: fused store not used"
            );
            let actual = surface.as_bytes().expect("surface bytes");
            assert_eq!(actual.len(), expected.len(), "{label}");
            if let Some(index) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                panic!(
                    "{label}: byte {index}: GPU={}, CPU={}",
                    actual[index], expected[index]
                );
            }
        }
    }
}

#[test]
fn signed_narrow_gray16_stores_match_the_cpu() {
    if !should_run_metal_runtime() {
        return;
    }
    let (width, height) = (65_u32, 49_u32);
    for bit_depth in [1_u8, 4, 7, 8] {
        let span = 1_i32 << bit_depth;
        let samples: Vec<u8> = (0..i32::try_from(width * height).expect("fits i32"))
            .map(|index| ((index * 7 + 3) % span - span / 2).to_le_bytes()[0])
            .collect();
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..EncodeOptions::default()
        };
        let bytes = encode_htj2k(&samples, width, height, 1, bit_depth, true, &options)
            .expect("encode signed ramp");
        let row_bytes = width as usize * 2;
        let mut expected = vec![0; row_bytes * height as usize];
        j2k::J2kDecoder::new(&bytes)
            .expect("CPU decoder")
            .decode_into(&mut expected, row_bytes, PixelFormat::Gray16)
            .expect("CPU decode");
        let mut cpu = j2k::J2kDecoder::new(&bytes).expect("CPU decoder");
        let planes = cpu.decode_components().expect("CPU planes").planes()[0]
            .samples()
            .to_vec();
        let values: Vec<f32> = expected
            .as_chunks::<2>()
            .0
            .iter()
            .map(|sample| f32::from(i16::from_le_bytes(*sample)))
            .collect();
        assert_eq!(
            values, planes,
            "{bit_depth}-bit CPU Gray16 keeps the values"
        );
        let surface = J2kDecoder::new(&bytes)
            .expect("decoder")
            .decode_request_to_device(MetalDecodeRequest::full(
                PixelFormat::Gray16,
                BackendRequest::Metal,
            ))
            .unwrap_or_else(|error| panic!("{bit_depth}-bit: {error}"));
        assert_eq!(
            surface.as_bytes().expect("surface bytes").as_ref(),
            expected.as_slice(),
            "{bit_depth}-bit Metal Gray16"
        );
    }
}

fn cpu_samples_bytes(samples: &j2k::CpuBatchSamples) -> Vec<u8> {
    match samples {
        j2k::CpuBatchSamples::U8(values) => values.clone(),
        j2k::CpuBatchSamples::U16(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        j2k::CpuBatchSamples::I16(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        _ => panic!("unexpected CPU batch sample type"),
    }
}

fn has_apple7_gpu() -> bool {
    use objc2_metal::{MTLDevice, MTLGPUFamily};
    j2k_metal_support::system_default_device()
        .expect("Metal device")
        .supportsFamily(MTLGPUFamily::Apple7)
}

#[test]
fn queued_ht_batch_keeps_compressed_inputs_alive_after_decoder_drop() {
    if !should_run_metal_runtime() {
        return;
    }
    let pixels = |seed: u32| {
        let mut state = seed;
        (0..512 * 512 * 3)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state.to_le_bytes()[0]
            })
            .collect::<Vec<_>>()
    };
    for small_tail in [false, true] {
        let (warm, pending, owners) = {
            let mut options = j2k::BatchDecodeOptions::default();
            options.layout = j2k::BatchLayout::Nhwc;
            let mut decoder = crate::MetalBatchDecoder::system_default_with_options(options)
                .expect("Metal batch decoder");
            let settings = EncodeOptions {
                reversible: true,
                use_mct: true,
                num_decomposition_levels: 3,
                ..EncodeOptions::default()
            };
            let mut inputs: Vec<_> = (1..=8)
                .map(|seed| {
                    let stream = encode_htj2k(&pixels(seed), 512, 512, 3, 8, false, &settings)
                        .expect("encode RGB8");
                    j2k::EncodedImage::full(stream.into())
                })
                .collect();
            let owners: Vec<_> = inputs
                .iter()
                .map(|input| std::sync::Arc::downgrade(&input.bytes))
                .collect();
            inputs.push(inputs[2].clone());
            if small_tail {
                let flat = vec![128; 512 * 512 * 3];
                let stream =
                    encode_htj2k(&flat, 512, 512, 3, 8, false, &settings).expect("flat RGB8");
                assert!(stream.len() < 4096);
                inputs.push(j2k::EncodedImage::full(stream.into()));
            }
            let warm = decoder
                .submit_batch(vec![inputs[0].clone(), inputs[1].clone()])
                .expect("first submission");
            let pending = decoder.submit_batch(inputs).expect("submit batch");
            (warm, pending, owners)
        };
        // WHY: Freed pages often keep their old bytes, so matching pixels alone
        // can't show that the submission still owns its inputs. The small tail
        // has no whole page to map, so that batch reads a copy.
        if !small_tail && has_apple7_gpu() {
            assert!(owners.iter().all(|owner| owner.strong_count() > 0));
        }
        let first = warm.wait().expect("complete first submission");
        assert!(first.errors().is_empty() && first.group_errors().is_empty());
        let result = pending.wait().expect("complete batch");
        assert!(result.errors().is_empty() && result.group_errors().is_empty());
        assert_eq!(result.groups().len(), 1);
        let surfaces = result.groups()[0].surfaces();
        assert_eq!(surfaces.len(), 9 + usize::from(small_tail));
        for (surface, seed) in surfaces.iter().zip((1..=8).chain([3])) {
            assert_eq!(surface.as_bytes().unwrap().as_ref(), pixels(seed));
        }
        if small_tail {
            assert!(surfaces[9]
                .as_bytes()
                .unwrap()
                .iter()
                .all(|&value| value == 128));
        }
    }
}

#[test]
fn large_rgb_batches_preserve_pixels_when_one_block_grid_changes() {
    if !should_run_metal_runtime() {
        return;
    }
    let mut options = j2k::BatchDecodeOptions::default();
    options.layout = j2k::BatchLayout::Nhwc;
    let mut decoder = crate::MetalBatchDecoder::system_default_with_options(options)
        .expect("Metal batch decoder");
    let mut pixels = j2k_test_support::gpu_bench_rgb8(1024, 1024);
    let mut encode = |index: u8, block_exp, guard_bits| {
        pixels[0] = index;
        let settings = EncodeOptions {
            reversible: true,
            use_mct: true,
            guard_bits,
            num_decomposition_levels: 3,
            code_block_width_exp: block_exp,
            code_block_height_exp: block_exp,
            ..EncodeOptions::default()
        };
        let bytes = encode_htj2k(&pixels, 1024, 1024, 3, 8, false, &settings).expect("encode RGB8");
        j2k::EncodedImage::full(bytes.into())
    };
    let mut images: Vec<_> = (0..16).map(|i| encode(i, 4, 2)).collect();
    let smaller_blocks = encode(15, 3, 2);
    let wider_coefficients = encode(15, 4, 4);
    for (last, packing) in [
        (images[15].clone(), u32::MAX),
        (smaller_blocks, 0),
        (wider_coefficients, 512),
    ] {
        images[15] = last;
        let result = decoder.decode_batch(images.clone()).expect("Metal decode");
        let chosen = take_ht_coefficient_packing_for_test();
        if has_apple7_gpu() {
            assert_eq!(chosen, Some(packing));
        }
        assert!(result.errors().is_empty() && result.group_errors().is_empty());
        assert_eq!(result.groups().len(), 1);
        let surfaces = result.groups()[0].surfaces();
        assert_eq!(surfaces.len(), images.len());
        for (index, surface) in surfaces.iter().enumerate() {
            pixels[0] = u8::try_from(index).unwrap();
            assert!(
                surface.as_bytes().expect("RGB8 pixels").as_ref() == pixels,
                "image {index}"
            );
        }
    }
}

#[test]
fn stacked_batches_store_their_last_level_directly_and_match_the_cpu() {
    if !should_run_metal_runtime() {
        return;
    }
    let options = {
        let mut options = j2k::BatchDecodeOptions::default();
        options.layout = j2k::BatchLayout::Nhwc;
        options
    };
    let mut metal = crate::MetalBatchDecoder::system_default_with_options(options)
        .expect("Metal batch decoder");
    let mut cpu = j2k::CpuBatchDecoder::new(options);
    for reversible in [true, false] {
        for (bit_depth, signed) in [
            (7, false),
            (7, true),
            (8, false),
            (9, false),
            (9, true),
            (12, false),
            (12, true),
        ] {
            let label = format!("{bit_depth}-bit signed={signed} reversible={reversible}");
            let inputs = || {
                (0..4)
                    .map(|seed| j2k::EncodedImage {
                        bytes: std::sync::Arc::from(seeded_image(
                            131, 77, bit_depth, signed, reversible, seed,
                        )),
                        request: j2k::DecodeRequest::Full,
                    })
                    .collect::<Vec<_>>()
            };
            let expected: Vec<u8> = {
                let prepared = cpu.prepare(inputs()).expect("CPU prepare");
                let result = cpu.decode_prepared(&prepared).expect("CPU decode");
                assert!(result.errors().is_empty(), "{label}: CPU errors");
                result
                    .groups()
                    .iter()
                    .flat_map(|group| cpu_samples_bytes(group.samples()))
                    .collect()
            };
            let prepared = metal.prepare(inputs()).expect("Metal prepare");
            reset_fused_idwt_stores_for_test();
            let result = metal.decode_prepared(&prepared).expect("Metal decode");
            assert!(
                result.errors().is_empty() && result.group_errors().is_empty(),
                "{label}: Metal errors"
            );
            let mut actual = Vec::new();
            for group in result.groups() {
                for surface in group.surfaces() {
                    actual.extend_from_slice(&surface.as_bytes().expect("surface bytes"));
                }
            }
            assert_eq!(actual, expected, "{label}");
            assert!(
                fused_idwt_stores_for_test() > 0,
                "{label}: fused store not used"
            );
        }
    }
}

struct DefaultStackedRuns;

impl Drop for DefaultStackedRuns {
    fn drop(&mut self) {
        crate::engine::test_counters::set_stacked_run_len_for_test(0);
    }
}

#[test]
fn stacked_groups_split_into_runs_keep_every_image_in_place() {
    if !should_run_metal_runtime() {
        return;
    }
    let _restore = DefaultStackedRuns;
    let options = {
        let mut options = j2k::BatchDecodeOptions::default();
        options.layout = j2k::BatchLayout::Nhwc;
        options
    };
    let mut metal = crate::MetalBatchDecoder::system_default_with_options(options)
        .expect("Metal batch decoder");
    let mut cpu = j2k::CpuBatchDecoder::new(options);
    let inputs = || {
        (0..5)
            .map(|seed| j2k::EncodedImage {
                bytes: std::sync::Arc::from(seeded_image(96, 64, 12, false, true, seed)),
                request: j2k::DecodeRequest::Full,
            })
            .collect::<Vec<_>>()
    };
    let expected: Vec<u8> = {
        let prepared = cpu.prepare(inputs()).expect("CPU prepare");
        let result = cpu.decode_prepared(&prepared).expect("CPU decode");
        result
            .groups()
            .iter()
            .flat_map(|group| cpu_samples_bytes(group.samples()))
            .collect()
    };
    crate::engine::test_counters::set_stacked_run_len_for_test(2);
    let prepared = metal.prepare(inputs()).expect("Metal prepare");
    let result = metal.decode_prepared(&prepared).expect("Metal decode");
    assert!(result.errors().is_empty() && result.group_errors().is_empty());
    let mut actual = Vec::new();
    for group in result.groups() {
        for surface in group.surfaces() {
            actual.extend_from_slice(&surface.as_bytes().expect("surface bytes"));
        }
    }
    assert_eq!(actual, expected);
}

#[test]
fn separate_signed_seven_bit_store_keeps_gray16_values() {
    if !should_run_metal_runtime() {
        return;
    }
    let source = [-64_i8, -1, 0, 63];
    let pixels: Vec<_> = source
        .into_iter()
        .map(|value| value.to_le_bytes()[0])
        .collect();
    let bytes = encode_htj2k(
        &pixels,
        4,
        1,
        1,
        7,
        true,
        &EncodeOptions {
            num_decomposition_levels: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let header = j2k_native::inspect_j2k_codestream_header(&bytes).unwrap();
    assert_eq!(header.resolution_levels, 1);
    assert_eq!(header.component_info[0].bit_depth, 7);
    assert!(header.component_info[0].signed);
    reset_fused_idwt_stores_for_test();
    let surface = J2kDecoder::new(&bytes)
        .unwrap()
        .decode_request_to_device(MetalDecodeRequest::full(
            PixelFormat::Gray16,
            BackendRequest::Metal,
        ))
        .unwrap();
    assert_eq!(fused_idwt_stores_for_test(), 0);
    let expected: Vec<_> = [-64_i16, -1, 0, 63]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    assert_eq!(surface.as_bytes().unwrap().as_ref(), expected);
}
