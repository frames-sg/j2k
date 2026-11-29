// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

#[cfg(target_os = "macos")]
#[test]
fn combined_input_mct_production_route_is_limited_to_measured_rgb8_geometry() {
    for context in [
        J2kEncodeContext {
            num_pixels: 64 * 64,
            num_components: 3,
            bit_depth: 8,
            signed: false,
            reversible: false,
        },
        J2kEncodeContext {
            num_pixels: 1024 * 1024,
            num_components: 3,
            bit_depth: 8,
            signed: false,
            reversible: false,
        },
        J2kEncodeContext {
            num_pixels: 512 * 512,
            num_components: 3,
            bit_depth: 12,
            signed: false,
            reversible: false,
        },
    ] {
        let mut accelerator = MetalEncodeStageAccelerator::default();
        accelerator
            .begin_encode(context)
            .expect("valid route context");
        let pixels = [0_u8; 3];
        let output = accelerator
            .encode_deinterleave_mct(J2kDeinterleaveMctToF32Job {
                pixels: &pixels,
                num_pixels: 1,
                bit_depth: 8,
                signed: false,
                reversible: false,
            })
            .expect("unmeasured route declines without backend work");
        assert!(output.is_none());
        assert_eq!(accelerator.combined_input_mct_dispatches(), 0);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn metal_encode_deinterleave_invalid_component_count_errors_without_dispatch() {
    let pixels = [0_u8; 10];
    let mut accelerator = MetalEncodeStageAccelerator::default();

    let err = accelerator
        .encode_deinterleave(J2kDeinterleaveToF32Job {
            pixels: &pixels,
            num_pixels: 2,
            num_components: 5,
            bit_depth: 8,
            signed: false,
        })
        .unwrap_err();

    assert_eq!(
        err,
        j2k::J2kEncodeStageError::unsupported(
            "J2K Metal encode deinterleave supports 1-4 component samples",
        )
    );
    assert_eq!(accelerator.deinterleave_attempts(), 1);
    assert_eq!(accelerator.deinterleave_dispatches(), 0);
    assert_eq!(accelerator.dispatch_report().deinterleave, 0);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_encode_deinterleave_compute_rejects_invalid_shape_structured() {
    let pixels = [0_u8; 10];

    let err = compute::encode_deinterleave_to_f32(J2kDeinterleaveToF32Job {
        pixels: &pixels,
        num_pixels: 2,
        num_components: 5,
        bit_depth: 8,
        signed: false,
    })
    .unwrap_err();

    assert!(matches!(
        err,
        crate::Error::UnsupportedMetalRequest {
            reason: "J2K Metal encode deinterleave supports 1-4 component samples"
        }
    ));
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug)]
struct QuantizeCase {
    step_exponent: u16,
    step_mantissa: u16,
    range_bits: u8,
    reversible: bool,
}

/// Metal's quantized coefficients for `case` against the CPU reference, on
/// mixed fractional samples and on both sides of the deadzone boundaries.
#[cfg(target_os = "macos")]
fn assert_quantize_matches_cpu(name: &str, case: QuantizeCase) {
    let mut coefficients = (0_u16..257)
        .map(|idx| {
            let centered = f32::from(idx) - 128.0;
            centered * 0.375 + f32::from(idx % 7) * 0.125 - if idx % 5 == 0 { 0.5 } else { 0.0 }
        })
        .collect::<Vec<_>>();
    if !case.reversible {
        let exponent = i32::from(case.range_bits) - i32::from(case.step_exponent);
        let base = 2.0_f32.powi(exponent);
        let delta = base * (1.0 + f32::from(case.step_mantissa) / 2048.0);
        for magnitude in [1_u16, 2, 5, 30, 255, 4_096] {
            let boundary = delta * f32::from(magnitude);
            let below = f32::from_bits(boundary.to_bits() - 1);
            let above = f32::from_bits(boundary.to_bits() + 1);
            coefficients.extend([below, boundary, above, -below, -boundary, -above]);
        }
    }
    let expected = quantize_reference(
        &coefficients,
        case.step_exponent,
        case.step_mantissa,
        case.range_bits,
        case.reversible,
    );
    let actual = compute::encode_quantize_subband(J2kQuantizeSubbandJob {
        coefficients: &coefficients,
        step_exponent: case.step_exponent,
        step_mantissa: case.step_mantissa,
        range_bits: case.range_bits,
        reversible: case.reversible,
    })
    .unwrap_or_else(|err| panic!("Metal quantize_subband failed for {name}: {err}"));

    assert_eq!(actual.len(), expected.len(), "{name} length");
    if let Some((index, (&actual, &expected))) = actual
        .iter()
        .zip(&expected)
        .enumerate()
        .find(|(_, (actual, expected))| actual != expected)
    {
        panic!(
            "{name} coefficient[{index}]={:?} (bits={:#010x}): Metal={actual}, CPU={expected}",
            coefficients[index],
            coefficients[index].to_bits()
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn metal_quantize_subband_kernel_matches_cpu_reference_at_boundaries() {
    if !should_run_metal_runtime() {
        return;
    }

    for (name, case) in [
        (
            "reversible",
            QuantizeCase {
                step_exponent: 12,
                step_mantissa: 0,
                range_bits: 8,
                reversible: true,
            },
        ),
        (
            "irreversible_delta_1",
            QuantizeCase {
                step_exponent: 8,
                step_mantissa: 0,
                range_bits: 8,
                reversible: false,
            },
        ),
        (
            "irreversible_fractional_delta",
            QuantizeCase {
                step_exponent: 9,
                step_mantissa: 512,
                range_bits: 8,
                reversible: false,
            },
        ),
        (
            "irreversible_large_delta",
            QuantizeCase {
                step_exponent: 6,
                step_mantissa: 1024,
                range_bits: 10,
                reversible: false,
            },
        ),
    ] {
        assert_quantize_matches_cpu(name, case);
    }
}

/// The step size `2^(range_bits - step_exponent) * (1 + mantissa / 2048)`
/// across the exponents codestreams use, from steps far below one sample to
/// steps of millions, with the extreme and a fractional mantissa each.
#[cfg(target_os = "macos")]
#[test]
fn metal_quantize_subband_matches_cpu_across_step_exponents() {
    if !should_run_metal_runtime() {
        return;
    }

    for (range_bits, step_exponent) in [
        (8_u8, 31_u16),
        (8, 28),
        (10, 22),
        (12, 18),
        (9, 13),
        (12, 14),
        (12, 11),
        (16, 14),
        (16, 8),
        (20, 8),
        (24, 8),
        (24, 4),
        (24, 0),
    ] {
        for step_mantissa in [0_u16, 1, 777, 2047] {
            let case = QuantizeCase {
                step_exponent,
                step_mantissa,
                range_bits,
                reversible: false,
            };
            let exponent = i32::from(range_bits) - i32::from(step_exponent);
            assert_quantize_matches_cpu(&format!("exponent {exponent} {case:?}"), case);
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn metal_quantize_subband_stage_reports_dispatch() {
    if !should_run_metal_runtime() {
        return;
    }

    let coefficients = [-4.5, -1.25, -0.5, 0.0, 0.5, 1.25, 4.5];
    let expected = quantize_reference(&coefficients, 8, 0, 8, true);
    let mut accelerator = MetalEncodeStageAccelerator::default();

    let actual = accelerator
        .encode_quantize_subband(J2kQuantizeSubbandJob {
            coefficients: &coefficients,
            step_exponent: 8,
            step_mantissa: 0,
            range_bits: 8,
            reversible: true,
        })
        .expect("Metal quantize_subband stage should not error")
        .expect("Metal quantize_subband should dispatch");

    assert_eq!(actual, expected);
    assert_eq!(accelerator.quantize_subband_attempts(), 1);
    assert_eq!(accelerator.quantize_subband_dispatches(), 1);
    assert_eq!(accelerator.dispatch_report().quantize_subband, 1);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_quantize_subband_invalid_shape_errors_without_dispatch() {
    let coefficients = [1.0, -2.0, 3.0];
    let mut accelerator = MetalEncodeStageAccelerator::default();

    let err = accelerator
        .encode_quantize_subband(J2kQuantizeSubbandJob {
            coefficients: &coefficients,
            step_exponent: 8,
            step_mantissa: 2048,
            range_bits: 8,
            reversible: false,
        })
        .unwrap_err();

    assert_eq!(
        err,
        j2k::J2kEncodeStageError::unsupported(
            "J2K Metal encode quantize_subband supports step mantissas <= 2047",
        )
    );
    assert_eq!(accelerator.quantize_subband_attempts(), 1);
    assert_eq!(accelerator.quantize_subband_dispatches(), 0);
    assert_eq!(accelerator.dispatch_report().quantize_subband, 0);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_quantize_subband_compute_rejects_invalid_shape_structured() {
    let coefficients = [1.0, -2.0, 3.0];
    let err = compute::encode_quantize_subband(J2kQuantizeSubbandJob {
        coefficients: &coefficients,
        step_exponent: 8,
        step_mantissa: 2048,
        range_bits: 8,
        reversible: false,
    })
    .unwrap_err();

    assert!(matches!(
        err,
        crate::Error::UnsupportedMetalRequest {
            reason: "J2K Metal encode quantize_subband supports step mantissas <= 2047"
        }
    ));
}

#[test]
fn auto_encode_deinterleave_disabled_fallback_still_encodes() {
    // Two components keep the staged deinterleave. Grayscale takes the fused
    // CPU path instead when Auto declines every stage.
    let mut pixels = Vec::with_capacity(8 * 8 * 2 * 2);
    for idx in 0..8 * 8 * 2 {
        let sample = u16::try_from((idx * 257 + 19) & 0xffff).expect("masked sample fits u16");
        pixels.extend_from_slice(&sample.to_le_bytes());
    }
    let samples =
        J2kLosslessSamples::new(&pixels, 8, 8, 2, 16, false).expect("valid GrayAlpha16 samples");
    let options = J2kLosslessEncodeOptions::default().with_max_decomposition_levels(Some(0));
    let mut accelerator = MetalEncodeStageAccelerator::for_auto_host_output();

    let encoded = encode_j2k_lossless_with_accelerator(
        samples,
        &options,
        j2k_core::BackendKind::Metal,
        &mut accelerator,
    )
    .expect("GrayAlpha16 encode should succeed with CPU deinterleave fallback");
    let decoded = Image::new(&encoded.codestream, &DecodeSettings::default())
        .expect("codestream parses")
        .decode_native()
        .expect("codestream decodes");

    assert_eq!(decoded.data, pixels);
    assert_eq!(encoded.dispatch_report.deinterleave, 0);
    assert_eq!(accelerator.deinterleave_attempts(), 1);
    assert_eq!(accelerator.deinterleave_dispatches(), 0);
}

#[test]
fn auto_gray16_encode_fuses_cpu_stages_without_a_deinterleave_attempt() {
    let mut pixels = Vec::with_capacity(8 * 8 * 2);
    for idx in 0..8 * 8 {
        let sample = u16::try_from((idx * 257 + 19) & 0xffff).expect("masked sample fits u16");
        pixels.extend_from_slice(&sample.to_le_bytes());
    }
    let samples =
        J2kLosslessSamples::new(&pixels, 8, 8, 1, 16, false).expect("valid Gray16 samples");
    let options = J2kLosslessEncodeOptions::default().with_max_decomposition_levels(Some(0));
    let mut accelerator = MetalEncodeStageAccelerator::for_auto_host_output();

    let encoded = encode_j2k_lossless_with_accelerator(
        samples,
        &options,
        j2k_core::BackendKind::Metal,
        &mut accelerator,
    )
    .expect("Gray16 encode should succeed on the fused CPU path");
    let decoded = Image::new(&encoded.codestream, &DecodeSettings::default())
        .expect("codestream parses")
        .decode_native()
        .expect("codestream decodes");

    assert_eq!(decoded.data, pixels);
    assert_eq!(encoded.dispatch_report.deinterleave, 0);
    assert_eq!(accelerator.deinterleave_attempts(), 0);
    assert_eq!(accelerator.deinterleave_dispatches(), 0);
}

#[cfg(target_os = "macos")]
#[test]
fn disabled_combined_input_mct_uses_exact_separate_stage_fallback() {
    if !should_run_metal_runtime() {
        return;
    }
    let _route = crate::profile_env::override_fused_input_mct_disabled(true);
    let pixels = (0_u8..192)
        .map(|index| index.wrapping_mul(37).wrapping_add(11))
        .collect::<Vec<_>>();
    let samples = J2kLosslessSamples::new(&pixels, 8, 8, 3, 8, false).expect("valid RGB8 samples");
    let options = J2kLosslessEncodeOptions::default().with_max_decomposition_levels(Some(0));
    let mut accelerator = MetalEncodeStageAccelerator::default();

    let encoded = encode_j2k_lossless_with_accelerator(
        samples,
        &options,
        j2k_core::BackendKind::Metal,
        &mut accelerator,
    )
    .expect("separate-stage fallback encode");
    let decoded = Image::new(&encoded.codestream, &DecodeSettings::default())
        .expect("codestream parses")
        .decode_native()
        .expect("codestream decodes");

    assert_eq!(decoded.data, pixels);
    assert_eq!(accelerator.combined_input_mct_attempts(), 1);
    assert_eq!(accelerator.combined_input_mct_dispatches(), 0);
    assert_eq!(accelerator.deinterleave_dispatches(), 1);
    assert_eq!(accelerator.forward_rct_dispatches(), 1);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_dispatch_option_treats_unavailable_as_no_dispatch() {
    let result: j2k::J2kEncodeStageResult<Option<u8>> =
        super::super::metal_dispatch_option(Err(crate::Error::MetalUnavailable), "kernel failed");

    assert!(matches!(result, Ok(None)));
}

#[cfg(target_os = "macos")]
#[test]
fn metal_dispatch_option_preserves_kernel_errors() {
    let result: j2k::J2kEncodeStageResult<Option<u8>> = super::super::metal_dispatch_option(
        Err(crate::Error::MetalKernel {
            message: "bad status".to_string(),
        }),
        "kernel failed",
    );

    let error = result.expect_err("kernel failure must not be downgraded");
    assert_eq!(error.kind(), j2k::J2kEncodeStageErrorKind::Backend);
    assert_eq!(error.reason(), "kernel failed");
    assert!(matches!(
        error,
        j2k::J2kEncodeStageError::Backend { source, .. }
            if source.to_string().contains("bad status")
    ));
}

#[test]
fn metal_encode_stage_accelerator_preserves_cpu_codestream_validity() {
    #[cfg(target_os = "macos")]
    if !should_run_metal_runtime() {
        return;
    }

    let pixels: Vec<u8> = (0..8 * 8 * 3)
        .map(|i| u8::try_from(i & 0xFF).expect("masked pixel fits u8"))
        .collect();
    let samples = J2kLosslessSamples::new(&pixels, 8, 8, 3, 8, false).expect("valid RGB samples");
    let options = J2kLosslessEncodeOptions::default()
        .with_backend(EncodeBackendPreference::Auto)
        .with_max_decomposition_levels(Some(1));
    let mut accelerator = MetalEncodeStageAccelerator::default();

    let encoded = encode_j2k_lossless_with_accelerator(
        samples,
        &options,
        j2k_core::BackendKind::Metal,
        &mut accelerator,
    )
    .expect("encode with metal stage accelerator");
    let decoded = Image::new(&encoded.codestream, &DecodeSettings::default())
        .expect("codestream parses")
        .decode_native()
        .expect("codestream decodes");

    assert_eq!(decoded.width, 8);
    assert_eq!(decoded.height, 8);
    assert_eq!(decoded.num_components, 3);
    assert_eq!(decoded.bit_depth, 8);
    assert_eq!(accelerator.combined_input_mct_attempts(), 1);
    #[cfg(target_os = "macos")]
    assert_eq!(accelerator.combined_input_mct_dispatches(), 0);
    assert_eq!(accelerator.deinterleave_attempts(), 1);
    assert_eq!(
        accelerator.deinterleave_dispatches(),
        usize::from(cfg!(target_os = "macos"))
    );
    assert_eq!(accelerator.forward_rct_attempts(), 1);
    assert_eq!(accelerator.forward_dwt53_attempts(), 3);
    assert!(accelerator.tier1_code_block_attempts() > 0);
    assert_eq!(accelerator.packetization_attempts(), 1);
}

#[test]
fn metal_encode_stage_accelerator_can_leave_forward_rct_on_cpu() {
    let mut plane0 = vec![0.0, 64.0, 128.0, 255.0];
    let mut plane1 = vec![3.0, 67.0, 131.0, 252.0];
    let mut plane2 = vec![7.0, 71.0, 135.0, 248.0];
    let original = (plane0.clone(), plane1.clone(), plane2.clone());
    let mut accelerator = MetalEncodeStageAccelerator::with_cpu_forward_rct();

    let dispatched = accelerator
        .encode_forward_rct(J2kForwardRctJob {
            plane0: &mut plane0,
            plane1: &mut plane1,
            plane2: &mut plane2,
        })
        .expect("CPU RCT fallback should be selectable");

    assert!(!dispatched);
    assert_eq!(accelerator.forward_rct_attempts(), 1);
    assert_eq!(accelerator.forward_rct_dispatches(), 0);
    assert_eq!((plane0, plane1, plane2), original);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_forward_ict_dispatch_matches_cpu_reference_exactly() {
    fn assert_exact(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{label}[{index}] mismatch: actual={actual}, expected={expected}"
            );
        }
    }

    fn centered_u8(value: u32) -> f32 {
        f32::from(u8::try_from(value & 0xff).expect("masked sample fits u8")) - 128.0
    }

    if !should_run_metal_runtime() {
        return;
    }

    let mut plane0 = (0_u32..4_096)
        .map(|index| centered_u8(index * 17 + index / 7))
        .collect::<Vec<_>>();
    let mut plane1 = (0_u32..4_096)
        .map(|index| centered_u8(index * 29 + index / 11 + 31))
        .collect::<Vec<_>>();
    let mut plane2 = (0_u32..4_096)
        .map(|index| centered_u8(index * 43 + index / 13 + 73))
        .collect::<Vec<_>>();
    plane0.extend([32.0, 35.0]);
    plane1.extend([-7.0, -5.0]);
    plane2.extend([-75.0, -74.0]);
    let expected =
        forward_ict_reference(Vec::from([plane0.clone(), plane1.clone(), plane2.clone()]));
    let mut accelerator = MetalEncodeStageAccelerator::default();

    let dispatched = accelerator
        .encode_forward_ict(J2kForwardIctJob {
            plane0: &mut plane0,
            plane1: &mut plane1,
            plane2: &mut plane2,
        })
        .expect("Metal ICT dispatch");

    assert!(dispatched);
    assert_exact(&plane0, &expected[0], "Y");
    assert_exact(&plane1, &expected[1], "Cb");
    assert_exact(&plane2, &expected[2], "Cr");
    assert_eq!(accelerator.forward_ict_attempts(), 1);
    assert_eq!(accelerator.forward_ict_dispatches(), 1);
    let report = accelerator.dispatch_report();
    assert_eq!(report.forward_ict, 1);
    assert_eq!(report.forward_rct, 0);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_forward_ict_invalid_plane_lengths_error_without_dispatch() {
    let mut plane0 = vec![0.0, 64.0];
    let mut plane1 = vec![3.0];
    let mut plane2 = vec![7.0, 71.0];
    let original = (plane0.clone(), plane1.clone(), plane2.clone());
    let mut accelerator = MetalEncodeStageAccelerator::default();

    let err = accelerator
        .encode_forward_ict(J2kForwardIctJob {
            plane0: &mut plane0,
            plane1: &mut plane1,
            plane2: &mut plane2,
        })
        .unwrap_err();

    assert_eq!(
        err,
        j2k::J2kEncodeStageError::unsupported("J2K Metal forward ICT plane lengths must match")
    );
    assert_eq!(accelerator.forward_ict_attempts(), 1);
    assert_eq!(accelerator.forward_ict_dispatches(), 0);
    assert_eq!(accelerator.dispatch_report().forward_ict, 0);
    assert_eq!((plane0, plane1, plane2), original);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_forward_ict_compute_rejects_invalid_shape_structured() {
    let mut plane0 = vec![0.0, 64.0];
    let mut plane1 = vec![3.0];
    let mut plane2 = vec![7.0, 71.0];

    let err = compute::encode_forward_ict(&mut plane0, &mut plane1, &mut plane2).unwrap_err();

    assert!(matches!(
        err,
        crate::Error::UnsupportedMetalRequest {
            reason: "J2K Metal forward ICT plane lengths must match"
        }
    ));
}

#[cfg(target_os = "macos")]
#[test]
#[expect(
    clippy::cast_sign_loss,
    reason = "bounded synthetic sample expression is nonnegative"
)]
fn metal_forward_rct_dispatch_round_trips_rgb8_lossless_tile() {
    if !should_run_metal_runtime() {
        return;
    }

    let pixels: Vec<u8> = (0..7 * 5 * 3).map(|i| ((i * 17) & 0xFF) as u8).collect();
    let samples = J2kLosslessSamples::new(&pixels, 7, 5, 3, 8, false).expect("valid RGB samples");
    let options = J2kLosslessEncodeOptions::default()
        .with_backend(EncodeBackendPreference::RequireDevice)
        .with_max_decomposition_levels(Some(0));
    let mut accelerator = MetalEncodeStageAccelerator::default();

    let encoded = encode_j2k_lossless_with_accelerator(
        samples,
        &options,
        BackendKind::Metal,
        &mut accelerator,
    )
    .expect("encode with metal forward RCT");
    let decoded = Image::new(&encoded.codestream, &DecodeSettings::default())
        .expect("codestream parses")
        .decode_native()
        .expect("codestream decodes");

    assert_eq!(decoded.data, pixels);
    assert_eq!(encoded.dispatch_report.deinterleave, 1);
    assert_eq!(accelerator.combined_input_mct_attempts(), 1);
    assert_eq!(accelerator.combined_input_mct_dispatches(), 0);
    assert_eq!(accelerator.deinterleave_attempts(), 1);
    assert_eq!(accelerator.deinterleave_dispatches(), 1);
    assert_eq!(accelerator.forward_rct_attempts(), 1);
    assert_eq!(accelerator.forward_rct_dispatches(), 1);
}

#[cfg(target_os = "macos")]
#[test]
#[expect(
    clippy::cast_sign_loss,
    reason = "bounded synthetic byte expression is nonnegative"
)]
fn metal_deinterleave_gray16_lossless_facade_dispatches_and_round_trips() {
    if !should_run_metal_runtime() {
        return;
    }

    let mut pixels = Vec::with_capacity(8 * 8 * 2);
    for idx in 0..8 * 8 {
        let sample = ((idx * 1021 + 0x2345) & 0xffff) as u16;
        pixels.extend_from_slice(&sample.to_le_bytes());
    }
    let samples =
        J2kLosslessSamples::new(&pixels, 8, 8, 1, 16, false).expect("valid Gray16 samples");
    let mut accelerator = MetalEncodeStageAccelerator::default();

    let encoded = encode_j2k_lossless_with_accelerator(
        samples,
        &lossless_options! {
            backend: EncodeBackendPreference::RequireDevice,
            max_decomposition_levels: Some(0),
        },
        BackendKind::Metal,
        &mut accelerator,
    )
    .expect("Metal-accelerated Gray16 lossless encode");
    let decoded = Image::new(&encoded.codestream, &DecodeSettings::default())
        .expect("codestream parses")
        .decode_native()
        .expect("codestream decodes");

    assert_eq!(decoded.data, pixels);
    assert_eq!(encoded.dispatch_report.deinterleave, 1);
    assert_eq!(accelerator.deinterleave_attempts(), 1);
    assert_eq!(accelerator.deinterleave_dispatches(), 1);
}

#[cfg(target_os = "macos")]
#[test]
#[expect(
    clippy::cast_sign_loss,
    reason = "bounded synthetic pixel expression is nonnegative"
)]
fn metal_validation_decodes_and_compares_lossless_codestream_on_device() {
    if !should_run_metal_runtime() {
        return;
    }

    let pixels: Vec<u8> = (0..16 * 16 * 3).map(|i| ((i * 29) & 0xFF) as u8).collect();
    let samples = J2kLosslessSamples::new(&pixels, 16, 16, 3, 8, false).unwrap();
    let encoded = j2k::encode_j2k_lossless(
        samples,
        &lossless_options! {
            backend: EncodeBackendPreference::CpuOnly,
        },
    )
    .expect("lossless encode");

    super::super::validate_lossless_roundtrip_on_metal(samples, &encoded.codestream)
        .expect("Metal lossless validation");
}

/// f32 holds every integer only below 2^24, and the RCT and 5/3 lifting sums
/// of 17- to 24-bit planes leave that range. The Metal deinterleave refuses
/// such planes before RCT or 5/3 can see them, so an explicit Metal encode
/// fails instead of transforming them, and the automatic host-output
/// accelerator leaves the whole encode to the CPU.
#[cfg(target_os = "macos")]
#[test]
fn metal_rct_and_dwt53_refuse_planes_wider_than_sixteen_bits() {
    if !should_run_metal_runtime() {
        return;
    }

    let (width, height) = (32_u32, 24_u32);
    for bit_depth in [17_u8, 24] {
        let mask = (1_u32 << bit_depth) - 1;
        let mut state = 0x2545_f491_u32;
        let pixels: Vec<u8> = (0..width * height * 3)
            .flat_map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let [low, middle, high, _] = (state & mask).to_le_bytes();
                [low, middle, high]
            })
            .collect();
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..EncodeOptions::default()
        };
        let cpu = j2k_native::encode(&pixels, width, height, 3, bit_depth, false, &options)
            .expect("CPU wide-plane lossless encode");
        let encode = |accelerator: &mut MetalEncodeStageAccelerator| {
            let result = j2k_native::encode_with_accelerator(
                &pixels,
                width,
                height,
                3,
                bit_depth,
                false,
                &options,
                accelerator,
            );
            assert_eq!(
                accelerator.forward_rct_dispatches(),
                0,
                "{bit_depth}-bit RCT"
            );
            assert_eq!(
                accelerator.forward_dwt53_dispatches(),
                0,
                "{bit_depth}-bit 5/3 DWT"
            );
            result
        };
        for mut explicit in [
            MetalEncodeStageAccelerator::default(),
            MetalEncodeStageAccelerator::with_cpu_forward_rct(),
        ] {
            let error = encode(&mut explicit).expect_err("explicit Metal must refuse wide planes");
            assert!(
                error
                    .to_string()
                    .contains("J2K Metal encode deinterleave supports 1-16 bits per sample"),
                "{bit_depth}-bit: {error}"
            );
        }
        let automatic = encode(&mut MetalEncodeStageAccelerator::for_auto_host_output())
            .unwrap_or_else(|error| panic!("{bit_depth}-bit automatic encode: {error}"));
        assert!(
            automatic == cpu,
            "{bit_depth}-bit codestream differs from the CPU"
        );
    }
}
