// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::{vec, vec::Vec};

use super::super::bitplane_encode;
use super::super::block::tests::support::reference;
use super::super::block::{Orientation, Style};
use super::coefficient::SignMagnitude;
use super::reconstruction::{reconstruct_irreversible_midpoint, MidpointReconstructor};
use super::{decode_job, ClassicBlockWorkspace, Coefficient, Part1BlockToDecode};
use crate::error::Result;
use crate::j2c::build::SubBandKind;
use crate::j2c::codestream::CodeBlockStyle;
use crate::measures::Dimensions;
use crate::J2kCodeBlockSegment;
use j2k_codec_math::classic::reversible_midpoint_bit;

/// A coefficient with `sign` 1 for negative.
fn coefficient(magnitude: u64, sign: u8) -> Coefficient {
    magnitude | u64::from(sign) << 63
}

/// Builds coefficients bit by bit.
trait Build {
    fn push_bit_at(&mut self, bit: u32, position: u8);
    fn set_sign(&mut self, sign: u8);
}

impl Build for Coefficient {
    fn push_bit_at(&mut self, bit: u32, position: u8) {
        *self |= Self::from(bit) << position;
    }

    fn set_sign(&mut self, sign: u8) {
        *self |= Self::from(sign) << 63;
    }
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "maps over borrowed coefficients"
)]
pub(super) fn as_i32(coefficient: &Coefficient) -> i32 {
    i32::try_from(coefficient.get_i64()).expect("coefficient fits i32")
}

#[expect(
    clippy::too_many_arguments,
    clippy::trivially_copy_pass_by_ref,
    reason = "the header fields of a code-block, in codestream order"
)]
pub(super) fn decode_code_block_segments_validated(
    data: &[u8],
    segments: &[J2kCodeBlockSegment],
    width: u32,
    height: u32,
    zero_bit_planes: u8,
    coding_passes: u8,
    total_bitplanes: u8,
    sub_band_kind: SubBandKind,
    style: &CodeBlockStyle,
    strict: bool,
    workspace: &mut ClassicBlockWorkspace,
) -> Result<()> {
    let main_header = Part1BlockToDecode {
        size: Dimensions { width, height },
        zero_bit_planes,
        pass_count: coding_passes,
        magnitude_bit_planes: total_bitplanes,
        sub_band_kind,
        style: *style,
        damage_is_error: strict,
    };
    decode_job(data, segments, &main_header, workspace)
}

fn seed_130_cb_coefficients() -> Vec<i32> {
    let mut coefficients = Vec::with_capacity(64 * 64);
    let mut state = 0x82u32 ^ 0x9e37_79b9;
    for _ in 0..64 * 64 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let g = u8::try_from(state >> 24).expect("shifted PRNG channel fits u8");
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let b = u8::try_from(state >> 24).expect("shifted PRNG channel fits u8");
        coefficients.push(i32::from(b) - i32::from(g));
    }
    coefficients
}

fn generated_coefficients(width: u32, height: u32, seed: u32) -> Vec<i32> {
    let mut coefficients = Vec::with_capacity(width as usize * height as usize);
    let mut state = seed ^ 0x9e37_79b9;
    for idx in 0..width * height {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let value =
            i32::try_from((state >> 16) & 0x01ff).expect("masked coefficient fits i32") - 255;
        coefficients.push(if (idx + seed).is_multiple_of(11) {
            0
        } else {
            value
        });
    }
    coefficients
}

#[test]
fn coefficients_hold_sign_and_38_bit_magnitude() {
    assert_eq!(coefficient(1 << 37, 0).get_i64(), 1_i64 << 37);
    assert_eq!(coefficient(1 << 37, 1).get_i64(), -(1_i64 << 37));
    assert_eq!(coefficient(0, 1).get_i64(), 0);
    assert_eq!(coefficient((1 << 63) - 1, 1).get_i64(), -i64::MAX);
}

#[test]
fn per_block_midpoint_reconstruction_matches_the_reference_bit_for_bit() {
    // Magnitudes cover zero, low bits, every single-bit position, dense
    // patterns, and the 63-bit ceiling; the pass sweep hits every final-pass
    // kind, and nonzero ROI shifts (decode caps bitplanes plus shift at 63)
    // take the reference path.
    let mut magnitudes = vec![0_u64, 1, 2, 3, 5, 0x55, 0xAA, 0xFFFF, (1 << 63) - 1];
    magnitudes.extend((0..63).map(|bit| 1_u64 << bit));
    magnitudes.extend((1..63).map(|bits| (1_u64 << bits) - 1));
    for decoded_bitplanes in [0_u8, 1, 2, 3, 8, 13, 31, 62, 63, 64, 70] {
        for number_of_coding_passes in
            0..=u8::try_from((u32::from(decoded_bitplanes) * 3).min(200)).unwrap()
        {
            for roi_shift in [0_u8, 1, 7, 62, 63] {
                let block = MidpointReconstructor::new(
                    decoded_bitplanes,
                    number_of_coding_passes,
                    roi_shift,
                );
                for &magnitude in &magnitudes {
                    for sign in [0_u8, 1] {
                        let mut coefficient = Coefficient::default();
                        for bit in 0..63 {
                            coefficient.push_bit_at(u32::from(magnitude >> bit & 1 == 1), bit);
                        }
                        coefficient.set_sign(sign);
                        assert_eq!(
                            block.reconstruct(coefficient).to_bits(),
                            reconstruct_irreversible_midpoint(
                                coefficient,
                                decoded_bitplanes,
                                number_of_coding_passes,
                                roi_shift,
                            )
                            .to_bits(),
                            "bitplanes {decoded_bitplanes} passes {number_of_coding_passes} \
                             roi {roi_shift} magnitude {magnitude:#x} sign {sign}"
                        );
                    }
                }
            }
        }
    }
}

/// T.800 H.2: region coefficients are those of magnitude at least `2^s`, so a
/// background coefficient between `2^(s-1)` and `2^s` keeps its value. The
/// irreversible reconstruction holds magnitudes doubled for the half-bin term
/// and must classify them as the reversible path does: with every pass
/// decoded, dropping its midpoint leaves the reversible result.
#[test]
#[expect(
    clippy::cast_precision_loss,
    reason = "every magnitude here is below 2^22, which f32 holds exactly"
)]
fn irreversible_roi_classifies_coefficients_as_the_reversible_path_does() {
    for roi_shift in 1_u8..=16 {
        let decoded_bitplanes = roi_shift + 8;
        let every_pass = 3 * decoded_bitplanes - 2;
        let block = MidpointReconstructor::new(decoded_bitplanes, every_pass, roi_shift);
        let threshold = 1_u64 << roi_shift;
        for magnitude in [
            1,
            threshold >> 1,
            (threshold >> 1) + 1,
            threshold - 1,
            threshold,
            threshold + 1,
            3 * threshold - 1,
            threshold << 5,
        ] {
            for sign in [0_u8, 1] {
                let mut coefficient = Coefficient::default();
                for bit in 0..63 {
                    coefficient.push_bit_at(u32::from(magnitude >> bit & 1 == 1), bit);
                }
                coefficient.set_sign(sign);
                let expected =
                    crate::apply_roi_maxshift_inverse_i64(coefficient.get_i64(), roi_shift);
                let reconstructed = block.reconstruct(coefficient);
                assert_eq!(
                    reconstructed.trunc(),
                    expected as f32,
                    "roi {roi_shift} magnitude {magnitude:#x} sign {sign}: {reconstructed}"
                );
            }
        }
    }
}

#[test]
fn row_dequantization_matches_per_coefficient_reconstruction_bit_for_bit() {
    let steps = [1.0_f32, 0.007_812_5, 3.3, 1.0e-3, 257.5, 0.123_456_7];
    for decoded_bitplanes in 1_u8..=40 {
        let top = (1_u64 << decoded_bitplanes) - 1;
        let mut magnitudes = vec![0, 1, 2, 3, top, top >> 1, top & 0x5555_5555_5555];
        magnitudes.extend((0..decoded_bitplanes).map(|bit| 1_u64 << bit));
        let coefficients = magnitudes
            .iter()
            .flat_map(|&magnitude| {
                [0_u8, 1].map(|sign| {
                    let mut coefficient = Coefficient::default();
                    for bit in 0..63 {
                        coefficient.push_bit_at(u32::from(magnitude >> bit & 1 == 1), bit);
                    }
                    coefficient.set_sign(sign);
                    coefficient
                })
            })
            .collect::<Vec<_>>();
        let max_passes = 1 + 3 * (decoded_bitplanes - 1);
        for number_of_coding_passes in 1..=max_passes.min(96) {
            let block = MidpointReconstructor::new(decoded_bitplanes, number_of_coding_passes, 0);
            for step in steps {
                let mut row = vec![f32::NAN; coefficients.len()];
                block.dequantize_row(&coefficients, &mut row, step);
                for (value, &coefficient) in row.iter().zip(&coefficients) {
                    assert_eq!(
                        value.to_bits(),
                        (block.reconstruct(coefficient) * step).to_bits(),
                        "bitplanes {decoded_bitplanes} passes {number_of_coding_passes} \
                         step {step} coefficient {coefficient:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn irreversible_midpoint_reconstruction_tracks_the_last_decoded_pass() {
    let mut first_plane = Coefficient::default();
    first_plane.push_bit_at(1, 2);

    assert_eq!(
        reconstruct_irreversible_midpoint(first_plane, 3, 1, 0).to_bits(),
        6.0_f32.to_bits()
    );

    first_plane.set_sign(1);
    assert_eq!(
        reconstruct_irreversible_midpoint(first_plane, 3, 1, 0).to_bits(),
        (-6.0_f32).to_bits()
    );

    let zero = Coefficient::default();
    assert_eq!(
        reconstruct_irreversible_midpoint(zero, 3, 1, 0).to_bits(),
        0.0_f32.to_bits()
    );

    let mut newly_significant_in_sigprop = Coefficient::default();
    newly_significant_in_sigprop.push_bit_at(1, 1);
    assert_eq!(
        reconstruct_irreversible_midpoint(newly_significant_in_sigprop, 3, 2, 0).to_bits(),
        3.0_f32.to_bits()
    );

    let mut awaiting_refinement = Coefficient::default();
    awaiting_refinement.push_bit_at(1, 2);
    assert_eq!(
        reconstruct_irreversible_midpoint(awaiting_refinement, 3, 2, 0).to_bits(),
        6.0_f32.to_bits()
    );
    assert_eq!(
        reconstruct_irreversible_midpoint(awaiting_refinement, 3, 3, 0).to_bits(),
        5.0_f32.to_bits()
    );
}

#[test]
#[expect(
    clippy::cast_precision_loss,
    reason = "the reference converts the reconstructed integer as the scalar output does"
)]
fn exact_reversible_rows_match_per_coefficient_reconstruction() {
    for decoded_bitplanes in [1_u8, 2, 8, 17, 31, 32] {
        let top = (1_u64 << decoded_bitplanes) - 1;
        let mut magnitudes = vec![0, 1, 2, 3, top, top >> 1, top & 0x5555_5555];
        magnitudes.extend((0..decoded_bitplanes).map(|bit| 1_u64 << bit));
        let coefficients = magnitudes
            .iter()
            .flat_map(|&magnitude| {
                [0_u8, 1].map(|sign| {
                    let mut coefficient = Coefficient::default();
                    for bit in 0..63 {
                        coefficient.push_bit_at(u32::from(magnitude >> bit & 1 == 1), bit);
                    }
                    coefficient.set_sign(u8::from(magnitude != 0) & sign);
                    coefficient
                })
            })
            .collect::<Vec<_>>();
        let max_passes = 1 + 3 * (decoded_bitplanes - 1);
        let mut exact_blocks = 0;
        for number_of_coding_passes in 0..=max_passes {
            let block = MidpointReconstructor::new(decoded_bitplanes, number_of_coding_passes, 0);
            if !block.reversible_is_exact() {
                continue;
            }
            exact_blocks += 1;
            for step in [1.0_f32, 0.5, 3.0, 0.1] {
                let mut row = vec![f32::NAN; coefficients.len()];
                MidpointReconstructor::scale_exact_reversible_row(&coefficients, &mut row, step);
                for (value, &coefficient) in row.iter().zip(&coefficients) {
                    assert_eq!(
                        value.to_bits(),
                        (block.reconstruct_reversible(coefficient) as f32 * step).to_bits(),
                        "bitplanes {decoded_bitplanes} passes {number_of_coding_passes} \
                         step {step} coefficient {coefficient:#x}"
                    );
                }
            }
        }
        // Blocks through the last plane's refinement, and blocks without
        // passes, add no midpoint; 32 coded planes take the general path.
        assert_eq!(exact_blocks == 0, decoded_bitplanes > 31);
    }
}

#[test]
fn reversible_reconstruction_is_exact_when_complete_and_centered_when_stopped_early() {
    let coefficient = |magnitude: u64, sign: u8| {
        let mut coefficient = Coefficient::default();
        for bit in 0..63 {
            coefficient.push_bit_at(u32::from(magnitude >> bit & 1 == 1), bit);
        }
        coefficient.set_sign(sign);
        coefficient
    };
    // Three bit-planes allow 1 + 3 * 2 = 7 passes.
    let complete = MidpointReconstructor::new(3, 7, 0);
    assert_eq!(complete.reconstruct_reversible(coefficient(5, 0)), 5);
    assert_eq!(complete.reconstruct_reversible(coefficient(5, 1)), -5);

    // Stopped after bit-plane 1's cleanup pass: bit 0 is undecoded, so 0b100
    // is reconstructed at 0b100 + 2^0.
    let missing_bit0 = MidpointReconstructor::new(3, 4, 0);
    assert_eq!(missing_bit0.reconstruct_reversible(coefficient(4, 0)), 5);
    assert_eq!(missing_bit0.reconstruct_reversible(coefficient(4, 1)), -5);
    assert_eq!(missing_bit0.reconstruct_reversible(coefficient(0, 0)), 0);

    // Only the first cleanup pass: bits 1 and 0 are undecoded (offset 2^1).
    let first_plane = MidpointReconstructor::new(3, 1, 0);
    assert_eq!(first_plane.reconstruct_reversible(coefficient(4, 0)), 6);

    // A final significance pass leaves earlier-significant coefficients
    // unrefined at that bit-plane: 0b100 still misses bits 1 and 0, while a
    // coefficient that became significant at bit 1 misses only bit 0.
    let final_sigprop = MidpointReconstructor::new(3, 2, 0);
    assert_eq!(final_sigprop.reconstruct_reversible(coefficient(4, 0)), 6);
    assert_eq!(final_sigprop.reconstruct_reversible(coefficient(2, 0)), 3);

    // ROI maxshift is undone after midpoint reconstruction. With three coded
    // bitplanes and only the first cleanup pass, 4 becomes 6 in the coded
    // domain and then 3 after an ROI shift of one is removed.
    let roi = MidpointReconstructor::new(3, 1, 1);
    assert_eq!(roi.reconstruct_reversible(coefficient(4, 0)), 6);
    assert_eq!(
        crate::apply_roi_maxshift_inverse_i64(roi.reconstruct_reversible(coefficient(4, 0)), 1),
        3
    );
}

#[test]
fn per_block_reversible_reconstruction_matches_the_shared_reference() {
    // The CUDA and Metal classic decoders reconstruct reversible coefficients
    // with `reversible_midpoint_bit`; this grid is the irreversible one above.
    let mut magnitudes = vec![0_u64, 1, 2, 3, 5, 0x55, 0xAA, 0xFFFF, (1 << 63) - 1];
    magnitudes.extend((0..63).map(|bit| 1_u64 << bit));
    magnitudes.extend((1..63).map(|bits| (1_u64 << bits) - 1));
    for decoded_bitplanes in [0_u8, 1, 2, 3, 8, 13, 31, 62, 63, 64, 70] {
        for number_of_coding_passes in
            0..=u8::try_from((u32::from(decoded_bitplanes) * 3).min(200)).unwrap()
        {
            for roi_shift in [0_u8, 1, 7, 62, 63] {
                let block = MidpointReconstructor::new(
                    decoded_bitplanes,
                    number_of_coding_passes,
                    roi_shift,
                );
                for &magnitude in &magnitudes {
                    let offset = reversible_midpoint_bit(
                        magnitude,
                        u32::from(decoded_bitplanes),
                        u32::from(number_of_coding_passes),
                    )
                    .map_or(0, |bit| 1_u64 << bit);
                    let expected = i64::try_from(magnitude | offset).unwrap();
                    for (sign, expected) in [(0_u8, expected), (1, -expected)] {
                        let mut coefficient = Coefficient::default();
                        for bit in 0..63 {
                            coefficient.push_bit_at(u32::from(magnitude >> bit & 1 == 1), bit);
                        }
                        coefficient.set_sign(sign);
                        assert_eq!(
                            block.reconstruct_reversible(coefficient),
                            expected,
                            "bitplanes {decoded_bitplanes} passes {number_of_coding_passes} \
                             roi {roi_shift} magnitude {magnitude:#x} sign {sign}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn classic_tier1_round_trips_38_bit_coefficients() {
    let coefficients = vec![
        0,
        1_i64 << 37,
        -((1_i64 << 37) - 1),
        17,
        -33,
        1_i64 << 36,
        0,
        -((1_i64 << 35) + 3),
        5,
        -7,
        0,
        1_i64 << 34,
        -1,
        9,
        -11,
        (1_i64 << 32) + 123,
    ];
    let style = CodeBlockStyle::default();
    let encoded = bitplane_encode::encode_code_block_segments_with_style(
        &coefficients,
        4,
        4,
        SubBandKind::LL,
        38,
        style,
    );
    let segments = encoded
        .segments
        .iter()
        .map(|segment| J2kCodeBlockSegment {
            data_offset: segment.byte_offset,
            data_length: segment.byte_count,
            start_coding_pass: segment.first_pass,
            end_coding_pass: segment.end_pass,
            use_arithmetic: segment.arithmetic_coded,
        })
        .collect::<Vec<_>>();
    let mut ctx = ClassicBlockWorkspace::default();

    decode_code_block_segments_validated(
        &encoded.bytes,
        &segments,
        4,
        4,
        encoded.zero_bit_planes,
        encoded.pass_count,
        38,
        SubBandKind::LL,
        &style,
        true,
        &mut ctx,
    )
    .expect("decode 38-bit code block");

    let decoded = ctx
        .coefficients_for_test()
        .iter()
        .map(SignMagnitude::get_i64)
        .collect::<Vec<_>>();
    assert_eq!(decoded, coefficients);
}

fn assert_code_block_round_trip(
    style: CodeBlockStyle,
    sub_band_kind: SubBandKind,
    width: u32,
    height: u32,
    seed: u32,
) {
    let total_bitplanes = 10;
    let coefficients = generated_coefficients(width, height, seed);
    let encoded = bitplane_encode::encode_code_block_segments_with_style(
        &coefficients,
        width,
        height,
        sub_band_kind,
        total_bitplanes,
        style,
    );
    let segments = encoded
        .segments
        .iter()
        .map(|segment| J2kCodeBlockSegment {
            data_offset: segment.byte_offset,
            data_length: segment.byte_count,
            start_coding_pass: segment.first_pass,
            end_coding_pass: segment.end_pass,
            use_arithmetic: segment.arithmetic_coded,
        })
        .collect::<Vec<_>>();
    let mut ctx = ClassicBlockWorkspace::default();

    decode_code_block_segments_validated(
        &encoded.bytes,
        &segments,
        width,
        height,
        encoded.zero_bit_planes,
        encoded.pass_count,
        total_bitplanes,
        sub_band_kind,
        &style,
        true,
        &mut ctx,
    )
    .expect("decode code block");

    let decoded = ctx
        .coefficients_for_test()
        .iter()
        .map(as_i32)
        .collect::<Vec<_>>();
    if let Some(index) = decoded
        .iter()
        .zip(coefficients.iter())
        .position(|(actual, expected)| actual != expected)
    {
        panic!(
            "coefficient mismatch at {index}: expected {}, got {}",
            coefficients[index], decoded[index]
        );
    }
}

#[test]
fn classic_bitplane_round_trips_seed_130_cb_block() {
    let coefficients = seed_130_cb_coefficients();
    let style = CodeBlockStyle::default();
    let encoded = bitplane_encode::encode_code_block_segments_with_style(
        &coefficients,
        64,
        64,
        SubBandKind::LL,
        8,
        style,
    );
    let segments = encoded
        .segments
        .iter()
        .map(|segment| J2kCodeBlockSegment {
            data_offset: segment.byte_offset,
            data_length: segment.byte_count,
            start_coding_pass: segment.first_pass,
            end_coding_pass: segment.end_pass,
            use_arithmetic: segment.arithmetic_coded,
        })
        .collect::<Vec<_>>();
    let mut ctx = ClassicBlockWorkspace::default();

    decode_code_block_segments_validated(
        &encoded.bytes,
        &segments,
        64,
        64,
        encoded.zero_bit_planes,
        encoded.pass_count,
        8,
        SubBandKind::LL,
        &style,
        true,
        &mut ctx,
    )
    .expect("decode code block");

    let decoded = ctx
        .coefficients_for_test()
        .iter()
        .map(as_i32)
        .collect::<Vec<_>>();
    let mismatch_count = decoded
        .iter()
        .zip(coefficients.iter())
        .filter(|(actual, expected)| actual != expected)
        .count();
    if let Some(index) = decoded
        .iter()
        .zip(coefficients.iter())
        .position(|(actual, expected)| actual != expected)
    {
        panic!(
            "{mismatch_count} coefficient mismatch(es); first at {index}: expected {}, got {}",
            coefficients[index], decoded[index]
        );
    }
}

/// Mostly small magnitudes with occasional large ones, like wavelet
/// subbands, so every pass and the run-length path occur.
fn random_subband_block(next: &mut impl FnMut() -> u32, len: u32) -> Vec<i32> {
    (0..len)
        .map(|_| {
            let draw = next();
            let magnitude = match draw % 8 {
                0..=3 => 0,
                4 | 5 => (draw >> 8) % 4,
                6 => (draw >> 8) % 64,
                _ => (draw >> 8) % 400,
            };
            let magnitude = i32::try_from(magnitude).expect("bounded magnitude");
            if draw & 1 << 30 != 0 {
                -magnitude
            } else {
                magnitude
            }
        })
        .collect()
}

/// Decode `passes` passes with the codec and with the plain reference.
fn decode_with_codec_and_reference(
    encoded: &bitplane_encode::EncodedPart1Block,
    (width, height): (u32, u32),
    sub_band_kind: SubBandKind,
    passes: u8,
) -> (Vec<i64>, Vec<i64>) {
    let style = CodeBlockStyle::default();
    let segments = encoded
        .segments
        .iter()
        .map(|segment| J2kCodeBlockSegment {
            data_offset: segment.byte_offset,
            data_length: segment.byte_count,
            start_coding_pass: segment.first_pass,
            end_coding_pass: segment.end_pass.min(passes),
            use_arithmetic: segment.arithmetic_coded,
        })
        .collect::<Vec<_>>();
    let mut workspace = ClassicBlockWorkspace::default();
    decode_code_block_segments_validated(
        &encoded.bytes,
        &segments,
        width,
        height,
        encoded.zero_bit_planes,
        passes,
        10,
        sub_band_kind,
        &style,
        true,
        &mut workspace,
    )
    .expect("codec decode");
    let decoded = workspace
        .coefficients_for_test()
        .iter()
        .map(SignMagnitude::get_i64)
        .collect();

    let orientation = match sub_band_kind {
        SubBandKind::LL => Orientation::LL,
        SubBandKind::HL => Orientation::HL,
        SubBandKind::LH => Orientation::LH,
        SubBandKind::HH => Orientation::HH,
    };
    let model = reference::decode(
        width as usize,
        height as usize,
        orientation,
        Style::default(),
        u32::from(10 - encoded.zero_bit_planes),
        u32::from(passes),
        &[(&encoded.bytes, u32::from(encoded.pass_count))],
    );
    let expected = model
        .magnitude
        .iter()
        .zip(model.negative())
        .map(|(&magnitude, &negative)| coefficient(magnitude, u8::from(negative)).get_i64())
        .collect();
    (decoded, expected)
}

#[test]
fn every_truncation_point_decodes_as_in_the_reference() {
    let mut seed = 0x9e37_79b9_u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for (width, height) in [(1_u32, 1_u32), (4, 4), (5, 7), (13, 9), (32, 17), (64, 64)] {
        for sub_band_kind in [SubBandKind::LL, SubBandKind::HL, SubBandKind::HH] {
            let coefficients = random_subband_block(&mut next, width * height);
            let encoded = bitplane_encode::encode_code_block_segments_with_style(
                &coefficients,
                width,
                height,
                sub_band_kind,
                10,
                CodeBlockStyle::default(),
            );
            // Every truncation point, so the state after a partial bit-plane
            // is compared too.
            for passes in 1..=encoded.pass_count {
                let (decoded, expected) = decode_with_codec_and_reference(
                    &encoded,
                    (width, height),
                    sub_band_kind,
                    passes,
                );
                assert_eq!(
                    decoded, expected,
                    "{width}x{height} {passes}/{} passes",
                    encoded.pass_count
                );
                if passes == encoded.pass_count {
                    let expected = coefficients.iter().map(|&value| i64::from(value));
                    assert!(decoded.iter().copied().eq(expected));
                }
            }
        }
    }
}

#[test]
fn classic_selective_bypass_round_trips_padded_rgb8_cb_block() {
    let pixels = (0..7 * 5 * 3)
        .map(|index| u8::try_from((index * 41) & 0xff).expect("masked pixel fits u8"))
        .collect::<Vec<_>>();
    let mut coefficients = vec![0i32; 8 * 8];
    for y in 0..5usize {
        for x in 0..7usize {
            let src = (y * 7 + x) * 3;
            coefficients[y * 8 + x] = i32::from(pixels[src + 2]) - i32::from(pixels[src + 1]);
        }
    }
    let style = CodeBlockStyle::BYPASS;
    let encoded = bitplane_encode::encode_code_block_segments_with_style(
        &coefficients,
        8,
        8,
        SubBandKind::LL,
        9,
        style,
    );
    let segments = encoded
        .segments
        .iter()
        .map(|segment| J2kCodeBlockSegment {
            data_offset: segment.byte_offset,
            data_length: segment.byte_count,
            start_coding_pass: segment.first_pass,
            end_coding_pass: segment.end_pass,
            use_arithmetic: segment.arithmetic_coded,
        })
        .collect::<Vec<_>>();
    let mut ctx = ClassicBlockWorkspace::default();

    decode_code_block_segments_validated(
        &encoded.bytes,
        &segments,
        8,
        8,
        encoded.zero_bit_planes,
        encoded.pass_count,
        9,
        SubBandKind::LL,
        &style,
        true,
        &mut ctx,
    )
    .expect("decode selective-bypass Cb code block");

    let decoded = ctx
        .coefficients_for_test()
        .iter()
        .map(as_i32)
        .collect::<Vec<_>>();
    assert_eq!(decoded, coefficients);
}

#[test]
fn classic_bitplane_round_trips_subband_and_style_matrix() {
    let styles = [
        CodeBlockStyle::default(),
        CodeBlockStyle::BYPASS,
        CodeBlockStyle::TERMINATE_EACH_PASS | CodeBlockStyle::RESET,
        CodeBlockStyle::SEGMENTATION_SYMBOLS,
        CodeBlockStyle::VERTICALLY_CAUSAL,
    ];
    let subbands = [
        SubBandKind::LL,
        SubBandKind::LH,
        SubBandKind::HL,
        SubBandKind::HH,
    ];

    for (style_idx, style) in styles.into_iter().enumerate() {
        for (subband_idx, sub_band_kind) in subbands.into_iter().enumerate() {
            assert_code_block_round_trip(
                style,
                sub_band_kind,
                32,
                19,
                0x4a32_1000
                    + u32::try_from(style_idx).expect("style index fits u32") * 17
                    + u32::try_from(subband_idx).expect("subband index fits u32"),
            );
        }
    }
}
