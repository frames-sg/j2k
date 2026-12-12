// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exactness of the AVX2 reduced IDCTs against the scalar transforms in
//! `idct::downscale`: the dispatch on every block, the 16-bit kernels on the
//! blocks their range check accepts, and the check itself against the scalar
//! first pass.

use j2k_codec_math::jpeg::idct::{descale, islow_1d_2, islow_1d_4};

use super::{
    idct_2x2_i16, idct_4x4_i16, idct_islow_2x2, idct_islow_4x4, PASS1_SHIFT_2, PASS1_SHIFT_4,
};
use crate::idct::downscale::{
    idct_islow_2x2 as scalar_2x2, idct_islow_4x4 as scalar_4x4, idct_islow_4x4_dc_only,
};
use crate::simd::x86::{exact_avx2_kernel, ExactAvx2};

exact_avx2_kernel! {
    fn run_4x4_i16(avx2: ExactAvx2, input: &[i16; 64], output: &mut [u8; 16]) -> bool {
        idct_4x4_i16(input, output)
    }
}

exact_avx2_kernel! {
    fn run_2x2_i16(avx2: ExactAvx2, input: &[i16; 64], output: &mut [u8; 4]) -> bool {
        idct_2x2_i16(input, output)
    }
}

fn column(input: &[i16; 64], col: usize) -> [i32; 8] {
    core::array::from_fn(|row| i32::from(input[row * 8 + col]))
}

fn fits_i16(value: i32) -> bool {
    i16::try_from(value).is_ok()
}

/// Whether the 4-point first pass of every column stays in the `i16` range,
/// the condition the 4x4 kernel checks.
fn first_pass_4_fits(input: &[i16; 64]) -> bool {
    (0..8).all(|col| {
        islow_1d_4(column(input, col))
            .into_iter()
            .all(|value| fits_i16(descale(value, PASS1_SHIFT_4)))
    })
}

/// Whether the 2-point first pass of every column stays in the `i16` range,
/// the condition the 2x2 kernel checks.
fn first_pass_2_fits(input: &[i16; 64]) -> bool {
    (0..8).all(|col| {
        islow_1d_2(column(input, col))
            .into_iter()
            .all(|value| fits_i16(descale(value, PASS1_SHIFT_2)))
    })
}

/// The dispatch always equals scalar; each 16-bit kernel accepts exactly the
/// blocks whose first pass fits in `i16`, equals scalar on them, and leaves
/// its output alone otherwise.
fn assert_exact(avx2: ExactAvx2, input: &[i16; 64]) {
    let mut expected4 = [0u8; 16];
    scalar_4x4(input, &mut expected4);
    let mut actual4 = [0u8; 16];
    idct_islow_4x4(avx2, input, &mut actual4);
    assert_eq!(actual4, expected4, "4x4 dispatch on {input:?}");
    let mut kernel4 = [0xa5u8; 16];
    let accepted = run_4x4_i16(avx2, input, &mut kernel4);
    assert_eq!(
        accepted,
        first_pass_4_fits(input),
        "4x4 range check on {input:?}"
    );
    let untouched = [0xa5u8; 16];
    assert_eq!(
        kernel4,
        if accepted { expected4 } else { untouched },
        "4x4 16-bit kernel on {input:?}"
    );

    let mut expected2 = [0u8; 4];
    scalar_2x2(input, &mut expected2);
    let mut actual2 = [0u8; 4];
    idct_islow_2x2(avx2, input, &mut actual2);
    assert_eq!(actual2, expected2, "2x2 dispatch on {input:?}");
    let mut kernel2 = [0xa5u8; 4];
    let accepted = run_2x2_i16(avx2, input, &mut kernel2);
    assert_eq!(
        accepted,
        first_pass_2_fits(input),
        "2x2 range check on {input:?}"
    );
    assert_eq!(
        kernel2,
        if accepted { expected2 } else { [0xa5u8; 4] },
        "2x2 16-bit kernel on {input:?}"
    );
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// A value in `-magnitude..=magnitude`.
fn random_coefficient(state: &mut u64, magnitude: i32) -> i16 {
    let span = u64::try_from(2 * magnitude + 1).expect("positive span");
    let offset = i32::try_from(next_random(state) % span).expect("span fits i32");
    i16::try_from(offset - magnitude).expect("coefficient magnitude fits i16")
}

#[test]
fn reduced_kernels_match_scalar_on_zero_and_dc_blocks() {
    let Some(avx2) = ExactAvx2::detect() else {
        return;
    };
    assert_exact(avx2, &[0; 64]);
    for dc in (i16::MIN..=i16::MAX).step_by(7) {
        let mut input = [0i16; 64];
        input[0] = dc;
        assert_exact(avx2, &input);
    }
}

#[test]
fn reduced_kernels_agree_with_the_dc_only_shortcut() {
    let Some(avx2) = ExactAvx2::detect() else {
        return;
    };
    for dc in [-1_024, -300, -37, -5, -4, 0, 3, 4, 12, 37, 300, 1_023] {
        let mut input = [0i16; 64];
        input[0] = dc;
        let mut expected = [0u8; 16];
        idct_islow_4x4_dc_only(dc, &mut expected);
        let mut actual = [0u8; 16];
        idct_islow_4x4(avx2, &input, &mut actual);
        assert_eq!(actual, expected, "dc {dc}");
    }
}

#[test]
fn reduced_kernels_match_scalar_on_every_single_coefficient_block() {
    let Some(avx2) = ExactAvx2::detect() else {
        return;
    };
    let values = [
        1, -1, 2, -2, 7, -7, 128, -128, 1_023, -1_024, 2_047, -2_048, 4_095, -4_096, 8_190, -8_190,
        8_191, -8_191, 8_192, -8_192, 8_193, -8_193, 16_383, -16_384, 32_767, -32_768,
    ];
    for position in 0..64 {
        for value in values {
            let mut block = [0i16; 64];
            block[position] = value;
            assert_exact(avx2, &block);
        }
    }
}

#[test]
fn range_check_boundary_is_the_i16_range_of_the_first_pass() {
    let Some(avx2) = ExactAvx2::detect() else {
        return;
    };
    // A DC-only column leaves the first pass as `dc * 4`.
    for (dc, fits) in [
        (8_191i16, true),
        (8_192, false),
        (-8_192, true),
        (-8_193, false),
    ] {
        for col in 0..8 {
            let mut input = [0i16; 64];
            input[col] = dc;
            let (mut out4, mut out2) = ([0u8; 16], [0u8; 4]);
            assert_eq!(run_4x4_i16(avx2, &input, &mut out4), fits, "4x4 dc {dc}");
            assert_eq!(run_2x2_i16(avx2, &input, &mut out2), fits, "2x2 dc {dc}");
            assert_exact(avx2, &input);
        }
    }
}

#[test]
fn reduced_kernels_match_scalar_on_random_blocks_of_every_magnitude() {
    let Some(avx2) = ExactAvx2::detect() else {
        return;
    };
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut accepted = 0usize;
    for magnitude in [1, 8, 64, 512, 1_024, 2_048, 4_096, 8_192, 16_384, 32_767] {
        for _ in 0..4_000 {
            let input: [i16; 64] =
                core::array::from_fn(|_| random_coefficient(&mut state, magnitude));
            accepted += usize::from(first_pass_4_fits(&input));
            assert_exact(avx2, &input);
        }
    }
    // The 16-bit kernels, not only the scalar route, were exercised.
    assert!(accepted > 10_000);
}

#[test]
fn reduced_kernels_match_scalar_on_sparse_random_blocks() {
    let Some(avx2) = ExactAvx2::detect() else {
        return;
    };
    let mut state = 0x0123_4567_89ab_cdefu64;
    for magnitude in [16, 1_024, 6_000, 12_000, 32_767] {
        for _ in 0..4_000 {
            let mut input = [0i16; 64];
            // A DC and a few AC coefficients, like most decoded blocks.
            input[0] = random_coefficient(&mut state, magnitude);
            let count = next_random(&mut state) % 6;
            for _ in 0..count {
                let position =
                    usize::try_from(next_random(&mut state) % 64).expect("block index fits usize");
                input[position] = random_coefficient(&mut state, magnitude);
            }
            assert_exact(avx2, &input);
        }
    }
}

#[test]
fn reduced_kernels_match_scalar_on_extreme_columns_and_rows() {
    let Some(avx2) = ExactAvx2::detect() else {
        return;
    };
    // Columns and rows of same-signed and alternating extremes drive the
    // 32-bit sums of both passes to their wrapping range.
    for value in [i16::MAX, i16::MIN, 8_191, -8_192, 5_000, -5_000] {
        for line in 0..8 {
            for alternate in [false, true] {
                let mut by_column = [0i16; 64];
                let mut by_row = [0i16; 64];
                for step in 0..8 {
                    let signed = if alternate && step % 2 == 1 {
                        value.saturating_neg()
                    } else {
                        value
                    };
                    by_column[step * 8 + line] = signed;
                    by_row[line * 8 + step] = signed;
                }
                assert_exact(avx2, &by_column);
                assert_exact(avx2, &by_row);
            }
        }
        assert_exact(avx2, &[value; 64]);
    }
}
