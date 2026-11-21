// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exactness of the NEON IDCT against `scalar::idct_islow`: hand-picked and
//! random blocks for the dispatch and each entry point, the 16-bit kernel's
//! range bound and its tightness, the 32-bit fallback, and the 12-bit
//! transform. Proptest coverage lives in `tests/idct_parity.rs`.

use super::*;
use crate::idct::scalar::idct_islow as idct_scalar;

fn run_both(input: &[i16; 64]) -> ([u8; 64], [u8; 64]) {
    let mut scalar_out = [0u8; 64];
    idct_scalar(input, &mut scalar_out);
    let mut neon_out = [0u8; 64];
    let neon = fearless_simd::Level::new()
        .as_neon()
        .expect("AArch64 test host must provide NEON");
    idct_islow(neon, input, &mut neon_out);
    (scalar_out, neon_out)
}

#[test]
fn neon_matches_scalar_on_all_zero_input() {
    let (s, n) = run_both(&[0; 64]);
    assert_eq!(s, n);
}

#[test]
fn neon_matches_scalar_on_dc_only_input() {
    let mut input = [0i16; 64];
    input[0] = 8 * 8;
    let (s, n) = run_both(&input);
    assert_eq!(s, n);
}

#[test]
fn neon_matches_scalar_on_saturation_block() {
    let mut input = [0i16; 64];
    input[0] = i16::MAX;
    let (s, n) = run_both(&input);
    assert_eq!(s, n);
}

#[test]
fn neon_matches_scalar_on_saturation_block_negative() {
    let mut input = [0i16; 64];
    input[0] = i16::MIN;
    let (s, n) = run_both(&input);
    assert_eq!(s, n);
}

#[test]
fn neon_matches_scalar_on_horizontal_basis() {
    let mut input = [0i16; 64];
    input[1] = 400;
    let (s, n) = run_both(&input);
    assert_eq!(s, n);
}

#[test]
fn neon_matches_scalar_on_mixed_coefficients() {
    let mut input = [0i16; 64];
    input[0] = 64;
    input[1] = 24;
    input[2] = -12;
    input[8] = 18;
    input[9] = -7;
    input[16] = 5;
    let (s, n) = run_both(&input);
    assert_eq!(s, n);

    let mut state = 0x91e1_0da5;
    for case in 0..2_000 {
        let mut input = [0i16; 64];
        for row in 0..8 {
            input[row * 8] = random_i16(&mut state);
        }
        let (expected, actual) = run_both(&input);
        assert_eq!(actual, expected, "zero-column case {case}");
    }
}

#[test]
fn neon_bottom_half_zero_specialization_matches_scalar() {
    let mut input = [0i16; 64];
    input[0] = 64;
    input[1] = 24;
    input[2] = -12;
    input[8] = 18;
    input[9] = -7;
    input[16] = 5;
    let mut scalar_out = [0u8; 64];
    idct_scalar(&input, &mut scalar_out);
    let mut neon_out = [0u8; 64];
    let neon = fearless_simd::Level::new()
        .as_neon()
        .expect("AArch64 test host must provide NEON");
    idct_islow_bottom_half_zero(neon, &input, &mut neon_out);
    assert_eq!(scalar_out, neon_out);

    let mut state = 0x7858_3f21;
    for case in 0..2_000 {
        let mut input = [0i16; 64];
        for row in 0..4 {
            input[row * 8] = random_i16(&mut state);
        }
        idct_scalar(&input, &mut scalar_out);
        idct_islow_bottom_half_zero(neon, &input, &mut neon_out);
        assert_eq!(neon_out, scalar_out, "zero-column case {case}");
    }
}

#[test]
fn neon_right_half_zero_specialization_matches_scalar_on_random_blocks() {
    let neon = neon_token();
    let mut state = 0xa341_316c;
    for case in 0..2_000 {
        let mut input = [0i16; 64];
        for row in 0..8 {
            for col in 0..4 {
                input[row * 8 + col] = random_i16(&mut state);
            }
        }
        let mut expected = [0u8; 64];
        idct_scalar(&input, &mut expected);
        let mut actual = [0u8; 64];
        idct_islow_right_half_zero(neon, &input, &mut actual);
        assert_eq!(actual, expected, "case {case}");
    }
    for (case, (c0, c8)) in [
        (i16::MAX, i16::MAX),
        (i16::MIN, i16::MIN),
        (i16::MAX, i16::MIN),
        (i16::MIN, i16::MAX),
    ]
    .into_iter()
    .enumerate()
    {
        let mut input = [0i16; 64];
        input[0] = c0;
        input[8] = c8;
        let mut expected = [0u8; 64];
        idct_scalar(&input, &mut expected);
        let mut actual = [0u8; 64];
        idct_islow_right_half_zero(neon, &input, &mut actual);
        assert_eq!(actual, expected, "zero-column extreme case {case}");
    }
    for case in 0..2_000 {
        let mut input = [0i16; 64];
        for row in 0..8 {
            input[row * 8] = random_i16(&mut state);
        }
        let mut expected = [0u8; 64];
        idct_scalar(&input, &mut expected);
        let mut actual = [0u8; 64];
        idct_islow_right_half_zero(neon, &input, &mut actual);
        assert_eq!(actual, expected, "zero-column case {case}");
    }
}

#[test]
fn neon_top_left_quadrant_specialization_matches_scalar_on_random_blocks() {
    let neon = neon_token();
    let mut state = 0xc801_3ea4;
    for case in 0..2_000 {
        let mut input = [0i16; 64];
        for row in 0..4 {
            for col in 0..4 {
                input[row * 8 + col] = random_i16(&mut state);
            }
        }
        let mut expected = [0u8; 64];
        idct_scalar(&input, &mut expected);
        let mut actual = [0u8; 64];
        idct_islow_top_left_quadrant(neon, &input, &mut actual);
        assert_eq!(actual, expected, "case {case}");
    }
    for axis in 0..2 {
        for case in 0..2_000 {
            let mut input = [0i16; 64];
            for index in 0..4 {
                let offset = if axis == 0 { index * 8 } else { index };
                input[offset] = random_i16(&mut state);
            }
            let mut expected = [0u8; 64];
            idct_scalar(&input, &mut expected);
            let mut actual = [0u8; 64];
            idct_islow_top_left_quadrant(neon, &input, &mut actual);
            assert_eq!(actual, expected, "zero-axis {axis} case {case}");
        }
    }
}

fn neon_token() -> fearless_simd::Neon {
    fearless_simd::Level::new()
        .as_neon()
        .expect("AArch64 test host must provide NEON")
}

fn assert_12bit_matches_scalar(input: &[i16; 64], label: &str) {
    let mut expected = [0u16; 64];
    crate::idct::scalar::idct_islow_12bit(input, &mut expected);
    let mut actual = [0xffffu16; 64];
    assert!(
        idct_islow_12bit(neon_token(), input, &mut actual),
        "{label}: guard declined a block within the 32-bit bound"
    );
    assert_eq!(actual, expected, "{label}");
}

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn random_i16(state: &mut u32) -> i16 {
    let [low, high, _, _] = xorshift(state).to_le_bytes();
    i16::from_le_bytes([low, high])
}

fn abs_sum(input: &[i16; 64]) -> i32 {
    input.iter().map(|&c| i32::from(c).abs()).sum()
}

#[test]
fn neon_12bit_matches_scalar_on_random_blocks() {
    let mut state = 0x1234_5678;
    for case in 0..4_000 {
        let mut input = [0i16; 64];
        let magnitude = [64, 512, 4_096, 32_767][case % 4];
        let density = [2, 8, 64][case % 3];
        for coefficient in input.iter_mut().take(density) {
            let raw = xorshift(&mut state) % (2 * magnitude + 1);
            *coefficient =
                i16::try_from(i64::from(raw) - i64::from(magnitude)).expect("coefficient range");
        }
        if abs_sum(&input) > IDCT12_I32_SAFE_ABS_SUM {
            continue;
        }
        assert_12bit_matches_scalar(&input, &format!("case {case}"));
    }
}

#[test]
fn neon_12bit_matches_scalar_on_extreme_blocks_under_the_guard() {
    // Whole guard budget on one coefficient: the largest single gains.
    for index in 0..64 {
        for value in [i16::MAX, i16::MIN] {
            let mut input = [0i16; 64];
            input[index] = value;
            assert_12bit_matches_scalar(&input, &format!("index {index} = {value}"));
        }
    }
    // The budget spread across every coefficient with varied signs.
    let mut state = 0x9e37_79b9;
    for case in 0..2_000 {
        let each = i16::try_from(IDCT12_I32_SAFE_ABS_SUM / 64).expect("share fits i16");
        let mut input = [0i16; 64];
        for coefficient in &mut input {
            *coefficient = if xorshift(&mut state) & 1 == 0 {
                each
            } else {
                -each
            };
        }
        assert_12bit_matches_scalar(&input, &format!("spread case {case}"));
    }
}

#[test]
fn neon_12bit_declines_blocks_that_could_overflow_32_bits() {
    let mut input = [0i16; 64];
    input[0] = i16::MAX;
    input[9] = 5_000;
    let mut output = [7u16; 64];
    assert!(!idct_islow_12bit(neon_token(), &input, &mut output));
    assert_eq!(
        output, [7u16; 64],
        "a declined block leaves the output untouched"
    );
}

#[test]
fn bottom_half_zero_detects_zero_and_nonzero_tails() {
    let neon = fearless_simd::Level::new()
        .as_neon()
        .expect("AArch64 test host must provide NEON");
    let mut block = [0i16; 64];
    block[0] = 7;
    assert!(bottom_half_is_zero(neon, &block));

    block[32] = 1;
    assert!(!bottom_half_is_zero(neon, &block));

    block[32] = 0;
    block[63] = -1;
    assert!(!bottom_half_is_zero(neon, &block));
}

// Exactness of the 16-bit kernel and its dispatch against the scalar
// transform: the dispatch and every sparse shape everywhere, the 16-bit
// kernel inside its range bound, the bound's tightness, the 32-bit kernel
// outside it, and randomized blocks over extreme coefficient ranges.

fearless_simd::kernel! {
    fn fits_i16(neon: Neon, input: &[i16; 64]) -> bool {
        first_pass_fits_i16::<8>(&load_rows::<8>(input))
    }
}

fearless_simd::kernel! {
    fn run_i16_unchecked(neon: Neon, input: &[i16; 64], output: &mut [u8; 64]) {
        idct_islow_i16::<8, 8>(&load_rows::<8>(input), output);
    }
}

fearless_simd::kernel! {
    fn run_i32(neon: Neon, input: &[i16; 64], output: &mut [u8; 64]) {
        idct_islow_i32(input, output);
    }
}

fn scalar(input: &[i16; 64]) -> [u8; 64] {
    let mut out = [0u8; 64];
    idct_scalar(input, &mut out);
    out
}

fn with_kernel(kernel: Kernel, input: &[i16; 64]) -> [u8; 64] {
    let mut out = [0u8; 64];
    kernel(neon_token(), input, &mut out);
    out
}

/// Largest per-column `sum(|x|)`, the quantity the range check bounds.
fn max_column_abs_sum(input: &[i16; 64]) -> i32 {
    (0..8)
        .map(|col| {
            (0..8)
                .map(|row| i32::from(input[row * 8 + col]).abs())
                .sum::<i32>()
        })
        .max()
        .expect("eight columns")
}

fn admits(rows: usize, cols: usize, input: &[i16; 64]) -> bool {
    input
        .iter()
        .enumerate()
        .all(|(index, &value)| value == 0 || (index / 8 < rows && index % 8 < cols))
}

/// The dispatch, the 32-bit kernel, and every shape kernel that admits the
/// block always equal scalar; the check accepts exactly the blocks within
/// the bound, and on those the 16-bit kernel equals scalar too.
fn assert_exact(input: &[i16; 64]) {
    let expected = scalar(input);
    assert_eq!(
        with_kernel(idct_islow, input),
        expected,
        "dispatch on {input:?}"
    );
    for (label, rows, cols, kernel) in SHAPES {
        if admits(rows, cols, input) {
            assert_eq!(
                with_kernel(kernel, input),
                expected,
                "{label} kernel on {input:?}"
            );
        }
    }
    assert_eq!(
        with_kernel(run_i32, input),
        expected,
        "32-bit kernel on {input:?}"
    );
    let within = max_column_abs_sum(input) <= crate::idct::MAX_COLUMN_ABS_SUM;
    assert_eq!(
        fits_i16(neon_token(), input),
        within,
        "range check on {input:?}"
    );
    if within {
        assert_eq!(
            with_kernel(run_i16_unchecked, input),
            expected,
            "16-bit kernel on {input:?}"
        );
    }
}

fn set_column(block: &mut [i16; 64], col: usize, values: [i16; 8]) {
    for (row, value) in values.into_iter().enumerate() {
        block[row * 8 + col] = value;
    }
}

/// `magnitude` carrying the sign of `gain`.
fn signed_like(gain: i32, magnitude: i16) -> i16 {
    if gain < 0 {
        -magnitude
    } else {
        magnitude
    }
}

#[test]
fn every_single_coefficient_block_matches_scalar() {
    let mut values = vec![
        5_904,
        -5_904,
        5_905,
        -5_905,
        5_906,
        -5_906,
        i16::MAX,
        i16::MIN,
        1,
        -1,
    ];
    // A sweep of the whole i16 range at every position.
    values.extend(
        (i32::from(i16::MIN)..=i32::from(i16::MAX))
            .step_by(257)
            .map(|v| i16::try_from(v).expect("in range")),
    );
    for position in 0..64 {
        for &value in &values {
            let mut block = [0i16; 64];
            block[position] = value;
            assert_exact(&block);
        }
    }
}

#[test]
fn worst_case_columns_at_the_bound_match_scalar() {
    let bound = MAX_COLUMN_ABS_SUM_I16;
    // 7 * 738 + 739 = 5,905: the bound spread over a whole column.
    let spread = [738, 738, 738, 738, 738, 738, 738, 739];
    assert_eq!(
        spread.iter().map(|&v| i32::from(v)).sum::<i32>(),
        crate::idct::MAX_COLUMN_ABS_SUM
    );
    for (output, gains) in ISLOW_GAINS.iter().enumerate() {
        let strongest = (0..8)
            .max_by_key(|&k| gains[k].abs())
            .expect("eight inputs");
        for col in 0..8 {
            for value in [bound, -bound] {
                let mut block = [0i16; 64];
                block[strongest * 8 + col] = value;
                assert_exact(&block);
            }
            for flip in [1, -1] {
                let mut block = [0i16; 64];
                let column = core::array::from_fn(|k| flip * signed_like(gains[k], spread[k]));
                set_column(&mut block, col, column);
                assert!(fits_i16(neon_token(), &block), "output {output} col {col}");
                assert_exact(&block);
            }
        }
    }
}

#[test]
fn every_column_at_the_bound_with_each_output_sign_pattern_matches_scalar() {
    // All eight columns at the bound at once, each with a different output's
    // sign pattern: the first pass runs near its i16 limit in every lane and
    // the second pass sees the widest rows the bound allows.
    let spread = [738, 738, 738, 738, 738, 738, 738, 739];
    for rotation in 0..8 {
        for flip in [1, -1] {
            let mut block = [0i16; 64];
            for col in 0..8 {
                let gains = &ISLOW_GAINS[(col + rotation) % 8];
                let column = core::array::from_fn(|k| flip * signed_like(gains[k], spread[k]));
                set_column(&mut block, col, column);
            }
            assert!(fits_i16(neon_token(), &block));
            assert_exact(&block);
        }
    }
}

#[test]
fn dense_bottom_half_blocks_at_and_past_the_bound_match_scalar() {
    for magnitude in [1_476, 1_477] {
        for gains in &ISLOW_GAINS {
            let block: [i16; 64] = core::array::from_fn(|index| {
                let row = index / 8;
                if row < 4 {
                    signed_like(gains[row], magnitude)
                } else {
                    0
                }
            });
            assert_eq!(fits_i16(neon_token(), &block), magnitude == 1_476);
            assert_exact(&block);
        }
    }
}

#[test]
fn bound_is_tight_one_past_it_the_unchecked_16_bit_kernel_diverges() {
    let past = MAX_COLUMN_ABS_SUM_I16 + 1;
    for col in 0..8 {
        // Input row 1 has the largest gain (11,363) into output row 0: its
        // first-pass value is (11,363 * 5,906 + 1,024) >> 11 = 32,769.
        let mut block = [0i16; 64];
        block[8 + col] = past;
        assert!(!fits_i16(neon_token(), &block), "col {col}");
        assert_exact(&block);
        assert_ne!(
            with_kernel(run_i16_unchecked, &block),
            scalar(&block),
            "col {col}: the 16-bit kernel would be wrong past the bound"
        );
    }
}

#[test]
fn column_sums_saturate_instead_of_wrapping() {
    for rows in [2, 4, 8] {
        let mut block = [0i16; 64];
        for row in 0..rows {
            block[row * 8 + 3] = i16::MIN;
        }
        assert!(!fits_i16(neon_token(), &block), "{rows} rows");
        assert_exact(&block);
    }
    let mut block = [0i16; 64];
    block[5] = i16::MIN;
    block[13] = i16::MIN;
    block[21] = 1;
    assert!(!fits_i16(neon_token(), &block));
    assert_exact(&block);
}

#[test]
fn rows_reduced_to_dc_match_the_scalar_shortcut() {
    // One nonzero column makes every first-pass row DC-only. From 2^18 up
    // the scalar's `(p0 + 16) >> 5` differs from the wrapped full transform.
    for col in 0..8 {
        for magnitude in [1, 100, 738, 1_024, 4_096, 16_384, i16::MAX] {
            for gains in &ISLOW_GAINS {
                let mut block = [0i16; 64];
                set_column(
                    &mut block,
                    col,
                    core::array::from_fn(|k| signed_like(gains[k], magnitude)),
                );
                assert_exact(&block);
            }
            let mut block = [0i16; 64];
            set_column(&mut block, col, [magnitude; 8]);
            assert_exact(&block);
        }
        let mut block = [0i16; 64];
        set_column(&mut block, col, [i16::MIN; 8]);
        assert_exact(&block);
    }
}

#[test]
fn extreme_dense_blocks_match_scalar() {
    for block in [
        [i16::MAX; 64],
        [i16::MIN; 64],
        [1; 64],
        [-1; 64],
        [738; 64],
        [-738; 64],
    ] {
        assert_exact(&block);
    }
    let alternating: [i16; 64] =
        core::array::from_fn(|index| if index % 2 == 0 { i16::MAX } else { i16::MIN });
    assert_exact(&alternating);
    let checkerboard: [i16; 64] = core::array::from_fn(|index| {
        if (index / 8 + index % 8) % 2 == 0 {
            738
        } else {
            -738
        }
    });
    assert_exact(&checkerboard);
}

#[test]
fn every_support_of_the_top_left_quadrant_matches_scalar() {
    for mask in 0u16..=u16::MAX {
        let block: [i16; 64] = core::array::from_fn(|index| {
            let (row, col) = (index / 8, index % 8);
            let bit = row * 4 + col;
            if row < 4 && col < 4 && mask & (1 << bit) != 0 {
                // Deterministic values in [-1476, 1476]: four rows stay
                // within the column bound.
                let mixed = u32::from(mask)
                    .wrapping_mul(2_654_435_761)
                    .rotate_left(u32::try_from(bit).expect("small"));
                i16::try_from(mixed % 2_953).expect("small") - 1_476
            } else {
                0
            }
        });
        assert_exact(&block);
    }
}

/// A random value from one of several ranges: the full `i16` range, near
/// the per-coefficient share of the bound, or typical dequantized sizes.
fn random_coefficient(state: &mut u32, rows: usize) -> i16 {
    let raw = xorshift(state);
    let share =
        u32::from(MAX_COLUMN_ABS_SUM_I16.unsigned_abs()) / u32::try_from(rows).expect("small");
    let magnitude = match raw % 5 {
        0 => return random_i16(state),
        1 => xorshift(state) % (share + 1),
        2 => share.saturating_sub(xorshift(state) % 4) + xorshift(state) % 3,
        3 => xorshift(state) % 1_025,
        _ => xorshift(state) % 64,
    };
    let value = i16::try_from(magnitude).expect("below the column bound");
    if raw & 0x100 == 0 {
        value
    } else {
        -value
    }
}

#[test]
fn randomized_blocks_of_every_shape_over_extreme_ranges_match_scalar() {
    let mut state = 0x2545_f491;
    for case in 0..20_000 {
        let (rows, cols) = [(8, 8), (4, 8), (8, 4), (4, 4), (2, 2)][case % 5];
        // Dense blocks, and sparse ones with a random number of nonzero
        // coefficients.
        let density = if case % 3 == 0 {
            64
        } else {
            xorshift(&mut state) % 64
        };
        let mut block = [0i16; 64];
        for row in 0..rows {
            for col in 0..cols {
                if xorshift(&mut state) % 64 < density {
                    block[row * 8 + col] = random_coefficient(&mut state, rows);
                }
            }
        }
        assert_exact(&block);
    }
}
