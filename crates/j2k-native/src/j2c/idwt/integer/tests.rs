// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec;
use alloc::vec::Vec;

use super::super::banded::{
    horizontal_scratch_elements, synthesize_band_row, Arithmetic, RowGeometry,
};
use super::super::levels::{filter_row as filter_row_f32, filter_window_i64};
use super::*;
use crate::j2c::codestream::Transformation;

/// Deterministic integers within `limit` in magnitude.
fn noise(count: usize, seed: u32, limit: u32) -> Vec<i32> {
    let mut state = seed | 1;
    let span = 2 * i64::from(limit) + 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            i32::try_from(i64::from(state) % span - i64::from(limit)).expect("within limit")
        })
        .collect()
}

#[expect(
    clippy::cast_precision_loss,
    reason = "the test values stay within 2^24"
)]
fn values(integers: &[i32]) -> Vec<f32> {
    integers.iter().map(|&value| value as f32).collect()
}

fn slots(integers: &[i32]) -> Vec<f32> {
    integers.iter().map(|&value| slot(value)).collect()
}

fn integers(slots: &[f32]) -> Vec<i32> {
    slots.iter().map(|&slot| bits(slot)).collect()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the f32 reference lifts integers within 2^24"
)]
fn whole(values: &[f32]) -> Vec<i32> {
    values.iter().map(|&value| value as i32).collect()
}

/// The `f32` synthesis of one row from its band rows: the reference.
fn float_row(x0: usize, low: &[f32], high: &[f32]) -> Vec<f32> {
    let width = low.len() + high.len();
    let (first, second) = if x0.is_multiple_of(2) {
        (low, high)
    } else {
        (high, low)
    };
    let mut row = vec![0.0; width];
    if width < 2 * crate::math::SIMD_WIDTH {
        // Narrow rows lift interleaved (see `banded::synthesize_row`).
        for (index, &sample) in first.iter().enumerate() {
            row[2 * index] = sample;
        }
        for (index, &sample) in second.iter().enumerate() {
            row[2 * index + 1] = sample;
        }
        let first = u32::try_from(x0).expect("small coordinate");
        filter_row_f32(&mut row, first, Transformation::Reversible53, 0.0);
        return row;
    }
    let mut scratch = vec![0.0; horizontal_scratch_elements(width).expect("scratch")];
    synthesize_band_row(
        RowGeometry {
            width,
            x0,
            transform: Transformation::Reversible53,
            high_pass: 0.0,
            arithmetic: Arithmetic::Float,
        },
        first,
        second,
        &mut row,
        &mut scratch,
        1.0,
    );
    row
}

/// Rows of every width up to 90 at every column parity, from band rows of
/// coefficients and from a low band of bits, synthesize in `i32` lanes at
/// every SIMD level to the integers the `f32` synthesis gives. A row of one
/// sample at an odd column, which `f32` halves into a fraction, doesn't
/// lift in lanes.
#[test]
fn integer_rows_synthesize_as_the_f32_rows_do() {
    for x0 in 0..4_u32 {
        for width in 1..=90_u32 {
            let low_len = ((x0 + width).div_ceil(2) - x0.div_ceil(2)) as usize;
            let high_len = width as usize - low_len;
            let low = noise(low_len, x0 * 1000 + width, 1 << 20);
            let high = noise(high_len, (x0 * 1000 + width) ^ 0x5bd1_e995, 1 << 20);
            let exact = lifts_exactly(Rect::with_size(x0, 0, width, 2));
            assert_eq!(exact, width > 1 || x0.is_multiple_of(2));
            if !exact {
                continue;
            }
            let expected = whole(&float_row(x0 as usize, &values(&low), &values(&high)));
            for (index, level) in crate::math::test_levels().into_iter().enumerate() {
                for low_bits in [false, true] {
                    let low_source = if low_bits { slots(&low) } else { values(&low) };
                    let high_source = values(&high);
                    let mut row = vec![0.0; width as usize];
                    let mut low_scratch = vec![0.0; low_len + 2];
                    let mut high_scratch = vec![0.0; high_len + 2];
                    let x0 = x0 as usize;
                    dispatch!(level, simd => {
                        if low_bits {
                            synthesize_row::<_, Bits>(
                                simd,
                                x0,
                                &low_source,
                                &high_source,
                                &mut row,
                                &mut low_scratch,
                                &mut high_scratch,
                            );
                        } else {
                            synthesize_row::<_, Values>(
                                simd,
                                x0,
                                &low_source,
                                &high_source,
                                &mut row,
                                &mut low_scratch,
                                &mut high_scratch,
                            );
                        }
                    });
                    assert_eq!(
                        integers(&row),
                        expected,
                        "x0 {x0} width {width} low_bits {low_bits} SIMD level {index}"
                    );
                }
            }
        }
    }
}

/// Levels and windows of one sample at an odd column or row, which `f32`
/// halves into a fraction, keep the `f32` lifting; all others lift in
/// lanes.
#[test]
fn only_odd_single_samples_keep_the_f32_lifting() {
    for (rect, exact) in [
        (Rect::with_size(0, 0, 1, 1), true),
        (Rect::with_size(1, 0, 1, 5), false),
        (Rect::with_size(0, 3, 4, 1), false),
        (Rect::with_size(3, 3, 2, 2), true),
        (Rect::with_size(2, 7, 1, 1), false),
        (Rect::with_size(5, 4, 9, 1), true),
    ] {
        assert_eq!(lifts_exactly(rect), exact, "{rect:?}");
    }
}

/// The interleaved integer filter matches the exact integer reference of
/// the whole-window path, including a single sample at an odd column.
#[test]
fn integer_row_filter_matches_the_exact_integer_reference() {
    for x0 in 0..4_u32 {
        for width in 1..24_u32 {
            let samples = noise(width as usize, x0 * 31 + width, 1 << 22);
            let mut expected: Vec<i64> = samples.iter().map(|&value| i64::from(value)).collect();
            filter_window_i64(&mut expected, Rect::with_size(x0, 0, width, 1));
            let mut row = slots(&samples);
            filter_row(&mut row, x0 as usize);
            let actual: Vec<i64> = integers(&row).into_iter().map(i64::from).collect();
            assert_eq!(actual, expected, "x0 {x0} width {width}");
        }
    }
}

fn low_reference(s: i32, a: i32, b: i32) -> i32 {
    let value = i64::from(s) - (i64::from(a) + i64::from(b) + 2).div_euclid(4);
    i32::try_from(value).expect("within i32")
}

fn high_reference(s: i32, a: i32, b: i32) -> i32 {
    let value = i64::from(s) + (i64::from(a) + i64::from(b)).div_euclid(2);
    i32::try_from(value).expect("within i32")
}

/// Vertical steps on rows of every width up to 40 give the exact floor
/// divisions of (F-5) and (F-6), up to sums at the edge of `i32`.
#[test]
fn integer_vertical_steps_are_exact_floor_divisions() {
    for width in 1..=40_u32 {
        for limit in [1_u32 << 20, (1 << 30) - 2] {
            let seed = width.wrapping_mul(7).wrapping_add(limit);
            let [current, above, below] = [0_u32, 1, 2]
                .map(|row| noise(width as usize, seed ^ row.wrapping_mul(0x9e37_79b9), limit));
            for (index, level) in crate::math::test_levels().into_iter().enumerate() {
                for high in [false, true] {
                    let mut row = slots(&current);
                    let (above, below) = (slots(&above), slots(&below));
                    dispatch!(level, simd => lift_rows(simd, high, &mut row, &above, &below));
                    let expected: Vec<i32> = (0..width as usize)
                        .map(|column| {
                            let (s, a, b) =
                                (current[column], bits(above[column]), bits(below[column]));
                            if high {
                                high_reference(s, a, b)
                            } else {
                                low_reference(s, a, b)
                            }
                        })
                        .collect();
                    assert_eq!(
                        integers(&row),
                        expected,
                        "width {width} limit {limit} high {high} SIMD level {index}"
                    );
                }
            }
        }
    }
}

/// A window of wavefronts lifts every row as the steps one at a time do.
#[test]
fn integer_wavefront_windows_match_single_steps() {
    const ROWS: usize = 6;
    for width in [1_u32, 7, 8, 9, 23, 64] {
        let rows: Vec<Vec<i32>> = (0_u32..)
            .take(ROWS)
            .map(|row| noise(width as usize, row * 97 + width, 1 << 21))
            .collect();
        let mut expected = rows.clone();
        for wavefront in 0..(ROWS - 2) / 2 {
            for step in 0..2 {
                let row = 2 * wavefront + 2 - step;
                let (upper, rest) = expected.split_at_mut(row);
                let (current, lower) = rest.split_at_mut(1);
                for ((value, &a), &b) in current[0].iter_mut().zip(&upper[row - 1]).zip(&lower[0]) {
                    *value = if step == 0 {
                        low_reference(*value, a, b)
                    } else {
                        high_reference(*value, a, b)
                    };
                }
            }
        }
        for (index, level) in crate::math::test_levels().into_iter().enumerate() {
            let mut buffers: Vec<Vec<f32>> = rows.iter().map(|row| slots(row)).collect();
            let mut buffers_iter = buffers.iter_mut();
            let mut window: [&mut [f32]; ROWS] =
                core::array::from_fn(|_| buffers_iter.next().expect("row").as_mut_slice());
            dispatch!(level, simd => lift_window::<_, ROWS>(simd, &mut window));
            for (row, (actual, expected)) in buffers.iter().zip(&expected).enumerate() {
                assert_eq!(
                    &integers(actual),
                    expected,
                    "width {width} row {row} SIMD level {index}"
                );
            }
        }
    }
}

/// Bits become the values the integer paths give them: exact up to 2^24,
/// rounded once past it, with the level shift added after.
#[test]
fn bits_become_values_with_the_level_shift() {
    let samples = [
        0,
        -1,
        2047,
        -2048,
        16_777_216,
        16_777_217,
        -16_777_219,
        i32::MAX,
        i32::MIN + 1,
        123_456_789,
    ];
    for count in 0..=samples.len() {
        for addend in [0.0_f32, 2048.0, 32_768.0, -128.0] {
            #[expect(
                clippy::cast_precision_loss,
                reason = "the reference rounds as the integer paths round"
            )]
            let expected: Vec<f32> = samples[..count]
                .iter()
                .map(|&value| value as f32 + addend)
                .collect();
            let mut in_place = slots(&samples[..count]);
            values_from_bits(&mut in_place, addend);
            assert_eq!(in_place, expected, "{count} samples, addend {addend}");
            let mut copied = vec![f32::NAN; count];
            copy_values_from_bits(&slots(&samples[..count]), &mut copied, addend);
            assert_eq!(copied, expected, "{count} samples copied, addend {addend}");
        }
    }
}
