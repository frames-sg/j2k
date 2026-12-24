// SPDX-License-Identifier: MIT OR Apache-2.0

//! Forward wavelet transforms of T.800 Annex F, written as close to the text as possible, to
//! compare the output of a GPU transform with.

const ALPHA: f32 = -1.586_134_3;
const BETA: f32 = -0.052_980_117;
const GAMMA: f32 = 0.882_911_1;
const DELTA: f32 = 0.443_506_87;
const K: f32 = 1.230_174_1;
const INV_K: f32 = 1.0 / K;

/// Reversible 5/3 transform on whole numbers kept as `f32`.
///
/// Each level transforms the columns and rows of the low-low part of the level before, the
/// rows first if `rows_first`. Low values come first and high values behind them, in both
/// directions, and all levels share one buffer with rows of `width` values.
pub fn forward_53_2d(
    samples: &[f32],
    width: usize,
    height: usize,
    levels: u8,
    rows_first: bool,
) -> Vec<f32> {
    forward_2d(samples, width, height, levels, rows_first, lift_53)
}

/// Irreversible 9/7 transform. The arguments and the order of the result are those of
/// [`forward_53_2d`].
pub fn forward_97_2d(
    samples: &[f32],
    width: usize,
    height: usize,
    levels: u8,
    rows_first: bool,
) -> Vec<f32> {
    forward_2d(samples, width, height, levels, rows_first, lift_97)
}

fn forward_2d(
    samples: &[f32],
    width: usize,
    height: usize,
    levels: u8,
    rows_first: bool,
    lift: fn(&mut [f32]),
) -> Vec<f32> {
    assert_eq!(samples.len(), width * height, "one sample for each place");
    let mut plane = samples.to_vec();
    let (mut low_width, mut low_height) = (width, height);
    for _ in 0..levels {
        for rows in [rows_first, !rows_first] {
            if rows {
                for y in 0..low_height {
                    transform_line(&mut plane, y * width, 1, low_width, lift);
                }
            } else {
                for x in 0..low_width {
                    transform_line(&mut plane, x, width, low_height, lift);
                }
            }
        }
        low_width = low_width.div_ceil(2);
        low_height = low_height.div_ceil(2);
    }
    plane
}

/// Transforms the `count` values that start at `first` and are `stride` apart.
fn transform_line(
    plane: &mut [f32],
    first: usize,
    stride: usize,
    count: usize,
    lift: fn(&mut [f32]),
) {
    if count < 2 {
        return;
    }
    let mut line: Vec<f32> = (0..count).map(|i| plane[first + i * stride]).collect();
    lift(&mut line);
    let low_then_high = line.iter().step_by(2).chain(line.iter().skip(1).step_by(2));
    for (i, &value) in low_then_high.enumerate() {
        plane[first + i * stride] = value;
    }
}

/// F.4.8.1
fn lift_53(line: &mut [f32]) {
    lifting_step(line, 1, |high, left, right| {
        high - left.midpoint(right).floor()
    });
    lifting_step(line, 0, |low, left, right| {
        low + ((left + right) / 4.0 + 0.5).floor()
    });
}

/// F.4.8.2
fn lift_97(line: &mut [f32]) {
    lifting_step(line, 1, |high, left, right| high + ALPHA * (left + right));
    lifting_step(line, 0, |low, left, right| low + BETA * (left + right));
    lifting_step(line, 1, |high, left, right| high + GAMMA * (left + right));
    lifting_step(line, 0, |low, left, right| low + DELTA * (left + right));
    for (i, value) in line.iter_mut().enumerate() {
        *value *= if i % 2 == 0 { INV_K } else { K };
    }
}

/// Replaces every second value, from `first` on, by `step` of itself and its two neighbors.
/// At an end of the line, symmetric extension makes both neighbors the same one.
fn lifting_step(line: &mut [f32], first: usize, step: impl Fn(f32, f32, f32) -> f32) {
    for i in (first..line.len()).step_by(2) {
        let left = if i > 0 { line[i - 1] } else { line[i + 1] };
        let right = if i + 1 < line.len() {
            line[i + 1]
        } else {
            line[i - 1]
        };
        line[i] = step(line[i], left, right);
    }
}
