// SPDX-License-Identifier: MIT OR Apache-2.0

//! Whole levels and windows of levels, one after the other in memory: what
//! small levels, regions and the wide `i64` samples use. The streamed kernels
//! in [`super::banded`] and [`super::lines`] share the helpers for edges.

use super::super::codestream::Transformation;
use super::super::transform::{self, Area, Band, Bands, Parity};
use super::vertical::{
    irreversible_row_scale, scale_one_row_53, split_rows, vertical_step_count, vertical_steps,
    VerticalStep,
};
use crate::error::{DecodingError, Result};
use crate::math::{dispatch, floor_div_i64, Level, Simd};
use crate::tiles::Rect;

/// The two neighbors of line position `index`, those outside the line
/// mirrored into it (T.800 F.3.7). The line has at least two samples.
#[expect(
    clippy::inline_always,
    reason = "runs once per row or edge sample of the lifting loops"
)]
#[inline(always)]
pub(super) fn mirrored_neighbors(index: usize, len: usize) -> (usize, usize) {
    debug_assert!(index < len && len >= 2);
    let before = if index == 0 { 1 } else { index - 1 };
    let after = if index + 1 == len { before } else { index + 1 };
    (before, after)
}

/// The kernels only fail for slices whose lengths don't fit together, which
/// the callers here cut from one geometry.
#[expect(
    clippy::inline_always,
    reason = "runs once per row of the lifting loops"
)]
#[inline(always)]
pub(super) fn fits(result: core::result::Result<(), transform::Error>) {
    debug_assert!(result.is_ok(), "rows of one level have one length");
}

/// The four bands of a level in the order LL, HL, LH, HH, each packed to its
/// own width.
fn packed_bands<T>(area: Area, [ll, hl, lh, hh]: [&[T]; 4]) -> Bands<'_, T> {
    let (low, high) = (area.ll_size().0, area.hh_size().0);
    let band = |samples, stride| Band { samples, stride };
    Bands {
        ll: band(ll, low),
        hl: band(hl, high),
        lh: band(lh, low),
        hh: band(hh, high),
    }
}

const fn area(rect: Rect) -> Area {
    Area {
        u0: rect.x.start(),
        u1: rect.x.end(),
        v0: rect.y.start(),
        v1: rect.y.end(),
    }
}

/// Reconstruct the level `rect` from its packed `bands` (LL, HL, LH, HH) into
/// `target`, which holds exactly the level. `high_pass` scales the high-pass
/// samples of the 9/7 filter.
pub(super) fn synthesize(
    rect: Rect,
    bands: [&[f32]; 4],
    wavelet: Transformation,
    high_pass: f32,
    target: &mut [f32],
) -> Result<()> {
    let area = area(rect);
    let bands = packed_bands(area, bands);
    let stride = rect.width() as usize;
    let result = match wavelet {
        Transformation::Reversible53 => dispatch!(Level::new(), simd => {
            transform::inverse_level_53(simd, area, &bands, target, stride)
        }),
        Transformation::Irreversible97 => dispatch!(Level::new(), simd => {
            transform::inverse_level_97(simd, area, &bands, high_pass, target, stride)
        }),
    };
    result.map_err(|_| DecodingError::CodeBlockDecodeFailure.into())
}

/// [`synthesize`] with the 5/3 filter on `i64` samples.
pub(super) fn synthesize_i64(rect: Rect, bands: [&[i64]; 4], target: &mut [i64]) -> Result<()> {
    let area = area(rect);
    let bands = packed_bands(area, bands);
    let stride = rect.width() as usize;
    dispatch!(Level::new(), simd => {
        transform::inverse_level_53(simd, area, &bands, target, stride)
    })
    .map_err(|_| DecodingError::CodeBlockDecodeFailure.into())
}

/// Filter one row in place, whose `first` sample is at a column of that
/// parity; those at even columns are low-pass.
#[expect(
    clippy::inline_always,
    reason = "compiled into the caller's SIMD dispatch target"
)]
#[inline(always)]
pub(super) fn filter_row_at<S: Simd>(
    simd: S,
    row: &mut [f32],
    first: Parity,
    wavelet: Transformation,
    high_pass: f32,
) {
    match wavelet {
        Transformation::Reversible53 => transform::inverse_line_53(simd, first, row),
        Transformation::Irreversible97 => {
            transform::inverse_line_97(simd, first, row, high_pass);
        }
    }
}

/// [`filter_row_at`] for callers outside a dispatch.
pub(super) fn filter_row(row: &mut [f32], x0: u32, wavelet: Transformation, high_pass: f32) {
    dispatch!(Level::new(), simd => {
        filter_row_at(simd, row, Parity::of(x0), wavelet, high_pass);
    });
}

/// Filter the interleaved window `rect` in `samples` in place: its rows, then
/// its columns.
pub(super) fn filter_window(
    samples: &mut [f32],
    rect: Rect,
    wavelet: Transformation,
    high_pass: f32,
) {
    let (width, height) = (rect.width() as usize, rect.height() as usize);
    if width == 0 || height == 0 {
        return;
    }
    dispatch!(Level::new(), simd => {
        for row in samples.chunks_exact_mut(width).take(height) {
            filter_row_at(simd, row, Parity::of(rect.x.start()), wavelet, high_pass);
        }
        filter_columns(simd, samples, (width, height), rect.y.start(), wavelet, high_pass);
    });
}

#[expect(
    clippy::inline_always,
    reason = "compiled into the caller's SIMD dispatch target"
)]
#[inline(always)]
fn filter_columns<S: Simd>(
    simd: S,
    samples: &mut [f32],
    (width, height): (usize, usize),
    y0: u32,
    wavelet: Transformation,
    high_pass: f32,
) {
    if height == 1 {
        // T.800 F.3.6: a lone row keeps its samples if it is low-pass.
        if !y0.is_multiple_of(2) {
            let row = &mut samples[..width];
            match wavelet {
                Transformation::Reversible53 => scale_one_row_53(row),
                Transformation::Irreversible97 => transform::scale_row(simd, row, 0.5),
            }
        }
        return;
    }
    if wavelet == Transformation::Irreversible97 {
        for (offset, row) in samples.chunks_exact_mut(width).take(height).enumerate() {
            let factor = irreversible_row_scale(y0, offset.is_multiple_of(2), high_pass);
            transform::scale_row(simd, row, factor);
        }
    }
    for &(step, even_offsets) in &vertical_steps(wavelet, y0)[..vertical_step_count(wavelet)] {
        for index in (usize::from(!even_offsets)..height).step_by(2) {
            let (above, below) = mirrored_neighbors(index, height);
            let (row, above, below) = split_rows(samples, width, index, above, below);
            fits(match step {
                VerticalStep::Reversible53Predict => {
                    transform::inverse_low_row_53(simd, row, above, below)
                }
                VerticalStep::Reversible53Update => {
                    transform::inverse_high_row_53(simd, row, above, below)
                }
                VerticalStep::Irreversible97(factor) => {
                    transform::lift_row_97(simd, row, above, below, factor)
                }
            });
        }
    }
}

/// [`filter_window`] with the 5/3 filter on `i64` samples.
pub(super) fn filter_window_i64(samples: &mut [i64], rect: Rect) {
    let (width, height) = (rect.width() as usize, rect.height() as usize);
    if width == 0 || height == 0 {
        return;
    }
    let first_low = (rect.y.start() % 2) as usize;
    dispatch!(Level::new(), simd => {
        for row in samples.chunks_exact_mut(width).take(height) {
            transform::inverse_line_53(simd, Parity::of(rect.x.start()), row);
        }
        if height == 1 {
            if first_low == 1 {
                for sample in &mut samples[..width] {
                    *sample = floor_div_i64(*sample, 2);
                }
            }
        } else {
            for (first, low) in [(first_low, true), (1 - first_low, false)] {
                for index in (first..height).step_by(2) {
                    let (above, below) = mirrored_neighbors(index, height);
                    let (row, above, below) = split_rows(samples, width, index, above, below);
                    fits(if low {
                        transform::inverse_low_row_53(simd, row, above, below)
                    } else {
                        transform::inverse_high_row_53(simd, row, above, below)
                    });
                }
            }
        }
    });
}

/// Equation (F-5) of the reversible 5-3 synthesis,
/// `s - floor((left + right + 2) / 4)`, with the sum rounded in `f32` as the
/// SIMD lanes and the GPU kernels round it.
///
/// The neighbors are integers unless the component uses scalar quantization
/// with the 5-3 filter, which dequantizes them to fractions; the floor
/// applies to the whole sum (T.800 F.3.8.1), so truncating each neighbor to
/// an integer first would change the result. The callers run inside a SIMD
/// dispatch, so the floor is an instruction wherever the CPU has one (see
/// `crate::math`).
#[expect(
    clippy::inline_always,
    reason = "inlined into the scalar 5-3 lifting loops"
)]
#[inline(always)]
pub(super) fn reversible_53_predict(s: f32, left: f32, right: f32) -> f32 {
    s - crate::math::floor_f32((left + right + 2.0) * 0.25)
}

/// Equation (F-6) of the reversible 5-3 synthesis,
/// `s + floor((left + right) / 2)`, rounded as [`reversible_53_predict`] is.
#[expect(
    clippy::inline_always,
    reason = "inlined into the scalar 5-3 lifting loops"
)]
#[inline(always)]
pub(super) fn reversible_53_update(s: f32, left: f32, right: f32) -> f32 {
    s + crate::math::floor_half_sum_f32(left, right)
}
