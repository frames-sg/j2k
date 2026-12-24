// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::codestream::Transformation;
use super::super::transform;
use crate::math::{dispatch, floor_div_i64, Level};
use j2k_codec_math::dwt;

/// One vertical lifting step, applied to every row of one parity from the
/// rows above and below it.
#[derive(Clone, Copy, Debug)]
pub(super) enum VerticalStep {
    /// Equation (F-5).
    Reversible53Predict,
    /// Equation (F-6).
    Reversible53Update,
    /// Steps 3 to 6 of F.3.8.2: `s + coefficient * (above + below)`.
    Irreversible97(f32),
}

/// The steps of [`super::levels::filter_window`] after any scaling, each with
/// whether it updates the rows at even offsets from the window top. `y0` is
/// the window's first row.
pub(super) fn vertical_steps(transform: Transformation, y0: u32) -> [(VerticalStep, bool); 4] {
    let first_even = y0.is_multiple_of(2);
    match transform {
        Transformation::Reversible53 => [
            (VerticalStep::Reversible53Predict, first_even),
            (VerticalStep::Reversible53Update, !first_even),
            // Unused: the 5/3 filter has two steps.
            (VerticalStep::Reversible53Update, !first_even),
            (VerticalStep::Reversible53Update, !first_even),
        ],
        Transformation::Irreversible97 => [
            (
                VerticalStep::Irreversible97(dwt::IDWT97_NEG_DELTA_F32),
                first_even,
            ),
            (
                VerticalStep::Irreversible97(dwt::IDWT97_NEG_GAMMA_F32),
                !first_even,
            ),
            (
                VerticalStep::Irreversible97(dwt::IDWT97_NEG_BETA_F32),
                first_even,
            ),
            (
                VerticalStep::Irreversible97(dwt::IDWT97_NEG_ALPHA_F32),
                !first_even,
            ),
        ],
    }
}

/// How many of [`vertical_steps`] the transform uses.
pub(super) const fn vertical_step_count(transform: Transformation) -> usize {
    match transform {
        Transformation::Reversible53 => 2,
        Transformation::Irreversible97 => 4,
    }
}

/// The factor [`super::levels::filter_window`] scales a 9/7 row by before
/// lifting, by whether the row is at an even offset from the window top.
pub(super) fn irreversible_row_scale(y0: u32, even_offset: bool, high_pass: f32) -> f32 {
    if y0.is_multiple_of(2) == even_offset {
        dwt::DWT97_KAPPA_F32
    } else {
        high_pass
    }
}

/// Multiply every sample of `row` by `factor`, for callers outside a dispatch.
pub(super) fn scale_one_row(row: &mut [f32], factor: f32) {
    dispatch!(Level::new(), simd => transform::scale_row(simd, row, factor));
}

/// The reversible 5-3 one-sample scaling: a lone high-pass sample is divided
/// by two in integer arithmetic, as the integer path does, not multiplied by
/// 0.5.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "reversible 5-3 f32 samples are integer-valued and remain in the exact f32 range"
)]
pub(super) fn scale_one_row_53(row: &mut [f32]) {
    for sample in row {
        *sample = floor_div_i64(*sample as i64, 2) as f32;
    }
}

/// The row at `index` of a `width`-wide `scanline` to update, and the rows
/// at `above` and `below`, which must differ from it.
pub(super) fn split_rows<T>(
    scanline: &mut [T],
    width: usize,
    index: usize,
    above: usize,
    below: usize,
) -> (&mut [T], &[T], &[T]) {
    let (head, tail) = scanline.split_at_mut(index * width);
    let (row, rest) = tail.split_at_mut(width);
    let other = |other: usize| -> &[T] {
        if other < index {
            &head[other * width..][..width]
        } else {
            &rest[(other - index - 1) * width..][..width]
        }
    };
    (row, other(above), other(below))
}
