// SPDX-License-Identifier: MIT OR Apache-2.0

pub(super) use crate::math::floor_div_i64;

/// Part of the `1D_EXTR` procedure, defined in F.3.7.
///
/// Applies the period symmetric extension on the left side.
#[expect(
    clippy::inline_always,
    reason = "the boundary extension primitive is intentionally inlined into horizontal and vertical lifting loops"
)]
#[inline(always)]
pub(super) fn periodic_symmetric_extension_left(idx: usize, offset: usize) -> usize {
    offset.abs_diff(idx)
}

/// Part of the `1D_EXTR` procedure, defined in F.3.7.
///
/// Applies the period symmetric extension on the right side.
#[expect(
    clippy::inline_always,
    reason = "the boundary extension primitive is intentionally inlined into horizontal and vertical lifting loops"
)]
#[inline(always)]
pub(super) fn periodic_symmetric_extension_right(
    idx: usize,
    offset: usize,
    length: usize,
) -> usize {
    let new_idx = idx + offset;
    if new_idx >= length {
        let overshoot = new_idx - length;
        length - 2 - overshoot
    } else {
        new_idx
    }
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
