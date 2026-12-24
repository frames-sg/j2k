// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rounding to a byte.

/// Whether to use the code for x86.
pub(crate) const X86: bool = cfg!(any(target_arch = "x86", target_arch = "x86_64"));

/// The largest number below one half. For any `x` from 0 to 255, dropping the fraction of
/// `x + BELOW_HALF` rounds `x` to the nearest integer, halves up. With 0.5 instead, the sum for
/// the number just below 0.5 would itself be rounded, to 1.
pub(crate) const BELOW_HALF: f32 = 0.5_f32.next_down();

/// 2^24. A sample times this fills 32 bits just when it reaches 256.
pub(crate) const FIXED_POINT: f32 = 16_777_216.0;

/// `x` rounded to the nearest integer, halves away from zero, and limited to 0 to 255. NaN
/// becomes 0.
#[inline(always)]
pub(crate) fn to_byte(x: f32) -> u8 {
    if cfg!(target_arch = "aarch64") && !X86 {
        fixed_point_to_byte(x)
    } else {
        sum_to_byte(x)
    }
}

/// The casts limit the value and turn NaN into 0.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the cast is meant to limit the value"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "the cast is meant to limit the value"
)]
#[inline(always)]
fn sum_to_byte(x: f32) -> u8 {
    (x + BELOW_HALF) as u8
}

/// The same for processors that scale and limit in the same instruction that converts to `u32`.
/// The compiler turns a loop over this into fewer instructions than a loop over `f32::round`.
///
/// The upper half of the 32 bits is the sample with eight binary places, rounded down. Adding a
/// half to that and dropping the places gives the same integer as for the sample itself, because
/// the sum passes an integer where the sample passes a multiple of 1/256.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the cast is meant to limit the value"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "the cast is meant to limit the value"
)]
#[inline(always)]
fn fixed_point_to_byte(x: f32) -> u8 {
    let [_, _, places, integer] = ((x * FIXED_POINT) as u32).to_le_bytes();
    u16::from_le_bytes([places, integer])
        .saturating_add(0x80)
        .to_le_bytes()[1]
}
