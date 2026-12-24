// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
mod float;
#[expect(
    clippy::cast_precision_loss,
    reason = "that is what `to_f32` has to do"
)]
mod int;
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "conversions to `f32` that are exact or meant to round"
)]
mod scalar;
