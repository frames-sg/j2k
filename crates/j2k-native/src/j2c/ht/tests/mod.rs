// SPDX-License-Identifier: MIT OR Apache-2.0

mod by_hand;
#[expect(
    clippy::cast_possible_truncation,
    reason = "random numbers are cut to size"
)]
mod decoder;
#[expect(
    clippy::cast_possible_truncation,
    reason = "random numbers are cut to size"
)]
mod encoder;
#[cfg(feature = "simd")]
#[expect(
    clippy::cast_possible_truncation,
    reason = "random numbers are cut to size"
)]
mod levels;
#[expect(
    clippy::cast_possible_truncation,
    reason = "random numbers are cut to size"
)]
mod reference_check;
mod support;
