// SPDX-License-Identifier: MIT OR Apache-2.0

#[expect(
    clippy::cast_possible_truncation,
    reason = "generated test data stays in range"
)]
mod random;
mod streams;
#[expect(
    clippy::cast_possible_truncation,
    reason = "generated test data stays in range"
)]
mod support;
mod worked_examples;

pub(super) use support::reference::TABLE_C2;
