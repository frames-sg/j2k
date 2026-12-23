// SPDX-License-Identifier: MIT OR Apache-2.0

//! The block coder against a plain implementation of T.800 Annex D that goes
//! through it one coefficient at a time, and against the standard's examples.

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "generated test data stays in range"
)]
mod against_reference;
#[expect(
    clippy::similar_names,
    reason = "names follow T.800 and the pairs they belong to"
)]
mod errors;
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "generated test data stays in range"
)]
#[expect(
    clippy::similar_names,
    reason = "names follow T.800 and the pairs they belong to"
)]
mod round_trip;
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "generated test data stays in range"
)]
pub(crate) mod support;
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "generated test data stays in range"
)]
#[expect(
    clippy::similar_names,
    reason = "names follow T.800 and the pairs they belong to"
)]
mod worked_examples;

use super::raw_bits::RawReader;

#[test]
fn raw_segment_that_ends_cleanly_continues_with_ones() {
    let mut reader = RawReader::new(&[0b1010_0101]);
    let bits = (0..10).fold(0, |bits, _| bits << 1 | reader.bit());
    assert_eq!(bits, 0b10_1001_0111);
    assert!(!reader.passed_invalid_stuffing());
}

#[test]
fn raw_segment_is_invalid_once_the_last_bit_of_a_final_ff_is_read() {
    let mut reader = RawReader::new(&[0xFF]);
    for _ in 0..7 {
        assert_eq!(reader.bit(), 1);
    }
    assert!(!reader.passed_invalid_stuffing());
    reader.bit();
    assert!(reader.passed_invalid_stuffing());
}
