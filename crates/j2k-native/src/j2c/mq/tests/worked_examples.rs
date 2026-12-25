// SPDX-License-Identifier: MIT OR Apache-2.0

//! The arithmetic coder example of T.88 H.2.

use super::support::designs::Design;
use super::support::reference;
use crate::j2c::mq::{MqContext, MqDecoder, MqEncoder};

/// T.88 (02/2000) H.2: the decisions, packed most significant bit first.
const T88_DECISIONS: [u8; 32] = [
    0x00, 0x02, 0x00, 0x51, 0x00, 0x00, 0x00, 0xC0, 0x03, 0x52, 0x87, 0x2A, 0xAA, 0xAA, 0xAA, 0xAA,
    0x82, 0xC0, 0x20, 0x00, 0xFC, 0xD7, 0x9E, 0xF6, 0xBF, 0x7F, 0xED, 0x90, 0x4F, 0x46, 0xA3, 0xBF,
];

/// T.88 (02/2000) H.2: the coded data. The final FF AC is the marker that FLUSH
/// appends in T.88. FLUSH in T.800 (Figure C.11) discards the 0xFF instead.
const T88_CODED: [u8; 30] = [
    0x84, 0xC7, 0x3B, 0xFC, 0xE1, 0xA1, 0x43, 0x04, 0x02, 0x20, 0x00, 0x00, 0x41, 0x0D, 0xBB, 0x86,
    0xF4, 0x31, 0x7F, 0xFF, 0x88, 0xFF, 0x37, 0x47, 0x1A, 0xDB, 0x6A, 0xDF, 0xFF, 0xAC,
];

fn unpack(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes
        .iter()
        .flat_map(|&byte| (0..8).rev().map(move |shift| u32::from(byte >> shift) & 1))
}

#[test]
fn t88_h2_encode() {
    let mut encoder = MqEncoder::new();
    let mut cx = MqContext::INITIAL;
    let mut flowcharts = reference::Encoder::new();
    let mut flowcharts_cx = reference::Cx { i: 0, mps: 0 };
    for bit in unpack(&T88_DECISIONS) {
        encoder.encode(&mut cx, bit).unwrap();
        flowcharts.encode(&mut flowcharts_cx, bit);
    }
    assert_eq!(encoder.flush(), Ok(28));
    assert_eq!(encoder.bytes(), &T88_CODED[..28]);
    assert_eq!(flowcharts.flush(), &T88_CODED[..28]);
}

fn decode_t88<'a, D: Design<'a>>(data: &'a [u8]) {
    let mut decoder = D::start(data);
    let mut cx = D::context(0, 0);
    for (position, expected) in unpack(&T88_DECISIONS).enumerate() {
        assert_eq!(
            decoder.decode(&mut cx),
            expected,
            "{} at {position}",
            D::NAME
        );
    }
}

#[test]
fn t88_h2_decode() {
    // Try the full T.88 marker, its leading 0xFF alone, and the T.800 payload
    // without either byte.
    for len in [30, 29, 28] {
        let data = &T88_CODED[..len];
        decode_t88::<MqDecoder>(data);
        decode_t88::<reference::Decoder>(data);
        decode_t88::<reference::SoftwareDecoder>(data);
    }
}
