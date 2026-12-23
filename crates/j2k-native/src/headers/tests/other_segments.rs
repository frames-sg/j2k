// SPDX-License-Identifier: MIT OR Apache-2.0

//! RGN, PPM, CRG and the segments that are not looked into.

use crate::headers::segments::{Crg, Ppm, Rgn, SegmentError, Sot, Uninterpreted};
use std::prelude::rust_2021::*;
use std::{format, vec};

use crate::headers::tests::support::{hex, whole};

#[test]
fn start_of_tile_part() {
    let mut bytes = hex("000A 0102 03040506 07 08");
    let sot = whole(&mut bytes, SegmentError::Sot, Sot::parse);
    assert_eq!((sot.tile, sot.length), (0x0102, 0x0304_0506));
    assert_eq!((sot.part, sot.part_count), (7, 8));
    let largest = hex("000A FFFF FFFFFFFF FF FF");
    let sot = Sot::parse(&largest).unwrap().segment;
    assert_eq!((sot.tile, sot.length), (u16::MAX, u32::MAX));
    assert_eq!((sot.part, sot.part_count), (255, 255));
    for length in ["0000", "0002", "0009", "000B", "010A", "0A00"] {
        let bytes = hex(&format!("{length} 0000 0000000E 00 01 00"));
        assert_eq!(Sot::parse(&bytes), Err(SegmentError::Sot));
    }
}

#[test]
fn region_of_interest() {
    let mut short = hex("0005 02 00 0B");
    let rgn = whole(&mut short, SegmentError::Rgn, |bytes| Rgn::parse(bytes, 3));
    assert_eq!((rgn.component, rgn.style, rgn.shift), (2, 0, 11));
    let mut long = hex("0006 0100 FF FF");
    let rgn = whole(&mut long, SegmentError::Rgn, |bytes| Rgn::parse(bytes, 257));
    assert_eq!((rgn.component, rgn.style, rgn.shift), (256, 255, 255));
}

#[test]
fn region_of_interest_limits() {
    let is_valid = |text: &str, component_count| {
        let bytes = hex(text);
        Rgn::parse(&bytes, component_count).is_ok()
    };
    assert!(!is_valid("0004 02 00 0B 00 00", 3));
    assert!(!is_valid("0006 02 00 0B 00 00", 3));
    assert!(!is_valid("0005 03 00 0B 00 00", 3));
    assert!(is_valid("0005 FF 00 0B", 256));
    assert!(!is_valid("0005 0100 00 0B 00", 257));
    assert!(!is_valid("0007 0100 00 0B 00", 257));
    assert!(!is_valid("0006 0101 00 0B 00", 257));
}

#[test]
fn packed_packet_headers() {
    let mut bytes = hex("0008 05  00000001 AA");
    let ppm = whole(&mut bytes, SegmentError::Ppm, Ppm::parse);
    assert_eq!((ppm.index, ppm.data), (5, &hex("00000001 AA")[..]));
    let mut empty = hex("0003 FF");
    let ppm = whole(&mut empty, SegmentError::Ppm, Ppm::parse);
    assert_eq!((ppm.index, ppm.data), (255, &[][..]));
    for length in ["0000", "0001", "0002"] {
        let bytes = hex(&format!("{length} 05 00"));
        assert_eq!(Ppm::parse(&bytes), Err(SegmentError::Ppm));
    }
}

#[test]
fn component_registration() {
    let mut bytes = hex("000A  0000 FFFF  8000 0001");
    whole(&mut bytes, SegmentError::Crg, |bytes| Crg::parse(bytes, 2));
    for component_count in [0, 1, 3, 16_384] {
        assert_eq!(Crg::parse(&bytes, component_count), Err(SegmentError::Crg));
    }
    for length in ["0000", "0001", "0009", "000B"] {
        let bytes = hex(&format!("{length} 0000 FFFF 8000 0001 00"));
        assert_eq!(Crg::parse(&bytes, 2), Err(SegmentError::Crg));
    }
}

#[test]
fn component_registration_of_very_many_components() {
    // 2 + 4 * 16383 is the largest length that 16 bits hold.
    let mut bytes = vec![0xFF, 0xFE];
    bytes.resize(70_000, 0);
    assert_eq!(Crg::parse(&bytes, 16_383).unwrap().used, 65_534);
    for length in [2_u16, 65_535] {
        bytes[..2].copy_from_slice(&length.to_be_bytes());
        assert_eq!(Crg::parse(&bytes, 16_384), Err(SegmentError::Crg));
    }
}

#[test]
fn segments_that_are_not_looked_into() {
    // COM with a Latin text.
    let mut bytes = hex("0007 0001 616263");
    let error = SegmentError::Uninterpreted;
    let comment = whole(&mut bytes, error, Uninterpreted::parse);
    assert_eq!(comment.contents, b"\0\x01abc");
    let mut empty = hex("0002");
    let empty = whole(&mut empty, error, Uninterpreted::parse);
    assert_eq!(empty.contents, b"");
    for length in ["0000", "0001"] {
        let bytes = hex(&format!("{length} 0000"));
        assert_eq!(Uninterpreted::parse(&bytes), Err(error));
    }
    let mut longest = vec![0xFF; 65_535];
    assert_eq!(Uninterpreted::parse(&longest).unwrap().used, 65_535);
    longest.pop();
    assert_eq!(Uninterpreted::parse(&longest), Err(error));
}
