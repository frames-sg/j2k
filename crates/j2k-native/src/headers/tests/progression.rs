// SPDX-License-Identifier: MIT OR Apache-2.0

//! POC: Table A.32.

use crate::headers::segments::{Poc, ProgressionChange, ProgressionOrder, SegmentError};
use crate::headers::View;
use std::format;
use std::prelude::rust_2021::*;

use crate::headers::tests::support::{hex, whole};

#[test]
fn short_records() {
    let mut bytes = hex("0010  00 00 0001 03 02 00   01 01 00FF FF FF 04");
    let poc = whole(&mut bytes, SegmentError::Poc, |bytes| Poc::parse(bytes, 3));
    let first = ProgressionChange {
        resolution_start: 0,
        resolution_end: 3,
        component_start: 0,
        component_end: 2,
        layer_end: 1,
        order: ProgressionOrder::Lrcp,
    };
    let second = ProgressionChange {
        resolution_start: 1,
        resolution_end: 255,
        component_start: 1,
        component_end: 255,
        layer_end: 255,
        order: ProgressionOrder::Cprl,
    };
    assert_eq!(poc.changes.len(), 2);
    assert_eq!(poc.changes.iter().collect::<Vec<_>>(), [first, second]);
    assert_eq!(poc.changes.get(1), Some(second));
    assert_eq!(poc.changes.get(2), None);
}

#[test]
fn long_records() {
    let mut bytes = hex("000B  00 0100 0002 21 0101 03");
    let poc = whole(&mut bytes, SegmentError::Poc, |bytes| {
        Poc::parse(bytes, 257)
    });
    let change = poc.changes.get(0).unwrap();
    assert_eq!((change.component_start, change.component_end), (256, 257));
    assert_eq!((change.resolution_start, change.resolution_end), (0, 33));
    assert_eq!(change.layer_end, 2);
    assert_eq!(change.order, ProgressionOrder::Pcrl);
}

fn is_valid(text: &str, component_count: u16) -> bool {
    let bytes = hex(text);
    match Poc::parse(&bytes, component_count) {
        Ok(parsed) => {
            assert_eq!(parsed.used, bytes.len());
            true
        }
        Err(error) => {
            assert_eq!(error, SegmentError::Poc);
            false
        }
    }
}

#[test]
fn field_limits() {
    for (record, expected) in [
        // RSpoc, CSpoc, LYEpoc, REpoc, CEpoc, Ppoc
        ("00 00 0001 01 01 00", true),
        ("01 00 0001 01 01 00", false),
        ("02 00 0001 01 01 00", false),
        ("FE 00 0001 FF 01 00", true),
        ("00 00 0000 01 01 00", false),
        ("00 00 00FF 01 01 00", true),
        ("00 00 0100 01 01 00", false),
        ("00 00 0101 01 01 00", false),
        ("00 00 0001 00 01 00", false),
        ("00 00 0001 01 00 00", false),
        ("00 01 0001 01 01 00", false),
        ("00 01 0001 01 02 00", true),
        ("00 02 0001 01 03 00", false),
        ("00 00 0001 01 FF 00", true),
        ("00 00 0001 01 01 04", true),
        ("00 00 0001 01 01 05", false),
    ] {
        let alone = format!("0009 {record}");
        assert_eq!(is_valid(&alone, 2), expected, "{record}");
        let second = format!("0010 00 00 0001 01 01 00 {record}");
        assert_eq!(is_valid(&second, 2), expected, "second {record}");
    }
}

#[test]
fn component_end_0_is_a_fault() {
    assert!(!is_valid("0009 00 00 0001 01 00 00", 256));
    assert!(!is_valid("000B 00 0000 0001 01 0000 00", 16_384));
}

#[test]
fn component_start_must_exist() {
    assert!(is_valid("0009 00 FE 0001 01 FF 00", 256));
    assert!(!is_valid("0009 00 FE 0001 01 FF 00", 254));
    assert!(is_valid("000B 00 3FFF 0001 01 FFFF 00", 16_384));
    assert!(!is_valid("000B 00 4000 0001 01 FFFF 00", 16_384));
    assert!(!is_valid("0009 00 00 0001 01 01 00", 0));
}

#[test]
fn length_must_be_whole_records() {
    let records = "00 00 0001 01 01 00".repeat(4);
    for length in 0..=30_u16 {
        let bytes = hex(&format!("{length:04X} {records}"));
        let parsed = Poc::parse(&bytes, 3);
        let expected = match length {
            9 | 16 | 23 | 30 => Ok(usize::from(length)),
            _ => Err(SegmentError::Poc),
        };
        assert_eq!(parsed.map(|poc| poc.used), expected);
    }
}
