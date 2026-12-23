// SPDX-License-Identifier: MIT OR Apache-2.0

//! What all views have in common.

use crate::headers::boxes::{BitsPerComponent, ChannelDefinitions, ChannelMappings, Palette};
use crate::headers::segments::{Cod, Poc, Qcd, Siz};
use crate::headers::View;
use std::prelude::rust_2021::*;

use crate::headers::tests::support::hex;

/// Checks length, iterator and lookup against each other.
fn check<V: View>(view: V, expected_length: usize)
where
    V::Item: PartialEq + std::fmt::Debug,
{
    assert_eq!(view.len(), expected_length);
    assert_eq!(view.is_empty(), expected_length == 0);
    let mut items = view.iter();
    for index in 0..expected_length {
        assert_eq!(items.len(), expected_length - index);
        let item = items.next();
        assert!(item.is_some());
        assert_eq!(item, view.get(index));
    }
    assert_eq!(items.len(), 0);
    assert_eq!(items.next(), None);
    assert_eq!(items.next(), None);
    assert_eq!(view.get(expected_length), None);
    assert_eq!(view.get(usize::MAX), None);
}

#[test]
fn length_iterator_and_lookup_agree() {
    let siz = hex("0000 0000 00000009 00000009 00000000 00000000 \
         00000009 00000009 00000000 00000000 0002 07 01 01 08 02 02");
    check(Siz::parse(&siz).unwrap().segment.components(), 2);
    let cod = hex("0000 00 00 0001 00 03 04 04 00 00");
    let cod = Cod::parse(&cod).unwrap().segment;
    check(cod.parameters.precincts, 4);
    let cod = hex("0000 01 00 0001 00 01 04 04 00 00 88 99");
    let cod = Cod::parse(&cod).unwrap().segment;
    check(cod.parameters.precincts, 2);
    for (qcd, length) in [
        ("0003 00", 0),
        ("0006 00 08 10 18", 3),
        ("0005 01 0801", 1),
        ("0007 02 0801 1001", 2),
    ] {
        let qcd = hex(qcd);
        let quantization = Qcd::parse(&qcd).unwrap().segment.quantization;
        check(quantization.steps(), length);
    }
    let poc = hex("0010 00 00 0001 01 01 00 00 00 0002 01 01 01");
    check(Poc::parse(&poc, 1).unwrap().segment.changes, 2);
    let poc = hex("000B 00 0000 0001 01 0001 00");
    check(Poc::parse(&poc, 300).unwrap().segment.changes, 1);
    let bpcc = hex("07 08 09");
    check(BitsPerComponent::parse(&bpcc).unwrap().depths, 3);
    let pclr = hex("0002 02 07 08 01 0203 04 0506");
    let palette = Palette::parse(&pclr).unwrap();
    check(palette.columns, 2);
    check(palette.entries, 2);
    let cmap = hex("0000 00 00 0001 00 00");
    check(ChannelMappings::parse(&cmap).unwrap(), 2);
    let cdef = hex("0002 0000 0000 0001 0001 0000 0002");
    check(ChannelDefinitions::parse(&cdef).unwrap(), 2);
}
