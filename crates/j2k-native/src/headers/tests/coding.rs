// SPDX-License-Identifier: MIT OR Apache-2.0

//! COD and COC: Tables A.12 to A.23.

use crate::headers::segments::{
    Coc, Cod, CodeBlockStyle, CodingStyle, Precinct, ProgressionOrder, SegmentError, Transformation,
};
use crate::headers::View;
use std::format;
use std::prelude::rust_2021::*;

use crate::headers::tests::support::{hex, whole};

/// A COD segment without precinct sizes, as the bytes from Lcod on.
fn cod() -> Vec<u8> {
    hex("000C 00  01 0003 01  05 04 03 00 01")
}

/// The place of each field in [`cod`].
const STYLE: usize = 2;
const PROGRESSION: usize = 3;
const LAYERS: usize = 4;
const COMPONENT_TRANSFORMATION: usize = 6;
const LEVELS: usize = 7;
const WIDTH: usize = 8;
const HEIGHT: usize = 9;
const CODE_BLOCK_STYLE: usize = 10;
const TRANSFORMATION: usize = 11;

/// The segment with one byte changed, or `None` if that is a fault.
fn changed<T>(place: usize, byte: u8, field: impl Fn(Cod<'_>) -> T) -> Option<T> {
    let mut bytes = cod();
    bytes[place] = byte;
    match Cod::parse(&bytes) {
        Ok(parsed) => Some(field(parsed.segment)),
        Err(error) => {
            assert_eq!(error, SegmentError::Cod);
            None
        }
    }
}

#[test]
fn cod_without_precincts() {
    let mut bytes = cod();
    let cod = whole(&mut bytes, SegmentError::Cod, Cod::parse);
    assert_eq!(cod.style, CodingStyle(0));
    assert_eq!(cod.progression, ProgressionOrder::Rlcp);
    assert_eq!(cod.layers, 3);
    assert!(cod.component_transformation);
    let parameters = cod.parameters;
    assert_eq!(parameters.levels, 5);
    assert_eq!(parameters.code_block_width_exponent, 6);
    assert_eq!(parameters.code_block_height_exponent, 5);
    assert_eq!(parameters.code_block_style, CodeBlockStyle(0));
    assert_eq!(parameters.transformation, Transformation::Reversible53);
    assert_eq!(parameters.precincts.len(), 6);
    assert_eq!(parameters.precincts.get(5), Some(Precinct::MAXIMUM));
    assert_eq!(parameters.precincts.get(6), None);
    let all: Vec<_> = parameters.precincts.iter().collect();
    assert_eq!(all, [Precinct::MAXIMUM; 6]);
}

#[test]
fn cod_with_precincts() {
    let mut bytes = hex("000F 07  04 00FF 00  02 04 04 21 00  00 87 1F");
    let cod = whole(&mut bytes, SegmentError::Cod, Cod::parse);
    assert_eq!(cod.progression, ProgressionOrder::Cprl);
    assert_eq!(cod.layers, 255);
    assert!(!cod.component_transformation);
    let parameters = cod.parameters;
    assert_eq!(parameters.transformation, Transformation::Irreversible97);
    let precincts: Vec<_> = parameters
        .precincts
        .iter()
        .map(|p| (p.width_exponent, p.height_exponent))
        .collect();
    assert_eq!(precincts, [(0, 0), (7, 8), (15, 1)]);
    assert_eq!(parameters.precincts.len(), 3);
    assert_eq!(parameters.precincts.get(3), None);
}

#[test]
fn cod_length_is_ignored() {
    let mut bytes = cod();
    for length in [0_u16, 11, 13, 0xFFFF] {
        bytes[..2].copy_from_slice(&length.to_be_bytes());
        assert_eq!(Cod::parse(&bytes).unwrap().used, 12);
    }
}

#[test]
fn coding_style_bits() {
    let bits = |byte| {
        let style = CodingStyle(byte);
        let packet = (style.start_of_packet(), style.end_of_packet_header());
        (style.precincts(), packet)
    };
    assert_eq!(bits(0xF8), (false, (false, false)));
    assert_eq!(bits(0x01), (true, (false, false)));
    assert_eq!(bits(0x02), (false, (true, false)));
    assert_eq!(bits(0x04), (false, (false, true)));
    // Reserved bits are kept.
    assert_eq!(changed(STYLE, 0xFE, |cod| cod.style.0), Some(0xFE));
}

#[test]
fn no_style_bits_by_default() {
    assert_eq!(CodingStyle::default(), CodingStyle(0));
    assert_eq!(CodeBlockStyle::default(), CodeBlockStyle(0));
}

#[test]
fn progression_orders() {
    use ProgressionOrder::{Cprl, Lrcp, Pcrl, Rlcp, Rpcl};
    let orders = [Lrcp, Rlcp, Rpcl, Pcrl, Cprl];
    for byte in 0..=255 {
        let expected = orders.get(usize::from(byte)).copied();
        assert_eq!(changed(PROGRESSION, byte, |cod| cod.progression), expected);
    }
}

#[test]
fn layer_limits() {
    for (layers, expected) in [
        (0_u16, None),
        (1, Some(1)),
        (255, Some(255)),
        (256, None),
        (257, None),
        (65_535, None),
    ] {
        let mut bytes = cod();
        bytes[LAYERS..LAYERS + 2].copy_from_slice(&layers.to_be_bytes());
        let found = Cod::parse(&bytes).ok().map(|cod| cod.segment.layers);
        assert_eq!(found, expected, "{layers} layers");
    }
}

#[test]
fn component_transformation_is_exactly_1() {
    for byte in 0..=255 {
        let found = changed(COMPONENT_TRANSFORMATION, byte, |cod| {
            cod.component_transformation
        });
        assert_eq!(found, Some(byte == 1));
    }
}

#[test]
fn level_limits() {
    for byte in 0..=255 {
        let found = changed(LEVELS, byte, |cod| cod.parameters.levels);
        assert_eq!(found, (byte <= 32).then_some(byte));
    }
}

#[test]
fn code_block_limits() {
    for width in 0..=255_u8 {
        for height in [0, 1, 2, 4, 7, 8, 9, 16, 253, 254, 255_u8] {
            let mut bytes = cod();
            bytes[WIDTH] = width;
            bytes[HEIGHT] = height;
            let found = Cod::parse(&bytes).ok().map(|cod| {
                let parameters = cod.segment.parameters;
                (
                    parameters.code_block_width_exponent,
                    parameters.code_block_height_exponent,
                )
            });
            let (x, y) = (u16::from(width) + 2, u16::from(height) + 2);
            let valid = x <= 10 && y <= 10 && x + y <= 12;
            assert_eq!(found.is_some(), valid, "{width}, {height}");
            if let Some(found) = found {
                assert_eq!((u16::from(found.0), u16::from(found.1)), (x, y));
            }
        }
    }
}

#[test]
fn code_block_style_bits() {
    let all = |byte| {
        let style = CodeBlockStyle(byte);
        [
            style.bypass(),
            style.reset(),
            style.terminate_each_pass(),
            style.vertically_causal(),
            style.predictable_termination(),
            style.segmentation_symbols(),
            style.high_throughput(),
            style.mixed(),
        ]
    };
    for byte in 0..=255_u8 {
        let expected: Vec<bool> = (0..8).map(|bit| (byte >> bit) % 2 == 1).collect();
        assert_eq!(all(byte).as_slice(), expected);
        let found = changed(CODE_BLOCK_STYLE, byte, |cod| {
            cod.parameters.code_block_style.0
        });
        assert_eq!(found, Some(byte));
    }
}

#[test]
fn transformations() {
    for byte in 0..=255 {
        let found = changed(TRANSFORMATION, byte, |cod| cod.parameters.transformation);
        let expected = match byte {
            0 => Some(Transformation::Irreversible97),
            1 => Some(Transformation::Reversible53),
            _ => None,
        };
        assert_eq!(found, expected);
    }
}

#[test]
fn precinct_exponent_0_only_at_resolution_0() {
    for byte in 0..=255_u8 {
        let at = |index: usize| {
            let mut precincts = [0x11, 0x11, 0x11];
            precincts[index] = byte;
            let bytes = [&hex("000F 01 00 0001 00 02 04 04 00 01")[..], &precincts].concat();
            Cod::parse(&bytes).is_ok()
        };
        let divisible = byte % 16 != 0 && byte / 16 != 0;
        assert_eq!([at(0), at(1), at(2)], [true, divisible, divisible]);
    }
}

#[test]
fn most_levels_with_precincts() {
    let mut bytes = hex("002D 01 00 0001 00 20 04 04 00 01");
    bytes.extend([0x77; 33]);
    let cod = whole(&mut bytes, SegmentError::Cod, Cod::parse);
    assert_eq!(cod.parameters.precincts.len(), 33);
}

#[test]
fn coc_with_both_index_sizes() {
    let mut short = hex("0009 02 00  03 04 04 08 00");
    let coc = whole(&mut short, SegmentError::Coc, |bytes| {
        Coc::parse(bytes, 256)
    });
    assert_eq!(coc.component, 2);
    assert_eq!(coc.style, CodingStyle(0));
    assert_eq!(coc.parameters.levels, 3);
    assert!(coc.parameters.code_block_style.vertically_causal());
    assert_eq!(coc.parameters.precincts.len(), 4);

    let mut long = hex("000C 0102 01  01 04 04 00 01  65 43");
    let coc = whole(&mut long, SegmentError::Coc, |bytes| Coc::parse(bytes, 259));
    assert_eq!(coc.component, 258);
    assert!(coc.style.precincts());
    let last = coc.parameters.precincts.get(1).unwrap();
    assert_eq!((last.width_exponent, last.height_exponent), (3, 4));
}

#[test]
fn coc_component_limits() {
    let parse = |index: &str, component_count| {
        let bytes = hex(&format!("0009 {index} 00 03 04 04 00 01"));
        Coc::parse(&bytes, component_count).map(|coc| coc.segment.component)
    };
    let fault = Err(SegmentError::Coc);
    assert_eq!(parse("00", 1), Ok(0));
    assert_eq!(parse("01", 1), fault);
    assert_eq!(parse("FF", 256), Ok(255));
    assert_eq!(parse("FE", 255), Ok(254));
    assert_eq!(parse("FF", 255), fault);
    assert_eq!(parse("0100", 257), Ok(256));
    assert_eq!(parse("0101", 257), fault);
    assert_eq!(parse("3FFF", 16_384), Ok(16_383));
    assert_eq!(parse("4000", 16_384), fault);
    assert_eq!(parse("00", 0), fault);
}

#[test]
fn coc_length_is_ignored() {
    for length in ["0000", "0008", "FFFF"] {
        let bytes = hex(&format!("{length} 00 00 03 04 04 00 01"));
        assert_eq!(Coc::parse(&bytes, 1).unwrap().used, 9);
    }
}
