// SPDX-License-Identifier: MIT OR Apache-2.0

//! Writing segments: bytes worked out from the tables, the limits, and reading
//! back what was written.

use std::iter::{empty, repeat, repeat_n};
use std::num::{NonZeroU32, NonZeroU8};
use std::prelude::rust_2021::*;
use std::{format, vec};

use crate::headers::segments::{
    self, CodeBlockStyle, CodingStyle, Component, Parsed, Precinct, ProgressionOrder,
    QuantizationStyle, Rect, SegmentError, Sot, Transformation, Uninterpreted,
};
use crate::headers::writing::{
    Cap, Cod, ComponentIndex, Delimiter, Qcc, Qcd, Quantization, Rgn, Segment, Siz, Step, Tlm,
    WriteError,
};
use crate::headers::{BitDepth, View};

use crate::headers::tests::support::{hex, rounds, Random};

/// Writes a segment. The size must be the number of bytes, and an error must
/// come before the first byte.
fn written(segment: &impl Segment) -> Result<Vec<u8>, WriteError> {
    let mut bytes = Vec::new();
    let mut pieces = 0;
    let result = segment.write(|piece| {
        bytes.extend_from_slice(piece);
        pieces += 1;
    });
    assert_eq!(segment.size(), result.map(|()| bytes.len()));
    assert_eq!(result.is_err(), pieces == 0);
    result.map(|()| bytes)
}

/// Reads a segment back, which must take all of its bytes.
fn read_back<'a, T>(
    bytes: &'a [u8],
    parse: impl Fn(&'a [u8]) -> Result<Parsed<T>, SegmentError>,
) -> T {
    let parsed = parse(&bytes[2..]).unwrap_or_else(|error| panic!("{error:?}: {bytes:02X?}"));
    assert_eq!(parsed.used, bytes.len() - 2);
    parsed.segment
}

#[test]
fn delimiters() {
    for (delimiter, code) in [
        (Delimiter::StartOfCodestream, [0xFF, 0x4F]),
        (Delimiter::StartOfData, [0xFF, 0x93]),
        (Delimiter::EndOfCodestream, [0xFF, 0xD9]),
    ] {
        assert_eq!(written(&delimiter).unwrap(), code);
    }
}

#[test]
fn tile_part_segments() {
    let sot = Sot {
        tile: 0x0102,
        length: 0x0304_0506,
        part: 7,
        part_count: 8,
    };
    let bytes = written(&sot).unwrap();
    assert_eq!(bytes, hex("FF90 000A 0102 03040506 07 08"));
    assert_eq!(read_back(&bytes, Sot::parse), sot);
    let tlm = Tlm {
        tile: 0x0102,
        length: 0x0304_0506,
    };
    let bytes = written(&tlm).unwrap();
    assert_eq!(bytes, hex("FF55 000A 00 60 0102 03040506"));
    assert_eq!((sot.size(), tlm.size()), (Ok(12), Ok(12)));
}

fn component(bits: u8, signed: bool, x: u8, y: u8) -> Component {
    Component {
        depth: BitDepth { bits, signed },
        separation_x: NonZeroU8::new(x).unwrap(),
        separation_y: NonZeroU8::new(y).unwrap(),
    }
}

fn tile_size(x: u32, y: u32) -> (NonZeroU32, NonZeroU32) {
    (NonZeroU32::new(x).unwrap(), NonZeroU32::new(y).unwrap())
}

/// A small image with these components.
fn siz<I>(components: I) -> Siz<I> {
    Siz {
        capabilities: 0x4001,
        image_area: Rect {
            x0: 16,
            y0: 8,
            x1: 512,
            y1: 256,
        },
        tile_size: tile_size(128, 64),
        tile_origin: (12, 4),
        components,
    }
}

#[test]
fn image_and_tile_size() {
    let siz = siz([
        component(8, false, 1, 1),
        component(8, true, 2, 2),
        component(38, false, 255, 3),
    ]);
    let expected = hex("FF51 002F 4001 \
         00000200 00000100 00000010 00000008 \
         00000080 00000040 0000000C 00000004 \
         0003 07 01 01  87 02 02  25 FF 03");
    assert_eq!(written(&siz).unwrap(), expected);
}

#[test]
fn image_and_tile_size_limits() {
    let one = component(8, false, 1, 1);
    let many = |count| written(&siz(repeat_n(one, count))).map(|bytes| bytes.len());
    assert_eq!(many(1), Ok(2 + 41));
    assert_eq!(many(16_384), Ok(2 + 49_190));
    let bytes = written(&siz(repeat_n(one, 16_384))).unwrap();
    assert_eq!(bytes[2..4], 49_190_u16.to_be_bytes());
    let back = read_back(&bytes, segments::Siz::parse);
    assert_eq!(back.components().len(), 16_384);
    assert_eq!(many(16_385), Err(WriteError::TooManyComponents));
    assert_eq!(many(70_000), Err(WriteError::TooManyComponents));
    let endless = written(&siz(repeat(one)));
    assert_eq!(endless, Err(WriteError::TooManyComponents));

    for signed in [false, true] {
        for bits in 0..=255_u8 {
            let result = written(&siz([one, component(bits, signed, 1, 1)]));
            if (1..=38).contains(&bits) {
                let byte = bits - 1 + if signed { 128 } else { 0 };
                assert_eq!(result.unwrap()[43], byte);
            } else {
                assert_eq!(result, Err(WriteError::Depth), "{bits} bits");
            }
        }
    }
}

#[test]
fn extended_capabilities() {
    let part_15 = Cap {
        parts: 1 << 17,
        words: [0x0022],
    };
    let expected = hex("FF50 0008 00020000 0022");
    assert_eq!(written(&part_15).unwrap(), expected);
    let contents = &expected[4..];
    let read = read_back(&expected, Uninterpreted::parse);
    assert_eq!(read.contents, contents);

    let all = Cap {
        parts: u32::MAX,
        words: 1..=32,
    };
    let bytes = written(&all).unwrap();
    assert_eq!(bytes.len(), 2 + 70);
    assert_eq!(bytes[2..10], hex("0046 FFFFFFFF 0001"));
    assert_eq!(bytes[70..], [0, 32]);
}

#[test]
fn one_word_for_each_capability() {
    for parts in [0, 1, 1 << 17, 1 << 31 | 1, 0x0002_0011, u32::MAX] {
        let wanted = parts.count_ones() as usize;
        for count in 0..40 {
            let words = repeat_n(0x1234, count);
            let size = written(&Cap { parts, words }).map(|bytes| bytes.len());
            let expected = if count == wanted {
                Ok(8 + 2 * count)
            } else {
                Err(WriteError::CapabilityWords)
            };
            assert_eq!(size, expected, "{count} words for {parts:08X}");
        }
        let words = repeat(0);
        let endless = written(&Cap { parts, words });
        assert_eq!(endless, Err(WriteError::CapabilityWords));
    }
}

fn cod<I>(precincts: I) -> Cod<I> {
    Cod {
        style: CodingStyle(0x06),
        progression: ProgressionOrder::Cprl,
        layers: 0x0123,
        component_transformation: true,
        levels: 2,
        code_block_width_exponent: 6,
        code_block_height_exponent: 5,
        code_block_style: CodeBlockStyle(0x41),
        transformation: Transformation::Reversible53,
        precincts,
    }
}

fn precinct(width_exponent: u8, height_exponent: u8) -> Precinct {
    Precinct {
        width_exponent,
        height_exponent,
    }
}

#[test]
fn coding_style() {
    let without = written(&cod(empty())).unwrap();
    assert_eq!(without, hex("FF52 000C 06 04 0123 01 02 04 03 41 01"));
    let with = written(&cod([precinct(0, 0), precinct(7, 8), precinct(15, 1)]));
    let expected = hex("FF52 000F 07 04 0123 01 02 04 03 41 01 00 87 1F");
    assert_eq!(with.unwrap(), expected);
}

#[test]
fn precincts_decide_bit_0_of_the_style() {
    for byte in 0..=255 {
        let style = |precincts: &[Precinct]| {
            let mut cod = cod(precincts.iter().copied());
            cod.style = CodingStyle(byte);
            written(&cod).unwrap()[4]
        };
        assert_eq!(style(&[]), byte / 2 * 2);
        assert_eq!(style(&[Precinct::MAXIMUM]), byte / 2 * 2 + 1);
    }
}

#[test]
fn coding_style_values() {
    use ProgressionOrder::{Cprl, Lrcp, Pcrl, Rlcp, Rpcl};
    for (byte, order) in (0..).zip([Lrcp, Rlcp, Rpcl, Pcrl, Cprl]) {
        let mut cod = cod(empty());
        cod.progression = order;
        assert_eq!(written(&cod).unwrap()[5], byte);
    }
    let mut cod = cod(empty());
    cod.component_transformation = false;
    cod.transformation = Transformation::Irreversible97;
    let bytes = written(&cod).unwrap();
    assert_eq!((bytes[8], bytes[13]), (0, 0));
}

#[test]
fn coding_style_limits() {
    for exponent in 0..=255 {
        let mut wide = cod(empty());
        wide.code_block_width_exponent = exponent;
        let mut high = cod(empty());
        high.code_block_height_exponent = exponent;
        let expected = match exponent {
            0 | 1 => Err(WriteError::CodeBlockExponent),
            _ => Ok(exponent - 2),
        };
        assert_eq!(written(&wide).map(|bytes| bytes[10]), expected);
        assert_eq!(written(&high).map(|bytes| bytes[11]), expected);
    }
    for (x, y, expected) in [
        (15, 15, Ok(0xFF)),
        (16, 15, Err(WriteError::PrecinctExponent)),
        (15, 16, Err(WriteError::PrecinctExponent)),
        (255, 255, Err(WriteError::PrecinctExponent)),
        (3, 4, Ok(0x43)),
    ] {
        let result = written(&cod([Precinct::MAXIMUM, precinct(x, y)]));
        assert_eq!(result.map(|bytes| bytes[15]), expected);
    }
}

/// The number of precincts is bounded only by the length field.
#[test]
#[cfg_attr(miri, ignore = "slow")]
fn precinct_count_limits() {
    let many = |count| {
        let bytes = written(&cod(repeat_n(Precinct::MAXIMUM, count)))?;
        assert_eq!(
            usize::from(bytes[2]) * 256 + usize::from(bytes[3]),
            12 + count
        );
        Ok(bytes.len())
    };
    assert_eq!(many(1), Ok(15));
    assert_eq!(many(65_523), Ok(65_537));
    assert_eq!(many(65_524), Err(WriteError::TooLong));
    let endless = written(&cod(repeat(Precinct::MAXIMUM)));
    assert_eq!(endless, Err(WriteError::TooLong));
}

fn step(exponent: u16, mantissa: u16) -> Step {
    Step { exponent, mantissa }
}

fn quantization<I>(style: QuantizationStyle, steps: I) -> Quantization<I> {
    Quantization {
        style,
        guard_bits: 2,
        steps,
    }
}

fn qcd<I>(style: QuantizationStyle, steps: I) -> Qcd<I> {
    let quantization = quantization(style, steps);
    Qcd { quantization }
}

fn qcc<I>(index: u16, component_count: u16, style: QuantizationStyle, steps: I) -> Qcc<I> {
    Qcc {
        component: ComponentIndex {
            index,
            component_count,
        },
        quantization: quantization(style, steps),
    }
}

#[test]
fn quantization_segments() {
    use QuantizationStyle::{Derived, Expounded, None};
    let none = qcd(None, [step(9, 0), step(10, 0x07FF), step(31, 0)]);
    assert_eq!(written(&none).unwrap(), hex("FF5C 0006 40 48 50 F8"));
    let expounded = qcd(Expounded, [step(1, 0), step(0, 2047), step(16, 1)]);
    let expected = hex("FF5C 0009 42 0800 07FF 8001");
    assert_eq!(written(&expounded).unwrap(), expected);
    let derived = qcd(Derived, [step(13, 0x712)]);
    assert_eq!(written(&derived).unwrap(), hex("FF5C 0005 41 6F12"));
    let nothing = qcd(None, empty());
    assert_eq!(written(&nothing).unwrap(), hex("FF5C 0003 40"));

    let short = qcc(5, 256, None, [step(9, 0)]);
    assert_eq!(written(&short).unwrap(), hex("FF5D 0005 05 40 48"));
    let long = qcc(5, 257, Expounded, [step(9, 1)]);
    assert_eq!(written(&long).unwrap(), hex("FF5D 0007 0005 42 4801"));
}

#[test]
fn step_limits() {
    use QuantizationStyle::{Derived, Expounded, None};
    for exponent in (0..300).chain([0x1F00, 0xFF1F, 0xFFFF]) {
        let result = written(&qcd(None, [step(exponent, 0xFFFF)]));
        if exponent < 32 {
            assert_eq!(u16::from(result.unwrap()[5]), exponent * 8);
        } else {
            assert_eq!(result, Err(WriteError::StepExponent), "{exponent}");
        }
        // Here the high bits are dropped.
        for style in [Derived, Expounded] {
            for mantissa in [0, 1, 0x07FF, 0x0800, 0xF801, 0xFFFF] {
                let bytes = written(&qcd(style, [step(exponent, mantissa)])).unwrap();
                let word = u32::from(exponent % 32) * 2048 + u32::from(mantissa % 2048);
                assert_eq!(bytes[5..], word.to_be_bytes()[2..]);
            }
        }
    }
    for guard_bits in 0..=255_u8 {
        let mut qcd = qcd(None, empty());
        qcd.quantization.guard_bits = guard_bits;
        let expected = if guard_bits < 8 {
            Ok(guard_bits * 32)
        } else {
            Err(WriteError::GuardBits)
        };
        assert_eq!(written(&qcd).map(|bytes| bytes[4]), expected);
    }
    for (count, is_valid) in [(0, false), (1, true), (2, false), (3, false)] {
        let result = written(&qcd(Derived, repeat_n(step(9, 0), count)));
        assert_eq!(result.is_ok(), is_valid, "{count} derived steps");
        assert!(is_valid || result == Err(WriteError::DerivedSteps));
    }
    let endless = written(&qcd(Derived, repeat(step(9, 0))));
    assert_eq!(endless, Err(WriteError::DerivedSteps));
}

#[test]
#[cfg_attr(miri, ignore = "slow")]
fn step_count_limits() {
    use QuantizationStyle::{Expounded, None};
    let too_long = Err(WriteError::TooLong);
    let steps = |count| repeat_n(step(9, 1), count);
    let size = |style, count| written(&qcd(style, steps(count))).map(|bytes| bytes.len());
    assert_eq!(size(None, 65_532), Ok(65_537));
    assert_eq!(size(None, 65_533), too_long);
    assert_eq!(size(Expounded, 32_766), Ok(65_537));
    assert_eq!(size(Expounded, 32_767), too_long);
    let size = |component_count, style, count| {
        let qcc = qcc(0, component_count, style, steps(count));
        written(&qcc).map(|bytes| bytes.len())
    };
    assert_eq!(size(256, None, 65_531), Ok(65_537));
    assert_eq!(size(256, None, 65_532), too_long);
    assert_eq!(size(256, Expounded, 32_765), Ok(65_536));
    assert_eq!(size(256, Expounded, 32_766), too_long);
    assert_eq!(size(257, None, 65_530), Ok(65_537));
    assert_eq!(size(257, None, 65_531), too_long);
    assert_eq!(size(257, Expounded, 32_765), Ok(65_537));
    assert_eq!(size(257, Expounded, 32_766), too_long);
    for style in [None, Expounded] {
        let endless = written(&qcd(style, repeat(step(9, 1))));
        assert_eq!(endless.map(|bytes| bytes.len()), too_long);
    }
}

#[test]
fn component_indices() {
    let fault = Err(WriteError::ComponentIndex);
    for (index, component_count, expected) in [
        (0, 0, fault),
        (0, 1, Ok("00")),
        (1, 1, fault),
        (255, 256, Ok("FF")),
        (256, 256, fault),
        (0, 257, Ok("0000")),
        (256, 257, Ok("0100")),
        (257, 257, fault),
        (16_383, 16_384, Ok("3FFF")),
        (16_384, 16_384, fault),
    ] {
        let component = ComponentIndex {
            index,
            component_count,
        };
        let rgn = Rgn {
            component,
            shift: 11,
        };
        let bytes = expected.map(|index| {
            let length = 4 + index.len() / 2;
            hex(&format!("FF5E {length:04X} {index} 00 0B"))
        });
        assert_eq!(written(&rgn), bytes);
        let steps = [step(9, 0)];
        let qcc = qcc(index, component_count, QuantizationStyle::None, steps);
        let bytes = expected.map(|index| {
            let length = 4 + index.len() / 2;
            hex(&format!("FF5D {length:04X} {index} 40 48"))
        });
        assert_eq!(written(&qcc), bytes);
    }
}

/// A number of up to 32 bits; small ones are as likely as large ones.
fn any_size(random: &mut Random) -> u32 {
    let bits = random.below(33);
    u32::try_from(random.next() >> 32 >> (32 - bits)).unwrap()
}

/// Image start and end, tile start and tile size in one direction, so that the
/// reader accepts them and there are at most 256 tiles.
fn random_axis(random: &mut Random) -> [u32; 4] {
    let start = any_size(random).min(u32::MAX - 1);
    let end = start.saturating_add(any_size(random).max(1));
    let origin = start.saturating_sub(any_size(random));
    let smallest = (start - origin + 1).max((end - origin).div_ceil(256));
    let size = smallest.saturating_add(any_size(random));
    [start, end, origin, size]
}

#[test]
fn random_siz_is_read_back() {
    let mut random = Random(1);
    for _ in 0..rounds(50_000) {
        let [x0, x1, origin_x, size_x] = random_axis(&mut random);
        let [y0, y1, origin_y, size_y] = random_axis(&mut random);
        let count = 1 + random.below(5);
        let components: Vec<_> = (0..count)
            .map(|_| {
                let bits = u8::try_from(1 + random.below(38)).unwrap();
                let (x, y) = (random.byte().max(1), random.byte().max(1));
                component(bits, random.below(2) == 1, x, y)
            })
            .collect();
        let siz = Siz {
            capabilities: u16::from_be_bytes([random.byte(), random.byte()]),
            image_area: Rect { x0, y0, x1, y1 },
            tile_size: tile_size(size_x, size_y),
            tile_origin: (origin_x, origin_y),
            components: components.iter().copied(),
        };
        let bytes = written(&siz).unwrap();
        let back = read_back(&bytes, segments::Siz::parse);
        assert_eq!(back.capabilities(), siz.capabilities);
        assert_eq!(back.image_area(), siz.image_area);
        assert_eq!(back.tile_size(), siz.tile_size);
        assert_eq!(back.tile_origin(), siz.tile_origin);
        assert!(back.components().iter().eq(components.iter().copied()));
        // What was read can be written again as it is.
        let again = Siz {
            capabilities: back.capabilities(),
            image_area: back.image_area(),
            tile_size: back.tile_size(),
            tile_origin: back.tile_origin(),
            components: back.components().iter(),
        };
        assert_eq!(written(&again).unwrap(), bytes);
    }
}

#[test]
fn random_cod_is_read_back() {
    use ProgressionOrder::{Cprl, Lrcp, Pcrl, Rlcp, Rpcl};
    let mut random = Random(2);
    for _ in 0..rounds(100_000) {
        let levels = u8::try_from(random.below(33)).unwrap();
        let count = random.pick(&[0, usize::from(levels) + 1]);
        let precincts: Vec<_> = (0..count)
            .map(|resolution| {
                let mut exponent = || (random.byte() % 16).max(u8::from(resolution > 0));
                precinct(exponent(), exponent())
            })
            .collect();
        let xcb = 2 + random.byte() % 9;
        let cod = Cod {
            style: CodingStyle(random.byte()),
            progression: random.pick(&[Lrcp, Rlcp, Rpcl, Pcrl, Cprl]),
            layers: u16::from(random.byte().max(1)),
            component_transformation: random.below(2) == 1,
            levels,
            code_block_width_exponent: xcb,
            code_block_height_exponent: 2 + random.byte() % (11 - xcb).min(9),
            code_block_style: CodeBlockStyle(random.byte()),
            transformation: random
                .pick(&[Transformation::Irreversible97, Transformation::Reversible53]),
            precincts: precincts.iter().copied(),
        };
        let bytes = written(&cod).unwrap();
        let back = read_back(&bytes, segments::Cod::parse);
        assert_eq!(back.style.0 / 2, cod.style.0 / 2);
        assert_eq!(back.style.precincts(), count > 0);
        assert_eq!(back.progression, cod.progression);
        assert_eq!(u16::from(back.layers), cod.layers);
        assert_eq!(back.component_transformation, cod.component_transformation);
        let parameters = back.parameters;
        assert_eq!(parameters.levels, levels);
        assert_eq!(parameters.code_block_width_exponent, xcb);
        assert_eq!(
            parameters.code_block_height_exponent,
            cod.code_block_height_exponent
        );
        assert_eq!(parameters.code_block_style, cod.code_block_style);
        assert_eq!(parameters.transformation, cod.transformation);
        let expected = if count > 0 {
            precincts
        } else {
            vec![Precinct::MAXIMUM; usize::from(levels) + 1]
        };
        assert!(parameters.precincts.iter().eq(expected));
    }
}

/// Compares step sizes that were read with those that were written.
fn check_quantization(
    back: segments::Quantization<'_>,
    expected: &Quantization<impl Iterator<Item = Step> + Clone>,
) {
    assert_eq!(back.style(), expected.style);
    assert_eq!(back.guard_bits(), expected.guard_bits);
    let without_mantissa = expected.style == QuantizationStyle::None;
    let steps = expected.steps.clone().map(|written| {
        let mantissa = if without_mantissa {
            0
        } else {
            written.mantissa
        };
        step(written.exponent % 32, mantissa % 2048)
    });
    assert!(back.steps().iter().map(Step::from).eq(steps));
}

#[test]
fn random_quantization_and_regions_are_read_back() {
    use QuantizationStyle::{Derived, Expounded, None};
    let mut random = Random(3);
    for _ in 0..rounds(100_000) {
        let style = random.pick(&[None, Derived, Expounded]);
        let count = match style {
            Derived => 1,
            None | Expounded => random.below(100),
        };
        let steps: Vec<_> = (0..count)
            .map(|_| {
                let [exponent, mantissa] = [(); 2].map(|()| {
                    let bytes = [random.byte(), random.byte()];
                    u16::from_be_bytes(bytes)
                });
                step(
                    if style == None {
                        exponent % 32
                    } else {
                        exponent
                    },
                    mantissa,
                )
            })
            .collect();
        let quantization = Quantization {
            style,
            guard_bits: random.byte() % 8,
            steps: steps.iter().copied(),
        };
        let qcd = Qcd {
            quantization: quantization.clone(),
        };
        let bytes = written(&qcd).unwrap();
        let back = read_back(&bytes, segments::Qcd::parse);
        check_quantization(back.quantization, &quantization);

        let component_count = random.pick(&[1, 3, 255, 256, 257, 258, 16_384]);
        let index = u16::try_from(random.below(component_count.into())).unwrap();
        let component = ComponentIndex {
            index,
            component_count,
        };
        let qcc = Qcc {
            component,
            quantization: quantization.clone(),
        };
        let bytes = written(&qcc).unwrap();
        let back = read_back(&bytes, |bytes| segments::Qcc::parse(bytes, component_count));
        assert_eq!(back.component, index);
        check_quantization(back.quantization, &quantization);

        let shift = random.byte();
        let bytes = written(&Rgn { component, shift }).unwrap();
        let back = read_back(&bytes, |bytes| segments::Rgn::parse(bytes, component_count));
        assert_eq!((back.component, back.style, back.shift), (index, 0, shift));
    }
}

#[test]
fn random_sot_tlm_and_cap_are_read_back() {
    let mut random = Random(4);
    for _ in 0..rounds(100_000) {
        let sot = Sot {
            tile: u16::from_be_bytes([random.byte(), random.byte()]),
            length: any_size(&mut random),
            part: random.byte(),
            part_count: random.byte(),
        };
        let bytes = written(&sot).unwrap();
        assert_eq!(read_back(&bytes, Sot::parse), sot);

        let tlm = Tlm {
            tile: sot.tile,
            length: sot.length,
        };
        let bytes = written(&tlm).unwrap();
        let contents = read_back(&bytes, Uninterpreted::parse).contents;
        assert_eq!(contents[..2], [0, 0x60]);
        assert_eq!(contents[2..4], sot.tile.to_be_bytes());
        assert_eq!(contents[4..], sot.length.to_be_bytes());

        let parts = any_size(&mut random);
        let words: Vec<_> = (0..parts.count_ones())
            .map(|_| u16::from_be_bytes([random.byte(), random.byte()]))
            .collect();
        let words = words.iter().copied();
        let bytes = written(&Cap {
            parts,
            words: words.clone(),
        });
        let bytes = bytes.unwrap();
        let contents = read_back(&bytes, Uninterpreted::parse).contents;
        assert_eq!(contents[..4], parts.to_be_bytes());
        let expected: Vec<u8> = words.flat_map(u16::to_be_bytes).collect();
        assert_eq!(contents[4..], expected);
    }
}
