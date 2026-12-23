// SPDX-License-Identifier: MIT OR Apache-2.0

//! Boxes: Table I.1 and the lengths that are allowed.

use crate::headers::boxes::{BoxError, BoxPart, BoxReader, BoxType, Jp2Box};
use std::prelude::rust_2021::*;
use std::vec;

use crate::headers::tests::support::{boxed, hex};

fn cut_off(part: BoxPart, offset: usize) -> BoxError {
    BoxError::CutOff { part, offset }
}

/// Reads one box and checks that the position moves only if that works.
fn read(data: &[u8], position: usize) -> Result<Jp2Box<'_>, BoxError> {
    let mut reader = BoxReader::at(data, position);
    let result = reader.next_box();
    let expected = result.map_or(position, |found| found.end);
    assert_eq!(reader.position(), expected);
    result
}

/// The same for a codestream box that is cut off.
fn read_cut_off(data: &[u8], position: usize) -> Option<Jp2Box<'_>> {
    let mut reader = BoxReader::at(data, position);
    let result = reader.next_cut_off_codestream();
    let expected = result.map_or(position, |found| found.end);
    assert_eq!(reader.position(), expected);
    result
}

#[test]
fn a_file_of_boxes() {
    let header = boxed(*b"jp2h", &boxed(*b"ihdr", &[0; 14]));
    let file = [
        hex("0000000C 6A502020 0D0A870A"),
        boxed(*b"ftyp", b"jp2 \0\0\0\0jp2 "),
        header.clone(),
        hex("00000001 6A703263 0000000000000012 FF4F"),
        hex("00000000 786D6C20 3C61"),
    ]
    .concat();
    let mut reader = BoxReader::new(&file);
    let mut found = Vec::new();
    while !reader.is_at_end() {
        let next = reader.next_box().unwrap();
        assert_eq!(&file[next.contents_offset..next.end], next.contents);
        found.push((next.kind, next.contents_offset, next.end));
    }
    assert_eq!(
        found,
        [
            (BoxType::SIGNATURE, 8, 12),
            (BoxType::FILE_TYPE, 20, 32),
            (BoxType::JP2_HEADER, 40, 62),
            (BoxType::CODESTREAM, 78, 80),
            (BoxType(*b"xml "), 88, 90),
        ]
    );
    // The boxes in a superbox.
    let mut inner = BoxReader::new(&header[8..]);
    assert_eq!(inner.next_box().unwrap().kind, BoxType::IMAGE_HEADER);
    assert!(inner.is_at_end());
    assert_eq!(inner.next_box(), Err(cut_off(BoxPart::Length, 22)));
}

#[test]
fn box_types_of_table_i_2() {
    for (kind, number) in [
        (BoxType::SIGNATURE, 0x6A50_2020_u32),
        (BoxType::FILE_TYPE, 0x6674_7970),
        (BoxType::JP2_HEADER, 0x6A70_3268),
        (BoxType::IMAGE_HEADER, 0x6968_6472),
        (BoxType::BITS_PER_COMPONENT, 0x6270_6363),
        (BoxType::COLOUR_SPECIFICATION, 0x636F_6C72),
        (BoxType::PALETTE, 0x7063_6C72),
        (BoxType::COMPONENT_MAPPING, 0x636D_6170),
        (BoxType::CHANNEL_DEFINITION, 0x6364_6566),
        (BoxType::CODESTREAM, 0x6A70_3263),
    ] {
        assert_eq!(kind.0, number.to_be_bytes());
    }
}

#[test]
fn short_lengths() {
    for length in 0..=20_u8 {
        let mut data = vec![0, 0, 0, length];
        data.extend(b"free");
        // As XLBox this is 16 with no contents.
        data.extend(hex("0000000000000010 01020304"));
        let expected = match length {
            0 => Ok((8, 20)),
            1 => Ok((16, 16)),
            2..=7 => Err(BoxError::ReservedLength),
            _ => Ok((8, usize::from(length))),
        };
        let found = read(&data, 0).map(|found| (found.contents_offset, found.end));
        assert_eq!(found, expected, "LBox {length}");
    }
}

#[test]
fn extended_lengths() {
    for length in 0..=20_u8 {
        let mut data = hex("00000001 66726565 00000000000000");
        data.push(length);
        data.extend([1, 2, 3]);
        let expected = match length {
            0..=15 => Err(BoxError::ExtendedLength),
            16..=19 => Ok(usize::from(length)),
            _ => Err(cut_off(BoxPart::Contents, 16)),
        };
        let found = read(&data, 0).map(|found| found.end);
        assert_eq!(found, expected, "XLBox {length}");
    }
}

#[test]
fn length_0_goes_to_the_end() {
    let data = hex("AAAA 00000000 66726565 0102");
    for (end, contents) in [(10, &[][..]), (11, &[1]), (12, &[1, 2])] {
        let found = read(&data[..end], 2).unwrap();
        assert_eq!((found.contents, found.end), (contents, end));
        assert_eq!(found.contents_offset, 10);
    }
}

#[test]
fn what_is_cut_off_and_where() {
    let short = [vec![9; 5], boxed(*b"free", &[1, 2, 3])].concat();
    for end in 0..short.len() {
        let expected = match end {
            0..=8 => cut_off(BoxPart::Length, 5),
            9..=12 => cut_off(BoxPart::Type, 5),
            _ => cut_off(BoxPart::Contents, 13),
        };
        assert_eq!(read(&short[..end], 5), Err(expected), "cut to {end}");
    }
    let long = hex("AAAA 00000001 66726565 0000000000000013 010203");
    for end in 2..long.len() {
        let expected = match end {
            0..=5 => cut_off(BoxPart::Length, 2),
            6..=9 => cut_off(BoxPart::Type, 2),
            10..=17 => cut_off(BoxPart::ExtendedLength, 10),
            _ => cut_off(BoxPart::Contents, 18),
        };
        assert_eq!(read(&long[..end], 2), Err(expected), "cut to {end}");
    }
}

#[test]
fn a_missing_type_is_noticed_before_the_length_is_judged() {
    let data = hex("00000005 667265");
    assert_eq!(read(&data, 0), Err(cut_off(BoxPart::Type, 0)));
}

#[test]
fn positions_outside_the_data() {
    let data = boxed(*b"free", &[]);
    for position in [8, 9, usize::MAX] {
        let reader = BoxReader::at(&data, position);
        assert!(reader.is_at_end());
        let error = cut_off(BoxPart::Length, position);
        assert_eq!(read(&data, position), Err(error));
        assert_eq!(read_cut_off(&data, position), None);
    }
}

#[test]
fn lengths_beyond_32_bits() {
    for length in [
        u64::from(u32::MAX),
        1 << 32,
        (1 << 32) + 8,
        (1 << 32) + 16,
        u64::MAX,
    ] {
        let mut data = hex("00000001 6A703263");
        data.extend(length.to_be_bytes());
        data.push(0xFF);
        let expected = if usize::try_from(length).is_ok() {
            cut_off(BoxPart::Contents, 16)
        } else {
            BoxError::LengthTooLarge
        };
        assert_eq!(read(&data, 0), Err(expected), "XLBox {length}");
        let found = read_cut_off(&data, 0).unwrap();
        assert_eq!((found.contents, found.end), (&[0xFF][..], 17));
    }
}

#[test]
fn cut_off_codestream_with_lbox() {
    let data = [vec![7; 3], boxed(*b"jp2c", &[1, 2, 3])].concat();
    assert_eq!(read_cut_off(&data, 3), None, "complete");
    for end in 0..data.len() {
        let found = read_cut_off(&data[..end], 3);
        if end < 11 {
            assert_eq!(found, None, "cut to {end}");
        } else {
            let found = found.unwrap();
            assert_eq!(found.kind, BoxType::CODESTREAM);
            assert_eq!(found.contents, &data[11..end]);
            assert_eq!((found.contents_offset, found.end), (11, end));
        }
    }
}

#[test]
fn cut_off_codestream_with_xlbox() {
    let data = hex("00000001 6A703263 0000000000000013 010203");
    assert_eq!(read_cut_off(&data, 0), None, "complete");
    for end in 0..data.len() {
        let found = read_cut_off(&data[..end], 0);
        let expected = (end >= 16).then(|| &data[16..end]);
        assert_eq!(found.map(|found| found.contents), expected);
    }
}

#[test]
fn not_a_cut_off_codestream() {
    for text in [
        "00000000 6A703263 0102",
        "00000007 6A703263 0102",
        "00000008 6A703263 0102",
        "00000001 6A703263 000000000000000F",
        "00000001 6A703263 0000000000000010",
        "000000FF 6A703269 0102",
        "00000001 6A703269 00000000000000FF 01",
    ] {
        assert_eq!(read_cut_off(&hex(text), 0), None, "{text}");
    }
}
