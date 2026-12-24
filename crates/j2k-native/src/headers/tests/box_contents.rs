// SPDX-License-Identifier: MIT OR Apache-2.0

//! The contents of the boxes of clauses I.5.1 to I.5.3.6.

use crate::headers::boxes::{
    check_signature, Association, BitsPerComponent, BoxError, ChannelDefinition,
    ChannelDefinitions, ChannelKind, ChannelMapping, ChannelMappings, CieLab, ColourMethod,
    ColourSpecification, EnumeratedColour, FileFormat, IccProfile, ImageHeader, MappingKind,
    Palette,
};
use crate::headers::{BitDepth, View};
use std::prelude::rust_2021::*;
use std::vec;

use crate::headers::tests::support::hex;

#[test]
fn signature() {
    assert_eq!(check_signature(&hex("0D0A870A")), Ok(()));
    for text in ["", "0D0A87", "0D0A870A00", "0D0A070A", "0A0A870A"] {
        let result = check_signature(&hex(text));
        assert_eq!(result, Err(BoxError::Signature), "{text}");
    }
}

#[test]
fn file_type() {
    use FileFormat::{Jp2, Jph};
    for (contents, expected) in [
        (&b"jp2 \0\0\0\0jp2 "[..], Ok(Jp2)),
        (b"jp2 \0\0\0\0", Ok(Jp2)),
        (b"jph \0\0\0\0", Ok(Jph)),
        (b"jph \0\0\0\x01jp2 ", Ok(Jph)),
        (b"jp2 \0\0\0\0jp2 jph ", Ok(Jph)),
        (b"jp2 \0\0\0\0jph \0", Ok(Jph)),
        // The minor version, an incomplete entry, and one across two entries.
        (b"jp2 jph jp2 ", Ok(Jp2)),
        (b"jp2 \0\0\0\0jph", Ok(Jp2)),
        (b"jp2 \0\0\0\0  jph   ", Ok(Jp2)),
        (b"JPH \0\0\0\0", Ok(Jp2)),
        (b"jph \0\0\0", Err(BoxError::FileType)),
        (b"", Err(BoxError::FileType)),
    ] {
        assert_eq!(FileFormat::parse(contents), expected, "{contents:?}");
    }
}

#[test]
fn image_header() {
    let bytes = hex("00000100 00000200 0003 87 07 00 00");
    let header = ImageHeader::parse(&bytes).unwrap();
    assert_eq!((header.height, header.width), (256, 512));
    assert_eq!(header.component_count, 3);
    let depth = BitDepth {
        bits: 8,
        signed: true,
    };
    assert_eq!(header.depth, Some(depth));
    for cut in 0..bytes.len() {
        let result = ImageHeader::parse(&bytes[..cut]);
        assert_eq!(result, Err(BoxError::ImageHeader));
    }
    let longer = [&bytes[..], &[1, 2]].concat();
    assert_eq!(ImageHeader::parse(&longer), Ok(header));
}

#[test]
fn image_header_limits() {
    for byte in 0..=255_u8 {
        let with = |place: usize| {
            let mut bytes = hex("00000000 00000000 0000 07 07 00 00");
            bytes[place] = byte;
            ImageHeader::parse(&bytes)
        };
        let depth = match byte % 128 {
            _ if byte == 255 => Ok(None),
            depth @ 0..=37 => Ok(Some((depth + 1, byte >= 128))),
            _ => Err(BoxError::ImageHeader),
        };
        let found = with(10).map(|header| header.depth.map(|d| (d.bits, d.signed)));
        assert_eq!(found, depth, "BPC {byte}");
        assert_eq!(with(11).is_ok(), byte == 7, "C {byte}");
        assert!(with(12).is_ok(), "UnkC {byte}");
        assert!(with(13).is_ok(), "IPR {byte}");
    }
}

#[test]
fn bits_per_component() {
    let bytes = hex("07 8B 25");
    let depths = BitsPerComponent::parse(&bytes).unwrap().depths;
    let depths: Vec<_> = depths.iter().map(|d| (d.bits, d.signed)).collect();
    assert_eq!(depths, [(8, false), (12, true), (38, false)]);
    for text in ["", "26", "FF", "07 A6", "26 07"] {
        let bytes = hex(text);
        let result = BitsPerComponent::parse(&bytes);
        assert_eq!(result, Err(BoxError::BitsPerComponent), "{text}");
    }
}

fn colour_method(contents: &[u8]) -> Result<ColourMethod<'_>, BoxError> {
    ColourSpecification::parse(contents).map(|colour| colour.method)
}

#[test]
fn enumerated_colours() {
    use EnumeratedColour as Colour;
    let known = [
        (12, Colour::Cmyk),
        (14, Colour::CieLab(CieLab::default())),
        (16, Colour::Srgb),
        (17, Colour::Greyscale),
        (18, Colour::Sycc),
        (20, Colour::ESrgb),
        (21, Colour::RommRgb),
    ];
    let unsupported = [0, 1, 3, 4, 9, 11, 13, 15, 19, 22, 23, 24, 25, 26];
    for number in (0..300).chain([1 << 24, 16 << 24, u32::MAX]) {
        let contents = [&[1, 0, 0][..], &number.to_be_bytes()].concat();
        let expected = known
            .iter()
            .find(|(known, _)| *known == number)
            .map(|(_, colour)| *colour)
            .or(unsupported
                .contains(&number)
                .then_some(Colour::Unsupported(number)))
            .map(ColourMethod::Enumerated)
            .ok_or(BoxError::ColourSpecification);
        let found = colour_method(&contents);
        assert_eq!(found, expected, "EnumCS {number}");
        if let Ok(ColourMethod::Enumerated(colour)) = found {
            assert_eq!(colour.number(), number);
        }
    }
}

#[test]
fn colour_specification_that_is_cut_off() {
    let bytes = hex("01 00 00 00000010");
    for cut in 0..bytes.len() {
        let result = ColourSpecification::parse(&bytes[..cut]);
        assert_eq!(result, Err(BoxError::ColourSpecification));
    }
    let longer = [&bytes[..], &[1, 2, 3, 4, 5]].concat();
    let srgb = ColourMethod::Enumerated(EnumeratedColour::Srgb);
    assert_eq!(colour_method(&longer), Ok(srgb));
}

#[test]
fn cie_lab_parameters() {
    let mut contents = hex("01 00 00 0000000E");
    contents.extend((1..=7_u32).flat_map(u32::to_be_bytes));
    contents.extend([0xAA; 5]);
    for cut in 7..=contents.len() {
        let is_there = |number: u32| (cut - 7 >= 4 * number as usize).then_some(number);
        let expected = CieLab {
            range_l: is_there(1),
            offset_l: is_there(2),
            range_a: is_there(3),
            offset_a: is_there(4),
            range_b: is_there(5),
            offset_b: is_there(6),
            illuminant: is_there(7),
        };
        let method = ColourMethod::Enumerated(EnumeratedColour::CieLab(expected));
        assert_eq!(colour_method(&contents[..cut]), Ok(method), "cut to {cut}");
    }
}

#[test]
fn other_colour_methods() {
    let bytes = hex("02 FF 03 0102");
    let profile = ColourSpecification::parse(&bytes).unwrap();
    assert_eq!((profile.precedence, profile.approximation), (-1, 3));
    assert_eq!(profile.method, ColourMethod::Icc(IccProfile(&[1, 2])));
    let empty = colour_method(&[2, 0, 0]);
    assert_eq!(empty, Ok(ColourMethod::Icc(IccProfile(&[]))));
    for method in (0..=255).filter(|method| ![1, 2].contains(method)) {
        for contents in [&[method, 0, 0][..], &[method, 0, 0, 9]] {
            let found = colour_method(contents);
            assert_eq!(found, Ok(ColourMethod::Unknown(method)));
        }
    }
}

#[test]
fn icc_colour_spaces() {
    let count = |signature: &[u8]| {
        let profile = [&[0; 16], signature].concat();
        IccProfile(&profile).component_count()
    };
    for (signatures, expected) in [
        (&["GRAY", "1CLR"][..], Some(1)),
        (
            &[
                "XYZ ", "Lab ", "Luv ", "YCbr", "Yxy ", "LMS ", "RGB ", "HSV ", "HLS ", "CMY ",
                "3CLR",
            ],
            Some(3),
        ),
        (&["CMYK", "4CLR"], Some(4)),
        (&["2CLR", "5CLR", "rgb ", "RGB\0", "YCbC", "RGB", ""], None),
    ] {
        for signature in signatures {
            assert_eq!(count(signature.as_bytes()), expected, "{signature}");
        }
    }
    assert_eq!(count(&0x4C4D_5320_u32.to_be_bytes()), Some(3));
    assert_eq!(count(b"RGB XYZ "), Some(3));
    assert_eq!(IccProfile(b"RGB ").component_count(), None);
}

fn palette_rows(palette: Palette<'_>) -> Vec<Vec<u64>> {
    let entries = palette.entries.iter();
    entries.map(|entry| entry.values().collect()).collect()
}

#[test]
fn palette() {
    // Two entries of three columns: 8 bits, 10 bits and 38 bits signed.
    let bytes = hex("0002 03 07 09 A5 \
         01 0203 0405060708 \
         FF FFFF FFFFFFFFFF");
    let palette = Palette::parse(&bytes).unwrap();
    let columns: Vec<_> = palette.columns.iter().map(|c| (c.bits, c.signed)).collect();
    assert_eq!(columns, [(8, false), (10, false), (38, true)]);
    assert_eq!(palette.entries.len(), 2);
    assert_eq!(
        palette_rows(palette),
        [
            [0x01, 0x0203, 0x04_0506_0708],
            [0xFF, 0xFFFF, 0xFF_FFFF_FFFF],
        ]
    );
    assert_eq!(palette.entries.get(2), None);
    assert_eq!(palette.entries.get(usize::MAX), None);
    let mut values = palette.entries.get(1).unwrap().values();
    assert_eq!(values.len(), 3);
    values.next();
    assert_eq!(values.len(), 2);

    for cut in 0..bytes.len() {
        let result = Palette::parse(&bytes[..cut]);
        assert_eq!(result, Err(BoxError::Palette), "cut to {cut}");
    }
    let longer = [&bytes[..], &[1, 2, 3]].concat();
    assert_eq!(Palette::parse(&longer), Ok(palette));
}

#[test]
fn palette_value_sizes() {
    for bits in 1..=38_u8 {
        let size = usize::from(bits).div_ceil(8);
        let mut bytes = vec![0, 1, 1, bits - 1];
        bytes.extend(vec![0x80; size]);
        assert!(Palette::parse(&bytes).is_ok(), "{bits} bits");
        bytes.pop();
        assert!(Palette::parse(&bytes).is_err(), "{bits} bits");
    }
}

#[test]
fn palette_limits() {
    let is_valid = |text: &str| Palette::parse(&hex(text)).is_ok();
    assert!(is_valid("0001 01 07 00"));
    assert!(!is_valid("0000 01 07 00"));
    assert!(!is_valid("0001 00 07 00"));
    assert!(!is_valid("0001 01 26 0000000000"));
    assert!(!is_valid("0001 02 07 FF 0000000000"));
    // More entries than the standard allows, and the largest palette.
    let mut bytes = hex("FFFF FF");
    bytes.extend([0x25; 255]);
    let size = 65_535 * 255 * 5;
    if cfg!(miri) {
        assert!(Palette::parse(&bytes).is_err());
        return;
    }
    bytes.resize(bytes.len() + size, 1);
    let palette = Palette::parse(&bytes).unwrap();
    assert_eq!(palette.entries.len(), 65_535);
    let last = palette.entries.get(65_534).unwrap();
    assert!(last.values().eq([0x01_0101_0101; 255]));
    bytes.pop();
    assert_eq!(Palette::parse(&bytes), Err(BoxError::Palette));
}

#[test]
fn component_mapping() {
    let bytes = hex("0000 00 00  0102 01 02  FFFF 02 FF");
    let mappings = ChannelMappings::parse(&bytes).unwrap();
    let mapping = |component, kind, palette_column| ChannelMapping {
        component,
        kind,
        palette_column,
    };
    assert_eq!(
        mappings.iter().collect::<Vec<_>>(),
        [
            mapping(0, MappingKind::Direct, 0),
            mapping(258, MappingKind::Palette, 2),
            mapping(65_535, MappingKind::Unknown(2), 255),
        ]
    );
    for cut in 0..bytes.len() {
        let found = ChannelMappings::parse(&bytes[..cut]).map(|mappings| mappings.len());
        let expected = match cut {
            4 | 8 => Ok(cut / 4),
            _ => Err(BoxError::ComponentMapping),
        };
        assert_eq!(found, expected, "cut to {cut}");
    }
}

#[test]
fn channel_definition() {
    let bytes = hex("0005  0000 0000 0001  0001 0001 0000  0002 0002 FFFE \
         0003 FFFF FFFF  FFFF 0003 0002");
    let definitions = ChannelDefinitions::parse(&bytes).unwrap();
    let definition = |channel, kind, association| ChannelDefinition {
        channel,
        kind,
        association,
    };
    let colour = |number: u16| Association::Colour(number.try_into().unwrap());
    assert_eq!(
        definitions.iter().collect::<Vec<_>>(),
        [
            definition(0, ChannelKind::Colour, colour(1)),
            definition(1, ChannelKind::Opacity, Association::WholeImage),
            definition(2, ChannelKind::PremultipliedOpacity, colour(65_534)),
            definition(3, ChannelKind::Unspecified, Association::Unspecified),
            definition(65_535, ChannelKind::Unknown(3), colour(2)),
        ]
    );
    for cut in 0..bytes.len() {
        let result = ChannelDefinitions::parse(&bytes[..cut]);
        assert_eq!(result, Err(BoxError::ChannelDefinition), "cut to {cut}");
    }
    let longer = [&bytes[..], &[1, 2, 3, 4, 5, 6, 7]].concat();
    assert_eq!(ChannelDefinitions::parse(&longer), Ok(definitions));
    let none = hex("0000 0000 0000 0001");
    assert_eq!(
        ChannelDefinitions::parse(&none),
        Err(BoxError::ChannelDefinition)
    );
}
