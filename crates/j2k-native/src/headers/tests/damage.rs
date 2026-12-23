// SPDX-License-Identifier: MIT OR Apache-2.0

//! Valid input that is damaged at random: nothing may panic, and the crate and
//! the second reading in `naive` must agree on every field and every fault.

use std::fmt::Debug;
use std::prelude::rust_2021::*;
use std::vec;

use crate::headers::boxes::{
    Association, BitsPerComponent, BoxError, BoxReader, ChannelDefinitions, ChannelKind,
    ChannelMappings, CieLab, ColourMethod, ColourSpecification, EnumeratedColour, FileFormat,
    ImageHeader, Jp2Box, MappingKind, Palette,
};
use crate::headers::segments::{
    Coc, Cod, CodingParameters, Crg, Parsed, Poc, Ppm, Qcc, Qcd, Quantization, Rect, Rgn,
    SegmentError, Siz, Sot, SubBand, Uninterpreted,
};
use crate::headers::{BitDepth, View};

use crate::headers::tests::naive::{self, Reading};
use crate::headers::tests::support::{boxed, hex, rounds, Random};

/// Values at which fields change their meaning.
const EDGES: [u8; 16] = [
    0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 32, 33, 0x7F, 0x80, 0xFE, 0xFF,
];

/// Changes a few things in a copy of `valid`.
fn damage(random: &mut Random, valid: &[u8]) -> Vec<u8> {
    let mut bytes = valid.to_vec();
    for _ in 0..random.below(4) {
        let at = random.below(bytes.len() + 1);
        if at == bytes.len() {
            let more = random.below(9);
            bytes.extend((0..more).map(|_| random.byte()));
            continue;
        }
        match random.below(9) {
            0 => bytes[at] = random.byte(),
            1 | 2 => bytes[at] = random.pick(&EDGES),
            3 => bytes[at] ^= 1 << random.below(8),
            4 => bytes[at] = bytes[at].wrapping_add(1),
            5 => bytes[at] = bytes[at].wrapping_sub(1),
            6 => bytes.truncate(at),
            7 => bytes.insert(at, random.pick(&EDGES)),
            _ => {
                bytes.remove(at);
            }
        }
    }
    bytes
}

/// Damages the examples again and again. `check` compares one input and tells
/// whether it is still valid. A good share must be valid and a good share not,
/// or the test would show little.
fn run(count: usize, examples: &[Vec<u8>], check: impl Fn(&mut Random, &[u8]) -> bool) {
    let mut random = Random(examples.len() as u64);
    for example in examples {
        assert!(check(&mut random, example), "not valid: {example:02X?}");
        for cut in 0..example.len().min(300) {
            check(&mut random, &example[..cut]);
        }
    }
    let count = rounds(count);
    let mut valid = 0;
    for _ in 0..count {
        let example = random.below(examples.len());
        let bytes = damage(&mut random, &examples[example]);
        valid += usize::from(check(&mut random, &bytes));
    }
    assert!(valid > count / 10, "{valid} of {count} are valid");
    assert!(valid < count * 19 / 20, "{valid} of {count} are valid");
}

/// Compares a segment with its second reading, all of whose faults are `error`.
fn same<T>(
    parsed: Result<Parsed<T>, SegmentError>,
    fields: impl Fn(&T) -> Vec<u128>,
    expected: Option<Reading>,
    error: SegmentError,
    bytes: &[u8],
) -> bool {
    let found = parsed.map(|parsed| (parsed.used, fields(&parsed.segment)));
    assert_eq!(found, expected.ok_or(error), "{bytes:02X?}");
    found.is_ok()
}

/// A number of components that suits the examples most of the time.
fn component_count(random: &mut Random, usual: u16) -> u16 {
    match random.below(10) {
        0 => random.pick(&[0, 1, 2, 255, 256, 257, 16_384]),
        _ => usual,
    }
}

fn depth_fields(depth: BitDepth) -> [u128; 2] {
    [depth.bits.into(), depth.signed.into()]
}

fn siz_fields(siz: &Siz<'_>) -> Vec<u128> {
    let (area, size, origin) = (siz.image_area(), siz.tile_size(), siz.tile_origin());
    let mut fields: Vec<u128> = [
        u32::from(siz.capabilities()),
        area.x1,
        area.y1,
        area.x0,
        area.y0,
        size.0.get(),
        size.1.get(),
        origin.0,
        origin.1,
        siz.tiles_across(),
        siz.tiles_down(),
    ]
    .map(u128::from)
    .to_vec();
    for component in siz.components().iter() {
        fields.extend(depth_fields(component.depth));
        fields.push(component.separation_x.get().into());
        fields.push(component.separation_y.get().into());
    }
    fields
}

fn corners(rect: Rect) -> [u128; 4] {
    [rect.x0, rect.y0, rect.x1, rect.y1].map(u128::from)
}

/// Compares some tiles, and one component in each of them.
fn check_tiles(random: &mut Random, siz: &Siz<'_>, fields: &[u128]) {
    let last = siz.tile_count() - 1;
    let any = u32::try_from(random.below(65_536)).unwrap();
    for index in [0, last, any % (last + 1)] {
        let tile = siz.tile(index).unwrap();
        let expected = naive::tile(fields, index.into());
        assert_eq!(corners(tile), expected);
        let component = random.below(siz.components().len());
        let [x, y] = [fields[13 + 4 * component], fields[14 + 4 * component]];
        let samples = siz.components().get(component).unwrap().samples(tile);
        assert_eq!(corners(samples), naive::samples(expected, x, y));
    }
    for index in [last + 1, any + last + 1, u32::MAX] {
        assert_eq!(siz.tile(index), None);
    }
}

#[test]
fn siz() {
    let one_component = hex("0029 0000 00000009 00000007 00000000 00000000 \
         00000009 00000007 00000000 00000000 0001 07 01 01");
    let tiled = hex("002F 4000 00000200 00000100 00000010 00000008 \
         00000080 00000040 0000000C 00000004 0003 070101 870202 25FF03");
    let far = hex("002C 0000 FFFFFFFF FFFFFFFE FFFFFF00 FFFFFFFD \
         FFFFFFFF 00FFFFFF 00000001 FF000001 0002 070101 070201");
    let mut many = hex("0338 0000 00010000 00000001 00000000 00000000 \
         00000001 00000001 00000000 00000000 0101");
    many.extend([7, 1, 1].repeat(257));
    run(
        150_000,
        &[one_component, tiled, far, many],
        |random, bytes| {
            let expected = naive::siz(bytes);
            let found = Siz::parse(bytes);
            let reading = found.map(|siz| (siz.used, siz_fields(&siz.segment)));
            assert_eq!(reading, expected, "{bytes:02X?}");
            if let (Ok(siz), Ok((_, fields))) = (found, reading) {
                check_tiles(random, &siz.segment, &fields);
            }
            found.is_ok()
        },
    );
}

fn parameter_fields(parameters: &CodingParameters<'_>) -> Vec<u128> {
    let mut fields: Vec<u128> = [
        parameters.levels,
        parameters.code_block_width_exponent,
        parameters.code_block_height_exponent,
        parameters.code_block_style.0,
        parameters.transformation as u8,
    ]
    .map(u128::from)
    .to_vec();
    for precinct in parameters.precincts.iter() {
        fields.push(precinct.width_exponent.into());
        fields.push(precinct.height_exponent.into());
    }
    fields
}

#[test]
fn cod() {
    let examples = [
        hex("000C 00 01 0003 01 05 04 03 00 01"),
        hex("000F 07 04 00FF 00 02 04 04 21 00 00 87 1F"),
    ];
    let fields = |cod: &Cod<'_>| {
        let mut fields = vec![
            cod.style.0.into(),
            cod.progression as u128,
            cod.layers.into(),
            cod.component_transformation.into(),
        ];
        fields.extend(parameter_fields(&cod.parameters));
        fields
    };
    run(300_000, &examples, |_, bytes| {
        let expected = naive::cod(bytes);
        same(
            Cod::parse(bytes),
            fields,
            expected,
            SegmentError::Cod,
            bytes,
        )
    });
}

#[test]
fn coc() {
    let fields = |coc: &Coc<'_>| {
        let mut fields = vec![coc.component.into(), coc.style.0.into()];
        fields.extend(parameter_fields(&coc.parameters));
        fields
    };
    for (count, example) in [
        (3, "000C 02 01 02 04 04 00 01 11 77 88"),
        (300, "000A 0102 00 03 04 04 08 00"),
    ] {
        run(150_000, &[hex(example)], |random, bytes| {
            let count = if bytes == hex(example) {
                count
            } else {
                component_count(random, count)
            };
            let expected = naive::coc(bytes, count);
            let found = Coc::parse(bytes, count);
            same(found, fields, expected, SegmentError::Coc, bytes)
        });
    }
}

fn quantization_fields(quantization: &Quantization<'_>) -> Vec<u128> {
    let mut fields = vec![
        quantization.style() as u128,
        quantization.guard_bits().into(),
    ];
    for step in quantization.steps().iter() {
        fields.push(step.exponent.into());
        fields.push(step.mantissa.into());
    }
    fields
}

/// Compares the lookup by sub-band and the check against the levels.
fn check_steps(quantization: &Quantization<'_>, levels: u8) {
    let expected = naive::steps_by_band(&quantization_fields(quantization), levels);
    let (style, steps) = (quantization.style(), quantization.steps());
    let mut bands = vec![SubBand::Ll];
    for resolution in 1..=levels {
        bands.push(SubBand::Hl(resolution));
        bands.push(SubBand::Lh(resolution));
        bands.push(SubBand::Hh(resolution));
    }
    let found: Vec<_> = bands
        .into_iter()
        .map(|band| style.step(band, levels, |index| steps.get(index)))
        .map(|step| step.map(|step| [step.exponent.into(), step.mantissa.into()]))
        .collect();
    assert_eq!(found, expected);
    let missing = found.contains(&Err(SegmentError::MissingStep));
    let expected = match (missing, steps.is_empty()) {
        (_, true) => Err(SegmentError::NoSteps),
        (true, false) => Err(SegmentError::TooFewSteps),
        (false, false) => Ok(()),
    };
    assert_eq!(style.check_levels(steps.len(), levels), expected);
}

fn random_levels(random: &mut Random) -> u8 {
    random.pick(&[0, 1, 2, 3, 5, 8, 13, 30, 31, 32])
}

#[test]
fn qcd() {
    let examples = [
        hex("0007 40 48 50 57 F8"),
        hex("0005 21 6F12"),
        hex("0011 E2 0800 07FF FFFF 8001 1234 5678 9ABC"),
    ];
    run(300_000, &examples, |random, bytes| {
        let found = Qcd::parse(bytes);
        if let Ok(qcd) = found {
            check_steps(&qcd.segment.quantization, random_levels(random));
        }
        let fields = |qcd: &Qcd<'_>| quantization_fields(&qcd.quantization);
        let expected = naive::qcd(bytes);
        same(found, fields, expected, SegmentError::Qcd, bytes)
    });
}

#[test]
fn qcc() {
    let fields = |qcc: &Qcc<'_>| {
        let mut fields = vec![qcc.component.into()];
        fields.extend(quantization_fields(&qcc.quantization));
        fields
    };
    let short = ["0008 05 40 48 50 57 F8", "0006 02 21 6F12"].map(hex);
    let long = ["000A 0100 42 4801 5002", "0007 0101 01 F8FF"].map(hex);
    for (count, examples) in [(6, short), (258, long)] {
        run(150_000, &examples, |random, bytes| {
            let count = if examples.iter().any(|example| example == bytes) {
                count
            } else {
                component_count(random, count)
            };
            let expected = naive::qcc(bytes, count);
            let found = Qcc::parse(bytes, count);
            same(found, fields, expected, SegmentError::Qcc, bytes)
        });
    }
}

#[test]
fn poc() {
    let fields = |poc: &Poc<'_>| {
        let change_fields = poc.changes.iter().map(|change| {
            [
                change.resolution_start.into(),
                change.component_start,
                change.layer_end.into(),
                change.resolution_end.into(),
                change.component_end,
                change.order as u16,
            ]
        });
        change_fields.flatten().map(u128::from).collect()
    };
    for (count, example) in [
        (3, "0010 00 00 0001 03 02 00 01 01 00FF FF FF 04"),
        (300, "0014 00 0100 0002 21 0101 03 01 0000 0001 02 0100 01"),
    ] {
        run(150_000, &[hex(example)], |random, bytes| {
            let count = if bytes == hex(example) {
                count
            } else {
                component_count(random, count)
            };
            let expected = naive::poc(bytes, count);
            let found = Poc::parse(bytes, count);
            same(found, fields, expected, SegmentError::Poc, bytes)
        });
    }
}

#[test]
fn short_segments() {
    let example = [hex("0008 01 00 00 01 02 03 04 05")];
    run(150_000, &example, |_, bytes| {
        let bytes_of = |slice: &[u8]| slice.iter().map(|&byte| byte.into()).collect();
        let expected = naive::uninterpreted(bytes);
        let found = Uninterpreted::parse(bytes);
        let error = SegmentError::Uninterpreted;
        let fields = |segment: &Uninterpreted<'_>| bytes_of(segment.contents);
        let valid = same(found, fields, expected, error, bytes);

        let fields = |ppm: &Ppm<'_>| {
            let mut fields = vec![ppm.index.into()];
            fields.extend(ppm.data.iter().map(|&byte| u128::from(byte)));
            fields
        };
        let expected = naive::ppm(bytes);
        same(
            Ppm::parse(bytes),
            fields,
            expected,
            SegmentError::Ppm,
            bytes,
        );

        for count in 0..4 {
            let expected = naive::crg(bytes, count);
            let found = Crg::parse(bytes, count);
            same(found, |_| Vec::new(), expected, SegmentError::Crg, bytes);
        }
        valid
    });
    run(100_000, &[hex("000A 0001 00001234 00 01")], |_, bytes| {
        let fields = |sot: &Sot| {
            let parts = [sot.part, sot.part_count].map(u128::from);
            vec![sot.tile.into(), sot.length.into(), parts[0], parts[1]]
        };
        let expected = naive::sot(bytes);
        same(
            Sot::parse(bytes),
            fields,
            expected,
            SegmentError::Sot,
            bytes,
        )
    });
    for (count, example) in [(3, hex("0005 02 00 0B")), (300, hex("0006 0100 01 0B"))] {
        run(100_000, &[example], |_, bytes| {
            let fields = |rgn: &Rgn| {
                let [style, shift] = [rgn.style, rgn.shift].map(u128::from);
                vec![rgn.component.into(), style, shift]
            };
            let expected = naive::rgn(bytes, count);
            let found = Rgn::parse(bytes, count);
            same(found, fields, expected, SegmentError::Rgn, bytes)
        });
    }
}

fn place(found: Jp2Box<'_>) -> naive::BoxPlace {
    let kind = u32::from_be_bytes(found.kind.0);
    (kind.into(), found.contents_offset, found.end)
}

#[test]
fn box_structure() {
    let boxes = [
        hex("0000000C 6A502020 0D0A870A"),
        boxed(*b"ftyp", b"jp2 \0\0\0\0jp2 "),
        hex("00000001 6A703263 0000000000000014 FF4F FF51"),
        hex("00000000 6A703263 FF4F"),
    ];
    // One that is cut off is only read by the second function.
    let cut_off = [boxes[0].clone(), hex("000000FF 6A703263 FF4F")].concat();
    run(200_000, &[boxes.concat(), cut_off], |_, bytes| {
        let mut reader = BoxReader::new(bytes);
        loop {
            let start = reader.position();
            let mut other = reader;
            let found = other.next_cut_off_codestream();
            let expected = naive::cut_off_codestream(bytes, start);
            assert_eq!(found.map(place), expected, "{bytes:02X?}");
            assert_eq!(other.position(), expected.map_or(start, |found| found.2));

            let result = reader.next_box();
            let expected = naive::next_box(bytes, start);
            assert_eq!(result.map(place), expected, "{bytes:02X?}");
            let end = expected.map_or(start, |found| found.2);
            assert_eq!(reader.position(), end);
            match result {
                Ok(found) => assert_eq!(found.contents, &bytes[found.contents_offset..end]),
                Err(_) => return other.position() > start,
            }
            if reader.is_at_end() {
                return true;
            }
        }
    });
}

/// Compares the contents of a box with their second reading.
fn same_box<T: Debug>(
    parsed: Result<T, BoxError>,
    fields: impl Fn(&T) -> Vec<u128>,
    expected: Option<Vec<u128>>,
    error: BoxError,
) -> bool {
    let valid = parsed.is_ok();
    assert_eq!(parsed.map(|parsed| fields(&parsed)), expected.ok_or(error));
    valid
}

#[test]
fn simple_boxes() {
    let file_types = [b"jp2 \0\0\0\0jp2 jph ".to_vec(), b"jph \0\0\0\0".to_vec()];
    run(150_000, &file_types, |_, bytes| {
        let fields = |format: &FileFormat| vec![u128::from(*format == FileFormat::Jph)];
        let expected = naive::file_type(bytes);
        same_box(
            FileFormat::parse(bytes),
            fields,
            expected,
            BoxError::FileType,
        )
    });
    let headers = [hex("00000100 00000200 0003 87 07 00 00")];
    run(150_000, &headers, |_, bytes| {
        let fields = |header: &ImageHeader| {
            let count = u32::from(header.component_count);
            let mut fields = [header.height, header.width, count]
                .map(u128::from)
                .to_vec();
            fields.extend(header.depth.into_iter().flat_map(depth_fields));
            fields
        };
        let expected = naive::image_header(bytes);
        let found = ImageHeader::parse(bytes);
        same_box(found, fields, expected, BoxError::ImageHeader)
    });
    run(150_000, &[hex("07 8B 25")], |_, bytes| {
        let fields = |found: &BitsPerComponent<'_>| {
            let depths = found.depths.iter();
            depths.flat_map(depth_fields).collect()
        };
        let expected = naive::bits_per_component(bytes);
        let found = BitsPerComponent::parse(bytes);
        same_box(found, fields, expected, BoxError::BitsPerComponent)
    });
}

fn enumerated_fields(colour: EnumeratedColour) -> Vec<u128> {
    let number = match colour {
        EnumeratedColour::Cmyk => 12,
        EnumeratedColour::CieLab(parameters) => return cie_lab_fields(parameters),
        EnumeratedColour::Srgb => 16,
        EnumeratedColour::Greyscale => 17,
        EnumeratedColour::Sycc => 18,
        EnumeratedColour::ESrgb => 20,
        EnumeratedColour::RommRgb => 21,
        EnumeratedColour::Unsupported(number) => {
            assert!(![12, 14, 16, 17, 18, 20, 21].contains(&number));
            number
        }
    };
    vec![1, number.into()]
}

fn cie_lab_fields(parameters: CieLab) -> Vec<u128> {
    let all = [
        parameters.range_l,
        parameters.offset_l,
        parameters.range_a,
        parameters.offset_a,
        parameters.range_b,
        parameters.offset_b,
        parameters.illuminant,
    ];
    let present = all.iter().take_while(|field| field.is_some()).count();
    assert!(all[present..].iter().all(Option::is_none));
    let present = all.into_iter().flatten().map(u128::from);
    [1, 14].into_iter().chain(present).collect()
}

#[test]
fn colour_specification() {
    let examples = [
        hex("01 00 00 00000010"),
        hex("01 00 00 0000000E 00000064 00000000 000000AA 00000080 000000C8 00000060 00443530"),
        hex("02 00 00 01020304"),
        hex("05 00 00"),
    ];
    let fields = |colour: &ColourSpecification<'_>| match colour.method {
        ColourMethod::Enumerated(colour) => enumerated_fields(colour),
        ColourMethod::Icc(profile) => {
            let bytes = profile.0.iter().map(|&byte| u128::from(byte));
            core::iter::once(2).chain(bytes).collect()
        }
        ColourMethod::Unknown(method) => vec![method.into()],
    };
    run(300_000, &examples, |_, bytes| {
        let expected = naive::colour_specification(bytes);
        let found = ColourSpecification::parse(bytes);
        same_box(found, fields, expected, BoxError::ColourSpecification)
    });
}

#[test]
fn palette() {
    let examples = [
        hex("0002 03 07 09 A5 01 0203 0405060708 FF FFFF FFFFFFFFFF"),
        hex("0004 01 07 01 02 03 04"),
        hex("0003 02 0F 00 0102 03 0405 06 0708 09"),
    ];
    let fields = |palette: &Palette<'_>| {
        let counts = [palette.entries.len(), palette.columns.len()];
        let mut fields = counts.map(|count| count as u128).to_vec();
        fields.extend(palette.columns.iter().flat_map(depth_fields));
        for entry in palette.entries.iter() {
            assert_eq!(entry.values().len(), palette.columns.len());
            fields.extend(entry.values().map(u128::from));
        }
        fields
    };
    run(200_000, &examples, |_, bytes| {
        let expected = naive::palette(bytes);
        same_box(Palette::parse(bytes), fields, expected, BoxError::Palette)
    });
}

#[test]
fn channels() {
    let mappings = [hex("0000 00 00 0102 01 02 FFFF 02 FF"), hex("0000 01 00")];
    run(150_000, &mappings, |_, bytes| {
        let fields = |mappings: &ChannelMappings<'_>| {
            let one = |mapping: crate::headers::boxes::ChannelMapping| {
                let kind = match mapping.kind {
                    MappingKind::Direct => 0,
                    MappingKind::Palette => 1,
                    MappingKind::Unknown(kind) => kind,
                };
                [
                    mapping.component,
                    kind.into(),
                    mapping.palette_column.into(),
                ]
            };
            mappings.iter().flat_map(one).map(u128::from).collect()
        };
        let expected = naive::component_mapping(bytes);
        let found = ChannelMappings::parse(bytes);
        same_box(found, fields, expected, BoxError::ComponentMapping)
    });
    let definitions = [hex("0003 0000 0000 0001 0001 0001 0000 0002 FFFF FFFF")];
    run(150_000, &definitions, |_, bytes| {
        let fields = |definitions: &ChannelDefinitions<'_>| {
            let one = |definition: crate::headers::boxes::ChannelDefinition| {
                let kind = match definition.kind {
                    ChannelKind::Colour => 0,
                    ChannelKind::Opacity => 1,
                    ChannelKind::PremultipliedOpacity => 2,
                    ChannelKind::Unspecified => 65_535,
                    ChannelKind::Unknown(kind) => kind,
                };
                let association = match definition.association {
                    Association::WholeImage => 0,
                    Association::Colour(colour) => colour.get(),
                    Association::Unspecified => 65_535,
                };
                [definition.channel, kind, association]
            };
            definitions.iter().flat_map(one).map(u128::from).collect()
        };
        let expected = naive::channel_definition(bytes);
        let found = ChannelDefinitions::parse(bytes);
        same_box(found, fields, expected, BoxError::ChannelDefinition)
    });
}
