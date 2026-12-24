// SPDX-License-Identifier: MIT OR Apache-2.0

//! A second reading of segments and boxes, for comparison with the crate.
//!
//! It is simple on purpose: every field is fetched by its position in the
//! input, all arithmetic has 128 bits, everything is copied to a list of
//! numbers, and nothing is taken from the crate but its errors.

use crate::headers::boxes::{BoxError, BoxPart};
use crate::headers::segments::SegmentError;
use std::prelude::rust_2021::*;
use std::vec;

/// The bytes used and all fields as numbers, in the order of the standard.
pub(crate) type Reading = (usize, Vec<u128>);

/// The number in `size` bytes at `at`.
fn number(bytes: &[u8], at: usize, size: usize) -> Option<u128> {
    let mut result = 0;
    for place in at..at + size {
        result = result * 256 + u128::from(*bytes.get(place)?);
    }
    Some(result)
}

fn small(value: u128) -> usize {
    usize::try_from(value).unwrap()
}

/// The smallest number that is `value` or more after multiplying by `step`.
fn divide_up(value: u128, step: u128) -> u128 {
    let below = value / step;
    if below * step < value {
        below + 1
    } else {
        below
    }
}

/// Depth and sign of a sample format.
fn depth(byte: u128) -> Option<[u128; 2]> {
    let bits = byte % 128 + 1;
    (bits <= 38).then_some([bits, byte / 128])
}

/// SIZ. The reading is: `Rsiz`, the eight sizes in the order of the segment,
/// tiles across and down, then depth, sign and separations by component.
pub(crate) fn siz(bytes: &[u8]) -> Result<Reading, SegmentError> {
    use SegmentError::{
        Components, Dimensions, TileOffsets, TooManyComponents, TooManyTiles, Truncated,
    };
    if bytes.len() < 38 {
        return Err(Truncated);
    }
    let get = |at, size| number(bytes, at, size).unwrap();
    let mut fields = vec![get(2, 2)];
    fields.extend((0..8).map(|index| get(4 + 4 * index, 4)));
    let [end_x, end_y, start_x, start_y, tile_x, tile_y, origin_x, origin_y] = fields[1..] else {
        unreachable!()
    };
    let count = get(36, 2);
    if start_x >= end_x || start_y >= end_y {
        return Err(Dimensions);
    }
    if count == 0 {
        return Err(Components);
    }
    if count > 16_384 {
        return Err(TooManyComponents);
    }
    let mut components = Vec::new();
    for index in 0..small(count) {
        let at = 38 + 3 * index;
        let last = number(bytes, at + 2, 1).ok_or(Truncated)?;
        components.extend(depth(get(at, 1)).ok_or(Components)?);
        components.extend([get(at + 1, 1), last]);
    }
    if tile_x == 0 || tile_y == 0 || origin_x >= end_x || origin_y >= end_y {
        return Err(Dimensions);
    }
    if origin_x > start_x || origin_y > start_y {
        return Err(TileOffsets);
    }
    if origin_x + tile_x <= start_x || origin_y + tile_y <= start_y {
        return Err(TileOffsets);
    }
    if components.chunks(4).any(|c| c[2] == 0 || c[3] == 0) {
        return Err(Components);
    }
    let across = divide_up(end_x - origin_x, tile_x);
    let down = divide_up(end_y - origin_y, tile_y);
    if across * down > 65_536 {
        return Err(TooManyTiles);
    }
    fields.extend([across, down]);
    fields.extend(components);
    Ok((38 + 3 * small(count), fields))
}

/// The rectangle of a tile, from a reading of SIZ.
pub(crate) fn tile(siz: &[u128], index: u128) -> [u128; 4] {
    let (across, column, row) = (siz[9], index % siz[9], index / siz[9]);
    assert!(column < across && row < siz[10]);
    [
        (siz[7] + column * siz[5]).max(siz[3]),
        (siz[8] + row * siz[6]).max(siz[4]),
        (siz[7] + (column + 1) * siz[5]).min(siz[1]),
        (siz[8] + (row + 1) * siz[6]).min(siz[2]),
    ]
}

/// The samples of a component in a rectangle.
pub(crate) fn samples([x0, y0, x1, y1]: [u128; 4], x: u128, y: u128) -> [u128; 4] {
    [
        divide_up(x0, x),
        divide_up(y0, y),
        divide_up(x1, x),
        divide_up(y1, y),
    ]
}

/// A component index and its size.
fn component(bytes: &[u8], at: usize, count: u16) -> Option<(u128, usize)> {
    let size = if count < 257 { 1 } else { 2 };
    let index = number(bytes, at, size)?;
    (index < u128::from(count)).then_some((index, size))
}

/// `SPcod` or `SPcoc` at `at`: five fields, then both precinct exponents of
/// each resolution level.
fn parameters(bytes: &[u8], at: usize, style: u128) -> Option<Reading> {
    let get = |offset| number(bytes, at + offset, 1);
    let (levels, xcb, ycb) = (get(0)?, get(1)? + 2, get(2)? + 2);
    let transformation = get(4)?;
    if levels > 32 || xcb > 10 || ycb > 10 || xcb + ycb > 12 || transformation > 1 {
        return None;
    }
    let mut fields = vec![levels, xcb, ycb, get(3)?, transformation];
    if style.is_multiple_of(2) {
        for _ in 0..=levels {
            fields.extend([15, 15]);
        }
        return Some((at + 5, fields));
    }
    for resolution in 0..=small(levels) {
        let byte = get(5 + resolution)?;
        let (x, y) = (byte % 16, byte / 16);
        if resolution > 0 && (x == 0 || y == 0) {
            return None;
        }
        fields.extend([x, y]);
    }
    Some((at + 6 + small(levels), fields))
}

/// COD: `Scod`, progression, layers, transformation, then the parameters.
pub(crate) fn cod(bytes: &[u8]) -> Option<Reading> {
    let style = number(bytes, 2, 1)?;
    let progression = number(bytes, 3, 1)?;
    let layers = number(bytes, 4, 2)?;
    let transformation = number(bytes, 6, 1)?;
    if progression > 4 || layers == 0 || layers > 255 {
        return None;
    }
    let mut fields = vec![style, progression, layers, u128::from(transformation == 1)];
    let (used, parameters) = parameters(bytes, 7, style)?;
    fields.extend(parameters);
    Some((used, fields))
}

/// COC: component, `Scoc`, then the parameters.
pub(crate) fn coc(bytes: &[u8], count: u16) -> Option<Reading> {
    let (component, size) = component(bytes, 2, count)?;
    let style = number(bytes, 2 + size, 1)?;
    let (used, parameters) = parameters(bytes, 3 + size, style)?;
    let mut fields = vec![component, style];
    fields.extend(parameters);
    Some((used, fields))
}

/// The style at `at`, then exponent and mantissa of each step. `left` is what
/// remains of the length after the style.
fn quantization(bytes: &[u8], at: usize, left: u128) -> Option<Reading> {
    let byte = number(bytes, at, 1)?;
    let (style, guard_bits) = (byte % 32, byte / 32);
    let (count, size) = match style {
        0 => (small(left), 1),
        1 => (1, 2),
        2 => (small(left / 2), 2),
        _ => return None,
    };
    let mut fields = vec![style, guard_bits];
    for index in 0..count {
        let value = number(bytes, at + 1 + index * size, size)?;
        if size == 1 {
            fields.extend([value / 8, 0]);
        } else {
            fields.extend([value / 2048, value % 2048]);
        }
    }
    Some((at + 1 + count * size, fields))
}

/// QCD: style, guard bits, steps.
pub(crate) fn qcd(bytes: &[u8]) -> Option<Reading> {
    let length = number(bytes, 0, 2)?;
    if length < 3 {
        return None;
    }
    quantization(bytes, 2, length - 3)
}

/// QCC: component, style, guard bits, steps.
pub(crate) fn qcc(bytes: &[u8], count: u16) -> Option<Reading> {
    let length = number(bytes, 0, 2)?;
    let (component, size) = component(bytes, 2, count)?;
    if small(length) < 3 + size {
        return None;
    }
    let (used, mut fields) = quantization(bytes, 2 + size, length - 3 - size as u128)?;
    fields.insert(0, component);
    Some((used, fields))
}

/// The steps by sub-band from a reading of QCD: for each resolution level 0 to
/// `levels` the steps of its bands, or the fault.
pub(crate) fn steps_by_band(qcd: &[u128], levels: u8) -> Vec<Result<[u128; 2], SegmentError>> {
    let mut signalled = qcd[2..].chunks(2).map(|step| [step[0], step[1]]);
    if qcd[0] != 1 {
        let bands = 1 + 3 * usize::from(levels);
        let next = |_| signalled.next().ok_or(SegmentError::MissingStep);
        return (0..bands).map(next).collect();
    }
    let [exponent, mantissa] = signalled.next().unwrap();
    let mut decompositions = vec![levels];
    for left in (1..=levels).rev() {
        decompositions.extend([left; 3]);
    }
    let step = |decompositions: u8| {
        if exponent < u128::from(levels) {
            return Err(SegmentError::DerivedExponent);
        }
        let exponent = exponent - u128::from(levels) + u128::from(decompositions);
        Ok([exponent, mantissa])
    };
    decompositions.into_iter().map(step).collect()
}

/// RGN: component, style, shift.
pub(crate) fn rgn(bytes: &[u8], count: u16) -> Option<Reading> {
    let (component, size) = component(bytes, 2, count)?;
    let fields = vec![
        component,
        number(bytes, 2 + size, 1)?,
        number(bytes, 3 + size, 1)?,
    ];
    let used = 4 + size;
    (number(bytes, 0, 2)? == used as u128).then_some((used, fields))
}

/// The contents behind a length field, one number for each byte.
pub(crate) fn uninterpreted(bytes: &[u8]) -> Option<Reading> {
    let length = small(number(bytes, 0, 2)?);
    if length < 2 || length > bytes.len() {
        return None;
    }
    let contents = bytes[2..length].iter().map(|&byte| byte.into()).collect();
    Some((length, contents))
}

/// PPM: index and data.
pub(crate) fn ppm(bytes: &[u8]) -> Option<Reading> {
    uninterpreted(bytes).filter(|(used, _)| *used > 2)
}

/// SOT: tile, length, part, number of parts.
pub(crate) fn sot(bytes: &[u8]) -> Option<Reading> {
    let (used, _) = uninterpreted(bytes).filter(|(used, _)| *used == 10)?;
    let field = |(at, size)| number(bytes, at, size);
    let fields: Option<_> = [(2, 2), (4, 4), (8, 1), (9, 1)]
        .map(field)
        .into_iter()
        .collect();
    Some((used, fields?))
}

/// CRG: no fields.
pub(crate) fn crg(bytes: &[u8], count: u16) -> Option<Reading> {
    let (used, _) = uninterpreted(bytes)?;
    (used == 2 + 4 * usize::from(count)).then_some((used, Vec::new()))
}

/// POC: for each change `RSpoc`, `CSpoc`, `LYEpoc`, `REpoc`, `CEpoc`, `Ppoc`.
pub(crate) fn poc(bytes: &[u8], count: u16) -> Option<Reading> {
    let length = small(number(bytes, 0, 2)?);
    let size = if count < 257 { 1 } else { 2 };
    let mut fields = Vec::new();
    let mut at = 2;
    while at < length {
        let mut change = Vec::new();
        for field in [1, size, 2, 1, size, 1] {
            change.push(number(bytes, at, field)?);
            at += field;
        }
        let [rs, cs, layers, re, ce, order] = change[..] else {
            unreachable!()
        };
        if rs >= re || cs >= ce || cs >= count.into() || !(1..256).contains(&layers) || order > 4 {
            return None;
        }
        fields.extend(change);
    }
    (at == length && length > 2).then_some((length, fields))
}

/// Type, start and end of the contents of the box at `start`.
pub(crate) type BoxPlace = (u128, usize, usize);

pub(crate) fn next_box(data: &[u8], start: usize) -> Result<BoxPlace, BoxError> {
    let cut_off = |part, offset| BoxError::CutOff { part, offset };
    let length = number(data, start, 4).ok_or(cut_off(BoxPart::Length, start))?;
    let kind = number(data, start + 4, 4).ok_or(cut_off(BoxPart::Type, start))?;
    let (contents, end) = match length {
        0 => return Ok((kind, start + 8, data.len())),
        1 => {
            let extended = number(data, start + 8, 8);
            let extended = extended.ok_or(cut_off(BoxPart::ExtendedLength, start + 8))?;
            if extended < 16 {
                return Err(BoxError::ExtendedLength);
            }
            if extended >> usize::BITS != 0 {
                return Err(BoxError::LengthTooLarge);
            }
            (start + 16, start as u128 + extended)
        }
        2..=7 => return Err(BoxError::ReservedLength),
        _ => (start + 8, start as u128 + length),
    };
    if end > data.len() as u128 {
        return Err(cut_off(BoxPart::Contents, contents));
    }
    Ok((kind, contents, small(end)))
}

/// The codestream box at `start` if it goes beyond the data.
pub(crate) fn cut_off_codestream(data: &[u8], start: usize) -> Option<BoxPlace> {
    let kind = number(data, start + 4, 4)?;
    let contents = match next_box(data, start) {
        Err(BoxError::LengthTooLarge) => start + 16,
        Err(BoxError::CutOff {
            part: BoxPart::Contents,
            offset,
        }) => offset,
        _ => return None,
    };
    (kind == 0x6A70_3263).then_some((kind, contents, data.len()))
}

/// ftyp: 1 for JPH, 0 for JP2.
pub(crate) fn file_type(bytes: &[u8]) -> Option<Vec<u128>> {
    number(bytes, 4, 4)?;
    let mut places = (0..bytes.len()).step_by(4).filter(|&place| place != 4);
    let found = places.any(|place| number(bytes, place, 4) == Some(0x6A70_6820));
    Some(vec![u128::from(found)])
}

/// ihdr: height, width, components, then depth and sign if they do not vary.
pub(crate) fn image_header(bytes: &[u8]) -> Option<Vec<u128>> {
    number(bytes, 0, 14)?;
    let mut fields = vec![
        number(bytes, 0, 4)?,
        number(bytes, 4, 4)?,
        number(bytes, 8, 2)?,
    ];
    if number(bytes, 11, 1)? != 7 {
        return None;
    }
    let depth_byte = number(bytes, 10, 1)?;
    if depth_byte != 255 {
        fields.extend(depth(depth_byte)?);
    }
    Some(fields)
}

/// bpcc: depth and sign of each component.
pub(crate) fn bits_per_component(bytes: &[u8]) -> Option<Vec<u128>> {
    let mut fields = Vec::new();
    for &byte in bytes {
        fields.extend(depth(byte.into())?);
    }
    (!fields.is_empty()).then_some(fields)
}

/// colr: `METH`, then `EnumCS` and all parameters that are there, or the bytes
/// of the profile.
pub(crate) fn colour_specification(bytes: &[u8]) -> Option<Vec<u128>> {
    number(bytes, 0, 3)?;
    let mut fields = vec![number(bytes, 0, 1)?];
    match fields[0] {
        1 => {
            let colour = number(bytes, 3, 4)?;
            let gaps = [2, 5, 6, 7, 8, 10];
            if colour > 26 || gaps.contains(&colour) {
                return None;
            }
            fields.push(colour);
            if colour == 14 {
                fields.extend((0..7).map_while(|index| number(bytes, 7 + 4 * index, 4)));
            }
        }
        2 => fields.extend(bytes[3..].iter().map(|&byte| u128::from(byte))),
        _ => {}
    }
    Some(fields)
}

/// pclr: rows, columns, depth and sign by column, all values.
pub(crate) fn palette(bytes: &[u8]) -> Option<Vec<u128>> {
    let (rows, columns) = (number(bytes, 0, 2)?, number(bytes, 2, 1)?);
    if rows == 0 || columns == 0 {
        return None;
    }
    let mut fields = vec![rows, columns];
    let mut at = 3;
    let mut sizes = Vec::new();
    for _ in 0..columns {
        let [bits, sign] = depth(number(bytes, at, 1)?)?;
        fields.extend([bits, sign]);
        sizes.push(small(divide_up(bits, 8)));
        at += 1;
    }
    for _ in 0..rows {
        for &size in &sizes {
            fields.push(number(bytes, at, size)?);
            at += size;
        }
    }
    Some(fields)
}

/// cmap: the three fields of each channel.
pub(crate) fn component_mapping(bytes: &[u8]) -> Option<Vec<u128>> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut fields = Vec::new();
    for at in (0..bytes.len()).step_by(4) {
        fields.push(number(bytes, at, 2)?);
        fields.push(number(bytes, at + 2, 1)?);
        fields.push(number(bytes, at + 3, 1)?);
    }
    Some(fields)
}

/// cdef: the three fields of each definition.
pub(crate) fn channel_definition(bytes: &[u8]) -> Option<Vec<u128>> {
    let count = small(number(bytes, 0, 2)?);
    let fields: Option<Vec<_>> = (0..3 * count)
        .map(|field| number(bytes, 2 + 2 * field, 2))
        .collect();
    fields.filter(|fields| !fields.is_empty())
}
