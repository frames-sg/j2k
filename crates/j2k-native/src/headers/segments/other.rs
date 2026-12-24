// SPDX-License-Identifier: MIT OR Apache-2.0

//! The segments with little or nothing to read: SOT, RGN, PPM, CRG and the
//! rest.

use super::{component_index, parse, IndexSize, Parsed, SegmentError};
use crate::headers::reader::Reader;

/// Start of tile-part (T.800 clause A.4.2, Table A.5). No value is checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sot {
    /// `Isot`: the tile.
    pub(crate) tile: u16,
    /// `Psot`: the bytes from the SOT marker to the end of the tile-part. 0 if
    /// the tile-part goes to the end of the codestream.
    pub(crate) length: u32,
    /// `TPsot`: the place of the tile-part among those of its tile, from 0.
    pub(crate) part: u8,
    /// `TNsot`: the number of tile-parts of the tile. 0 if this tile-part does
    /// not say it (Table A.6).
    pub(crate) part_count: u8,
}

impl Sot {
    /// Reads the segment.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Sot`] if `Lsot` is not 10 or the data end early.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Parsed<Self>, SegmentError> {
        parse(bytes, SegmentError::Sot, |reader| {
            if reader.u16()? != 10 {
                return None;
            }
            Some(Self {
                tile: reader.u16()?,
                length: reader.u32()?,
                part: reader.u8()?,
                part_count: reader.u8()?,
            })
        })
    }
}

/// Region of interest (T.800 clause A.6.3, Table A.24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rgn {
    /// `Crgn`: the component, which exists.
    pub(crate) component: u16,
    /// `Srgn`: 0 for the implicit region of Table A.25. Other values are not
    /// refused.
    pub(crate) style: u8,
    /// `SPrgn`: how far the region is shifted up.
    pub(crate) shift: u8,
}

impl Rgn {
    /// Reads the segment of an image with `component_count` (`Csiz`)
    /// components.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Rgn`] if `Lrgn` is not the length of these fields, the
    /// data end early or the component does not exist.
    pub(crate) fn parse(bytes: &[u8], component_count: u16) -> Result<Parsed<Self>, SegmentError> {
        parse(bytes, SegmentError::Rgn, |reader| {
            let length = usize::from(reader.u16()?);
            if length != 4 + IndexSize::of(component_count).bytes() {
                return None;
            }
            Some(Self {
                component: component_index(reader, component_count)?,
                style: reader.u8()?,
                shift: reader.u8()?,
            })
        })
    }
}

/// Packed packet headers, main header (T.800 clause A.7.4, Table A.38).
///
/// PPT, the packed packet headers of a tile-part (clause A.7.5, Table A.39), has
/// the same layout and can be read with this type too: `Zppt`, then `Ippt`,
/// which has no lengths in it. A fault is [`SegmentError::Ppm`] there as well.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ppm<'a> {
    /// `Zppm`: the place of this segment among all PPM segments of the header.
    pub(crate) index: u8,
    /// The `Nppm` and `Ippm` fields. They can start in the middle of a series
    /// that an earlier segment began.
    pub(crate) data: &'a [u8],
}

impl<'a> Ppm<'a> {
    /// Reads the segment.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Ppm`] if `Lppm` is below 3 or goes beyond the data.
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Parsed<Self>, SegmentError> {
        parse(bytes, SegmentError::Ppm, |reader| {
            let (&index, data) = contents(reader)?.split_first()?;
            Some(Self { index, data })
        })
    }
}

/// Component registration (T.800 clause A.9.1). The offsets do not matter for
/// decoding, so only the length is checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Crg;

impl Crg {
    /// Skips the segment of an image with `component_count` (`Csiz`)
    /// components.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Crg`] if `Lcrg` does not stand for one pair of offsets
    /// for each component or goes beyond the data.
    pub(crate) fn parse(bytes: &[u8], component_count: u16) -> Result<Parsed<Self>, SegmentError> {
        parse(bytes, SegmentError::Crg, |reader| {
            let offsets = contents(reader)?;
            let wanted = usize::from(component_count).checked_mul(4)?;
            (offsets.len() == wanted).then_some(Self)
        })
    }
}

/// A segment that is not looked into, such as COM, TLM, PLM, CAP
/// or PRF, or one whose marker is not known (T.800 clause A.1).
///
/// Not for the markers `FF30` to `FF3F`: no length follows them (Table A.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Uninterpreted<'a> {
    /// Everything after the length field.
    pub(crate) contents: &'a [u8],
}

impl<'a> Uninterpreted<'a> {
    /// Reads the segment.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Uninterpreted`] if the length is below 2 or goes beyond
    /// the data.
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Parsed<Self>, SegmentError> {
        parse(bytes, SegmentError::Uninterpreted, |reader| {
            let contents = contents(reader)?;
            Some(Self { contents })
        })
    }
}

/// Reads the length field and takes the bytes that it stands for.
fn contents<'a>(reader: &mut Reader<'a>) -> Option<&'a [u8]> {
    let length = usize::from(reader.u16()?);
    reader.take(length.checked_sub(2)?)
}
