// SPDX-License-Identifier: MIT OR Apache-2.0

//! The marker segments of the main header, and SOT and PPT of tile-part
//! headers (T.800 Annex A).
//!
//! Every parser takes the bytes from the length field on, that is, from just
//! after the marker, and tells in [`Parsed::used`] how many of them belong to
//! the segment. SIZ, COD, COC, QCD and QCC end after the last field that is
//! read, whatever their length field says; the others end where it says. The
//! codestream reader checks the lengths of COD and COC.

mod coding;
mod geometry;
mod other;
mod progression;
mod quantization;
mod siz;

pub(crate) use coding::{
    Coc, Cod, CodeBlockStyle, CodingParameters, CodingStyle, Precinct, Transformation,
};
pub(crate) use geometry::{Axis, Rect};
pub(crate) use other::{Crg, Ppm, Rgn, Sot, Uninterpreted};
pub(crate) use progression::{Poc, ProgressionChange, ProgressionChanges, ProgressionOrder};
pub(crate) use quantization::{Qcc, Qcd, Quantization, QuantizationStyle, StepSize, SubBand};
#[cfg(test)]
pub(crate) use siz::Siz;
pub(crate) use siz::{Component, SizStart};

use crate::headers::reader::Reader;

/// SIZ reports the first fault in check order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SegmentError {
    Truncated,
    Dimensions,
    Components,
    TooManyComponents,
    TileOffsets,
    TooManyTiles,
    Cod,
    Coc,
    Qcd,
    Qcc,
    Sot,
    Rgn,
    Poc,
    /// PPT and PPM share this error.
    Ppm,
    Crg,
    Uninterpreted,
    NoSteps,
    TooFewSteps,
    MissingStep,
    DerivedExponent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Parsed<T> {
    pub(crate) segment: T,
    pub(crate) used: usize,
}

fn parse<'a, T>(
    bytes: &'a [u8],
    error: SegmentError,
    read: impl FnOnce(&mut Reader<'a>) -> Option<T>,
) -> Result<Parsed<T>, SegmentError> {
    let mut reader = Reader::new(bytes);
    let segment = read(&mut reader).ok_or(error)?;
    Ok(Parsed {
        segment,
        used: reader.used(),
    })
}

/// The most components that Table A.9 allows.
pub(crate) const MAX_COMPONENTS: u16 = 16_384;

/// How many bytes a component index takes (Tables A.22, A.24, A.31, A.32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexSize {
    One,
    Two,
}

impl IndexSize {
    pub(crate) const fn of(component_count: u16) -> Self {
        if component_count < 257 {
            Self::One
        } else {
            Self::Two
        }
    }

    const fn bytes(self) -> usize {
        match self {
            Self::One => 1,
            Self::Two => 2,
        }
    }
}

fn component_index(reader: &mut Reader<'_>, component_count: u16) -> Option<u16> {
    let index = match IndexSize::of(component_count) {
        IndexSize::One => u16::from(reader.u8()?),
        IndexSize::Two => reader.u16()?,
    };
    (index < component_count).then_some(index)
}
