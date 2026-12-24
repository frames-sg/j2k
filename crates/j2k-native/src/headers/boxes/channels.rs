// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Component Mapping box and the Channel Definition box (T.800 clauses
//! I.5.3.5 and I.5.3.6).

use core::num::NonZeroU16;

use super::BoxError;
use crate::headers::reader::Reader;
use crate::headers::view::View;

/// Component Mapping box (Table I.15): for each channel, where it comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChannelMappings<'a> {
    records: &'a [[u8; 4]],
}

impl<'a> ChannelMappings<'a> {
    /// Reads the contents of the box. There is at least one channel.
    ///
    /// # Errors
    ///
    /// [`BoxError::ComponentMapping`] if the box is empty or its length is not
    /// a multiple of 4.
    pub(crate) fn parse(contents: &'a [u8]) -> Result<Self, BoxError> {
        match contents.as_chunks() {
            ([], _) | (_, [_, ..]) => Err(BoxError::ComponentMapping),
            (records, []) => Ok(Self { records }),
        }
    }
}

impl View for ChannelMappings<'_> {
    type Item = ChannelMapping;

    fn len(&self) -> usize {
        self.records.len()
    }

    fn get(&self, channel: usize) -> Option<ChannelMapping> {
        let mut record = Reader::new(self.records.get(channel)?);
        Some(ChannelMapping {
            component: record.u16()?,
            kind: MappingKind::from_byte(record.u8()?),
            palette_column: record.u8()?,
        })
    }
}

/// Where a channel comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChannelMapping {
    /// `CMP`: the component, not checked.
    pub(crate) component: u16,
    /// `MTYP`: how the component becomes the channel.
    pub(crate) kind: MappingKind,
    /// `PCOL`: the palette column, not checked. It has a meaning only for
    /// [`MappingKind::Palette`].
    pub(crate) palette_column: u8,
}

/// `MTYP` (Table I.14).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum MappingKind {
    /// 0: the channel is the component.
    Direct,
    /// 1: the component is an index into the palette.
    Palette,
    /// A reserved value.
    Unknown(u8),
}

impl MappingKind {
    const fn from_byte(byte: u8) -> Self {
        match byte {
            0 => Self::Direct,
            1 => Self::Palette,
            other => Self::Unknown(other),
        }
    }
}

/// Channel Definition box (Table I.19): what the channels mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChannelDefinitions<'a> {
    records: &'a [[u8; 6]],
}

impl<'a> ChannelDefinitions<'a> {
    /// Reads the contents of the box. There is at least one definition. Bytes
    /// after the last one are ignored.
    ///
    /// # Errors
    ///
    /// [`BoxError::ChannelDefinition`] if `N` is 0 or the data end early.
    pub(crate) fn parse(contents: &'a [u8]) -> Result<Self, BoxError> {
        Self::read(&mut Reader::new(contents)).ok_or(BoxError::ChannelDefinition)
    }

    fn read(reader: &mut Reader<'a>) -> Option<Self> {
        let count = usize::from(NonZeroU16::new(reader.u16()?)?.get());
        let (present, _) = reader.rest().as_chunks();
        let records = present.get(..count)?;
        Some(Self { records })
    }
}

impl View for ChannelDefinitions<'_> {
    type Item = ChannelDefinition;

    fn len(&self) -> usize {
        self.records.len()
    }

    fn get(&self, index: usize) -> Option<ChannelDefinition> {
        let &[cn_high, cn_low, typ_high, typ_low, asoc_high, asoc_low] = self.records.get(index)?;
        Some(ChannelDefinition {
            channel: u16::from_be_bytes([cn_high, cn_low]),
            kind: ChannelKind::from_number(u16::from_be_bytes([typ_high, typ_low])),
            association: Association::from_number(u16::from_be_bytes([asoc_high, asoc_low])),
        })
    }
}

/// What a channel means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChannelDefinition {
    /// `Cn`: the channel, not checked.
    pub(crate) channel: u16,
    /// `Typ`: what the samples are.
    pub(crate) kind: ChannelKind,
    /// `Asoc`: the colour that the channel belongs to.
    pub(crate) association: Association,
}

/// `Typ` (Table I.16).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ChannelKind {
    /// 0: colour samples.
    Colour,
    /// 1: opacity.
    Opacity,
    /// 2: opacity that the colour samples are already multiplied by.
    PremultipliedOpacity,
    /// 65535: not specified.
    Unspecified,
    /// A reserved value.
    Unknown(u16),
}

impl ChannelKind {
    const fn from_number(number: u16) -> Self {
        match number {
            0 => Self::Colour,
            1 => Self::Opacity,
            2 => Self::PremultipliedOpacity,
            0xFFFF => Self::Unspecified,
            other => Self::Unknown(other),
        }
    }
}

/// `Asoc` (Table I.17).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Association {
    /// 0: the image as a whole.
    WholeImage,
    /// 1 to 65534: a colour, numbered from 1 as in Table I.18.
    Colour(NonZeroU16),
    /// 65535: no particular colour.
    Unspecified,
}

impl Association {
    const fn from_number(number: u16) -> Self {
        match NonZeroU16::new(number) {
            None => Self::WholeImage,
            Some(NonZeroU16::MAX) => Self::Unspecified,
            Some(colour) => Self::Colour(colour),
        }
    }
}
