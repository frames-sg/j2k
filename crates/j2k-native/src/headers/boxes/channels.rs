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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChannelMapping {
    /// `CMP`: the component, not checked.
    pub(crate) component: u16,
    pub(crate) kind: MappingKind,
    /// `PCOL`: the palette column, not checked. It has a meaning only for
    /// [`MappingKind::Palette`].
    pub(crate) palette_column: u8,
}

/// `MTYP` (Table I.14).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum MappingKind {
    Direct,
    Palette,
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
    /// There is at least one definition. Bytes after the last one are ignored.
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChannelDefinition {
    /// `Cn`: the channel, not checked.
    pub(crate) channel: u16,
    pub(crate) kind: ChannelKind,
    pub(crate) association: Association,
}

/// `Typ` (Table I.16).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ChannelKind {
    Colour,
    Opacity,
    PremultipliedOpacity,
    Unspecified,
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
    WholeImage,
    /// 1 to 65534: a colour, numbered from 1 as in Table I.18.
    Colour(NonZeroU16),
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
