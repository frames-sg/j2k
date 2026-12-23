// SPDX-License-Identifier: MIT OR Apache-2.0

//! Progression orders and POC, progression order change (T.800 clause A.6.6).

use super::{parse, IndexSize, Parsed, SegmentError};
use crate::headers::reader::Reader;
use crate::headers::view::View;

/// The order of packets in the codestream (Table A.16). The names give the
/// loops from the outside in: layer, resolution level, component, position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ProgressionOrder {
    /// 0: layer, resolution level, component, position.
    Lrcp = 0,
    /// 1: resolution level, layer, component, position.
    Rlcp = 1,
    /// 2: resolution level, position, component, layer.
    Rpcl = 2,
    /// 3: position, component, resolution level, layer.
    Pcrl = 3,
    /// 4: component, position, resolution level, layer.
    Cprl = 4,
}

impl ProgressionOrder {
    pub(super) const fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::Lrcp),
            1 => Some(Self::Rlcp),
            2 => Some(Self::Rpcl),
            3 => Some(Self::Pcrl),
            4 => Some(Self::Cprl),
            _ => None,
        }
    }
}

/// Reads a number of layers: 16 bits, but only 1 to 255 are accepted.
pub(super) fn layer_count(field: [u8; 2]) -> Option<u8> {
    match field {
        [0, count] if count > 0 => Some(count),
        _ => None,
    }
}

/// Progression order change (Table A.32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Poc<'a> {
    /// The progressions in the order in which they apply. There is at least
    /// one.
    pub(crate) changes: ProgressionChanges<'a>,
}

impl<'a> Poc<'a> {
    /// Reads the segment of an image with `component_count` (`Csiz`)
    /// components.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Poc`] if `Lpoc` does not stand for a positive number of
    /// whole progressions or goes beyond the data, or if a progression is not
    /// valid. A `CEpoc` of 0 is not taken as 256.
    pub(crate) fn parse(
        bytes: &'a [u8],
        component_count: u16,
    ) -> Result<Parsed<Self>, SegmentError> {
        parse(bytes, SegmentError::Poc, |reader| {
            let length = usize::from(reader.u16()?);
            let records = reader.take(length.checked_sub(2)?)?;
            let changes = ProgressionChanges::new(records, component_count)?;
            Some(Self { changes })
        })
    }
}

/// One progression of a [`Poc`]. Starts are inclusive and ends exclusive;
/// layers always start at 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProgressionChange {
    /// `RSpoc`: the first resolution level.
    pub(crate) resolution_start: u8,
    /// `REpoc`: the end of the resolution levels, above the start. It can be
    /// above the number of levels.
    pub(crate) resolution_end: u8,
    /// `CSpoc`: the first component, which exists.
    pub(crate) component_start: u16,
    /// `CEpoc`: the end of the components, above the start. It can be above
    /// the number of components.
    pub(crate) component_end: u16,
    /// `LYEpoc`: the end of the layers, 1 to 255.
    pub(crate) layer_end: u8,
    /// `Ppoc`: the order of the packets.
    pub(crate) order: ProgressionOrder,
}

impl ProgressionChange {
    /// The record of an image with less than 257 components.
    fn from_short([rs, cs, layer0, layer1, re, ce, order]: [u8; 7]) -> Option<Self> {
        Self::from_long([rs, 0, cs, layer0, layer1, re, 0, ce, order])
    }

    fn from_long([rs, cs0, cs1, layer0, layer1, re, ce0, ce1, order]: [u8; 9]) -> Option<Self> {
        let change = Self {
            resolution_start: rs,
            resolution_end: re,
            component_start: u16::from_be_bytes([cs0, cs1]),
            component_end: u16::from_be_bytes([ce0, ce1]),
            layer_end: layer_count([layer0, layer1])?,
            order: ProgressionOrder::from_byte(order)?,
        };
        let ordered = change.resolution_start < change.resolution_end
            && change.component_start < change.component_end;
        ordered.then_some(change)
    }
}

/// The progressions of a [`Poc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProgressionChanges<'a> {
    records: Records<'a>,
}

/// The records by the size of their component indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Records<'a> {
    Short(&'a [[u8; 7]]),
    Long(&'a [[u8; 9]]),
}

impl<'a> ProgressionChanges<'a> {
    fn new(bytes: &'a [u8], component_count: u16) -> Option<Self> {
        let records = match IndexSize::of(component_count) {
            IndexSize::One => Records::Short(whole_records(bytes)?),
            IndexSize::Two => Records::Long(whole_records(bytes)?),
        };
        let changes = Self { records };
        let valid = (0..changes.len()).all(|index| {
            changes
                .get(index)
                .is_some_and(|change| change.component_start < component_count)
        });
        (valid && !changes.is_empty()).then_some(changes)
    }
}

/// `bytes` as records of `N` bytes, if nothing is left over.
fn whole_records<const N: usize>(bytes: &[u8]) -> Option<&[[u8; N]]> {
    let (records, left_over) = bytes.as_chunks();
    left_over.is_empty().then_some(records)
}

impl View for ProgressionChanges<'_> {
    type Item = ProgressionChange;

    fn len(&self) -> usize {
        match self.records {
            Records::Short(records) => records.len(),
            Records::Long(records) => records.len(),
        }
    }

    fn get(&self, index: usize) -> Option<ProgressionChange> {
        match self.records {
            Records::Short(records) => ProgressionChange::from_short(*records.get(index)?),
            Records::Long(records) => ProgressionChange::from_long(*records.get(index)?),
        }
    }
}

/// Reads a progression order.
pub(super) fn progression_order(reader: &mut Reader<'_>) -> Option<ProgressionOrder> {
    reader.u8().and_then(ProgressionOrder::from_byte)
}
