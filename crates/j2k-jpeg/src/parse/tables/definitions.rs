// SPDX-License-Identifier: MIT OR Apache-2.0

//! Allocation-free walk over the table definitions of one DQT or DHT
//! segment. The decoder (`parse_dqt`, `parse_dht`) and TIFF table
//! normalization read segments through it, so both accept and reject the
//! same segments with the same errors.

use crate::error::{JpegError, TableKind};

/// Largest table identifier (`Tq`, `Th`): four slots per table kind.
const MAX_TABLE_ID: u8 = 3;
/// Largest Huffman table class (`Tc`): 0 is DC, 1 is AC.
const MAX_HUFFMAN_CLASS: u8 = 1;

/// Which table slot a definition fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TableKey {
    Quant(u8),
    HuffmanDc(u8),
    HuffmanAc(u8),
}

impl TableKey {
    pub(crate) const fn table_kind(self) -> TableKind {
        match self {
            Self::Quant(_) => TableKind::Quant,
            Self::HuffmanDc(_) => TableKind::HuffmanDc,
            Self::HuffmanAc(_) => TableKind::HuffmanAc,
        }
    }

    pub(crate) const fn id(self) -> u8 {
        match self {
            Self::Quant(id) | Self::HuffmanDc(id) | Self::HuffmanAc(id) => id,
        }
    }
}

/// One validated table definition: its slot, the absolute offset of its
/// selector byte, and its bytes from the selector through its last value.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TableDefinition<'a> {
    pub(crate) key: TableKey,
    pub(crate) offset: usize,
    pub(crate) bytes: &'a [u8],
}

/// Visits each definition of the DQT or DHT segment `marker` whose payload
/// starts at absolute offset `payload_offset`. A segment with no definitions
/// is valid, as libjpeg-turbo reads it.
pub(crate) fn for_each_table_definition<'a>(
    marker: u8,
    payload: &'a [u8],
    payload_offset: usize,
    visit: impl FnMut(TableDefinition<'a>) -> Result<(), JpegError>,
) -> Result<(), JpegError> {
    match marker {
        0xdb => for_each_dqt_definition(payload, payload_offset, visit),
        0xc4 => for_each_dht_definition(payload, payload_offset, visit),
        _ => Err(JpegError::InternalInvariant {
            reason: "non-table marker reached JPEG table definition parser",
        }),
    }
}

/// Visits each quantization table of a DQT payload (T.81 B.2.4.1): a
/// `Pq`/`Tq` byte, then 64 values of 8 bits (`Pq` 0) or 16 bits (`Pq` 1).
/// Every value must be nonzero.
pub(crate) fn for_each_dqt_definition<'a>(
    payload: &'a [u8],
    payload_offset: usize,
    mut visit: impl FnMut(TableDefinition<'a>) -> Result<(), JpegError>,
) -> Result<(), JpegError> {
    let mut position = 0usize;
    while position < payload.len() {
        let selector = payload[position];
        let precision = selector >> 4;
        let id = selector & 0x0f;
        if id > MAX_TABLE_ID {
            return Err(invalid_table_segment(
                payload_offset + position,
                0xdb,
                payload.len(),
            ));
        }
        let value_bytes = match precision {
            0 => 1usize,
            1 => 2,
            _ => return Err(JpegError::UnsupportedBitDepth { depth: precision }),
        };
        let end = position + 1 + 64 * value_bytes;
        if end > payload.len() {
            return Err(JpegError::Truncated {
                offset: payload_offset + end,
                expected: end - payload.len(),
            });
        }
        let values = &payload[position + 1..end];
        let zero = if value_bytes == 1 {
            memchr::memchr(0, values)
        } else {
            let (words, _) = values.as_chunks::<2>();
            words.iter().position(|&word| word == [0, 0])
        };
        if let Some(coefficient) = zero {
            return Err(JpegError::InvalidQuantizationValue {
                offset: payload_offset + position + 1 + coefficient * value_bytes,
                table: id,
                coefficient: u8::try_from(coefficient).unwrap_or(u8::MAX),
            });
        }
        visit(TableDefinition {
            key: TableKey::Quant(id),
            offset: payload_offset + position,
            bytes: &payload[position..end],
        })?;
        position = end;
    }
    Ok(())
}

/// The 64 quantization values of a definition [`for_each_dqt_definition`]
/// validated, in the zigzag order they are stored in.
pub(crate) fn quant_values(definition: &[u8]) -> [u16; 64] {
    let mut values = [0u16; 64];
    let wide = definition[0] >> 4 == 1;
    for (k, value) in values.iter_mut().enumerate() {
        *value = if wide {
            u16::from_be_bytes([definition[1 + 2 * k], definition[2 + 2 * k]])
        } else {
            u16::from(definition[1 + k])
        };
    }
    values
}

/// Visits each Huffman table of a DHT payload (T.81 B.2.4.2): a `Tc`/`Th`
/// byte, 16 code counts, then as many values as the counts sum to, at most
/// 256.
pub(crate) fn for_each_dht_definition<'a>(
    payload: &'a [u8],
    payload_offset: usize,
    mut visit: impl FnMut(TableDefinition<'a>) -> Result<(), JpegError>,
) -> Result<(), JpegError> {
    let mut position = 0usize;
    while position < payload.len() {
        let counts_end = position + 17;
        if counts_end > payload.len() {
            return Err(JpegError::Truncated {
                offset: payload_offset + counts_end,
                expected: counts_end - payload.len(),
            });
        }
        let selector = payload[position];
        let class = selector >> 4;
        let id = selector & 0x0f;
        if class > MAX_HUFFMAN_CLASS || id > MAX_TABLE_ID {
            return Err(invalid_table_segment(
                payload_offset + position,
                0xc4,
                payload.len(),
            ));
        }
        let value_count = payload[position + 1..counts_end]
            .iter()
            .map(|&count| usize::from(count))
            .sum::<usize>();
        if value_count > 256 {
            return Err(invalid_table_segment(
                payload_offset + position + 1,
                0xc4,
                payload.len(),
            ));
        }
        let end = counts_end + value_count;
        if end > payload.len() {
            return Err(JpegError::Truncated {
                offset: payload_offset + end,
                expected: end - payload.len(),
            });
        }
        let key = if class == 0 {
            TableKey::HuffmanDc(id)
        } else {
            TableKey::HuffmanAc(id)
        };
        visit(TableDefinition {
            key,
            offset: payload_offset + position,
            bytes: &payload[position..end],
        })?;
        position = end;
    }
    Ok(())
}

fn invalid_table_segment(offset: usize, marker: u8, payload_len: usize) -> JpegError {
    JpegError::InvalidSegmentLength {
        offset,
        marker,
        length: u16::try_from(payload_len.saturating_add(2)).unwrap_or(u16::MAX),
    }
}
