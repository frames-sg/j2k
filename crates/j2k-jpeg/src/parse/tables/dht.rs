// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::JpegError;
use crate::parse::allocation::ParsedMetadataBudget;

use super::definitions::{for_each_dht_definition, TableKey};
use super::{HuffmanTables, HuffmanValues, RawHuffmanTable};

/// Defines each Huffman table of a DHT payload, validated by
/// [`for_each_dht_definition`].
pub(crate) fn parse_dht(
    payload: &[u8],
    payload_offset: usize,
    tables: &mut HuffmanTables,
    budget: &mut ParsedMetadataBudget,
) -> Result<(), JpegError> {
    for_each_dht_definition(payload, payload_offset, |definition| {
        let (class, id) = match definition.key {
            TableKey::HuffmanDc(id) => (0, id),
            TableKey::HuffmanAc(id) => (1, id),
            TableKey::Quant(_) => {
                return Err(JpegError::InternalInvariant {
                    reason: "DHT walk produced a quantization table definition",
                });
            }
        };
        let mut bits = [0u8; 16];
        bits.copy_from_slice(&definition.bytes[1..17]);
        let values = HuffmanValues::from_slice(&definition.bytes[17..]);
        tables.define(
            class,
            usize::from(id),
            RawHuffmanTable { bits, values },
            budget,
        )
    })
}
