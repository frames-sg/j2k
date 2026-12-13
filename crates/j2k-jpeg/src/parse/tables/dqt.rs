// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::JpegError;
use crate::parse::allocation::ParsedMetadataBudget;

use super::definitions::{for_each_dqt_definition, quant_values, TableKey};
use super::QuantTables;

/// Defines each quantization table of a DQT payload, validated by
/// [`for_each_dqt_definition`].
pub(crate) fn parse_dqt(
    payload: &[u8],
    payload_offset: usize,
    tables: &mut QuantTables,
    budget: &mut ParsedMetadataBudget,
) -> Result<(), JpegError> {
    for_each_dqt_definition(payload, payload_offset, |definition| {
        let TableKey::Quant(id) = definition.key else {
            return Err(JpegError::InternalInvariant {
                reason: "DQT walk produced a Huffman table definition",
            });
        };
        tables.define(usize::from(id), quant_values(definition.bytes), budget)
    })
}
