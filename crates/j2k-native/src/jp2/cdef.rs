// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Channel Definition box (T.800 I.5.3.6) as the decoder keeps it.

use alloc::vec::Vec;

use crate::error::Result;
use crate::headers::boxes::ChannelDefinitions;
use crate::jp2::{allocation::Jp2AllocationBudget, Jp2BoxContents};

pub(crate) use crate::headers::boxes::{Association, ChannelDefinition, ChannelKind};

/// The Channel Definition box.
#[derive(Debug)]
pub(crate) struct ChannelDefinitionTable {
    pub(crate) definitions: Vec<ChannelDefinition>,
}

/// Keep the definitions of the box, in place of those of an earlier one.
pub(super) fn parse(
    boxes: &mut Jp2BoxContents,
    contents: &[u8],
    budget: &mut Jp2AllocationBudget,
) -> Result<()> {
    let channel_definitions = budget.try_copy_view(
        ChannelDefinitions::parse(contents)?,
        "JP2 channel definitions",
    )?;
    let replaced = boxes.channel_definitions.replace(ChannelDefinitionTable {
        definitions: channel_definitions,
    });
    replaced.map_or(Ok(()), |old| budget.release_vec(&old.definitions))
}
