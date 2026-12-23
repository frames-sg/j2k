// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Component Mapping box (T.800 I.5.3.5) as the decoder keeps it.

use alloc::vec::Vec;

use crate::error::Result;
use crate::headers::boxes::ChannelMappings;
use crate::jp2::{allocation::Jp2AllocationBudget, Jp2BoxContents};

pub(crate) use crate::headers::boxes::{ChannelMapping, MappingKind};

/// The Component Mapping box.
#[derive(Debug)]
pub(crate) struct ComponentMappingTable {
    pub(crate) mappings: Vec<ChannelMapping>,
}

/// Keep the mappings of the box, in place of those of an earlier one.
pub(super) fn parse(
    boxes: &mut Jp2BoxContents,
    contents: &[u8],
    budget: &mut Jp2AllocationBudget,
) -> Result<()> {
    let entries =
        budget.try_copy_view(ChannelMappings::parse(contents)?, "JP2 component mappings")?;
    let replaced = boxes
        .component_mapping
        .replace(ComponentMappingTable { mappings: entries });
    replaced.map_or(Ok(()), |old| budget.release_vec(&old.mappings))
}
