// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Palette box (T.800 I.5.3.4) as the decoder keeps it.

use alloc::vec::Vec;

use crate::error::Result;
use crate::headers::boxes::Palette;
use crate::headers::{BitDepth, View};
use crate::jp2::{allocation::Jp2AllocationBudget, Jp2BoxContents};

#[derive(Debug)]
pub(crate) struct PaletteTable {
    pub(crate) entries: Vec<Vec<u64>>,
    pub(crate) column_depths: Vec<BitDepth>,
}

impl PaletteTable {
    pub(crate) fn value(&self, entry: usize, column: usize) -> Option<u64> {
        self.entries.get(entry)?.get(column).copied()
    }
}

/// Keep the palette of the box, in place of that of an earlier one.
pub(super) fn parse(
    boxes: &mut Jp2BoxContents,
    contents: &[u8],
    budget: &mut Jp2AllocationBudget,
) -> Result<()> {
    let palette = Palette::parse(contents)?;
    let columns = budget.try_copy_view(palette.columns, "JP2 palette columns")?;
    let mut entries = budget.try_vec(palette.entries.len(), "JP2 palette rows")?;
    for entry in palette.entries.iter() {
        let mut row = budget.try_vec(columns.len(), "JP2 palette entries")?;
        row.extend(entry.values());
        entries.push(row);
    }

    let Some(old) = boxes.palette.replace(PaletteTable {
        entries,
        column_depths: columns,
    }) else {
        return Ok(());
    };
    budget.release_vec(&old.column_depths)?;
    for row in &old.entries {
        budget.release_vec(row)?;
    }
    budget.release_vec(&old.entries)
}
