// SPDX-License-Identifier: MIT OR Apache-2.0

//! Prepared progressive decode metadata and checked table access.

use alloc::vec::Vec;

use crate::allocation::{checked_add_allocation_bytes, checked_allocation_bytes};
use crate::entropy::huffman::{PreparedHuffmanTableId, PreparedHuffmanTables, RawHuffmanDecoder};
use crate::error::JpegError;
use crate::info::{ColorSpace, SamplingFactors};
use crate::parse::tables::HuffmanTableRole;

#[derive(Debug, Clone)]
pub(crate) struct PreparedProgressiveComponentPlan {
    pub(crate) h: u8,
    pub(crate) v: u8,
    pub(crate) output_index: usize,
    pub(crate) quant: [u16; 64],
    pub(crate) block_cols: u32,
    pub(crate) block_rows: u32,
    pub(crate) sample_width: u32,
    pub(crate) sample_height: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedProgressiveScanComponent {
    pub(crate) component_index: usize,
    pub(crate) dc_table: Option<PreparedHuffmanTableId>,
    pub(crate) ac_table: Option<PreparedHuffmanTableId>,
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedProgressiveScan {
    pub(crate) component_start: usize,
    pub(crate) component_len: usize,
    pub(crate) ss: u8,
    pub(crate) se: u8,
    pub(crate) ah: u8,
    pub(crate) al: u8,
    pub(crate) entropy_offset: usize,
    /// Absolute parser-recorded entropy boundary; code zero denotes EOF.
    pub(crate) terminal_offset: usize,
    pub(crate) terminal_code: u8,
    pub(crate) restart_interval: Option<u16>,
}

#[derive(Debug)]
pub(crate) struct PreparedProgressivePlan {
    pub(crate) components: Vec<PreparedProgressiveComponentPlan>,
    pub(crate) scan_components: Vec<PreparedProgressiveScanComponent>,
    pub(crate) scans: Vec<PreparedProgressiveScan>,
    pub(crate) huffman_tables: PreparedHuffmanTables,
    pub(crate) sampling: SamplingFactors,
    pub(crate) color_space: ColorSpace,
    pub(crate) dimensions: (u32, u32),
    pub(crate) mcu_cols: u32,
    pub(crate) mcu_rows: u32,
    pub(crate) scratch_bytes: usize,
}

impl PreparedProgressivePlan {
    pub(crate) fn retained_allocation_bytes(&self) -> Result<usize, JpegError> {
        let component_bytes = checked_allocation_bytes::<PreparedProgressiveComponentPlan>(
            self.components.capacity(),
        )?;
        let scan_component_bytes = checked_allocation_bytes::<PreparedProgressiveScanComponent>(
            self.scan_components.capacity(),
        )?;
        let scan_bytes =
            checked_allocation_bytes::<PreparedProgressiveScan>(self.scans.capacity())?;
        let mut total = checked_add_allocation_bytes(component_bytes, scan_component_bytes)?;
        total = checked_add_allocation_bytes(total, scan_bytes)?;
        checked_add_allocation_bytes(total, self.huffman_tables.retained_allocation_bytes()?)
    }

    pub(super) fn scan_components(
        &self,
        scan: &PreparedProgressiveScan,
    ) -> Result<&[PreparedProgressiveScanComponent], JpegError> {
        let end = scan.component_start.checked_add(scan.component_len).ok_or(
            JpegError::InternalInvariant {
                reason: "progressive scan-component range overflow",
            },
        )?;
        self.scan_components
            .get(scan.component_start..end)
            .ok_or(JpegError::InternalInvariant {
                reason: "progressive scan-component range is outside the prepared plan",
            })
    }

    pub(super) fn dc_table(
        &self,
        id: Option<PreparedHuffmanTableId>,
    ) -> Result<RawHuffmanDecoder<'_>, JpegError> {
        self.huffman_tables.get_raw(
            id.ok_or(JpegError::InternalInvariant {
                reason: "progressive scan references a missing prepared Huffman table",
            })?,
            HuffmanTableRole::Dc,
        )
    }

    pub(super) fn ac_table(
        &self,
        id: Option<PreparedHuffmanTableId>,
    ) -> Result<RawHuffmanDecoder<'_>, JpegError> {
        self.huffman_tables.get_raw(
            id.ok_or(JpegError::InternalInvariant {
                reason: "progressive scan references a missing prepared Huffman table",
            })?,
            HuffmanTableRole::Ac,
        )
    }
}

/// Largest component count of a progressive frame (T.81 B.2.2).
pub(super) const MAX_PROGRESSIVE_COMPONENTS: usize = 4;

/// Every component's quantized coefficient blocks in natural order, in one
/// allocation. Component `c` owns `block_cols * block_rows` blocks in raster
/// order, starting at `starts[c]`.
///
/// One allocation rather than one per component keeps the workspace's
/// largest chunk as large as the workspace itself, so an allocator that
/// returns freed memory to the system above a multiple of its largest chunk
/// (glibc) keeps it for the next decode instead of faulting it in again.
#[derive(Debug)]
pub(crate) struct ProgressiveDctBlocks {
    blocks: Vec<[i32; 64]>,
    starts: [usize; MAX_PROGRESSIVE_COMPONENTS + 1],
    component_count: usize,
}

impl ProgressiveDctBlocks {
    pub(super) fn new(
        blocks: Vec<[i32; 64]>,
        starts: [usize; MAX_PROGRESSIVE_COMPONENTS + 1],
        component_count: usize,
    ) -> Self {
        Self {
            blocks,
            starts,
            component_count,
        }
    }

    pub(crate) fn component_count(&self) -> usize {
        self.component_count
    }

    /// Component `index`'s blocks.
    pub(crate) fn component(&self, index: usize) -> Option<&[[i32; 64]]> {
        let range = self.range(index)?;
        self.blocks.get(range)
    }

    /// Every component's blocks, mutable, in component order; slots past
    /// the component count are empty.
    pub(super) fn components_mut(&mut self) -> [&mut [[i32; 64]]; MAX_PROGRESSIVE_COMPONENTS] {
        let mut components: [&mut [[i32; 64]]; MAX_PROGRESSIVE_COMPONENTS] = Default::default();
        let mut rest = self.blocks.as_mut_slice();
        for (index, component) in components.iter_mut().enumerate().take(self.component_count) {
            let len = (self.starts[index + 1] - self.starts[index]).min(rest.len());
            let (blocks, tail) = core::mem::take(&mut rest).split_at_mut(len);
            *component = blocks;
            rest = tail;
        }
        components
    }

    /// Every component's blocks, in component order.
    pub(crate) fn components(&self) -> impl Iterator<Item = &[[i32; 64]]> {
        (0..self.component_count).filter_map(|index| self.component(index))
    }

    pub(crate) fn capacity_bytes(&self) -> Result<usize, JpegError> {
        super::allocation::coefficient_capacity_bytes(self.component_count, self.blocks.capacity())
    }

    fn range(&self, index: usize) -> Option<core::ops::Range<usize>> {
        if index >= self.component_count {
            return None;
        }
        Some(*self.starts.get(index)?..*self.starts.get(index + 1)?)
    }
}
