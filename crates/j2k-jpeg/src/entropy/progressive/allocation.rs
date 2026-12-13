// SPDX-License-Identifier: MIT OR Apache-2.0

//! Progressive coefficient, component-row, and phase workspace accounting.

use alloc::vec::Vec;

use crate::allocation::{
    checked_add_allocation_bytes, checked_allocation_bytes, checked_allocation_len,
    try_reserve_for_len_with_live_budget, try_vec_filled_with_live_budget,
};
use crate::color::scaled_sampling::ScaledSampling;
use crate::error::JpegError;

use super::model::{
    PreparedProgressiveComponentPlan, PreparedProgressivePlan, ProgressiveDctBlocks,
    MAX_PROGRESSIVE_COMPONENTS,
};

/// A component's most recently rendered block rows at its reduced IDCT size:
/// block row `r` occupies the rows from `(r % RING_BLOCK_ROWS) * idct_size`.
#[derive(Debug)]
pub(super) struct ComponentRing {
    pub(super) plane: Vec<u8>,
    pub(super) stride: usize,
}

pub(crate) const COMPONENT_IMAGE_METADATA_BYTES: usize = core::mem::size_of::<ComponentRing>();

/// Block rows a full component ring holds. The sample rows fancy upsampling
/// reads for one output row span at most three block rows (one-sample blocks
/// at 1/8 scale); a power of two lets a mask pick a block row's slot.
pub(super) const RING_BLOCK_ROWS: usize = 4;

/// Block rows `component`'s ring holds: [`RING_BLOCK_ROWS`], or every block
/// row when the component has fewer.
pub(super) fn ring_block_rows(component: &PreparedProgressiveComponentPlan) -> usize {
    (component.block_rows as usize).min(RING_BLOCK_ROWS)
}

/// Coefficient blocks zeroed per step, 32 KiB.
const ZERO_FILL_BLOCKS: usize = 128;

pub(super) fn allocate_coefficients(
    plan: &PreparedProgressivePlan,
    initial_live_bytes: usize,
) -> Result<ProgressiveDctBlocks, JpegError> {
    let planned_bytes = validate_coefficient_workspace(&plan.components)?;
    checked_phase_capacity(initial_live_bytes, planned_bytes, plan.scratch_bytes)?;

    let component_count = plan.components.len();
    if component_count > MAX_PROGRESSIVE_COMPONENTS {
        return Err(JpegError::InternalInvariant {
            reason: "prepared progressive plan has more than four components",
        });
    }
    let mut starts = [0usize; MAX_PROGRESSIVE_COMPONENTS + 1];
    let mut total_blocks = 0usize;
    for (index, component) in plan.components.iter().enumerate() {
        let blocks = checked_allocation_len::<[i32; 64]>(
            component.block_cols as usize,
            component.block_rows as usize,
        )?;
        total_blocks = total_blocks
            .checked_add(blocks)
            .ok_or(JpegError::InternalInvariant {
                reason: "progressive coefficient block count overflow",
            })?;
        starts[index + 1] = total_blocks;
    }
    // The limits still charge one `Vec` header per component, as when every
    // component had its own allocation, so they and their errors are unchanged.
    let mut live_bytes = checked_phase_capacity(
        initial_live_bytes,
        checked_allocation_bytes::<Vec<[i32; 64]>>(component_count)?,
        plan.scratch_bytes,
    )?;
    let mut blocks = Vec::new();
    try_reserve_for_len_with_live_budget(
        &mut blocks,
        total_blocks,
        &mut live_bytes,
        plan.scratch_bytes,
    )?;
    // Zeroed in 32 KiB steps. Each step compiles to a memset, which a
    // `resize` with the zero block as a value does not everywhere, and stays
    // small enough that the zeroes land in cache: x86 `rep stosb` can stream
    // one large fill past the caches, and the scans read the blocks next.
    while blocks.len() < total_blocks {
        let len = (blocks.len() + ZERO_FILL_BLOCKS).min(total_blocks);
        blocks.resize_with(len, || [0i32; 64]);
    }
    Ok(ProgressiveDctBlocks::new(blocks, starts, component_count))
}

pub(super) fn validate_coefficient_workspace(
    components: &[PreparedProgressiveComponentPlan],
) -> Result<usize, JpegError> {
    let mut total = checked_allocation_bytes::<Vec<[i32; 64]>>(components.len())?;
    for component in components {
        let blocks = checked_allocation_len::<[i32; 64]>(
            component.block_cols as usize,
            component.block_rows as usize,
        )?;
        total =
            checked_add_allocation_bytes(total, checked_allocation_bytes::<[i32; 64]>(blocks)?)?;
    }
    Ok(total)
}

/// Bytes [`allocate_coefficients`] charges for `component_count` components
/// in one allocation of `block_capacity` blocks.
pub(super) fn coefficient_capacity_bytes(
    component_count: usize,
    block_capacity: usize,
) -> Result<usize, JpegError> {
    checked_add_allocation_bytes(
        checked_allocation_bytes::<Vec<[i32; 64]>>(component_count)?,
        checked_allocation_bytes::<[i32; 64]>(block_capacity)?,
    )
}

/// Per-block nonzero masks for the scan phase, parallel to `coeffs` and
/// charged on top of `initial_live_bytes`. Returns the masks and the live
/// bytes after them.
pub(super) fn allocate_nonzero_masks(
    plan: &PreparedProgressivePlan,
    coeffs: &ProgressiveDctBlocks,
    initial_live_bytes: usize,
) -> Result<(Vec<Vec<u64>>, usize), JpegError> {
    let mut live_bytes = initial_live_bytes;
    let mut masks = Vec::new();
    try_reserve_for_len_with_live_budget(
        &mut masks,
        coeffs.component_count(),
        &mut live_bytes,
        plan.scratch_bytes,
    )?;
    for component_coeffs in coeffs.components() {
        masks.push(try_vec_filled_with_live_budget(
            component_coeffs.len(),
            0u64,
            &mut live_bytes,
            plan.scratch_bytes,
        )?);
    }
    Ok((masks, live_bytes))
}

pub(super) fn checked_phase_capacity(
    initial: usize,
    additional: usize,
    cap: usize,
) -> Result<usize, JpegError> {
    let requested = initial
        .checked_add(additional)
        .ok_or(JpegError::MemoryCapExceeded {
            requested: usize::MAX,
            cap,
        })?;
    if requested > cap {
        return Err(JpegError::MemoryCapExceeded { requested, cap });
    }
    Ok(requested)
}

/// Rings for streamed rendering, charged on top of `coefficient_live_bytes`.
///
/// Admission stays that of rendering whole component images, which the rings
/// never exceed, so the memory limits and their errors are unchanged. Returns
/// the rings and the planned whole-image bytes the later phases charge.
pub(super) fn allocate_component_rings(
    plan: &PreparedProgressivePlan,
    scaled: &ScaledSampling,
    coefficient_live_bytes: usize,
) -> Result<(Vec<ComponentRing>, usize), JpegError> {
    let planned_bytes = validate_component_image_workspace(&plan.components, scaled)?;
    checked_phase_capacity(coefficient_live_bytes, planned_bytes, plan.scratch_bytes)?;

    let mut live_bytes = coefficient_live_bytes;
    let mut rings = Vec::new();
    try_reserve_for_len_with_live_budget(
        &mut rings,
        plan.components.len(),
        &mut live_bytes,
        plan.scratch_bytes,
    )?;
    for (index, component) in plan.components.iter().enumerate() {
        let (stride, _) = component_image_extent(component, scaled, index)?;
        let idct_size = scaled.component(index).idct_size as usize;
        let rows = checked_allocation_len::<u8>(ring_block_rows(component), idct_size)?;
        let plane_len = checked_allocation_len::<u8>(stride, rows)?;
        let plane =
            try_vec_filled_with_live_budget(plane_len, 0u8, &mut live_bytes, plan.scratch_bytes)?;
        rings.push(ComponentRing { plane, stride });
    }
    Ok((rings, planned_bytes))
}

fn component_image_extent(
    component: &PreparedProgressiveComponentPlan,
    scaled: &ScaledSampling,
    index: usize,
) -> Result<(usize, usize), JpegError> {
    let idct_size = scaled.component(index).idct_size as usize;
    Ok((
        checked_allocation_len::<u8>(component.block_cols as usize, idct_size)?,
        checked_allocation_len::<u8>(component.block_rows as usize, idct_size)?,
    ))
}

fn validate_component_image_workspace(
    components: &[PreparedProgressiveComponentPlan],
    scaled: &ScaledSampling,
) -> Result<usize, JpegError> {
    let mut total = checked_allocation_bytes::<ComponentRing>(components.len())?;
    for (index, component) in components.iter().enumerate() {
        let (stride, rows) = component_image_extent(component, scaled, index)?;
        let plane_len = checked_allocation_len::<u8>(stride, rows)?;
        total = checked_add_allocation_bytes(total, checked_allocation_bytes::<u8>(plane_len)?)?;
    }
    Ok(total)
}
