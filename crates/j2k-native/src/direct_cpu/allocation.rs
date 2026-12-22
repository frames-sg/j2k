// SPDX-License-Identifier: MIT OR Apache-2.0

//! Aggregate direct-plan input, retained scratch, and scalar workspace accounting.

use super::{
    checked_area, DirectComponentBandScratch, DirectComponentPlane, DirectCpuBand,
    J2kDirectCpuScratch,
};
use crate::error::{DecodeError, DecodingError, Result, ValidationError};
use crate::j2c::{bitplane, ht_block_decode};
use crate::{
    try_reserve_decode_elements, J2kDirectColorPlan, J2kDirectGrayscalePlan,
    J2kDirectGrayscaleStep, J2kReferencedClassicPlan, J2kReferencedHtj2kPlan,
    DEFAULT_MAX_DECODE_BYTES,
};
use alloc::vec::Vec;
use core::mem::size_of;

mod referenced;
pub(super) use self::referenced::{
    max_referenced_classic_dimensions, max_referenced_ht_dimensions,
    planned_referenced_classic_execution_bytes,
    planned_referenced_classic_native_output_execution_bytes,
    planned_referenced_htj2k_execution_bytes,
    planned_referenced_htj2k_native_output_execution_bytes, prepare_native_output_scratch,
    prepare_referenced_classic_scratch, prepare_referenced_classic_staged_scratch,
    prepare_referenced_direct_scratch, prepare_referenced_htj2k_staged_scratch,
};

pub(super) fn prepare_direct_scratch(
    plan: &J2kDirectColorPlan,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<DirectWorkspaceBudget> {
    prepare_component_scratch(
        &plan.component_plans,
        plan.retained_allocation_bytes()?,
        0,
        None,
        None,
        scratch,
    )
}

fn prepare_component_scratch(
    components: &[J2kDirectGrayscalePlan],
    retained_plan_bytes: usize,
    compressed_payload_bytes: usize,
    retained_classic_workspace_dimensions: Option<(u32, u32)>,
    retained_ht_workspace_dimensions: Option<(u32, u32)>,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<DirectWorkspaceBudget> {
    normalize_retained_scratch(
        components,
        compressed_payload_bytes,
        retained_classic_workspace_dimensions.is_some(),
        retained_ht_workspace_dimensions.is_some(),
        scratch,
    )?;
    if let Err(error) = validate_aggregate_plan(
        components,
        retained_plan_bytes,
        compressed_payload_bytes,
        retained_classic_workspace_dimensions,
        retained_ht_workspace_dimensions,
        scratch,
    ) {
        if !matches!(
            error,
            DecodeError::Validation(ValidationError::ImageTooLarge)
        ) {
            return Err(error);
        }
        // Retention is optional. Retry from an empty owner so prior larger
        // plans cannot make the current logical request fail.
        scratch.clear();
        validate_aggregate_plan(
            components,
            retained_plan_bytes,
            compressed_payload_bytes,
            retained_classic_workspace_dimensions,
            retained_ht_workspace_dimensions,
            scratch,
        )?;
    }

    if let Err(error) = reserve_scratch(
        components,
        compressed_payload_bytes,
        retained_classic_workspace_dimensions,
        retained_ht_workspace_dimensions,
        scratch,
    ) {
        scratch.clear();
        return Err(error);
    }
    match validate_aggregate_plan(
        components,
        retained_plan_bytes,
        compressed_payload_bytes,
        retained_classic_workspace_dimensions,
        retained_ht_workspace_dimensions,
        scratch,
    ) {
        Ok(workspace_budget) => Ok(workspace_budget),
        Err(error) => {
            scratch.clear();
            Err(error)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DirectWorkspaceBudget {
    base_bytes: usize,
    peak_bytes: usize,
}

impl DirectWorkspaceBudget {
    pub(super) fn validate_workspace(self, workspace_bytes: usize) -> Result<()> {
        let total = self
            .base_bytes
            .checked_add(workspace_bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        if total > DEFAULT_MAX_DECODE_BYTES {
            return Err(ValidationError::ImageTooLarge.into());
        }
        Ok(())
    }

    pub(super) const fn peak_bytes(self) -> usize {
        self.peak_bytes
    }
}

fn normalize_retained_scratch(
    components: &[J2kDirectGrayscalePlan],
    compressed_payload_bytes: usize,
    retain_classic_workspace: bool,
    retain_ht_workspace: bool,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<()> {
    let component_count = components.len();
    normalize_outer_owner(&mut scratch.component_band_sets, component_count);
    normalize_outer_owner(&mut scratch.component_planes, component_count);

    fill_without_allocation(
        &mut scratch.component_band_sets,
        component_count,
        DirectComponentBandScratch::default,
    );
    fill_without_allocation(
        &mut scratch.component_planes,
        component_count,
        DirectComponentPlane::default,
    );

    for (component_idx, component_plan) in components.iter().enumerate() {
        let band_count = component_band_count(component_plan)?;
        if let Some(component) = scratch.component_band_sets.get_mut(component_idx) {
            normalize_outer_owner(&mut component.bands, band_count);
            fill_without_allocation(&mut component.bands, band_count, DirectCpuBand::empty);
            for_each_band_target(component_plan, |band_idx, target_len| {
                if let Some(band) = component.bands.get_mut(band_idx) {
                    band.coefficients.clear();
                    if band.coefficients.capacity() < target_len {
                        band.coefficients = Vec::new();
                    }
                }
                Ok(())
            })?;
            component.active_len = 0;
        }

        let plane_len = component_plane_len(component_plan)?;
        if let Some(plane) = scratch.component_planes.get_mut(component_idx) {
            plane.samples.clear();
            if plane.samples.capacity() < plane_len {
                plane.samples = Vec::new();
            }
        }
    }
    scratch.compressed_payload.clear();
    if scratch.compressed_payload.capacity() < compressed_payload_bytes {
        scratch.compressed_payload = Vec::new();
    }
    if !retain_classic_workspace {
        scratch.classic_workspace = crate::J2kCodeBlockDecodeWorkspace::default();
    }
    if !retain_ht_workspace {
        scratch.ht_workspace = crate::HtCodeBlockDecodeWorkspace::default();
        scratch.ht_task_workspaces = Vec::new();
    }
    // Only referenced classic execution decodes classic blocks in parallel.
    scratch.classic_task_workspaces = Vec::new();
    Ok(())
}

fn normalize_outer_owner<T>(values: &mut Vec<T>, target_len: usize) {
    if values.capacity() < target_len {
        *values = Vec::new();
    } else {
        values.truncate(target_len);
    }
}

fn fill_without_allocation<T>(
    values: &mut Vec<T>,
    target_len: usize,
    mut new_value: impl FnMut() -> T,
) {
    while values.len() < target_len && values.len() < values.capacity() {
        values.push(new_value());
    }
}

fn validate_aggregate_plan(
    components: &[J2kDirectGrayscalePlan],
    retained_plan_bytes: usize,
    compressed_payload_bytes: usize,
    retained_classic_workspace_dimensions: Option<(u32, u32)>,
    retained_ht_workspace_dimensions: Option<(u32, u32)>,
    scratch: &J2kDirectCpuScratch,
) -> Result<DirectWorkspaceBudget> {
    let mut budget = DirectAllocationBudget::default();
    let temporary_workspace_bytes =
        include_plan_allocations(&mut budget, components, retained_plan_bytes)?;
    include_scratch_allocations(
        &mut budget,
        components,
        compressed_payload_bytes,
        retained_classic_workspace_dimensions,
        retained_ht_workspace_dimensions,
        scratch,
    )?;
    let base_bytes = budget.bytes;
    budget.include_bytes(temporary_workspace_bytes)?;
    Ok(DirectWorkspaceBudget {
        base_bytes,
        peak_bytes: budget.bytes,
    })
}

#[derive(Default)]
struct DirectAllocationBudget {
    bytes: usize,
}

impl DirectAllocationBudget {
    fn include_capacity<T>(&mut self, capacity: usize) -> Result<()> {
        let bytes = capacity
            .checked_mul(size_of::<T>())
            .ok_or(ValidationError::ImageTooLarge)?;
        self.include_bytes(bytes)
    }

    fn include_bytes(&mut self, bytes: usize) -> Result<()> {
        self.bytes = self
            .bytes
            .checked_add(bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        if self.bytes > DEFAULT_MAX_DECODE_BYTES {
            return Err(ValidationError::ImageTooLarge.into());
        }
        Ok(())
    }
}

fn include_plan_allocations(
    budget: &mut DirectAllocationBudget,
    components: &[J2kDirectGrayscalePlan],
    retained_plan_bytes: usize,
) -> Result<usize> {
    budget.include_bytes(retained_plan_bytes)?;
    let mut classic_dimensions = None;
    let mut ht_dimensions = None;
    let mut idwt_bytes = 0usize;
    for component in components {
        idwt_bytes = idwt_bytes.max(component_banded_idwt_scratch_bytes(component, false)?);
        for step in &component.steps {
            match step {
                J2kDirectGrayscaleStep::ClassicSubBand(sub_band) => {
                    for job in &sub_band.jobs {
                        observe_max_dimensions(&mut classic_dimensions, job.width, job.height);
                    }
                }
                J2kDirectGrayscaleStep::HtSubBand(sub_band) => {
                    for job in &sub_band.jobs {
                        observe_max_dimensions(&mut ht_dimensions, job.width, job.height);
                    }
                }
                J2kDirectGrayscaleStep::Idwt(_) | J2kDirectGrayscaleStep::Store(_) => {}
            }
        }
    }
    let classic_bytes = classic_dimensions.map_or(Ok(0), |(width, height)| {
        bitplane::classic_decode_workspace_bytes(width, height)
    })?;
    let ht_bytes = ht_dimensions.map_or(Ok(0), |(width, height)| {
        ht_block_decode::ht_decode_workspace_bytes(width, height)
    })?;
    Ok(classic_bytes.max(ht_bytes).max(idwt_bytes))
}

/// Temporary row-banded IDWT scratch for one component plan. IDWT steps run
/// serially, so only the largest level is live at once.
pub(super) fn component_banded_idwt_scratch_bytes(
    component: &J2kDirectGrayscalePlan,
    parallel: bool,
) -> Result<usize> {
    component.steps.iter().try_fold(0usize, |maximum, step| {
        let J2kDirectGrayscaleStep::Idwt(idwt) = step else {
            return Ok(maximum);
        };
        let elements = crate::j2c::idwt::banded_scratch_elements_for_execution(
            idwt.rect.width() as usize,
            idwt.rect.height() as usize,
            parallel,
        )?;
        let bytes = elements
            .checked_mul(size_of::<f32>())
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(maximum.max(bytes))
    })
}

fn observe_max_dimensions(target: &mut Option<(u32, u32)>, width: u32, height: u32) {
    *target = Some(
        target.map_or((width, height), |(current_width, current_height)| {
            (current_width.max(width), current_height.max(height))
        }),
    );
}

fn include_scratch_allocations(
    budget: &mut DirectAllocationBudget,
    components: &[J2kDirectGrayscalePlan],
    compressed_payload_bytes: usize,
    retained_classic_workspace_dimensions: Option<(u32, u32)>,
    retained_ht_workspace_dimensions: Option<(u32, u32)>,
    scratch: &J2kDirectCpuScratch,
) -> Result<()> {
    let component_count = components.len();
    budget.include_capacity::<DirectComponentBandScratch>(
        scratch.component_band_sets.capacity().max(component_count),
    )?;
    budget.include_capacity::<DirectComponentPlane>(
        scratch.component_planes.capacity().max(component_count),
    )?;

    for (component_idx, component_plan) in components.iter().enumerate() {
        let band_count = component_band_count(component_plan)?;
        let component = scratch.component_band_sets.get(component_idx);
        budget.include_capacity::<DirectCpuBand>(
            component
                .map_or(0, |component| component.bands.capacity())
                .max(band_count),
        )?;
        for_each_band_target(component_plan, |band_idx, target_len| {
            let retained_capacity = component
                .and_then(|component| component.bands.get(band_idx))
                .map_or(0, |band| band.coefficients.capacity());
            budget.include_capacity::<f32>(retained_capacity.max(target_len))
        })?;

        let plane_len = component_plane_len(component_plan)?;
        let retained_capacity = scratch
            .component_planes
            .get(component_idx)
            .map_or(0, |plane| plane.samples.capacity());
        budget.include_capacity::<f32>(retained_capacity.max(plane_len))?;
    }
    budget.include_capacity::<u8>(
        scratch
            .compressed_payload
            .capacity()
            .max(compressed_payload_bytes),
    )?;
    let retained_classic_workspace_bytes = scratch.classic_workspace.allocated_bytes()?;
    let target_classic_workspace_bytes = retained_classic_workspace_dimensions
        .map_or(Ok(0), |(width, height)| {
            bitplane::classic_decode_workspace_bytes(width, height)
        })?;
    budget.include_bytes(retained_classic_workspace_bytes.max(target_classic_workspace_bytes))?;
    let retained_ht_workspace_bytes = scratch.ht_workspace.allocated_bytes()?;
    let target_ht_workspace_bytes = retained_ht_workspace_dimensions
        .map_or(Ok(0), |(width, height)| {
            ht_block_decode::ht_decode_workspace_bytes(width, height)
        })?;
    budget.include_bytes(retained_ht_workspace_bytes.max(target_ht_workspace_bytes))?;
    include_ht_task_workspaces(budget, retained_ht_workspace_dimensions, scratch)
}

/// Charge the extra HT workspaces of parallel referenced execution.
fn include_ht_task_workspaces(
    budget: &mut DirectAllocationBudget,
    ht_workspace_dimensions: Option<(u32, u32)>,
    scratch: &J2kDirectCpuScratch,
) -> Result<()> {
    let target_count = parallel_ht_task_workspace_count(scratch.parallel, ht_workspace_dimensions);
    budget.include_capacity::<crate::HtCodeBlockDecodeWorkspace>(
        scratch.ht_task_workspaces.capacity().max(target_count),
    )?;
    let target_bytes = ht_workspace_dimensions.map_or(Ok(0), |(width, height)| {
        ht_block_decode::ht_decode_workspace_bytes(width, height)
    })?;
    for index in 0..scratch.ht_task_workspaces.len().max(target_count) {
        let retained = scratch
            .ht_task_workspaces
            .get(index)
            .map_or(Ok(0), crate::HtCodeBlockDecodeWorkspace::allocated_bytes)?;
        let target = if index < target_count {
            target_bytes
        } else {
            0
        };
        budget.include_bytes(retained.max(target))?;
    }
    Ok(())
}

/// Keep exactly the extra HT workspaces parallel referenced execution uses,
/// each prepared for the plan's largest code block.
fn reserve_ht_task_workspaces(
    ht_workspace_dimensions: Option<(u32, u32)>,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<()> {
    let count = parallel_ht_task_workspace_count(scratch.parallel, ht_workspace_dimensions);
    scratch.ht_task_workspaces.truncate(count);
    try_reserve_decode_elements(&mut scratch.ht_task_workspaces, count)?;
    while scratch.ht_task_workspaces.len() < count {
        scratch
            .ht_task_workspaces
            .push(crate::HtCodeBlockDecodeWorkspace::default());
    }
    if let Some((width, height)) = ht_workspace_dimensions {
        for workspace in &mut scratch.ht_task_workspaces {
            workspace.prepare(width, height)?;
        }
    }
    Ok(())
}

/// Extra HT workspaces parallel referenced execution keeps beside the main
/// one: one per additional Rayon worker, or none when serial.
fn parallel_ht_task_workspace_count(
    parallel: bool,
    ht_workspace_dimensions: Option<(u32, u32)>,
) -> usize {
    #[cfg(feature = "parallel")]
    if parallel && ht_workspace_dimensions.is_some() {
        return rayon::current_num_threads().saturating_sub(1);
    }
    let _ = (parallel, ht_workspace_dimensions);
    0
}

/// Largest code block and most code-block rows of any sub-band a parallel
/// referenced classic execution decodes, and its largest payload split over
/// several input fragments. One dispatch decodes at most one row per Rayon
/// worker, so it never needs more workspaces than rows.
#[derive(Debug, Clone, Copy)]
struct ClassicTaskShape {
    dimensions: (u32, u32),
    #[cfg_attr(
        not(feature = "parallel"),
        expect(dead_code, reason = "rows bound parallel dispatch only")
    )]
    rows: usize,
    /// Bytes each task joins one fragmented payload into; zero when every
    /// payload is one input slice.
    fragmented_payload_bytes: usize,
}

/// Extra classic workspaces beside the main one: one per additional Rayon
/// worker that a dispatch can occupy, or none when serial.
fn classic_task_workspace_count(parallel: bool, classic_tasks: Option<ClassicTaskShape>) -> usize {
    #[cfg(feature = "parallel")]
    if let (true, Some(shape)) = (parallel, classic_tasks) {
        return rayon::current_num_threads()
            .min(shape.rows)
            .saturating_sub(1);
    }
    let _ = (parallel, classic_tasks);
    0
}

/// Charge the extra classic workspaces of parallel referenced classic
/// execution and their payload buffers. `classic_tasks` is `None` for every
/// other route.
fn include_classic_task_workspaces(
    budget: &mut DirectAllocationBudget,
    classic_tasks: Option<ClassicTaskShape>,
    scratch: &J2kDirectCpuScratch,
) -> Result<()> {
    let target_count = classic_task_workspace_count(scratch.parallel, classic_tasks);
    budget.include_capacity::<super::ClassicTaskWorkspace>(
        scratch.classic_task_workspaces.capacity().max(target_count),
    )?;
    let target_workspace_bytes = classic_tasks.map_or(Ok(0), |shape| {
        bitplane::classic_decode_workspace_bytes(shape.dimensions.0, shape.dimensions.1)
    })?;
    let target_payload_bytes = classic_tasks.map_or(0, |shape| shape.fragmented_payload_bytes);
    for index in 0..scratch.classic_task_workspaces.len().max(target_count) {
        let (retained_workspace, retained_payload) = scratch
            .classic_task_workspaces
            .get(index)
            .map_or(Ok((0, 0)), |task| {
                task.decode
                    .allocated_bytes()
                    .map(|bytes| (bytes, task.payload.capacity()))
            })?;
        let (target_workspace, target_payload) = if index < target_count {
            (target_workspace_bytes, target_payload_bytes)
        } else {
            (0, 0)
        };
        budget.include_bytes(retained_workspace.max(target_workspace))?;
        budget.include_bytes(retained_payload.max(target_payload))?;
    }
    Ok(())
}

/// Keep exactly the extra classic workspaces parallel referenced classic
/// execution uses, each prepared for the plan's largest code block and
/// holding a buffer for its largest fragmented payload.
fn reserve_classic_task_workspaces(
    classic_tasks: Option<ClassicTaskShape>,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<()> {
    let count = classic_task_workspace_count(scratch.parallel, classic_tasks);
    scratch.classic_task_workspaces.truncate(count);
    try_reserve_decode_elements(&mut scratch.classic_task_workspaces, count)?;
    while scratch.classic_task_workspaces.len() < count {
        scratch
            .classic_task_workspaces
            .push(super::ClassicTaskWorkspace::default());
    }
    if let Some(ClassicTaskShape {
        dimensions: (width, height),
        fragmented_payload_bytes,
        ..
    }) = classic_tasks
    {
        for task in &mut scratch.classic_task_workspaces {
            task.decode.prepare(width, height)?;
            task.payload.clear();
            if task.payload.capacity() < fragmented_payload_bytes {
                // Release before growing so the old and new buffers never
                // coexist beyond the charged maximum.
                task.payload = Vec::new();
            }
            try_reserve_decode_elements(&mut task.payload, fragmented_payload_bytes)?;
        }
    }
    Ok(())
}

fn reserve_scratch(
    components: &[J2kDirectGrayscalePlan],
    compressed_payload_bytes: usize,
    retained_classic_workspace_dimensions: Option<(u32, u32)>,
    retained_ht_workspace_dimensions: Option<(u32, u32)>,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<()> {
    let component_count = components.len();
    try_reserve_decode_elements(&mut scratch.component_band_sets, component_count)?;
    try_reserve_decode_elements(&mut scratch.component_planes, component_count)?;
    while scratch.component_band_sets.len() < component_count {
        scratch
            .component_band_sets
            .push(DirectComponentBandScratch::default());
    }
    while scratch.component_planes.len() < component_count {
        scratch
            .component_planes
            .push(DirectComponentPlane::default());
    }

    for (component_idx, component_plan) in components.iter().enumerate() {
        let component = &mut scratch.component_band_sets[component_idx];
        let band_count = component_band_count(component_plan)?;
        try_reserve_decode_elements(&mut component.bands, band_count)?;
        while component.bands.len() < band_count {
            component.bands.push(DirectCpuBand::empty());
        }
        for_each_band_target(component_plan, |band_idx, target_len| {
            try_reserve_decode_elements(&mut component.bands[band_idx].coefficients, target_len)
        })?;

        let plane_len = component_plane_len(component_plan)?;
        try_reserve_decode_elements(
            &mut scratch.component_planes[component_idx].samples,
            plane_len,
        )?;
    }
    try_reserve_decode_elements(&mut scratch.compressed_payload, compressed_payload_bytes)?;
    if let Some((width, height)) = retained_classic_workspace_dimensions {
        scratch.classic_workspace.prepare(width, height)?;
    }
    if let Some((width, height)) = retained_ht_workspace_dimensions {
        scratch.ht_workspace.prepare(width, height)?;
    }
    reserve_ht_task_workspaces(retained_ht_workspace_dimensions, scratch)
}

fn component_band_count(plan: &J2kDirectGrayscalePlan) -> Result<usize> {
    let mut count = 0usize;
    let mut previous_entropy_band = None;
    for step in &plan.steps {
        let band_id = match step {
            J2kDirectGrayscaleStep::ClassicSubBand(sub_band) => Some(sub_band.band_id),
            J2kDirectGrayscaleStep::HtSubBand(sub_band) => Some(sub_band.band_id),
            J2kDirectGrayscaleStep::Idwt(_) => {
                previous_entropy_band = None;
                count = count.checked_add(1).ok_or(ValidationError::ImageTooLarge)?;
                None
            }
            J2kDirectGrayscaleStep::Store(_) => {
                previous_entropy_band = None;
                None
            }
        };
        if let Some(band_id) = band_id {
            if previous_entropy_band != Some(band_id) {
                count = count.checked_add(1).ok_or(ValidationError::ImageTooLarge)?;
            }
            previous_entropy_band = Some(band_id);
        }
    }
    Ok(count)
}

fn component_plane_len(plan: &J2kDirectGrayscalePlan) -> Result<usize> {
    let mut dimensions = None;
    for step in &plan.steps {
        let J2kDirectGrayscaleStep::Store(store) = step else {
            continue;
        };
        let current = (store.output_width, store.output_height);
        if dimensions.is_some_and(|dimensions| dimensions != current) {
            return Err(crate::DecodingError::CodeBlockDecodeFailure.into());
        }
        dimensions = Some(current);
    }
    dimensions.map_or(Ok(0), |(width, height)| checked_area(width, height))
}

fn for_each_band_target(
    plan: &J2kDirectGrayscalePlan,
    mut visit: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    let mut band_idx = 0usize;
    let mut previous_entropy_band = None;
    for step in &plan.steps {
        let (target_len, entropy_band) = match step {
            J2kDirectGrayscaleStep::ClassicSubBand(sub_band) => (
                Some(checked_area(sub_band.width, sub_band.height)?),
                Some(sub_band.band_id),
            ),
            J2kDirectGrayscaleStep::HtSubBand(sub_band) => (
                Some(checked_area(sub_band.width, sub_band.height)?),
                Some(sub_band.band_id),
            ),
            J2kDirectGrayscaleStep::Idwt(step) => {
                previous_entropy_band = None;
                (
                    Some(checked_area(step.rect.width(), step.rect.height())?),
                    None,
                )
            }
            J2kDirectGrayscaleStep::Store(_) => {
                previous_entropy_band = None;
                (None, None)
            }
        };
        if entropy_band.is_some() && entropy_band == previous_entropy_band {
            continue;
        }
        if let Some(target_len) = target_len {
            visit(band_idx, target_len)?;
            band_idx = band_idx
                .checked_add(1)
                .ok_or(ValidationError::ImageTooLarge)?;
        }
        previous_entropy_band = entropy_band;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
