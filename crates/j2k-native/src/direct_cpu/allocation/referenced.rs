// SPDX-License-Identifier: MIT OR Apache-2.0

//! Scratch sizing and retained workspace accounting for referenced plans.

mod budget;
mod storage;
mod view;

pub(in super::super) use view::{max_referenced_classic_dimensions, max_referenced_ht_dimensions};

use super::{
    ClassicTaskShape, DecodeError, DirectWorkspaceBudget, J2kDirectCpuScratch,
    J2kReferencedClassicPlan, J2kReferencedHtj2kPlan, Result, ValidationError,
};
use crate::direct_cpu::plan_view::ReferencedPlanView;
use budget::validate_referenced_aggregate_plan;
use storage::{normalize_referenced_scratch, reserve_referenced_scratch};
use view::{
    max_referenced_classic_fragmented_payload_bytes, max_referenced_classic_payload_bytes,
    max_referenced_classic_rows, max_referenced_dimensions, max_referenced_payload_bytes,
    native_gray_scratch_layout, native_rgb_scratch_layout, native_window_scratch_layout,
    NativeScratchLayout,
};

/// Accounting inputs shared by an estimator and the matching reservation.
#[derive(Clone, Copy)]
struct ReferencedRequirements<'a> {
    plan: ReferencedPlanView<'a>,
    parallel: bool,
    retained_plan_bytes: usize,
    compressed_payload_bytes: usize,
    retained_classic_workspace_dimensions: Option<(u32, u32)>,
    retained_ht_workspace_dimensions: Option<(u32, u32)>,
    classic_tasks: Option<ClassicTaskShape>,
    native_gray: Option<NativeScratchLayout>,
}

impl<'a> ReferencedRequirements<'a> {
    fn full(plan: ReferencedPlanView<'a>, parallel: bool) -> Result<Self> {
        let (
            retained_plan_bytes,
            compressed_payload_bytes,
            retained_classic_workspace_dimensions,
            retained_ht_workspace_dimensions,
            classic_tasks,
        ) = match plan {
            ReferencedPlanView::Htj2k(plan) => (
                plan.retained_allocation_bytes()?,
                max_referenced_payload_bytes(plan)?,
                max_referenced_dimensions(ReferencedPlanView::Htj2k(plan), false),
                max_referenced_dimensions(ReferencedPlanView::Htj2k(plan), true),
                None,
            ),
            ReferencedPlanView::Classic(plan) => {
                let dimensions = max_referenced_classic_dimensions(plan);
                (
                    plan.retained_allocation_bytes()?,
                    max_referenced_classic_payload_bytes(plan),
                    dimensions,
                    None,
                    classic_task_shape(plan),
                )
            }
        };
        Ok(Self {
            plan,
            parallel,
            retained_plan_bytes,
            compressed_payload_bytes,
            retained_classic_workspace_dimensions,
            retained_ht_workspace_dimensions,
            classic_tasks,
            native_gray: None,
        })
    }

    fn htj2k(plan: &'a J2kReferencedHtj2kPlan, parallel: bool) -> Result<Self> {
        Self::full(ReferencedPlanView::Htj2k(plan), parallel)
    }

    fn classic(plan: &'a J2kReferencedClassicPlan, parallel: bool) -> Result<Self> {
        Self::full(ReferencedPlanView::Classic(plan), parallel)
    }

    fn staged(plan: ReferencedPlanView<'a>) -> Result<Self> {
        let retained_plan_bytes = match plan {
            ReferencedPlanView::Htj2k(plan) => plan.retained_allocation_bytes()?,
            ReferencedPlanView::Classic(plan) => plan.retained_allocation_bytes()?,
        };
        Ok(Self {
            plan,
            parallel: false,
            retained_plan_bytes,
            compressed_payload_bytes: 0,
            retained_classic_workspace_dimensions: None,
            retained_ht_workspace_dimensions: None,
            classic_tasks: None,
            native_gray: None,
        })
    }

    fn validate(self, scratch: &J2kDirectCpuScratch) -> Result<DirectWorkspaceBudget> {
        validate_referenced_aggregate_plan(
            self.plan,
            self.parallel,
            self.retained_plan_bytes,
            self.compressed_payload_bytes,
            self.retained_classic_workspace_dimensions,
            self.retained_ht_workspace_dimensions,
            self.classic_tasks,
            self.native_gray,
            scratch,
        )
    }
}

pub(in super::super) fn prepare_referenced_direct_scratch(
    plan: &J2kReferencedHtj2kPlan,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<DirectWorkspaceBudget> {
    prepare_referenced_component_scratch(
        ReferencedRequirements::htj2k(plan, scratch.parallel)?,
        scratch,
    )
}

/// Planned peak bytes of one referenced HTJ2K execution into empty scratch,
/// from the accounting execution enforces, without allocating.
pub(in super::super) fn planned_referenced_htj2k_execution_bytes(
    plan: &J2kReferencedHtj2kPlan,
    parallel: bool,
) -> Result<usize> {
    let mut scratch = J2kDirectCpuScratch::new();
    scratch.parallel = parallel;
    ReferencedRequirements::htj2k(plan, parallel)?
        .validate(&scratch)
        .map(DirectWorkspaceBudget::peak_bytes)
}

/// Planned peak bytes of one referenced classic execution into empty
/// scratch, from the accounting execution enforces, without allocating.
pub(in super::super) fn planned_referenced_classic_execution_bytes(
    plan: &J2kReferencedClassicPlan,
    parallel: bool,
) -> Result<usize> {
    let mut scratch = J2kDirectCpuScratch::new();
    scratch.parallel = parallel;
    ReferencedRequirements::classic(plan, parallel)?
        .validate(&scratch)
        .map(DirectWorkspaceBudget::peak_bytes)
}

fn planned_referenced_native_output_execution_bytes(
    plan: ReferencedPlanView<'_>,
    signed: bool,
    parallel: bool,
) -> Result<Option<usize>> {
    let Some(requirements) = native_output_requirements(plan, signed, parallel)? else {
        return Ok(None);
    };
    planned_specialized_peak(requirements).map(Some)
}

fn native_output_requirements(
    plan: ReferencedPlanView<'_>,
    signed: bool,
    parallel: bool,
) -> Result<Option<ReferencedRequirements<'_>>> {
    let Some(output) = crate::direct_cpu::native_output::NativeOutputPlan::for_plan(plan, signed)?
    else {
        return Ok(None);
    };
    requirements_for_native_output(plan, &output, parallel).map(Some)
}

fn requirements_for_native_output<'a>(
    plan: ReferencedPlanView<'a>,
    output: &crate::direct_cpu::native_output::NativeOutputPlan<'a>,
    parallel: bool,
) -> Result<ReferencedRequirements<'a>> {
    use crate::direct_cpu::native_output::NativeOutputShape;

    let layout = match &output.shape {
        NativeOutputShape::Gray(gray) => {
            native_gray_scratch_layout(gray.component, gray.finish, parallel)?
        }
        NativeOutputShape::Rgb(rgb) => native_rgb_scratch_layout(*rgb, parallel)?,
        NativeOutputShape::Windowed(_) => native_window_scratch_layout(plan)?
            .ok_or(crate::DecodingError::CodeBlockDecodeFailure)?,
    };
    let mut requirements = ReferencedRequirements::full(plan, parallel)?;
    requirements.native_gray = Some(layout);
    Ok(requirements)
}

fn planned_specialized_peak(requirements: ReferencedRequirements<'_>) -> Result<usize> {
    let scratch = J2kDirectCpuScratch::new();
    requirements
        .validate(&scratch)
        .map(DirectWorkspaceBudget::peak_bytes)
}

pub(in super::super) fn planned_referenced_htj2k_native_output_execution_bytes(
    plan: &J2kReferencedHtj2kPlan,
    signed: bool,
    parallel: bool,
) -> Result<Option<usize>> {
    planned_referenced_native_output_execution_bytes(
        ReferencedPlanView::Htj2k(plan),
        signed,
        parallel,
    )
}

pub(in super::super) fn planned_referenced_classic_native_output_execution_bytes(
    plan: &J2kReferencedClassicPlan,
    signed: bool,
    parallel: bool,
) -> Result<Option<usize>> {
    planned_referenced_native_output_execution_bytes(
        ReferencedPlanView::Classic(plan),
        signed,
        parallel,
    )
}

/// Shape of the extra classic workspaces parallel execution of `plan` uses.
fn classic_task_shape(plan: &J2kReferencedClassicPlan) -> Option<ClassicTaskShape> {
    Some(ClassicTaskShape {
        dimensions: max_referenced_classic_dimensions(plan)?,
        rows: max_referenced_classic_rows(plan),
        fragmented_payload_bytes: max_referenced_classic_fragmented_payload_bytes(plan),
    })
}

pub(in super::super) fn prepare_referenced_classic_scratch(
    plan: &J2kReferencedClassicPlan,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<DirectWorkspaceBudget> {
    prepare_referenced_component_scratch(
        ReferencedRequirements::classic(plan, scratch.parallel)?,
        scratch,
    )
}

pub(in super::super) fn prepare_native_output_scratch(
    plan: ReferencedPlanView<'_>,
    native: &crate::direct_cpu::native_output::NativeOutputPlan<'_>,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<DirectWorkspaceBudget> {
    let requirements = requirements_for_native_output(plan, native, scratch.parallel)?;
    prepare_referenced_component_scratch(requirements, scratch)
}

pub(in super::super) fn prepare_referenced_htj2k_staged_scratch(
    plan: &J2kReferencedHtj2kPlan,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<DirectWorkspaceBudget> {
    prepare_referenced_component_scratch(
        ReferencedRequirements::staged(ReferencedPlanView::Htj2k(plan))?,
        scratch,
    )
}

pub(in super::super) fn prepare_referenced_classic_staged_scratch(
    plan: &J2kReferencedClassicPlan,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<DirectWorkspaceBudget> {
    prepare_referenced_component_scratch(
        ReferencedRequirements::staged(ReferencedPlanView::Classic(plan))?,
        scratch,
    )
}

fn prepare_referenced_component_scratch(
    requirements: ReferencedRequirements<'_>,
    scratch: &mut J2kDirectCpuScratch,
) -> Result<DirectWorkspaceBudget> {
    normalize_referenced_scratch(
        requirements.plan,
        requirements.compressed_payload_bytes,
        requirements.retained_classic_workspace_dimensions.is_some(),
        requirements.retained_ht_workspace_dimensions.is_some(),
        requirements.classic_tasks.is_some(),
        requirements.native_gray,
        scratch,
    )?;
    if let Err(error) = requirements.validate(scratch) {
        if !matches!(
            error,
            DecodeError::Validation(ValidationError::ImageTooLarge)
        ) {
            return Err(error);
        }
        scratch.clear();
        requirements.validate(scratch)?;
    }

    if let Err(error) = reserve_referenced_scratch(
        requirements.plan,
        requirements.compressed_payload_bytes,
        requirements.retained_classic_workspace_dimensions,
        requirements.retained_ht_workspace_dimensions,
        requirements.classic_tasks,
        requirements.native_gray,
        scratch,
    ) {
        scratch.clear();
        return Err(error);
    }
    match requirements.validate(scratch) {
        Ok(workspace_budget) => Ok(workspace_budget),
        Err(error) => {
            scratch.clear();
            Err(error)
        }
    }
}
