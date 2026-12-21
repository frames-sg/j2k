// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::Result;
use crate::{J2kReferencedClassicPlan, J2kReferencedHtj2kPlan};

use super::super::referenced::decoded_components;
use super::super::{J2kDirectCpuScratch, J2kDirectDecodedComponents, StagedDirectRoute};
use super::state::{finish_staged_image, finish_staged_tile};
use crate::direct_cpu::plan_view::ReferencedPlanView;

/// Reconstruct and store one staged HT tile, then retire its coefficient bands.
#[doc(hidden)]
pub fn finish_referenced_htj2k_tile_staged(
    plan: &J2kReferencedHtj2kPlan,
    tile_index: usize,
    signed: bool,
    image_scratch: &mut J2kDirectCpuScratch,
) -> Result<()> {
    finish_staged_tile(
        image_scratch,
        ReferencedPlanView::Htj2k(plan),
        tile_index,
        signed,
    )
}

/// Reconstruct and store one staged classic tile, then retire its coefficient bands.
#[doc(hidden)]
pub fn finish_referenced_classic_tile_staged(
    plan: &J2kReferencedClassicPlan,
    tile_index: usize,
    signed: bool,
    image_scratch: &mut J2kDirectCpuScratch,
) -> Result<()> {
    finish_staged_tile(
        image_scratch,
        ReferencedPlanView::Classic(plan),
        tile_index,
        signed,
    )
}

/// Borrow one complete staged HT image after all tile stores complete.
#[doc(hidden)]
pub fn finish_referenced_htj2k_staged<'scratch>(
    plan: &J2kReferencedHtj2kPlan,
    signed: bool,
    image_scratch: &'scratch mut J2kDirectCpuScratch,
) -> Result<J2kDirectDecodedComponents<'scratch>> {
    let _ = signed;
    finish_staged_image(image_scratch, StagedDirectRoute::Htj2k, plan.tiles().len())?;
    decoded_components(ReferencedPlanView::Htj2k(plan), image_scratch)
}

/// Borrow one complete staged classic image after all tile stores complete.
#[doc(hidden)]
pub fn finish_referenced_classic_staged<'scratch>(
    plan: &J2kReferencedClassicPlan,
    signed: bool,
    image_scratch: &'scratch mut J2kDirectCpuScratch,
) -> Result<J2kDirectDecodedComponents<'scratch>> {
    let _ = signed;
    finish_staged_image(
        image_scratch,
        StagedDirectRoute::Classic,
        plan.tiles().len(),
    )?;
    decoded_components(ReferencedPlanView::Classic(plan), image_scratch)
}
