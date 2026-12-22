// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::Result;
use crate::{HtCodeBlockDecodeWorkspace, HtOwnedSubBandPlan};

use super::super::{
    checked_sub_band_job_output_range, code_block, prepare_sub_band_output,
    DirectComponentBandScratch, SubBandJobOutputRange,
};
use super::payload::ReferencedPayloadCursor;

pub(super) type HtWorkspaces<'a> =
    super::BlockWorkspaces<'a, HtCodeBlockDecodeWorkspace, HtCodeBlockDecodeWorkspace>;

pub(super) fn execute_ht_sub_band_referenced(
    plan: &HtOwnedSubBandPlan,
    bands: &mut DirectComponentBandScratch,
    payloads: &mut ReferencedPayloadCursor<'_>,
    compressed_payload: &mut alloc::vec::Vec<u8>,
    ht: &mut HtWorkspaces<'_>,
) -> Result<()> {
    let (output, sub_band_width) =
        prepare_sub_band_output(bands, plan.band_id, plan.rect, plan.width, plan.height)?;
    #[cfg(feature = "parallel")]
    if super::rows::try_decode_rows(
        &plan.jobs,
        (plan.width, plan.height),
        output,
        payloads,
        (&mut *ht.main, ht.tasks.iter_mut()),
        ht.budget,
        |entry, output, workspace| {
            code_block::decode_ht(
                entry.job,
                entry.data,
                plan.irreversible_midpoint,
                output,
                workspace,
            )
        },
    )? {
        return Ok(());
    }
    let workspace = &mut *ht.main;
    for job in &plan.jobs {
        let output_range = checked_sub_band_job_output_range(&SubBandJobOutputRange {
            output_x: job.output_x,
            output_y: job.output_y,
            output_stride: job.output_stride,
            width: job.width,
            height: job.height,
            sub_band_width,
            plan_width: plan.width,
            plan_height: plan.height,
            output_len: output.len(),
        })?;
        let data = payloads.next_data(
            job.cleanup_length,
            job.refinement_length,
            compressed_payload,
        )?;
        code_block::decode_ht(
            job,
            data,
            plan.irreversible_midpoint,
            &mut output[output_range],
            workspace,
        )?;
    }
    Ok(())
}

/// Bytes owned together while a referenced HT sub-band is dispatched in
/// parallel. Planning and execution share this helper so the private dispatch
/// types cannot drift from their accounting.
#[cfg(feature = "parallel")]
pub(in crate::direct_cpu) fn parallel_ht_decode_transient_bytes(
    entry_capacity: usize,
    row_capacity: usize,
    workspace_capacity: usize,
) -> Result<usize> {
    super::rows::row_dispatch_transient_bytes::<
        crate::HtOwnedCodeBlockBatchJob,
        &[u8],
        &mut HtCodeBlockDecodeWorkspace,
    >(entry_capacity, row_capacity, workspace_capacity)
}
