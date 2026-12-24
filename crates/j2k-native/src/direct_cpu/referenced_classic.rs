// SPDX-License-Identifier: MIT OR Apache-2.0

//! Parse-free CPU execution for referenced classic JPEG 2000 plans.

use crate::error::{DecodingError, Result};
use crate::{
    try_reserve_decode_elements, J2kCodeBlockDecodeWorkspace, J2kOwnedSubBandPlan,
    J2kReferencedClassicPlan,
};

use super::allocation::prepare_referenced_classic_scratch;
use super::plan_view::ReferencedPlanView;
use super::referenced::{payload_slice, BlockWorkspaces, ReferencedDecoder};
use super::{
    checked_sub_band_job_output_range, code_block, prepare_sub_band_output, ClassicTaskWorkspace,
    DirectComponentBandScratch, J2kDirectCpuScratch, J2kDirectDecodedComponents,
    SubBandJobOutputRange,
};

/// Execute retained per-tile Gray/RGB/RGBA classic JPEG 2000 geometry
/// without reparsing packet headers.
///
/// Ordered compressed fragments are validated against `encoded_input` and
/// concatenated per code block in one retained scratch buffer. Reconstructed
/// component owners remain in `scratch` and are borrowed by the returned view.
#[doc(hidden)]
pub fn execute_referenced_classic_plan<'scratch>(
    plan: &J2kReferencedClassicPlan,
    encoded_input: &[u8],
    signed: bool,
    scratch: &'scratch mut J2kDirectCpuScratch,
) -> Result<J2kDirectDecodedComponents<'scratch>> {
    execute_referenced_classic_plan_from_payloads(
        plan,
        encoded_input,
        plan.payloads(),
        plan.ranges(),
        signed,
        scratch,
    )
}

/// Execute retained classic geometry from caller-flattened payload ranges.
///
/// Payload descriptors remain in geometry traversal order. Their fragment
/// ranges may point anywhere inside the shared `payload_arena`.
#[doc(hidden)]
pub fn execute_referenced_classic_plan_from_payloads<'scratch>(
    plan: &J2kReferencedClassicPlan,
    payload_arena: &[u8],
    payloads: &[crate::J2kClassicCodeBlockPayload],
    ranges: &[crate::J2kCodestreamRange],
    signed: bool,
    scratch: &'scratch mut J2kDirectCpuScratch,
) -> Result<J2kDirectDecodedComponents<'scratch>> {
    if payloads.len() != plan.payloads().len() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    validate_payload_ranges(payload_arena, payloads, ranges)?;
    let budget = prepare_referenced_classic_scratch(plan, scratch)?;
    ReferencedDecoder::classic(payload_arena, payloads, ranges).execute_planes(
        ReferencedPlanView::Classic(plan),
        signed,
        scratch,
        budget,
    )
}

/// Decode eligible retained grayscale or RGB geometry directly into dense native samples.
/// `planar` selects channel-first order for RGB. Unsupported geometry returns `false`
/// before the destination is written.
#[doc(hidden)]
pub fn execute_referenced_classic_native(
    plan: &J2kReferencedClassicPlan,
    input: &[u8],
    signed: bool,
    planar: bool,
    output: &mut [u8],
    scratch: &mut J2kDirectCpuScratch,
) -> Result<bool> {
    super::native_output::execute(
        ReferencedPlanView::Classic(plan),
        signed,
        planar,
        output,
        scratch,
        || validate_payload_ranges(input, plan.payloads(), plan.ranges()),
        |tile| {
            Ok(ReferencedDecoder::classic(
                input,
                super::native_output::tile_records(tile, plan.payloads())?,
                plan.ranges(),
            ))
        },
    )
}

pub(super) type ClassicWorkspaces<'a> =
    BlockWorkspaces<'a, J2kCodeBlockDecodeWorkspace, ClassicTaskWorkspace>;

pub(super) fn execute_classic_sub_band_with_workspaces(
    plan: &J2kOwnedSubBandPlan,
    bands: &mut DirectComponentBandScratch,
    payloads: &mut ClassicPayloadCursor<'_>,
    compressed_payload: &mut alloc::vec::Vec<u8>,
    workspaces: &mut ClassicWorkspaces<'_>,
) -> Result<()> {
    let (output, sub_band_width) =
        prepare_sub_band_output(bands, plan.band_id, plan.rect, plan.width, plan.height)?;
    #[cfg(feature = "parallel")]
    if decode_classic_sub_band_rows_parallel(
        plan,
        output,
        payloads,
        compressed_payload,
        workspaces,
    )? {
        return Ok(());
    }
    decode_classic_sub_band_jobs(
        plan,
        output,
        sub_band_width,
        payloads,
        compressed_payload,
        workspaces.main,
    )
}

fn decode_classic_sub_band_jobs(
    plan: &J2kOwnedSubBandPlan,
    output: &mut [f32],
    sub_band_width: usize,
    payloads: &mut ClassicPayloadCursor<'_>,
    compressed_payload: &mut alloc::vec::Vec<u8>,
    workspace: &mut J2kCodeBlockDecodeWorkspace,
) -> Result<()> {
    for job in &plan.jobs {
        if !job.data.is_empty() {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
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
        let data = payloads.next_data(compressed_payload)?;
        code_block::decode_classic(
            job,
            data,
            plan.irreversible_midpoint,
            &mut output[output_range],
            workspace,
        )?;
    }
    Ok(())
}

/// One row task's classic state: its code-block workspace and the buffer it
/// joins fragmented payloads into.
#[cfg(feature = "parallel")]
struct ClassicRowTask<'a> {
    workspace: &'a mut J2kCodeBlockDecodeWorkspace,
    payload: &'a mut alloc::vec::Vec<u8>,
}

/// Bytes owned together while a referenced classic sub-band is dispatched in
/// parallel. Planning and execution share this helper so the private
/// dispatch types cannot drift from their accounting.
#[cfg(feature = "parallel")]
pub(in crate::direct_cpu) fn parallel_classic_decode_transient_bytes(
    entry_capacity: usize,
    row_capacity: usize,
    workspace_capacity: usize,
) -> Result<usize> {
    super::referenced::rows::row_dispatch_transient_bytes::<
        crate::J2kOwnedCodeBlockBatchJob,
        ClassicFragments<'_>,
        ClassicRowTask<'_>,
    >(entry_capacity, row_capacity, workspace_capacity)
}

/// Decode a classic sub-band's rows of code blocks in parallel, each writing
/// its own rows of `output`. Each row task joins fragmented (multi-layer)
/// payloads in its own buffer: the main task in `compressed_payload`, every
/// extra one in its task workspace. Returns `false` without consuming
/// payloads when the blocks do not tile the sub-band in rows; the serial path
/// then decodes the sub-band. Every block decodes exactly as on the serial
/// path, so the samples are identical.
#[cfg(feature = "parallel")]
fn decode_classic_sub_band_rows_parallel(
    plan: &J2kOwnedSubBandPlan,
    output: &mut [f32],
    payloads: &mut ClassicPayloadCursor<'_>,
    compressed_payload: &mut alloc::vec::Vec<u8>,
    workspaces: &mut ClassicWorkspaces<'_>,
) -> Result<bool> {
    let encoded_input = payloads.encoded_input;
    let main = ClassicRowTask {
        workspace: &mut *workspaces.main,
        payload: compressed_payload,
    };
    let tasks = workspaces.tasks.iter_mut().map(|task| ClassicRowTask {
        workspace: &mut task.decode,
        payload: &mut task.payload,
    });
    super::referenced::rows::try_decode_rows(
        &plan.jobs,
        (plan.width, plan.height),
        output,
        payloads,
        (main, tasks),
        workspaces.budget,
        |entry, output, task| {
            let ClassicRowTask { workspace, payload } = task;
            let data = entry.data.join(encoded_input, payload)?;
            code_block::decode_classic(
                entry.job,
                data,
                plan.irreversible_midpoint,
                output,
                workspace,
            )
        },
    )
}

pub(super) fn validate_payload_ranges(
    encoded_input: &[u8],
    payloads: &[crate::J2kClassicCodeBlockPayload],
    ranges: &[crate::J2kCodestreamRange],
) -> Result<()> {
    let mut next_range = 0usize;
    for payload in payloads {
        if payload.first_range != next_range {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let end_range = payload
            .end_range()
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let fragments = ranges
            .get(payload.first_range..end_range)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let mut combined_length = 0usize;
        for range in fragments {
            payload_slice(encoded_input, *range)?;
            combined_length = combined_length
                .checked_add(range.length)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        }
        if combined_length != payload.combined_length {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        next_range = end_range;
    }
    if next_range != ranges.len() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(())
}

/// One code block's compressed payload as ordered input fragments; a
/// multi-layer codestream splits it over one fragment per contributing
/// layer.
#[derive(Clone, Copy)]
pub(super) struct ClassicFragments<'plan> {
    ranges: &'plan [crate::J2kCodestreamRange],
    combined_length: usize,
}

impl<'plan> ClassicFragments<'plan> {
    /// The payload bytes: the input slice itself for one fragment, else the
    /// fragments joined in `combined`.
    fn join<'scratch>(
        self,
        encoded_input: &'plan [u8],
        combined: &'scratch mut alloc::vec::Vec<u8>,
    ) -> Result<&'scratch [u8]>
    where
        'plan: 'scratch,
    {
        if let [range] = self.ranges {
            if range.length != self.combined_length {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            return payload_slice(encoded_input, *range);
        }

        combined.clear();
        try_reserve_decode_elements(combined, self.combined_length)?;
        for range in self.ranges {
            combined.extend_from_slice(payload_slice(encoded_input, *range)?);
        }
        if combined.len() != self.combined_length {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        Ok(combined)
    }
}

pub(super) struct ClassicPayloadCursor<'plan> {
    encoded_input: &'plan [u8],
    payloads: &'plan [crate::J2kClassicCodeBlockPayload],
    ranges: &'plan [crate::J2kCodestreamRange],
    next: usize,
}

impl<'plan> ClassicPayloadCursor<'plan> {
    pub(super) fn new(
        payloads: &'plan [crate::J2kClassicCodeBlockPayload],
        ranges: &'plan [crate::J2kCodestreamRange],
        encoded_input: &'plan [u8],
    ) -> Self {
        Self {
            encoded_input,
            payloads,
            ranges,
            next: 0,
        }
    }

    fn next_data<'scratch>(
        &mut self,
        combined: &'scratch mut alloc::vec::Vec<u8>,
    ) -> Result<&'scratch [u8]>
    where
        'plan: 'scratch,
    {
        self.next_fragments()?.join(self.encoded_input, combined)
    }

    /// The next payload's input fragments.
    fn next_fragments(&mut self) -> Result<ClassicFragments<'plan>> {
        let payload = self
            .payloads
            .get(self.next)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        self.next = self
            .next
            .checked_add(1)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let end_range = payload
            .end_range()
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let ranges = self
            .ranges
            .get(payload.first_range..end_range)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        Ok(ClassicFragments {
            ranges,
            combined_length: payload.combined_length,
        })
    }

    pub(super) fn ensure_exhausted(&self) -> Result<()> {
        super::ensure_payload_cursor_exhausted(self.next, self.payloads.len())
    }
}

#[cfg(feature = "parallel")]
impl<'plan> super::referenced::rows::RowPayloads for ClassicPayloadCursor<'plan> {
    type Job = crate::J2kOwnedCodeBlockBatchJob;
    type Data = ClassicFragments<'plan>;

    fn position(&self) -> usize {
        self.next
    }
    fn rewind(&mut self, checkpoint: usize) {
        self.next = checkpoint;
    }

    fn validate_job(job: &Self::Job) -> Result<()> {
        if !job.data.is_empty() {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        Ok(())
    }

    fn next_for_row(&mut self, _job: &Self::Job) -> Result<Option<Self::Data>> {
        self.next_fragments().map(Some)
    }
}

#[cfg(test)]
mod tests;
