// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;

use super::{
    default_metal_ht_chunk_limits, encode_metal_ht_batches_with_zero_layouts_in_encoder,
    new_compute_command_encoder, new_shared_buffer, Buffer, CommandBufferRef, DirectStatusCheck,
    Error, HtBatchInput, HtZeroLayout, J2kHtCleanupBatchJob, MetalRuntime,
};

pub(in crate::engine) struct StackedHtBand<'a> {
    pub(in crate::engine) cpu: crate::engine::HtCpuDecodeInput<'a>,
    pub(in crate::engine) execution_owner:
        &'a std::sync::Arc<crate::engine::PreparedHtExecutionOwner>,
    pub(in crate::engine) zero_layout: Option<HtZeroLayout<'a>>,
}

pub(in crate::engine) fn encode_stacked_ht_bands<'a>(
    runtime: &MetalRuntime,
    command: &CommandBufferRef,
    encoder: Option<&crate::metal_types::ComputeCommandEncoderRef>,
    bands: impl ExactSizeIterator<Item = StackedHtBand<'a>> + Clone,
    output: &Buffer,
    packed_detail_width: u32,
    length_error: &'static str,
) -> Result<(Vec<Buffer>, DirectStatusCheck), Error> {
    let encode = |encoder: &crate::metal_types::ComputeCommandEncoderRef| {
        let Some(first) = bands.clone().next() else {
            let empty = new_shared_buffer(&runtime.device, 1)?;
            return Ok((
                crate::batch_allocation::try_vec_from_array(
                    [empty.clone()],
                    "J2K Metal empty HT retained buffer",
                )?,
                DirectStatusCheck::Ht {
                    buffer: empty,
                    len: 0,
                    dispatches: 0,
                    refinement_dispatches: 0,
                    source_indices: None,
                    recyclable_status: None,
                },
            ));
        };
        let stride = first.cpu.output_len;
        let word_count = stride
            .checked_mul(bands.len())
            .ok_or_else(|| Error::MetalKernel {
                message: length_error.to_string(),
            })?;
        let batches = bands.enumerate().map(|(index, band)| DistinctHtBatch {
            payload: band.cpu.payload_source.as_ht_payload_source(),
            jobs: band.cpu.jobs,
            output_base: index * stride,
            execution_owner: band.execution_owner,
            zero_layout: band.zero_layout,
        });
        encode_distinct_ht_batches_to_buffer_in_encoder(
            runtime,
            encoder,
            batches,
            output,
            word_count,
            packed_detail_width,
        )
    };
    if let Some(encoder) = encoder {
        return encode(encoder);
    }
    let encoder = new_compute_command_encoder(command)?;
    let result = encode(&encoder);
    encoder.endEncoding();
    result
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(in crate::engine) struct DistinctHtBatch<'a> {
    pub(in crate::engine) payload: super::HtPayloadSource<'a>,
    pub(in crate::engine) jobs: &'a [J2kHtCleanupBatchJob],
    pub(in crate::engine) output_base: usize,
    pub(in crate::engine) execution_owner:
        &'a std::sync::Arc<crate::engine::PreparedHtExecutionOwner>,
    pub(in crate::engine) zero_layout: Option<HtZeroLayout<'a>>,
}

#[cfg(target_os = "macos")]
fn encode_distinct_ht_batches_to_buffer_in_encoder<'a>(
    runtime: &MetalRuntime,
    encoder: &crate::metal_types::ComputeCommandEncoderRef,
    batches: impl Iterator<Item = DistinctHtBatch<'a>> + Clone,
    output: &Buffer,
    output_word_count: usize,
    packed_detail_width: u32,
) -> Result<(Vec<Buffer>, DirectStatusCheck), Error> {
    let batch_count = batches.clone().count();
    let mut budget = crate::batch_allocation::BatchMetadataBudget::new(
        "HTJ2K MetalDirect distinct chunk submission",
    );
    let mut inputs = budget.try_vec(
        batch_count,
        "HTJ2K MetalDirect distinct chunk input descriptors",
    )?;
    let mut zero_layouts =
        budget.try_vec(batch_count, "HTJ2K MetalDirect distinct zero layouts")?;
    zero_layouts.extend(batches.clone().map_while(|batch| batch.zero_layout));
    inputs.extend(
        batches
            .enumerate()
            .map(|(source_index, batch)| HtBatchInput {
                source_index,
                payload: batch.payload,
                jobs: batch.jobs,
                output_base: batch.output_base,
                execution_owner: batch.execution_owner,
            }),
    );
    for input in &inputs {
        for job in input.jobs {
            let output_offset = (job.output_offset as usize)
                .checked_add(input.output_base)
                .ok_or_else(|| Error::MetalKernel {
                    message: "HTJ2K MetalDirect distinct output span overflow".to_string(),
                })?;
            let output_offset = u32::try_from(output_offset).map_err(|_| Error::MetalKernel {
                message: "HTJ2K MetalDirect distinct output span exceeds u32".to_string(),
            })?;
            let job_output_end = super::ht_output_word_count(
                output_offset,
                job.output_stride,
                job.width,
                job.height,
            )?;
            if job_output_end > output_word_count {
                return Err(Error::MetalStateInvariant {
                    state: "HTJ2K MetalDirect distinct output",
                    reason: "code-block output span exceeds the logical coefficient arena",
                });
            }
        }
    }

    encode_metal_ht_batches_with_zero_layouts_in_encoder(
        runtime,
        encoder,
        &inputs,
        (zero_layouts.len() == inputs.len()).then_some(zero_layouts.as_slice()),
        super::ht_chunks::HtOutput {
            buffer: output,
            words: output_word_count,
            packed_detail_width,
        },
        default_metal_ht_chunk_limits(),
    )
}
