// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::metal_types::Buffer;

use crate::engine::decode_dispatch::{
    encode_distinct_classic_batches_in_command_buffer,
    encode_distinct_classic_batches_to_buffer_in_encoder, DistinctClassicBatch,
};
use crate::engine::{
    decode_classic_inputs_on_cpu_with_plan_cache, direct_preflight_invariant,
    take_f32_scratch_buffer, ClassicCpuDecodeInput, DirectTier1Mode, Error, PreparedClassicSubBand,
    PreparedClassicSubBandGroup, PreparedDirectGrayscalePlan, PreparedDirectGrayscaleStep,
};

use super::super::resources::DirectBandSlice;
use super::super::validation::{
    checked_f32_band_offset, checked_f32_batch_span, checked_f32_dimension_span,
    checked_f32_instance_offset, CheckedF32BatchSpan,
};
use super::{try_collect_submission_items, SubmissionContext};

impl SubmissionContext<'_, '_, '_> {
    pub(super) fn submit_classic_group(
        &mut self,
        first: &PreparedDirectGrayscalePlan,
        step_idx: usize,
        group: &PreparedClassicSubBandGroup,
    ) -> Result<(), Error> {
        let mut metadata_budget = self
            .tier1_submission_budget::<PreparedClassicSubBandGroup, ClassicCpuDecodeInput<'_>>(
                "J2K Metal stacked classic group submission metadata",
            )?;
        let groups = try_collect_submission_items(
            &mut metadata_budget,
            self.plans.iter().map(|plan| {
                plan.classic_group_starting_at(step_idx).ok_or_else(|| {
                    direct_preflight_invariant(
                        "classic group step mismatch in stacked component batch",
                    )
                })
            }),
            "J2K Metal stacked classic group references",
        )?;
        let span = checked_f32_batch_span(
            group.total_coefficients,
            self.count,
            "J2K MetalDirect stacked classic group",
        )?;
        let (buffer, shared_offset_bytes) = self.submit_classic_coefficients(
            first,
            step_idx,
            &span,
            groups.iter().map(|group| {
                (
                    ClassicCpuDecodeInput {
                        coded_data: &group.coded_data,
                        segments: &group.segments,
                        jobs: &group.jobs,
                        output_len: group.total_coefficients,
                    },
                    group.zero_fill,
                )
            }),
            &mut metadata_budget,
            "J2K Metal stacked classic group CPU inputs",
        )?;

        for (instance_idx, bands) in self.resources.band_sets.iter_mut().enumerate() {
            let source_idx = if self.broadcast_tier1_inputs {
                0
            } else {
                instance_idx
            };
            for member in &groups[source_idx].members {
                bands.push(DirectBandSlice {
                    band_id: member.band_id,
                    buffer: buffer.clone(),
                    offset_bytes: checked_shared_offset(
                        shared_offset_bytes,
                        checked_f32_band_offset(
                            &span,
                            source_idx,
                            member.offset_elements,
                            member.window,
                            "J2K MetalDirect stacked classic group member",
                        )?,
                    )?,
                    window: member.window,
                });
            }
        }
        Ok(())
    }

    /// Coefficients of a step decoded by a dispatch shared with other groups.
    fn submit_classic_coefficients<'a>(
        &mut self,
        first: &PreparedDirectGrayscalePlan,
        step: usize,
        span: &CheckedF32BatchSpan,
        inputs: impl ExactSizeIterator<Item = (ClassicCpuDecodeInput<'a>, bool)> + Clone,
        budget: &mut crate::batch_allocation::BatchMetadataBudget,
        cpu_label: &'static str,
    ) -> Result<(Buffer, usize), Error> {
        match self.tier1_mode {
            DirectTier1Mode::Metal if self.shared_classic_tier1.is_some() => {
                self.take_shared_classic_step(step, span)
            }
            DirectTier1Mode::Metal => {
                let output = take_f32_scratch_buffer(self.runtime, span.total_elements)?;
                let per_instance_len = inputs
                    .clone()
                    .next()
                    .map_or(0, |(input, _)| input.output_len);
                let batches =
                    inputs
                        .enumerate()
                        .map(|(index, (input, zero_fill))| DistinctClassicBatch {
                            coded_data: input.coded_data,
                            jobs: input.jobs,
                            segments: input.segments,
                            output_base: index * per_instance_len,
                            output_len: per_instance_len,
                            zero_fill,
                        });
                let (buffers, status) = if let Some(encoder) = self.compute_encoder {
                    encode_distinct_classic_batches_to_buffer_in_encoder(
                        self.runtime,
                        encoder,
                        batches,
                        &output.buffer,
                        self.scratch_buffers,
                    )?
                } else {
                    encode_distinct_classic_batches_in_command_buffer(
                        self.runtime,
                        self.command_buffers.default,
                        batches,
                        &output.buffer,
                        self.scratch_buffers,
                    )?
                };
                Ok((self.retain_metal_tier1_output(output, buffers, status)?, 0))
            }
            DirectTier1Mode::CpuUpload => {
                let buffer = self.prepare_cpu_band_buffer(
                    step,
                    span.per_instance_elements,
                    inputs.map(|(input, _)| input),
                    budget,
                    cpu_label,
                    |inputs, counters| {
                        decode_classic_inputs_on_cpu_with_plan_cache(first, step, inputs, counters)
                    },
                )?;
                Ok((buffer, 0))
            }
        }
    }

    fn take_shared_classic_step(
        &mut self,
        step_idx: usize,
        span: &CheckedF32BatchSpan,
    ) -> Result<(Buffer, usize), Error> {
        let shared = self
            .shared_classic_tier1
            .as_deref_mut()
            .ok_or_else(|| direct_preflight_invariant("shared classic Tier-1 is missing"))?;
        let (buffer, offset) = shared.take_step(
            step_idx,
            span.per_instance_elements,
            span.instance_count,
            self.status_checks,
        )?;
        // An empty step may sit at the arena's end. Its bands are never read,
        // so bind the arena's valid placeholder start.
        Ok((buffer, if span.total_elements == 0 { 0 } else { offset }))
    }

    pub(super) fn submit_classic_sub_band(
        &mut self,
        first: &PreparedDirectGrayscalePlan,
        step_idx: usize,
        sub_band: &PreparedClassicSubBand,
    ) -> Result<(), Error> {
        let mut metadata_budget = self
            .tier1_submission_budget::<PreparedClassicSubBand, ClassicCpuDecodeInput<'_>>(
                "J2K Metal stacked classic sub-band submission metadata",
            )?;
        let sub_bands = try_collect_submission_items(
            &mut metadata_budget,
            self.plans
                .iter()
                .map(|plan| match plan.steps.get(step_idx) {
                    Some(PreparedDirectGrayscaleStep::ClassicSubBand(other)) => Ok(other),
                    _ => Err(direct_preflight_invariant(
                        "classic sub-band step mismatch in stacked component batch",
                    )),
                }),
            "J2K Metal stacked classic sub-band references",
        )?;
        let span = checked_f32_dimension_span(
            sub_band.width,
            sub_band.height,
            self.count,
            "J2K MetalDirect stacked classic sub-band",
        )?;
        let (buffer, shared_offset_bytes) = self.submit_classic_coefficients(
            first,
            step_idx,
            &span,
            sub_bands.iter().map(|sub_band| {
                (
                    ClassicCpuDecodeInput {
                        coded_data: &sub_band.coded_data,
                        segments: &sub_band.segments,
                        jobs: &sub_band.jobs,
                        output_len: span.per_instance_elements,
                    },
                    sub_band.zero_fill,
                )
            }),
            &mut metadata_budget,
            "J2K Metal stacked classic sub-band CPU inputs",
        )?;

        for (instance_idx, bands) in self.resources.band_sets.iter_mut().enumerate() {
            let source_idx = if self.broadcast_tier1_inputs {
                0
            } else {
                instance_idx
            };
            let source_sub_band = sub_bands[source_idx];
            bands.push(DirectBandSlice {
                band_id: source_sub_band.band_id,
                buffer: buffer.clone(),
                offset_bytes: checked_shared_offset(
                    shared_offset_bytes,
                    checked_f32_instance_offset(
                        &span,
                        source_idx,
                        "J2K MetalDirect stacked classic sub-band",
                    )?,
                )?,
                window: source_sub_band.window(),
            });
        }
        Ok(())
    }
}

/// Byte offset of a band inside a Tier-1 output that starts `base` bytes into
/// its buffer.
fn checked_shared_offset(base: usize, offset: usize) -> Result<usize, Error> {
    base.checked_add(offset).ok_or_else(|| Error::MetalKernel {
        message: "J2K MetalDirect shared classic Tier-1 band offset overflow".to_string(),
    })
}
