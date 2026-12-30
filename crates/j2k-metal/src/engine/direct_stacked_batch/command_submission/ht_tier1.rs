// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::engine::decode_dispatch::{encode_stacked_ht_bands, StackedHtBand};
use crate::engine::{
    decode_ht_inputs_on_cpu_with_plan_cache, direct_preflight_invariant, take_f32_scratch_buffer,
    DirectTier1Mode, Error, HtCpuDecodeInput, PreparedDirectGrayscalePlan,
    PreparedDirectGrayscaleStep, PreparedHtSubBand, PreparedHtSubBandGroup,
};

use super::super::resources::DirectBandSlice;
use super::super::validation::{
    checked_f32_band_offset, checked_f32_batch_span, checked_f32_dimension_span,
    checked_f32_instance_offset,
};
use super::{try_collect_submission_items, SubmissionContext};

impl SubmissionContext<'_, '_, '_> {
    fn decode_ht_coefficients<'a>(
        &mut self,
        first: &PreparedDirectGrayscalePlan,
        step: usize,
        span: &super::super::validation::CheckedF32BatchSpan,
        bands: impl ExactSizeIterator<Item = StackedHtBand<'a>> + Clone,
        budget: &mut crate::batch_allocation::BatchMetadataBudget,
        labels: (&'static str, &'static str),
    ) -> Result<crate::metal_types::Buffer, Error> {
        match self.tier1_mode {
            DirectTier1Mode::Metal => {
                let output = take_f32_scratch_buffer(self.runtime, span.total_elements)?;
                let (buffers, status) = encode_stacked_ht_bands(
                    self.runtime,
                    self.command_buffers.default,
                    self.compute_encoder,
                    bands,
                    &output.buffer,
                    if step == 0 {
                        self.packed_detail_width
                    } else {
                        0
                    },
                    labels.0,
                )?;
                self.retain_metal_tier1_output(output, buffers, status)
            }
            DirectTier1Mode::CpuUpload => self.prepare_cpu_band_buffer(
                step,
                span.per_instance_elements,
                bands.map(|band| band.cpu),
                budget,
                labels.1,
                |inputs, counters| {
                    decode_ht_inputs_on_cpu_with_plan_cache(first, step, inputs, counters)
                },
            ),
        }
    }

    pub(super) fn submit_ht_group(
        &mut self,
        first: &PreparedDirectGrayscalePlan,
        step_idx: usize,
        group: &PreparedHtSubBandGroup,
    ) -> Result<(), Error> {
        let mut metadata_budget = self
            .tier1_submission_budget::<PreparedHtSubBandGroup, HtCpuDecodeInput<'_>>(
                "J2K Metal stacked HT group submission metadata",
            )?;
        let groups = try_collect_submission_items(
            &mut metadata_budget,
            self.plans.iter().map(|plan| {
                plan.ht_group_starting_at(step_idx).ok_or_else(|| {
                    direct_preflight_invariant("HT group step mismatch in stacked component batch")
                })
            }),
            "J2K Metal stacked HT group references",
        )?;
        let span = checked_f32_batch_span(
            group.total_coefficients,
            self.count,
            "J2K MetalDirect stacked HT group",
        )?;
        let buffer = self.decode_ht_coefficients(
            first,
            step_idx,
            &span,
            groups.iter().map(|group| StackedHtBand {
                cpu: HtCpuDecodeInput {
                    payload_source: &group.payload_source,
                    jobs: &group.jobs,
                    output_len: group.total_coefficients,
                },
                execution_owner: &group.execution_owner,
                zero_layout: Some(group.zero_layout()),
            }),
            &mut metadata_budget,
            (
                "HTJ2K MetalDirect distinct group output length overflow",
                "J2K Metal stacked HT group CPU inputs",
            ),
        )?;

        for (instance_idx, bands) in self.resources.band_sets.iter_mut().enumerate() {
            let source_idx = if self.broadcast_tier1_inputs {
                0
            } else {
                instance_idx
            };
            let source_group = groups[source_idx];
            for member in &source_group.members {
                bands.push(DirectBandSlice {
                    band_id: member.band_id,
                    buffer: buffer.clone(),
                    offset_bytes: checked_f32_band_offset(
                        &span,
                        source_idx,
                        member.offset_elements,
                        member.window,
                        "J2K MetalDirect stacked HT group member",
                    )?,
                    window: member.window,
                });
            }
        }
        Ok(())
    }

    pub(super) fn submit_ht_sub_band(
        &mut self,
        first: &PreparedDirectGrayscalePlan,
        step_idx: usize,
        sub_band: &PreparedHtSubBand,
    ) -> Result<(), Error> {
        let mut metadata_budget = self
            .tier1_submission_budget::<PreparedHtSubBand, HtCpuDecodeInput<'_>>(
                "J2K Metal stacked HT sub-band submission metadata",
            )?;
        let sub_bands = try_collect_submission_items(
            &mut metadata_budget,
            self.plans
                .iter()
                .map(|plan| match plan.steps.get(step_idx) {
                    Some(PreparedDirectGrayscaleStep::HtSubBand(other)) => Ok(other),
                    _ => Err(direct_preflight_invariant(
                        "HT sub-band step mismatch in stacked component batch",
                    )),
                }),
            "J2K Metal stacked HT sub-band references",
        )?;
        let span = checked_f32_dimension_span(
            sub_band.width,
            sub_band.height,
            self.count,
            "J2K MetalDirect stacked HT sub-band",
        )?;
        let buffer = self.decode_ht_coefficients(
            first,
            step_idx,
            &span,
            sub_bands.iter().map(|sub_band| StackedHtBand {
                cpu: HtCpuDecodeInput {
                    payload_source: &sub_band.payload_source,
                    jobs: &sub_band.jobs,
                    output_len: span.per_instance_elements,
                },
                execution_owner: &sub_band.execution_owner,
                zero_layout: None,
            }),
            &mut metadata_budget,
            (
                "HTJ2K MetalDirect distinct sub-band output length overflow",
                "J2K Metal stacked HT sub-band CPU inputs",
            ),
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
                offset_bytes: checked_f32_instance_offset(
                    &span,
                    source_idx,
                    "J2K MetalDirect stacked HT sub-band",
                )?,
                window: source_sub_band.window(),
            });
        }
        Ok(())
    }
}
