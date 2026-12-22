// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use crate::engine::direct_grayscale_execute::{
    extend_preallocated_retained_buffers, upload_cpu_decoded_coefficients,
};
use crate::engine::{elapsed_us, CpuTier1DecodeSubstageCounters};
use crate::metal_types::{prelude::*, Buffer, ComputeCommandEncoderRef};

use crate::batch_allocation::{BatchMetadataBudget, BatchMetadataRequest};

use super::super::{
    metal_profile_stages_enabled, DirectColorBatchCommandBuffers, DirectHybridStageTimings,
    DirectScratchBuffer, DirectStatusCheck, DirectTier1Mode, Error, FlattenedCpuTier1Cache,
    MetalRuntime, PreparedDirectGrayscalePlan, PreparedDirectGrayscaleStep,
    SharedClassicTier1Group,
};
use super::resources::StackedComponentResources;
use super::validation::StackedComponentBatchPlan;
use super::{StackedDirectComponentPlaneBatchRequest, StackedGrayOutput};

mod classic_tier1;
mod final_store;
mod ht_tier1;
mod reconstruction;

struct SubmissionContext<'a, 'p, 'r> {
    runtime: &'a MetalRuntime,
    command_buffers: DirectColorBatchCommandBuffers<'a>,
    compute_encoder: Option<&'a ComputeCommandEncoderRef>,
    plans: &'a [&'p PreparedDirectGrayscalePlan],
    component_idx: usize,
    flattened_cpu_tier1_cache: Option<&'a FlattenedCpuTier1Cache>,
    shared_classic_tier1: Option<&'a mut SharedClassicTier1Group>,
    tier1_mode: DirectTier1Mode,
    stage_timings: &'a mut DirectHybridStageTimings,
    retained_buffers: &'a mut Vec<Buffer>,
    status_checks: &'a mut Vec<DirectStatusCheck>,
    scratch_buffers: &'a mut Vec<DirectScratchBuffer>,
    count: usize,
    broadcast_tier1_inputs: bool,
    profile_stages: bool,
    round_centered_store: bool,
    /// Where the last wavelet level may store a grayscale group directly.
    gray_output: Option<StackedGrayOutput<'a>>,
    resources: &'r mut StackedComponentResources,
}

impl SubmissionContext<'_, '_, '_> {
    fn tier1_submission_budget<Band, Input>(
        &self,
        what: &'static str,
    ) -> Result<BatchMetadataBudget, Error> {
        let input_count = planned_cpu_input_count(
            self.tier1_mode,
            self.flattened_cpu_tier1_cache.is_some(),
            self.broadcast_tier1_inputs,
            self.plans.len(),
        );
        let budget = BatchMetadataBudget::new(what);
        budget.preflight(&[
            BatchMetadataRequest::of::<&Band>(self.plans.len()),
            BatchMetadataRequest::of::<Input>(input_count),
        ])?;
        Ok(budget)
    }

    fn retain_metal_tier1_output(
        &mut self,
        output: DirectScratchBuffer,
        buffers: Vec<Buffer>,
        status: DirectStatusCheck,
    ) -> Result<Buffer, Error> {
        if let Some(encoder) = self.compute_encoder {
            encoder.memory_barrier_with_resources(&[&output.buffer]);
        }
        extend_preallocated_retained_buffers(self.retained_buffers, buffers)?;
        self.status_checks.push(status);
        let buffer = output.buffer.clone();
        self.scratch_buffers.push(output);
        Ok(buffer)
    }

    fn prepare_cpu_band_buffer<I>(
        &mut self,
        step_idx: usize,
        per_instance_len: usize,
        inputs: impl ExactSizeIterator<Item = I>,
        budget: &mut BatchMetadataBudget,
        what: &'static str,
        decode: impl FnOnce(&[I], Option<&CpuTier1DecodeSubstageCounters>) -> Result<Vec<f32>, Error>,
    ) -> Result<Buffer, Error> {
        let count = if self.broadcast_tier1_inputs {
            inputs.len().min(1)
        } else {
            inputs.len()
        };
        if let Some(cache) = self.flattened_cpu_tier1_cache {
            return cache.buffer_for(self.component_idx, step_idx, per_instance_len, count);
        }

        let inputs = try_collect_submission_items(budget, inputs.take(count).map(Ok), what)?;
        let started = self.profile_stages.then(Instant::now);
        let counters = self
            .profile_stages
            .then(CpuTier1DecodeSubstageCounters::default);
        let coefficients = decode(&inputs, counters.as_ref())?;
        if let Some(started) = started {
            self.stage_timings.cpu_tier1 += elapsed_us(started);
        }
        if let Some(counters) = counters {
            counters.add_to_stage_timings(self.stage_timings);
        }

        let started = self.profile_stages.then(Instant::now);
        let buffer =
            upload_cpu_decoded_coefficients(self.runtime, &coefficients, self.retained_buffers)?;
        if let Some(started) = started {
            self.stage_timings.coefficient_upload += elapsed_us(started);
        }
        Ok(buffer)
    }
}

fn planned_cpu_input_count(
    mode: DirectTier1Mode,
    has_flattened_cache: bool,
    broadcast: bool,
    item_count: usize,
) -> usize {
    if mode != DirectTier1Mode::CpuUpload || has_flattened_cache {
        0
    } else if broadcast {
        item_count.min(1)
    } else {
        item_count
    }
}

fn try_collect_submission_items<T>(
    budget: &mut BatchMetadataBudget,
    mut items: impl ExactSizeIterator<Item = Result<T, Error>>,
    what: &'static str,
) -> Result<Vec<T>, Error> {
    let mut values = budget.try_vec(items.len(), what)?;
    for item in &mut items {
        values.push(item?);
    }
    Ok(values)
}

pub(super) fn submit_stacked_component_commands<'a, 'p>(
    request: StackedDirectComponentPlaneBatchRequest<'a, 'p>,
    shared_classic_tier1: Option<&'a mut SharedClassicTier1Group>,
    gray_output: Option<StackedGrayOutput<'a>>,
    plan: &StackedComponentBatchPlan<'p>,
    resources: &mut StackedComponentResources,
) -> Result<(), Error> {
    let StackedDirectComponentPlaneBatchRequest {
        runtime,
        command_buffers,
        compute_encoder,
        plans,
        component_idx,
        flattened_cpu_tier1_cache,
        tier1_mode,
        stage_timings,
        retained_buffers,
        status_checks,
        scratch_buffers,
    } = request;
    let profile_stages = tier1_mode == DirectTier1Mode::CpuUpload && metal_profile_stages_enabled();
    let mut context = SubmissionContext {
        runtime,
        command_buffers,
        compute_encoder,
        plans,
        component_idx,
        flattened_cpu_tier1_cache,
        shared_classic_tier1,
        tier1_mode,
        stage_timings,
        retained_buffers,
        status_checks,
        scratch_buffers,
        count: plan.count,
        broadcast_tier1_inputs: plan.broadcast_tier1_inputs,
        profile_stages,
        round_centered_store: plan.first.round_centered_store,
        gray_output,
        resources,
    };

    let first = plan.first;
    let mut step_idx = 0;
    while step_idx < first.steps.len() {
        if let Some(group) = first.classic_group_starting_at(step_idx) {
            context.submit_classic_group(first, step_idx, group)?;
            step_idx = group.end_step;
            continue;
        }
        if let Some(group) = first.ht_group_starting_at(step_idx) {
            context.submit_ht_group(first, step_idx, group)?;
            step_idx = group.end_step;
            continue;
        }

        match &first.steps[step_idx] {
            PreparedDirectGrayscaleStep::ClassicSubBand(sub_band) => {
                context.submit_classic_sub_band(first, step_idx, sub_band)?;
            }
            PreparedDirectGrayscaleStep::HtSubBand(sub_band) => {
                context.submit_ht_sub_band(first, step_idx, sub_band)?;
            }
            PreparedDirectGrayscaleStep::Idwt(idwt) => {
                if let Some(PreparedDirectGrayscaleStep::Store(store)) =
                    first.steps.get(step_idx + 1)
                {
                    if step_idx + 2 == first.steps.len()
                        && context.submit_idwt_into_gray_output(step_idx, idwt, store)?
                    {
                        step_idx += 2;
                        continue;
                    }
                }
                context.submit_idwt(step_idx, idwt)?;
            }
            PreparedDirectGrayscaleStep::Store(store) => {
                context.submit_store(step_idx, store)?;
            }
        }
        step_idx += 1;
    }

    Ok(())
}
