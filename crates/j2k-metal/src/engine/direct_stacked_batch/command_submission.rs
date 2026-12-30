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
use super::{StackedDirectComponentPlaneBatchRequest, StackedStore};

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
    packed_detail_width: u32,
    profile_stages: bool,
    round_centered_store: bool,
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

fn supports_packed_job(job: &crate::engine::abi::J2kHtCleanupBatchJob, max_bitplanes: u32) -> bool {
    job.width == 64
        && job.height == 64
        && job.output_offset.is_multiple_of(2)
        && (1..=max_bitplanes).contains(&job.num_bitplanes)
        && job.roi_shift == 0
        && job.irreversible_midpoint == 0
        && job.dequantization_step.to_bits() == 1.0_f32.to_bits()
}

// WHY: Stored planes must fit i16. Each 5/3 level adds at most
// HL + LH + HH + 6 to LL (`reversible_range::sample_bound` in j2k-native), so
// 12-bit coefficients stay within 7 * 4095 + 12 after two levels. The last
// level goes straight to RGB and is never narrowed.
fn packs_all_coefficients(plan: &PreparedDirectGrayscalePlan) -> bool {
    let Some(group) = plan.ht_group_starting_at(0) else {
        return false;
    };
    let [levels @ .., PreparedDirectGrayscaleStep::Store(_)] = &plan.steps[group.end_step..] else {
        return false;
    };
    if !(2..=3).contains(&levels.len()) {
        return false;
    }
    let mut side = plan.dimensions.0 >> levels.len();
    if side < 64 || group.total_coefficients != (plan.dimensions.0 as usize).pow(2) {
        return false;
    }
    for level in levels {
        let PreparedDirectGrayscaleStep::Idwt(idwt) = level else {
            return false;
        };
        let step = &idwt.step;
        if step.transform != crate::engine::J2kWaveletTransform::Reversible53
            || [step.ll, step.hl, step.lh, step.hh]
                .iter()
                .any(|r| (r.x0, r.y0, r.x1, r.y1) != (0, 0, side, side))
            || (step.rect.x0, step.rect.y0, step.rect.x1, step.rect.y1)
                != (0, 0, side * 2, side * 2)
            || idwt.output_window != j2k_native::J2kRequiredBandRegion::full(side * 2, side * 2)
        {
            return false;
        }
        side *= 2;
    }
    group.members.iter().all(|member| {
        let w = member.window.width();
        w.is_power_of_two()
            && w >= 64
            && member.window == j2k_native::J2kRequiredBandRegion::full(w, w)
            && member.offset_elements.is_multiple_of((w as usize).pow(2))
    }) && group.jobs.iter().all(|job| supports_packed_job(job, 12))
}

const PACK_ALL: u32 = u32::MAX;

fn packed_detail_geometry(
    plans: &[&PreparedDirectGrayscalePlan],
    target: Option<&StackedStore<'_>>,
) -> Option<(u32, usize)> {
    use crate::engine::direct_grayscale_execute::final_identity_stored_level;

    let Some(StackedStore::Rgb8 { pack, .. }) = target else {
        return None;
    };
    let width = pack.width;
    let side = width / 2;
    // WHY: `ht_packed_params` recovers block offsets with a mask, so packed
    // bands must be square powers of two that start at multiples of `span`.
    // Small batches do not recover the cost of packing.
    let span = side.checked_mul(side)?;
    let pixels = (plans.len() / 3)
        .checked_mul(width as usize)?
        .checked_mul(width as usize)?;
    if width != pack.height || !width.is_power_of_two() || side < 64 || pixels < 4 * 1024 * 1024 {
        return None;
    }
    for plan in plans {
        let group = plan.ht_group_starting_at(0)?;
        let level = &final_identity_stored_level(plan, plan.dimensions)?.step;
        if !group.zero_rects.is_empty() || !group.total_coefficients.is_multiple_of(span as usize) {
            return None;
        }
        // WHY: The two cleanup passes use stride to identify the three
        // detail bands. No other band in the group may share that stride.
        let mut found = [false; 3];
        let ids = [level.hl_band_id, level.lh_band_id, level.hh_band_id];
        for band in &group.members {
            let Some(index) = ids.iter().position(|&id| id == band.band_id) else {
                if band.window.width() == side {
                    return None;
                }
                continue;
            };
            if band.window != j2k_native::J2kRequiredBandRegion::full(side, side)
                || !band.offset_elements.is_multiple_of(span as usize)
            {
                return None;
            }
            found[index] = true;
        }
        // WHY: With no ROI or scaling, the magnitude shift leaves at most
        // 15 bits and every signed coefficient round-trips through i16.
        if !found.into_iter().all(|present| present)
            || !group.jobs.iter().all(|job| {
                job.number_of_coding_passes == 1
                    && job.refinement_length == 0
                    && (job.output_stride != side || supports_packed_job(job, 15))
            })
        {
            return None;
        }
    }
    Some((side, pixels))
}

fn coefficient_packing(
    runtime: &MetalRuntime,
    plans: &[&PreparedDirectGrayscalePlan],
    target: Option<&StackedStore<'_>>,
) -> Result<u32, Error> {
    use crate::engine::decode_dispatch::supports_fused_2d_idwt;

    let Some((side, pixels)) = packed_detail_geometry(plans, target) else {
        return Ok(0);
    };
    let kernels = runtime.decode()?;
    if !crate::engine::resident_codestream::supports_packed_ht_details(kernels)
        || !supports_fused_2d_idwt(
            kernels,
            &kernels.idwt53_stacked_mct_rgb8_i16,
            side * 2,
            side * 2,
        )
    {
        return Ok(0);
    }
    if supports_fused_2d_idwt(
        kernels,
        &kernels.idwt_reversible53_fused_2d_batched,
        side,
        side,
    ) && plans.iter().all(|plan| packs_all_coefficients(plan))
    {
        return Ok(PACK_ALL);
    }
    Ok(if pixels >= 16 * 1024 * 1024 { side } else { 0 })
}

pub(super) fn submit_stacked_component_commands<'a, 'p>(
    request: StackedDirectComponentPlaneBatchRequest<'a, 'p>,
    shared_classic_tier1: Option<&'a mut SharedClassicTier1Group>,
    target: Option<&StackedStore<'_>>,
    plan: &StackedComponentBatchPlan<'p>,
    resources: &mut StackedComponentResources,
) -> Result<bool, Error> {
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
    let packed_detail_width = if tier1_mode == DirectTier1Mode::Metal {
        coefficient_packing(runtime, plans, target)?
    } else {
        0
    };
    #[cfg(test)]
    crate::engine::test_counters::record_ht_coefficient_packing(packed_detail_width);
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
        packed_detail_width,
        profile_stages,
        round_centered_store: plan.first.round_centered_store,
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
                if let [PreparedDirectGrayscaleStep::Store(store)] = &first.steps[step_idx + 1..] {
                    match target {
                        Some(StackedStore::Gray(output)) => {
                            if context
                                .submit_idwt_into_gray_output(step_idx, idwt, store, *output)?
                            {
                                return Ok(true);
                            }
                        }
                        Some(StackedStore::Rgb8 { destination, pack }) => {
                            context.submit_idwt_into_rgb8(step_idx, idwt, destination, pack)?;
                            return Ok(true);
                        }
                        None => {}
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

    Ok(false)
}
