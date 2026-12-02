// SPDX-License-Identifier: MIT OR Apache-2.0

//! Actual retained host/device accounting for prepared direct-plan owners.

use core::mem::size_of;

use super::{
    ClassicTier1Inputs, PreparedClassicSubBand, PreparedClassicSubBandGroup,
    PreparedDirectColorPlan, PreparedDirectGrayscalePlan, PreparedDirectGrayscaleStep,
    PreparedHtExecutionOwner, PreparedHtPayloadSource, PreparedHtSubBand, PreparedHtSubBandGroup,
};
use crate::engine::abi::{J2kClassicCleanupBatchJob, J2kClassicSegment, J2kHtCleanupBatchJob};
use crate::engine::direct_tier1_input_buffer_bytes;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PreparedPlanRetainedBytes {
    pub(crate) host: usize,
    pub(crate) device: usize,
}

impl PreparedPlanRetainedBytes {
    fn include_host_capacity<T>(&mut self, capacity: usize) -> Result<(), &'static str> {
        let bytes = capacity
            .checked_mul(size_of::<T>())
            .ok_or("prepared-plan host capacity overflow")?;
        self.host = self
            .host
            .checked_add(bytes)
            .ok_or("prepared-plan aggregate host byte overflow")?;
        Ok(())
    }

    fn include_host_bytes(&mut self, bytes: usize) -> Result<(), &'static str> {
        self.host = self
            .host
            .checked_add(bytes)
            .ok_or("prepared-plan aggregate host byte overflow")?;
        Ok(())
    }

    fn include_device_bytes(&mut self, bytes: usize) -> Result<(), &'static str> {
        self.device = self
            .device
            .checked_add(bytes)
            .ok_or("prepared-plan aggregate device byte overflow")?;
        Ok(())
    }

    /// Charges the Tier-1 input buffers whether or not a reader has built them
    /// yet. The cache weighs a plan once, at insertion, so this keeps buffers
    /// built later inside its device cap.
    fn include_classic_tier1_inputs(
        &mut self,
        inputs: &ClassicTier1Inputs,
        coded_data: &[u8],
        jobs: &[J2kClassicCleanupBatchJob],
        segments: &[J2kClassicSegment],
    ) -> Result<(), &'static str> {
        self.include_device_bytes(direct_tier1_input_buffer_bytes(coded_data, inputs.mode))?;
        self.include_device_bytes(direct_tier1_input_buffer_bytes(jobs, inputs.mode))?;
        self.include_device_bytes(direct_tier1_input_buffer_bytes(segments, inputs.mode))
    }
}

impl PreparedDirectGrayscalePlan {
    pub(crate) fn retained_cache_bytes(&self) -> Result<PreparedPlanRetainedBytes, &'static str> {
        let mut retained = PreparedPlanRetainedBytes::default();
        include_grayscale_plan(&mut retained, self)?;
        Ok(retained)
    }

    /// Bytes of the encoded inputs that HT payload ranges point into, each
    /// input counted once. [`Self::retained_cache_bytes`] leaves them out
    /// because batch plans borrow inputs their caller owns; a cache that
    /// owns a plan's only reference to its input adds this.
    pub(crate) fn referenced_input_bytes(&self) -> Result<usize, &'static str> {
        let mut inputs = Vec::new();
        collect_referenced_inputs(self, &mut inputs);
        referenced_input_total(&inputs)
    }

    /// An encoded input of `len` bytes that HT payload ranges point into.
    pub(crate) fn referenced_input_of_len(&self, len: usize) -> Option<std::sync::Arc<[u8]>> {
        referenced_sources(self).find_map(|input| (input.len() == len).then(|| input.clone()))
    }
}

impl PreparedDirectGrayscalePlan {
    /// Device bytes one execution of this plan holds until its command
    /// buffer completes, besides its output surface: the Tier-1 inputs,
    /// statuses and coefficients of every dispatch, the HT payloads it
    /// uploads, and every inverse-transform level.
    pub(crate) fn execution_device_bytes(&self) -> Result<usize, &'static str> {
        let mut bytes = ExecutionBytes::default();
        let mut step_idx = 0;
        while let Some(step) = self.steps.get(step_idx) {
            if let Some(group) = self.classic_group_starting_at(step_idx) {
                bytes.classic(
                    group.total_coefficients,
                    &group.coded_data,
                    &group.jobs,
                    &group.segments,
                )?;
                step_idx = group.end_step.max(step_idx + 1);
                continue;
            }
            if let Some(group) = self.ht_group_starting_at(step_idx) {
                bytes.ht(group.total_coefficients, &group.payload_source, &group.jobs)?;
                step_idx = group.end_step.max(step_idx + 1);
                continue;
            }
            match step {
                PreparedDirectGrayscaleStep::ClassicSubBand(sub_band) => bytes.classic(
                    area(sub_band.width, sub_band.height)?,
                    &sub_band.coded_data,
                    &sub_band.jobs,
                    &sub_band.segments,
                )?,
                PreparedDirectGrayscaleStep::HtSubBand(sub_band) => bytes.ht(
                    area(sub_band.width, sub_band.height)?,
                    &sub_band.payload_source,
                    &sub_band.jobs,
                )?,
                PreparedDirectGrayscaleStep::Idwt(idwt) => bytes.add_f32s(area(
                    idwt.output_window.width(),
                    idwt.output_window.height(),
                )?)?,
                PreparedDirectGrayscaleStep::Store(_) => {}
            }
            step_idx += 1;
        }
        Ok(bytes.0)
    }
}

impl PreparedDirectColorPlan {
    /// [`PreparedDirectGrayscalePlan::execution_device_bytes`] over every
    /// component, with the full-size float plane each component's stores
    /// assemble before the colour transform and pack.
    pub(crate) fn execution_device_bytes(&self) -> Result<usize, &'static str> {
        let plane = area(self.dimensions.0, self.dimensions.1)?;
        self.component_plans
            .iter()
            .try_fold(0usize, |total, component| {
                let mut bytes = ExecutionBytes(component.execution_device_bytes()?);
                bytes.add_f32s(plane)?;
                total
                    .checked_add(bytes.0)
                    .ok_or("prepared-plan execution byte overflow")
            })
    }
}

fn area(width: u32, height: u32) -> Result<usize, &'static str> {
    (width as usize)
        .checked_mul(height as usize)
        .ok_or("prepared-plan execution area overflow")
}

#[derive(Default)]
struct ExecutionBytes(usize);

impl ExecutionBytes {
    fn add(&mut self, bytes: usize) -> Result<(), &'static str> {
        self.0 = self
            .0
            .checked_add(bytes)
            .ok_or("prepared-plan execution byte overflow")?;
        Ok(())
    }

    fn add_f32s(&mut self, count: usize) -> Result<(), &'static str> {
        self.add(
            count
                .checked_mul(size_of::<f32>())
                .ok_or("prepared-plan execution byte overflow")?,
        )
    }

    fn add_slice<T>(&mut self, items: &[T]) -> Result<(), &'static str> {
        self.add(
            items
                .len()
                .checked_mul(size_of::<T>())
                .ok_or("prepared-plan execution byte overflow")?,
        )
    }

    fn classic(
        &mut self,
        coefficients: usize,
        coded_data: &[u8],
        jobs: &[J2kClassicCleanupBatchJob],
        segments: &[J2kClassicSegment],
    ) -> Result<(), &'static str> {
        self.add_f32s(coefficients)?;
        self.add_slice(coded_data)?;
        self.add_slice(jobs)?;
        self.add_slice(segments)?;
        // Each job decodes in a padded 66 x 66 block of 32-bit coefficients
        // and, on the dense paths, one byte of state per sample.
        let per_job = size_of::<crate::engine::abi::J2kClassicStatus>()
            + crate::engine::abi::J2K_CLASSIC_MAX_COEFF_COUNT * (size_of::<u32>() + 1);
        self.add(
            jobs.len()
                .checked_mul(per_job)
                .ok_or("prepared-plan execution byte overflow")?,
        )
    }

    fn ht(
        &mut self,
        coefficients: usize,
        payload_source: &PreparedHtPayloadSource,
        jobs: &[J2kHtCleanupBatchJob],
    ) -> Result<(), &'static str> {
        self.add_f32s(coefficients)?;
        match payload_source {
            PreparedHtPayloadSource::Contiguous(data) => self.add_slice(data)?,
            PreparedHtPayloadSource::Referenced { ranges, .. } => {
                for range in ranges {
                    self.add(range.cleanup.length)?;
                    if let Some(refinement) = range.refinement {
                        self.add(refinement.length)?;
                    }
                }
            }
        }
        self.add_slice(jobs)?;
        self.add(
            jobs.len()
                .checked_mul(size_of::<crate::engine::abi::J2kHtStatus>())
                .ok_or("prepared-plan execution byte overflow")?,
        )
    }
}

impl PreparedDirectColorPlan {
    pub(crate) fn retained_cache_bytes(&self) -> Result<PreparedPlanRetainedBytes, &'static str> {
        let mut retained = PreparedPlanRetainedBytes::default();
        retained.include_host_capacity::<PreparedDirectGrayscalePlan>(
            self.component_plans.capacity(),
        )?;
        for component in &self.component_plans {
            include_grayscale_plan(&mut retained, component)?;
        }
        Ok(retained)
    }

    /// [`PreparedDirectGrayscalePlan::referenced_input_bytes`] over all
    /// components, each input counted once.
    pub(crate) fn referenced_input_bytes(&self) -> Result<usize, &'static str> {
        let mut inputs = Vec::new();
        for component in &self.component_plans {
            collect_referenced_inputs(component, &mut inputs);
        }
        referenced_input_total(&inputs)
    }

    /// [`PreparedDirectGrayscalePlan::referenced_input_of_len`] over all
    /// components.
    pub(crate) fn referenced_input_of_len(&self, len: usize) -> Option<std::sync::Arc<[u8]>> {
        self.component_plans
            .iter()
            .find_map(|component| component.referenced_input_of_len(len))
    }

    pub(crate) fn disable_dynamic_cpu_tier1_retention(&self) -> Result<(), crate::Error> {
        for component in &self.component_plans {
            component.disable_cpu_tier1_retention()?;
        }
        Ok(())
    }
}

/// The inputs `plan`'s HT payload ranges point into, repeats included.
fn referenced_sources(
    plan: &PreparedDirectGrayscalePlan,
) -> impl Iterator<Item = &std::sync::Arc<[u8]>> {
    let sub_bands = plan.steps.iter().filter_map(|step| match step {
        PreparedDirectGrayscaleStep::HtSubBand(sub_band) => Some(&sub_band.payload_source),
        _ => None,
    });
    let groups = plan.ht_groups.iter().map(|group| &group.payload_source);
    sub_bands.chain(groups).filter_map(|source| match source {
        PreparedHtPayloadSource::Referenced { input, .. } => Some(input),
        PreparedHtPayloadSource::Contiguous(_) => None,
    })
}

fn collect_referenced_inputs<'plan>(
    plan: &'plan PreparedDirectGrayscalePlan,
    inputs: &mut Vec<&'plan std::sync::Arc<[u8]>>,
) {
    for input in referenced_sources(plan) {
        if !inputs
            .iter()
            .any(|seen| std::sync::Arc::ptr_eq(seen, input))
        {
            inputs.push(input);
        }
    }
}

fn referenced_input_total(inputs: &[&std::sync::Arc<[u8]>]) -> Result<usize, &'static str> {
    inputs.iter().try_fold(0usize, |total, input| {
        total
            .checked_add(input.len())
            .ok_or("referenced input byte count overflow")
    })
}

fn include_grayscale_plan(
    retained: &mut PreparedPlanRetainedBytes,
    plan: &PreparedDirectGrayscalePlan,
) -> Result<(), &'static str> {
    retained.include_host_capacity::<PreparedDirectGrayscaleStep>(plan.steps.capacity())?;
    retained
        .include_host_capacity::<PreparedClassicSubBandGroup>(plan.classic_groups.capacity())?;
    retained.include_host_capacity::<PreparedHtSubBandGroup>(plan.ht_groups.capacity())?;
    retained.include_host_bytes(
        size_of::<crate::engine::CpuTier1CoefficientCache>() + 2 * size_of::<usize>(),
    )?;
    retained.include_host_bytes(plan.cpu_tier1_cache.retained_cache_bytes()?)?;

    for step in &plan.steps {
        match step {
            PreparedDirectGrayscaleStep::ClassicSubBand(sub_band) => {
                include_classic_sub_band(retained, sub_band)?;
            }
            PreparedDirectGrayscaleStep::HtSubBand(sub_band) => {
                include_ht_sub_band(retained, sub_band)?;
            }
            PreparedDirectGrayscaleStep::Idwt(_) | PreparedDirectGrayscaleStep::Store(_) => {}
        }
    }
    for group in &plan.classic_groups {
        include_classic_group(retained, group)?;
    }
    for group in &plan.ht_groups {
        include_ht_group(retained, group)?;
    }
    Ok(())
}

fn include_classic_sub_band(
    retained: &mut PreparedPlanRetainedBytes,
    sub_band: &PreparedClassicSubBand,
) -> Result<(), &'static str> {
    retained.include_host_capacity::<u8>(sub_band.coded_data.capacity())?;
    retained.include_host_capacity::<J2kClassicCleanupBatchJob>(sub_band.jobs.capacity())?;
    retained.include_host_capacity::<J2kClassicSegment>(sub_band.segments.capacity())?;
    retained.include_classic_tier1_inputs(
        &sub_band.tier1_inputs,
        &sub_band.coded_data,
        &sub_band.jobs,
        &sub_band.segments,
    )
}

fn include_classic_group(
    retained: &mut PreparedPlanRetainedBytes,
    group: &PreparedClassicSubBandGroup,
) -> Result<(), &'static str> {
    retained.include_host_capacity::<u8>(group.coded_data.capacity())?;
    retained.include_host_capacity::<J2kClassicCleanupBatchJob>(group.jobs.capacity())?;
    retained.include_host_capacity::<J2kClassicSegment>(group.segments.capacity())?;
    retained.include_host_capacity::<super::PreparedClassicSubBandGroupMember>(
        group.members.capacity(),
    )?;
    retained.include_classic_tier1_inputs(
        &group.tier1_inputs,
        &group.coded_data,
        &group.jobs,
        &group.segments,
    )
}

fn include_ht_sub_band(
    retained: &mut PreparedPlanRetainedBytes,
    sub_band: &PreparedHtSubBand,
) -> Result<(), &'static str> {
    include_ht_payload_source(retained, &sub_band.payload_source)?;
    retained.include_host_capacity::<J2kHtCleanupBatchJob>(sub_band.jobs.capacity())?;
    retained.include_host_bytes(size_of::<PreparedHtExecutionOwner>() + 2 * size_of::<usize>())
}

fn include_ht_group(
    retained: &mut PreparedPlanRetainedBytes,
    group: &PreparedHtSubBandGroup,
) -> Result<(), &'static str> {
    include_ht_payload_source(retained, &group.payload_source)?;
    retained.include_host_capacity::<J2kHtCleanupBatchJob>(group.jobs.capacity())?;
    retained
        .include_host_capacity::<super::PreparedHtSubBandGroupMember>(group.members.capacity())?;
    retained
        .include_host_capacity::<crate::engine::abi::J2kZeroRect>(group.zero_rects.capacity())?;
    retained.include_host_bytes(size_of::<PreparedHtExecutionOwner>() + 2 * size_of::<usize>())
}

fn include_ht_payload_source(
    retained: &mut PreparedPlanRetainedBytes,
    payload_source: &PreparedHtPayloadSource,
) -> Result<(), &'static str> {
    match payload_source {
        PreparedHtPayloadSource::Contiguous(data) => {
            retained.include_host_capacity::<u8>(data.capacity())
        }
        PreparedHtPayloadSource::Referenced { ranges, .. } => {
            retained
                .include_host_capacity::<j2k_native::HtCodeBlockPayloadRanges>(ranges.capacity())
        }
    }
}
