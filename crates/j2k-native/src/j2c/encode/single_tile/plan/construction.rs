// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fallible, phase-accounted construction for the standard single-tile plan.

use alloc::vec::Vec;

use crate::j2c::encode::allocation::{checked_add_bytes, EncodeVecTracker};
use crate::j2c::encode::{
    quantize, ComputedStepSize, EncodeOptions, NativeEncodePipelineResult, NativeEncodeSession,
};
use crate::measures::SampleFormat;

mod roi;
mod sampling;

pub(super) use roi::try_roi_plans;
pub(super) use sampling::{try_component_sampling, validate_component_sampling};

pub(super) struct PlanConstruction<'session, 'input> {
    session: &'session NativeEncodeSession<'input>,
    live_bytes: usize,
}

impl<'session, 'input> PlanConstruction<'session, 'input> {
    pub(super) const fn new(
        session: &'session NativeEncodeSession<'input>,
        already_live_bytes: usize,
    ) -> Self {
        Self {
            session,
            live_bytes: already_live_bytes,
        }
    }

    fn before(&self, requested_bytes: usize, what: &'static str) -> NativeEncodePipelineResult<()> {
        self.session.checked_phase(
            checked_add_bytes(self.live_bytes, requested_bytes, what)?,
            what,
        )?;
        Ok(())
    }

    fn retain(
        &mut self,
        actual_bytes: usize,
        what: &'static str,
    ) -> NativeEncodePipelineResult<()> {
        self.live_bytes = checked_add_bytes(self.live_bytes, actual_bytes, what)?;
        self.session.checked_phase(self.live_bytes, what)?;
        Ok(())
    }

    pub(super) fn try_vec<T>(
        &mut self,
        count: usize,
        what: &'static str,
    ) -> NativeEncodePipelineResult<Vec<T>> {
        EncodeVecTracker::try_vec(self, count, what)
    }

    pub(super) fn try_copy_slice<T: Copy>(
        &mut self,
        source: &[T],
        what: &'static str,
    ) -> NativeEncodePipelineResult<Vec<T>> {
        let mut values = self.try_vec(source.len(), what)?;
        values.extend_from_slice(source);
        Ok(values)
    }

    pub(super) fn try_map_slice<S, T>(
        &mut self,
        source: &[S],
        what: &'static str,
        mut map: impl FnMut(&S) -> T,
    ) -> NativeEncodePipelineResult<Vec<T>> {
        let mut values = self.try_vec(source.len(), what)?;
        values.extend(source.iter().map(&mut map));
        Ok(values)
    }

    pub(super) fn try_step_sizes(
        &mut self,
        bit_depth: u8,
        level_count: u8,
        reversible: bool,
        guard_bits: u8,
        options: &EncodeOptions,
        component: usize,
    ) -> NativeEncodePipelineResult<Vec<ComputedStepSize>> {
        let count = usize::from(level_count)
            .checked_mul(3)
            .and_then(|count| count.checked_add(1))
            .ok_or(crate::EncodeError::ArithmeticOverflow {
                what: "single-tile quantization step count",
            })?;
        let mut steps = self.try_vec(count, "single-tile quantization steps")?;
        if self.session.openhtj2k_qfactor().is_some()
            && options.irreversible_quantization_profile.is_some()
        {
            return Err(crate::EncodeError::InvalidInput {
                what: "Qfactor cannot be combined with a component quantization profile",
            }
            .into());
        }
        if let Some(qfactor) = self.session.openhtj2k_qfactor() {
            quantize::append_openhtj2k_qfactor_step_sizes(
                &mut steps,
                bit_depth,
                level_count,
                qfactor,
                component,
            )?;
        } else {
            quantize::append_step_sizes_with_irreversible_profile(
                &mut steps,
                bit_depth,
                level_count,
                reversible,
                guard_bits,
                options.irreversible_quantization_scale,
                options.irreversible_quantization_subband_scales,
            );
        }
        quantize::apply_component_profile(
            &mut steps,
            bit_depth,
            guard_bits,
            options.irreversible_quantization_scale,
            options.irreversible_quantization_subband_scales,
            options.irreversible_quantization_profile.as_deref(),
            component,
        )?;
        Ok(steps)
    }

    pub(super) fn try_component_step_sizes(
        &mut self,
        component_parameters: &[SampleFormat],
        bit_depth: u8,
        level_count: u8,
        reversible: bool,
        guard_bits: u8,
        options: &EncodeOptions,
    ) -> NativeEncodePipelineResult<Vec<Vec<ComputedStepSize>>> {
        let count = if component_parameters.is_empty() {
            options.custom_component_step_count()
        } else {
            component_parameters.len()
        };
        let mut components =
            self.try_vec::<Vec<ComputedStepSize>>(count, "single-tile component step owners")?;
        for component in 0..count {
            components.push(
                self.try_step_sizes(
                    component_parameters
                        .get(component)
                        .map_or(bit_depth, |info| info.bits),
                    level_count,
                    reversible,
                    guard_bits,
                    options,
                    component,
                )?,
            );
        }
        Ok(components)
    }

    pub(super) fn try_quantization(
        &mut self,
        steps: &[ComputedStepSize],
        what: &'static str,
    ) -> NativeEncodePipelineResult<Vec<(u16, u16)>> {
        self.try_map_slice(steps, what, |step| (step.exponent, step.mantissa))
    }

    pub(super) fn try_component_quantization(
        &mut self,
        component_steps: &[Vec<ComputedStepSize>],
    ) -> NativeEncodePipelineResult<Vec<Vec<(u16, u16)>>> {
        let mut components = self.try_vec::<Vec<(u16, u16)>>(
            component_steps.len(),
            "single-tile component quantization owners",
        )?;
        for steps in component_steps {
            components.push(self.try_quantization(steps, "single-tile component quantization")?);
        }
        Ok(components)
    }
}

impl EncodeVecTracker for PlanConstruction<'_, '_> {
    fn before_vec(
        &self,
        requested_bytes: usize,
        what: &'static str,
    ) -> NativeEncodePipelineResult<()> {
        self.before(requested_bytes, what)
    }

    fn retain_vec(
        &mut self,
        actual_bytes: usize,
        what: &'static str,
    ) -> NativeEncodePipelineResult<()> {
        self.retain(actual_bytes, what)
    }
}
