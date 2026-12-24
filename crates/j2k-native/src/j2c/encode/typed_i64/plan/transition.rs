// SPDX-License-Identifier: MIT OR Apache-2.0

//! Consume-only transition from a validated high-bit plan to execution state.

use alloc::vec::Vec;

use super::{TypedI64ExecutionPlan, TypedI64ExecutionRequest, TypedI64HighBitPlan};
use crate::j2c::encode::allocation::{
    checked_add_bytes, checked_element_bytes, host_allocation_failed,
};
use crate::j2c::encode::{CodestreamHeaderValues, NativeEncodePipelineResult};
use crate::measures::{BlockCoder, Dimensions, SampleFormat, SizeExponents};

impl TypedI64HighBitPlan {
    pub(in crate::j2c::encode::typed_i64) fn try_into_execution(
        self,
        request: TypedI64ExecutionRequest<'_, '_>,
    ) -> NativeEncodePipelineResult<TypedI64ExecutionPlan> {
        let TypedI64ExecutionRequest {
            dimensions,
            tile_dimensions,
            num_components,
            options,
            precinct_exponents,
            retained_base_bytes,
            session,
        } = request;
        let plan_bytes = self.retained_bytes()?;
        let precinct_bytes = checked_element_bytes::<(u8, u8)>(
            precinct_exponents.capacity(),
            "typed i64 precinct exponents",
        )?;
        let roi_bytes =
            checked_element_bytes::<u8>(usize::from(num_components), "typed i64 ROI shifts")?;
        session.checked_phase(
            checked_add_bytes(
                retained_base_bytes,
                checked_add_bytes(
                    plan_bytes,
                    checked_add_bytes(precinct_bytes, roi_bytes, "typed i64 marker plan")?,
                    "typed i64 marker plan",
                )?,
                "typed i64 marker plan",
            )?,
            "typed i64 marker plan",
        )?;
        // Plan construction validated a non-empty shift list against the
        // component count; an empty list means no component is shifted.
        let mut roi_component_shifts = Vec::new();
        roi_component_shifts
            .try_reserve_exact(usize::from(num_components))
            .map_err(|_| host_allocation_failed("typed i64 ROI shifts", roi_bytes))?;
        roi_component_shifts.extend_from_slice(&options.roi_component_shifts);
        roi_component_shifts.resize(usize::from(num_components), 0);
        let Self {
            num_levels,
            max_bit_depth,
            guard_bits,
            step_sizes: quant_params,
            component_step_sizes,
            component_sample_info,
            component_quantization_step_sizes,
            component_sampling,
            block_coding_mode,
            cb_width,
            cb_height,
        } = self;
        let header_values = CodestreamHeaderValues {
            image_size: Dimensions {
                width: dimensions.0,
                height: dimensions.1,
            },
            tile_size: Dimensions {
                width: tile_dimensions.0,
                height: tile_dimensions.1,
            },
            component_count: num_components,
            sample_format: SampleFormat {
                bits: max_bit_depth,
                signed: component_sample_info.iter().all(|info| info.signed),
            },
            component_formats: component_sample_info,
            step_sizes: component_quantization_step_sizes,
            decomposition_levels: num_levels,
            reversible: true,
            block_exponent_offsets: SizeExponents {
                width: options.code_block_width_exp,
                height: options.code_block_height_exp,
            },
            layer_count: options.num_layers,
            multiple_component_transformation: false,
            guard_bits,
            block_coder: block_coding_mode,
            ht_magnitude_bound: None,
            progression_order: options.progression_order,
            markers: options.optional_markers(),
            terminate_every_pass: block_coding_mode == BlockCoder::Part1 && options.num_layers > 1,
            sample_separations: component_sampling,
            roi_shifts: roi_component_shifts,
            precinct_exponents,
        };
        let execution = TypedI64ExecutionPlan {
            params: header_values,
            step_sizes: quant_params,
            component_step_sizes,
            cb_width,
            cb_height,
        };
        session.checked_phase(
            checked_add_bytes(
                retained_base_bytes,
                execution.retained_bytes()?,
                "typed i64 execution plan",
            )?,
            "typed i64 execution plan",
        )?;
        Ok(execution)
    }
}
