// SPDX-License-Identifier: MIT OR Apache-2.0

//! Non-allocating assembly of marker parameters from already-owned vectors.

use crate::j2c::encode::CodestreamHeaderValues;
use crate::measures::{BlockCoder, Dimensions, SampleFormat, SizeExponents};

use super::owners::EncodeParamOwners;
use super::{BuildRequest, PlanGeometry};

pub(super) fn build_encode_params(
    request: &BuildRequest<'_>,
    geometry: PlanGeometry,
    owners: EncodeParamOwners,
) -> CodestreamHeaderValues {
    CodestreamHeaderValues {
        image_size: Dimensions {
            width: request.width,
            height: request.height,
        },
        tile_size: Dimensions {
            width: request
                .options
                .tile_size
                .map_or(request.width, |(tile_width, _)| tile_width),
            height: request
                .options
                .tile_size
                .map_or(request.height, |(_, tile_height)| tile_height),
        },
        component_count: request.num_components,
        sample_format: SampleFormat {
            bits: request.bit_depth,
            signed: request.signed,
        },
        component_formats: owners.component_sample_info,
        step_sizes: owners.component_quantization_step_sizes,
        decomposition_levels: geometry.num_levels,
        reversible: request.options.reversible,
        block_exponent_offsets: SizeExponents {
            width: request.options.code_block_width_exp,
            height: request.options.code_block_height_exp,
        },
        layer_count: request.options.num_layers,
        multiple_component_transformation: geometry.use_mct,
        guard_bits: geometry.guard_bits,
        block_coder: request.block_coding_mode,
        ht_magnitude_bound: owners.required_ht_magnitude_bound,
        progression_order: request.options.progression_order,
        markers: request.options.optional_markers(),
        terminate_every_pass: request.block_coding_mode == BlockCoder::Part1
            && request.options.num_layers > 1,
        sample_separations: owners.component_sampling,
        roi_shifts: owners.roi_component_shifts,
        precinct_exponents: owners.precinct_exponents,
    }
}
