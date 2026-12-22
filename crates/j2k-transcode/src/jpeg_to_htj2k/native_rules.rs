// SPDX-License-Identifier: MIT OR Apache-2.0

//! Adapters from transcoder options to the shared native encode rules.

use super::{map_encode_error, JpegToHtj2kEncodeOptions, JpegToHtj2kError};
use j2k_native::EncodeError;

/// Option limits shared by native coefficient encodes, including the
/// cumulative byte targets used by rate control.
pub(super) fn validate_encode_options(
    options: &JpegToHtj2kEncodeOptions,
) -> Result<(), JpegToHtj2kError> {
    let rules = j2k_native::encode_rules::EncodeRuleOptions {
        guard_bits: options.guard_bits,
        num_layers: options.num_layers,
        quality_layer_byte_targets: &options.quality_layer_byte_targets,
        write_ppm: options.write_ppm,
        write_ppt: options.write_ppt,
        tile_size: options.tile_size,
        tile_part_packet_limit: options.tile_part_packet_limit,
    };
    j2k_native::encode_rules::validate_common_encode_rules(rules).map_err(map_rule_error)?;
    j2k_native::encode_rules::validate_quality_layer_targets(&options.quality_layer_byte_targets)
        .map_err(map_rule_error)?;
    if options.reversible {
        j2k_native::encode_rules::validate_code_block_geometry(
            options.code_block_width_exp,
            options.code_block_height_exp,
        )
        .map_err(invalid_input)?;
    }
    Ok(())
}

/// The checks that need the image: a requested `component_sampling` must
/// equal the image's own (j2k-native `validate_coefficient_input_options`),
/// and an explicit tile must be one whole-image tile of unit-sampled
/// components, the only tiling a coefficient image encodes
/// (`finish_validate_encode_request` with the precomputed single-tile rule).
pub(super) fn validate_image_options(
    options: &JpegToHtj2kEncodeOptions,
    width: u32,
    height: u32,
    sampling: &[(u8, u8)],
    levels: u8,
) -> Result<(), JpegToHtj2kError> {
    j2k_native::encode_rules::validate_component_sampling(
        options.component_sampling.as_deref(),
        sampling,
    )
    .map_err(map_rule_error)?;
    j2k_native::encode_rules::validate_precomputed_tile(
        options.tile_size,
        (width, height),
        sampling,
    )
    .map_err(map_rule_error)?;
    j2k_native::encode_rules::validate_precinct_exponents(
        &options.precinct_exponents,
        levels,
        (options.code_block_width_exp, options.code_block_height_exp),
    )
    .map_err(invalid_input)
}

/// Check the packet-input 9/7 route after validating the encode options.
/// The precomputed single-image route handles options outside this subset.
pub(super) fn packet_route_accepts(options: &JpegToHtj2kEncodeOptions) -> bool {
    j2k_native::encode_rules::packet_route_accepts(
        options.num_layers,
        &options.quality_layer_byte_targets,
        options.tile_size,
    )
}

/// Apply the native compact-packet rule to the transcoder's marker flags and
/// tile-part limit.
pub(super) fn compact_route_accepts(options: &JpegToHtj2kEncodeOptions) -> bool {
    j2k_native::encode_rules::compact_route_accepts(
        packet_route_accepts(options),
        options.write_plt
            || options.write_plm
            || options.write_ppm
            || options.write_ppt
            || options.write_sop
            || options.write_eph,
        options.tile_part_packet_limit,
    )
}

fn map_rule_error(error: j2k_native::encode_rules::EncodeRuleError) -> JpegToHtj2kError {
    match error {
        j2k_native::encode_rules::EncodeRuleError::InvalidInput(what) => invalid_input(what),
        j2k_native::encode_rules::EncodeRuleError::Unsupported(what) => unsupported(what),
    }
}

fn invalid_input(what: &'static str) -> JpegToHtj2kError {
    map_encode_error(EncodeError::InvalidInput { what })
}

fn unsupported(what: &'static str) -> JpegToHtj2kError {
    map_encode_error(EncodeError::Unsupported { what })
}

#[cfg(test)]
#[path = "native_rules/tests.rs"]
mod tests;
