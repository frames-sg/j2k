// SPDX-License-Identifier: MIT OR Apache-2.0

use super::allocation::retained_header_bytes;
use super::{Header, QuantizationInfo, QuantizationStyle};
use crate::error::{bail, Result, ValidationError};
use crate::math::bit_width_u32;

pub(super) fn skipped_levels_to_reach_target(source: u32, target: u32) -> u8 {
    if source <= target {
        return 0;
    }

    let shrink_ratio = source.div_ceil(target);
    if shrink_ratio <= 1 {
        0
    } else {
        bit_width_u32(shrink_ratio - 1)
    }
}

pub(super) fn validate(header: &Header<'_>) -> Result<()> {
    for info in &header.component_infos {
        check_step_sizes(
            info.coding_style.parameters.num_resolution_levels,
            &info.quantization_info,
        )?;
    }

    retained_header_bytes(header)?;

    Ok(())
}

/// Check that `quantization` has a step size for every sub-band a component
/// with `num_resolution_levels` resolution levels reads: one for scalar
/// derived quantization, which derives the others (ITU-T T.800 E.1.1.2),
/// else one for the first level and three for each level after it.
pub(super) fn check_step_sizes(
    num_resolution_levels: u8,
    quantization: &QuantizationInfo,
) -> Result<()> {
    let max_resolution_idx = usize::from(num_resolution_levels.saturating_sub(1));
    let num_precinct_exponents = quantization.step_sizes.len();

    if num_precinct_exponents == 0 {
        bail!(ValidationError::MissingPrecinctExponents);
    }
    // See the accesses in the `exponent_mantissa` method. The largest access
    // is 1 + (max_resolution_idx - 1) * 3 + 2.
    if matches!(
        quantization.quantization_style,
        QuantizationStyle::NoQuantization | QuantizationStyle::ScalarExpounded
    ) && max_resolution_idx != 0
        && 1 + (max_resolution_idx - 1) * 3 + 2 >= num_precinct_exponents
    {
        bail!(ValidationError::InsufficientExponents);
    }
    Ok(())
}
