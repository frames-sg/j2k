// SPDX-License-Identifier: MIT OR Apache-2.0

use super::allocation::retained_header_bytes;
use super::{ComponentQuantization, MainHeader};
use crate::error::Result;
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

pub(super) fn validate(main_header: &MainHeader<'_>) -> Result<()> {
    for info in &main_header.components {
        check_step_sizes(
            info.coding.parameters.decomposition_levels,
            &info.quantization,
        )?;
    }

    retained_header_bytes(main_header)?;

    Ok(())
}

/// Check that `quantization` has the step sizes a component with
/// `decomposition_levels` needs.
pub(super) fn check_step_sizes(
    decomposition_levels: u8,
    quantization: &ComponentQuantization,
) -> Result<()> {
    quantization
        .style
        .check_levels(quantization.step_sizes.len(), decomposition_levels)?;
    Ok(())
}
