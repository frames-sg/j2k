// SPDX-License-Identifier: MIT OR Apache-2.0

//! Target-size selection and shared exact reduction geometry.

use super::super::super::DecodeSettings;
use super::super::validation::skipped_levels_to_reach_target;
use super::super::{ComponentParameters, ImageAndTileGrid};
use crate::error::{DecodingError, Result, ValidationError};

pub(super) fn apply_resolution_reduction(
    grid: &mut ImageAndTileGrid,
    components: &[ComponentParameters],
    settings: &DecodeSettings,
    exact_reduction_levels: Option<u8>,
) -> Result<u8> {
    // Components can have different resolution ladders, so the shortest one
    // limits the number of levels that the complete image can discard.
    let min_num_resolution_levels = components
        .iter()
        .map(ComponentParameters::resolution_levels)
        .min()
        .ok_or(ValidationError::InvalidComponentMetadata)?;
    let max_skipped_resolution_levels = min_num_resolution_levels
        .checked_sub(1)
        .ok_or(ValidationError::InvalidComponentMetadata)?;
    let skipped_resolution_levels = if let Some(requested) = exact_reduction_levels {
        if requested > max_skipped_resolution_levels {
            return Err(DecodingError::UnsupportedFeature(
                "requested reduction exceeds the codestream resolution ladder",
            )
            .into());
        }
        requested
    } else if let Some((target_width, target_height)) = settings.target_resolution {
        if target_width == 0 || target_height == 0 {
            return Err(ValidationError::InvalidDimensions.into());
        }
        let width_levels =
            skipped_levels_to_reach_target(grid.checked_output_size()?.width, target_width);
        let height_levels =
            skipped_levels_to_reach_target(grid.checked_output_size()?.height, target_height);
        width_levels
            .min(height_levels)
            .min(max_skipped_resolution_levels)
    } else {
        0
    };

    apply_reduction_to_size(grid, skipped_resolution_levels)?;
    Ok(skipped_resolution_levels)
}

pub(crate) fn apply_reduction_to_size(grid: &mut ImageAndTileGrid, levels: u8) -> Result<()> {
    let Some(resolution_shrink_factor) = 1_u32.checked_shl(u32::from(levels)) else {
        return Err(DecodingError::UnsupportedFeature(
            "requested reduction exceeds supported image geometry",
        )
        .into());
    };
    grid.resolution_divisor.columns = grid
        .resolution_divisor
        .columns
        .checked_mul(resolution_shrink_factor)
        .ok_or(ValidationError::InvalidDimensions)?;
    grid.resolution_divisor.rows = grid
        .resolution_divisor
        .rows
        .checked_mul(resolution_shrink_factor)
        .ok_or(ValidationError::InvalidDimensions)?;
    grid.checked_output_size().map(|_| ())
}
