// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::super::DecodeSettings;
use super::super::validation::skipped_levels_to_reach_target;
use super::super::{ComponentParameters, ImageAndTileGrid};
use crate::error::{DecodingError, Result, ValidationError};
use crate::measures::GridDivisor;

pub(super) fn apply_resolution_reduction(
    grid: &mut ImageAndTileGrid,
    components: &[ComponentParameters],
    settings: &DecodeSettings,
    exact_reduction_levels: Option<u8>,
) -> Result<u8> {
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
        // The target is a hint, so it stops at the deepest level that still
        // has samples.
        let mut levels = width_levels
            .min(height_levels)
            .min(max_skipped_resolution_levels);
        while levels > 0
            && grid
                .output_size_at(reduced_divisor(grid, levels)?)?
                .is_empty()
        {
            levels -= 1;
        }
        levels
    } else {
        0
    };

    apply_reduction_to_size(grid, skipped_resolution_levels)?;
    Ok(skipped_resolution_levels)
}

/// Rounding both endpoints can leave no samples. A 1 × 1 image at (1, 1) is empty
/// at half resolution.
pub(crate) fn apply_reduction_to_size(grid: &mut ImageAndTileGrid, levels: u8) -> Result<()> {
    let divisor = reduced_divisor(grid, levels)?;
    if grid.output_size_at(divisor)?.is_empty() {
        return Err(DecodingError::UnsupportedFeature(
            "image has no samples at the requested reduction",
        )
        .into());
    }
    grid.resolution_divisor = divisor;
    Ok(())
}

fn reduced_divisor(grid: &ImageAndTileGrid, levels: u8) -> Result<GridDivisor> {
    let Some(factor) = 1_u32.checked_shl(u32::from(levels)) else {
        return Err(DecodingError::UnsupportedFeature(
            "requested reduction exceeds supported image geometry",
        )
        .into());
    };
    let shrink = |divisor: u32| {
        divisor
            .checked_mul(factor)
            .ok_or(ValidationError::InvalidDimensions)
    };
    Ok(GridDivisor {
        columns: shrink(grid.resolution_divisor.columns)?,
        rows: shrink(grid.resolution_divisor.rows)?,
    })
}
