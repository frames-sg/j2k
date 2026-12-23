// SPDX-License-Identifier: MIT OR Apache-2.0

//! Validated and phase-accounted standard single-tile encode plans.

use crate::j2c::encode::{
    CodeBlockGeometry, CodestreamHeaderValues, ComponentRoiEncodePlan, ComputedStepSize, Vec,
};

mod build;
mod construction;
#[cfg(test)]
mod tests;
mod validation;

pub(super) use build::build_single_tile_plan;
pub(super) use validation::{
    validate_encode_request, validate_non_pixel_single_tile_request, NonPixelSingleTileRequest,
};

pub(super) enum ValidatedEncodeRoute {
    MultiTile { tile_width: u32, tile_height: u32 },
    SingleTile(ValidatedSingleTileInput),
}

pub(super) struct ValidatedSingleTileInput {
    pub(super) num_pixels: usize,
    pub(super) component_sampling: Vec<(u8, u8)>,
    pub(super) high_bit_exact: bool,
    pub(super) code_block_geometry: CodeBlockGeometry,
}

pub(super) struct SingleTilePlan {
    pub(super) tile_origin: (u32, u32),
    pub(super) num_pixels: usize,
    pub(super) high_bit_exact: bool,
    pub(super) use_mct: bool,
    pub(super) num_levels: u8,
    pub(super) guard_bits: u8,
    pub(super) step_sizes: Vec<ComputedStepSize>,
    pub(super) quant_params: Vec<(u16, u16)>,
    pub(super) component_step_sizes: Vec<Vec<ComputedStepSize>>,
    /// Whether a reversible subband's exponent may be raised when its
    /// coefficients need more bitplanes than the nominal count. A tile of a
    /// multi-tile image is coded against the main header's exponents, which
    /// it cannot change, so it must keep them.
    pub(super) reversible_exponents_may_grow: bool,
    pub(super) roi_plans: Vec<ComponentRoiEncodePlan>,
    pub(super) roi_component_shifts: Vec<u8>,
    pub(super) cb_width: u32,
    pub(super) cb_height: u32,
    pub(super) ht_target_coding_passes: u8,
    pub(super) params: CodestreamHeaderValues,
}

/// Marker-only state retained after transform, Tier-1, and packetization.
pub(super) struct CodestreamFinalPlan {
    pub(super) params: CodestreamHeaderValues,
    pub(super) step_sizes: Vec<(u16, u16)>,
}

impl SingleTilePlan {
    pub(super) fn component_origin(&self, component: usize) -> (u32, u32) {
        let (x_sampling, y_sampling) = self
            .params
            .sample_separations
            .get(component)
            .copied()
            .unwrap_or((1, 1));
        (
            self.tile_origin.0.div_ceil(u32::from(x_sampling)),
            self.tile_origin.1.div_ceil(u32::from(y_sampling)),
        )
    }

    pub(super) fn into_codestream_final_plan(self) -> CodestreamFinalPlan {
        let Self {
            params,
            quant_params,
            ..
        } = self;
        CodestreamFinalPlan {
            params,
            step_sizes: quant_params,
        }
    }
}
