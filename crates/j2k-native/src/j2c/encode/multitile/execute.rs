// SPDX-License-Identifier: MIT OR Apache-2.0

//! Grid-level standard multi-tile orchestration.

use super::super::tile_parts::EncodedTilePart;
use super::super::{
    J2kEncodeStageAccelerator, NativeEncodePipelineError, NativeEncodePipelineResult, Vec,
};
use super::plan::{build_loop_plan, FinalPlanRequest, LoopPlanRequest, MultiTileLoopPlan};
use super::tile::{encode_tile, TileGrid, TilePosition};
use super::{
    finalize_multitile_codestream, quantization_retained_bytes, reserve_tile_parts,
    MultiTileEncodeRequest,
};

pub(in crate::j2c::encode) fn encode_multitile_impl(
    request: &MultiTileEncodeRequest<'_, '_>,
    accelerator: &mut impl J2kEncodeStageAccelerator,
) -> NativeEncodePipelineResult<Vec<u8>> {
    let grid = TileGrid::try_new(request)?;
    let mut loop_plan = build_loop_plan(&LoopPlanRequest {
        width: request.width,
        height: request.height,
        tile_width: request.tile_width,
        tile_height: request.tile_height,
        num_components: request.num_components,
        bit_depth: request.bit_depth,
        options: request.options,
        roi_regions: request.roi_regions,
        component_sample_info: request.component_sample_info,
        block_coding_mode: request.block_coding_mode,
        session: request.session,
    })?;
    // All tiles use the same bitplane counts. Only a reversible coefficient
    // overflow requires another pass. Drop the partial grid before retrying.
    let tile_bodies = loop {
        match encode_grid(request, &grid, &loop_plan, accelerator) {
            Ok(tiles) => break tiles,
            Err(error)
                if request.options.reversible
                    && request.roi_regions.is_empty()
                    && request
                        .options
                        .roi_component_shifts
                        .iter()
                        .all(|&shift| shift == 0)
                    && bitplane_overflow(&error)
                    && loop_plan.add_guard_bit() => {}
            Err(error) => return Err(error),
        }
    };

    let final_plan = loop_plan.into_final_plan(&FinalPlanRequest {
        width: request.width,
        height: request.height,
        tile_width: request.tile_width,
        tile_height: request.tile_height,
        num_components: request.num_components,
        bit_depth: request.bit_depth,
        signed: request.signed,
        options: request.options,
        roi_regions: request.roi_regions,
        component_sample_info: request.component_sample_info,
        block_coding_mode: request.block_coding_mode,
        tile_bodies: &tile_bodies,
        session: request.session,
    })?;
    let final_planning_bytes = quantization_retained_bytes(&final_plan.quant_params)?;
    finalize_multitile_codestream(
        &final_plan.params,
        &tile_bodies,
        &final_plan.quant_params,
        final_planning_bytes,
        request.session,
    )
}

fn bitplane_overflow(error: &NativeEncodePipelineError) -> bool {
    let (NativeEncodePipelineError::InvalidInput(what)
    | NativeEncodePipelineError::Typed(crate::EncodeError::InvalidInput { what })) = error
    else {
        return false;
    };
    matches!(
        *what,
        "classic code-block magnitude exceeds configured bitplane count"
            | "HTJ2K block magnitude exceeds configured bitplane count"
    )
}

fn encode_grid(
    request: &MultiTileEncodeRequest<'_, '_>,
    grid: &TileGrid,
    loop_plan: &MultiTileLoopPlan,
    accelerator: &mut impl J2kEncodeStageAccelerator,
) -> NativeEncodePipelineResult<Vec<EncodedTilePart>> {
    let loop_retained_bytes = loop_plan.retained_bytes();
    let mut tile_bodies =
        reserve_tile_parts(grid.tile_count(), loop_retained_bytes, request.session)?;

    for row in 0..grid.rows() {
        for column in 0..grid.columns() {
            let position = TilePosition::try_new(request, grid, row, column)?;
            encode_tile(
                request,
                loop_plan,
                loop_retained_bytes,
                &mut tile_bodies,
                position,
                accelerator,
            )?;
        }
    }

    Ok(tile_bodies)
}
