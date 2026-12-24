// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct RGB/RGBA plan construction.

use super::{
    build_and_parse_direct_tile_metadata, build_component_plan_from_storage,
    require_f32_exact_transforms, tile, BitCursor, ClassicPayloadCollector, ColorError,
    DecodeAllocationBudget, DecoderContext, DecodingError, DirectPlanUnsupportedReason,
    HtCodeBlockPayloadRanges, J2kDirectBandId, J2kDirectColorPlan, J2kDirectGrayscalePlan,
    J2kDirectRgbaPlan, J2kWaveletTransform, MainHeader, PayloadRangeOwner, Result, TileToDecode,
    Vec,
};
use crate::j2c::work::StructureWork;

pub(crate) fn build_direct_color_plan<'a>(
    data: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
) -> Result<J2kDirectColorPlan> {
    ctx.release_reusable_allocations();
    let result = build_direct_color_components_plan_inner::<3>(
        data,
        data,
        main_header,
        retained_image_bytes,
        ctx,
        DirectPlanUnsupportedReason::ColorThreeComponentRgbCodestream,
        None,
        None,
        false,
    )
    .map(DirectColorComponentPlans::into_rgb);
    ctx.release_reusable_allocations();
    result
}

pub(crate) fn build_component_grid_color_plan<'a>(
    data: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
) -> Result<(J2kDirectColorPlan, [(u8, u8); 3])> {
    ctx.release_reusable_allocations();
    let result = build_direct_color_components_plan_inner::<3>(
        data,
        data,
        main_header,
        retained_image_bytes,
        ctx,
        DirectPlanUnsupportedReason::ColorThreeComponentRgbCodestream,
        None,
        None,
        true,
    )
    .map(|plans| {
        let sampling = plans.sampling;
        (plans.into_rgb(), sampling)
    });
    ctx.release_reusable_allocations();
    result
}

pub(super) struct DirectColorComponentPlans<const COMPONENT_COUNT: usize> {
    dimensions: (u32, u32),
    bit_depths: [u8; COMPONENT_COUNT],
    mct: bool,
    transform: J2kWaveletTransform,
    sampling: [(u8, u8); COMPONENT_COUNT],
    pub(super) component_plans: Vec<J2kDirectGrayscalePlan>,
}

impl DirectColorComponentPlans<3> {
    pub(super) fn into_rgb(self) -> J2kDirectColorPlan {
        J2kDirectColorPlan {
            dimensions: self.dimensions,
            bit_depths: self.bit_depths,
            mct: self.mct,
            transform: self.transform,
            component_plans: self.component_plans,
        }
    }
}

impl DirectColorComponentPlans<4> {
    pub(super) fn into_rgba(self) -> J2kDirectRgbaPlan {
        J2kDirectRgbaPlan {
            dimensions: self.dimensions,
            bit_depths: self.bit_depths,
            mct: self.mct,
            transform: self.transform,
            component_plans: self.component_plans,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "color planning keeps the borrowed codestream, decode context, component contract, and mutually exclusive referenced payload collectors explicit"
)]
fn build_direct_color_components_plan_inner<'a, const COMPONENT_COUNT: usize>(
    data: &'a [u8],
    payload_range_owner: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
    component_count_error: DirectPlanUnsupportedReason,
    ht_payloads: Option<&mut Vec<HtCodeBlockPayloadRanges>>,
    classic_payloads: Option<&mut ClassicPayloadCollector<'_>>,
    component_grid: bool,
) -> Result<DirectColorComponentPlans<COMPONENT_COUNT>> {
    let mut reader = BitCursor::with_stop_flag(data, ctx.operation_control().cancellation());
    let tiles = tile::for_plan(&mut reader, main_header, retained_image_bytes)?;
    require_f32_exact_transforms(&tiles)?;
    ctx.storage.structure_work = StructureWork::for_decode(main_header, &tiles);

    if tiles.len() != 1 {
        return Err(DecodingError::DirectPlanUnsupported(
            DirectPlanUnsupportedReason::ColorSingleTileCodestream,
        )
        .into());
    }

    let mut next_band_id = 0;
    let output_region = ctx.tile_decode_context.wanted_output;
    build_direct_color_tile_components_plan::<COMPONENT_COUNT>(
        data,
        payload_range_owner,
        &tiles[0],
        main_header,
        tiles.structural_workspace_bytes(),
        ctx,
        component_count_error,
        &mut next_band_id,
        output_region,
        None,
        ht_payloads,
        classic_payloads,
        component_grid,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "tile-local color planning keeps the borrowed input, component contract, global band namespace, output region, and payload collector explicit"
)]
pub(super) fn build_direct_color_tile_components_plan<'a, const COMPONENT_COUNT: usize>(
    data: &'a [u8],
    payload_range_owner: &'a [u8],
    tile: &TileToDecode<'a>,
    main_header: &MainHeader<'a>,
    structural_workspace_bytes: usize,
    ctx: &mut DecoderContext<'a>,
    component_count_error: DirectPlanUnsupportedReason,
    next_band_id: &mut J2kDirectBandId,
    decode_region: Option<super::super::WantedOutput>,
    store_region: Option<super::super::WantedOutput>,
    mut ht_payloads: Option<&mut Vec<HtCodeBlockPayloadRanges>>,
    mut classic_payloads: Option<&mut ClassicPayloadCollector<'_>>,
    component_grid: bool,
) -> Result<DirectColorComponentPlans<COMPONENT_COUNT>> {
    if tile.components.len() != COMPONENT_COUNT {
        return Err(DecodingError::DirectPlanUnsupported(component_count_error).into());
    }
    if component_grid
        && (tile.multiple_component_transformation
            || tile.components.iter().any(|c| c.siz.depth.signed)
            || main_header.omitted_resolutions != 0
            || main_header.grid.image_offset.x != 0
            || main_header.grid.image_offset.y != 0
            || decode_region.is_some()
            || store_region.is_some())
    {
        return Err(DecodingError::DirectPlanUnsupported(
            DirectPlanUnsupportedReason::ComponentGridFullImage,
        )
        .into());
    }
    let transform = tile.components[0].transformation();
    if tile.multiple_component_transformation
        && (transform != tile.components[1].transformation()
            || transform != tile.components[2].transformation())
    {
        return Err(ColorError::Mct.into());
    }

    ctx.tile_decode_context.component_planes.clear();
    ctx.storage.reset_for_next_tile();

    build_and_parse_direct_tile_metadata(
        tile,
        main_header,
        structural_workspace_bytes,
        &mut ctx.storage,
        decode_region,
    )?;
    #[cfg(test)]
    {
        ctx.direct_plan_code_blocks = ctx.storage.code_blocks.len();
    }

    let mut bit_depths = [0_u8; COMPONENT_COUNT];
    let mut sampling = [(1, 1); COMPONENT_COUNT];
    let mut budget = DecodeAllocationBudget::for_storage(&ctx.storage)?;
    if let Some(collector) = classic_payloads.as_deref_mut() {
        collector.prepare(
            ctx.storage.code_blocks.len(),
            ctx.storage.segment_shares.len(),
            &mut budget,
        )?;
    }
    let mut component_plans = Vec::new();
    budget.reserve_new(&mut component_plans, bit_depths.len())?;
    for (component_idx, bit_depth) in bit_depths.iter_mut().enumerate() {
        let component = &tile.components[component_idx];
        *bit_depth = component.siz.depth.bits;
        sampling[component_idx] = (
            component.siz.separation_x.get(),
            component.siz.separation_y.get(),
        );
        let addend = if tile.multiple_component_transformation && component_idx < 3 {
            0.0
        } else {
            component.level_shift_f32()
        };
        component_plans.push(build_component_plan_from_storage(
            PayloadRangeOwner {
                encoded_input: payload_range_owner,
                codestream: data,
            },
            tile,
            main_header,
            &ctx.storage,
            component_idx,
            addend,
            &mut budget,
            next_band_id,
            store_region,
            ht_payloads.as_deref_mut(),
            classic_payloads.as_deref_mut(),
            component_grid,
        )?);
    }

    let dimensions = store_region.map_or_else(
        || {
            (
                main_header.grid.output_size().width,
                main_header.grid.output_size().height,
            )
        },
        |region| (region.size.width, region.size.height),
    );
    Ok(DirectColorComponentPlans {
        dimensions,
        bit_depths,
        sampling,
        mct: tile.multiple_component_transformation,
        transform: J2kWaveletTransform::from(transform),
        component_plans,
    })
}
