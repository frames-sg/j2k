// SPDX-License-Identifier: MIT OR Apache-2.0

//! Component-plan assembly from parsed decomposition storage.

use super::{
    count_classic_code_blocks, count_ht_code_blocks, ClassicPayloadCollector, ComponentParameters,
    DecodeAllocationBudget, DecodingError, DirectPlanUnsupportedReason, HtCodeBlockPayloadRanges,
    J2kDirectBandId, J2kDirectGrayscalePlan, J2kDirectGrayscaleStep, J2kDirectIdwtStep,
    J2kDirectStoreStep, J2kRect, J2kWaveletTransform, MainHeader, PayloadRangeOwner, Rect,
    ResolutionLevelView, Result, TileComponentView, TileRecords, TileToDecode, ValidationError,
    Vec,
};
use crate::j2c::decode::TileComponentRecord;
use crate::j2c::roi::output_region_rect;
use crate::measures::{Dimensions, Position};

pub(super) mod sub_band;
use self::sub_band::build_grayscale_sub_band_steps;

#[expect(
    clippy::too_many_arguments,
    reason = "component planning keeps its validated storage, shared budget, output region, and optional payload collectors explicit"
)]
pub(super) fn build_component_plan_from_storage(
    payload_range_owner: PayloadRangeOwner<'_>,
    tile: &TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    records: &TileRecords<'_>,
    component_index: usize,
    store_addend: f32,
    budget: &mut DecodeAllocationBudget,
    next_band_id: &mut J2kDirectBandId,
    output_region: Option<super::super::WantedOutput>,
    ht_payloads: Option<&mut Vec<HtCodeBlockPayloadRanges>>,
    classic_payloads: Option<&mut ClassicPayloadCollector<'_>>,
    component_grid: bool,
) -> Result<J2kDirectGrayscalePlan> {
    let component = component_info(tile, main_header, component_index, component_grid)?;
    let tile_decompositions = component_decompositions(records, component_index)?;
    let (step_capacity, active_decomposition_count) = component_step_capacity(
        component,
        tile_decompositions,
        records,
        main_header.omitted_resolutions,
    )?;
    let mut steps = Vec::new();
    budget.reserve_new(&mut steps, step_capacity)?;
    let mut sub_band_ids = Vec::new();
    budget.resize_new(&mut sub_band_ids, records.sub_bands.len(), None)?;

    append_sub_band_steps(
        payload_range_owner,
        component,
        tile_decompositions,
        records,
        main_header,
        budget,
        next_band_id,
        &mut steps,
        &mut sub_band_ids,
        ht_payloads,
        classic_payloads,
    )?;
    let (final_rect, final_band_id) = append_idwt_steps(
        component,
        tile_decompositions,
        active_decomposition_count,
        records,
        next_band_id,
        &sub_band_ids,
        &mut steps,
    )?;
    let mut store = component_store_step(
        tile,
        component,
        final_rect,
        final_band_id,
        main_header,
        output_region,
        store_addend,
    )?;
    if component_grid {
        // Eligibility guarantees an origin-zero, unreduced full image. Store
        // the complete native component plane; expansion belongs to the caller.
        store.source_x = 0;
        store.source_y = 0;
        store.copy_width = final_rect.width();
        store.copy_height = final_rect.height();
        store.output_width = final_rect.width();
        store.output_height = final_rect.height();
        store.output_x = 0;
        store.output_y = 0;
    }
    let dimensions = (store.output_width, store.output_height);
    steps.push(J2kDirectGrayscaleStep::Store(store));

    let sub_band_id_capacity = sub_band_ids.capacity();
    drop(sub_band_ids);
    budget.release_elements::<Option<J2kDirectBandId>>(sub_band_id_capacity)?;

    Ok(J2kDirectGrayscalePlan {
        dimensions,
        bit_depth: component.siz.depth.bits,
        signed: component.siz.depth.signed,
        steps,
    })
}

fn component_info<'a>(
    tile: &'a TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    component_index: usize,
    component_grid: bool,
) -> Result<&'a ComponentParameters> {
    let component =
        tile.components
            .get(component_index)
            .ok_or(DecodingError::DirectPlanUnsupported(
                DirectPlanUnsupportedReason::ComponentIndexOutOfRange,
            ))?;
    // A component lies on the grid the plan writes when its sampling is the
    // one every component shares, which the header's shrink factors hold:
    // (1, 1) unless they all share another one.
    let sampling = (
        u32::from(component.siz.separation_x.get()),
        u32::from(component.siz.separation_y.get()),
    );
    let output_sampling = (
        main_header.grid.shared_separation.columns,
        main_header.grid.shared_separation.rows,
    );
    if !component_grid && sampling != output_sampling {
        return Err(DecodingError::DirectPlanUnsupported(
            DirectPlanUnsupportedReason::ComponentUnitSampled,
        )
        .into());
    }
    Ok(component)
}

fn component_decompositions<'a>(
    records: &'a TileRecords<'_>,
    component_index: usize,
) -> Result<&'a TileComponentRecord> {
    records
        .tile_components
        .get(component_index)
        .ok_or(DecodingError::DirectPlanUnsupported(
            DirectPlanUnsupportedReason::ComponentDecompositionIndexOutOfRange,
        ))
        .map_err(Into::into)
}

fn component_step_capacity(
    component: &ComponentParameters,
    tile_decompositions: &TileComponentRecord,
    records: &TileRecords<'_>,
    skipped_resolution_levels: u8,
) -> Result<(usize, usize)> {
    let active_decomposition_count = tile_decompositions
        .decomposition_levels
        .len()
        .saturating_sub(skipped_resolution_levels as usize);
    let allows_mixed = component.coding.parameters.code_block_style.mixed();
    let sub_band_step_count = (0..component.resolution_levels() - skipped_resolution_levels)
        .try_fold(0_usize, |total, resolution| {
            tile_decompositions
                .sub_bands_added(resolution, &records.decomposition_levels)
                .try_fold(total, |total, sub_band_idx| -> Result<usize> {
                    let sub_band = &records.sub_bands[sub_band_idx];
                    let step_count = if allows_mixed
                        && count_classic_code_blocks(sub_band_idx, sub_band, records)? > 0
                        && count_ht_code_blocks(sub_band_idx, sub_band, records)? > 0
                    {
                        2
                    } else {
                        1
                    };
                    total
                        .checked_add(step_count)
                        .ok_or(ValidationError::ImageTooLarge.into())
                })
        })?;
    let step_capacity = sub_band_step_count
        .checked_add(active_decomposition_count)
        .and_then(|count| count.checked_add(1))
        .ok_or(ValidationError::ImageTooLarge)?;
    Ok((step_capacity, active_decomposition_count))
}

#[expect(
    clippy::too_many_arguments,
    reason = "sub-band assembly advances the shared band namespace and both optional payload collectors"
)]
fn append_sub_band_steps(
    payload_range_owner: PayloadRangeOwner<'_>,
    component: &ComponentParameters,
    tile_decompositions: &TileComponentRecord,
    records: &TileRecords<'_>,
    main_header: &MainHeader<'_>,
    budget: &mut DecodeAllocationBudget,
    next_band_id: &mut J2kDirectBandId,
    steps: &mut Vec<J2kDirectGrayscaleStep>,
    sub_band_ids: &mut [Option<J2kDirectBandId>],
    mut ht_payloads: Option<&mut Vec<HtCodeBlockPayloadRanges>>,
    mut classic_payloads: Option<&mut ClassicPayloadCollector<'_>>,
) -> Result<()> {
    for resolution in 0..component.resolution_levels() - main_header.omitted_resolutions {
        for sub_band_index in
            tile_decompositions.sub_bands_added(resolution, &records.decomposition_levels)
        {
            let sub_band_steps = build_grayscale_sub_band_steps(
                payload_range_owner,
                &records.sub_bands[sub_band_index],
                sub_band_index,
                *next_band_id,
                resolution,
                component,
                records,
                main_header,
                budget,
                ht_payloads.as_deref_mut(),
                classic_payloads.as_deref_mut(),
            )?;
            sub_band_ids[sub_band_index] = Some(*next_band_id);
            *next_band_id = next_band_id
                .checked_add(1)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            steps.extend(sub_band_steps.into_iter().flatten());
        }
    }
    Ok(())
}

fn append_idwt_steps(
    component: &ComponentParameters,
    tile_decompositions: &TileComponentRecord,
    active_decomposition_count: usize,
    records: &TileRecords<'_>,
    next_band_id: &mut J2kDirectBandId,
    sub_band_ids: &[Option<J2kDirectBandId>],
    steps: &mut Vec<J2kDirectGrayscaleStep>,
) -> Result<(Rect, J2kDirectBandId)> {
    let mut ll_rect = records.sub_bands[tile_decompositions.ll_sub_band].area;
    let mut ll_band_id = sub_band_ids[tile_decompositions.ll_sub_band]
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    let decompositions =
        &records.decomposition_levels[tile_decompositions.decomposition_levels.clone()];

    for decomposition in &decompositions[..active_decomposition_count] {
        let [horizontal_band, vertical_band, diagonal_band] = decomposition.sub_bands;
        let output_band_id = *next_band_id;
        *next_band_id = next_band_id
            .checked_add(1)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        steps.push(J2kDirectGrayscaleStep::Idwt(J2kDirectIdwtStep {
            output_band_id,
            rect: J2kRect::from(decomposition.combined_area),
            transform: J2kWaveletTransform::from(component.transformation()),
            ll_band_id,
            ll: J2kRect::from(ll_rect),
            hl_band_id: sub_band_ids[horizontal_band]
                .ok_or(DecodingError::CodeBlockDecodeFailure)?,
            hl: J2kRect::from(records.sub_bands[horizontal_band].area),
            lh_band_id: sub_band_ids[vertical_band].ok_or(DecodingError::CodeBlockDecodeFailure)?,
            lh: J2kRect::from(records.sub_bands[vertical_band].area),
            hh_band_id: sub_band_ids[diagonal_band].ok_or(DecodingError::CodeBlockDecodeFailure)?,
            hh: J2kRect::from(records.sub_bands[diagonal_band].area),
        }));
        ll_rect = decomposition.combined_area;
        ll_band_id = output_band_id;
    }
    Ok((ll_rect, ll_band_id))
}

fn component_store_step(
    tile: &TileToDecode<'_>,
    component: &ComponentParameters,
    input_rect: Rect,
    input_band_id: J2kDirectBandId,
    main_header: &MainHeader<'_>,
    output_region: Option<super::super::WantedOutput>,
    addend: f32,
) -> Result<J2kDirectStoreStep> {
    let resolution_tile = ResolutionLevelView::new(
        &TileComponentView::new(tile, component)?,
        component.resolution_levels() - 1 - main_header.omitted_resolutions,
    )?;
    let (
        source_x,
        source_y,
        copy_width,
        copy_height,
        output_width,
        output_height,
        output_x,
        output_y,
    ) = direct_store_geometry(input_rect, resolution_tile.area, main_header, output_region);
    Ok(J2kDirectStoreStep {
        input_band_id,
        input_rect: J2kRect::from(input_rect),
        source_x,
        source_y,
        copy_width,
        copy_height,
        output_width,
        output_height,
        output_x,
        output_y,
        addend,
    })
}

#[expect(
    clippy::similar_names,
    reason = "paired source, destination, image, and region coordinates mirror the JPEG 2000 store boundary"
)]
fn direct_store_geometry(
    input_rect: Rect,
    resolution_rect: Rect,
    main_header: &MainHeader<'_>,
    output_region: Option<super::super::WantedOutput>,
) -> (u32, u32, u32, u32, u32, u32, u32, u32) {
    let output_region = output_region.unwrap_or(super::super::WantedOutput {
        upper_left: Position { x: 0, y: 0 },
        size: Dimensions {
            width: main_header.grid.output_size().width,
            height: main_header.grid.output_size().height,
        },
    });
    let region = output_region_rect(&main_header.grid, output_region);
    let region_x0 = region.x.start();
    let region_y0 = region.y.start();
    let region_x1 = region.x.end();
    let region_y1 = region.y.end();
    let copy_x0 = input_rect
        .x
        .start()
        .max(resolution_rect.x.start())
        .max(region_x0);
    let copy_y0 = input_rect
        .y
        .start()
        .max(resolution_rect.y.start())
        .max(region_y0);
    let copy_x1 = input_rect
        .x
        .end()
        .min(resolution_rect.x.end())
        .min(region_x1);
    let copy_y1 = input_rect
        .y
        .end()
        .min(resolution_rect.y.end())
        .min(region_y1);

    if copy_x0 >= copy_x1 || copy_y0 >= copy_y1 {
        return (
            0,
            0,
            0,
            0,
            output_region.size.width,
            output_region.size.height,
            0,
            0,
        );
    }

    (
        copy_x0 - input_rect.x.start(),
        copy_y0 - input_rect.y.start(),
        copy_x1 - copy_x0,
        copy_y1 - copy_y0,
        output_region.size.width,
        output_region.size.height,
        copy_x0 - region_x0,
        copy_y0 - region_y0,
    )
}
