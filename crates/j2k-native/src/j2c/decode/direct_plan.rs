// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    add_roi_shift_to_bitplanes, build, classic_decode_job_parameters, code_block_required_by_index,
    count_classic_code_blocks, count_ht_code_blocks, ht_block_decode,
    ht_code_block_has_decodable_passes, segment, sub_band_decode_parameters, tile, BitCursor,
    ColorError, ComponentParameters, DecodeAllocationBudget, DecoderContext, DecodingError,
    DirectPlanUnsupportedReason, HtOwnedCodeBlockBatchJob, HtOwnedSubBandPlan, J2kDirectBandId,
    J2kDirectColorPlan, J2kDirectGrayscalePlan, J2kDirectGrayscaleStep, J2kDirectIdwtStep,
    J2kDirectStoreStep, J2kOwnedCodeBlockBatchJob, J2kOwnedSubBandPlan, J2kRect,
    J2kWaveletTransform, MainHeader, ResolutionLevelView, Result, SubBandDecodeParameters,
    SubBandRecord, TileComponentView, TileRecords, TileToDecode, ValidationError, Vec,
};
use crate::j2c::reversible_range;
use crate::j2c::roi::tile_intersects_output_region;
use crate::j2c::work::StructureWork;
use crate::measures::{Dimensions, Position};
use crate::tiles::Rect;
use crate::{
    HtCodeBlockPayloadRanges, J2kClassicCodeBlockPayload, J2kCodestreamRange, J2kDirectRgbaPlan,
    J2kReferencedClassicPlan, J2kReferencedHtj2kPlan, J2kReferencedPayloadRecordSpan,
    J2kReferencedTileGeometry, J2kReferencedTilePlan,
};

mod classic;
#[cfg(feature = "parallel")]
pub(super) use self::classic::{
    classic_allocation_counts, extend_reserved, push_reserved, walk_classic_segments,
};
pub(super) use self::classic::{
    collect_classic_code_block_data, collect_referenced_classic_code_block_data,
};
mod color;
pub(crate) use self::color::{build_component_grid_color_plan, build_direct_color_plan};
mod referenced;
pub(crate) use referenced::{BlocksInFileRequest, ReferencedLayout};
mod storage;
use self::storage::build_component_plan_from_storage;
use self::storage::sub_band::{strip_classic_payload_owners, validate_ht_payload_records};

#[derive(Clone, Copy)]
struct PayloadRangeOwner<'a> {
    encoded_input: &'a [u8],
    codestream: &'a [u8],
}

struct ClassicPayloadCollector<'a> {
    payloads: &'a mut Vec<J2kClassicCodeBlockPayload>,
    ranges: &'a mut Vec<J2kCodestreamRange>,
}

impl ClassicPayloadCollector<'_> {
    fn prepare(
        &mut self,
        payload_capacity: usize,
        range_capacity: usize,
        budget: &mut DecodeAllocationBudget,
    ) -> Result<()> {
        budget.reserve_new(self.payloads, payload_capacity)?;
        budget.reserve_new(self.ranges, range_capacity)
    }

    fn push_range(&mut self, range: J2kCodestreamRange) -> Result<()> {
        if self.ranges.len() == self.ranges.capacity() {
            return Err(DecodingError::HostAllocationFailed.into());
        }
        self.ranges.push(range);
        Ok(())
    }

    fn push_payload(&mut self, payload: J2kClassicCodeBlockPayload) -> Result<()> {
        if self.payloads.len() == self.payloads.capacity() {
            return Err(DecodingError::HostAllocationFailed.into());
        }
        self.payloads.push(payload);
        Ok(())
    }
}

/// Refuses a stream any of whose tiles the image decoder doesn't prove exact
/// in `f32`. Every plan builder calls it on the tiles it parses, before its
/// own checks, so that a stream no plan may take is refused as such whatever
/// its tile and component layout, rather than for that layout.
fn require_f32_exact_transforms(tiles: &[TileToDecode<'_>]) -> Result<()> {
    if !reversible_range::tiles_transforms_proven_f32_exact(tiles) {
        return Err(
            DecodingError::UnsupportedFeature(reversible_range::PLAN_TRANSFORMS_NOT_EXACT).into(),
        );
    }
    Ok(())
}

fn build_and_parse_direct_tile_metadata<'a>(
    tile: &TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    structural_workspace_bytes: usize,
    records: &mut TileRecords<'a>,
    decode_region: Option<super::WantedOutput>,
) -> Result<()> {
    // Every plan's tiles pass here. Plans run the reversible transforms in
    // `f32` with no check of the decoded coefficients, so they take only
    // tiles whose `f32` transforms the image decoder proves exact; it takes
    // the others with its data check or with integers. The builders check
    // every tile they parse first (`require_f32_exact_transforms`).
    if !reversible_range::tile_transforms_proven_f32_exact(tile) {
        return Err(
            DecodingError::UnsupportedFeature(reversible_range::PLAN_TRANSFORMS_NOT_EXACT).into(),
        );
    }
    let selection = match decode_region {
        Some(output_region) => build::select_region_precincts(
            tile,
            main_header,
            records,
            output_region,
            structural_workspace_bytes,
        )?,
        // A plan reads the packets the decodes read.
        None => build::select_whole_image_precincts(
            tile,
            main_header,
            records,
            structural_workspace_bytes,
        )?,
    };
    let selection_bytes = selection
        .as_ref()
        .map_or(0, build::PrecinctSelection::owned_bytes);
    build::build(
        tile,
        records,
        structural_workspace_bytes
            .checked_add(selection_bytes)
            .ok_or(ValidationError::ImageTooLarge)?,
        decode_region.is_some(),
        build::BuildWorkspace::MetadataOnly,
        decode_region.and(selection.as_ref()),
    )?;
    if decode_region.is_some() && records.region_plan.is_none() {
        build::release_unused_roi_workspace(records, tile.components.len())?;
    }

    segment::parse_selected(tile, main_header, records, selection.as_ref())?;
    drop(selection);
    records.structural_workspace_bytes = records
        .structural_workspace_bytes
        .checked_sub(selection_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    Ok(())
}

pub(crate) fn build_direct_grayscale_plan<'a>(
    data: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
) -> Result<J2kDirectGrayscalePlan> {
    ctx.release_reusable_allocations();
    let result = build_direct_grayscale_plan_inner(
        data,
        data,
        main_header,
        retained_image_bytes,
        ctx,
        None,
        None,
    );
    ctx.release_reusable_allocations();
    result
}

fn build_direct_grayscale_plan_inner<'a>(
    data: &'a [u8],
    payload_range_owner: &'a [u8],
    main_header: &MainHeader<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
    ht_payloads: Option<&mut Vec<HtCodeBlockPayloadRanges>>,
    classic_payloads: Option<&mut ClassicPayloadCollector<'_>>,
) -> Result<J2kDirectGrayscalePlan> {
    let mut reader = BitCursor::with_stop_flag(data, ctx.operation_control().cancellation());
    let tiles = tile::for_plan(&mut reader, main_header, retained_image_bytes)?;
    require_f32_exact_transforms(&tiles)?;
    ctx.storage.structure_work = StructureWork::for_decode(main_header, &tiles);

    if tiles.len() != 1 {
        return Err(DecodingError::DirectPlanUnsupported(
            DirectPlanUnsupportedReason::GrayscaleSingleTileCodestream,
        )
        .into());
    }

    let mut next_band_id = 0;
    let output_region = ctx.tile_decode_context.wanted_output;
    let plan = build_direct_grayscale_tile_plan(
        data,
        payload_range_owner,
        &tiles[0],
        main_header,
        tiles.structural_workspace_bytes(),
        ctx,
        &mut next_band_id,
        output_region,
        None,
        ht_payloads,
        classic_payloads,
    )?;
    reject_grayscale_mct(&tiles, main_header)?;
    Ok(plan)
}

#[expect(
    clippy::too_many_arguments,
    reason = "tile-local planning keeps the borrowed input, retained baseline, global band namespace, output region, and payload collector explicit"
)]
fn build_direct_grayscale_tile_plan<'a>(
    data: &'a [u8],
    payload_range_owner: &'a [u8],
    tile: &TileToDecode<'a>,
    main_header: &MainHeader<'a>,
    structural_workspace_bytes: usize,
    ctx: &mut DecoderContext<'a>,
    next_band_id: &mut J2kDirectBandId,
    decode_region: Option<super::WantedOutput>,
    store_region: Option<super::WantedOutput>,
    ht_payloads: Option<&mut Vec<HtCodeBlockPayloadRanges>>,
    mut classic_payloads: Option<&mut ClassicPayloadCollector<'_>>,
) -> Result<J2kDirectGrayscalePlan> {
    if tile.components.len() != 1 {
        return Err(DecodingError::DirectPlanUnsupported(
            DirectPlanUnsupportedReason::GrayscaleSingleComponentCodestream,
        )
        .into());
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

    let component = &tile.components[0];
    let mut budget = DecodeAllocationBudget::for_storage(&ctx.storage)?;
    if let Some(collector) = classic_payloads.as_deref_mut() {
        collector.prepare(
            ctx.storage.code_blocks.len(),
            ctx.storage.segment_shares.len(),
            &mut budget,
        )?;
    }
    build_component_plan_from_storage(
        PayloadRangeOwner {
            encoded_input: payload_range_owner,
            codestream: data,
        },
        tile,
        main_header,
        &ctx.storage,
        0,
        component.level_shift_f32(),
        &mut budget,
        next_band_id,
        store_region,
        ht_payloads,
        classic_payloads,
        false,
    )
}

fn referenced_output_region(
    main_header: &MainHeader<'_>,
    ctx: &DecoderContext<'_>,
) -> super::WantedOutput {
    ctx.tile_decode_context
        .wanted_output
        .unwrap_or(super::WantedOutput {
            upper_left: Position { x: 0, y: 0 },
            size: Dimensions {
                width: main_header.grid.output_size().width,
                height: main_header.grid.output_size().height,
            },
        })
}

fn output_region_rect(output_region: super::WantedOutput) -> J2kRect {
    J2kRect {
        x0: output_region.upper_left.x,
        y0: output_region.upper_left.y,
        x1: output_region
            .upper_left
            .x
            .saturating_add(output_region.size.width),
        y1: output_region
            .upper_left
            .y
            .saturating_add(output_region.size.height),
    }
}

fn validate_grayscale_tile(tile: &TileToDecode<'_>) -> Result<()> {
    if tile.components.len() != 1 {
        return Err(DecodingError::DirectPlanUnsupported(
            DirectPlanUnsupportedReason::GrayscaleSingleComponentCodestream,
        )
        .into());
    }
    validate_unit_sampled_component(&tile.components[0])
}

/// A multiple component transform needs three components: a decode of a
/// one-component image one of whose tiles asks for one fails, as
/// `mct::apply_inverse` does, after every tile's packets are parsed, and so
/// does its plan, once every tile it covers is planned.
fn reject_grayscale_mct(tiles: &[TileToDecode<'_>], main_header: &MainHeader<'_>) -> Result<()> {
    if main_header.damage_is_error
        && tiles
            .iter()
            .any(|tile| tile.multiple_component_transformation)
    {
        return Err(ColorError::Mct.into());
    }
    Ok(())
}

fn validate_color_tile<const COMPONENT_COUNT: usize>(
    tile: &TileToDecode<'_>,
    component_count_error: DirectPlanUnsupportedReason,
) -> Result<()> {
    if tile.components.len() != COMPONENT_COUNT {
        return Err(DecodingError::DirectPlanUnsupported(component_count_error).into());
    }
    for component in &tile.components {
        validate_unit_sampled_component(component)?;
    }
    let transform = tile.components[0].transformation();
    if tile.multiple_component_transformation
        && (transform != tile.components[1].transformation()
            || transform != tile.components[2].transformation())
    {
        return Err(ColorError::Mct.into());
    }
    Ok(())
}

fn validate_unit_sampled_component(component: &ComponentParameters) -> Result<()> {
    if component.siz.separation_x.get() != 1 || component.siz.separation_y.get() != 1 {
        return Err(DecodingError::DirectPlanUnsupported(
            DirectPlanUnsupportedReason::ComponentUnitSampled,
        )
        .into());
    }
    Ok(())
}

fn tile_intersects_output(
    tile: &TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    output_region: super::WantedOutput,
) -> Result<bool> {
    let component = tile
        .components
        .first()
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    validate_unit_sampled_component(component)?;
    Ok(tile_intersects_output_region(
        tile.area,
        &main_header.grid,
        output_region,
    ))
}

fn payload_record_span(
    first_record: usize,
    record_count: usize,
) -> Result<J2kReferencedPayloadRecordSpan> {
    first_record
        .checked_add(record_count)
        .ok_or(ValidationError::ImageTooLarge)?;
    Ok(J2kReferencedPayloadRecordSpan {
        first_record,
        record_count,
    })
}

/// Moves one tile's payload records into the plan-wide list and charges any
/// growth to `budget`, so the next tile plans against everything retained so
/// far. The first allocated list is adopted without a copy.
fn append_retained_records<T>(
    budget: &mut DecodeAllocationBudget,
    records: &mut Vec<T>,
    tile_records: &mut Vec<T>,
) -> Result<()> {
    if records.capacity() == 0 {
        core::mem::swap(records, tile_records);
        return budget.include_elements::<T>(records.capacity());
    }
    budget.reserve_additional(records, tile_records.len())?;
    records.append(tile_records);
    Ok(())
}

fn append_decode_elements<T>(destination: &mut Vec<T>, source: &mut Vec<T>) -> Result<()> {
    let target_len = destination
        .len()
        .checked_add(source.len())
        .ok_or(ValidationError::ImageTooLarge)?;
    crate::try_reserve_decode_elements(destination, target_len)?;
    destination.append(source);
    Ok(())
}

fn append_classic_payload_records(
    payloads: &mut Vec<J2kClassicCodeBlockPayload>,
    ranges: &mut Vec<J2kCodestreamRange>,
    tile_payloads: &mut Vec<J2kClassicCodeBlockPayload>,
    tile_ranges: &mut Vec<J2kCodestreamRange>,
) -> Result<()> {
    let range_base = ranges.len();
    for payload in tile_payloads.iter_mut() {
        payload.first_range = payload
            .first_range
            .checked_add(range_base)
            .ok_or(ValidationError::ImageTooLarge)?;
        let end_range = payload.end_range().ok_or(ValidationError::ImageTooLarge)?;
        let combined_range_len = range_base
            .checked_add(tile_ranges.len())
            .ok_or(ValidationError::ImageTooLarge)?;
        if end_range > combined_range_len {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
    }
    append_decode_elements(payloads, tile_payloads)?;
    append_decode_elements(ranges, tile_ranges)
}

/// A tile's decoded and destination rectangles, or `None` when it stores
/// nothing: tile selection rounds tile bounds outward onto the reduced grid,
/// so it can keep a boundary tile that contributes no samples.
fn grayscale_plan_rects(
    geometry: &J2kDirectGrayscalePlan,
    output_rect: J2kRect,
) -> Result<Option<(J2kRect, J2kRect)>> {
    let mut stores = geometry.steps.iter().filter_map(|step| match step {
        J2kDirectGrayscaleStep::Store(store) => Some(store),
        J2kDirectGrayscaleStep::ClassicSubBand(_)
        | J2kDirectGrayscaleStep::HtSubBand(_)
        | J2kDirectGrayscaleStep::Idwt(_) => None,
    });
    let store = stores.next().ok_or(DecodingError::CodeBlockDecodeFailure)?;
    if stores.next().is_some() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    if store.copy_width == 0 || store.copy_height == 0 {
        return Ok(None);
    }
    let destination_rect = J2kRect {
        x0: store.output_x,
        y0: store.output_y,
        x1: store.output_x.saturating_add(store.copy_width),
        y1: store.output_y.saturating_add(store.copy_height),
    };
    let decoded_rect = J2kRect {
        x0: output_rect.x0.saturating_add(destination_rect.x0),
        y0: output_rect.y0.saturating_add(destination_rect.y0),
        x1: output_rect.x0.saturating_add(destination_rect.x1),
        y1: output_rect.y0.saturating_add(destination_rect.y1),
    };
    Ok(Some((decoded_rect, destination_rect)))
}

/// The rectangles every component of a tile shares, or `None` when none of
/// them stores anything.
fn color_plan_rects<const COMPONENT_COUNT: usize>(
    component_plans: &[J2kDirectGrayscalePlan],
    output_rect: J2kRect,
) -> Result<Option<(J2kRect, J2kRect)>> {
    if component_plans.len() != COMPONENT_COUNT {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let expected = grayscale_plan_rects(&component_plans[0], output_rect)?;
    for component in &component_plans[1..] {
        if grayscale_plan_rects(component, output_rect)? != expected {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
    }
    Ok(expected)
}

fn validate_referenced_payload_records(
    component_plans: &[J2kDirectGrayscalePlan],
    payloads: &[HtCodeBlockPayloadRanges],
) -> Result<()> {
    let mut record_count = 0_usize;
    for component in component_plans {
        record_count = record_count
            .checked_add(validate_ht_payload_records(
                component,
                payloads
                    .get(record_count..)
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?,
            )?)
            .ok_or(ValidationError::ImageTooLarge)?;
    }
    if record_count != payloads.len() {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(())
}

fn validate_and_strip_classic_payload_owners(
    component_plans: &mut [J2kDirectGrayscalePlan],
    payload_count: usize,
) -> Result<()> {
    let mut job_count = 0usize;
    for component in component_plans {
        job_count = job_count
            .checked_add(strip_classic_payload_owners(component)?)
            .ok_or(ValidationError::ImageTooLarge)?;
    }
    if job_count != payload_count {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(())
}
