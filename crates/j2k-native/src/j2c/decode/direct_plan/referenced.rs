// SPDX-License-Identifier: MIT OR Apache-2.0

//! Build direct tile geometry with payload ranges into the caller's encoded input.
use super::super::OutputRegion;
use super::{
    append_classic_payload_records, append_retained_records, build_direct_grayscale_tile_plan,
    color::build_direct_color_tile_components_plan, color_plan_rects, grayscale_plan_rects,
    output_region_rect, payload_record_span, referenced_output_region, reject_grayscale_mct,
    require_f32_exact_transforms, tile, tile_intersects_output,
    validate_and_strip_classic_payload_owners, validate_color_tile, validate_grayscale_tile,
    validate_referenced_payload_records, BitReader, ClassicPayloadCollector,
    DecodeAllocationBudget, DecoderContext, DirectPlanUnsupportedReason, Header,
    HtCodeBlockPayloadRanges, J2kClassicCodeBlockPayload, J2kCodestreamRange, J2kDirectBandId,
    J2kRect, J2kReferencedClassicPlan, J2kReferencedHtj2kPlan, J2kReferencedTileGeometry,
    J2kReferencedTilePlan, J2kWaveletTransform, Result, Tile, ValidationError, Vec,
};

#[derive(Clone, Copy)]
pub(crate) enum ReferencedLayout {
    Grayscale,
    Rgb,
    Rgba,
}

pub(crate) struct ReferencedPlanInput<'h, 'a> {
    pub(crate) data: &'a [u8],
    pub(crate) payload_owner: &'a [u8],
    pub(crate) header: &'h Header<'a>,
    pub(crate) retained_image_bytes: usize,
    pub(crate) layout: ReferencedLayout,
}

#[derive(Default)]
struct PayloadRecords {
    ht: Vec<HtCodeBlockPayloadRanges>,
    classic: Vec<J2kClassicCodeBlockPayload>,
    ranges: Vec<J2kCodestreamRange>,
}

impl PayloadRecords {
    fn validate_geometry(
        &self,
        geometry: &mut J2kReferencedTileGeometry,
        output_rect: J2kRect,
        ht: bool,
    ) -> Result<Option<(J2kRect, J2kRect)>> {
        let components = match geometry {
            J2kReferencedTileGeometry::Grayscale(plan) => core::slice::from_mut(plan),
            J2kReferencedTileGeometry::Color(plan) => plan.component_plans.as_mut_slice(),
            J2kReferencedTileGeometry::Rgba(plan) => plan.component_plans.as_mut_slice(),
        };
        if ht {
            validate_referenced_payload_records(components, &self.ht)?;
        }
        validate_and_strip_classic_payload_owners(components, self.classic.len())?;
        match geometry {
            J2kReferencedTileGeometry::Grayscale(plan) => grayscale_plan_rects(plan, output_rect),
            J2kReferencedTileGeometry::Color(plan) => {
                color_plan_rects::<3>(&plan.component_plans, output_rect)
            }
            J2kReferencedTileGeometry::Rgba(plan) => {
                color_plan_rects::<4>(&plan.component_plans, output_rect)
            }
        }
    }
}

struct ReferencedTiles {
    tiles: Vec<J2kReferencedTilePlan>,
    full_dimensions: (u32, u32),
    output_rect: J2kRect,
    payloads: PayloadRecords,
}

impl<'a> ReferencedPlanInput<'_, 'a> {
    pub(crate) fn htj2k(&self, ctx: &mut DecoderContext<'a>) -> Result<J2kReferencedHtj2kPlan> {
        let result = self.build_tiles::<true>(ctx)?;
        let constructor = match self.layout {
            ReferencedLayout::Grayscale => J2kReferencedHtj2kPlan::grayscale,
            ReferencedLayout::Rgb => J2kReferencedHtj2kPlan::color,
            ReferencedLayout::Rgba => J2kReferencedHtj2kPlan::rgba,
        };
        Ok(constructor(
            result.tiles,
            result.full_dimensions,
            result.output_rect,
            result.payloads.ht,
        ))
    }

    pub(crate) fn classic(&self, ctx: &mut DecoderContext<'a>) -> Result<J2kReferencedClassicPlan> {
        let result = self.build_tiles::<false>(ctx)?;
        let constructor = match self.layout {
            ReferencedLayout::Grayscale => J2kReferencedClassicPlan::grayscale,
            ReferencedLayout::Rgb => J2kReferencedClassicPlan::color,
            ReferencedLayout::Rgba => J2kReferencedClassicPlan::rgba,
        };
        Ok(constructor(
            result.tiles,
            result.full_dimensions,
            result.output_rect,
            result.payloads.classic,
            result.payloads.ranges,
        ))
    }

    fn build_tiles<const HT: bool>(&self, ctx: &mut DecoderContext<'a>) -> Result<ReferencedTiles> {
        ctx.release_reusable_allocations();
        let result = self.collect_tiles::<HT>(ctx);
        ctx.release_reusable_allocations();
        result
    }

    fn collect_tiles<const HT: bool>(
        &self,
        ctx: &mut DecoderContext<'a>,
    ) -> Result<ReferencedTiles> {
        let mut reader =
            BitReader::with_cancellation(self.data, ctx.operation_control().cancellation());
        let parsed = tile::for_plan(&mut reader, self.header, self.retained_image_bytes)?;
        require_f32_exact_transforms(&parsed)?;
        let region = referenced_output_region(self.header, ctx);
        let output_rect = output_region_rect(region);
        let structural_bytes = parsed.structural_workspace_bytes();
        let mut tiles = Vec::new();
        let mut retained = if HT {
            let mut budget = DecodeAllocationBudget::from_live_bytes(structural_bytes)?;
            budget.reserve_new(&mut tiles, parsed.len())?;
            Some(budget)
        } else {
            crate::try_reserve_decode_elements(&mut tiles, parsed.len())?;
            None
        };
        let mut payloads = PayloadRecords::default();
        let mut next_band_id = 0;

        for tile in parsed.iter() {
            match self.layout {
                ReferencedLayout::Grayscale => validate_grayscale_tile(tile)?,
                ReferencedLayout::Rgb => validate_color_tile::<3>(
                    tile,
                    DirectPlanUnsupportedReason::ColorThreeComponentRgbCodestream,
                )?,
                ReferencedLayout::Rgba => validate_color_tile::<4>(
                    tile,
                    DirectPlanUnsupportedReason::RgbaFourComponentRgbCodestream,
                )?,
            }
            if !tile_intersects_output(tile, self.header, region)? {
                continue;
            }

            let mut records = PayloadRecords::default();
            let live_bytes = retained.map_or(structural_bytes, DecodeAllocationBudget::live_bytes);
            let mut geometry = self.tile_geometry::<HT>(
                tile,
                region,
                live_bytes,
                ctx,
                &mut next_band_id,
                &mut records,
            )?;
            let rects = records.validate_geometry(&mut geometry, output_rect, HT)?;
            let Some((decoded_rect, destination_rect)) = rects else {
                continue;
            };
            // Mixed HT tiles keep their classic fragments locally. A classic plan
            // rebases those fragments onto one image-wide range list.
            let (span, classic, ranges) = if let Some(budget) = &mut retained {
                let start = payloads.ht.len();
                let count = records.ht.len();
                append_retained_records(budget, &mut payloads.ht, &mut records.ht)?;
                (
                    payload_record_span(start, count)?,
                    records.classic,
                    records.ranges,
                )
            } else {
                let start = payloads.classic.len();
                let count = records.classic.len();
                append_classic_payload_records(
                    &mut payloads.classic,
                    &mut payloads.ranges,
                    &mut records.classic,
                    &mut records.ranges,
                )?;
                (payload_record_span(start, count)?, Vec::new(), Vec::new())
            };
            tiles.push(J2kReferencedTilePlan::new(
                usize::try_from(tile.idx).map_err(|_| ValidationError::ImageTooLarge)?,
                decoded_rect,
                destination_rect,
                span,
                classic,
                ranges,
                J2kWaveletTransform::from(tile.component_infos[0].wavelet_transform()),
                geometry,
            ));
        }
        if matches!(self.layout, ReferencedLayout::Grayscale) {
            reject_grayscale_mct(&parsed, self.header)?;
        }
        Ok(ReferencedTiles {
            tiles,
            full_dimensions: (
                self.header.size_data.image_width(),
                self.header.size_data.image_height(),
            ),
            output_rect,
            payloads,
        })
    }

    fn tile_geometry<const HT: bool>(
        &self,
        tile: &Tile<'a>,
        region: OutputRegion,
        live_bytes: usize,
        ctx: &mut DecoderContext<'a>,
        next_band_id: &mut J2kDirectBandId,
        records: &mut PayloadRecords,
    ) -> Result<J2kReferencedTileGeometry> {
        let ht = HT.then_some(&mut records.ht);
        let mut classic = ClassicPayloadCollector {
            payloads: &mut records.classic,
            ranges: &mut records.ranges,
        };
        match self.layout {
            ReferencedLayout::Grayscale => Ok(J2kReferencedTileGeometry::Grayscale(
                build_direct_grayscale_tile_plan(
                    self.data,
                    self.payload_owner,
                    tile,
                    self.header,
                    live_bytes,
                    ctx,
                    next_band_id,
                    Some(region),
                    Some(region),
                    ht,
                    Some(&mut classic),
                )?,
            )),
            ReferencedLayout::Rgb => Ok(J2kReferencedTileGeometry::Color(
                build_direct_color_tile_components_plan::<3>(
                    self.data,
                    self.payload_owner,
                    tile,
                    self.header,
                    live_bytes,
                    ctx,
                    DirectPlanUnsupportedReason::ColorThreeComponentRgbCodestream,
                    next_band_id,
                    Some(region),
                    Some(region),
                    ht,
                    Some(&mut classic),
                    false,
                )?
                .into_rgb(),
            )),
            ReferencedLayout::Rgba => Ok(J2kReferencedTileGeometry::Rgba(
                build_direct_color_tile_components_plan::<4>(
                    self.data,
                    self.payload_owner,
                    tile,
                    self.header,
                    live_bytes,
                    ctx,
                    DirectPlanUnsupportedReason::RgbaFourComponentRgbCodestream,
                    next_band_id,
                    Some(region),
                    Some(region),
                    ht,
                    Some(&mut classic),
                    false,
                )?
                .into_rgba(),
            )),
        }
    }
}
