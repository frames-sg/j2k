// SPDX-License-Identifier: MIT OR Apache-2.0

//! Retained HTJ2K and classic grayscale plan construction.

use super::{
    append_classic_payload_records, append_retained_records, bail,
    build_direct_grayscale_tile_plan, grayscale_plan_rects, output_region_rect, parse_plan_tiles,
    payload_record_span, referenced_output_region, reject_grayscale_mct,
    strip_classic_payload_owners, tile_intersects_output, validate_grayscale_tile,
    validate_ht_payload_records, BitReader, ClassicPayloadCollector, DecodeAllocationBudget,
    DecoderContext, DecodingError, Header, J2kReferencedClassicPlan, J2kReferencedHtj2kPlan,
    J2kReferencedTileGeometry, J2kReferencedTilePlan, Result, ValidationError, Vec,
};

pub(crate) fn build_referenced_htj2k_grayscale_plan<'a>(
    data: &'a [u8],
    payload_range_owner: &'a [u8],
    header: &Header<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
) -> Result<J2kReferencedHtj2kPlan> {
    ctx.release_reusable_allocations();
    let result = (|| {
        let mut reader = BitReader::with_cancellation(data, ctx.operation_control().cancellation());
        let parsed_tiles = parse_plan_tiles(&mut reader, header, retained_image_bytes)?;
        let output_region = referenced_output_region(header, ctx);
        let output_rect = output_region_rect(output_region);
        let mut retained =
            DecodeAllocationBudget::from_live_bytes(parsed_tiles.structural_workspace_bytes())?;
        let mut payloads = Vec::new();
        let mut tile_plans = Vec::new();
        retained.reserve_new(&mut tile_plans, parsed_tiles.len())?;
        let mut next_band_id = 0;

        for tile in parsed_tiles.iter() {
            validate_grayscale_tile(tile)?;
            if !tile_intersects_output(tile, header, output_region)? {
                continue;
            }
            let first_record = payloads.len();
            let mut tile_payloads = Vec::new();
            let mut tile_classic_payloads = Vec::new();
            let mut tile_classic_ranges = Vec::new();
            let mut classic_collector = ClassicPayloadCollector {
                payloads: &mut tile_classic_payloads,
                ranges: &mut tile_classic_ranges,
            };
            let mut geometry = build_direct_grayscale_tile_plan(
                data,
                payload_range_owner,
                tile,
                header,
                retained.live_bytes(),
                ctx,
                &mut next_band_id,
                Some(output_region),
                Some(output_region),
                Some(&mut tile_payloads),
                Some(&mut classic_collector),
            )?;
            let record_count = validate_ht_payload_records(&geometry, &tile_payloads)?;
            if record_count != tile_payloads.len() {
                bail!(DecodingError::CodeBlockDecodeFailure);
            }
            let classic_job_count = strip_classic_payload_owners(&mut geometry)?;
            if classic_job_count != tile_classic_payloads.len() {
                bail!(DecodingError::CodeBlockDecodeFailure);
            }
            let Some((decoded_rect, destination_rect)) =
                grayscale_plan_rects(&geometry, output_rect)?
            else {
                continue;
            };
            append_retained_records(&mut retained, &mut payloads, &mut tile_payloads)?;
            let payload_records = payload_record_span(first_record, record_count)?;
            tile_plans.push(J2kReferencedTilePlan::new(
                usize::try_from(tile.idx).map_err(|_| ValidationError::ImageTooLarge)?,
                decoded_rect,
                destination_rect,
                payload_records,
                tile_classic_payloads,
                tile_classic_ranges,
                super::J2kWaveletTransform::from(tile.component_infos[0].wavelet_transform()),
                J2kReferencedTileGeometry::Grayscale(geometry),
            ));
        }
        reject_grayscale_mct(&parsed_tiles, header)?;

        Ok(J2kReferencedHtj2kPlan::grayscale(
            tile_plans,
            (
                header.size_data.image_width(),
                header.size_data.image_height(),
            ),
            output_rect,
            payloads,
        ))
    })();
    ctx.release_reusable_allocations();
    result
}

pub(crate) fn build_referenced_classic_grayscale_plan<'a>(
    data: &'a [u8],
    payload_range_owner: &'a [u8],
    header: &Header<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
) -> Result<J2kReferencedClassicPlan> {
    ctx.release_reusable_allocations();
    let result = (|| {
        let mut reader = BitReader::with_cancellation(data, ctx.operation_control().cancellation());
        let parsed_tiles = parse_plan_tiles(&mut reader, header, retained_image_bytes)?;
        let output_region = referenced_output_region(header, ctx);
        let output_rect = output_region_rect(output_region);
        let mut payloads = Vec::new();
        let mut ranges = Vec::new();
        let mut tile_plans = Vec::new();
        crate::try_reserve_decode_elements(&mut tile_plans, parsed_tiles.len())?;
        let mut next_band_id = 0;

        for tile in parsed_tiles.iter() {
            validate_grayscale_tile(tile)?;
            if !tile_intersects_output(tile, header, output_region)? {
                continue;
            }
            let first_record = payloads.len();
            let mut tile_payloads = Vec::new();
            let mut tile_ranges = Vec::new();
            let mut collector = ClassicPayloadCollector {
                payloads: &mut tile_payloads,
                ranges: &mut tile_ranges,
            };
            let mut geometry = build_direct_grayscale_tile_plan(
                data,
                payload_range_owner,
                tile,
                header,
                parsed_tiles.structural_workspace_bytes(),
                ctx,
                &mut next_band_id,
                Some(output_region),
                Some(output_region),
                None,
                Some(&mut collector),
            )?;
            let job_count = strip_classic_payload_owners(&mut geometry)?;
            if job_count != tile_payloads.len() {
                bail!(DecodingError::CodeBlockDecodeFailure);
            }
            let Some((decoded_rect, destination_rect)) =
                grayscale_plan_rects(&geometry, output_rect)?
            else {
                continue;
            };
            append_classic_payload_records(
                &mut payloads,
                &mut ranges,
                &mut tile_payloads,
                &mut tile_ranges,
            )?;
            let payload_records = payload_record_span(first_record, job_count)?;
            tile_plans.push(J2kReferencedTilePlan::new(
                usize::try_from(tile.idx).map_err(|_| ValidationError::ImageTooLarge)?,
                decoded_rect,
                destination_rect,
                payload_records,
                Vec::new(),
                Vec::new(),
                super::J2kWaveletTransform::from(tile.component_infos[0].wavelet_transform()),
                J2kReferencedTileGeometry::Grayscale(geometry),
            ));
        }
        reject_grayscale_mct(&parsed_tiles, header)?;

        Ok(J2kReferencedClassicPlan::grayscale(
            tile_plans,
            (
                header.size_data.image_width(),
                header.size_data.image_height(),
            ),
            output_rect,
            payloads,
            ranges,
        ))
    })();
    ctx.release_reusable_allocations();
    result
}
