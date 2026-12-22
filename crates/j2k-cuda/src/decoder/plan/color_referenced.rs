// SPDX-License-Identifier: MIT OR Apache-2.0

//! Retained HTJ2K and classic color-plan construction.

mod classic;
mod ht;

use j2k_native::{
    J2kDirectGrayscalePlan, J2kRect, J2kReferencedImageGeometry, J2kReferencedTilePlan,
    J2kWaveletTransform,
};

use super::{
    profile, rgba_bit_depths_from_rgb, CudaHtj2kColorDecodePlans, CudaHtj2kDecodePlan,
    CudaHtj2kDecodeProfileDetail, CudaHtj2kProfileReport, CudaHtj2kTransform, Error,
    HostPhaseBudget, UNIT_COMPONENT_SAMPLING,
};

struct ReferencedColorPlanMessages {
    output_geometry: &'static str,
    payload_span: [&'static str; 3],
    trailing_payloads: &'static str,
    profile_operation: &'static str,
}

const CLASSIC_PLAN_MESSAGES: ReferencedColorPlanMessages = ReferencedColorPlanMessages {
    output_geometry: "prepared CUDA classic color tile output geometry is inconsistent",
    payload_span: [
        "prepared CUDA classic color tile payload spans are not contiguous",
        "prepared CUDA classic color tile payload span overflows",
        "prepared CUDA classic color tile payload span is out of bounds",
    ],
    trailing_payloads: "prepared CUDA classic color tile payloads contain trailing records",
    profile_operation: "prepared_classic_color_tile_plan",
};

const HT_PLAN_MESSAGES: ReferencedColorPlanMessages = ReferencedColorPlanMessages {
    output_geometry: "prepared CUDA color tile output geometry is inconsistent",
    payload_span: [
        "prepared CUDA color tile payload spans are not contiguous",
        "prepared CUDA color tile payload span overflows",
        "prepared CUDA color tile payload span is out of bounds",
    ],
    trailing_payloads: "prepared CUDA color tile payloads contain trailing records",
    profile_operation: "prepared_color_tile_plan",
};

fn build_referenced_color_plans<Payload>(
    geometry: J2kReferencedImageGeometry<'_>,
    payloads: &[Payload],
    output_dimensions: (u32, u32),
    host_budget: &mut HostPhaseBudget,
    messages: &ReferencedColorPlanMessages,
    validate_payloads: impl FnOnce() -> Result<(), Error>,
    mut build_tile: impl FnMut(
        &J2kReferencedTilePlan,
        &[Payload],
        J2kRect,
        &mut HostPhaseBudget,
    ) -> Result<CudaHtj2kColorDecodePlans, Error>,
) -> Result<Vec<CudaHtj2kColorDecodePlans>, Error> {
    let total_start = profile::profile_now(true);
    validate_payloads()?;
    let output_rect = geometry.output_rect();
    if (output_rect.width(), output_rect.height()) != output_dimensions {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::geometry_mismatch(messages.output_geometry),
        ));
    }
    let mut colors = host_budget.try_vec_with_capacity(geometry.tiles().len())?;
    let mut next_payload = 0usize;
    for tile in geometry.tiles() {
        let (payload_end, tile_payloads) =
            super::referenced_tile_payloads(payloads, tile, next_payload, messages.payload_span)?;
        let mut color = build_tile(tile, tile_payloads, output_rect, host_budget)?;
        color.report.total_us = profile::elapsed_us(total_start);
        color.report.emit(messages.profile_operation);
        colors.push(color);
        next_payload = payload_end;
    }
    if next_payload != payloads.len() {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::geometry_mismatch(messages.trailing_payloads),
        ));
    }
    Ok(colors)
}

type ReferencedTileColorGeometry<'a> = (
    (u32, u32),
    [u8; 4],
    bool,
    J2kWaveletTransform,
    &'a [J2kDirectGrayscalePlan],
);

fn tile_color_geometry<'a>(
    tile: &'a J2kReferencedTilePlan,
    grayscale_error: &'static str,
) -> Result<ReferencedTileColorGeometry<'a>, Error> {
    if let Some(geometry) = tile.color_geometry() {
        return Ok((
            geometry.dimensions,
            rgba_bit_depths_from_rgb(geometry.bit_depths),
            geometry.mct,
            geometry.transform,
            &geometry.component_plans,
        ));
    }
    if let Some(geometry) = tile.rgba_geometry() {
        return Ok((
            geometry.dimensions,
            geometry.bit_depths,
            geometry.mct,
            geometry.transform,
            &geometry.component_plans,
        ));
    }
    Err(Error::capability_rejected(
        j2k_core::CapabilityRejection::geometry_mismatch(grayscale_error),
    ))
}

fn color_plan(
    geometry: ReferencedTileColorGeometry<'_>,
    output_rect: J2kRect,
    payload_start: usize,
    payload_end: usize,
    flatten_started: Option<std::time::Instant>,
    components: Vec<CudaHtj2kDecodePlan>,
) -> CudaHtj2kColorDecodePlans {
    let (mct_dimensions, bit_depths, mct, transform, _) = geometry;
    let classic_block_count = components
        .iter()
        .map(|plan| plan.classic_code_blocks().len())
        .sum::<usize>();
    let ht_block_count = components
        .iter()
        .map(|plan| plan.code_blocks().len())
        .sum::<usize>();
    CudaHtj2kColorDecodePlans {
        output_index: 0,
        dimensions: (output_rect.width(), output_rect.height()),
        mct_dimensions,
        sampling: UNIT_COMPONENT_SAMPLING,
        bit_depths,
        mct,
        transform: CudaHtj2kTransform::from_native(transform),
        payload: Vec::new(),
        components,
        report: CudaHtj2kProfileReport {
            flatten_us: profile::elapsed_us(flatten_started),
            block_count: classic_block_count.saturating_add(ht_block_count),
            classic_block_count,
            ht_block_count,
            payload_bytes: payload_end.saturating_sub(payload_start),
            residency: crate::SurfaceResidency::CudaResidentDecode,
            detail: CudaHtj2kDecodeProfileDetail::default(),
            ..CudaHtj2kProfileReport::default()
        },
    }
}

pub(in crate::decoder) use self::{
    classic::build_cuda_classic_color_plans_from_referenced_with_profile,
    ht::{
        build_cuda_htj2k_color_plan_from_referenced_direct_source,
        build_cuda_htj2k_color_plans_from_referenced_with_profile,
    },
};
