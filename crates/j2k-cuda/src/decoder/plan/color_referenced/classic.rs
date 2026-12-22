// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_native::{
    J2kClassicCodeBlockPayload, J2kCodestreamRange, J2kRect, J2kReferencedClassicPlan,
    J2kReferencedTilePlan,
};

use super::super::{
    flatten_referenced_classic_cuda_color_tile_components, profile, CudaHtj2kColorDecodePlans,
    CudaHtj2kDecodePlan, Error, HostPhaseBudget, PixelFormat,
};
use super::{build_referenced_color_plans, color_plan, tile_color_geometry, CLASSIC_PLAN_MESSAGES};

pub(in crate::decoder) fn build_cuda_classic_color_plans_from_referenced_with_profile(
    input: &[u8],
    referenced: &J2kReferencedClassicPlan,
    fmt: PixelFormat,
    output_dimensions: (u32, u32),
    shared_payload: &mut Vec<u8>,
    host_budget: &mut HostPhaseBudget,
) -> Result<Vec<CudaHtj2kColorDecodePlans>, Error> {
    build_referenced_color_plans(
        referenced.image_geometry(),
        referenced.payloads(),
        output_dimensions,
        host_budget,
        &CLASSIC_PLAN_MESSAGES,
        || {
            CudaHtj2kDecodePlan::validate_referenced_classic_payload_sequence(
                referenced.payloads(),
                referenced.ranges(),
            )
        },
        |tile, payloads, output_rect, host_budget| {
            build_referenced_classic_color_tile(
                (input, referenced.ranges()),
                tile,
                payloads,
                fmt,
                output_rect,
                shared_payload,
                host_budget,
            )
        },
    )
}

fn build_referenced_classic_color_tile(
    source: (&[u8], &[J2kCodestreamRange]),
    tile: &J2kReferencedTilePlan,
    payloads: &[J2kClassicCodeBlockPayload],
    fmt: PixelFormat,
    output_rect: J2kRect,
    shared_payload: &mut Vec<u8>,
    host_budget: &mut HostPhaseBudget,
) -> Result<CudaHtj2kColorDecodePlans, Error> {
    let (geometry_dimensions, bit_depths, mct, transform, component_plans) = tile_color_geometry(
        tile,
        "prepared CUDA classic color batch received a grayscale tile",
    )?;
    if component_plans.len() != fmt.channels() {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::unsupported_format(
                "prepared CUDA classic color tile component count does not match its output format",
            ),
        ));
    }
    let payload_start = shared_payload.len();
    let flatten_start = profile::profile_now(true);
    let components = flatten_referenced_classic_cuda_color_tile_components(
        component_plans,
        payloads,
        source.1,
        source.0,
        fmt,
        (output_rect.x0, output_rect.y0),
        (output_rect.width(), output_rect.height()),
        shared_payload,
        host_budget,
    )?;
    Ok(color_plan(
        (
            geometry_dimensions,
            bit_depths,
            mct,
            transform,
            component_plans,
        ),
        output_rect,
        payload_start,
        shared_payload.len(),
        flatten_start,
        components,
    ))
}
