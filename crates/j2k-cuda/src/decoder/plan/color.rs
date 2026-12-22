// SPDX-License-Identifier: MIT OR Apache-2.0

//! One-shot classic and HTJ2K color-plan construction.

use super::{
    flatten_cuda_color_components, flatten_cuda_color_components_with_budget, native_decode_error,
    parse_at_scale, parse_with_host_cap, profile, rgba_bit_depths_from_rgb,
    CudaHtj2kColorDecodePlans, CudaHtj2kDecodePlan, CudaHtj2kDecodeProfileDetail,
    CudaHtj2kProfileReport, CudaHtj2kTransform, DecodeSettings, DeviceDecodePlan, Error,
    NativeDecoderContext, PixelFormat, Rect, UNIT_COMPONENT_SAMPLING,
};

/// The size of a component of sampling `sampling` in an origin-zero image of
/// `dimensions`.
pub(in crate::decoder) fn sampled_dimensions(
    dimensions: (u32, u32),
    sampling: (u8, u8),
) -> (u32, u32) {
    (
        dimensions.0.div_ceil(u32::from(sampling.0.max(1))),
        dimensions.1.div_ceil(u32::from(sampling.1.max(1))),
    )
}

/// Check that each component of a component-grid `plan` has the size its
/// sampling gives it, which the replication onto the image grid relies on.
pub(super) fn check_component_grid(
    plan: &j2k_native::J2kDirectColorPlan,
    sampling: [(u8, u8); 3],
) -> Result<(), Error> {
    let sized_by_sampling = plan.component_plans.len() == sampling.len()
        && plan
            .component_plans
            .iter()
            .zip(sampling)
            .all(|(component, (sx, sy))| {
                sx != 0
                    && sy != 0
                    && component.dimensions == sampled_dimensions(plan.dimensions, (sx, sy))
            });
    if sized_by_sampling {
        return Ok(());
    }
    Err(Error::capability_rejected(
        j2k_core::CapabilityRejection::geometry_mismatch(
            super::super::CUDA_HTJ2K_PLAN_INVARIANT_FAILED,
        ),
    ))
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::decoder) fn build_cuda_color_plan_from_bytes_for_device_plan_with_profile<'a>(
    input: &'a [u8],
    fmt: PixelFormat,
    device_plan: DeviceDecodePlan,
    settings: DecodeSettings,
    native_context: &mut NativeDecoderContext<'a>,
) -> Result<CudaHtj2kColorDecodePlans, Error> {
    let total_start = profile::profile_now(true);
    let parse_start = profile::profile_now(true);
    let image = parse_at_scale(input, &settings, device_plan.scale(), 0)?;
    let parse_us = profile::elapsed_us(parse_start);

    let plan_start = profile::profile_now(true);
    let native_plan = image
        .build_direct_color_plan_with_context(native_context)
        .map_err(native_decode_error)?;
    let plan_us = profile::elapsed_us(plan_start);
    let full = Rect::full(device_plan.source_dims());
    // A region is planned on the grid the decode writes: the source
    // rectangle itself at full resolution, unless every component shares a
    // sampling other than (1, 1).
    let selected_rect = (device_plan.source_rect() != full).then(|| device_plan.output_rect());

    let flatten_start = profile::profile_now(true);
    let (payload, components) = flatten_cuda_color_components(
        &native_plan,
        fmt,
        selected_rect.map(|rect| ((rect.x, rect.y), (rect.w, rect.h))),
        "j2k CUDA exact classic color plan owners",
    )?;
    let flatten_us = profile::elapsed_us(flatten_start);
    let report = color_plan_report(
        &components,
        payload.len(),
        total_start,
        parse_us,
        plan_us,
        flatten_us,
    );
    report.emit("classic_prepared_plan");
    Ok(CudaHtj2kColorDecodePlans {
        output_index: 0,
        dimensions: device_plan.output_dims(),
        mct_dimensions: native_plan.dimensions,
        sampling: UNIT_COMPONENT_SAMPLING,
        bit_depths: rgba_bit_depths_from_rgb(native_plan.bit_depths),
        mct: native_plan.mct,
        transform: CudaHtj2kTransform::from_native(native_plan.transform),
        payload,
        components,
        report,
    })
}

#[cfg(feature = "cuda-runtime")]
pub(in crate::decoder) fn build_cuda_htj2k_color_plans_from_bytes_with_profile<'a>(
    input: &'a [u8],
    fmt: PixelFormat,
    native_context: &mut NativeDecoderContext<'a>,
) -> Result<CudaHtj2kColorDecodePlans, Error> {
    build_cuda_htj2k_color_plans_from_bytes_with_profile_and_cap(
        input,
        fmt,
        native_context,
        j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES,
    )
}

pub(in crate::decoder) fn build_cuda_htj2k_color_plans_from_bytes_with_profile_and_cap<'a>(
    input: &'a [u8],
    fmt: PixelFormat,
    native_context: &mut NativeDecoderContext<'a>,
    host_cap: usize,
) -> Result<CudaHtj2kColorDecodePlans, Error> {
    let total_start = profile::profile_now(true);

    let parse_start = profile::profile_now(true);
    let (image, host_budget) = parse_with_host_cap(
        input,
        &DecodeSettings::default(),
        None,
        host_cap,
        "j2k CUDA bounded color planning",
    )?;
    let parse_us = profile::elapsed_us(parse_start);

    let plan_start = profile::profile_now(true);
    let native_plan = image
        .build_direct_color_plan_with_context(native_context)
        .map_err(native_decode_error)?;
    let plan_us = profile::elapsed_us(plan_start);

    finish_color_plan(
        &native_plan,
        fmt,
        host_cap,
        host_budget,
        total_start,
        parse_us,
        plan_us,
        UNIT_COMPONENT_SAMPLING,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the shared finish takes the plan, its budget and the timings its callers measured"
)]
pub(super) fn finish_color_plan(
    native_plan: &j2k_native::J2kDirectColorPlan,
    fmt: PixelFormat,
    host_cap: usize,
    mut host_budget: super::HostPhaseBudget,
    total_start: Option<j2k_profile::ProfileInstant>,
    parse_us: u128,
    plan_us: u128,
    sampling: [(u8, u8); 3],
) -> Result<CudaHtj2kColorDecodePlans, Error> {
    let flatten_start = profile::profile_now(true);
    host_budget.account_bytes(
        native_plan
            .retained_allocation_bytes()
            .map_err(j2k_native::DecodeError::from)
            .map_err(native_decode_error)?,
    )?;
    let (payload, components) = flatten_cuda_color_components_with_budget(
        native_plan,
        fmt,
        None,
        host_cap,
        &mut host_budget,
    )?;
    let flatten_us = profile::elapsed_us(flatten_start);
    let report = color_plan_report(
        &components,
        payload.len(),
        total_start,
        parse_us,
        plan_us,
        flatten_us,
    );
    report.emit("plan");
    Ok(CudaHtj2kColorDecodePlans {
        output_index: 0,
        dimensions: native_plan.dimensions,
        mct_dimensions: native_plan.dimensions,
        sampling,
        bit_depths: rgba_bit_depths_from_rgb(native_plan.bit_depths),
        mct: native_plan.mct,
        transform: CudaHtj2kTransform::from_native(native_plan.transform),
        payload,
        components,
        report,
    })
}

pub(super) fn color_plan_report(
    components: &[CudaHtj2kDecodePlan],
    payload_bytes: usize,
    total_start: Option<j2k_profile::ProfileInstant>,
    parse_us: u128,
    plan_us: u128,
    flatten_us: u128,
) -> CudaHtj2kProfileReport {
    let block_count = components
        .iter()
        .map(CudaHtj2kDecodePlan::block_count)
        .sum::<usize>();
    let classic_block_count = components
        .iter()
        .map(|plan| plan.classic_code_blocks().len())
        .sum::<usize>();
    let ht_block_count = components
        .iter()
        .map(|plan| plan.code_blocks().len())
        .sum::<usize>();
    CudaHtj2kProfileReport {
        parse_us,
        plan_us,
        flatten_us,
        total_us: profile::elapsed_us(total_start),
        block_count,
        classic_block_count,
        ht_block_count,
        payload_bytes,
        dispatch_count: 0,
        residency: crate::SurfaceResidency::CudaResidentDecode,
        detail: CudaHtj2kDecodeProfileDetail::default(),
        ..CudaHtj2kProfileReport::default()
    }
}
