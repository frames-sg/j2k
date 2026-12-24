// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    prepared_direct_color_plan_supports_runtime, Arc, BatchLayout, Error, MetalImageDestination,
    MetalRuntime, PixelFormat, PreparedDirectColorPlan,
};

pub(super) fn validate_color_group(
    runtime: &MetalRuntime,
    plans: &[Arc<PreparedDirectColorPlan>],
    fmt: PixelFormat,
    layout: BatchLayout,
    destination: &MetalImageDestination,
) -> Result<(), Error> {
    let first = &plans[0];
    if !matches!(
        fmt,
        PixelFormat::Rgb8
            | PixelFormat::Rgb16
            | PixelFormat::RgbI16
            | PixelFormat::Rgba8
            | PixelFormat::Rgba16
            | PixelFormat::RgbaI16
    ) {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::unsupported_format(
                "J2K Metal exact color destination supports native RGB/RGBA integers only",
            ),
        ));
    }
    if !matches!(layout, BatchLayout::Nchw | BatchLayout::Nhwc) {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::unsupported_format(
                "J2K Metal exact RGB destination received an unknown batch layout",
            ),
        ));
    }
    if !color_bit_depths_supported(first, fmt) {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::unsupported_bit_depth(
                "J2K Metal exact RGB destination sample width does not match component precision",
            ),
        ));
    }
    let expected_components = fmt.channels();
    let expects_alpha = expected_components == 4;
    if plans.iter().any(|plan| {
        plan.dimensions != first.dimensions
            || plan.bit_depths != first.bit_depths
            || plan.alpha_bit_depth != first.alpha_bit_depth
            || plan.signed != first.signed
            || plan.component_plans.len() != expected_components
            || plan.alpha_bit_depth.is_some() != expects_alpha
            || plan.color_sampling != first.color_sampling
            // MCT combines components sample by sample, so it needs one grid.
            || (plan.mct && plan.has_sampled_components())
            || plan
                .component_plans
                .iter()
                .enumerate()
                .any(|(index, component)| component.dimensions != plan.component_dimensions(index))
    }) {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::contract_violation(
                "J2K Metal exact color destination requires homogeneous matching component plans",
            ),
        ));
    }
    if plans
        .iter()
        .any(|plan| !prepared_direct_color_plan_supports_runtime(plan, fmt))
    {
        return Err(Error::capability_rejected(j2k_core::CapabilityRejection::unsupported_operation("J2K Metal exact color destination contains a code-block plan unsupported by the Metal runtime")));
    }
    destination
        .validate_device(&runtime.device)
        .and_then(|()| destination.validate_batch(first.dimensions, fmt, plans.len()))
        // The interleaved store adds row and image strides into a 32-bit
        // sample index; the planar one is dense and checked with its planes.
        .and_then(|()| destination.layout().validate_u32_sample_indices())
        .map_err(|source| {
            crate::error::metal_kernel_support_error(
                "J2K Metal exact RGB group destination validation failed",
                source,
            )
        })?;

    // Interleaved stores index rows and images by the layout's strides;
    // planar stores derive plane geometry from the image dimensions alone.
    if layout == BatchLayout::Nhwc {
        return Ok(());
    }
    let destination_layout = destination.layout();
    let tight_row_bytes = usize::try_from(first.dimensions.0)
        .ok()
        .and_then(|width| width.checked_mul(fmt.bytes_per_pixel()))
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K Metal exact RGB row byte count overflow".to_string(),
        })?;
    let tight_image_bytes = tight_row_bytes
        .checked_mul(first.dimensions.1 as usize)
        .ok_or_else(|| Error::MetalKernel {
            message: "J2K Metal exact RGB image byte count overflow".to_string(),
        })?;
    if destination_layout.pitch_bytes() != tight_row_bytes
        || destination_layout.image_stride_bytes() != tight_image_bytes
    {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::geometry_mismatch(
                "J2K Metal exact planar RGB destination must be one dense contiguous group",
            ),
        ));
    }
    Ok(())
}

fn color_bit_depths_supported(plan: &PreparedDirectColorPlan, fmt: PixelFormat) -> bool {
    let bit_depths = plan.bit_depths.iter().copied().chain(plan.alpha_bit_depth);
    match fmt {
        PixelFormat::Rgb8 | PixelFormat::Rgba8 => {
            !plan.signed && bit_depths.clone().all(|depth| (1..=8).contains(&depth))
        }
        PixelFormat::Rgb16 | PixelFormat::Rgba16 => {
            !plan.signed && bit_depths.clone().all(|depth| (9..=16).contains(&depth))
        }
        PixelFormat::RgbI16 | PixelFormat::RgbaI16 => {
            plan.signed && bit_depths.clone().all(|depth| (1..=16).contains(&depth))
        }
        _ => false,
    }
}
