// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sampling-shape validation for extended and progressive precision paths.

use super::super::{
    Info, JpegError, LosslessColorSampling, PreparedDecodePlan, PreparedProgressivePlan, SofKind,
};
use crate::info::SamplingFactors;

/// Three-component layouts the full-size direct writers handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Extended12ColorSampling {
    S444,
    S422,
    S420,
}

/// How a 12-bit three- or four-component layout is rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Extended12Layout {
    /// 4:4:4, 4:2:2 or 4:2:0: the direct writers handle full-size decodes.
    Direct(Extended12ColorSampling),
    /// Any other layout whose factors divide the maximum factors, such as
    /// 4:4:0, 4:1:1, 4:1:0 or 1x4. Only the component-plane pipeline renders
    /// it, at every scale.
    Planes,
}

/// How lossless color reconstructs to pixels: 4:4:4, or any other layout
/// whose factors divide the maximum factors (replicated on output, as
/// libjpeg-turbo's lossless upsampler does). Any precision and size.
pub(in crate::decoder) fn lossless_color_sampling(info: &Info) -> Option<LosslessColorSampling> {
    if info.sampling.len() != 3 || !info.sampling.has_integral_ratios() {
        return None;
    }
    if info
        .sampling
        .components()
        .iter()
        .all(|&factors| factors == (1, 1))
    {
        Some(LosslessColorSampling::S444)
    } else {
        Some(LosslessColorSampling::Sampled)
    }
}

pub(super) fn validate_extended12_color444_plan(
    plan: &PreparedDecodePlan,
    sof: SofKind,
) -> Result<(), JpegError> {
    if extended12_color_sampling(plan, sof)? != Extended12ColorSampling::S444 {
        return Err(JpegError::NotImplemented { sof });
    }
    Ok(())
}

pub(super) fn validate_extended12_four_component444_plan(
    plan: &PreparedDecodePlan,
    sof: SofKind,
) -> Result<(), JpegError> {
    if extended12_four_component_sampling(plan, sof)? != Extended12ColorSampling::S444 {
        return Err(JpegError::NotImplemented { sof });
    }
    Ok(())
}

pub(super) fn extended12_color_sampling(
    plan: &PreparedDecodePlan,
    sof: SofKind,
) -> Result<Extended12ColorSampling, JpegError> {
    let components = sequential_sampling::<3>(plan, sof)?;
    color_sampling_from_components(plan.sampling.max_h, plan.sampling.max_v, components, sof)
}

pub(super) fn extended12_color_layout(
    plan: &PreparedDecodePlan,
    sof: SofKind,
) -> Result<Extended12Layout, JpegError> {
    let components = sequential_sampling::<3>(plan, sof)?;
    color_layout_from_components(plan.sampling, components, sof)
}

pub(super) fn extended12_four_component_layout(
    plan: &PreparedDecodePlan,
    sof: SofKind,
) -> Result<Extended12Layout, JpegError> {
    let components = sequential_sampling::<4>(plan, sof)?;
    color_layout_from_components(plan.sampling, components, sof)
}

pub(super) fn extended12_four_component_sampling(
    plan: &PreparedDecodePlan,
    sof: SofKind,
) -> Result<Extended12ColorSampling, JpegError> {
    let components = sequential_sampling::<4>(plan, sof)?;
    color_sampling_from_components(plan.sampling.max_h, plan.sampling.max_v, components, sof)
}

fn sequential_sampling<const N: usize>(
    plan: &PreparedDecodePlan,
    sof: SofKind,
) -> Result<[(u8, u8); N], JpegError> {
    ordered_sampling(
        plan.components
            .iter()
            .map(|component| (component.output_index, component.h, component.v)),
        sof,
    )
}

pub(super) fn progressive_color_sampling(
    plan: &PreparedProgressivePlan,
    sof: SofKind,
) -> Result<Extended12ColorSampling, JpegError> {
    let components = progressive_sampling::<3>(plan, sof)?;
    color_sampling_from_components(plan.sampling.max_h, plan.sampling.max_v, components, sof)
}

pub(super) fn progressive_color_layout(
    plan: &PreparedProgressivePlan,
    sof: SofKind,
) -> Result<Extended12Layout, JpegError> {
    let components = progressive_sampling::<3>(plan, sof)?;
    color_layout_from_components(plan.sampling, components, sof)
}

pub(super) fn progressive_four_component_layout(
    plan: &PreparedProgressivePlan,
    sof: SofKind,
) -> Result<Extended12Layout, JpegError> {
    let components = progressive_sampling::<4>(plan, sof)?;
    color_layout_from_components(plan.sampling, components, sof)
}

pub(super) fn progressive_four_component_sampling(
    plan: &PreparedProgressivePlan,
    sof: SofKind,
) -> Result<Extended12ColorSampling, JpegError> {
    let components = progressive_sampling::<4>(plan, sof)?;
    color_sampling_from_components(plan.sampling.max_h, plan.sampling.max_v, components, sof)
}

fn progressive_sampling<const N: usize>(
    plan: &PreparedProgressivePlan,
    sof: SofKind,
) -> Result<[(u8, u8); N], JpegError> {
    ordered_sampling(
        plan.components
            .iter()
            .map(|component| (component.output_index, component.h, component.v)),
        sof,
    )
}

fn ordered_sampling<const N: usize>(
    factors: impl Iterator<Item = (usize, u8, u8)>,
    sof: SofKind,
) -> Result<[(u8, u8); N], JpegError> {
    let mut components = [(0, 0); N];
    let mut seen = [false; N];
    for (index, h, v) in factors {
        if index >= N || seen[index] {
            return Err(JpegError::NotImplemented { sof });
        }
        seen[index] = true;
        components[index] = (h, v);
    }
    if seen.contains(&false) {
        return Err(JpegError::NotImplemented { sof });
    }
    Ok(components)
}

fn color_sampling_from_components<const N: usize>(
    max_h: u8,
    max_v: u8,
    components: [(u8, u8); N],
    sof: SofKind,
) -> Result<Extended12ColorSampling, JpegError> {
    let Some((first, rest)) = components.split_first() else {
        return Err(JpegError::NotImplemented { sof });
    };
    if *first != (max_h, max_v) || rest.iter().any(|&sampling| sampling != (1, 1)) {
        return Err(JpegError::NotImplemented { sof });
    }
    match *first {
        (1, 1) => Ok(Extended12ColorSampling::S444),
        (2, 1) => Ok(Extended12ColorSampling::S422),
        (2, 2) => Ok(Extended12ColorSampling::S420),
        _ => Err(JpegError::NotImplemented { sof }),
    }
}

fn color_layout_from_components<const N: usize>(
    sampling: SamplingFactors,
    components: [(u8, u8); N],
    sof: SofKind,
) -> Result<Extended12Layout, JpegError> {
    if let Ok(direct) =
        color_sampling_from_components(sampling.max_h, sampling.max_v, components, sof)
    {
        Ok(Extended12Layout::Direct(direct))
    } else if sampling.has_integral_ratios() {
        Ok(Extended12Layout::Planes)
    } else {
        Err(JpegError::NotImplemented { sof })
    }
}

pub(super) fn progressive_color_component_indices(
    plan: &PreparedProgressivePlan,
) -> Result<[usize; 3], JpegError> {
    let mut indices = [usize::MAX; 3];
    for (component_index, component) in plan.components.iter().enumerate() {
        if component.output_index < 3 {
            if indices[component.output_index] != usize::MAX {
                return Err(JpegError::NotImplemented {
                    sof: SofKind::Progressive12,
                });
            }
            indices[component.output_index] = component_index;
        }
    }
    if indices.contains(&usize::MAX) {
        return Err(JpegError::NotImplemented {
            sof: SofKind::Progressive12,
        });
    }
    Ok(indices)
}
