// SPDX-License-Identifier: MIT OR Apache-2.0

//! One host plan per decoder. Device buffers and timing samples belong to the call.

use super::{
    CudaHtj2kColorDecodePlans, CudaHtj2kDecodePlan, CudaHtj2kProfileReport, Downscale, Error,
    J2kDecoder, PixelFormat, Rect, CUDA_HTJ2K_OUTPUT_FORMAT_UNSUPPORTED,
};
use crate::allocation::HostPhaseBudget;

// Reuse ordinary frames without pinning a large, flattened slide in each decoder.
const MAX_HOST_BYTES: usize = 16 * 1024 * 1024;

pub(super) enum FlatPlan {
    Gray(CudaHtj2kDecodePlan, CudaHtj2kProfileReport),
    Color(CudaHtj2kColorDecodePlans),
}

pub(super) struct CachedPlan {
    fmt: PixelFormat,
    scale: Downscale,
    // The crop is already in the reduced output grid.
    region: Option<Rect>,
    pub(super) plan: FlatPlan,
}

impl CachedPlan {
    pub(super) fn take_or_build(
        decoder: &mut J2kDecoder<'_>,
        fmt: PixelFormat,
        scale: Downscale,
        region: Option<Rect>,
    ) -> Result<Box<Self>, Error> {
        // Drop a mismatch before allocating a replacement.
        if let Some(plan) = decoder.cached_plan.take() {
            if (plan.fmt, plan.scale, plan.region) == (fmt, scale, region) {
                return Ok(plan);
            }
        }
        let plan = match fmt {
            PixelFormat::Gray8 | PixelFormat::Gray16 => {
                let (plan, report) = match (scale, region) {
                    (Downscale::None, None) => {
                        decoder.build_cuda_htj2k_grayscale_plan_with_profile(fmt)?
                    }
                    (Downscale::None, Some(r)) => {
                        decoder.build_cuda_htj2k_grayscale_region_plan_with_profile(fmt, r)?
                    }
                    (_, None) => {
                        decoder.build_cuda_htj2k_grayscale_scaled_plan_with_profile(fmt, scale)?
                    }
                    (_, Some(r)) => decoder
                        .build_cuda_htj2k_grayscale_region_scaled_plan_with_profile(
                            fmt, r, scale,
                        )?,
                };
                FlatPlan::Gray(plan, report)
            }
            PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Rgb16 | PixelFormat::Rgba16 => {
                FlatPlan::Color(match (scale, region) {
                    (Downscale::None, None) => {
                        decoder.build_cuda_htj2k_color_plans_with_profile(fmt)?
                    }
                    (Downscale::None, Some(r)) => {
                        decoder.build_cuda_htj2k_color_region_plans_with_profile(fmt, r)?
                    }
                    (_, None) => {
                        decoder.build_cuda_htj2k_color_scaled_plans_with_profile(fmt, scale)?
                    }
                    (_, Some(r)) => decoder
                        .build_cuda_htj2k_color_region_scaled_plans_with_profile(fmt, r, scale)?,
                })
            }
            _ => {
                return Err(Error::capability_rejected(
                    j2k_core::CapabilityRejection::unsupported_format(
                        CUDA_HTJ2K_OUTPUT_FORMAT_UNSUPPORTED,
                    ),
                ))
            }
        };
        Ok(Box::new(Self {
            fmt,
            scale,
            region,
            plan,
        }))
    }

    pub(super) fn retain_after_success(
        mut self: Box<Self>,
        decoder: &mut J2kDecoder<'_>,
        report: &CudaHtj2kProfileReport,
    ) {
        let mut budget = HostPhaseBudget::with_cap("CUDA decoder plan cache", MAX_HOST_BYTES);
        if budget.account_bytes(core::mem::size_of::<Self>()).is_err() {
            return;
        }
        let stored = match &mut self.plan {
            FlatPlan::Gray(plan, stored) => {
                if plan.account_host_owners(&mut budget).is_err() {
                    return;
                }
                stored
            }
            FlatPlan::Color(color) => {
                if color.account_host_owners(&mut budget).is_err() {
                    return;
                }
                &mut color.report
            }
        };
        // Reuse only facts about the compressed input. Even a warm plan still
        // uploads its payload and reconstructs a new surface on each call.
        *stored = report.for_reuse(report.payload_bytes);
        decoder.cached_plan = Some(self);
    }
}

impl CudaHtj2kProfileReport {
    /// Each output still decodes all its blocks. Only charge bytes this
    /// request uploads, and never charge a prior call's time.
    pub(super) fn for_reuse(&self, payload_bytes: usize) -> Self {
        Self {
            block_count: self.block_count,
            classic_block_count: self.classic_block_count,
            ht_block_count: self.ht_block_count,
            payload_bytes,
            residency: self.residency,
            ..Default::default()
        }
    }
}
