// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::j2k_decode::store::batch_plan::{
    validate_external_destination, ExternalDestinationRules, StoreBatchPlan,
};

use super::super::{
    destination_groups::DenseDestinationRegion,
    validation::{validate_store_buffer_context, validate_store_plane},
};
use crate::{
    allocation::HostPhaseBudget,
    context::CudaContext,
    error::CudaError,
    j2k_decode::types::{CudaJ2kStoreGray16Job, CudaJ2kStoreGray8Job},
    memory::{checked_image_words, CudaExternalDeviceBufferViewMut},
};

pub(super) fn validate_gray_targets<'a, T>(
    context: &CudaContext,
    targets: &'a [T],
    bytes_per_sample: usize,
    input: impl Fn(&'a T) -> &'a crate::memory::CudaDeviceBuffer,
    output_index: impl Fn(&T) -> usize,
    geometry: impl Fn(&T) -> (u32, u32, u32, u32, u32, u32, u32, u32, u32),
    live_host_bytes: usize,
) -> Result<StoreBatchPlan, CudaError> {
    validate_store_buffer_context(context, targets.iter().map(&input))?;
    let budget =
        HostPhaseBudget::with_live_bytes("CUDA J2K grayscale store batch plan", live_host_bytes)?;
    StoreBatchPlan::build(targets, 1, bytes_per_sample, budget, None, |target, _| {
        let (
            input_width,
            source_x,
            source_y,
            copy_width,
            copy_height,
            output_width,
            output_height,
            output_x,
            output_y,
        ) = geometry(target);
        let pixels = checked_image_words(copy_width, copy_height, 1)?;
        if pixels != 0 {
            validate_store_plane(
                input(target),
                input_width,
                source_x,
                source_y,
                copy_width,
                copy_height,
            )?;
        }
        Ok((
            DenseDestinationRegion {
                output_index: output_index(target),
                output_width,
                output_height,
                output_x,
                output_y,
                copy_width,
                copy_height,
            },
            pixels,
        ))
    })
}

pub(super) trait GrayStoreGeometry: Copy {
    fn geometry(self) -> (u32, u32, u32, u32, u32, u32, u32, u32, u32);
}

macro_rules! impl_gray_store_geometry {
    ($($job:ty),+ $(,)?) => {$(
        impl GrayStoreGeometry for $job {
            fn geometry(self) -> (u32, u32, u32, u32, u32, u32, u32, u32, u32) {
                (
                    self.input_width, self.source_x, self.source_y,
                    self.copy_width, self.copy_height, self.output_width,
                    self.output_height, self.output_x, self.output_y,
                )
            }
        }
    )+};
}

impl_gray_store_geometry!(CudaJ2kStoreGray8Job, CudaJ2kStoreGray16Job);

pub(super) fn external_destination_base(
    context: &CudaContext,
    destination: &CudaExternalDeviceBufferViewMut<'_>,
    plan: &StoreBatchPlan,
    alignment: usize,
) -> Result<u64, CudaError> {
    validate_external_destination(
        context,
        destination,
        plan,
        ExternalDestinationRules {
            alignment,
            context_error: "external grayscale destination belongs to a different CUDA context",
            alignment_error: if alignment == 1 {
                "external grayscale destination is not 1-byte aligned"
            } else {
                "external grayscale destination is not 2-byte aligned"
            },
            incomplete_coverage_error: Some(
                "external grayscale batch destination requires full output coverage",
            ),
        },
    )
}
