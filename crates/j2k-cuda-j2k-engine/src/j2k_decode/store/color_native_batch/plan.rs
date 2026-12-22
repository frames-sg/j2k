// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::j2k_decode::store::batch_plan::{
    validate_external_destination as validate_external_plan, ExternalDestinationRules,
    NativeSampleStorage, StoreBatchPlan,
};

use crate::{
    allocation::HostPhaseBudget, context::CudaContext, error::CudaError,
    j2k_decode::types::CudaJ2kStoreRgbNativeTarget, memory::CudaExternalDeviceBufferViewMut,
};

use super::super::{
    destination_groups::DenseDestinationRegion,
    validation::{
        validate_native_color_target, validate_rgb_tile_compatibility,
        validate_store_buffer_context, NativeColorTargetMessages, NativeColorTargetValidation,
    },
};

const RGB_CHANNELS: usize = 3;

pub(super) fn validate_native_rgb_targets(
    context: &CudaContext,
    targets: &[CudaJ2kStoreRgbNativeTarget<'_>],
    storage: NativeSampleStorage,
) -> Result<StoreBatchPlan, CudaError> {
    validate_store_buffer_context(
        context,
        targets
            .iter()
            .flat_map(|target| [target.plane0, target.plane1, target.plane2]),
    )?;
    StoreBatchPlan::build(
        targets,
        RGB_CHANNELS,
        storage.bytes_per_sample(),
        HostPhaseBudget::new("CUDA exact-native RGB store batch plan"),
        Some("exact-native RGB tile stores must cover each dense destination exactly"),
        |target, previous| {
            let pixels = validate_native_rgb_target(target, storage)?;
            if let Some(previous) =
                previous.filter(|previous| previous.output_index == target.output_index)
            {
                validate_rgb_tile_compatibility(&previous.job, &target.job)?;
            }
            let job = target.job;
            Ok((
                DenseDestinationRegion {
                    output_index: target.output_index,
                    output_width: job.output_width,
                    output_height: job.output_height,
                    output_x: job.output_x,
                    output_y: job.output_y,
                    copy_width: job.copy_width,
                    copy_height: job.copy_height,
                },
                pixels,
            ))
        },
    )
}

fn validate_native_rgb_target(
    target: &CudaJ2kStoreRgbNativeTarget<'_>,
    storage: NativeSampleStorage,
) -> Result<usize, CudaError> {
    let job = target.job;
    validate_native_color_target(&NativeColorTargetValidation {
        layout: job.layout,
        transform: job.transform,
        reserved: job.reserved,
        bit_depths: [job.bit_depth0, job.bit_depth1, job.bit_depth2],
        copy_width: job.copy_width,
        copy_height: job.copy_height,
        planes: [
            (
                target.plane0,
                job.input_width0,
                job.source_x0,
                job.source_y0,
            ),
            (
                target.plane1,
                job.input_width1,
                job.source_x1,
                job.source_y1,
            ),
            (
                target.plane2,
                job.input_width2,
                job.source_x2,
                job.source_y2,
            ),
        ],
        max_precision: storage.max_precision(),
        messages: NativeColorTargetMessages {
            family: "RGB",
            layout: "exact-native RGB layout must be NHWC or NCHW",
            transform: "exact-native RGB transform selector is invalid",
            reserved: Some("exact-native RGB reserved field must be zero"),
        },
    })
}

pub(super) fn validate_external_destination(
    context: &CudaContext,
    destination: &CudaExternalDeviceBufferViewMut<'_>,
    plan: &StoreBatchPlan,
    storage: NativeSampleStorage,
) -> Result<u64, CudaError> {
    let alignment = storage.bytes_per_sample();
    let alignment_error = if alignment == 1 {
        "external exact-native RGB destination is not 1-byte aligned"
    } else {
        "external exact-native RGB destination is not 2-byte aligned"
    };
    validate_external_plan(
        context,
        destination,
        plan,
        ExternalDestinationRules {
            alignment,
            context_error:
                "external exact-native RGB destination belongs to a different CUDA context",
            alignment_error,
            incomplete_coverage_error: None,
        },
    )
}
