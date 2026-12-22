// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::j2k_decode::store::batch_plan::{
    validate_external_destination, ExternalDestinationRules, NativeSampleStorage, StoreBatchPlan,
};

use super::RGBA_CHANNELS;
use crate::{
    allocation::HostPhaseBudget,
    context::CudaContext,
    error::CudaError,
    j2k_decode::{
        store::{
            destination_groups::DenseDestinationRegion,
            validation::{
                validate_native_color_target, validate_store_buffer_context,
                NativeColorTargetMessages, NativeColorTargetValidation,
            },
        },
        types::{CudaJ2kStoreRgbaNativeJob, CudaJ2kStoreRgbaNativeTarget},
    },
    memory::CudaExternalDeviceBufferViewMut,
};

pub(super) fn validate_targets(
    context: &CudaContext,
    targets: &[CudaJ2kStoreRgbaNativeTarget<'_>],
    storage: NativeSampleStorage,
) -> Result<StoreBatchPlan, CudaError> {
    validate_store_buffer_context(
        context,
        targets
            .iter()
            .flat_map(|target| [target.plane0, target.plane1, target.plane2, target.plane3]),
    )?;
    StoreBatchPlan::build(
        targets,
        RGBA_CHANNELS,
        storage.bytes_per_sample(),
        HostPhaseBudget::new("CUDA exact-native RGBA store batch plan"),
        Some("exact-native RGBA tile stores must cover each dense destination exactly"),
        |target, previous| {
            let pixels = validate_target(target, storage)?;
            if let Some(previous) =
                previous.filter(|previous| previous.output_index == target.output_index)
            {
                validate_tile_compatibility(&previous.job, &target.job)?;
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

fn validate_target(
    target: &CudaJ2kStoreRgbaNativeTarget<'_>,
    storage: NativeSampleStorage,
) -> Result<usize, CudaError> {
    let job = target.job;
    validate_native_color_target(&NativeColorTargetValidation {
        layout: job.layout,
        transform: job.transform,
        reserved: job.reserved,
        bit_depths: [
            job.bit_depth0,
            job.bit_depth1,
            job.bit_depth2,
            job.bit_depth3,
        ],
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
            (
                target.plane3,
                job.input_width3,
                job.source_x3,
                job.source_y3,
            ),
        ],
        max_precision: storage.max_precision(),
        messages: NativeColorTargetMessages {
            family: "RGBA",
            layout: "exact-native RGBA layout must be NHWC or NCHW",
            transform: "exact-native RGBA transform or reserved field is invalid",
            reserved: None,
        },
    })
}

fn validate_tile_compatibility(
    previous: &CudaJ2kStoreRgbaNativeJob,
    current: &CudaJ2kStoreRgbaNativeJob,
) -> Result<(), CudaError> {
    if previous.output_width != current.output_width
        || previous.output_height != current.output_height
        || previous.bit_depth0 != current.bit_depth0
        || previous.bit_depth1 != current.bit_depth1
        || previous.bit_depth2 != current.bit_depth2
        || previous.bit_depth3 != current.bit_depth3
        || previous.layout != current.layout
        || previous.transform != current.transform
    {
        return Err(CudaError::InvalidArgument {
            message: "tile stores for one exact-native RGBA output have incompatible metadata"
                .to_string(),
        });
    }
    Ok(())
}

pub(super) fn validate_external(
    context: &CudaContext,
    destination: &CudaExternalDeviceBufferViewMut<'_>,
    plan: &StoreBatchPlan,
    storage: NativeSampleStorage,
) -> Result<u64, CudaError> {
    validate_external_destination(
        context,
        destination,
        plan,
        ExternalDestinationRules {
            alignment: storage.bytes_per_sample(),
            context_error: "external exact-native RGBA destination has a different CUDA context",
            alignment_error: "external exact-native RGBA destination is misaligned",
            incomplete_coverage_error: None,
        },
    )
}
