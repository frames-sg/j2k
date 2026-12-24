// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::metal_types::prelude::*;

use super::{
    allocate_direct_execution_metadata, direct_ht_job_count, new_command_buffer,
    new_compute_command_encoder, Arc, Error, MetalRuntime, PixelFormat,
    PreparedDirectGrayscalePlan,
};
use j2k_metal_support::MetalImageDestination;

mod group_encode;
mod scrub;
mod submission;

use self::group_encode::GrayscaleGroupEncoder;
pub(super) use self::scrub::FailedDecodeScrub;
pub(super) use self::submission::commit_direct_destination;
pub(crate) use self::submission::{DirectDestinationConsumerOrdering, SubmittedDirectDestination};

/// A submission for destination work that already completed on `runtime`'s
/// queue, reporting `dispatch_report`: an empty command buffer committed
/// with `consumer_ordering`, so consumers wait on it as on any other.
pub(crate) fn submit_completed_direct_destination(
    runtime: Arc<MetalRuntime>,
    destination: &MetalImageDestination,
    dispatch_report: crate::MetalDecodeDispatchReport,
    consumer_ordering: DirectDestinationConsumerOrdering,
) -> Result<SubmittedDirectDestination, Error> {
    let scrub = FailedDecodeScrub::new(destination)?;
    let mut metadata = allocate_direct_execution_metadata(
        0,
        0,
        crate::batch_allocation::BatchMetadataBudget::new(
            "J2K Metal completed destination submission",
        ),
    )?;
    metadata.dispatch_report = dispatch_report;
    let command_buffer = new_command_buffer(&runtime.queue)?;
    commit_direct_destination(runtime, command_buffer, metadata, consumer_ordering, scrub)
}

/// `result`, with the pixels of `destination` zeroed when it is an error, for
/// a decode that writes the destination in several parts. All work committed
/// against the destination must have completed.
pub(crate) fn fail_destination_closed<T>(
    runtime: &MetalRuntime,
    destination: &MetalImageDestination,
    result: Result<T, Error>,
) -> Result<T, Error> {
    if result.is_ok() {
        return result;
    }
    FailedDecodeScrub::new(destination)?.fail_closed(runtime, result)
}

/// Zeroes the pixels of `destination`, against which all committed work has
/// completed.
pub(crate) fn clear_destination(
    runtime: &MetalRuntime,
    destination: &MetalImageDestination,
) -> Result<(), Error> {
    FailedDecodeScrub::new(destination)?.zero(runtime)
}

pub(crate) fn submit_prepared_direct_grayscale_plan_batch_into_group(
    runtime: Arc<MetalRuntime>,
    plans: &[Arc<PreparedDirectGrayscalePlan>],
    fmt: PixelFormat,
    destination: &MetalImageDestination,
    source_indices: Option<&[usize]>,
    consumer_ordering: DirectDestinationConsumerOrdering,
) -> Result<SubmittedDirectDestination, Error> {
    let Some(first) = plans.first() else {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::contract_violation(
                "J2K Metal external group destination requires at least one image",
            ),
        ));
    };
    destination
        .validate_device(&runtime.device)
        .and_then(|()| destination.validate_batch(first.dimensions, fmt, plans.len()))
        .and_then(|()| destination.layout().validate_u32_sample_indices())
        .map_err(|source| {
            crate::error::metal_kernel_support_error(
                "J2K Metal direct grayscale group destination validation failed",
                source,
            )
        })?;
    if plans.iter().any(|plan| plan.dimensions != first.dimensions) {
        return Err(Error::capability_rejected(
            j2k_core::CapabilityRejection::geometry_mismatch(
                "J2K Metal external group destination requires homogeneous image dimensions",
            ),
        ));
    }
    if source_indices.is_some_and(|indices| indices.len() != plans.len()) {
        return Err(Error::MetalStateInvariant {
            state: "J2K submitted grayscale source attribution",
            reason: "source index count does not match prepared plan count",
        });
    }

    let step_count = crate::batch_allocation::checked_count_sum(
        plans.iter().map(|plan| plan.steps.len()),
        "J2K Metal submitted direct grayscale destination batch step metadata",
    )?;
    let mut metadata = allocate_direct_execution_metadata(
        step_count,
        direct_ht_job_count(
            plans.iter().map(Arc::as_ref),
            "J2K Metal submitted grayscale destination HT jobs",
        )?,
        crate::batch_allocation::BatchMetadataBudget::new(
            "J2K Metal submitted direct grayscale destination batch execution resources",
        ),
    )?;
    let scrub = FailedDecodeScrub::new(destination)?;
    let command_buffer = new_command_buffer(&runtime.queue)?;
    let compute_encoder = new_compute_command_encoder(&command_buffer)?;
    let result = GrayscaleGroupEncoder {
        runtime: &runtime,
        command_buffer: &command_buffer,
        compute_encoder: &compute_encoder,
        plans,
        fmt,
        destination,
        source_indices,
        metadata: &mut metadata,
    }
    .encode();
    let statuses = &metadata.status_checks;
    let result = result.and_then(|()| {
        scrub.encode_for_consumers(&runtime, &compute_encoder, &consumer_ordering, statuses)
    });
    compute_encoder.endEncoding();
    result?;
    metadata.record_tier1_dispatches();
    commit_direct_destination(runtime, command_buffer, metadata, consumer_ordering, scrub)
}
