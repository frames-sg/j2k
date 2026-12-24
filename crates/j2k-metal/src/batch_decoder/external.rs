// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct decode into caller-owned Metal group storage.

use objc2::Message as _;

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;

use super::budget::BudgetedTarget;
use super::resident::{GroupPlans, ResidentGroupView};
use super::{
    validate_group_contract, BatchColor, Error, MetalBatchDecoder, MetalBatchGroupCompletion,
    MetalBatchGroupError, MetalImageDestination, PreparedBatchGroup, SubmittedMetalGroupDecodeInto,
};

pub(super) fn validate_consumer_registry_ids(
    producer_registry_id: u64,
    consumer_registry_id: u64,
) -> Result<(), Error> {
    if producer_registry_id == consumer_registry_id {
        return Ok(());
    }
    Err(crate::error::metal_kernel_support_error(
        "J2K Metal consumer queue belongs to a different device",
        j2k_metal_support::MetalSupportError::MetalImageDeviceMismatch {
            image_registry_id: producer_registry_id,
            requested_registry_id: consumer_registry_id,
        },
    ))
}

impl MetalBatchDecoder {
    /// Decode one prepared homogeneous Gray, RGB, or RGBA group with native U8, U16, or I16 samples
    /// directly into one caller-owned Metal allocation.
    ///
    /// The group allocation is bound once at its validated base. Per-image
    /// offsets are applied by the final-store kernel, so tightly packed Gray8
    /// images do not need independently aligned byte offsets.
    ///
    /// A group succeeds or fails as a whole. An error returned before the
    /// group's GPU work is committed leaves the destination untouched; one
    /// returned after it, such as a code block an entropy-decoding kernel
    /// rejects, leaves the pixel bytes of every image in the group zero,
    /// including images that decoded. A group larger than the device budget
    /// is decoded in parts, and any part that fails zeroes the whole group.
    /// A destination whose layout places
    /// samples beyond the 32-bit indices of the store kernels is rejected
    /// before any work is encoded.
    #[cfg(target_os = "macos")]
    pub fn decode_prepared_group_into(
        &mut self,
        group: &PreparedBatchGroup,
        destination: &MetalImageDestination,
    ) -> Result<(), Error> {
        let fmt = validate_group_contract(group.info())?;
        destination
            .validate_device(self.backend_session().device())
            .and_then(|()| {
                destination.validate_batch(group.info().dimensions, fmt, group.images().len())
            })
            .and_then(|()| destination.layout().validate_u32_sample_indices())
            .map_err(|source| {
                crate::error::metal_kernel_support_error(
                    "J2K Metal prepared group destination validation failed",
                    source,
                )
            })?;
        if !matches!(
            group.info().color,
            BatchColor::Gray | BatchColor::Rgb | BatchColor::Rgba
        ) {
            return Err(Error::capability_rejected(
                j2k_core::CapabilityRejection::unsupported_format(
                    "J2K Metal exact external final-store received an unknown color contract",
                ),
            ));
        }
        let automatic_cpu_workers = super::automatic_cpu_tier1_workers(group.options());
        let runtime = self.backend_session().runtime()?;
        match self.prepared_group_plans(group.into(), fmt, false)? {
            GroupPlans::Gray(plans) => {
                crate::engine::submit_prepared_direct_grayscale_plan_batch_into_group(
                    runtime,
                    &plans,
                    fmt,
                    destination,
                    Some(group.source_indices()),
                    crate::engine::DirectDestinationConsumerOrdering::HostCompletionOnly,
                )?
                .wait()?;
            }
            GroupPlans::Color(plans) => {
                crate::engine::submit_prepared_direct_color_plan_batch_into_group(
                    runtime,
                    &plans,
                    fmt,
                    group.info().layout,
                    destination,
                    Some(group.source_indices()),
                    crate::engine::DirectDestinationConsumerOrdering::HostCompletionOnly,
                    automatic_cpu_workers,
                )?
                .wait()?;
            }
            GroupPlans::Budgeted(plans) => {
                self.decode_budgeted_group(
                    group.into(),
                    &plans,
                    BudgetedTarget {
                        fmt,
                        destination,
                        consumer_ordering:
                            crate::engine::DirectDestinationConsumerOrdering::HostCompletionOnly,
                        automatic_cpu_workers,
                    },
                )?
                .wait()?;
            }
        }
        self.record_submission();
        Ok(())
    }

    /// Submit one prepared homogeneous Gray, RGB, or RGBA group directly
    /// into one caller-owned Metal allocation without waiting on the CPU.
    ///
    /// The returned guard retains exclusive destination access, the committed
    /// command buffer, status buffers, and scratch resources. Call
    /// [`SubmittedMetalGroupDecodeInto::wait`] to surface execution failures.
    /// Dropping the guard also retires the work safely.
    ///
    /// A submission that fails leaves the pixel bytes of every image in the
    /// group zero, whether the guard is waited on or dropped; see
    /// [`SubmittedMetalGroupDecodeInto`].
    #[cfg(target_os = "macos")]
    pub fn submit_prepared_group_into(
        &mut self,
        group: &PreparedBatchGroup,
        destination: MetalImageDestination,
    ) -> Result<SubmittedMetalGroupDecodeInto, Error> {
        self.submit_prepared_group_into_with_ordering(
            group.into(),
            destination,
            crate::engine::DirectDestinationConsumerOrdering::Deferred,
            super::automatic_cpu_tier1_workers(group.options()),
        )
    }

    /// Submit one group of exact operations, prepared by
    /// [`j2k::prepare_device_operations`], directly into one caller-owned Metal
    /// allocation without waiting on the CPU. Behaves as
    /// [`Self::submit_prepared_group_into`].
    #[doc(hidden)]
    #[cfg(target_os = "macos")]
    pub fn submit_operation_group_into(
        &mut self,
        group: &j2k::PreparedDeviceOperationGroup,
        destination: MetalImageDestination,
    ) -> Result<SubmittedMetalGroupDecodeInto, Error> {
        // Operation groups carry no options; resident operation decode uses
        // the session's, as here.
        self.submit_prepared_group_into_with_ordering(
            group.into(),
            destination,
            crate::engine::DirectDestinationConsumerOrdering::Deferred,
            super::automatic_cpu_tier1_workers(self.options),
        )
    }

    /// Submit one prepared group into caller-owned storage while registering
    /// its dependency on a consumer queue known before producer commit.
    ///
    /// The exact producer queue needs no event bridge. A different queue on
    /// the same device receives a GPU-side `MTLEvent` wait before this method
    /// returns. Queues from another device are rejected before codec work is
    /// committed.
    #[cfg(target_os = "macos")]
    pub fn submit_prepared_group_into_for_consumer_queue(
        &mut self,
        group: &PreparedBatchGroup,
        destination: MetalImageDestination,
        consumer_queue: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandQueue>,
    ) -> Result<SubmittedMetalGroupDecodeInto, Error> {
        let producer_registry_id = self.backend_session().device().registryID();
        let consumer_registry_id = consumer_queue.device().registryID();
        validate_consumer_registry_ids(producer_registry_id, consumer_registry_id)?;
        self.submit_prepared_group_into_with_ordering(
            group.into(),
            destination,
            crate::engine::DirectDestinationConsumerOrdering::Known {
                consumer_queue: consumer_queue.retain(),
                timeline: self.backend_session().consumer_event_timeline(),
            },
            super::automatic_cpu_tier1_workers(group.options()),
        )
    }

    /// Submit several prepared groups into caller-owned Metal allocations
    /// without waiting on the CPU.
    ///
    /// Each group behaves as if passed to [`Self::submit_prepared_group_into`],
    /// except that compatible classic RGB groups decode their Tier-1 code
    /// blocks in one shared dispatch before each group's transforms and store.
    /// Submitting groups one call at a time instead runs their Tier-1
    /// dispatches concurrently, which is slower on Apple GPUs.
    ///
    /// Results follow the input order. A failed group releases its
    /// destination and is reported with its source indices without affecting
    /// the others. A session-fatal failure returns `Err` after retiring every
    /// committed group.
    #[cfg(target_os = "macos")]
    pub fn submit_prepared_groups_into<'g>(
        &mut self,
        groups: impl IntoIterator<Item = (&'g PreparedBatchGroup, MetalImageDestination)>,
    ) -> Result<Vec<Result<SubmittedMetalGroupDecodeInto, MetalBatchGroupError>>, Error> {
        self.submit_group_views_into(groups.into_iter().map(|(group, destination)| {
            (
                group.into(),
                destination,
                super::automatic_cpu_tier1_workers(group.options()),
            )
        }))
    }

    /// Submit several exact-operation groups into caller-owned Metal
    /// allocations without waiting on the CPU.
    ///
    /// This is the operation-group counterpart of
    /// [`Self::submit_prepared_groups_into`]. Results follow input group order;
    /// non-fatal failures retain their operation indices.
    #[doc(hidden)]
    #[cfg(target_os = "macos")]
    pub fn submit_operation_groups_into<'g>(
        &mut self,
        groups: impl IntoIterator<Item = (&'g j2k::PreparedDeviceOperationGroup, MetalImageDestination)>,
    ) -> Result<Vec<Result<SubmittedMetalGroupDecodeInto, MetalBatchGroupError>>, Error> {
        let automatic_cpu_workers = super::automatic_cpu_tier1_workers(self.options);
        self.submit_group_views_into(
            groups
                .into_iter()
                .map(|(group, destination)| (group.into(), destination, automatic_cpu_workers)),
        )
    }

    #[cfg(target_os = "macos")]
    fn submit_group_views_into<'g>(
        &mut self,
        groups: impl IntoIterator<
            Item = (
                ResidentGroupView<'g>,
                MetalImageDestination,
                Option<std::num::NonZeroUsize>,
            ),
        >,
    ) -> Result<Vec<Result<SubmittedMetalGroupDecodeInto, MetalBatchGroupError>>, Error> {
        let groups = groups.into_iter();
        let mut budget =
            crate::batch_allocation::BatchMetadataBudget::new("J2K submitted external groups");
        let mut prepared = budget.try_vec(groups.size_hint().0, "J2K prepared external groups")?;
        for (group, destination, automatic_cpu_workers) in groups {
            crate::batch_allocation::try_reserve_for_push(
                &mut prepared,
                "J2K prepared external groups",
            )?;
            prepared.push(
                match group.check_cancelled().and_then(|()| {
                    self.prepare_external_group(group, destination, automatic_cpu_workers)
                }) {
                    Ok(external) => Ok(external),
                    Err(source) if source.session_is_unusable() => return Err(source),
                    Err(source) => Err(MetalBatchGroupError::for_sources(
                        group.source_indices,
                        source,
                    )),
                },
            );
        }

        reject_cancelled_external_groups(&mut prepared, |_| true);

        // Budgeted groups decode first, a run at a time, before any other
        // group's command buffer holds its memory.
        let budgeted = self.decode_budgeted_external_groups(&prepared)?;

        // Budgeted groups may run synchronously for a while. Recheck the
        // still-uncommitted color and grayscale groups before their command
        // buffers are built; completed budgeted work is already committed.
        reject_cancelled_external_groups(&mut prepared, |external| {
            !matches!(&external.plans, GroupPlans::Budgeted(_))
        });

        let runtime = self.backend_session().runtime()?;
        let mut color = budget.try_vec(prepared.len(), "J2K submitted external color groups")?;
        for external in prepared.iter().flatten() {
            if let GroupPlans::Color(plans) = &external.plans {
                color.push(crate::engine::ColorGroupSubmission {
                    plans,
                    fmt: external.fmt,
                    layout: external.group.info.layout,
                    destination: &external.destination,
                    source_indices: Some(external.group.source_indices),
                    consumer_ordering: crate::engine::DirectDestinationConsumerOrdering::Deferred,
                    automatic_cpu_workers: external.automatic_cpu_workers,
                });
            }
        }
        let mut color_results =
            crate::engine::submit_prepared_direct_color_plan_batches_into_groups(&runtime, color)?
                .into_iter();

        let mut results = budget.try_vec(prepared.len(), "J2K submitted external group results")?;
        for (external, budgeted) in prepared.into_iter().zip(budgeted) {
            let external = match external {
                Ok(external) => external,
                Err(error) => {
                    results.push(Err(error));
                    continue;
                }
            };
            let submission = match &external.plans {
                GroupPlans::Budgeted(_) => budgeted.unwrap_or(Err(Error::MetalStateInvariant {
                    state: "J2K submitted external budgeted groups",
                    reason: "a budgeted group was not decoded",
                })),
                GroupPlans::Color(_) => {
                    color_results
                        .next()
                        .unwrap_or(Err(Error::MetalStateInvariant {
                            state: "J2K submitted external color groups",
                            reason: "multi-group submission returned fewer results than groups",
                        }))
                }
                GroupPlans::Gray(plans) => {
                    crate::engine::submit_prepared_direct_grayscale_plan_batch_into_group(
                        runtime.clone(),
                        plans,
                        external.fmt,
                        &external.destination,
                        Some(external.group.source_indices),
                        crate::engine::DirectDestinationConsumerOrdering::Deferred,
                    )
                }
            };
            match submission {
                Ok(submission) => {
                    self.record_submission();
                    results.push(Ok(SubmittedMetalGroupDecodeInto {
                        submission,
                        destination: external.destination,
                        completion: external.completion,
                    }));
                }
                Err(source) if source.session_is_unusable() => return Err(source),
                Err(source) => results.push(Err(MetalBatchGroupError::for_sources(
                    external.group.source_indices,
                    source,
                ))),
            }
        }
        Ok(results)
    }

    /// Decodes the budgeted groups of `prepared`, a run at a time,
    /// returning each one's completed submission at its position. A
    /// session-fatal failure returns `Err`; nothing is left in flight.
    fn decode_budgeted_external_groups(
        &self,
        prepared: &[Result<ExternalGroup<'_>, MetalBatchGroupError>],
    ) -> Result<Vec<Option<Result<crate::engine::SubmittedDirectDestination, Error>>>, Error> {
        let mut budgeted = crate::batch_allocation::try_vec(
            prepared.len(),
            "J2K decoded budgeted external groups",
        )?;
        for external in prepared {
            let Ok(ExternalGroup {
                group,
                fmt,
                plans: GroupPlans::Budgeted(plans),
                destination,
                automatic_cpu_workers,
                ..
            }) = external
            else {
                budgeted.push(None);
                continue;
            };
            let target = BudgetedTarget {
                fmt: *fmt,
                destination,
                consumer_ordering: crate::engine::DirectDestinationConsumerOrdering::Deferred,
                automatic_cpu_workers: *automatic_cpu_workers,
            };
            match self.decode_budgeted_group(*group, plans, target) {
                Err(source) if source.session_is_unusable() => return Err(source),
                result => budgeted.push(Some(result)),
            }
        }
        Ok(budgeted)
    }

    fn submit_prepared_group_into_with_ordering(
        &mut self,
        group: ResidentGroupView<'_>,
        destination: MetalImageDestination,
        consumer_ordering: crate::engine::DirectDestinationConsumerOrdering,
        automatic_cpu_workers: Option<std::num::NonZeroUsize>,
    ) -> Result<SubmittedMetalGroupDecodeInto, Error> {
        group.check_cancelled()?;
        let external = self.prepare_external_group(group, destination, automatic_cpu_workers)?;
        group.check_cancelled()?;
        let runtime = self.backend_session().runtime()?;
        let submission = match &external.plans {
            GroupPlans::Gray(plans) => {
                crate::engine::submit_prepared_direct_grayscale_plan_batch_into_group(
                    runtime,
                    plans,
                    external.fmt,
                    &external.destination,
                    Some(group.source_indices),
                    consumer_ordering,
                )?
            }
            GroupPlans::Color(plans) => {
                crate::engine::submit_prepared_direct_color_plan_batch_into_group(
                    runtime,
                    plans,
                    external.fmt,
                    group.info.layout,
                    &external.destination,
                    Some(group.source_indices),
                    consumer_ordering,
                    external.automatic_cpu_workers,
                )?
            }
            GroupPlans::Budgeted(plans) => self.decode_budgeted_group(
                group,
                plans,
                BudgetedTarget {
                    fmt: external.fmt,
                    destination: &external.destination,
                    consumer_ordering,
                    automatic_cpu_workers: external.automatic_cpu_workers,
                },
            )?,
        };
        self.record_submission();
        Ok(SubmittedMetalGroupDecodeInto {
            submission,
            destination: external.destination,
            completion: external.completion,
        })
    }

    fn prepare_external_group<'g>(
        &mut self,
        group: ResidentGroupView<'g>,
        destination: MetalImageDestination,
        automatic_cpu_workers: Option<std::num::NonZeroUsize>,
    ) -> Result<ExternalGroup<'g>, Error> {
        let fmt = validate_group_contract(group.info)?;
        destination
            .validate_device(self.backend_session().device())
            .and_then(|()| destination.validate_batch(group.info.dimensions, fmt, group.len()))
            .and_then(|()| destination.layout().validate_u32_sample_indices())
            .map_err(|source| {
                crate::error::metal_kernel_support_error(
                    "J2K Metal submitted prepared group destination validation failed",
                    source,
                )
            })?;
        let plans = self.prepared_group_plans(group, fmt, true)?;
        Ok(ExternalGroup {
            group,
            fmt,
            plans,
            destination,
            completion: MetalBatchGroupCompletion::from_view(group)?,
            automatic_cpu_workers,
        })
    }
}

/// Cancellation observed after allocation still stops the group before any
/// command buffer is committed. Replacing the entry drops its destination.
fn reject_cancelled_external_groups(
    prepared: &mut [Result<ExternalGroup<'_>, MetalBatchGroupError>],
    should_check: impl Fn(&ExternalGroup<'_>) -> bool,
) {
    for entry in prepared {
        let cancellation = if let Ok(external) = entry.as_ref() {
            if should_check(external) {
                external.group.check_cancelled().err().map(|source| {
                    MetalBatchGroupError::for_sources(external.group.source_indices, source)
                })
            } else {
                None
            }
        } else {
            None
        };
        if let Some(error) = cancellation {
            *entry = Err(error);
        }
    }
}

/// An external group whose destination is validated and plans resolved.
#[cfg(target_os = "macos")]
struct ExternalGroup<'g> {
    group: ResidentGroupView<'g>,
    fmt: j2k_core::PixelFormat,
    plans: GroupPlans,
    destination: MetalImageDestination,
    completion: MetalBatchGroupCompletion,
    /// CPU workers for automatic Tier-1 when submitted with other groups.
    automatic_cpu_workers: Option<std::num::NonZeroUsize>,
}
