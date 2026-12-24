// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use crate::metal_types::prelude::*;

#[cfg(test)]
use super::super::DirectStatusCheck;
use super::super::{
    new_command_buffer, recycle_scratch_buffers, retire_direct_status_checks,
    wait_for_completion_metal, Arc, CommandBuffer, DirectExecutionMetadata,
    DirectStatusRetirementMode, Error, MetalRuntime,
};
use super::scrub::FailedDecodeScrub;
use crate::engine::SharedClassicTier1Pass;
use crate::metal_types::{CommandQueue, CommandQueueRef, Event, SharedEvent};
use crate::MetalDecodeDispatchReport;

pub(crate) enum DirectDestinationConsumerOrdering {
    Deferred,
    HostCompletionOnly,
    Known {
        consumer_queue: CommandQueue,
        timeline: Arc<std::sync::Mutex<crate::session::MetalConsumerEventTimeline>>,
    },
}

impl DirectDestinationConsumerOrdering {
    /// Whether GPU work may read the destination before the host has
    /// validated the decode: every ordering except a host-side wait.
    pub(super) const fn orders_gpu_consumers(&self) -> bool {
        !matches!(self, Self::HostCompletionOnly)
    }
}

enum DirectDestinationCompletionDependency {
    Deferred(SharedEvent),
    Known { _event: Event },
}

pub(crate) struct SubmittedDirectDestination {
    pub(in crate::engine::direct_grayscale_execute) runtime: Arc<MetalRuntime>,
    pub(in crate::engine::direct_grayscale_execute) command_buffer: Option<CommandBuffer>,
    pub(in crate::engine::direct_grayscale_execute) metadata: Option<DirectExecutionMetadata>,
    completed_dispatch_report: Option<MetalDecodeDispatchReport>,
    completion_dependency: Option<DirectDestinationCompletionDependency>,
    pub(in crate::engine::direct_grayscale_execute) consumer_waits: Vec<CommandBuffer>,
    /// Earlier dispatch that decoded this group's classic coefficients.
    shared_tier1: Option<std::rc::Rc<SharedClassicTier1Pass>>,
    /// Zeroes the destination's pixels when the submission ends in an error.
    scrub: FailedDecodeScrub,
    #[cfg(test)]
    known_consumer_event_ptr: Option<usize>,
    #[cfg(test)]
    known_consumer_value: Option<u64>,
}

impl SubmittedDirectDestination {
    pub(crate) fn enqueue_consumer_wait(
        &mut self,
        consumer_queue: &CommandQueueRef,
    ) -> Result<(), Error> {
        let producer_registry_id = self.runtime.device.registryID();
        let consumer_registry_id = consumer_queue.device().registryID();
        if producer_registry_id != consumer_registry_id {
            return Err(crate::error::metal_kernel_support_error(
                "J2K Metal consumer queue belongs to a different device",
                j2k_metal_support::MetalSupportError::MetalImageDeviceMismatch {
                    image_registry_id: producer_registry_id,
                    requested_registry_id: consumer_registry_id,
                },
            ));
        }
        crate::batch_allocation::try_reserve_for_push(
            &mut self.consumer_waits,
            "J2K Metal consumer queue completion waits",
        )?;
        let DirectDestinationCompletionDependency::Deferred(completion_event) = self
            .completion_dependency
            .as_ref()
            .ok_or(Error::MetalStateInvariant {
                state: "J2K Metal direct destination consumer ordering",
                reason: "known-queue submission has no deferred consumer event bridge",
            })?
        else {
            return Err(Error::MetalStateInvariant {
                state: "J2K Metal direct destination consumer ordering",
                reason: "known consumer dependency was already registered at submission",
            });
        };
        let wait_command = new_command_buffer(consumer_queue)?;
        let completion_event: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLEvent> =
            objc2::runtime::ProtocolObject::from_ref(&**completion_event);
        wait_command.encodeWaitForEvent_value(completion_event, 1);
        wait_command.commit();
        #[cfg(test)]
        crate::engine::test_counters::record_direct_destination_event_wait();
        self.consumer_waits.push(wait_command);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn ordering_diagnostics_for_test(&self) -> (bool, bool, usize) {
        let has_event = self.completion_dependency.is_some();
        let has_signal = matches!(
            self.completion_dependency,
            Some(
                DirectDestinationCompletionDependency::Deferred(_)
                    | DirectDestinationCompletionDependency::Known { .. }
            )
        );
        (has_event, has_signal, self.consumer_waits.len())
    }

    /// The dispatch report recorded when the group was committed.
    #[cfg(test)]
    pub(crate) fn submitted_dispatch_report_for_test(&self) -> Option<MetalDecodeDispatchReport> {
        self.metadata
            .as_ref()
            .map(|metadata| metadata.dispatch_report)
    }

    #[cfg(test)]
    pub(crate) fn known_consumer_timeline_for_test(&self) -> Option<(usize, u64)> {
        self.known_consumer_event_ptr.zip(self.known_consumer_value)
    }

    #[cfg(test)]
    pub(crate) fn in_flight_owner_ptrs_for_test(&self) -> (Vec<usize>, Vec<usize>) {
        let Some(metadata) = self.metadata.as_ref() else {
            return (Vec::new(), Vec::new());
        };
        let statuses = metadata
            .status_checks
            .iter()
            .map(|status| match status {
                DirectStatusCheck::Classic { buffer, .. }
                | DirectStatusCheck::ClassicShared { buffer, .. }
                | DirectStatusCheck::Ht { buffer, .. } => {
                    objc2::rc::Retained::as_ptr(buffer).addr()
                }
            })
            .collect();
        let scratch = metadata
            .scratch_buffers
            .iter()
            .map(|owner| objc2::rc::Retained::as_ptr(owner.buffer.buffer()).addr())
            .collect();
        (statuses, scratch)
    }

    pub(crate) fn wait(mut self) -> Result<MetalDecodeDispatchReport, Error> {
        self.finish()
    }

    /// Makes completion also wait for, and report failure of, the shared
    /// dispatch whose output this group's command buffer reads.
    pub(in crate::engine::direct_grayscale_execute) fn depend_on_shared_tier1(
        &mut self,
        pass: std::rc::Rc<SharedClassicTier1Pass>,
    ) {
        self.shared_tier1 = Some(pass);
    }

    /// Retires the committed work once. An error leaves the destination's
    /// pixels zeroed, never with samples of a decode that did not succeed:
    /// a failed Tier-1 kernel leaves stale scratch under the final store.
    fn finish(&mut self) -> Result<MetalDecodeDispatchReport, Error> {
        let Some(command_buffer) = self.command_buffer.take() else {
            return self
                .completed_dispatch_report
                .ok_or(Error::MetalStateInvariant {
                    state: "J2K Metal direct destination submission",
                    reason: "completed submission lost its dispatch report",
                });
        };
        let result = self.retire(&command_buffer);
        self.scrub.fail_closed(&self.runtime, result)
    }

    /// Waits for `command_buffer`, validates its statuses and recycles its
    /// resources. The command buffer has completed when this returns.
    fn retire(
        &mut self,
        command_buffer: &CommandBuffer,
    ) -> Result<MetalDecodeDispatchReport, Error> {
        let completion = wait_for_completion_metal(command_buffer).and_then(|()| {
            // A failed shared dispatch leaves zeroed statuses, which read as OK.
            self.shared_tier1
                .as_ref()
                .map_or(Ok(()), |pass| pass.wait())
        });
        let metadata = self.metadata.take().ok_or(Error::MetalStateInvariant {
            state: "J2K Metal direct destination submission",
            reason: "committed command buffer lost its retained execution resources",
        })?;
        let DirectExecutionMetadata {
            retained_buffers,
            status_checks,
            scratch_buffers,
            dispatch_report,
        } = metadata;
        let status_retirement = retire_direct_status_checks(
            &self.runtime,
            status_checks,
            if completion.is_ok() {
                DirectStatusRetirementMode::Validate
            } else {
                DirectStatusRetirementMode::RecycleWithoutRead
            },
        );
        drop(retained_buffers);
        let scratch_retirement = recycle_scratch_buffers(&self.runtime, scratch_buffers);
        let shared_retirement = self
            .shared_tier1
            .take()
            .map_or(Ok(()), SharedClassicTier1Pass::release);
        completion
            .and(status_retirement)
            .and(scratch_retirement)
            .and(shared_retirement)
            .map(|()| {
                self.completed_dispatch_report = Some(dispatch_report);
                dispatch_report
            })
    }
}

impl Drop for SubmittedDirectDestination {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "one submission boundary keeps command commitment, event ownership, and same-queue ordering visibly atomic"
)]
pub(in crate::engine::direct_grayscale_execute) fn commit_direct_destination(
    runtime: Arc<MetalRuntime>,
    command_buffer: CommandBuffer,
    metadata: DirectExecutionMetadata,
    consumer_ordering: DirectDestinationConsumerOrdering,
    scrub: FailedDecodeScrub,
) -> Result<SubmittedDirectDestination, Error> {
    #[cfg(test)]
    crate::engine::test_counters::record_direct_destination_command_buffer(&command_buffer);
    #[cfg(test)]
    super::super::record_held_bytes_for_test(
        &metadata.retained_buffers,
        &metadata.scratch_buffers,
        &metadata.status_checks,
    );
    let mut consumer_waits = Vec::new();
    #[cfg(test)]
    let mut known_consumer_event_ptr = None;
    #[cfg(test)]
    let mut known_consumer_value = None;
    let completion_dependency = match consumer_ordering {
        DirectDestinationConsumerOrdering::Deferred => {
            #[cfg(test)]
            crate::engine::test_counters::record_direct_destination_event_allocation();
            let event =
                j2k_metal_support::checked_shared_event(&runtime.device).map_err(|source| {
                    crate::error::metal_kernel_support_error(
                        "J2K Metal direct destination shared-event allocation",
                        source,
                    )
                })?;
            let event_ref: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLEvent> =
                objc2::runtime::ProtocolObject::from_ref(&*event);
            command_buffer.encodeSignalEvent_value(event_ref, 1);
            #[cfg(test)]
            crate::engine::test_counters::record_direct_destination_event_signal();
            command_buffer.commit();
            Some(DirectDestinationCompletionDependency::Deferred(event))
        }
        DirectDestinationConsumerOrdering::HostCompletionOnly => {
            command_buffer.commit();
            None
        }
        DirectDestinationConsumerOrdering::Known {
            consumer_queue,
            timeline: _,
        } if objc2::rc::Retained::as_ptr(&consumer_queue)
            == objc2::rc::Retained::as_ptr(&runtime.queue) =>
        {
            command_buffer.commit();
            None
        }
        DirectDestinationConsumerOrdering::Known {
            consumer_queue,
            timeline,
        } => {
            let producer_registry_id = runtime.device.registryID();
            let consumer_registry_id = consumer_queue.device().registryID();
            if producer_registry_id != consumer_registry_id {
                return Err(crate::error::metal_kernel_support_error(
                    "J2K Metal consumer queue belongs to a different device",
                    j2k_metal_support::MetalSupportError::MetalImageDeviceMismatch {
                        image_registry_id: producer_registry_id,
                        requested_registry_id: consumer_registry_id,
                    },
                ));
            }
            crate::batch_allocation::try_reserve_for_push(
                &mut consumer_waits,
                "J2K Metal known consumer queue completion wait",
            )?;
            let wait_command = new_command_buffer(&consumer_queue)?;
            let mut timeline = timeline.lock().map_err(|_| Error::MetalStatePoisoned {
                state: "J2K Metal consumer event timeline",
            })?;
            let value = timeline
                .next_value
                .checked_add(1)
                .ok_or(Error::MetalStateInvariant {
                    state: "J2K Metal consumer event timeline",
                    reason: "event timeline value overflowed",
                })?;
            let event = if let Some(event) = timeline.event.as_ref() {
                event.clone()
            } else {
                let event =
                    j2k_metal_support::checked_event(&runtime.device).map_err(|source| {
                        crate::error::metal_kernel_support_error(
                            "J2K Metal direct destination event allocation",
                            source,
                        )
                    })?;
                timeline.event = Some(event.clone());
                {
                    #[cfg(test)]
                    crate::engine::test_counters::record_direct_destination_event_allocation();
                }
                event
            };
            command_buffer.encodeSignalEvent_value(&event, value);
            #[cfg(test)]
            crate::engine::test_counters::record_direct_destination_event_signal();
            wait_command.encodeWaitForEvent_value(&event, value);
            timeline.next_value = value;
            command_buffer.commit();
            wait_command.commit();
            #[cfg(test)]
            crate::engine::test_counters::record_direct_destination_event_wait();
            drop(timeline);
            consumer_waits.push(wait_command);
            #[cfg(test)]
            {
                known_consumer_event_ptr = Some(objc2::rc::Retained::as_ptr(&event).addr());
                known_consumer_value = Some(value);
            }
            Some(DirectDestinationCompletionDependency::Known { _event: event })
        }
    };
    Ok(SubmittedDirectDestination {
        runtime,
        command_buffer: Some(command_buffer),
        metadata: Some(metadata),
        completed_dispatch_report: None,
        completion_dependency,
        consumer_waits,
        shared_tier1: None,
        scrub,
        #[cfg(test)]
        known_consumer_event_ptr,
        #[cfg(test)]
        known_consumer_value,
    })
}
