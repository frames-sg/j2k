// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::metal_types::Buffer;
use j2k_core::{BackendRequest, PixelFormat, Rect};
use j2k_jpeg::adapter::{
    JpegEntropyCheckpointV1, JpegFast420PacketV1, JpegFast422PacketV1, JpegFast444PacketV1,
};

use super::{entropy_checkpoints_buffer, new_shared_buffer_with_data, pixel_format_to_out_format};
use super::{MetalRuntime, PlaneMode};
use crate::{batch, Error, Surface};

pub(super) enum BatchedFastPacket<'a> {
    Fast420(&'a JpegFast420PacketV1),
    Fast422(&'a JpegFast422PacketV1),
    Fast444(&'a JpegFast444PacketV1, PlaneMode),
}

impl BatchedFastPacket<'_> {
    fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Fast420(packet) => packet.dimensions,
            Self::Fast422(packet) => packet.dimensions,
            Self::Fast444(packet, _) => packet.dimensions,
        }
    }
}

pub(super) struct BatchedDecodeItem {
    pub(super) surface: Surface,
    pub(super) status_buffer: Buffer,
    pub(super) decode_threads: u32,
    pub(super) _decode_resources: [Buffer; 7],
}

#[derive(Default)]
pub(super) struct BatchDeviceBufferCache {
    packet_buffers: Vec<SharedPacketDeviceBuffers>,
}

struct SharedPacketDeviceBuffers {
    entropy_ptr: usize,
    entropy_len: usize,
    checkpoints_ptr: usize,
    checkpoints_len: usize,
    entropy_buffer: Buffer,
    entropy_checkpoints_buffer: Buffer,
}

impl BatchDeviceBufferCache {
    pub(super) fn packet_buffers(
        &mut self,
        runtime: &MetalRuntime,
        entropy_bytes: &[u8],
        entropy_checkpoints: &[JpegEntropyCheckpointV1],
    ) -> Result<(Buffer, Buffer), Error> {
        let entropy_ptr = entropy_bytes.as_ptr() as usize;
        let entropy_len = entropy_bytes.len();
        let checkpoints_ptr = entropy_checkpoints.as_ptr() as usize;
        let checkpoints_len = entropy_checkpoints.len();
        if let Some(entry) = self.packet_buffers.iter().find(|entry| {
            entry.entropy_ptr == entropy_ptr
                && entry.entropy_len == entropy_len
                && entry.checkpoints_ptr == checkpoints_ptr
                && entry.checkpoints_len == checkpoints_len
        }) {
            return Ok((
                entry.entropy_buffer.clone(),
                entry.entropy_checkpoints_buffer.clone(),
            ));
        }

        let entropy_buffer = new_shared_buffer_with_data(&runtime.device, entropy_bytes)?;
        let entropy_checkpoints_buffer =
            entropy_checkpoints_buffer(&runtime.device, entropy_checkpoints)?;
        crate::batch_allocation::try_reserve_for_push(
            &mut self.packet_buffers,
            "JPEG Metal batch device-buffer cache",
        )?;
        self.packet_buffers.push(SharedPacketDeviceBuffers {
            entropy_ptr,
            entropy_len,
            checkpoints_ptr,
            checkpoints_len,
            entropy_buffer: entropy_buffer.clone(),
            entropy_checkpoints_buffer: entropy_checkpoints_buffer.clone(),
        });
        Ok((entropy_buffer, entropy_checkpoints_buffer))
    }
}

fn auto_batch_is_profitable(requests: &[batch::QueuedRequest]) -> bool {
    // Auto already prepares fast packets before flush. Completed-submission
    // measurements favor Metal for compatible 256x256 RGB batches of 16+,
    // including distinct inputs; smaller work stays on the CPU.
    if requests.len() < 16
        || requests.iter().any(|request| {
            !matches!(
                request.backend,
                BackendRequest::Auto | BackendRequest::Metal
            ) || request.fmt != PixelFormat::Rgb8
                || request.op != batch::BatchOp::Full
        })
    {
        return false;
    }
    let Some(packet) = &requests[0].fast_packet else {
        return false;
    };
    if let Some(first) = packet.fast420() {
        return auto_packets_share_profitable_shape(
            requests,
            first,
            crate::SharedJpegFastPacket::fast420,
        );
    }
    if let Some(first) = packet.fast422() {
        return auto_packets_share_profitable_shape(
            requests,
            first,
            crate::SharedJpegFastPacket::fast422,
        );
    }
    false
}

fn auto_packets_share_profitable_shape<P: super::FastSubsampledPacket>(
    requests: &[batch::QueuedRequest],
    first: &P,
    family: for<'a> fn(&'a crate::SharedJpegFastPacket) -> Option<&'a P>,
) -> bool {
    let dimensions = first.dimensions();
    dimensions.0 >= 256
        && dimensions.1 >= 256
        && requests.iter().all(|request| {
            request
                .fast_packet
                .as_ref()
                .and_then(family)
                .is_some_and(|packet| {
                    packet.restart_interval_mcus() == 0
                        && super::fast_subsampled_packets_share_full_rgb_batch_shape(
                            first,
                            packet,
                            first.entropy_checkpoints().len(),
                        )
                })
        })
}

pub(super) fn batched_fast_packets(
    requests: &[batch::QueuedRequest],
) -> Result<Option<Vec<BatchedFastPacket<'_>>>, Error> {
    if requests.is_empty() {
        return Ok(None);
    }
    if requests
        .iter()
        .any(|request| request.backend == BackendRequest::Auto)
        && !auto_batch_is_profitable(requests)
    {
        return Ok(None);
    }

    let mut budget = crate::plan_owner_ledger::batch_execution_budget(
        "JPEG Metal fast packet batch plan",
        requests,
    )?;
    let mut packets = budget.try_vec(requests.len(), "JPEG Metal fast packet plan items")?;
    for request in requests {
        let batchable_op = match request.op {
            batch::BatchOp::Full
            | batch::BatchOp::Region(_)
            | batch::BatchOp::Scaled(
                j2k_core::Downscale::Half
                | j2k_core::Downscale::Quarter
                | j2k_core::Downscale::Eighth,
            )
            | batch::BatchOp::RegionScaled {
                scale:
                    j2k_core::Downscale::Half
                    | j2k_core::Downscale::Quarter
                    | j2k_core::Downscale::Eighth,
                ..
            } => true,
            batch::BatchOp::Scaled(_) | batch::BatchOp::RegionScaled { .. } => false,
        };
        if !batchable_op
            || !matches!(
                request.backend,
                BackendRequest::Auto | BackendRequest::Metal
            )
            || pixel_format_to_out_format(request.fmt).is_none()
        {
            return Ok(None);
        }

        if let Some(packet) = request
            .fast_packet
            .as_ref()
            .and_then(crate::SharedJpegFastPacket::fast420)
        {
            packets.push(BatchedFastPacket::Fast420(packet));
            continue;
        }

        if let Some(packet) = request
            .fast_packet
            .as_ref()
            .and_then(crate::SharedJpegFastPacket::fast422)
        {
            packets.push(BatchedFastPacket::Fast422(packet));
            continue;
        }

        if let Some(packet) = request
            .fast_packet
            .as_ref()
            .and_then(crate::SharedJpegFastPacket::fast444)
        {
            let mode = match request.plane_mode_hint() {
                batch::PlaneModeHint::YCbCr => PlaneMode::YCbCr,
                batch::PlaneModeHint::Rgb => PlaneMode::Rgb,
                batch::PlaneModeHint::Unknown => {
                    return Err(j2k_jpeg::adapter::JpegPlanCacheError::Invariant(
                        "fast444 queued plan is missing its inspected plane mode",
                    )
                    .into());
                }
            };
            packets.push(BatchedFastPacket::Fast444(packet, mode));
            continue;
        }

        return Ok(None);
    }

    // A region that is empty or leaves its image is not a batch-kernel
    // request. Declining the whole batch sends every request down the
    // per-request route, which reports the typed region error for that
    // request and still decodes the valid ones.
    if requests.iter().zip(&packets).any(|(request, packet)| {
        request
            .op
            .region()
            .is_some_and(|roi| crate::ensure_decodable_region(roi, packet.dimensions()).is_err())
    }) {
        return Ok(None);
    }

    Ok(Some(packets))
}

pub(super) fn core_rect_to_jpeg(rect: Rect) -> j2k_jpeg::Rect {
    j2k_jpeg::Rect {
        x: rect.x,
        y: rect.y,
        w: rect.w,
        h: rect.h,
    }
}
