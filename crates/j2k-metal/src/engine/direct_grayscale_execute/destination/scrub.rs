// SPDX-License-Identifier: MIT OR Apache-2.0

//! Keeps a failed decode from leaving samples in a caller-owned destination.
//!
//! One command buffer runs Tier-1, the inverse transforms and the final
//! store, and the host reads the Tier-1 statuses only after it has completed.
//! A code block whose Tier-1 kernel fails leaves its coefficients as the
//! pooled scratch held them, which is an earlier image's data once the pool
//! has been used, and the store then writes samples derived from them.
//!
//! Two steps close that. The host zeroes the destination's pixels whenever
//! work it committed against the destination ends in an error, so an `Err`
//! never comes with samples. A consumer ordered behind the decode on the GPU
//! reads the destination before the host has seen the statuses, so for those
//! submissions the same command buffer ends with a pass that zeroes the
//! pixels when any Tier-1 status is not OK.

use core::mem::size_of;

use crate::metal_types::prelude::*;
use j2k_metal_support::{
    checked_buffer_fill_bytes, dispatch_1d_pipeline, dispatch_2d_pipeline, MetalImageDestination,
};
use objc2::Message as _;
use objc2_metal::MTLStorageMode;

use super::submission::DirectDestinationConsumerOrdering;
use crate::engine::{
    abi::{J2kClassicStatus, J2kFailedStatusScanParams, J2kHtStatus, J2kZeroImageRowsParams},
    commit_and_wait_metal, copied_slice_buffer, new_command_buffer, new_compute_command_encoder,
    zeroed_shared_buffer, Buffer, DirectStatusCheck, Error, MetalRuntime,
};
use crate::metal_types::{BufferRef, ComputeCommandEncoderRef, ComputePipelineState};

const STATUS_WORD_BYTES: usize = size_of::<u32>();

/// The pixel bytes of one destination and how to zero them.
///
/// Rows are zeroed for their pixel bytes only: padding between rows and
/// between images stays untouched, as the stores leave it.
pub(in crate::engine) struct FailedDecodeScrub {
    buffer: Buffer,
    /// Byte offset of the group's first row in `buffer`.
    base_offset: usize,
    rows: J2kZeroImageRowsParams,
    cpu_visible: bool,
}

impl FailedDecodeScrub {
    pub(in crate::engine) fn new(destination: &MetalImageDestination) -> Result<Self, Error> {
        let layout = destination.layout();
        let invariant = |reason| Error::MetalStateInvariant {
            state: "J2K Metal failed-decode destination scrub",
            reason,
        };
        let row_bytes = usize::try_from(layout.dimensions().0)
            .ok()
            .and_then(|width| width.checked_mul(layout.pixel_format().bytes_per_pixel()))
            .and_then(|bytes| u32::try_from(bytes).ok())
            .ok_or_else(|| invariant("destination row byte count exceeds u32"))?;
        let rows = J2kZeroImageRowsParams {
            image_stride: u64::try_from(layout.image_stride_bytes())
                .map_err(|_| invariant("destination image stride exceeds u64"))?,
            row_pitch: u64::try_from(layout.pitch_bytes())
                .map_err(|_| invariant("destination row pitch exceeds u64"))?,
            row_bytes,
            rows: layout.dimensions().1,
            images: u32::try_from(layout.image_count())
                .map_err(|_| invariant("destination image count exceeds u32"))?,
            reserved: 0,
        };
        // SAFETY: the handle is bound or written only for the layout's own
        // pixel rows, under the exclusive access the destination's constructor
        // established: either in the decode's own command buffer, or after
        // that command buffer has completed.
        let buffer = unsafe { destination.raw_buffer() }.retain();
        let cpu_visible = buffer.storageMode() == MTLStorageMode::Shared;
        Ok(Self {
            buffer,
            base_offset: layout.byte_offset(),
            rows,
            cpu_visible,
        })
    }

    /// [`Self::encode_for_failed_statuses`] when `ordering` lets GPU work read
    /// the destination before the host has validated the Tier-1 statuses.
    /// A host-side wait needs no pass: [`Self::fail_closed`] covers it.
    pub(in crate::engine) fn encode_for_consumers(
        &self,
        runtime: &MetalRuntime,
        encoder: &ComputeCommandEncoderRef,
        ordering: &DirectDestinationConsumerOrdering,
        status_checks: &[DirectStatusCheck],
    ) -> Result<(), Error> {
        if ordering.orders_gpu_consumers() {
            self.encode_for_failed_statuses(runtime, encoder, status_checks)
        } else {
            Ok(())
        }
    }

    /// Encodes, after the group's stores in `encoder`, a pass that zeroes the
    /// destination's pixels when any of `status_checks` reports a failure.
    ///
    /// The statuses must be final by then: written by earlier dispatches of
    /// this encoder, or by a command buffer committed earlier on its queue.
    /// Nothing is encoded for a decode with no Tier-1 statuses.
    fn encode_for_failed_statuses(
        &self,
        runtime: &MetalRuntime,
        encoder: &ComputeCommandEncoderRef,
        status_checks: &[DirectStatusCheck],
    ) -> Result<(), Error> {
        let mut budget = crate::batch_allocation::BatchMetadataBudget::new(
            "J2K Metal failed-decode destination scrub",
        );
        let mut scans =
            budget.try_vec(status_checks.len(), "J2K Metal failed-decode status scans")?;
        for status_check in status_checks {
            if let Some(scan) = StatusScan::new(runtime, status_check)? {
                scans.push(scan);
            }
        }
        if scans.is_empty() {
            return Ok(());
        }
        let kernels = runtime.buffers()?;
        let failed = zeroed_shared_buffer(&runtime.device, size_of::<u32>())?;
        // Everything fallible is done: the caller's encoder is only extended.
        for scan in &scans {
            encoder.setComputePipelineState(&kernels.flag_failed_statuses);
            encoder.set_buffer(0, Some(scan.statuses), 0);
            encoder.set_buffer(1, Some(&failed), 0);
            encoder.set_bytes::<J2kFailedStatusScanParams>(2, &scan.params);
            // An unindexed scan never reads binding 3, which still needs a buffer.
            encoder.set_buffer(3, Some(scan.indices.as_deref().unwrap_or(scan.statuses)), 0);
            dispatch_1d_pipeline(
                encoder,
                &kernels.flag_failed_statuses,
                u64::from(scan.params.count),
            );
        }
        self.dispatch_zero_rows(&kernels.zero_image_rows_if_failed, encoder, &failed);
        Ok(())
    }

    /// `result`, after zeroing the destination's pixels when it is an error.
    ///
    /// Call this once the work committed against the destination has
    /// completed. When the pixels cannot be cleared, which only a destination
    /// without CPU-visible storage on a device refusing further work allows,
    /// the returned error says so instead of only reporting the decode.
    pub(in crate::engine) fn fail_closed<T>(
        &self,
        runtime: &MetalRuntime,
        result: Result<T, Error>,
    ) -> Result<T, Error> {
        let error = match result {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        match self.zero(runtime) {
            Ok(()) => Err(error),
            // A session-fatal error already tells the caller to discard
            // everything the session touched.
            Err(_) if error.session_is_unusable() => Err(error),
            Err(scrub_error) => Err(Error::MetalKernel {
                message: format!(
                    "J2K Metal could not clear the destination of a failed decode ({scrub_error}); the decode failed with: {error}"
                ),
            }),
        }
    }

    /// Zeroes the destination's pixels now. The work committed against the
    /// destination must have completed.
    pub(super) fn zero(&self, runtime: &MetalRuntime) -> Result<(), Error> {
        if self.cpu_visible {
            return self.zero_on_host();
        }
        let kernels = runtime.buffers()?;
        let failed = copied_slice_buffer(&runtime.device, &[1_u32])?;
        let command_buffer = new_command_buffer(&runtime.queue)?;
        let encoder = new_compute_command_encoder(&command_buffer)?;
        self.dispatch_zero_rows(&kernels.zero_image_rows_if_failed, &encoder, &failed);
        encoder.endEncoding();
        commit_and_wait_metal(&command_buffer)
    }

    fn zero_on_host(&self) -> Result<(), Error> {
        let overflow = || Error::MetalStateInvariant {
            state: "J2K Metal failed-decode destination scrub",
            reason: "destination row range overflows usize",
        };
        let usize_of = |value: u64| usize::try_from(value).map_err(|_| overflow());
        let (image_stride, row_pitch) = (
            usize_of(self.rows.image_stride)?,
            usize_of(self.rows.row_pitch)?,
        );
        let row_bytes = self.rows.row_bytes as usize;
        // Rows without padding form one range per image.
        let (ranges_per_image, range_bytes, range_pitch) = if row_pitch == row_bytes {
            let image_bytes = row_bytes
                .checked_mul(self.rows.rows as usize)
                .ok_or_else(overflow)?;
            (1, image_bytes, image_bytes)
        } else {
            (self.rows.rows as usize, row_bytes, row_pitch)
        };
        for image in 0..self.rows.images as usize {
            let image_offset = image
                .checked_mul(image_stride)
                .and_then(|offset| offset.checked_add(self.base_offset))
                .ok_or_else(overflow)?;
            for range in 0..ranges_per_image {
                let offset = range
                    .checked_mul(range_pitch)
                    .and_then(|offset| offset.checked_add(image_offset))
                    .ok_or_else(overflow)?;
                // SAFETY: the decode's command buffer has completed and the
                // caller still holds the destination's exclusive access, so
                // no Metal command or other CPU access overlaps these rows.
                unsafe { checked_buffer_fill_bytes(&self.buffer, offset, range_bytes, 0) }
                    .map_err(|source| {
                        crate::error::metal_kernel_support_error(
                            "J2K Metal failed-decode destination clear",
                            source,
                        )
                    })?;
            }
        }
        Ok(())
    }

    fn dispatch_zero_rows(
        &self,
        pipeline: &ComputePipelineState,
        encoder: &ComputeCommandEncoderRef,
        failed: &BufferRef,
    ) {
        encoder.setComputePipelineState(pipeline);
        encoder.set_buffer(0, Some(&self.buffer), self.base_offset as u64);
        encoder.set_buffer(1, Some(failed), 0);
        encoder.set_bytes::<J2kZeroImageRowsParams>(2, &self.rows);
        dispatch_2d_pipeline(encoder, pipeline, (self.rows.rows, self.rows.images));
    }
}

/// One status buffer's records for `j2k_flag_failed_statuses`.
struct StatusScan<'a> {
    statuses: &'a BufferRef,
    indices: Option<Buffer>,
    params: J2kFailedStatusScanParams,
}

impl<'a> StatusScan<'a> {
    /// The scan of `status_check`'s records, or `None` when it has none.
    fn new(
        runtime: &MetalRuntime,
        status_check: &'a DirectStatusCheck,
    ) -> Result<Option<Self>, Error> {
        let invariant = |reason| Error::MetalStateInvariant {
            state: "J2K Metal failed-decode status scan",
            reason,
        };
        let (statuses, record_bytes, record_count, indices): (&Buffer, _, _, Option<&[usize]>) =
            match status_check {
                DirectStatusCheck::Classic { buffer, len, .. } => {
                    (buffer, size_of::<J2kClassicStatus>(), *len, None)
                }
                DirectStatusCheck::ClassicShared {
                    buffer,
                    buffer_len,
                    status_indices,
                    ..
                } => (
                    buffer,
                    size_of::<J2kClassicStatus>(),
                    *buffer_len,
                    Some(status_indices),
                ),
                DirectStatusCheck::Ht { buffer, len, .. } => {
                    (buffer, size_of::<J2kHtStatus>(), *len, None)
                }
            };
        // The kernel reads records the host would read; keep it in bounds.
        if record_count
            .checked_mul(record_bytes)
            .is_none_or(|bytes| bytes > statuses.length())
        {
            return Err(invariant("status records exceed their buffer"));
        }
        let (count, indices) = match indices {
            None => (record_count, None),
            Some(indices) => {
                let mut words = crate::batch_allocation::try_vec(
                    indices.len(),
                    "J2K Metal failed-decode status indices",
                )?;
                for &index in indices {
                    if index >= record_count {
                        return Err(invariant("status index is outside the status buffer"));
                    }
                    words.push(
                        u32::try_from(index).map_err(|_| invariant("status index exceeds u32"))?,
                    );
                }
                if words.is_empty() {
                    return Ok(None);
                }
                (
                    words.len(),
                    Some(copied_slice_buffer(&runtime.device, &words)?),
                )
            }
        };
        if count == 0 {
            return Ok(None);
        }
        let params = J2kFailedStatusScanParams {
            count: u32::try_from(count).map_err(|_| invariant("status count exceeds u32"))?,
            stride_words: u32::try_from(record_bytes / STATUS_WORD_BYTES)
                .map_err(|_| invariant("status record size exceeds u32 words"))?,
            indexed: u32::from(indices.is_some()),
            reserved: 0,
        };
        Ok(Some(Self {
            statuses,
            indices,
            params,
        }))
    }
}

#[cfg(test)]
mod tests;
