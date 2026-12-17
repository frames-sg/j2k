// SPDX-License-Identifier: MIT OR Apache-2.0

//! Caller-owned Metal buffer batch validation, resizing, and submission.

use super::request::{
    MetalBufferBatchTarget, Rgb8MetalBatchOp, Rgb8MetalBatchRequest, Rgb8MetalBatchSource,
};
use super::target::BatchTarget;
use crate::{compute, Codec, Error, MetalBackendSession, MetalBatchOutputBuffer, Surface};
use j2k_core::{Downscale, Rect};

const fn unsupported_reason(op: Rgb8MetalBatchOp) -> &'static str {
    match op {
        Rgb8MetalBatchOp::Full => {
            "JPEG Metal reusable batch output currently supports batchable full-tile RGB8 fast 4:2:0, 4:2:2, or 4:4:4 inputs"
        }
        Rgb8MetalBatchOp::Scaled(_) => {
            "JPEG Metal reusable scaled batch output currently supports batchable RGB8 fast 4:2:0, 4:2:2, or 4:4:4 inputs with half, quarter, or eighth scaling"
        }
        Rgb8MetalBatchOp::RegionScaled { .. } => {
            "JPEG Metal reusable region-scaled batch output currently supports batchable RGB8 fast 4:2:0, 4:2:2, or 4:4:4 inputs with matching output shapes"
        }
    }
}

impl Codec {
    /// Decode a batched RGB8 JPEG request into a caller-owned Metal buffer.
    ///
    /// This is the single buffer-output entry point for full, scaled, and
    /// region-scaled batches sourced from raw bytes or pre-parsed decoders.
    pub fn decode_rgb8_batch_into_buffer_with_session(
        request: Rgb8MetalBatchRequest<'_, '_>,
        target: MetalBufferBatchTarget<'_>,
        session: &MetalBackendSession,
    ) -> Result<Vec<Result<Surface, Error>>, Error> {
        let target = match target {
            MetalBufferBatchTarget::Reusable(output) => BatchTarget::Reusable(output),
            MetalBufferBatchTarget::Resizable(output) => BatchTarget::Resizable(output),
        };
        target.decode(
            request,
            session,
            unsupported_reason(request.op),
            MetalBatchOutputBuffer::ensure_rgb8_tiles,
            compute::batch_entry::decode_full_rgb8_batch_into_output_with_session,
            compute::batch_entry::decode_region_scaled_rgb8_batch_into_output_with_session,
        )
    }

    /// Decode a region-scaled RGB8 JPEG batch into a resizable Metal buffer.
    pub fn decode_rgb8_region_scaled_batch_into_resizable_metal_buffer_with_session(
        inputs: &[&[u8]],
        roi: Rect,
        scale: Downscale,
        output: &mut MetalBatchOutputBuffer,
        session: &MetalBackendSession,
    ) -> Result<Vec<Result<Surface, Error>>, Error> {
        Self::decode_rgb8_batch_into_buffer_with_session(
            Rgb8MetalBatchRequest {
                source: Rgb8MetalBatchSource::Bytes(inputs),
                op: Rgb8MetalBatchOp::RegionScaled { roi, scale },
            },
            MetalBufferBatchTarget::Resizable(output),
            session,
        )
    }
}
