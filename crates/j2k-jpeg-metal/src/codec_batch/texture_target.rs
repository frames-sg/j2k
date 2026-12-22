// SPDX-License-Identifier: MIT OR Apache-2.0

//! Caller-owned Metal texture batch validation, resizing, and submission.

use super::request::{
    MetalTextureBatchTarget, Rgb8MetalBatchOp, Rgb8MetalBatchRequest, Rgb8MetalBatchSource,
};
use super::target::BatchTarget;
use crate::{
    compute, Codec, Decoder, Error, MetalBackendSession, MetalBatchTextureOutput, MetalTextureTile,
};
use j2k_core::{Downscale, Rect};

impl Codec {
    /// Decode a batched RGB8 JPEG request into caller-owned Metal RGBA8 textures.
    pub fn decode_rgb8_batch_into_textures_with_session(
        request: Rgb8MetalBatchRequest<'_, '_>,
        target: MetalTextureBatchTarget<'_>,
        session: &MetalBackendSession,
    ) -> Result<Vec<Result<MetalTextureTile, Error>>, Error> {
        let target = match target {
            MetalTextureBatchTarget::Reusable(output) => BatchTarget::Reusable(output),
            MetalTextureBatchTarget::Resizable(output) => BatchTarget::Resizable(output),
        };
        target.decode(
            request,
            session,
            MetalBatchTextureOutput::ensure_rgba8_tiles,
            compute::batch_entry::decode_full_rgb8_batch_into_textures_with_session,
            compute::batch_entry::decode_region_scaled_rgb8_batch_into_textures_with_session,
        )
    }

    /// Decode a full-tile decoder batch into resizable Metal RGBA8 textures.
    pub fn decode_rgb8_decoder_batch_into_resizable_metal_textures_with_session(
        decoders: &[&Decoder<'_>],
        output: &mut MetalBatchTextureOutput,
        session: &MetalBackendSession,
    ) -> Result<Vec<Result<MetalTextureTile, Error>>, Error> {
        Self::decode_rgb8_batch_into_textures_with_session(
            Rgb8MetalBatchRequest {
                source: Rgb8MetalBatchSource::Decoders(decoders),
                op: Rgb8MetalBatchOp::Full,
            },
            MetalTextureBatchTarget::Resizable(output),
            session,
        )
    }

    /// Decode a region-scaled RGB8 JPEG batch into resizable Metal RGBA8 textures.
    pub fn decode_rgb8_region_scaled_batch_into_resizable_metal_textures_with_session(
        inputs: &[&[u8]],
        roi: Rect,
        scale: Downscale,
        output: &mut MetalBatchTextureOutput,
        session: &MetalBackendSession,
    ) -> Result<Vec<Result<MetalTextureTile, Error>>, Error> {
        Self::decode_rgb8_batch_into_textures_with_session(
            Rgb8MetalBatchRequest {
                source: Rgb8MetalBatchSource::Bytes(inputs),
                op: Rgb8MetalBatchOp::RegionScaled { roi, scale },
            },
            MetalTextureBatchTarget::Resizable(output),
            session,
        )
    }
}
