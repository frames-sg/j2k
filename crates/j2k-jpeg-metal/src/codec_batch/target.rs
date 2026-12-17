// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared preparation and submission for caller-owned RGB8 batch destinations.

use super::{Rgb8MetalBatchOp, Rgb8MetalBatchRequest, Rgb8MetalBatchSource};
use crate::{
    batch::QueuedRequest, resident_batch::report_required_output_dimensions, Codec, Error,
    MetalBackendSession,
};

pub(super) enum BatchTarget<'a, Output> {
    Reusable(&'a Output),
    Resizable(&'a mut Output),
}

type EnsureTiles<Output> =
    fn(&mut Output, &MetalBackendSession, (u32, u32), usize) -> Result<(), Error>;
type Submit<Output, Tile> = fn(
    &[QueuedRequest],
    &Output,
    &MetalBackendSession,
) -> Result<Option<Vec<Result<Tile, Error>>>, Error>;

impl<Output> BatchTarget<'_, Output> {
    pub(super) fn decode<Tile>(
        self,
        request: Rgb8MetalBatchRequest<'_, '_>,
        session: &MetalBackendSession,
        unsupported_reason: &'static str,
        ensure_tiles: EnsureTiles<Output>,
        full: Submit<Output, Tile>,
        region_scaled: Submit<Output, Tile>,
    ) -> Result<Vec<Result<Tile, Error>>, Error> {
        if request.source.is_empty() {
            return Ok(Vec::new());
        }
        let plan = Codec::plan_rgb8_metal_batch(request.source, request.op)?;
        let output = match self {
            Self::Reusable(output) => output,
            Self::Resizable(output) => {
                let dimensions = match request.source {
                    Rgb8MetalBatchSource::Bytes(_) => plan.output_dimensions,
                    Rgb8MetalBatchSource::Decoders(decoders) => {
                        let report = Codec::inspect_rgb8_decoder_batch_metal_output(
                            decoders,
                            Codec::rgb8_batch_jpeg_decode_op(request.op),
                        );
                        report_required_output_dimensions(&report)?
                    }
                };
                let Some(dimensions) = dimensions else {
                    return Ok(Vec::new());
                };
                ensure_tiles(output, session, dimensions, plan.requests.len())?;
                output
            }
        };
        let submit = match request.op {
            Rgb8MetalBatchOp::Full => full,
            Rgb8MetalBatchOp::Scaled(_) | Rgb8MetalBatchOp::RegionScaled { .. } => region_scaled,
        };
        submit(&plan.requests, output, session)?.ok_or_else(|| {
            Error::capability_rejected(j2k_core::CapabilityRejection::unsupported_operation(
                unsupported_reason,
            ))
        })
    }
}
