// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct sequential 12-bit 4:4:4 rendering.

use super::super::super::{DecodeOutcome, Decoder, DownscaleFactor, JpegError, Rect};
use super::super::sampling::validate_extended12_color444_plan;
use super::super::writers::{write_extended12_rgb_block_region, Extended12RgbProjection};

impl Decoder<'_> {
    pub(super) fn decode_extended12_color444_region_into(
        &self,
        out: &mut [u8],
        stride: usize,
        roi: Rect,
        downscale: DownscaleFactor,
        projection: Extended12RgbProjection,
    ) -> Result<DecodeOutcome, JpegError> {
        validate_extended12_color444_plan(&self.plan, self.info.sof_kind)?;

        self.decode_extended12_color444_blocks::<3>(roi, downscale, |region, origin, pixels| {
            write_extended12_rgb_block_region(out, stride, region, projection, origin, pixels);
        })
    }
}
