// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sequential 12-bit CMYK and YCCK rendering.

use super::super::super::{
    merged_warnings, scaled_rect_covering, DecodeOutcome, Decoder, DownscaleFactor, JpegError, Rect,
};
use super::super::planes::decode_extended12_planes;
use super::super::sampling::{
    extended12_four_component_sampling, validate_extended12_four_component444_plan,
    Extended12ColorSampling,
};
use super::super::writers::{
    write_extended12_four_component_block_region, write_extended12_four_component_planes_region,
    Extended12Output, Extended12WriteRegion,
};

impl Decoder<'_> {
    pub(super) fn decode_extended12_four_component444_region_into(
        &self,
        out: &mut [u8],
        stride: usize,
        roi: Rect,
        downscale: DownscaleFactor,
    ) -> Result<DecodeOutcome, JpegError> {
        validate_extended12_four_component444_plan(&self.plan, self.info.sof_kind)?;

        self.decode_extended12_color444_blocks::<4>(roi, downscale, |region, origin, pixels| {
            write_extended12_four_component_block_region(
                out,
                stride,
                region,
                self.info.color_space,
                origin,
                pixels,
            );
        })
    }

    pub(super) fn decode_extended12_four_component_subsampled_region_into(
        &self,
        out: &mut [u8],
        stride: usize,
        roi: Rect,
        downscale: DownscaleFactor,
        sampling: Extended12ColorSampling,
    ) -> Result<DecodeOutcome, JpegError> {
        debug_assert!(matches!(
            sampling,
            Extended12ColorSampling::S422 | Extended12ColorSampling::S420
        ));
        if extended12_four_component_sampling(&self.plan, self.info.sof_kind)? != sampling {
            return Err(JpegError::NotImplemented {
                sof: self.info.sof_kind,
            });
        }

        let output_rect = scaled_rect_covering(roi, downscale)?;
        let scan_bytes = &self.bytes[self.plan.scan_offset..];
        let (planes, scan_warnings) = decode_extended12_planes::<4>(
            self.backend,
            &self.plan,
            scan_bytes,
            self.info.sof_kind,
        )?;
        write_extended12_four_component_planes_region(
            out,
            stride,
            Extended12WriteRegion {
                output_rect,
                dimensions: self.info.dimensions,
                downscale,
                output: Extended12Output::Rgb16,
            },
            self.info.color_space,
            sampling,
            &planes,
        );

        self.finish_outcome(roi, merged_warnings(&self.warnings, scan_warnings)?)
    }
}
