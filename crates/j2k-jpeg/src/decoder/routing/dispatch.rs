// SPDX-License-Identifier: MIT OR Apache-2.0

//! Output-format dispatch after routing has validated geometry and scratch.

use super::super::{
    output_format_from_parts, scaled_rect_covering, CroppedWriter, DecodeOutcome, Decoder,
    Downscale, DownscaleFactor, FastRgbRequest, Gray8Writer, JpegError, OutputFormat, PixelFormat,
    ProgressiveRows, Rect, Rgb8Writer, Rgba8Writer, ScratchPool, SofKind,
};
use crate::adapter::JpegFastPacketFamily;
use crate::allocation::checked_add_allocation_bytes;
use crate::entropy::sequential::{baseline_decode_rows, sequential_mcu_grid};
use core::ops::Range;

pub(super) struct OutputRoute<'a> {
    pub(super) pool: &'a mut ScratchPool,
    pub(super) out: &'a mut [u8],
    pub(super) stride: usize,
    pub(super) fmt: OutputFormat,
    pub(super) source_roi: Rect,
    pub(super) output_rect: Rect,
    pub(super) downscale: DownscaleFactor,
    pub(super) external_live_bytes: usize,
}

impl Decoder<'_> {
    pub(super) fn dispatch_full_output(
        &self,
        request: OutputRoute<'_>,
    ) -> Result<DecodeOutcome, JpegError> {
        let OutputRoute {
            pool,
            out,
            stride,
            fmt,
            source_roi,
            output_rect,
            downscale,
            external_live_bytes,
        } = request;
        match fmt {
            OutputFormat::Rgb8 | OutputFormat::Rgb8Scaled { .. } => {
                let mut writer =
                    Rgb8Writer::new_with_backend(out, stride, output_rect.w, self.backend);
                self.decode_rgb_with_writer(pool, &mut writer, downscale, source_roi)
            }
            OutputFormat::Rgba8 { alpha } | OutputFormat::Rgba8Scaled { alpha, .. } => {
                let mut writer =
                    Rgba8Writer::new_with_backend(out, stride, output_rect.w, alpha, self.backend);
                self.decode_rgb_with_writer(pool, &mut writer, downscale, source_roi)
            }
            OutputFormat::Gray8 | OutputFormat::Gray8Scaled { .. } => {
                let mut writer = Gray8Writer::new(out, stride, output_rect.w);
                self.decode_with_writer(
                    pool,
                    &mut writer,
                    downscale,
                    source_roi,
                    ProgressiveRows::Luma,
                )
            }
            OutputFormat::Gray16 | OutputFormat::Gray16Scaled { .. }
                if self.progressive_plan.is_some() =>
            {
                self.decode_progressive12_gray16_region_scaled_into(
                    out, stride, source_roi, downscale,
                )
            }
            OutputFormat::Gray16 => self.decode_extended12_gray16_into(out, stride),
            OutputFormat::Gray16Scaled { .. } => {
                self.decode_extended12_gray16_region_scaled_into(out, stride, source_roi, downscale)
            }
            OutputFormat::Rgb16 | OutputFormat::Rgb16Scaled { .. }
                if self.progressive_plan.is_some() =>
            {
                self.decode_progressive12_rgb16_region_scaled_into(
                    out, stride, source_roi, downscale,
                )
            }
            OutputFormat::Rgb16 => self.decode_extended12_rgb16_into(out, stride),
            OutputFormat::Rgb16Scaled { .. } => {
                self.decode_extended12_rgb16_region_scaled_into(out, stride, source_roi, downscale)
            }
            OutputFormat::Rgba16 { alpha } | OutputFormat::Rgba16Scaled { alpha, .. }
                if matches!(
                    self.info.sof_kind,
                    SofKind::Extended12 | SofKind::Progressive12
                ) =>
            {
                self.decode_12bit_rgba16_region_scaled_into(
                    out,
                    stride,
                    source_roi,
                    downscale,
                    alpha,
                    external_live_bytes,
                )
            }
            OutputFormat::Rgba16 { .. } | OutputFormat::Rgba16Scaled { .. } => {
                Err(JpegError::NotImplemented {
                    sof: self.info.sof_kind,
                })
            }
        }
    }

    pub(super) fn dispatch_region_output(
        &self,
        request: OutputRoute<'_>,
    ) -> Result<DecodeOutcome, JpegError> {
        match request.fmt {
            OutputFormat::Rgb8 | OutputFormat::Rgb8Scaled { .. } => {
                self.decode_region_rgb8(request)
            }
            OutputFormat::Rgba8 { alpha } | OutputFormat::Rgba8Scaled { alpha, .. } => {
                let OutputRoute {
                    pool,
                    out,
                    stride,
                    source_roi,
                    output_rect,
                    downscale,
                    ..
                } = request;
                let base =
                    Rgba8Writer::new_with_backend(out, stride, output_rect.w, alpha, self.backend);
                let (source_x0, source_width) =
                    self.source_window_for_output_rect(downscale, output_rect);
                let mut writer = CroppedWriter::new(base, output_rect, source_x0, source_width)?;
                self.decode_with_writer(
                    pool,
                    &mut writer,
                    downscale,
                    source_roi,
                    ProgressiveRows::Components,
                )
            }
            OutputFormat::Gray8 | OutputFormat::Gray8Scaled { .. } => {
                let OutputRoute {
                    pool,
                    out,
                    stride,
                    source_roi,
                    output_rect,
                    downscale,
                    ..
                } = request;
                let base = Gray8Writer::new(out, stride, output_rect.w);
                let (source_x0, source_width) =
                    self.source_window_for_output_rect(downscale, output_rect);
                let mut writer = CroppedWriter::new(base, output_rect, source_x0, source_width)?;
                self.decode_with_writer(
                    pool,
                    &mut writer,
                    downscale,
                    source_roi,
                    ProgressiveRows::Luma,
                )
            }
            OutputFormat::Gray16 | OutputFormat::Gray16Scaled { .. } => {
                self.decode_region_gray16(request)
            }
            OutputFormat::Rgb16 | OutputFormat::Rgb16Scaled { .. } => {
                self.decode_region_rgb16(request)
            }
            OutputFormat::Rgba16 { alpha } | OutputFormat::Rgba16Scaled { alpha, .. }
                if matches!(
                    self.info.sof_kind,
                    SofKind::Extended12 | SofKind::Progressive12
                ) =>
            {
                self.decode_12bit_rgba16_region_scaled_into(
                    request.out,
                    request.stride,
                    request.source_roi,
                    request.downscale,
                    alpha,
                    request.external_live_bytes,
                )
            }
            OutputFormat::Rgba16 { .. } | OutputFormat::Rgba16Scaled { .. } => {
                Err(JpegError::NotImplemented {
                    sof: self.info.sof_kind,
                })
            }
        }
    }

    fn decode_region_gray16(&self, request: OutputRoute<'_>) -> Result<DecodeOutcome, JpegError> {
        let OutputRoute {
            out,
            stride,
            fmt,
            source_roi,
            downscale,
            ..
        } = request;
        if self.progressive_plan.is_some() {
            return self.decode_progressive12_gray16_region_scaled_into(
                out, stride, source_roi, downscale,
            );
        }
        match fmt {
            OutputFormat::Gray16 => {
                self.decode_extended12_gray16_region_into(out, stride, source_roi)
            }
            OutputFormat::Gray16Scaled { .. } => {
                self.decode_extended12_gray16_region_scaled_into(out, stride, source_roi, downscale)
            }
            _ => Err(JpegError::InternalInvariant {
                reason: "non-gray output reached gray region dispatch",
            }),
        }
    }

    fn decode_region_rgb16(&self, request: OutputRoute<'_>) -> Result<DecodeOutcome, JpegError> {
        let OutputRoute {
            out,
            stride,
            fmt,
            source_roi,
            downscale,
            ..
        } = request;
        if self.progressive_plan.is_some() {
            return self
                .decode_progressive12_rgb16_region_scaled_into(out, stride, source_roi, downscale);
        }
        match fmt {
            OutputFormat::Rgb16 => {
                self.decode_extended12_rgb16_region_into(out, stride, source_roi)
            }
            OutputFormat::Rgb16Scaled { .. } => {
                self.decode_extended12_rgb16_region_scaled_into(out, stride, source_roi, downscale)
            }
            _ => Err(JpegError::InternalInvariant {
                reason: "non-RGB output reached RGB region dispatch",
            }),
        }
    }

    fn decode_region_rgb8(&self, request: OutputRoute<'_>) -> Result<DecodeOutcome, JpegError> {
        let OutputRoute {
            pool,
            out,
            stride,
            fmt,
            source_roi,
            output_rect,
            downscale,
            external_live_bytes,
        } = request;
        if let Some(family) = self.region_fast_rgb8_family(fmt, downscale) {
            let mut writer = Rgb8Writer::new_with_backend(out, stride, output_rect.w, self.backend);
            let scan_bytes = &self.bytes[self.plan.scan_offset..];
            let checkpoint = self.checkpoint_for_mcu(
                scan_bytes,
                family.first_decode_mcu(&self.plan, source_roi),
                checked_add_allocation_bytes(external_live_bytes, pool.retained_bytes())?,
            )?;
            let scan_warnings = family.decode(
                &self.plan,
                self.backend,
                scan_bytes,
                pool,
                &mut writer,
                FastRgbRequest {
                    roi: source_roi,
                    checkpoint: checkpoint.as_ref(),
                },
            )?;
            return self.finish_scan(source_roi, downscale, None, scan_warnings);
        }
        // Scaled 4:2:0 takes the generic route: libjpeg-turbo decodes its
        // chroma with a larger reduced IDCT, so no 4:2:0 upsampling remains.
        let base = Rgb8Writer::new_with_backend(out, stride, output_rect.w, self.backend);
        let (source_x0, source_width) = self.source_window_for_output_rect(downscale, output_rect);
        let mut writer = CroppedWriter::new(base, output_rect, source_x0, source_width)?;
        self.decode_rgb_with_writer(pool, &mut writer, downscale, source_roi)
    }

    /// The fast RGB route a region decode into `fmt` at `downscale` takes.
    fn region_fast_rgb8_family(
        &self,
        fmt: OutputFormat,
        downscale: DownscaleFactor,
    ) -> Option<JpegFastPacketFamily> {
        self.plan.fast_shape_family().filter(|_| {
            fmt == OutputFormat::Rgb8
                && downscale == DownscaleFactor::Full
                && self.progressive_plan.is_none()
        })
    }

    /// The fast RGB route an interleaved-RGB decode of `decoded` at
    /// `downscale` streams the whole scan through: a partial 4:2:0 decode
    /// streams it through the cropping writer; other fast shapes need a whole
    /// image.
    pub(in crate::decoder) fn whole_scan_fast_rgb_family(
        &self,
        downscale: DownscaleFactor,
        decoded: Rect,
    ) -> Option<JpegFastPacketFamily> {
        self.plan.fast_shape_family().filter(|&family| {
            downscale == DownscaleFactor::Full
                && (family == JpegFastPacketFamily::Fast420
                    || decoded == Rect::full(self.info.dimensions))
        })
    }

    /// The MCU rows CPU decode of `source_roi` into `fmt` at `scale` reads.
    ///
    /// For single-scan 8-bit sequential frames these are the rows the route
    /// the request takes reads, entered at the decoder's resume point for the
    /// first of them; a decode whose rows reach the last also checks the end
    /// of the scan. `None` for other frames, whose decodes read every scan in
    /// full.
    pub(crate) fn sequential_decode_rows(
        &self,
        fmt: PixelFormat,
        scale: Downscale,
        source_roi: Rect,
    ) -> Result<Option<Range<u32>>, JpegError> {
        if !matches!(self.info.sof_kind, SofKind::Baseline8 | SofKind::Extended8)
            || self.progressive_plan.is_some()
        {
            return Ok(None);
        }
        let (_, mcu_rows) = sequential_mcu_grid(&self.plan);
        if source_roi == Rect::full(self.info.dimensions) {
            return Ok(Some(0..mcu_rows));
        }
        let fmt = output_format_from_parts(self.info.sof_kind, fmt, scale)?;
        let downscale = fmt.downscale();
        let output_rect = scaled_rect_covering(source_roi, downscale)?;
        // The routes `dispatch_region_output` sends each format down.
        let rows = match fmt {
            OutputFormat::Rgb8 | OutputFormat::Rgb8Scaled { .. } => {
                if let Some(family) = self.region_fast_rgb8_family(fmt, downscale) {
                    family.decode_rows(&self.plan, source_roi)
                } else if self
                    .whole_scan_fast_rgb_family(downscale, source_roi)
                    .is_some()
                {
                    0..mcu_rows
                } else {
                    baseline_decode_rows(&self.plan, downscale, output_rect, true)
                }
            }
            OutputFormat::Rgba8 { .. }
            | OutputFormat::Rgba8Scaled { .. }
            | OutputFormat::Gray8
            | OutputFormat::Gray8Scaled { .. } => {
                baseline_decode_rows(&self.plan, downscale, output_rect, false)
            }
            OutputFormat::Gray16
            | OutputFormat::Gray16Scaled { .. }
            | OutputFormat::Rgb16
            | OutputFormat::Rgb16Scaled { .. }
            | OutputFormat::Rgba16 { .. }
            | OutputFormat::Rgba16Scaled { .. } => return Ok(None),
        };
        Ok(Some(rows))
    }
}
