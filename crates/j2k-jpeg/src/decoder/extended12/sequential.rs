// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sequential 12-bit routing and grayscale rendering.

use super::super::{
    ensure_decodable_rect, finish_scan, merged_warnings, scaled_rect_covering, BitReader,
    CoefficientBlock, ColorSpace, DecodeOutcome, Decoder, DownscaleFactor, JpegError, Rect,
    SofKind,
};
use super::sampling::{
    extended12_color_layout, extended12_four_component_layout, Extended12ColorSampling,
    Extended12Layout,
};
use super::scaled::{needs_scaled_extended12_route, Extended12Color};
use super::state::decode_extended12_block_pixels;
use super::writers::{
    write_extended12_block_region, Extended12Output, Extended12RgbProjection, Extended12WriteRegion,
};
use crate::color::scaled_sampling::ScaledSampling;
use crate::entropy::sequential::{McuPosition, RestartState};

mod color444;
mod four_component;
mod subsampled;

impl Decoder<'_> {
    pub(in crate::decoder) fn decode_extended12_gray16_into(
        &self,
        out: &mut [u8],
        stride: usize,
    ) -> Result<DecodeOutcome, JpegError> {
        self.decode_extended12_region_into(
            out,
            stride,
            Rect::full(self.info.dimensions),
            DownscaleFactor::Full,
            Extended12Output::Gray16,
        )
    }

    pub(in crate::decoder) fn decode_extended12_gray16_region_into(
        &self,
        out: &mut [u8],
        stride: usize,
        roi: Rect,
    ) -> Result<DecodeOutcome, JpegError> {
        self.decode_extended12_region_into(
            out,
            stride,
            roi,
            DownscaleFactor::Full,
            Extended12Output::Gray16,
        )
    }

    pub(in crate::decoder) fn decode_extended12_gray16_region_scaled_into(
        &self,
        out: &mut [u8],
        stride: usize,
        roi: Rect,
        downscale: DownscaleFactor,
    ) -> Result<DecodeOutcome, JpegError> {
        self.decode_extended12_region_into(out, stride, roi, downscale, Extended12Output::Gray16)
    }

    pub(in crate::decoder) fn decode_extended12_rgb16_into(
        &self,
        out: &mut [u8],
        stride: usize,
    ) -> Result<DecodeOutcome, JpegError> {
        self.decode_extended12_region_into(
            out,
            stride,
            Rect::full(self.info.dimensions),
            DownscaleFactor::Full,
            Extended12Output::Rgb16,
        )
    }

    pub(in crate::decoder) fn decode_extended12_rgb16_region_into(
        &self,
        out: &mut [u8],
        stride: usize,
        roi: Rect,
    ) -> Result<DecodeOutcome, JpegError> {
        self.decode_extended12_region_into(
            out,
            stride,
            roi,
            DownscaleFactor::Full,
            Extended12Output::Rgb16,
        )
    }

    pub(in crate::decoder) fn decode_extended12_rgb16_region_scaled_into(
        &self,
        out: &mut [u8],
        stride: usize,
        roi: Rect,
        downscale: DownscaleFactor,
    ) -> Result<DecodeOutcome, JpegError> {
        self.decode_extended12_region_into(out, stride, roi, downscale, Extended12Output::Rgb16)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the 12-bit sequential pass keeps entropy state, IDCT, color conversion, and row emission in decode order"
    )]
    fn decode_extended12_region_into(
        &self,
        out: &mut [u8],
        stride: usize,
        roi: Rect,
        downscale: DownscaleFactor,
        output: Extended12Output,
    ) -> Result<DecodeOutcome, JpegError> {
        if self.info.sof_kind != SofKind::Extended12 {
            return Err(JpegError::NotImplemented {
                sof: self.info.sof_kind,
            });
        }
        ensure_decodable_rect(roi, self.info.dimensions)?;
        let scaled_route = needs_scaled_extended12_route(
            &ScaledSampling::new(self.plan.sampling, downscale, self.info.dimensions),
            downscale,
        );
        if matches!(output, Extended12Output::Rgb16) {
            match self.info.color_space {
                ColorSpace::Rgb | ColorSpace::YCbCr => {
                    let projection = if self.info.color_space == ColorSpace::Rgb {
                        Extended12RgbProjection::Identity
                    } else {
                        Extended12RgbProjection::YCbCr
                    };
                    let layout = extended12_color_layout(&self.plan, self.info.sof_kind)?;
                    return match layout {
                        Extended12Layout::Direct(Extended12ColorSampling::S444)
                            if !scaled_route =>
                        {
                            self.decode_extended12_color444_region_into(
                                out, stride, roi, downscale, projection,
                            )
                        }
                        Extended12Layout::Direct(sampling) if !scaled_route => self
                            .decode_extended12_color_subsampled_region_into(
                                out, stride, roi, downscale, sampling, projection,
                            ),
                        // Reduced scales, narrow replicated chroma, and layouts
                        // outside 4:4:4/4:2:2/4:2:0 render through planes.
                        Extended12Layout::Direct(_) | Extended12Layout::Planes => self
                            .decode_extended12_scaled_region_into(
                                out,
                                stride,
                                roi,
                                downscale,
                                Extended12Color::Rgb(projection),
                            ),
                    };
                }
                ColorSpace::Cmyk | ColorSpace::Ycck => {
                    let layout = extended12_four_component_layout(&self.plan, self.info.sof_kind)?;
                    return match layout {
                        Extended12Layout::Direct(Extended12ColorSampling::S444)
                            if !scaled_route =>
                        {
                            self.decode_extended12_four_component444_region_into(
                                out, stride, roi, downscale,
                            )
                        }
                        Extended12Layout::Direct(sampling) if !scaled_route => self
                            .decode_extended12_four_component_subsampled_region_into(
                                out, stride, roi, downscale, sampling,
                            ),
                        Extended12Layout::Direct(_) | Extended12Layout::Planes => {
                            let color = Extended12Color::FourComponent(self.info.color_space);
                            self.decode_extended12_scaled_region_into(
                                out, stride, roi, downscale, color,
                            )
                        }
                    };
                }
                ColorSpace::Grayscale => {}
            }
        }
        if self.info.color_space != ColorSpace::Grayscale || self.plan.components.len() != 1 {
            return Err(JpegError::NotImplemented {
                sof: self.info.sof_kind,
            });
        }
        if scaled_route {
            return self.decode_extended12_scaled_region_into(
                out,
                stride,
                roi,
                downscale,
                Extended12Color::Gray(output),
            );
        }

        let output_rect = scaled_rect_covering(roi, downscale)?;
        let scan_bytes = &self.bytes[self.plan.scan_offset..];
        let component = self.plan.resolved_component(0)?;
        let (width, height) = self.info.dimensions;
        let mcu_cols = width.div_ceil(8);
        let mcu_rows = height.div_ceil(8);
        let mut br = BitReader::new(scan_bytes);
        let mut prev_dc = 0i32;
        let mut coeff = CoefficientBlock::default();
        let mut pixels = [0u16; 64];
        let total_mcus = mcu_cols * mcu_rows;
        let mut restart = RestartState::new(self.plan.restart_interval.unwrap_or(0));
        let write_region = Extended12WriteRegion {
            output_rect,
            dimensions: (width, height),
            downscale,
            output,
        };

        for mcu_y in 0..mcu_rows {
            for mcu_x in 0..mcu_cols {
                let current_mcu = mcu_y * mcu_cols + mcu_x;
                if restart.begin_mcu(
                    &mut br,
                    McuPosition {
                        current: current_mcu,
                        total: total_mcus,
                    },
                )? {
                    prev_dc = 0;
                }
                decode_extended12_block_pixels(
                    self.backend,
                    &mut br,
                    component,
                    &mut prev_dc,
                    &mut coeff,
                    &mut pixels,
                )?;
                write_extended12_block_region(
                    out,
                    stride,
                    write_region,
                    (mcu_x * 8, mcu_y * 8),
                    &pixels,
                );
                restart.end_mcu();
            }
        }

        let scan_warnings = finish_scan(&mut br, true)?;
        self.finish_outcome(roi, merged_warnings(&self.warnings, scan_warnings)?)
    }
    fn decode_extended12_color444_blocks<const N: usize>(
        &self,
        roi: Rect,
        downscale: DownscaleFactor,
        mut write_block: impl FnMut(Extended12WriteRegion, (u32, u32), &[[u16; 64]; N]),
    ) -> Result<DecodeOutcome, JpegError> {
        let output_rect = scaled_rect_covering(roi, downscale)?;
        let scan_bytes = &self.bytes[self.plan.scan_offset..];
        let (width, height) = self.info.dimensions;
        let mcu_cols = width.div_ceil(8);
        let mcu_rows = height.div_ceil(8);
        let mut br = BitReader::new(scan_bytes);
        let mut prev_dc = [0i32; N];
        let mut coeffs: [CoefficientBlock; N] =
            core::array::from_fn(|_| CoefficientBlock::default());
        let mut pixels = [[0u16; 64]; N];
        let total_mcus = mcu_cols * mcu_rows;
        let mut restart = RestartState::new(self.plan.restart_interval.unwrap_or(0));
        let write_region = Extended12WriteRegion {
            output_rect,
            dimensions: (width, height),
            downscale,
            output: Extended12Output::Rgb16,
        };

        for mcu_y in 0..mcu_rows {
            for mcu_x in 0..mcu_cols {
                let current_mcu = mcu_y * mcu_cols + mcu_x;
                if restart.begin_mcu(
                    &mut br,
                    McuPosition {
                        current: current_mcu,
                        total: total_mcus,
                    },
                )? {
                    prev_dc.fill(0);
                }
                for component in &self.plan.components {
                    let output_index = component.output_index;
                    let component = self.plan.resolve_component(component)?;
                    decode_extended12_block_pixels(
                        self.backend,
                        &mut br,
                        component,
                        &mut prev_dc[output_index],
                        &mut coeffs[output_index],
                        &mut pixels[output_index],
                    )?;
                }
                write_block(write_region, (mcu_x * 8, mcu_y * 8), &pixels);
                restart.end_mcu();
            }
        }

        let scan_warnings = finish_scan(&mut br, true)?;
        self.finish_outcome(roi, merged_warnings(&self.warnings, scan_warnings)?)
    }
}
