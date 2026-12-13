// SPDX-License-Identifier: MIT OR Apache-2.0

//! Row-oriented decode entry points and component-row routing.

use super::{
    checked_scratch_len, ensure_decodable_rect, jpeg_downscale, scaled_rect_covering, ColorSpace,
    ComponentRowWriter, CroppedWriter, DecodeOutcome, Decoder, Downscale, DownscaleFactor,
    JpegError, ProgressiveRows, Rect, RowSink, ScratchPool, SinkWriter, DEFAULT_SCRATCH,
};

impl Decoder<'_> {
    /// Decode the full image into rows delivered to `sink`.
    ///
    /// DCT-backed and 8-bit lossless color paths emit interleaved RGB8 rows.
    /// Lossless 16-bit grayscale SOF3 emits little-endian Gray16 rows, and
    /// supported lossless 16-bit color SOF3 emits little-endian Rgb16 rows.
    ///
    /// # Errors
    ///
    /// Returns a scan decode error or an error reported by `sink`.
    pub fn decode_rows<S>(&self, sink: &mut S) -> Result<DecodeOutcome, JpegError>
    where
        S: RowSink<u8, Error = JpegError>,
    {
        DEFAULT_SCRATCH.with(|pool| self.decode_rows_with_scratch(&mut pool.borrow_mut(), sink))
    }

    /// [`Self::decode_rows`] with caller-owned scratch. See
    /// [`Self::decode_into_with_scratch`] for the reuse contract.
    ///
    /// # Errors
    ///
    /// Returns a scan decode error or an error reported by `sink`.
    pub fn decode_rows_with_scratch<S>(
        &self,
        pool: &mut ScratchPool,
        sink: &mut S,
    ) -> Result<DecodeOutcome, JpegError>
    where
        S: RowSink<u8, Error = JpegError>,
    {
        if self.lossless_plan.is_some() {
            return self.decode_lossless_rows_with_scratch(pool, sink);
        }
        let width = self.info.dimensions.0 as usize;
        let scratch_bytes = self.prepare_decode_workspace(pool, 0)?;
        let rows = pool.take_sink_rows(width.saturating_mul(3), scratch_bytes)?;
        let mut writer = SinkWriter::new(sink, rows, self.backend);
        let result = self.decode_rgb_with_writer(
            pool,
            &mut writer,
            DownscaleFactor::Full,
            Rect::full(self.info.dimensions),
        );
        pool.restore_sink_rows(writer.into_rows());
        result
    }

    fn decode_lossless_rows_with_scratch<S>(
        &self,
        pool: &mut ScratchPool,
        sink: &mut S,
    ) -> Result<DecodeOutcome, JpegError>
    where
        S: RowSink<u8, Error = JpegError>,
    {
        let plan = self
            .lossless_plan
            .as_ref()
            .ok_or(JpegError::NotImplemented {
                sof: self.info.sof_kind,
            })?;
        if !(1..=7).contains(&plan.predictor) {
            return Err(JpegError::UnsupportedPredictor {
                predictor: plan.predictor,
            });
        }

        let width = self.info.dimensions.0 as usize;
        let scratch_bytes = self.prepare_decode_workspace(pool, 0)?;
        // Samples up to 8 bits stream as bytes; 9- to 16-bit samples as u16.
        match (self.info.color_space, plan.bit_depth > 8) {
            (_, _) if !(2..=16).contains(&plan.bit_depth) => Err(JpegError::UnsupportedBitDepth {
                depth: plan.bit_depth,
            }),
            (ColorSpace::Grayscale, false) => {
                let predictor_len = checked_scratch_len(&[width])?;
                let sink_len = checked_scratch_len(&[width, 3])?;
                let mut rows =
                    pool.prepare_lossless_rows(predictor_len, sink_len, scratch_bytes)?;
                let result = self.decode_lossless_gray8_rows(
                    sink,
                    &mut pool.lossless_curr_row,
                    &mut rows.top_row,
                );
                pool.restore_sink_rows(rows);
                result
            }
            (ColorSpace::Grayscale, true) => {
                let predictor_len = checked_scratch_len(&[width, 2])?;
                let _rows = pool.prepare_lossless_rows(predictor_len, 0, scratch_bytes)?;
                self.decode_lossless_gray16_rows(sink, &mut pool.lossless_curr_row)
            }
            (ColorSpace::Rgb, false) => {
                let predictor_len = checked_scratch_len(&[width, 3])?;
                let _rows = pool.prepare_lossless_rows(predictor_len, 0, scratch_bytes)?;
                self.decode_lossless_color8_rows(
                    sink,
                    &mut pool.lossless_curr_row,
                    None,
                    ColorSpace::Rgb,
                )
            }
            (ColorSpace::YCbCr, false) => {
                let row_len = checked_scratch_len(&[width, 3])?;
                let mut rows = pool.prepare_lossless_rows(row_len, row_len, scratch_bytes)?;
                let result = self.decode_lossless_color8_rows(
                    sink,
                    &mut pool.lossless_curr_row,
                    Some(&mut rows.top_row),
                    ColorSpace::YCbCr,
                );
                pool.restore_sink_rows(rows);
                result
            }
            (ColorSpace::Rgb, true) => {
                let predictor_len = checked_scratch_len(&[width, 6])?;
                let _rows = pool.prepare_lossless_rows(predictor_len, 0, scratch_bytes)?;
                self.decode_lossless_color16_rows(
                    sink,
                    &mut pool.lossless_curr_row,
                    None,
                    ColorSpace::Rgb,
                )
            }
            (ColorSpace::YCbCr, true) => {
                let row_len = checked_scratch_len(&[width, 6])?;
                let mut rows = pool.prepare_lossless_rows(row_len, row_len, scratch_bytes)?;
                let result = self.decode_lossless_color16_rows(
                    sink,
                    &mut pool.lossless_curr_row,
                    Some(&mut rows.top_row),
                    ColorSpace::YCbCr,
                );
                pool.restore_sink_rows(rows);
                result
            }
            _ => Err(JpegError::NotImplemented {
                sof: self.info.sof_kind,
            }),
        }
    }

    /// Decode the full image into component rows.
    ///
    /// # Errors
    ///
    /// Returns a scan decode error or an error reported by `writer`.
    pub fn decode_component_rows_with_scratch<W>(
        &self,
        pool: &mut ScratchPool,
        writer: &mut W,
    ) -> Result<DecodeOutcome, JpegError>
    where
        W: ComponentRowWriter,
    {
        self.decode_region_component_rows_with_scratch(
            pool,
            writer,
            Rect::full(self.info.dimensions),
            Downscale::None,
        )
    }

    /// Decode `roi` into component rows, optionally at a reduced scale.
    ///
    /// # Errors
    ///
    /// Returns an invalid-region or scan error, or an error reported by
    /// `writer`.
    #[expect(
        clippy::mut_mut,
        reason = "`OutputWriter` is implemented for `&mut W`, so the full-frame path lends it the caller's writer"
    )]
    pub fn decode_region_component_rows_with_scratch<W>(
        &self,
        pool: &mut ScratchPool,
        mut writer: &mut W,
        roi: Rect,
        scale: Downscale,
    ) -> Result<DecodeOutcome, JpegError>
    where
        W: ComponentRowWriter,
    {
        ensure_decodable_rect(roi, self.info.dimensions)?;

        let downscale = jpeg_downscale(scale);
        let scaled_roi = scaled_rect_covering(roi, downscale)?;

        if roi == Rect::full(self.info.dimensions) {
            self.decode_with_writer(
                pool,
                &mut writer,
                downscale,
                roi,
                ProgressiveRows::Components,
            )
        } else {
            let (source_x0, source_width) =
                self.source_window_for_output_rect(downscale, scaled_roi);
            let mut cropped = CroppedWriter::new(writer, scaled_roi, source_x0, source_width)?;
            self.decode_with_writer(
                pool,
                &mut cropped,
                downscale,
                roi,
                ProgressiveRows::Components,
            )
        }
    }
}
