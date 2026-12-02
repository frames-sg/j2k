// SPDX-License-Identifier: MIT OR Apache-2.0

//! Batch decode sequential output must match parallel output byte-for-byte
//! across a worker pool. Validates the tile primitive under
//! `std::thread::scope`.

use fixtures::{
    cmyk_16x16_420_jpeg, cmyk_16x8_422_jpeg, cmyk_8x8_jpeg, extended_12bit_cmyk_16x16_420_jpeg,
    extended_12bit_cmyk_16x8_422_jpeg, extended_12bit_cmyk_420_restart_32x16_jpeg,
    extended_12bit_cmyk_422_restart_32x8_jpeg, extended_12bit_cmyk_8x8_jpeg,
    extended_12bit_cmyk_restart_16x8_jpeg, extended_12bit_rgb_32x32_rgb16,
    extended_12bit_rgb_32x8_rgb16, extended_12bit_rgb_420_32x32_jpeg,
    extended_12bit_rgb_422_32x8_jpeg, extended_12bit_rgb_8x8_jpeg, extended_12bit_rgb_8x8_rgb16,
    extended_12bit_ycbcr_420_32x32_jpeg, extended_12bit_ycbcr_420_32x32_rgb16,
    extended_12bit_ycbcr_420_restart_32x32_jpeg, extended_12bit_ycbcr_420_restart_32x32_rgb16,
    extended_12bit_ycbcr_422_32x8_jpeg, extended_12bit_ycbcr_422_32x8_rgb16,
    extended_12bit_ycbcr_8x8_jpeg, extended_12bit_ycbcr_8x8_rgb16,
    extended_12bit_ycck_16x16_420_jpeg, extended_12bit_ycck_16x8_422_jpeg,
    extended_12bit_ycck_420_restart_32x16_jpeg, extended_12bit_ycck_422_restart_32x8_jpeg,
    extended_12bit_ycck_8x8_jpeg, extended_12bit_ycck_restart_16x8_jpeg,
    four_component_12bit_16x16_rgb16, four_component_12bit_16x8_rgb16,
    four_component_12bit_32x16_rgb16, four_component_12bit_32x8_rgb16,
    four_component_12bit_8x8_rgb16, four_component_16x16_rgb, four_component_16x8_rgb,
    four_component_8x8_rgb, lossless_predictor_rgb_16bit_3x3_jpeg,
    lossless_predictor_ycbcr_16bit_3x3_jpeg, lossless_predictor_ycbcr_3x3_jpeg,
    lossless_restart_predictor_rgb_16bit_3x3_jpeg, lossless_restart_predictor_ycbcr_16bit_3x3_jpeg,
    lossless_restart_predictor_ycbcr_3x3_jpeg, lossless_rgb_16bit_420_4x4_jpeg,
    lossless_rgb_16bit_420_4x4_rgb16, lossless_rgb_16bit_420_restart_4x4_jpeg,
    lossless_rgb_16bit_422_4x2_jpeg, lossless_rgb_16bit_422_4x2_rgb16,
    lossless_rgb_16bit_422_restart_4x2_jpeg, lossless_rgb_8bit_420_4x4_jpeg,
    lossless_rgb_8bit_420_4x4_rgb8, lossless_rgb_8bit_420_restart_4x4_jpeg,
    lossless_rgb_8bit_422_4x2_jpeg, lossless_rgb_8bit_422_4x2_rgb8,
    lossless_rgb_8bit_422_restart_4x2_jpeg, lossless_ycbcr_16bit_3x3_rgb16,
    lossless_ycbcr_16bit_420_4x4_jpeg, lossless_ycbcr_16bit_420_4x4_rgb16,
    lossless_ycbcr_16bit_420_restart_4x4_jpeg, lossless_ycbcr_16bit_422_4x2_jpeg,
    lossless_ycbcr_16bit_422_4x2_rgb16, lossless_ycbcr_16bit_422_restart_4x2_jpeg,
    lossless_ycbcr_3x3_rgb8, lossless_ycbcr_8bit_420_4x4_jpeg, lossless_ycbcr_8bit_420_4x4_rgb8,
    lossless_ycbcr_8bit_420_restart_4x4_jpeg, lossless_ycbcr_8bit_422_4x2_jpeg,
    lossless_ycbcr_8bit_422_4x2_rgb8, lossless_ycbcr_8bit_422_restart_4x2_jpeg,
    progressive_12bit_cmyk_16x16_420_jpeg, progressive_12bit_cmyk_16x8_422_jpeg,
    progressive_12bit_cmyk_420_restart_32x16_jpeg, progressive_12bit_cmyk_422_restart_32x8_jpeg,
    progressive_12bit_cmyk_8x8_jpeg, progressive_12bit_cmyk_restart_16x8_jpeg,
    progressive_12bit_grayscale_8x8_jpeg, progressive_12bit_rgb_420_32x32_jpeg,
    progressive_12bit_rgb_422_32x8_jpeg, progressive_12bit_rgb_8x8_jpeg,
    progressive_12bit_ycbcr_420_32x32_jpeg, progressive_12bit_ycbcr_422_32x8_jpeg,
    progressive_12bit_ycbcr_8x8_jpeg, progressive_12bit_ycck_16x16_420_jpeg,
    progressive_12bit_ycck_16x8_422_jpeg, progressive_12bit_ycck_420_restart_32x16_jpeg,
    progressive_12bit_ycck_422_restart_32x8_jpeg, progressive_12bit_ycck_8x8_jpeg,
    progressive_12bit_ycck_restart_16x8_jpeg, progressive_8x8_jpeg, ycck_16x16_420_jpeg,
    ycck_16x8_422_jpeg, ycck_8x8_jpeg, LOSSLESS_RGB_16BIT_3X3_PIXELS,
};
use j2k_jpeg::{
    decode_prepared_jpeg_tiles_rgb8, decode_tile_into_in_context,
    decode_tile_into_in_context_with_options, decode_tile_region_scaled_into_in_context,
    decode_tiles_into, decode_tiles_into_with_options, decode_tiles_region_scaled_into,
    decode_tiles_scaled_into, decode_tiles_scaled_into_with_options, encode_jpeg_baseline,
    find_scan_ranges, prepare_tiff_jpeg_tile, BatchLayout, ColorTransform, DecodeOptions, Decoder,
    DecoderContext, Downscale, JpegBatchDecoder, JpegBatchInput, JpegBatchSession,
    JpegEncodeOptions, JpegError, JpegOutputBuffer, JpegSamples, JpegSubsampling,
    JpegTilePrepareOptions, JpegView, PixelFormat, PreparedJpeg, PreparedJpegTileJob, Rect,
    RowSink, ScratchPool, TileBatchOptions, TileDecodeJob, TileRegionScaledDecodeJob,
    TileScaledDecodeJob,
};
use j2k_test_support as fixtures;
use j2k_test_support::{
    rgb16le_to_rgba16le, rgb8_to_rgba8, u16_samples_to_le_bytes, JPEG_BASELINE_420_16X16,
};
use std::num::NonZeroUsize;
use std::thread;

const BASELINE_420: &[u8] = JPEG_BASELINE_420_16X16;

const BATCH_SIZE: usize = 100;

#[derive(Default)]
struct CollectRows {
    rows: Vec<u8>,
}

impl RowSink<u8> for CollectRows {
    type Error = j2k_jpeg::JpegError;

    fn write_row(&mut self, _y: u32, row: &[u8]) -> Result<(), j2k_jpeg::JpegError> {
        self.rows.extend_from_slice(row);
        Ok(())
    }
}

fn decode_tile_bytes(bytes: &[u8], ctx: &mut DecoderContext, pool: &mut ScratchPool) -> Vec<u8> {
    let mut sink = CollectRows::default();
    let view = JpegView::parse(bytes).expect("fixture view");
    let decoder = Decoder::from_view_in_context(view, ctx).expect("fixture decoder");
    decoder
        .decode_rows_with_scratch(pool, &mut sink)
        .expect("decode rows with shared state");
    sink.rows
}

fn decode_tile_rgb8_reference(bytes: &[u8]) -> (Vec<u8>, usize) {
    let dec = Decoder::new(bytes).expect("fixture decoder");
    let (width, height) = dec.info().dimensions;
    let stride = width as usize * 3;
    let mut out = vec![0u8; stride * height as usize];
    dec.decode_into(&mut out, stride, PixelFormat::Rgb8)
        .expect("fixture decode_into");
    (out, stride)
}

fn scaled_rect(rect: Rect, scale: Downscale) -> Rect {
    let denom = scale.denominator();
    Rect {
        x: rect.x / denom,
        y: rect.y / denom,
        w: (rect.x + rect.w).div_ceil(denom) - rect.x / denom,
        h: (rect.y + rect.h).div_ceil(denom) - rect.y / denom,
    }
}

fn scaled_dims((width, height): (u32, u32), scale: Downscale) -> (u32, u32) {
    let denom = scale.denominator();
    (width.div_ceil(denom), height.div_ceil(denom))
}

fn assert_session_batch_decode(
    session: &mut JpegBatchSession,
    input: &[u8],
    fmt: PixelFormat,
    stride: usize,
    expected: &[u8],
    context: &str,
) {
    let mut outputs = vec![vec![0u8; expected.len()], vec![0u8; expected.len()]];
    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_into(&mut jobs, fmt)
            .unwrap_or_else(|err| panic!("{context}: {err}"))
    };

    assert_eq!(outcomes.len(), outputs.len(), "{context}");
    for output in outputs {
        assert_eq!(output, expected, "{context}");
    }
}

struct SessionDecodeCase {
    label: &'static str,
    input: Vec<u8>,
    expected: Vec<u8>,
    width: usize,
    format: PixelFormat,
}

impl SessionDecodeCase {
    fn new(
        label: &'static str,
        input: Vec<u8>,
        expected: Vec<u8>,
        width: usize,
        format: PixelFormat,
    ) -> Self {
        Self {
            label,
            input,
            expected,
            width,
            format,
        }
    }
}

fn assert_session_batch_cases(cases: impl IntoIterator<Item = SessionDecodeCase>) {
    let mut session = JpegBatchSession::new(TileBatchOptions {
        workers: NonZeroUsize::new(2),
    });
    for case in cases {
        let stride = case.width * case.format.bytes_per_pixel();
        assert_session_batch_decode(
            &mut session,
            &case.input,
            case.format,
            stride,
            &case.expected,
            case.label,
        );
    }
}

#[test]
fn prepared_jpeg_batch_decode_returns_ordered_per_tile_results() {
    let (expected, stride) = decode_tile_rgb8_reference(BASELINE_420);
    let prepared_a = prepare_tiff_jpeg_tile(BASELINE_420, None, JpegTilePrepareOptions::default())
        .expect("prepared A");
    let prepared_c = prepare_tiff_jpeg_tile(BASELINE_420, None, JpegTilePrepareOptions::default())
        .expect("prepared C");
    let mut out_a = vec![0u8; expected.len()];
    let mut out_bad = vec![0u8; expected.len()];
    let mut out_c = vec![0u8; expected.len()];

    let results = {
        let mut jobs = vec![
            PreparedJpegTileJob {
                input: prepared_a,
                out: out_a.as_mut_slice(),
                stride,
                options: DecodeOptions::default(),
            },
            PreparedJpegTileJob {
                input: PreparedJpeg::Borrowed(&[]),
                out: out_bad.as_mut_slice(),
                stride,
                options: DecodeOptions::default(),
            },
            PreparedJpegTileJob {
                input: prepared_c,
                out: out_c.as_mut_slice(),
                stride,
                options: DecodeOptions::default(),
            },
        ];
        decode_prepared_jpeg_tiles_rgb8(&mut jobs).expect("prepared batch infrastructure")
    };

    assert_eq!(results.len(), 3);
    assert!(results[0].is_ok());
    assert!(matches!(results[1], Err(JpegError::Truncated { .. })));
    assert!(results[2].is_ok());
    assert_eq!(
        results[0].as_ref().expect("first result").dimensions,
        (16, 16)
    );
    assert_eq!(
        results[2].as_ref().expect("third result").dimensions,
        (16, 16)
    );
    assert_eq!(out_a, expected);
    assert_eq!(out_c, expected);
}

#[test]
fn prepared_jpeg_batch_decode_applies_per_job_decode_options() {
    let prepared_rgb =
        prepare_tiff_jpeg_tile(BASELINE_420, None, JpegTilePrepareOptions::default())
            .expect("prepared RGB");
    let prepared_ycbcr =
        prepare_tiff_jpeg_tile(BASELINE_420, None, JpegTilePrepareOptions::default())
            .expect("prepared YCbCr");
    let stride = 16 * 3;
    let mut expected_rgb = vec![0u8; stride * 16];
    let mut expected_ycbcr = vec![0u8; stride * 16];
    let mut ctx = DecoderContext::new();
    let mut pool = ScratchPool::new();
    decode_tile_into_in_context_with_options(
        BASELINE_420,
        &mut ctx,
        &mut pool,
        &mut expected_rgb,
        stride,
        PixelFormat::Rgb8,
        DecodeOptions::default().with_color_transform(ColorTransform::ForceRgb),
    )
    .expect("force RGB reference");
    decode_tile_into_in_context_with_options(
        BASELINE_420,
        &mut ctx,
        &mut pool,
        &mut expected_ycbcr,
        stride,
        PixelFormat::Rgb8,
        DecodeOptions::default().with_color_transform(ColorTransform::ForceYCbCr),
    )
    .expect("force YCbCr reference");
    assert_ne!(expected_rgb, expected_ycbcr);

    let mut out_rgb = vec![0u8; expected_rgb.len()];
    let mut out_ycbcr = vec![0u8; expected_ycbcr.len()];
    {
        let mut jobs = vec![
            PreparedJpegTileJob {
                input: prepared_rgb,
                out: out_rgb.as_mut_slice(),
                stride,
                options: DecodeOptions::default().with_color_transform(ColorTransform::ForceRgb),
            },
            PreparedJpegTileJob {
                input: prepared_ycbcr,
                out: out_ycbcr.as_mut_slice(),
                stride,
                options: DecodeOptions::default().with_color_transform(ColorTransform::ForceYCbCr),
            },
        ];
        let results =
            decode_prepared_jpeg_tiles_rgb8(&mut jobs).expect("prepared batch infrastructure");
        assert!(results.iter().all(Result::is_ok));
    }

    assert_eq!(out_rgb, expected_rgb);
    assert_eq!(out_ycbcr, expected_ycbcr);
}

#[test]
fn production_batch_decode_empty_input_succeeds() {
    let mut jobs: Vec<TileDecodeJob<'_, '_>> = Vec::new();

    let outcomes = decode_tiles_into(&mut jobs, PixelFormat::Rgb8, TileBatchOptions::default())
        .expect("empty batch succeeds");

    assert!(outcomes.is_empty(), "{outcomes:?}");
}

#[test]
fn production_batch_decode_worker_one_matches_single_tile_decode() {
    let (expected, stride) = decode_tile_rgb8_reference(BASELINE_420);
    let mut actual = vec![0u8; expected.len()];
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(1),
    };

    let outcomes = {
        let mut jobs = vec![TileDecodeJob {
            input: BASELINE_420,
            out: actual.as_mut_slice(),
            stride,
        }];
        decode_tiles_into(&mut jobs, PixelFormat::Rgb8, options).expect("batch decode")
    };

    assert_eq!(outcomes.len(), 1);
    assert_eq!(actual, expected);
}

#[test]
fn production_batch_decode_progressive8_matches_single_tile_decode() {
    let bytes = progressive_8x8_jpeg();
    let (expected, stride) = decode_tile_rgb8_reference(&bytes);
    let mut actual = vec![0u8; expected.len()];

    let outcomes = {
        let mut jobs = vec![TileDecodeJob {
            input: &bytes,
            out: actual.as_mut_slice(),
            stride,
        }];
        decode_tiles_into(
            &mut jobs,
            PixelFormat::Rgb8,
            TileBatchOptions {
                workers: NonZeroUsize::new(1),
            },
        )
        .expect("progressive batch decode")
    };

    assert_eq!(outcomes.len(), 1);
    assert_eq!(actual, expected);
}

#[test]
fn session_batch_scaled_and_region_scaled_progressive8_matches_single_tile_decode() {
    let bytes = progressive_8x8_jpeg();
    let dec = Decoder::new(&bytes).expect("progressive decoder");
    let scale = Downscale::Half;
    let roi = Rect {
        x: 1,
        y: 1,
        w: 6,
        h: 6,
    };
    let scaled_full = scaled_dims(dec.info().dimensions, scale);
    let scaled_roi = scaled_rect(roi, scale);
    let scaled_stride = scaled_full.0 as usize * 3;
    let region_stride = scaled_roi.w as usize * 3;
    let mut expected_scaled = vec![0u8; scaled_stride * scaled_full.1 as usize];
    let mut expected_region = vec![0u8; region_stride * scaled_roi.h as usize];
    dec.decode_scaled_into(
        &mut expected_scaled,
        scaled_stride,
        PixelFormat::Rgb8,
        scale,
    )
    .expect("progressive scaled reference");
    dec.decode_region_scaled_into(
        &mut expected_region,
        region_stride,
        PixelFormat::Rgb8,
        roi,
        scale,
    )
    .expect("progressive region-scaled reference");

    let mut actual_scaled = vec![0u8; expected_scaled.len()];
    let mut actual_region = vec![0u8; expected_region.len()];
    let mut session = JpegBatchSession::new(TileBatchOptions {
        workers: NonZeroUsize::new(2),
    });

    {
        let mut jobs = vec![TileScaledDecodeJob {
            input: &bytes,
            out: actual_scaled.as_mut_slice(),
            stride: scaled_stride,
            scale,
        }];
        session
            .decode_tiles_scaled_into(&mut jobs, PixelFormat::Rgb8)
            .expect("progressive session scaled batch");
    }
    {
        let mut jobs = vec![TileRegionScaledDecodeJob {
            input: &bytes,
            out: actual_region.as_mut_slice(),
            stride: region_stride,
            roi: roi.into(),
            scale,
        }];
        session
            .decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgb8)
            .expect("progressive session region-scaled batch");
    }

    assert_eq!(actual_scaled, expected_scaled);
    assert_eq!(actual_region, expected_region);
}

#[test]
fn session_batch_scaled_and_region_scaled_progressive12_matches_single_tile_decode() {
    let bytes = progressive_12bit_grayscale_8x8_jpeg();
    let dec = Decoder::new(&bytes).expect("12-bit progressive decoder");
    let scale = Downscale::Half;
    let roi = Rect {
        x: 1,
        y: 1,
        w: 6,
        h: 6,
    };
    let scaled_full = scaled_dims(dec.info().dimensions, scale);
    let scaled_roi = scaled_rect(roi, scale);
    let scaled_stride = scaled_full.0 as usize * PixelFormat::Rgb16.bytes_per_pixel();
    let region_stride = scaled_roi.w as usize * PixelFormat::Rgb16.bytes_per_pixel();
    let mut expected_scaled = vec![0u8; scaled_stride * scaled_full.1 as usize];
    let mut expected_region = vec![0u8; region_stride * scaled_roi.h as usize];
    dec.decode_scaled_into(
        &mut expected_scaled,
        scaled_stride,
        PixelFormat::Rgb16,
        scale,
    )
    .expect("12-bit progressive scaled reference");
    dec.decode_region_scaled_into(
        &mut expected_region,
        region_stride,
        PixelFormat::Rgb16,
        roi,
        scale,
    )
    .expect("12-bit progressive region-scaled reference");

    let mut actual_scaled = vec![0u8; expected_scaled.len()];
    let mut actual_region = vec![0u8; expected_region.len()];
    let mut session = JpegBatchSession::new(TileBatchOptions {
        workers: NonZeroUsize::new(2),
    });

    {
        let mut jobs = vec![TileScaledDecodeJob {
            input: &bytes,
            out: actual_scaled.as_mut_slice(),
            stride: scaled_stride,
            scale,
        }];
        session
            .decode_tiles_scaled_into(&mut jobs, PixelFormat::Rgb16)
            .expect("12-bit progressive session scaled batch");
    }
    {
        let mut jobs = vec![TileRegionScaledDecodeJob {
            input: &bytes,
            out: actual_region.as_mut_slice(),
            stride: region_stride,
            roi: roi.into(),
            scale,
        }];
        session
            .decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgb16)
            .expect("12-bit progressive session region-scaled batch");
    }

    assert_eq!(actual_scaled, expected_scaled);
    assert_eq!(actual_region, expected_region);
}

#[test]
fn session_batch_decode_12bit_rgb_and_ycbcr_matrix_matches_reference() {
    assert_session_batch_cases([
        SessionDecodeCase::new(
            "12-bit APP14 RGB",
            extended_12bit_rgb_8x8_jpeg(),
            extended_12bit_rgb_8x8_rgb16(),
            8,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "12-bit progressive APP14 RGB",
            progressive_12bit_rgb_8x8_jpeg(),
            extended_12bit_rgb_8x8_rgb16(),
            8,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "12-bit YCbCr 4:4:4",
            extended_12bit_ycbcr_8x8_jpeg(),
            extended_12bit_ycbcr_8x8_rgb16(),
            8,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "12-bit progressive YCbCr 4:4:4",
            progressive_12bit_ycbcr_8x8_jpeg(),
            extended_12bit_ycbcr_8x8_rgb16(),
            8,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "12-bit YCbCr 4:2:2",
            extended_12bit_ycbcr_422_32x8_jpeg(),
            extended_12bit_ycbcr_422_32x8_rgb16(),
            32,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "12-bit progressive YCbCr 4:2:2",
            progressive_12bit_ycbcr_422_32x8_jpeg(),
            extended_12bit_ycbcr_422_32x8_rgb16(),
            32,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "12-bit YCbCr 4:2:0",
            extended_12bit_ycbcr_420_32x32_jpeg(),
            extended_12bit_ycbcr_420_32x32_rgb16(),
            32,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "12-bit restart YCbCr 4:2:0",
            extended_12bit_ycbcr_420_restart_32x32_jpeg(),
            extended_12bit_ycbcr_420_restart_32x32_rgb16(),
            32,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "12-bit progressive YCbCr 4:2:0",
            progressive_12bit_ycbcr_420_32x32_jpeg(),
            extended_12bit_ycbcr_420_32x32_rgb16(),
            32,
            PixelFormat::Rgb16,
        ),
    ]);
}

#[test]
fn session_batch_decode_lossless_16bit_matrix_matches_reference() {
    let rgb_3x3 = u16_samples_to_le_bytes(&LOSSLESS_RGB_16BIT_3X3_PIXELS);
    let ycbcr_3x3 = lossless_ycbcr_16bit_3x3_rgb16();

    assert_session_batch_cases(vec![
        SessionDecodeCase::new(
            "lossless 16-bit APP14 RGB",
            lossless_predictor_rgb_16bit_3x3_jpeg(1),
            rgb_3x3.clone(),
            3,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "lossless 16-bit restart APP14 RGB",
            lossless_restart_predictor_rgb_16bit_3x3_jpeg(1),
            rgb_3x3,
            3,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "lossless 16-bit YCbCr",
            lossless_predictor_ycbcr_16bit_3x3_jpeg(1),
            ycbcr_3x3.clone(),
            3,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "lossless 16-bit restart YCbCr",
            lossless_restart_predictor_ycbcr_16bit_3x3_jpeg(1),
            ycbcr_3x3,
            3,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "lossless 16-bit 4:2:2 APP14 RGB",
            lossless_rgb_16bit_422_4x2_jpeg(4),
            lossless_rgb_16bit_422_4x2_rgb16(),
            4,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "lossless 16-bit restart 4:2:2 APP14 RGB",
            lossless_rgb_16bit_422_restart_4x2_jpeg(4),
            lossless_rgb_16bit_422_4x2_rgb16(),
            4,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "lossless 16-bit 4:2:2 YCbCr",
            lossless_ycbcr_16bit_422_4x2_jpeg(4),
            lossless_ycbcr_16bit_422_4x2_rgb16(),
            4,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "lossless 16-bit restart 4:2:2 YCbCr",
            lossless_ycbcr_16bit_422_restart_4x2_jpeg(4),
            lossless_ycbcr_16bit_422_4x2_rgb16(),
            4,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "lossless 16-bit 4:2:0 APP14 RGB",
            lossless_rgb_16bit_420_4x4_jpeg(4),
            lossless_rgb_16bit_420_4x4_rgb16(),
            4,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "lossless 16-bit restart 4:2:0 APP14 RGB",
            lossless_rgb_16bit_420_restart_4x4_jpeg(4),
            lossless_rgb_16bit_420_4x4_rgb16(),
            4,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "lossless 16-bit 4:2:0 YCbCr",
            lossless_ycbcr_16bit_420_4x4_jpeg(4),
            lossless_ycbcr_16bit_420_4x4_rgb16(),
            4,
            PixelFormat::Rgb16,
        ),
        SessionDecodeCase::new(
            "lossless 16-bit restart 4:2:0 YCbCr",
            lossless_ycbcr_16bit_420_restart_4x4_jpeg(4),
            lossless_ycbcr_16bit_420_4x4_rgb16(),
            4,
            PixelFormat::Rgb16,
        ),
    ]);
}

#[test]
fn session_batch_decode_lossless_8bit_matrix_matches_reference() {
    let ycbcr_3x3 = lossless_ycbcr_3x3_rgb8();

    assert_session_batch_cases(vec![
        SessionDecodeCase::new(
            "lossless 8-bit YCbCr",
            lossless_predictor_ycbcr_3x3_jpeg(1),
            ycbcr_3x3.clone(),
            3,
            PixelFormat::Rgb8,
        ),
        SessionDecodeCase::new(
            "lossless 8-bit restart YCbCr",
            lossless_restart_predictor_ycbcr_3x3_jpeg(1),
            ycbcr_3x3,
            3,
            PixelFormat::Rgb8,
        ),
        SessionDecodeCase::new(
            "lossless 8-bit 4:2:2 APP14 RGB",
            lossless_rgb_8bit_422_4x2_jpeg(4),
            lossless_rgb_8bit_422_4x2_rgb8(),
            4,
            PixelFormat::Rgb8,
        ),
        SessionDecodeCase::new(
            "lossless 8-bit restart 4:2:2 APP14 RGB",
            lossless_rgb_8bit_422_restart_4x2_jpeg(4),
            lossless_rgb_8bit_422_4x2_rgb8(),
            4,
            PixelFormat::Rgb8,
        ),
        SessionDecodeCase::new(
            "lossless 8-bit 4:2:2 YCbCr",
            lossless_ycbcr_8bit_422_4x2_jpeg(4),
            lossless_ycbcr_8bit_422_4x2_rgb8(),
            4,
            PixelFormat::Rgb8,
        ),
        SessionDecodeCase::new(
            "lossless 8-bit restart 4:2:2 YCbCr",
            lossless_ycbcr_8bit_422_restart_4x2_jpeg(4),
            lossless_ycbcr_8bit_422_4x2_rgb8(),
            4,
            PixelFormat::Rgb8,
        ),
        SessionDecodeCase::new(
            "lossless 8-bit 4:2:0 APP14 RGB",
            lossless_rgb_8bit_420_4x4_jpeg(4),
            lossless_rgb_8bit_420_4x4_rgb8(),
            4,
            PixelFormat::Rgb8,
        ),
        SessionDecodeCase::new(
            "lossless 8-bit restart 4:2:0 APP14 RGB",
            lossless_rgb_8bit_420_restart_4x4_jpeg(4),
            lossless_rgb_8bit_420_4x4_rgb8(),
            4,
            PixelFormat::Rgb8,
        ),
        SessionDecodeCase::new(
            "lossless 8-bit 4:2:0 YCbCr",
            lossless_ycbcr_8bit_420_4x4_jpeg(4),
            lossless_ycbcr_8bit_420_4x4_rgb8(),
            4,
            PixelFormat::Rgb8,
        ),
        SessionDecodeCase::new(
            "lossless 8-bit restart 4:2:0 YCbCr",
            lossless_ycbcr_8bit_420_restart_4x4_jpeg(4),
            lossless_ycbcr_8bit_420_4x4_rgb8(),
            4,
            PixelFormat::Rgb8,
        ),
    ]);
}

#[test]
fn session_batch_decode_12bit_rgba16_matches_single_tile_decode() {
    let lossless_rgb = u16_samples_to_le_bytes(&LOSSLESS_RGB_16BIT_3X3_PIXELS);
    let lossless_ycbcr = lossless_ycbcr_16bit_3x3_rgb16();
    for (bytes, expected_rgb, width, label) in [
        (
            lossless_predictor_rgb_16bit_3x3_jpeg(1),
            lossless_rgb.clone(),
            3,
            "lossless 16-bit APP14 RGB",
        ),
        (
            lossless_restart_predictor_rgb_16bit_3x3_jpeg(1),
            lossless_rgb,
            3,
            "lossless 16-bit restart APP14 RGB",
        ),
        (
            lossless_predictor_ycbcr_16bit_3x3_jpeg(1),
            lossless_ycbcr.clone(),
            3,
            "lossless 16-bit YCbCr",
        ),
        (
            lossless_restart_predictor_ycbcr_16bit_3x3_jpeg(1),
            lossless_ycbcr,
            3,
            "lossless 16-bit restart YCbCr",
        ),
        (
            extended_12bit_rgb_8x8_jpeg(),
            extended_12bit_rgb_8x8_rgb16(),
            8,
            "12-bit extended APP14 RGB",
        ),
        (
            extended_12bit_rgb_422_32x8_jpeg(),
            extended_12bit_rgb_32x8_rgb16(),
            32,
            "12-bit extended APP14 RGB 4:2:2",
        ),
        (
            extended_12bit_rgb_420_32x32_jpeg(),
            extended_12bit_rgb_32x32_rgb16(),
            32,
            "12-bit extended APP14 RGB 4:2:0",
        ),
        (
            progressive_12bit_rgb_422_32x8_jpeg(),
            extended_12bit_rgb_32x8_rgb16(),
            32,
            "12-bit progressive APP14 RGB 4:2:2",
        ),
        (
            progressive_12bit_rgb_420_32x32_jpeg(),
            extended_12bit_rgb_32x32_rgb16(),
            32,
            "12-bit progressive APP14 RGB 4:2:0",
        ),
        (
            progressive_12bit_ycbcr_420_32x32_jpeg(),
            extended_12bit_ycbcr_420_32x32_rgb16(),
            32,
            "12-bit progressive YCbCr 4:2:0",
        ),
    ] {
        let expected = rgb16le_to_rgba16le(&expected_rgb, u16::MAX);
        let stride = width * PixelFormat::Rgba16.bytes_per_pixel();
        let mut outputs = vec![vec![0u8; expected.len()], vec![0u8; expected.len()]];
        let mut session = JpegBatchSession::new(TileBatchOptions {
            workers: NonZeroUsize::new(2),
        });

        let outcomes = {
            let mut jobs = outputs
                .iter_mut()
                .map(|out| TileDecodeJob {
                    input: bytes.as_slice(),
                    out: out.as_mut_slice(),
                    stride,
                })
                .collect::<Vec<_>>();
            session
                .decode_tiles_into(&mut jobs, PixelFormat::Rgba16)
                .unwrap_or_else(|err| panic!("{label} RGBA16 session batch decode: {err}"))
        };

        assert_eq!(outcomes.len(), 2, "{label}");
        for output in outputs {
            assert_eq!(output, expected, "{label}");
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the table-driven end-to-end test keeps four-component fixtures and all output assertions together"
)]
fn session_batch_decode_12bit_cmyk_ycck_rgba16_matches_expected_pixels() {
    let cases = [
        (
            extended_12bit_cmyk_8x8_jpeg(),
            four_component_12bit_8x8_rgb16(),
            8,
        ),
        (
            extended_12bit_ycck_8x8_jpeg(),
            four_component_12bit_8x8_rgb16(),
            8,
        ),
        (
            extended_12bit_cmyk_restart_16x8_jpeg(),
            four_component_12bit_16x8_rgb16(),
            16,
        ),
        (
            extended_12bit_ycck_restart_16x8_jpeg(),
            four_component_12bit_16x8_rgb16(),
            16,
        ),
        (
            extended_12bit_cmyk_16x8_422_jpeg(),
            four_component_12bit_16x8_rgb16(),
            16,
        ),
        (
            extended_12bit_ycck_16x8_422_jpeg(),
            four_component_12bit_16x8_rgb16(),
            16,
        ),
        (
            extended_12bit_cmyk_422_restart_32x8_jpeg(),
            four_component_12bit_32x8_rgb16(),
            32,
        ),
        (
            extended_12bit_ycck_422_restart_32x8_jpeg(),
            four_component_12bit_32x8_rgb16(),
            32,
        ),
        (
            extended_12bit_cmyk_16x16_420_jpeg(),
            four_component_12bit_16x16_rgb16(),
            16,
        ),
        (
            extended_12bit_ycck_16x16_420_jpeg(),
            four_component_12bit_16x16_rgb16(),
            16,
        ),
        (
            extended_12bit_cmyk_420_restart_32x16_jpeg(),
            four_component_12bit_32x16_rgb16(),
            32,
        ),
        (
            extended_12bit_ycck_420_restart_32x16_jpeg(),
            four_component_12bit_32x16_rgb16(),
            32,
        ),
        (
            progressive_12bit_cmyk_8x8_jpeg(),
            four_component_12bit_8x8_rgb16(),
            8,
        ),
        (
            progressive_12bit_ycck_8x8_jpeg(),
            four_component_12bit_8x8_rgb16(),
            8,
        ),
        (
            progressive_12bit_cmyk_restart_16x8_jpeg(),
            four_component_12bit_16x8_rgb16(),
            16,
        ),
        (
            progressive_12bit_ycck_restart_16x8_jpeg(),
            four_component_12bit_16x8_rgb16(),
            16,
        ),
        (
            progressive_12bit_cmyk_16x8_422_jpeg(),
            four_component_12bit_16x8_rgb16(),
            16,
        ),
        (
            progressive_12bit_ycck_16x8_422_jpeg(),
            four_component_12bit_16x8_rgb16(),
            16,
        ),
        (
            progressive_12bit_cmyk_422_restart_32x8_jpeg(),
            four_component_12bit_32x8_rgb16(),
            32,
        ),
        (
            progressive_12bit_ycck_422_restart_32x8_jpeg(),
            four_component_12bit_32x8_rgb16(),
            32,
        ),
        (
            progressive_12bit_cmyk_16x16_420_jpeg(),
            four_component_12bit_16x16_rgb16(),
            16,
        ),
        (
            progressive_12bit_ycck_16x16_420_jpeg(),
            four_component_12bit_16x16_rgb16(),
            16,
        ),
        (
            progressive_12bit_cmyk_420_restart_32x16_jpeg(),
            four_component_12bit_32x16_rgb16(),
            32,
        ),
        (
            progressive_12bit_ycck_420_restart_32x16_jpeg(),
            four_component_12bit_32x16_rgb16(),
            32,
        ),
    ];
    let expected = cases
        .iter()
        .map(|(_, expected_rgb, _)| rgb16le_to_rgba16le(expected_rgb, u16::MAX))
        .collect::<Vec<_>>();
    let mut outputs = expected
        .iter()
        .map(|expected| vec![0u8; expected.len()])
        .collect::<Vec<_>>();
    let mut session = JpegBatchSession::new(TileBatchOptions {
        workers: NonZeroUsize::new(2),
    });

    let outcomes = {
        let mut jobs = cases
            .iter()
            .zip(outputs.iter_mut())
            .map(|((input, _, width), out)| TileDecodeJob {
                input: input.as_slice(),
                out: out.as_mut_slice(),
                stride: *width * PixelFormat::Rgba16.bytes_per_pixel(),
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_into(&mut jobs, PixelFormat::Rgba16)
            .expect("12-bit CMYK/YCCK RGBA16 session batch decode")
    };

    assert_eq!(outcomes.len(), cases.len());
    for (output, expected) in outputs.iter().zip(expected.iter()) {
        assert_eq!(output, expected);
    }
}

#[test]
fn session_batch_decode_converts_cmyk_and_ycck() {
    let inputs = [cmyk_8x8_jpeg(), ycck_8x8_jpeg()];
    let expected = four_component_8x8_rgb();
    let expected_rgba = rgb8_to_rgba8(&expected, 255);
    let stride = 8 * 3;
    let rgba_stride = 8 * PixelFormat::Rgba8.bytes_per_pixel();
    let mut outputs = vec![vec![0u8; expected.len()], vec![0u8; expected.len()]];
    let mut rgba_outputs = vec![
        vec![0u8; expected_rgba.len()],
        vec![0u8; expected_rgba.len()],
    ];
    let mut session = JpegBatchSession::new(TileBatchOptions {
        workers: NonZeroUsize::new(2),
    });

    let outcomes = {
        let mut jobs = inputs
            .iter()
            .zip(outputs.iter_mut())
            .map(|(input, out)| TileDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_into(&mut jobs, PixelFormat::Rgb8)
            .expect("CMYK/YCCK session batch decode")
    };

    assert_eq!(outcomes.len(), 2);
    for output in outputs {
        assert_eq!(output, expected);
    }

    let outcomes = {
        let mut jobs = inputs
            .iter()
            .zip(rgba_outputs.iter_mut())
            .map(|(input, out)| TileDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride: rgba_stride,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_into(&mut jobs, PixelFormat::Rgba8)
            .expect("CMYK/YCCK RGBA8 session batch decode")
    };

    assert_eq!(outcomes.len(), 2);
    for output in rgba_outputs {
        assert_eq!(output, expected_rgba);
    }
}

#[test]
fn session_batch_decode_subsampled_cmyk_ycck_matches_expected_pixels() {
    let cases = [
        (
            cmyk_16x8_422_jpeg(),
            four_component_16x8_rgb(),
            16,
            "CMYK 4:2:2",
        ),
        (
            ycck_16x8_422_jpeg(),
            four_component_16x8_rgb(),
            16,
            "YCCK 4:2:2",
        ),
        (
            cmyk_16x16_420_jpeg(),
            four_component_16x16_rgb(),
            16,
            "CMYK 4:2:0",
        ),
        (
            ycck_16x16_420_jpeg(),
            four_component_16x16_rgb(),
            16,
            "YCCK 4:2:0",
        ),
    ];
    let mut rgb_outputs = cases
        .iter()
        .map(|(_, expected, _, _)| vec![0u8; expected.len()])
        .collect::<Vec<_>>();
    let mut rgba_outputs = cases
        .iter()
        .map(|(_, expected, _, _)| vec![0u8; expected.len() / 3 * 4])
        .collect::<Vec<_>>();
    let mut session = JpegBatchSession::new(TileBatchOptions {
        workers: NonZeroUsize::new(2),
    });

    let outcomes = {
        let mut jobs = cases
            .iter()
            .zip(rgb_outputs.iter_mut())
            .map(|((input, _, width, _), out)| TileDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride: *width * PixelFormat::Rgb8.bytes_per_pixel(),
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_into(&mut jobs, PixelFormat::Rgb8)
            .expect("subsampled CMYK/YCCK RGB8 session batch decode")
    };

    assert_eq!(outcomes.len(), cases.len());
    for ((_, expected, _, label), output) in cases.iter().zip(rgb_outputs.iter()) {
        assert_eq!(output, expected, "{label}");
    }

    let outcomes = {
        let mut jobs = cases
            .iter()
            .zip(rgba_outputs.iter_mut())
            .map(|((input, _, width, _), out)| TileDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride: *width * PixelFormat::Rgba8.bytes_per_pixel(),
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_into(&mut jobs, PixelFormat::Rgba8)
            .expect("subsampled CMYK/YCCK RGBA8 session batch decode")
    };

    assert_eq!(outcomes.len(), cases.len());
    for ((_, expected, _, label), output) in cases.iter().zip(rgba_outputs.iter()) {
        assert_eq!(output, &rgb8_to_rgba8(expected, 255), "{label}");
    }
}

#[test]
fn session_batch_scaled_and_region_scaled_cmyk_ycck_match_free_batch() {
    let inputs = [cmyk_8x8_jpeg(), ycck_8x8_jpeg()];
    let scale = Downscale::Half;
    let roi = Rect {
        x: 1,
        y: 1,
        w: 6,
        h: 6,
    };
    let scaled_full = (4, 4);
    let scaled_roi = Rect {
        x: roi.x / 2,
        y: roi.y / 2,
        w: (roi.x + roi.w).div_ceil(2) - roi.x / 2,
        h: (roi.y + roi.h).div_ceil(2) - roi.y / 2,
    };
    let scaled_stride = scaled_full.0 * PixelFormat::Rgb8.bytes_per_pixel();
    let region_stride = scaled_roi.w as usize * PixelFormat::Rgb8.bytes_per_pixel();
    let mut scaled_outputs = inputs
        .iter()
        .map(|_| vec![0u8; scaled_stride * scaled_full.1])
        .collect::<Vec<_>>();
    let mut scaled_expected = scaled_outputs.clone();
    let mut region_outputs = inputs
        .iter()
        .map(|_| vec![0u8; region_stride * scaled_roi.h as usize])
        .collect::<Vec<_>>();
    let mut region_expected = region_outputs.clone();
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(2),
    };
    let mut session = JpegBatchSession::new(options);

    {
        let mut jobs = inputs
            .iter()
            .zip(scaled_expected.iter_mut())
            .map(|(input, out)| TileScaledDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride: scaled_stride,
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_scaled_into(&mut jobs, PixelFormat::Rgb8, options)
            .expect("free CMYK/YCCK scaled batch decode");
    }
    {
        let mut jobs = inputs
            .iter()
            .zip(scaled_outputs.iter_mut())
            .map(|(input, out)| TileScaledDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride: scaled_stride,
                scale,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_scaled_into(&mut jobs, PixelFormat::Rgb8)
            .expect("session CMYK/YCCK scaled batch decode");
    }
    {
        let mut jobs = inputs
            .iter()
            .zip(region_expected.iter_mut())
            .map(|(input, out)| TileRegionScaledDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride: region_stride,
                roi: roi.into(),
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgb8, options)
            .expect("free CMYK/YCCK region-scaled batch decode");
    }
    {
        let mut jobs = inputs
            .iter()
            .zip(region_outputs.iter_mut())
            .map(|(input, out)| TileRegionScaledDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride: region_stride,
                roi: roi.into(),
                scale,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgb8)
            .expect("session CMYK/YCCK region-scaled batch decode");
    }

    assert_eq!(scaled_outputs, scaled_expected);
    assert_eq!(region_outputs, region_expected);
}

#[test]
fn session_batch_rgba8_scaled_and_region_scaled_cmyk_ycck_match_free_batch() {
    let inputs = [cmyk_8x8_jpeg(), ycck_8x8_jpeg()];
    let scale = Downscale::Half;
    let roi = Rect {
        x: 1,
        y: 1,
        w: 6,
        h: 6,
    };
    let scaled_full = (4, 4);
    let scaled_roi = Rect {
        x: roi.x / 2,
        y: roi.y / 2,
        w: (roi.x + roi.w).div_ceil(2) - roi.x / 2,
        h: (roi.y + roi.h).div_ceil(2) - roi.y / 2,
    };
    let scaled_stride = scaled_full.0 * PixelFormat::Rgba8.bytes_per_pixel();
    let region_stride = scaled_roi.w as usize * PixelFormat::Rgba8.bytes_per_pixel();
    let mut scaled_outputs = inputs
        .iter()
        .map(|_| vec![0u8; scaled_stride * scaled_full.1])
        .collect::<Vec<_>>();
    let mut scaled_expected = scaled_outputs.clone();
    let mut region_outputs = inputs
        .iter()
        .map(|_| vec![0u8; region_stride * scaled_roi.h as usize])
        .collect::<Vec<_>>();
    let mut region_expected = region_outputs.clone();
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(2),
    };
    let mut session = JpegBatchSession::new(options);

    {
        let mut jobs = inputs
            .iter()
            .zip(scaled_expected.iter_mut())
            .map(|(input, out)| TileScaledDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride: scaled_stride,
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_scaled_into(&mut jobs, PixelFormat::Rgba8, options)
            .expect("free CMYK/YCCK RGBA8 scaled batch decode");
    }
    {
        let mut jobs = inputs
            .iter()
            .zip(scaled_outputs.iter_mut())
            .map(|(input, out)| TileScaledDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride: scaled_stride,
                scale,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_scaled_into(&mut jobs, PixelFormat::Rgba8)
            .expect("session CMYK/YCCK RGBA8 scaled batch decode");
    }
    {
        let mut jobs = inputs
            .iter()
            .zip(region_expected.iter_mut())
            .map(|(input, out)| TileRegionScaledDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride: region_stride,
                roi: roi.into(),
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgba8, options)
            .expect("free CMYK/YCCK RGBA8 region-scaled batch decode");
    }
    {
        let mut jobs = inputs
            .iter()
            .zip(region_outputs.iter_mut())
            .map(|(input, out)| TileRegionScaledDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride: region_stride,
                roi: roi.into(),
                scale,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgba8)
            .expect("session CMYK/YCCK RGBA8 region-scaled batch decode");
    }

    assert_eq!(scaled_outputs, scaled_expected);
    assert_eq!(region_outputs, region_expected);
}

#[test]
fn production_batch_decode_parallel_preserves_order_and_output() {
    const JOBS: usize = 32;
    let (expected, stride) = decode_tile_rgb8_reference(BASELINE_420);
    let mut outputs = (0..JOBS)
        .map(|_| vec![0u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(4),
    };

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileDecodeJob {
                input: BASELINE_420,
                out: out.as_mut_slice(),
                stride,
            })
            .collect::<Vec<_>>();
        decode_tiles_into(&mut jobs, PixelFormat::Rgb8, options).expect("batch decode")
    };

    assert_eq!(outcomes.len(), JOBS);
    for (index, out) in outputs.iter().enumerate() {
        assert_eq!(out, &expected, "tile {index} output diverged");
    }
}

#[test]
fn session_batch_decode_reuses_worker_slots_across_calls_and_matches_free_batch() {
    const JOBS: usize = 32;
    let (expected, stride) = decode_tile_rgb8_reference(BASELINE_420);
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(4),
    };
    let mut session = JpegBatchSession::new(options);
    let mut outputs = (0..JOBS)
        .map(|_| vec![0u8; expected.len()])
        .collect::<Vec<_>>();

    for pass in 0u8..3 {
        for output in &mut outputs {
            output.fill(pass);
        }
        let outcomes = {
            let mut jobs = outputs
                .iter_mut()
                .map(|out| TileDecodeJob {
                    input: BASELINE_420,
                    out: out.as_mut_slice(),
                    stride,
                })
                .collect::<Vec<_>>();
            session
                .decode_tiles_into(&mut jobs, PixelFormat::Rgb8)
                .expect("session batch decode")
        };

        assert_eq!(outcomes.len(), JOBS);
        assert_eq!(session.worker_count(), 4);
        for (index, out) in outputs.iter().enumerate() {
            assert_eq!(out, &expected, "pass {pass} tile {index} output diverged");
        }
    }
}

#[test]
fn default_session_uses_workers_up_to_the_available_and_budget_limits() {
    const JOBS: usize = 64;
    let (expected, stride) = decode_tile_rgb8_reference(BASELINE_420);
    let mut outputs = (0..JOBS)
        .map(|_| vec![0u8; expected.len()])
        .collect::<Vec<_>>();
    let mut session = JpegBatchSession::default();

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileDecodeJob {
                input: BASELINE_420,
                out: out.as_mut_slice(),
                stride,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_into(&mut jobs, PixelFormat::Rgb8)
            .expect("session batch decode")
    };

    let available = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    assert_eq!(outcomes.len(), JOBS);
    assert!(session.worker_count() >= 1);
    assert!(session.worker_count() <= available.min(JOBS));
    assert_eq!(session.retained_worker_slots(), session.worker_count());
}

#[test]
fn explicit_session_worker_count_is_not_small_output_capped() {
    const JOBS: usize = 32;
    let (expected, stride) = decode_tile_rgb8_reference(BASELINE_420);
    let mut outputs = (0..JOBS)
        .map(|_| vec![0u8; expected.len()])
        .collect::<Vec<_>>();
    let mut session = JpegBatchSession::new(TileBatchOptions {
        workers: NonZeroUsize::new(8),
    });

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileDecodeJob {
                input: BASELINE_420,
                out: out.as_mut_slice(),
                stride,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_into(&mut jobs, PixelFormat::Rgb8)
            .expect("session batch decode")
    };

    assert_eq!(outcomes.len(), JOBS);
    assert_eq!(session.worker_count(), 8);
}

#[test]
fn session_batch_decode_reports_first_failing_tile_index() {
    let (expected, stride) = decode_tile_rgb8_reference(BASELINE_420);
    let mut outputs = (0..3)
        .map(|_| vec![0u8; expected.len()])
        .collect::<Vec<_>>();
    let mut session = JpegBatchSession::new(TileBatchOptions {
        workers: NonZeroUsize::new(2),
    });

    let err = {
        let inputs: [&[u8]; 3] = [BASELINE_420, b"not a jpeg", BASELINE_420];
        let mut jobs = inputs
            .into_iter()
            .zip(outputs.iter_mut())
            .map(|(input, out)| TileDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_into(&mut jobs, PixelFormat::Rgb8)
            .expect_err("bad tile fails")
    };

    assert_eq!(err.tile_error().map(|error| error.index), Some(1));
}

#[test]
fn session_batch_scaled_and_region_scaled_decode_match_existing_batch_api() {
    const JOBS: usize = 16;
    let dec = Decoder::new(BASELINE_420).expect("fixture decoder");
    let scale = Downscale::Quarter;
    let roi = Rect {
        x: 4,
        y: 4,
        w: 8,
        h: 8,
    };
    let scaled_full = (
        dec.info().dimensions.0.div_ceil(4),
        dec.info().dimensions.1.div_ceil(4),
    );
    let scaled_roi = Rect {
        x: roi.x / 4,
        y: roi.y / 4,
        w: (roi.x + roi.w).div_ceil(4) - roi.x / 4,
        h: (roi.y + roi.h).div_ceil(4) - roi.y / 4,
    };
    let scaled_stride = scaled_full.0 as usize * 3;
    let region_stride = scaled_roi.w as usize * 3;
    let mut scaled_outputs = (0..JOBS)
        .map(|_| vec![0u8; scaled_stride * scaled_full.1 as usize])
        .collect::<Vec<_>>();
    let mut scaled_expected = scaled_outputs.clone();
    let mut region_outputs = (0..JOBS)
        .map(|_| vec![0u8; region_stride * scaled_roi.h as usize])
        .collect::<Vec<_>>();
    let mut region_expected = region_outputs.clone();
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(4),
    };
    let mut session = JpegBatchSession::new(options);

    {
        let mut jobs = scaled_expected
            .iter_mut()
            .map(|out| TileScaledDecodeJob {
                input: BASELINE_420,
                out: out.as_mut_slice(),
                stride: scaled_stride,
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_scaled_into(&mut jobs, PixelFormat::Rgb8, options)
            .expect("free scaled batch decode");
    }
    {
        let mut jobs = scaled_outputs
            .iter_mut()
            .map(|out| TileScaledDecodeJob {
                input: BASELINE_420,
                out: out.as_mut_slice(),
                stride: scaled_stride,
                scale,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_scaled_into(&mut jobs, PixelFormat::Rgb8)
            .expect("session scaled batch decode");
    }
    {
        let mut jobs = region_expected
            .iter_mut()
            .map(|out| TileRegionScaledDecodeJob {
                input: BASELINE_420,
                out: out.as_mut_slice(),
                stride: region_stride,
                roi: roi.into(),
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgb8, options)
            .expect("free region-scaled batch decode");
    }
    {
        let mut jobs = region_outputs
            .iter_mut()
            .map(|out| TileRegionScaledDecodeJob {
                input: BASELINE_420,
                out: out.as_mut_slice(),
                stride: region_stride,
                roi: roi.into(),
                scale,
            })
            .collect::<Vec<_>>();
        session
            .decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgb8)
            .expect("session region-scaled batch decode");
    }

    assert_eq!(scaled_outputs, scaled_expected);
    assert_eq!(region_outputs, region_expected);
}

#[test]
fn jpeg_output_buffer_resizes_without_reallocating_for_same_or_smaller_shape() {
    let mut buffer = JpegOutputBuffer::new((16, 16), PixelFormat::Rgb8).expect("output buffer");
    let initial_capacity = buffer.capacity();
    assert_eq!(buffer.dimensions(), (16, 16));
    assert_eq!(buffer.stride(), 16 * 3);
    assert_eq!(buffer.as_mut_slice().len(), 16 * 16 * 3);

    buffer
        .resize((8, 8), PixelFormat::Rgb8)
        .expect("smaller resize");

    assert_eq!(buffer.capacity(), initial_capacity);
    assert_eq!(buffer.dimensions(), (8, 8));
    assert_eq!(buffer.as_mut_slice().len(), 8 * 8 * 3);
}

#[test]
fn production_batch_decode_with_options_preserves_forced_color_transform() {
    const JOBS: usize = 8;
    let decode_options = DecodeOptions::default().with_color_transform(ColorTransform::ForceRgb);
    let view = JpegView::parse_with_options(BASELINE_420, decode_options).expect("fixture view");
    let dec = Decoder::from_view(view).expect("fixture decoder");
    let (width, height) = dec.info().dimensions;
    let stride = width as usize * 3;
    let mut expected = vec![0u8; stride * height as usize];
    dec.decode_into(&mut expected, stride, PixelFormat::Rgb8)
        .expect("reference forced-RGB decode");
    let mut outputs = (0..JOBS)
        .map(|_| vec![0u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(2),
    };

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileDecodeJob {
                input: BASELINE_420,
                out: out.as_mut_slice(),
                stride,
            })
            .collect::<Vec<_>>();
        decode_tiles_into_with_options(&mut jobs, PixelFormat::Rgb8, decode_options, options)
            .expect("batch decode with options")
    };

    assert_eq!(outcomes.len(), JOBS);
    for (index, out) in outputs.iter().enumerate() {
        assert_eq!(out, &expected, "tile {index} output diverged");
    }
}

#[test]
fn production_batch_decode_reports_first_failing_tile_index() {
    let (expected, stride) = decode_tile_rgb8_reference(BASELINE_420);
    let mut outputs = (0..3)
        .map(|_| vec![0u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(2),
    };

    let err = {
        let inputs: [&[u8]; 3] = [BASELINE_420, b"not a jpeg", BASELINE_420];
        let mut jobs = inputs
            .into_iter()
            .zip(outputs.iter_mut())
            .map(|(input, out)| TileDecodeJob {
                input,
                out: out.as_mut_slice(),
                stride,
            })
            .collect::<Vec<_>>();
        decode_tiles_into(&mut jobs, PixelFormat::Rgb8, options).expect_err("bad tile fails")
    };

    assert_eq!(err.tile_error().map(|error| error.index), Some(1));
}

#[test]
fn sequential_and_parallel_batch_produce_identical_output() {
    let tiles: Vec<&[u8]> = (0..BATCH_SIZE).map(|_| BASELINE_420).collect();

    let sequential: Vec<Vec<u8>> = {
        let mut pool = ScratchPool::new();
        let mut ctx = DecoderContext::new();
        tiles
            .iter()
            .map(|bytes| decode_tile_bytes(bytes, &mut ctx, &mut pool))
            .collect()
    };

    let parallel: Vec<Vec<u8>> = thread::scope(|scope| {
        const WORKERS: usize = 4;
        let chunk_size = tiles.len().div_ceil(WORKERS);
        let handles: Vec<_> = tiles
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(|| {
                    let mut pool = ScratchPool::new();
                    let mut ctx = DecoderContext::new();
                    chunk
                        .iter()
                        .map(|bytes| decode_tile_bytes(bytes, &mut ctx, &mut pool))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("worker panicked"))
            .collect()
    });

    assert_eq!(sequential.len(), parallel.len());
    for (i, (seq, par)) in sequential.iter().zip(parallel.iter()).enumerate() {
        assert_eq!(
            seq, par,
            "tile {i} diverged between sequential and parallel"
        );
    }
}

#[test]
fn pool_reuse_across_batch_matches_fresh_pool() {
    let mut reused_pool = ScratchPool::new();
    let mut reused_ctx = DecoderContext::new();
    let reused_outputs: Vec<Vec<u8>> = (0..BATCH_SIZE)
        .map(|_| decode_tile_bytes(BASELINE_420, &mut reused_ctx, &mut reused_pool))
        .collect();

    let fresh_outputs: Vec<Vec<u8>> = (0..BATCH_SIZE)
        .map(|_| {
            let mut pool = ScratchPool::new();
            let mut ctx = DecoderContext::new();
            decode_tile_bytes(BASELINE_420, &mut ctx, &mut pool)
        })
        .collect();

    for (i, (reused, fresh)) in reused_outputs.iter().zip(fresh_outputs.iter()).enumerate() {
        assert_eq!(reused, fresh, "iter {i} reused-pool output diverged");
    }
}

#[test]
fn tile_buffer_decode_matches_decoder_decode_into() {
    let dec = Decoder::new(BASELINE_420).expect("fixture decoder");
    let (width, height) = dec.info().dimensions;
    let stride = width as usize * 3;
    let mut expected = vec![0u8; stride * height as usize];
    let mut actual = vec![0u8; expected.len()];
    dec.decode_into(&mut expected, stride, PixelFormat::Rgb8)
        .expect("baseline decode_into");

    let mut ctx = DecoderContext::new();
    let mut pool = ScratchPool::new();
    decode_tile_into_in_context(
        BASELINE_420,
        &mut ctx,
        &mut pool,
        &mut actual,
        stride,
        PixelFormat::Rgb8,
    )
    .expect("tile decode_into_in_context");

    assert_eq!(actual, expected);
}

#[test]
fn tile_region_scaled_decode_matches_decoder_region_decode() {
    let dec = Decoder::new(BASELINE_420).expect("fixture decoder");
    let roi = Rect {
        x: 4,
        y: 4,
        w: 8,
        h: 8,
    };
    let denom = 4;
    let scaled_w = (roi.x + roi.w).div_ceil(denom) - roi.x / denom;
    let scaled_h = (roi.y + roi.h).div_ceil(denom) - roi.y / denom;
    let stride = scaled_w as usize * 3;
    let mut expected = vec![0u8; stride * scaled_h as usize];
    let mut actual = vec![0u8; expected.len()];
    dec.decode_region_scaled_into(
        &mut expected,
        stride,
        PixelFormat::Rgb8,
        roi,
        Downscale::Quarter,
    )
    .expect("core region-scaled decode");

    let mut ctx = DecoderContext::new();
    let mut pool = ScratchPool::new();
    decode_tile_region_scaled_into_in_context(
        BASELINE_420,
        &mut ctx,
        &mut pool,
        j2k_jpeg::TileDecodeOutput {
            out: &mut actual,
            stride,
            fmt: PixelFormat::Rgb8,
        },
        roi,
        Downscale::Quarter,
    )
    .expect("tile region decode_into_in_context");

    assert_eq!(actual, expected);
}

#[test]
fn production_batch_region_scaled_decode_parallel_preserves_order_and_output() {
    const JOBS: usize = 32;
    let dec = Decoder::new(BASELINE_420).expect("fixture decoder");
    let roi = Rect {
        x: 4,
        y: 4,
        w: 8,
        h: 8,
    };
    let denom = 4;
    let scaled_w = (roi.x + roi.w).div_ceil(denom) - roi.x / denom;
    let scaled_h = (roi.y + roi.h).div_ceil(denom) - roi.y / denom;
    let stride = scaled_w as usize * 3;
    let mut expected = vec![0u8; stride * scaled_h as usize];
    dec.decode_region_scaled_into(
        &mut expected,
        stride,
        PixelFormat::Rgb8,
        roi,
        Downscale::Quarter,
    )
    .expect("reference region-scaled decode");
    let mut outputs = (0..JOBS)
        .map(|_| vec![0u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(4),
    };

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileRegionScaledDecodeJob {
                input: BASELINE_420,
                out: out.as_mut_slice(),
                stride,
                roi: roi.into(),
                scale: Downscale::Quarter,
            })
            .collect::<Vec<_>>();
        decode_tiles_region_scaled_into(&mut jobs, PixelFormat::Rgb8, options)
            .expect("batch region-scaled decode")
    };

    assert_eq!(outcomes.len(), JOBS);
    for (index, out) in outputs.iter().enumerate() {
        assert_eq!(out, &expected, "tile {index} output diverged");
    }
}

#[test]
fn production_batch_scaled_decode_parallel_preserves_order_and_output() {
    const JOBS: usize = 32;
    let dec = Decoder::new(BASELINE_420).expect("fixture decoder");
    let scale = Downscale::Quarter;
    let denom = 4;
    let (width, height) = dec.info().dimensions;
    let scaled_w = width.div_ceil(denom);
    let scaled_h = height.div_ceil(denom);
    let stride = scaled_w as usize * 3;
    let mut expected = vec![0u8; stride * scaled_h as usize];
    dec.decode_scaled_into(&mut expected, stride, PixelFormat::Rgb8, scale)
        .expect("reference scaled decode");
    let mut outputs = (0..JOBS)
        .map(|_| vec![0u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(4),
    };

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileScaledDecodeJob {
                input: BASELINE_420,
                out: out.as_mut_slice(),
                stride,
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_scaled_into(&mut jobs, PixelFormat::Rgb8, options)
            .expect("batch scaled decode")
    };

    assert_eq!(outcomes.len(), JOBS);
    for (index, out) in outputs.iter().enumerate() {
        assert_eq!(out, &expected, "tile {index} output diverged");
    }
}

#[test]
fn production_batch_scaled_decode_with_options_preserves_forced_color_transform() {
    const JOBS: usize = 8;
    let decode_options = DecodeOptions::default().with_color_transform(ColorTransform::ForceRgb);
    let view = JpegView::parse_with_options(BASELINE_420, decode_options).expect("fixture view");
    let dec = Decoder::from_view(view).expect("fixture decoder");
    let scale = Downscale::Quarter;
    let denom = 4;
    let (width, height) = dec.info().dimensions;
    let scaled_w = width.div_ceil(denom);
    let scaled_h = height.div_ceil(denom);
    let stride = scaled_w as usize * 3;
    let mut expected = vec![0u8; stride * scaled_h as usize];
    dec.decode_scaled_into(&mut expected, stride, PixelFormat::Rgb8, scale)
        .expect("reference scaled forced-RGB decode");
    let mut outputs = (0..JOBS)
        .map(|_| vec![0u8; expected.len()])
        .collect::<Vec<_>>();
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(2),
    };

    let outcomes = {
        let mut jobs = outputs
            .iter_mut()
            .map(|out| TileScaledDecodeJob {
                input: BASELINE_420,
                out: out.as_mut_slice(),
                stride,
                scale,
            })
            .collect::<Vec<_>>();
        decode_tiles_scaled_into_with_options(&mut jobs, PixelFormat::Rgb8, decode_options, options)
            .expect("batch scaled decode with options")
    };

    assert_eq!(outcomes.len(), JOBS);
    for (index, out) in outputs.iter().enumerate() {
        assert_eq!(out, &expected, "tile {index} output diverged");
    }
}

fn planar_rgb8(interleaved: &[u8]) -> Vec<u8> {
    (0..3)
        .flat_map(|channel| interleaved.iter().skip(channel).step_by(3).copied())
        .collect()
}

#[test]
fn dense_batch_rejects_implausible_headers_between_valid_inputs() {
    let mut small = fixtures::grayscale_8x8_jpeg();
    let padding = 600 - small.len();
    let mut comment = vec![0xff, 0xfe];
    comment.extend_from_slice(&u16::try_from(padding - 2).unwrap().to_be_bytes());
    comment.resize(padding, 0);
    small.splice(2..2, comment);
    assert_eq!(small.len(), 600);
    let huge = j2k_jpeg::rewrite_sof_dimensions(&small, (30_000, 30_000)).unwrap();
    let truncated = j2k_jpeg::rewrite_sof_dimensions(&small, (8_000, 8_000)).unwrap();
    assert_eq!(
        Decoder::inspect(&huge).unwrap().dimensions,
        (30_000, 30_000)
    );
    assert_eq!(
        Decoder::inspect(&truncated).unwrap().dimensions,
        (8_000, 8_000)
    );
    let inputs = [
        BASELINE_420,
        &truncated,
        BASELINE_420,
        &truncated,
        &huge,
        &truncated,
        BASELINE_420,
    ];
    for layout in [BatchLayout::Nchw, BatchLayout::Nhwc] {
        let mut decoder = JpegBatchDecoder::new({
            let mut options = j2k_jpeg::JpegBatchDecodeOptions::default();
            options.layout = layout;
            options
        });
        let result = decoder
            .decode(&inputs.map(JpegBatchInput::new))
            .expect("a bad header must not discard valid images");
        assert_eq!(
            result
                .errors()
                .iter()
                .map(|error| error.index)
                .collect::<Vec<_>>(),
            [1, 3, 4, 5]
        );
        assert_eq!(result.groups().len(), 1);
        assert_eq!(result.groups()[0].source_indices(), [0, 2, 6]);
        let rgb = decode_tile_rgb8_reference(BASELINE_420).0;
        let expected = if layout == BatchLayout::Nchw {
            planar_rgb8(&rgb)
        } else {
            rgb
        };
        assert_eq!(result.groups()[0].samples(), expected.repeat(3));
    }
}

#[test]
fn dense_batch_reports_unsupported_precision_before_sizing_output() {
    let twelve_bit = extended_12bit_rgb_8x8_jpeg();
    for dimensions in [(8, 8), (16_384, 16_384)] {
        let unsupported = j2k_jpeg::rewrite_sof_dimensions(&twelve_bit, dimensions)
            .expect("rewrite header without allocating pixels");
        assert_eq!(Decoder::inspect(&unsupported).unwrap().bit_depth, 12);
        for layout in [BatchLayout::Nchw, BatchLayout::Nhwc] {
            let mut decoder = JpegBatchDecoder::new({
                let mut options = j2k_jpeg::JpegBatchDecodeOptions::default();
                options.layout = layout;
                options
            });
            let result = decoder
                .decode(&[
                    JpegBatchInput::new(&unsupported),
                    JpegBatchInput::new(BASELINE_420),
                ])
                .expect("unsupported precision is an item error");
            assert_eq!(result.errors().len(), 1);
            assert!(matches!(
                result.errors()[0],
                j2k_core::TileBatchError {
                    index: 0,
                    source: JpegError::UnsupportedBitDepth { depth: 12 }
                }
            ));
            assert_eq!(result.groups().len(), 1);
            assert_eq!(result.groups()[0].source_indices(), [1]);
        }
    }
}

#[test]
fn dense_batch_reports_oversized_images_without_discarding_valid_members() {
    let oversized = j2k_jpeg::rewrite_sof_dimensions(BASELINE_420, (16_384, 16_384))
        .expect("rewrite header without allocating pixels");
    for layout in [BatchLayout::Nchw, BatchLayout::Nhwc] {
        let mut decoder = JpegBatchDecoder::new({
            let mut options = j2k_jpeg::JpegBatchDecodeOptions::default();
            options.layout = layout;
            options
        });
        let result = decoder
            .decode(&[
                JpegBatchInput::new(BASELINE_420),
                JpegBatchInput::new(&oversized),
                JpegBatchInput::new(BASELINE_420),
            ])
            .expect("an impossible image size is an item error");
        assert!(matches!(
            result.errors(),
            [j2k_core::TileBatchError {
                index: 1,
                source: JpegError::MemoryCapExceeded {
                    requested: 805_306_368,
                    cap: 536_870_912
                }
            }]
        ));
        assert_eq!(result.groups().len(), 1);
        assert_eq!(result.groups()[0].source_indices(), [0, 2]);
    }
}

#[test]
fn dense_batch_groups_by_size_and_keeps_the_rest_of_a_group_when_one_input_fails() {
    let small = fixtures::progressive_8x8_jpeg();
    let gray_pixels: Vec<u8> = (0..=255_u8).map(|i| i.wrapping_mul(7)).collect();
    let gray = encode_jpeg_baseline(
        JpegSamples::Gray8 {
            data: &gray_pixels,
            width: 16,
            height: 16,
        },
        JpegEncodeOptions {
            subsampling: JpegSubsampling::Gray,
            ..JpegEncodeOptions::default()
        },
    )
    .expect("grayscale JPEG")
    .data;
    let entropy_start = find_scan_ranges(BASELINE_420)
        .expect("scan ranges")
        .entropy_range
        .start;
    let truncated_scan = &BASELINE_420[..=entropy_start];
    assert!(
        Decoder::inspect(truncated_scan).is_ok(),
        "headers parse, so this input fails inside its group's decode"
    );
    let inputs: [&[u8]; 5] = [BASELINE_420, &small, truncated_scan, &gray, b"not a jpeg"];
    let rgb = decode_tile_rgb8_reference(BASELINE_420).0;
    let small_rgb = decode_tile_rgb8_reference(&small).0;
    let gray_rgb = decode_tile_rgb8_reference(&gray).0;

    for layout in [BatchLayout::Nhwc, BatchLayout::Nchw] {
        let arrange = |image: &[u8]| {
            if layout == BatchLayout::Nchw {
                planar_rgb8(image)
            } else {
                image.to_vec()
            }
        };
        let mut decoder = JpegBatchDecoder::new({
            let mut options = j2k_jpeg::JpegBatchDecodeOptions::default();
            options.layout = layout;
            options
        });
        let (groups, errors) = decoder
            .decode(&inputs.map(JpegBatchInput::new))
            .expect("batch infrastructure")
            .into_parts();

        let failed: Vec<usize> = errors.iter().map(|error| error.index).collect();
        assert_eq!(failed, [2, 4], "{layout:?}");
        assert_eq!(groups.len(), 2, "{layout:?}");
        assert_eq!(groups[0].dimensions(), (16, 16));
        assert_eq!(groups[0].source_indices(), [0, 3]);
        assert_eq!(
            groups[0].samples(),
            [arrange(&rgb), arrange(&gray_rgb)].concat(),
            "{layout:?}"
        );
        assert_eq!(groups[1].dimensions(), (8, 8));
        assert_eq!(groups[1].source_indices(), [1]);
        assert_eq!(groups[1].samples(), arrange(&small_rgb), "{layout:?}");
    }
}

/// RGB JPEGs of several sizes and samplings, so their decode times differ.
fn heterogeneous_jpegs() -> Vec<Vec<u8>> {
    let mut inputs = vec![BASELINE_420.to_vec()];
    for (seed, (width, height), subsampling) in [
        (1_u32, (48_u32, 40_u32), JpegSubsampling::Ybr444),
        (2, (96, 64), JpegSubsampling::Ybr420),
        (3, (24, 72), JpegSubsampling::Ybr422),
        (4, (128, 96), JpegSubsampling::Ybr444),
    ] {
        let pixels = (0..width * height * 3)
            .map(|index| u8::try_from((index * 7 + seed * 41 + index / 29) & 0xff).expect("masked"))
            .collect::<Vec<_>>();
        inputs.push(
            encode_jpeg_baseline(
                JpegSamples::Rgb8 {
                    data: &pixels,
                    width,
                    height,
                },
                JpegEncodeOptions {
                    subsampling,
                    ..JpegEncodeOptions::default()
                },
            )
            .expect("encode heterogeneous JPEG")
            .data,
        );
    }
    inputs
}

#[test]
fn session_batches_keep_order_and_bytes_for_every_worker_shape() {
    let inputs = heterogeneous_jpegs();
    let references = inputs
        .iter()
        .map(|input| decode_tile_rgb8_reference(input))
        .collect::<Vec<_>>();
    for workers in [None, Some(1_usize), Some(2), Some(3), Some(7), Some(18)] {
        let mut session = JpegBatchSession::new(TileBatchOptions {
            workers: workers.and_then(NonZeroUsize::new),
        });
        let count = workers.unwrap_or(4);
        for job_count in [1, count.saturating_sub(1).max(1), count, count + 1, 24] {
            let order = (0..job_count)
                .map(|job| (job * 3 + job / 4) % inputs.len())
                .collect::<Vec<_>>();
            let mut outputs = order
                .iter()
                .map(|&input| vec![0_u8; references[input].0.len()])
                .collect::<Vec<_>>();
            let outcomes = {
                let mut jobs = order
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(&input, out)| TileDecodeJob {
                        input: &inputs[input],
                        out: out.as_mut_slice(),
                        stride: references[input].1,
                    })
                    .collect::<Vec<_>>();
                session
                    .decode_tiles_into(&mut jobs, PixelFormat::Rgb8)
                    .expect("heterogeneous session batch")
            };
            assert_eq!(outcomes.len(), job_count);
            if let Some(workers) = workers {
                assert_eq!(session.worker_count(), workers.min(job_count));
            }
            for (job, (&input, out)) in order.iter().zip(&outputs).enumerate() {
                assert_eq!(
                    *out, references[input].0,
                    "job {job} of {job_count} on {workers:?} workers"
                );
            }
        }
    }
}

#[test]
fn session_reports_the_first_failing_tile_on_every_run() {
    let inputs = heterogeneous_jpegs();
    let references = inputs
        .iter()
        .map(|input| decode_tile_rgb8_reference(input))
        .collect::<Vec<_>>();
    let failing = [5_usize, 9, 17];
    for workers in [None, Some(2_usize), Some(3), Some(7), Some(18)] {
        let mut session = JpegBatchSession::new(TileBatchOptions {
            workers: workers.and_then(NonZeroUsize::new),
        });
        for _ in 0..3 {
            let mut outputs = (0..24)
                .map(|job| vec![0_u8; references[job % inputs.len()].0.len()])
                .collect::<Vec<_>>();
            let error = {
                let mut jobs = outputs
                    .iter_mut()
                    .enumerate()
                    .map(|(job, out)| TileDecodeJob {
                        input: if failing.contains(&job) {
                            b"not a jpeg".as_slice()
                        } else {
                            inputs[job % inputs.len()].as_slice()
                        },
                        out: out.as_mut_slice(),
                        stride: references[job % inputs.len()].1,
                    })
                    .collect::<Vec<_>>();
                session
                    .decode_tiles_into(&mut jobs, PixelFormat::Rgb8)
                    .expect_err("failing tiles")
            };
            assert_eq!(
                error.tile_error().map(|error| error.index),
                Some(failing[0]),
                "{workers:?} workers"
            );
        }
    }
}
