// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::entropy::sequential::restart_checkpoint_from_index;
use crate::error::Warning;
use crate::output::OutputWriter;
use alloc::vec;
use alloc::vec::Vec;
use j2k_core::CodecContext;

fn minimal_baseline_jpeg() -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&[0xFF, 0xD8]);
    v.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
    v.extend(core::iter::repeat_n(1u8, 64));
    v.extend_from_slice(&[
        0xFF,
        0xC0,
        0x00,
        17,
        8,
        0,
        16,
        0,
        16,
        3,
        1,
        (2 << 4) | 2,
        0,
        2,
        (1 << 4) | 1,
        0,
        3,
        (1 << 4) | 1,
        0,
    ]);
    v.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 20, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xAA,
    ]);
    v.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 20, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xBB,
    ]);
    v.extend_from_slice(&[0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0]);
    v.extend_from_slice(&[0x00, 0xFF, 0xD9]);
    v
}

fn baseline_jpeg_with_dimensions(width: u16, height: u16) -> Vec<u8> {
    let mut bytes = minimal_baseline_jpeg();
    let sof = bytes
        .windows(2)
        .position(|w| w == [0xFF, 0xC0])
        .expect("SOF0 marker");
    bytes[sof + 5..sof + 7].copy_from_slice(&height.to_be_bytes());
    bytes[sof + 7..sof + 9].copy_from_slice(&width.to_be_bytes());
    bytes
}

fn dc_only_420_jpeg(width: u16, height: u16) -> Vec<u8> {
    let [height_hi, height_lo] = height.to_be_bytes();
    let [width_hi, width_lo] = width.to_be_bytes();
    let mut v = Vec::new();
    v.extend_from_slice(&[0xFF, 0xD8]);
    v.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
    v.extend(core::iter::repeat_n(1u8, 64));
    v.extend_from_slice(&[
        0xFF,
        0xC0,
        0x00,
        17,
        8,
        height_hi,
        height_lo,
        width_hi,
        width_lo,
        3,
        1,
        (2 << 4) | 2,
        0,
        2,
        (1 << 4) | 1,
        0,
        3,
        (1 << 4) | 1,
        0,
    ]);
    v.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 20, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    v.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 20, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    v.extend_from_slice(&[0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0]);

    let mcus_per_row = u32::from(width).div_ceil(16);
    let mcu_rows = u32::from(height).div_ceil(16);
    let entropy_bits = mcus_per_row * mcu_rows * 12;
    // Exactly the MCUs' bytes: anything more before EOI is extraneous data.
    let entropy_bytes = (entropy_bits as usize).div_ceil(8);
    v.extend(core::iter::repeat_n(0u8, entropy_bytes));
    v.extend_from_slice(&[0xFF, 0xD9]);
    v
}

#[test]
fn decoder_new_succeeds_on_baseline_stream() {
    let bytes = minimal_baseline_jpeg();
    let dec = Decoder::new(&bytes).unwrap();
    assert_eq!(dec.info().dimensions, (16, 16));
}

#[test]
fn decoder_context_cache_preserves_current_header_warnings() {
    let mut bytes = minimal_baseline_jpeg();
    bytes.splice(2..2, [0xFF, 0xED, 0x00, 0x02]);
    let mut ctx = DecoderContext::new();

    let first = Decoder::from_view_in_context(JpegView::parse(&bytes).unwrap(), &mut ctx).unwrap();
    let second = Decoder::from_view_in_context(JpegView::parse(&bytes).unwrap(), &mut ctx).unwrap();

    let expected = [Warning::UnknownAppMarker {
        marker: 0xED,
        size: 0,
    }];
    assert_eq!(first.warnings.as_slice(), expected);
    assert_eq!(second.warnings.as_slice(), expected);
    assert!(ctx.cache_stats().hits >= 1);
}

#[test]
fn owned_baseline_decode_with_huge_dimensions_errors_before_allocating() {
    let bytes = baseline_jpeg_with_dimensions(65_500, 65_500);
    let dec = Decoder::new(&bytes).expect("huge baseline header should parse");

    let err = dec
        .decode_request(DecodeRequest::full(PixelFormat::Rgb8))
        .unwrap_err();

    assert!(
        matches!(err, JpegError::MemoryCapExceeded { .. }),
        "expected MemoryCapExceeded before owned output allocation, got {err:?}"
    );
}

#[test]
fn owned_baseline_region_decode_with_huge_dimensions_errors_before_allocating() {
    let bytes = baseline_jpeg_with_dimensions(65_500, 65_500);
    let dec = Decoder::new(&bytes).expect("huge baseline header should parse");

    let err = dec
        .decode_request(DecodeRequest::region(
            PixelFormat::Rgb8,
            Rect::full(dec.info().dimensions),
        ))
        .unwrap_err();

    assert!(
        matches!(err, JpegError::MemoryCapExceeded { .. }),
        "expected MemoryCapExceeded before region output allocation, got {err:?}"
    );
}

#[test]
fn owned_decode_external_live_boundary_counts_output_and_scratch_exactly() {
    let dec = Decoder::new(j2k_test_support::JPEG_BASELINE_420_16X16).expect("fixture decoder");
    let request = DecodeRequest::full(PixelFormat::Rgb8);
    let output_bytes = 16 * 16 * 3;
    let scratch_bytes = dec.plan.scratch_bytes;
    let workspace_cap = dec.decode_workspace_cap().expect("workspace cap");
    let external_live = workspace_cap - output_bytes - scratch_bytes;

    let (decoded, outcome) = dec
        .decode_request_with_external_live(request, external_live)
        .expect("exact external + output + scratch boundary");
    assert_eq!(decoded.len(), output_bytes);
    assert_eq!(outcome.decoded, Rect::full((16, 16)));

    assert!(matches!(
        dec.decode_request_with_external_live(request, external_live + 1),
        Err(JpegError::MemoryCapExceeded { requested, cap })
            if requested == workspace_cap + 1 && cap == workspace_cap
    ));
}

fn minimal_lossless_jpeg(width: u16, height: u16, precision: u8, sampling_420: bool) -> Vec<u8> {
    let [height_hi, height_lo] = height.to_be_bytes();
    let [width_hi, width_lo] = width.to_be_bytes();
    let mut v = Vec::new();
    v.extend_from_slice(&[0xFF, 0xD8]);
    let first_sampling = if sampling_420 {
        (2 << 4) | 2
    } else {
        (1 << 4) | 1
    };
    v.extend_from_slice(&[
        0xFF,
        0xC3,
        0x00,
        17,
        precision,
        height_hi,
        height_lo,
        width_hi,
        width_lo,
        3,
        1,
        first_sampling,
        0,
        2,
        (1 << 4) | 1,
        0,
        3,
        (1 << 4) | 1,
        0,
    ]);
    v.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 20, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    // SOS: predictor 1 (ss=1), point transform 0.
    v.extend_from_slice(&[0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 1, 0, 0]);
    v.extend_from_slice(&[0x00, 0x00, 0xFF, 0xD9]);
    v
}

#[test]
fn lossless_sampled_plan_with_huge_dimensions_is_rejected_by_memory_cap() {
    // 65500x65500 lossless 16-bit 4:2:0: the sampled-color decode path
    // would allocate ~12.9 GB of full-frame planes. Plan build must refuse.
    let bytes = minimal_lossless_jpeg(65_500, 65_500, 16, true);
    match Decoder::new(&bytes) {
        Err(JpegError::MemoryCapExceeded { .. }) => {}
        other => panic!("expected MemoryCapExceeded at plan build, got {other:?}"),
    }
}

#[test]
fn lossless_sampled_plan_with_small_dimensions_still_parses() {
    let bytes = minimal_lossless_jpeg(16, 16, 16, true);
    let dec = Decoder::new(&bytes).expect("small lossless stream should parse");
    assert_eq!(dec.info().dimensions, (16, 16));
    assert!(
        dec.plan.scratch_bytes > 0,
        "sampled lossless plan must report scratch"
    );
}

#[test]
fn extended12_plan_with_huge_dimensions_is_rejected_by_memory_cap() {
    // 65500x65500 Extended12 4:2:0: the sequential 12-bit path allocates
    // full-frame u16 planes (~13 GB). Plan build must refuse.
    let mut bytes = minimal_baseline_jpeg();
    let p = bytes.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    bytes[p + 1] = 0xC1;
    bytes[p + 4] = 12;
    bytes[p + 5..p + 7].copy_from_slice(&65_500u16.to_be_bytes());
    bytes[p + 7..p + 9].copy_from_slice(&65_500u16.to_be_bytes());
    match Decoder::new(&bytes) {
        Err(JpegError::MemoryCapExceeded { .. }) => {}
        other => panic!("expected MemoryCapExceeded at plan build, got {other:?}"),
    }
}

#[test]
fn lossless_gray16_region_scaled_with_huge_dimensions_errors_before_allocating() {
    // Grayscale direct decode streams to the caller's buffer, so plan
    // scratch stays 0 — but the region/scaled path materializes the full
    // frame (~8.6 GB here) and must be stopped at the allocation site.
    let mut bytes = minimal_lossless_jpeg(65_500, 65_500, 16, false);
    let p = bytes.windows(2).position(|w| w == [0xFF, 0xC3]).unwrap();
    // Rewrite SOF to a single grayscale component.
    bytes[p + 3] = 11;
    bytes[p + 9] = 1;
    bytes[p + 10] = 1;
    bytes[p + 11] = (1 << 4) | 1;
    bytes[p + 12] = 0;
    bytes.splice(p + 13..p + 19, core::iter::empty());
    let p = bytes.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    bytes.splice(
        p..p + 14,
        [0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 1, 0, 0].iter().copied(),
    );
    let dec = Decoder::new(&bytes).expect("huge lossless gray stream should parse");
    let roi = Rect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let mut out = vec![0u8; 16 * 16 * 2];
    let err = dec
        .decode_region_scaled_into(&mut out, 16 * 2, PixelFormat::Gray16, roi, Downscale::Half)
        .unwrap_err();
    assert!(
        matches!(err, JpegError::MemoryCapExceeded { .. }),
        "expected MemoryCapExceeded, got {err:?}"
    );
}

#[test]
fn decoder_new_rejects_fractional_extended12_ycbcr_sampling_with_not_implemented() {
    let mut bytes = minimal_baseline_jpeg();
    let p = bytes.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    bytes[p + 1] = 0xC1;
    bytes[p + 4] = 12;
    // Every whole-ratio 12-bit layout, 4:4:0 included, decodes. A 2x1
    // component under a 3x1 maximum needs a fractional ratio, which
    // libjpeg-turbo rejects too.
    bytes[p + 11] = (3 << 4) | 1;
    bytes[p + 14] = (2 << 4) | 1;

    let err = Decoder::new(&bytes).unwrap_err();

    assert!(err.is_not_implemented());
}

#[test]
fn decoder_new_rejects_arithmetic_as_unsupported() {
    let mut bytes = minimal_baseline_jpeg();
    let p = bytes.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    bytes[p + 1] = 0xC9;
    let err = Decoder::new(&bytes).unwrap_err();
    assert!(err.is_unsupported());
}

#[test]
fn decode_outcome_carries_rect_and_warnings() {
    let outcome = DecodeOutcome {
        recovered: false,
        decoded: Rect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        },
        warnings: vec![Warning::MissingEoi],
    };
    assert_eq!(outcome.decoded.w, 16);
    assert_eq!(outcome.warnings.len(), 1);
}

#[test]
fn decode_into_rejects_undersized_buffer() {
    let bytes = minimal_baseline_jpeg();
    let dec = Decoder::new(&bytes).unwrap();
    let mut buf = vec![0u8; 4];
    let err = dec
        .decode_into(&mut buf, 48, PixelFormat::Rgb8)
        .unwrap_err();
    assert!(matches!(err, JpegError::OutputBufferTooSmall { .. }));
}

#[test]
fn decode_into_rejects_invalid_stride() {
    let bytes = minimal_baseline_jpeg();
    let dec = Decoder::new(&bytes).unwrap();
    let mut buf = vec![0u8; 16 * 16 * 3];
    let err = dec
        .decode_into(&mut buf, 10, PixelFormat::Rgb8)
        .unwrap_err();
    assert!(matches!(err, JpegError::InvalidStride { .. }));
}

#[test]
fn decode_into_output_format_writes_custom_rgba_alpha() {
    let bytes = dc_only_420_jpeg(16, 16);
    let dec = Decoder::new(&bytes).unwrap();
    let (w, h) = dec.info().dimensions;
    let mut pool = ScratchPool::new();
    let mut buf = vec![0u8; (w * h * 4) as usize];

    dec.decode_into_output_format_with_scratch(
        &mut pool,
        &mut buf,
        (w * 4) as usize,
        OutputFormat::Rgba8 { alpha: 200 },
    )
    .unwrap();

    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * w as usize + x) * 4;
            assert_eq!(buf[idx + 3], 200, "pixel ({x},{y}) alpha");
        }
    }
}

#[test]
fn decode_region_output_format_writes_custom_rgba_alpha() {
    let bytes = dc_only_420_jpeg(16, 16);
    let dec = Decoder::new(&bytes).unwrap();
    let roi = Rect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let mut pool = ScratchPool::new();
    let mut buf = vec![0u8; (roi.w * roi.h * 4) as usize];

    dec.decode_region_into_output_format_with_scratch(
        &mut pool,
        &mut buf,
        (roi.w * 4) as usize,
        OutputFormat::Rgba8 { alpha: 123 },
        roi,
    )
    .unwrap();

    for y in 0..roi.h as usize {
        for x in 0..roi.w as usize {
            let idx = (y * roi.w as usize + x) * 4;
            assert_eq!(buf[idx + 3], 123, "pixel ({x},{y}) alpha");
        }
    }
}

#[test]
fn restart_checkpoints_come_from_the_cached_index_after_the_first_seek() {
    let bytes = j2k_test_support::restart_coded_grayscale_jpeg(40, 24);
    let dec = Decoder::new(&bytes).expect("decoder");
    let scan = &dec.bytes[dec.plan.scan_offset..];
    let index = dec.restart_index().expect("index").expect("restart-coded");
    let seek = |target| dec.checkpoint_for_mcu(scan, target, 0).expect("seek");
    assert_eq!(seek(7), None, "the first seek scans only up to its marker");
    assert!(!dec.cpu_entropy_checkpoints.has_restart_index());
    for pass in 0..2 {
        for target in 0..=15 {
            assert_eq!(
                seek(target),
                restart_checkpoint_from_index(&index, target),
                "pass {pass} target {target}"
            );
        }
        assert!(dec.cpu_entropy_checkpoints.has_restart_index());
    }
    assert!((1..15).all(|target| seek(target).is_some()));
}

#[test]
fn restart_checkpoint_budget_keeps_the_second_seek_uncached() {
    use crate::context::MAX_DECODER_CONTEXT_ALLOCATION_BYTES;
    use j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES as CAP;

    let bytes = j2k_test_support::restart_coded_grayscale_jpeg(40, 24);
    let dec = Decoder::new(&bytes).expect("decoder");
    let scan = &bytes[dec.plan.scan_offset..];
    let retained = dec
        .retained_allocation_bytes_excluding_cpu_checkpoint_cache()
        .expect("retained decoder bytes");
    let index_bytes = restart_index_allocation_bytes(&dec.info, dec.plan.restart_interval)
        .expect("restart index estimate");
    assert!(index_bytes > 0);
    let external = CAP - MAX_DECODER_CONTEXT_ALLOCATION_BYTES - retained - (index_bytes - 1);

    for seek in 0..3 {
        assert_eq!(
            dec.checkpoint_for_mcu(scan, 7, external)
                .expect("budget pressure keeps the lenient seek"),
            None,
            "seek {seek} must use the uncached marker scan"
        );
        assert!(!dec.cpu_entropy_checkpoints.has_restart_index());
        assert_eq!(
            dec.cpu_entropy_checkpoints
                .retained_allocation_bytes()
                .expect("retained cache bytes"),
            0
        );
    }
}

#[test]
fn malformed_restart_numbering_keeps_the_lenient_restart_seek() {
    let mut bytes = j2k_test_support::restart_coded_grayscale_jpeg(40, 24);
    let second_rst = bytes
        .windows(2)
        .position(|pair| pair == [0xff, 0xd1])
        .expect("second restart marker");
    bytes[second_rst + 1] = 0xd5;
    let dec = Decoder::new(&bytes).expect("decoder");
    assert!(dec.restart_index().is_err());
    let scan = &dec.bytes[dec.plan.scan_offset..];
    for target in 0..=15 {
        assert_eq!(
            dec.checkpoint_for_mcu(scan, target, 0).expect("seek"),
            None,
            "{target}"
        );
    }
    assert!(!dec.cpu_entropy_checkpoints.has_restart_index());
}

#[test]
fn large_fast_420_region_decode_populates_cpu_entropy_checkpoints() {
    let bytes = dc_only_420_jpeg(1024, 2048);
    let dec = Decoder::new(&bytes).expect("decoder");
    assert!(dec.plan.matches_fast_420_shape());

    let roi = Rect {
        x: 64,
        y: 1536,
        w: 64,
        h: 64,
    };
    let mut out = vec![0u8; roi.w as usize * roi.h as usize * 3];
    let mut pool = ScratchPool::new();
    dec.decode_region_into_with_scratch(
        &mut pool,
        &mut out,
        roi.w as usize * 3,
        PixelFormat::Rgb8,
        roi,
    )
    .expect("deep ROI decode");

    let grid = crate::internal::checkpoint::CheckpointGrid::for_plan(&dec.plan);
    let published = dec.cpu_entropy_checkpoints.published().len();
    assert!(published > grid.slot_at_or_before(CPU_ROI_CHECKPOINT_MIN_TARGET_MCUS));
}

#[test]
fn decoder_retained_bytes_are_owned_metadata_without_the_context_reserve() {
    let mut first_retained = None;
    for bytes in [dc_only_420_jpeg(16, 16), dc_only_420_jpeg(1024, 2048)] {
        let dec = Decoder::new(&bytes).expect("decoder");
        let huffman_bytes = dec
            .plan
            .huffman_tables
            .retained_allocation_bytes()
            .expect("Huffman bytes");
        let expected = dec.plan.retained_allocation_bytes().expect("plan bytes")
            + dec.warnings.capacity() * core::mem::size_of::<Warning>();
        let retained = dec
            .retained_allocation_bytes_excluding_cpu_checkpoint_cache()
            .expect("retained bytes");
        assert_eq!(retained, expected);
        let non_huffman_bytes = retained
            .checked_sub(huffman_bytes)
            .expect("Huffman bytes are part of retained metadata");
        if let Some((first_retained, first_huffman, first_non_huffman)) = first_retained {
            assert!(
                huffman_bytes > first_huffman,
                "large custom-table fixture must select wider Huffman metadata"
            );
            assert_eq!(
                non_huffman_bytes, first_non_huffman,
                "pixel dimensions must not retain storage outside selected Huffman metadata"
            );
            assert_eq!(
                retained - first_retained,
                huffman_bytes - first_huffman,
                "all dimension-dependent retained bytes must be owned Huffman metadata"
            );
        } else {
            first_retained = Some((retained, huffman_bytes, non_huffman_bytes));
        }
    }
}

#[test]
fn cpu_checkpoint_budget_charges_the_shared_context_reserve_once() {
    use crate::context::MAX_DECODER_CONTEXT_ALLOCATION_BYTES;
    use j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES as CAP;

    let bytes = dc_only_420_jpeg(1024, 2048);
    let target_mcu = CPU_ROI_CHECKPOINT_MIN_TARGET_MCUS + 5;
    let headroom = 64 * 1024;
    let decode_phase_bytes = |reserve_room: usize| {
        let dec = Decoder::new(&bytes).expect("decoder");
        let retained = dec
            .retained_allocation_bytes_excluding_cpu_checkpoint_cache()
            .expect("retained bytes");
        let external = CAP - reserve_room - retained - headroom;
        let scan_bytes = &bytes[dec.plan.scan_offset..];
        dec.checkpoint_for_mcu(scan_bytes, target_mcu, external)
    };

    // Room for one reserve beside the decode phase: the cache may grow.
    assert!(decode_phase_bytes(MAX_DECODER_CONTEXT_ALLOCATION_BYTES)
        .expect("one context reserve fits")
        .is_some());
    // No room for the reserve: growth must fail with a typed cap error.
    assert!(matches!(
        decode_phase_bytes(0),
        Err(JpegError::MemoryCapExceeded { cap: CAP, .. })
    ));
}

#[derive(Default)]
struct GrayRows {
    rows: Vec<(u32, Vec<u8>)>,
}

impl OutputWriter for GrayRows {
    fn write_rgb_row(
        &mut self,
        _y: u32,
        _r_row: &[u8],
        _g_row: &[u8],
        _b_row: &[u8],
    ) -> Result<(), JpegError> {
        unreachable!("gray test writer should not receive rgb rows");
    }

    fn write_ycbcr_row(
        &mut self,
        _y: u32,
        _y_row: &[u8],
        _cb_row: &[u8],
        _cr_row: &[u8],
    ) -> Result<(), JpegError> {
        unreachable!("gray test writer should not receive ycbcr rows");
    }

    fn write_gray_row(&mut self, y: u32, gray_row: &[u8]) -> Result<(), JpegError> {
        self.rows.push((y, gray_row.to_vec()));
        Ok(())
    }
}

#[test]
fn cropped_writer_honors_source_window_origin() {
    let inner = GrayRows::default();
    let rect = Rect {
        x: 6,
        y: 1,
        w: 2,
        h: 1,
    };
    let mut writer = CroppedWriter::new(inner, rect, 4, 4).unwrap();

    writer
        .write_gray_row(1, &[10, 20, 30, 40])
        .expect("crop write must succeed");

    assert_eq!(writer.inner.rows, vec![(0, vec![30, 40])]);
}

fn decode_generic_region_with_mode(
    decoder: &Decoder<'_>,
    scan_bytes: &[u8],
    output_rect: Rect,
    source_x0: u32,
    source_width: u32,
    interleaved: bool,
) -> (Vec<u8>, Vec<Warning>) {
    let stride = output_rect.w as usize * 3;
    let mut output = vec![0u8; stride * output_rect.h as usize];
    let warnings = {
        let base = Rgb8Writer::new(&mut output, stride, output_rect.w);
        let mut writer = CroppedWriter::new(base, output_rect, source_x0, source_width)
            .expect("bounded crop writer");
        let mut pool = ScratchPool::new();
        if interleaved {
            decode_scan_baseline_rgb(
                &decoder.plan,
                decoder.backend,
                scan_bytes,
                &mut pool,
                &mut writer,
                DownscaleFactor::Full,
                output_rect,
            )
        } else {
            decode_scan_baseline(
                &decoder.plan,
                decoder.backend,
                scan_bytes,
                &mut pool,
                &mut writer,
                DownscaleFactor::Full,
                output_rect,
            )
        }
        .expect("generic region decode")
    };
    (output, warnings)
}

#[test]
fn shared_generic_scan_driver_preserves_restart_region_output_mode_parity() {
    let bytes = j2k_test_support::JPEG_BASELINE_420_RESTART_32X16;
    let decoder = Decoder::new(bytes).expect("restart-coded fixture must parse");
    let output_rect = Rect {
        x: 3,
        y: 2,
        w: 23,
        h: 13,
    };
    let scan_bytes = &decoder.bytes[decoder.plan.scan_offset..];
    let region = stripe_region_layout(&decoder.plan, DownscaleFactor::Full, output_rect);

    let component_rows = decode_generic_region_with_mode(
        &decoder,
        scan_bytes,
        output_rect,
        region.source_x0,
        region.source_width,
        false,
    );
    let interleaved = decode_generic_region_with_mode(
        &decoder,
        scan_bytes,
        output_rect,
        region.source_x0,
        region.source_width,
        true,
    );

    assert_eq!(component_rows, interleaved);
}
