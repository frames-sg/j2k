// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-side validation the Metal kernels depend on, checked through the
//! public API.
//!
//! GPU kernels have no bounds traps and their output buffers are reused across
//! images, so these properties are enforced before a kernel is planned:
//!
//! - a region that is empty or leaves its image is rejected with the CPU
//!   decoder's `RectOutOfBounds`, never answered with pixels the output buffer
//!   held from an earlier image;
//! - a reusable batch output with fewer slots than tiles is rejected before any
//!   tile is copied into it;
//! - a restart interval reads only its own entropy bytes, so a short interval
//!   decodes exactly as the CPU decoder decodes it.
#![cfg(target_os = "macos")]

use j2k_core::{
    BackendRequest, BufferError, DeviceSubmission, DeviceSurface, Downscale, ImageDecodeSubmit,
    PixelFormat, Rect, SurfaceResidency,
};
use j2k_jpeg::{
    encode_jpeg_baseline, JpegBackend, JpegEncodeOptions, JpegError, JpegSamples, JpegSubsampling,
};
use j2k_jpeg_metal::{
    Codec, Decoder, Error, MetalBackendSession, MetalBatchOutputBuffer, MetalBatchTextureOutput,
    MetalBufferBatchTarget, MetalDecodeRequest, MetalSession, Rgb8MetalBatchOp,
    Rgb8MetalBatchRequest, Rgb8MetalBatchSource, Surface,
};
use objc2_metal::MTLBuffer;

/// Colour of the image decoded first, whose pixels must never reappear.
const EARLIER: [u8; 3] = [200, 30, 90];
/// Colour of the small image whose region request leaves the image.
const SMALL: [u8; 3] = [10, 220, 40];

const COLOR_SUBSAMPLINGS: [JpegSubsampling; 3] = [
    JpegSubsampling::Ybr444,
    JpegSubsampling::Ybr420,
    JpegSubsampling::Ybr422,
];

fn should_run_metal_runtime() -> bool {
    j2k_test_support::metal_runtime_gate(module_path!())
}

fn solid_jpeg(dimensions: (u32, u32), rgb: [u8; 3], subsampling: JpegSubsampling) -> Vec<u8> {
    let pixels = dimensions.0 as usize * dimensions.1 as usize;
    let data = rgb.repeat(pixels);
    encode_jpeg_baseline(
        JpegSamples::Rgb8 {
            data: &data,
            width: dimensions.0,
            height: dimensions.1,
        },
        JpegEncodeOptions {
            quality: 95,
            subsampling,
            restart_interval: None,
            backend: JpegBackend::Cpu,
        },
    )
    .expect("encode solid JPEG")
    .data
}

fn gray_jpeg(dimensions: (u32, u32), value: u8) -> Vec<u8> {
    let data = [value].repeat(dimensions.0 as usize * dimensions.1 as usize);
    encode_jpeg_baseline(
        JpegSamples::Gray8 {
            data: &data,
            width: dimensions.0,
            height: dimensions.1,
        },
        JpegEncodeOptions {
            quality: 95,
            subsampling: JpegSubsampling::Gray,
            restart_interval: None,
            backend: JpegBackend::Cpu,
        },
    )
    .expect("encode grayscale JPEG")
    .data
}

fn is_near(pixel: &[u8], rgb: [u8; 3]) -> bool {
    pixel
        .iter()
        .zip(rgb)
        .all(|(actual, expected)| actual.abs_diff(expected) <= 6)
}

fn assert_all_near(surface: &Surface, rgb: [u8; 3], what: &str) {
    let bytes = surface.as_bytes().expect("surface bytes");
    assert!(
        bytes
            .as_chunks::<3>()
            .0
            .iter()
            .all(|pixel| is_near(pixel, rgb)),
        "{what}: every pixel must be {rgb:?}"
    );
}

#[track_caller]
fn assert_region_rejected<T>(result: Result<T, Error>, roi: Rect, dimensions: (u32, u32)) {
    match result {
        Err(Error::Decode(JpegError::RectOutOfBounds {
            rect,
            width,
            height,
        })) => {
            assert_eq!(Rect::from(rect), roi);
            assert_eq!((width, height), dimensions);
        }
        Err(error) => panic!("region {roi:?} must report RectOutOfBounds, got: {error}"),
        Ok(_) => panic!("region {roi:?} of a {dimensions:?} image must be rejected"),
    }
}

/// Regions that have no pixels or are not inside a 64x64 image.
fn undecodable_regions() -> [Rect; 6] {
    [
        // Far larger than the image: the audit's reproducer.
        Rect {
            x: 0,
            y: 0,
            w: 2048,
            h: 1024,
        },
        // One column and one row past the edge.
        Rect {
            x: 0,
            y: 0,
            w: 65,
            h: 65,
        },
        // Starts inside, ends outside.
        Rect {
            x: 32,
            y: 32,
            w: 64,
            h: 64,
        },
        // Starts outside.
        Rect {
            x: 64,
            y: 0,
            w: 8,
            h: 8,
        },
        // Offset plus size overflows u32.
        Rect {
            x: u32::MAX,
            y: 0,
            w: 1,
            h: 1,
        },
        // No pixels.
        Rect {
            x: 0,
            y: 0,
            w: 0,
            h: 16,
        },
    ]
}

#[test]
fn session_region_outside_a_small_image_is_rejected_after_a_larger_decode() {
    if !should_run_metal_runtime() {
        return;
    }
    let backend = MetalBackendSession::system_default().expect("Metal backend session");
    let roi = Rect {
        x: 0,
        y: 0,
        w: 2048,
        h: 1024,
    };
    for subsampling in COLOR_SUBSAMPLINGS {
        let mut session = MetalSession::with_backend_session(backend.clone());
        let earlier = solid_jpeg((2048, 1024), EARLIER, subsampling);
        let small = solid_jpeg((64, 64), SMALL, subsampling);

        // Image A fills a pooled 1.5 MiB output, which returns to the pool
        // when its surface drops.
        let mut earlier_decoder = Decoder::new(&earlier).expect("earlier decoder");
        let surface = earlier_decoder
            .submit_region_scaled_to_device(
                &mut session,
                PixelFormat::Rgb8,
                roi,
                Downscale::Half,
                BackendRequest::Metal,
            )
            .expect("submit earlier image")
            .wait()
            .expect("decode earlier image");
        assert_eq!(surface.dimensions(), (1024, 512));
        assert_eq!(surface.residency(), SurfaceResidency::MetalResidentDecode);
        assert_all_near(&surface, EARLIER, "earlier image");
        drop(surface);

        // The same region of the 64x64 image B lies outside it.
        let mut small_decoder = Decoder::new(&small).expect("small decoder");
        let result = small_decoder
            .submit_region_scaled_to_device(
                &mut session,
                PixelFormat::Rgb8,
                roi,
                Downscale::Half,
                BackendRequest::Metal,
            )
            .and_then(DeviceSubmission::wait);
        assert_region_rejected(result, roi, (64, 64));
    }
}

#[test]
fn single_metal_region_requests_match_the_cpu_region_contract() {
    if !should_run_metal_runtime() {
        return;
    }
    for subsampling in COLOR_SUBSAMPLINGS {
        let small = solid_jpeg((64, 64), SMALL, subsampling);
        let mut decoder = Decoder::new(&small).expect("decoder");
        for roi in undecodable_regions() {
            for scale in [Downscale::None, Downscale::Half, Downscale::Eighth] {
                let request = |backend| {
                    if scale == Downscale::None {
                        MetalDecodeRequest::region(PixelFormat::Rgb8, roi, backend)
                    } else {
                        MetalDecodeRequest::region_scaled(PixelFormat::Rgb8, roi, scale, backend)
                    }
                };
                let Err(cpu) = decoder.decode_request_to_device(request(BackendRequest::Cpu))
                else {
                    panic!("the CPU decoder must reject {roi:?}");
                };
                let metal = decoder.decode_request_to_device(request(BackendRequest::Metal));
                let metal_error = metal
                    .as_ref()
                    .err()
                    .map(ToString::to_string)
                    .unwrap_or_default();
                assert_region_rejected(metal, roi, (64, 64));
                assert_eq!(metal_error, cpu.to_string());
            }
        }

        // The whole image and an interior window still decode on Metal.
        for roi in [
            Rect {
                x: 0,
                y: 0,
                w: 64,
                h: 64,
            },
            Rect {
                x: 24,
                y: 16,
                w: 40,
                h: 48,
            },
        ] {
            let surface = decoder
                .decode_request_to_device(MetalDecodeRequest::region_scaled(
                    PixelFormat::Rgb8,
                    roi,
                    Downscale::Half,
                    BackendRequest::Metal,
                ))
                .expect("in-image region decodes");
            assert_eq!(surface.dimensions(), (roi.w / 2, roi.h / 2));
            assert_all_near(&surface, SMALL, "in-image region");
        }
    }
}

#[test]
fn reusable_buffer_batch_reports_each_region_outside_its_image() {
    if !should_run_metal_runtime() {
        return;
    }
    let backend = MetalBackendSession::system_default().expect("Metal backend session");
    let roi = Rect {
        x: 0,
        y: 0,
        w: 512,
        h: 512,
    };
    for subsampling in COLOR_SUBSAMPLINGS {
        let earlier = solid_jpeg((512, 512), EARLIER, subsampling);
        let small = solid_jpeg((16, 16), SMALL, subsampling);
        let mut output =
            MetalBatchOutputBuffer::new_rgb8_tiles(&backend, (256, 256), 2).expect("output");
        let decode = |inputs: &[&[u8]], output: &mut MetalBatchOutputBuffer| {
            Codec::decode_rgb8_region_scaled_batch_into_resizable_metal_buffer_with_session(
                inputs,
                roi,
                Downscale::Half,
                output,
                &backend,
            )
        };

        // The caller's buffer now holds image A in both slots.
        let results = decode(&[&earlier, &earlier], &mut output).expect("earlier batch");
        for result in &results {
            assert_all_near(
                result.as_ref().expect("earlier tile"),
                EARLIER,
                "earlier tile",
            );
        }
        drop(results);

        // Neither tile of the second batch has the region.
        let results = decode(&[&small, &small], &mut output).expect("batch of small images");
        assert_eq!(results.len(), 2);
        for result in results {
            assert_region_rejected(result, roi, (16, 16));
        }

        // A batch that mixes both decodes the valid tile and rejects the other.
        let mut results = decode(&[&earlier, &small], &mut output).expect("mixed batch");
        assert_eq!(results.len(), 2);
        assert_region_rejected(results.pop().expect("second result"), roi, (16, 16));
        let valid = results
            .pop()
            .expect("first result")
            .expect("the in-image tile still decodes");
        assert_eq!(valid.dimensions(), (256, 256));
        assert_all_near(&valid, EARLIER, "in-image tile of a mixed batch");
    }
}

#[test]
fn texture_batch_reports_each_region_outside_its_image() {
    if !should_run_metal_runtime() {
        return;
    }
    let backend = MetalBackendSession::system_default().expect("Metal backend session");
    let roi = Rect {
        x: 0,
        y: 0,
        w: 512,
        h: 512,
    };
    for subsampling in COLOR_SUBSAMPLINGS {
        let earlier = solid_jpeg((512, 512), EARLIER, subsampling);
        let small = solid_jpeg((16, 16), SMALL, subsampling);
        let mut output =
            MetalBatchTextureOutput::new_rgba8_tiles(&backend, (256, 256), 2).expect("textures");
        let earlier_inputs: [&[u8]; 2] = [&earlier, &earlier];
        let results =
            Codec::decode_rgb8_region_scaled_batch_into_resizable_metal_textures_with_session(
                &earlier_inputs,
                roi,
                Downscale::Half,
                &mut output,
                &backend,
            )
            .expect("earlier texture batch");
        assert!(results.iter().all(Result::is_ok));
        drop(results);

        let small_inputs: [&[u8]; 2] = [&small, &small];
        let results =
            Codec::decode_rgb8_region_scaled_batch_into_resizable_metal_textures_with_session(
                &small_inputs,
                roi,
                Downscale::Half,
                &mut output,
                &backend,
            )
            .expect("texture batch of small images");
        assert_eq!(results.len(), 2);
        for result in results {
            assert_region_rejected(result, roi, (16, 16));
        }
    }
}

const CANARY: u8 = 0xEE;

fn fill_output(output: &MetalBatchOutputBuffer, value: u8) {
    // SAFETY: no decode is in flight and no surface aliases the allocation.
    let buffer = unsafe { output.buffer() };
    // SAFETY: the shared buffer's contents are valid for its whole length and
    // nothing else reads or writes them during this single-threaded fill.
    unsafe {
        std::ptr::write_bytes(
            buffer.contents().as_ptr().cast::<u8>(),
            value,
            buffer.length(),
        );
    }
}

fn output_bytes(output: &MetalBatchOutputBuffer) -> Vec<u8> {
    // SAFETY: no decode is in flight and no surface aliases the allocation.
    let buffer = unsafe { output.buffer() };
    // SAFETY: the shared buffer's contents are valid for its whole length and
    // nothing writes them while this single-threaded copy runs.
    let bytes = unsafe {
        std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u8>(), buffer.length())
    };
    Vec::from(bytes)
}

#[test]
fn reusable_buffer_with_too_few_slots_is_rejected_before_any_tile_is_copied() {
    if !should_run_metal_runtime() {
        return;
    }
    let backend = MetalBackendSession::system_default().expect("Metal backend session");
    let dimensions = (256, 256);
    let gray = gray_jpeg(dimensions, 200);
    let color_420 = solid_jpeg(dimensions, EARLIER, JpegSubsampling::Ybr420);
    let color_444 = solid_jpeg(dimensions, EARLIER, JpegSubsampling::Ybr444);
    // Grayscale has no fast packet and mixed sampling families share no batch
    // kernel: both decode tile by tile and copy each tile into its slot. The
    // third batch is the fast-packet batch, which already rejected this.
    let batches: [(&str, [&[u8]; 4]); 3] = [
        ("grayscale", [&gray, &gray, &gray, &gray]),
        (
            "mixed sampling",
            [&color_420, &color_444, &color_420, &color_444],
        ),
        ("4:2:0", [&color_420, &color_420, &color_420, &color_420]),
    ];
    for (label, inputs) in batches {
        let output = MetalBatchOutputBuffer::new_rgb8_tiles(&backend, dimensions, 1)
            .expect("one-slot output");
        fill_output(&output, CANARY);
        let tile_bytes = output.tile_stride_bytes();

        let result = Codec::decode_rgb8_batch_into_buffer_with_session(
            Rgb8MetalBatchRequest {
                source: Rgb8MetalBatchSource::Bytes(&inputs),
                op: Rgb8MetalBatchOp::Full,
            },
            MetalBufferBatchTarget::Reusable(&output),
            &backend,
        );

        match result {
            Err(Error::Buffer(BufferError::OutputTooSmall { required, have })) => {
                assert_eq!(required, 4 * tile_bytes, "{label}");
                assert_eq!(have, tile_bytes, "{label}");
            }
            Err(error) => panic!("{label}: expected OutputTooSmall, got: {error}"),
            Ok(_) => panic!("{label}: four tiles must not fit a one-slot output"),
        }
        assert!(
            output_bytes(&output).iter().all(|&byte| byte == CANARY),
            "{label}: a rejected batch must not write any tile"
        );
    }

    // The same tiles decode once the output has a slot for each.
    let output =
        MetalBatchOutputBuffer::new_rgb8_tiles(&backend, dimensions, 4).expect("four-slot output");
    let inputs: [&[u8]; 4] = [&gray, &gray, &gray, &gray];
    let results = Codec::decode_rgb8_batch_into_buffer_with_session(
        Rgb8MetalBatchRequest {
            source: Rgb8MetalBatchSource::Bytes(&inputs),
            op: Rgb8MetalBatchOp::Full,
        },
        MetalBufferBatchTarget::Reusable(&output),
        &backend,
    )
    .expect("grayscale batch with enough slots");
    assert_eq!(results.len(), 4);
    for result in &results {
        assert_all_near(
            result.as_ref().expect("grayscale tile"),
            [200; 3],
            "grayscale tile",
        );
    }
}

/// A 16x8 baseline 4:4:4 JPEG of two MCUs with a restart marker after each.
///
/// Both Huffman tables assign a code to the all-ones bit string, so the one
/// bits a decoder pads a finished restart interval with are valid symbols: a
/// zero DC difference and an end of block. The first interval holds no bytes
/// at all; the second codes a luma DC difference of +127.
fn restart_jpeg_with_an_empty_first_interval() -> Vec<u8> {
    let mut jpeg = Vec::from([0xFF_u8, 0xD8]);
    // DQT: table 0, every entry 8.
    jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    jpeg.extend_from_slice(&[8; 64]);
    // SOF0: 8-bit, 8 rows by 16 columns, three 1x1 components on table 0.
    jpeg.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x10, 0x03, 0x01, 0x11, 0x00, 0x02, 0x11,
        0x00, 0x03, 0x11, 0x00,
    ]);
    // One code of one bit and two of two bits.
    let mut code_counts = [0_u8; 16];
    code_counts[0] = 1;
    code_counts[1] = 2;
    // DHT DC 0: `0` is category 7, `10` category 1, `11` category 0.
    jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x16, 0x00]);
    jpeg.extend_from_slice(&code_counts);
    jpeg.extend_from_slice(&[0x07, 0x01, 0x00]);
    // DHT AC 0: `0` is run 0 size 1, `10` a run of sixteen zeros, `11` end of block.
    jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x16, 0x10]);
    jpeg.extend_from_slice(&code_counts);
    jpeg.extend_from_slice(&[0x01, 0xF0, 0x00]);
    // DRI: a restart marker after every MCU.
    jpeg.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04, 0x00, 0x01]);
    // SOS: three components on DC table 0 and AC table 0.
    jpeg.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x3F, 0x00,
    ]);
    // Interval 0 (MCU 0) is empty, then RST0.
    jpeg.extend_from_slice(&[0xFF, 0xD0]);
    // Interval 1 (MCU 1): `0` + seven one bits is a DC difference of +127,
    // then end-of-block and zero-difference codes, which are all one bits.
    jpeg.extend_from_slice(&[0x7F, 0xFF, 0x00, 0xFF, 0x00]);
    jpeg.extend_from_slice(&[0xFF, 0xD9]);
    jpeg
}

#[test]
fn short_restart_interval_decodes_on_metal_as_it_does_on_the_cpu() {
    if !should_run_metal_runtime() {
        return;
    }
    let jpeg = restart_jpeg_with_an_empty_first_interval();
    let mut decoder = Decoder::new(&jpeg).expect("decoder");
    let cpu = decoder
        .decode_request_to_device(MetalDecodeRequest::full(
            PixelFormat::Rgb8,
            BackendRequest::Cpu,
        ))
        .expect("CPU decode");
    let cpu_bytes = cpu.as_bytes().expect("CPU bytes").into_owned();
    // The empty interval decodes to mid-gray; only MCU 1 carries the DC step.
    let pixel = |x: usize| &cpu_bytes[(4 * 16 + x) * 3..][..3];
    assert_eq!(pixel(4), [128, 128, 128]);
    assert_eq!(pixel(12), [255, 255, 255]);

    let metal = decoder
        .decode_request_to_device(MetalDecodeRequest::full(
            PixelFormat::Rgb8,
            BackendRequest::Metal,
        ))
        .expect("Metal decode");
    assert_eq!(metal.residency(), SurfaceResidency::MetalResidentDecode);
    assert_eq!(metal.dimensions(), (16, 8));
    assert_eq!(
        metal.as_bytes().expect("Metal bytes").as_ref(),
        cpu_bytes.as_slice(),
        "Metal must not decode the next restart interval's bytes into MCU 0"
    );

    // A region that selects only the empty interval is bounded the same way.
    let first_mcu = Rect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let mut region = |backend| {
        decoder
            .decode_request_to_device(MetalDecodeRequest::region(
                PixelFormat::Rgb8,
                first_mcu,
                backend,
            ))
            .expect("region decode")
            .as_bytes()
            .expect("region bytes")
            .into_owned()
    };
    let cpu_region = region(BackendRequest::Cpu);
    assert!(cpu_region.iter().all(|&sample| sample == 128));
    assert_eq!(region(BackendRequest::Metal), cpu_region);
}
