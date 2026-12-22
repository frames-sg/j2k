// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared JPEG encoder reference values for the CUDA and Metal adapter tests.

use j2k_core::PixelFormat;
use j2k_jpeg::{
    encode_jpeg_baseline, encode_jpeg_lossless, JpegBackend, JpegEncodeError, JpegEncodeOptions,
    JpegLosslessEncodeOptions, JpegLosslessSamples, JpegSamples, JpegSubsampling,
};

use crate::{
    jpeg_encode_matrix_cases, jpeg_encode_matrix_digest, jpeg_encode_transcode_fixtures,
    JpegEncodeMatrixCase, JpegEncodeMatrixSampling, JPEG_ENCODE_MATRIX_SHA256,
    JPEG_ENCODE_TRANSCODE_FIXTURES_SHA256,
};

pub struct EncodeClassificationCase {
    pub error: JpegEncodeError,
    pub unsupported: bool,
    pub buffer_error: bool,
}

pub fn encode_classification_cases() -> [EncodeClassificationCase; 9] {
    [
        EncodeClassificationCase {
            error: JpegEncodeError::EmptyDimensions,
            unsupported: false,
            buffer_error: true,
        },
        EncodeClassificationCase {
            error: JpegEncodeError::DimensionsTooLarge {
                width: 70_000,
                height: 8,
            },
            unsupported: false,
            buffer_error: true,
        },
        EncodeClassificationCase {
            error: JpegEncodeError::SampleLength {
                expected: 12,
                actual: 8,
            },
            unsupported: false,
            buffer_error: true,
        },
        EncodeClassificationCase {
            error: JpegEncodeError::IncompatibleSubsampling {
                subsampling: JpegSubsampling::Ybr420,
                samples: "Gray8",
            },
            unsupported: true,
            buffer_error: false,
        },
        EncodeClassificationCase {
            error: JpegEncodeError::InvalidRestartInterval,
            unsupported: false,
            buffer_error: false,
        },
        EncodeClassificationCase {
            error: JpegEncodeError::UnsupportedBackend {
                backend: JpegBackend::Cpu,
            },
            unsupported: true,
            buffer_error: false,
        },
        EncodeClassificationCase {
            error: JpegEncodeError::SegmentTooLarge { name: "APP0" },
            unsupported: false,
            buffer_error: false,
        },
        EncodeClassificationCase {
            error: JpegEncodeError::MissingHuffmanCode { symbol: 17 },
            unsupported: false,
            buffer_error: false,
        },
        EncodeClassificationCase {
            error: JpegEncodeError::InternalInvariant {
                reason: "entropy overflow",
            },
            unsupported: false,
            buffer_error: false,
        },
    ]
}

/// Number of channels in the lossless encode fixture.
pub fn lossless_components(format: PixelFormat) -> usize {
    if matches!(format, PixelFormat::Gray8 | PixelFormat::Gray16) {
        1
    } else {
        3
    }
}

/// Baseline encode options for one shared matrix case and backend.
pub fn jpeg_baseline_options(
    case: JpegEncodeMatrixCase,
    backend: JpegBackend,
) -> JpegEncodeOptions {
    let subsampling = match case.sampling {
        JpegEncodeMatrixSampling::Gray => JpegSubsampling::Gray,
        JpegEncodeMatrixSampling::Ybr444 => JpegSubsampling::Ybr444,
        JpegEncodeMatrixSampling::Ybr422 => JpegSubsampling::Ybr422,
        JpegEncodeMatrixSampling::Ybr420 => JpegSubsampling::Ybr420,
    };
    JpegEncodeOptions {
        quality: case.quality,
        subsampling,
        restart_interval: case.restart_interval,
        backend,
    }
}

/// Encode one baseline matrix case with the CPU reference backend.
///
/// # Panics
///
/// Panics if the valid matrix case is rejected.
pub fn cpu_baseline_frame(case: JpegEncodeMatrixCase, data: &[u8]) -> Vec<u8> {
    let (width, height) = (case.width, case.height);
    let samples = if case.sampling == JpegEncodeMatrixSampling::Gray {
        JpegSamples::Gray8 {
            data,
            width,
            height,
        }
    } else {
        JpegSamples::Rgb8 {
            data,
            width,
            height,
        }
    };
    encode_jpeg_baseline(samples, jpeg_baseline_options(case, JpegBackend::Cpu))
        .unwrap_or_else(|error| panic!("CPU {}: {error}", case.label()))
        .data
}

/// Assert one backend's exact baseline matrix bytes and shared golden digest.
///
/// # Panics
///
/// Panics if a backend frame differs from the CPU or golden digest.
pub fn assert_baseline_encode_matrix(
    backend_name: &str,
    mut encode: impl FnMut(JpegEncodeMatrixCase, &[u8], (u32, u32)) -> Vec<u8>,
) {
    let frames = jpeg_encode_matrix_cases()
        .into_iter()
        .map(|case| {
            let data = case.samples();
            let frame = encode(case, &data, (case.width, case.height));
            assert!(
                frame == cpu_baseline_frame(case, &data),
                "{}: {backend_name} and CPU bytes differ",
                case.label()
            );
            frame
        })
        .collect::<Vec<_>>();
    assert_eq!(
        jpeg_encode_matrix_digest(frames.iter().map(Vec::as_slice)),
        JPEG_ENCODE_MATRIX_SHA256,
        "{backend_name} baseline JPEG bytes changed"
    );
}

/// Assert one backend's exact transcode-fixture bytes and shared golden digest.
///
/// # Panics
///
/// Panics if a backend frame differs from the CPU or golden digest.
pub fn assert_baseline_transcode_fixtures(
    backend_name: &str,
    mut encode: impl FnMut(JpegEncodeMatrixCase, &[u8], (u32, u32)) -> Vec<u8>,
) {
    let frames = jpeg_encode_transcode_fixtures()
        .into_iter()
        .map(|fixture| {
            let case = fixture.case;
            let size = (case.width, case.height);
            let frame = encode(case, &fixture.samples, size);
            assert!(
                frame == cpu_baseline_frame(case, &fixture.samples),
                "{}: {backend_name} and CPU bytes differ",
                fixture.name
            );
            frame
        })
        .collect::<Vec<_>>();
    assert_eq!(
        jpeg_encode_matrix_digest(frames.iter().map(Vec::as_slice)),
        JPEG_ENCODE_TRANSCODE_FIXTURES_SHA256,
        "{backend_name} transcode fixture bytes changed"
    );
}

/// Encode the fixture with the CPU reference encoder.
///
/// # Panics
///
/// Panics if the supplied samples or options are invalid.
pub fn cpu_encode_lossless(
    format: PixelFormat,
    (width, height): (u32, u32),
    values: &[u16],
    options: JpegLosslessEncodeOptions,
) -> Vec<u8> {
    let narrow: Vec<u8> = values
        .iter()
        .map(|&value| u8::try_from(value).unwrap_or(u8::MAX))
        .collect();
    let samples = match format {
        PixelFormat::Gray8 => JpegLosslessSamples::Gray8 {
            data: &narrow,
            width,
            height,
        },
        PixelFormat::Rgb8 => JpegLosslessSamples::Rgb8 {
            data: &narrow,
            width,
            height,
        },
        PixelFormat::Gray16 => JpegLosslessSamples::Gray16 {
            data: values,
            width,
            height,
        },
        _ => JpegLosslessSamples::Rgb16 {
            data: values,
            width,
            height,
        },
    };
    let mut cpu = options;
    cpu.backend = JpegBackend::Cpu;
    encode_jpeg_lossless(samples, cpu).expect("CPU encode").data
}

/// Generate deterministic samples at the requested precision.
///
/// # Panics
///
/// Panics if the sample count exceeds u32 or the precision is outside the JPEG range.
pub fn lossless_samples(count: usize, precision: u8, seed: u32) -> Vec<u16> {
    let max = (1_u32 << precision) - 1;
    (0..u32::try_from(count).expect("sample count"))
        .map(|i| {
            let value = (i.wrapping_add(seed).wrapping_mul(2_654_435_761) >> 9) % 53
                + i * 7 % (max / 4 + 1)
                + (i / 5 % 6) * (max / 8);
            u16::try_from(value.min(max)).expect("sample")
        })
        .collect()
}
