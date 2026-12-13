// SPDX-License-Identifier: MIT OR Apache-2.0

//! The reduced-size row kernels against the generic row kernel, which shares
//! no per-block code with them: whole images and regions of every shape at
//! every scale, with and without restart intervals, and damaged scans.

use super::super::driver::with_generic_rows_only;
use super::ScaledRowKernel;
use crate::color::scaled_sampling::ScaledSampling;
use crate::entropy::sequential::stream_tests::noisy_jpeg;
use crate::info::DownscaleFactor;
use crate::{
    DecodeRequest, Decoder, Downscale, JpegError, JpegSubsampling, PixelFormat, Rect, Warning,
};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use j2k_test_support::scaled_matrix_cases;

pub(in super::super) const SCALES: [(Downscale, DownscaleFactor); 3] = [
    (Downscale::Half, DownscaleFactor::Half),
    (Downscale::Quarter, DownscaleFactor::Quarter),
    (Downscale::Eighth, DownscaleFactor::Eighth),
];

/// A decode's pixels and warnings, or its error.
type Decoded = Result<(Vec<u8>, Vec<Warning>), String>;

fn decode(bytes: &[u8], request: DecodeRequest) -> Decoded {
    let decoded = Decoder::new(bytes)
        .and_then(|decoder| decoder.decode_request(request))
        .map(|(pixels, outcome)| (pixels, outcome.warnings));
    decoded.map_err(|error: JpegError| format!("{error:?}"))
}

/// Whether a reduced-size decode of `bytes` at `scale` has a dedicated
/// kernel.
fn has_kernel(bytes: &[u8], scale: DownscaleFactor) -> bool {
    let decoder = Decoder::new(bytes).expect("fixture parses");
    let scaled = ScaledSampling::new(decoder.plan.sampling, scale, decoder.plan.dimensions);
    ScaledRowKernel::for_scan(&decoder.plan, scale, &scaled).is_some()
}

/// Decode `request` through the dedicated kernel and through the generic
/// one, and require the same pixels, warnings and errors.
pub(in super::super) fn assert_routes_agree(
    bytes: &[u8],
    request: DecodeRequest,
    label: &str,
) -> Decoded {
    let dedicated = decode(bytes, request);
    let generic = with_generic_rows_only(|| decode(bytes, request));
    assert_eq!(dedicated, generic, "{label}: {request:?}");
    dedicated
}

/// Regions of a `width` x `height` image that start and end inside MCUs, on
/// MCU edges and at the image edges.
pub(in super::super) fn regions(width: u32, height: u32) -> Vec<Rect> {
    let mut rects = Vec::new();
    for (x, y, w, h) in [
        (0, 0, width, height),
        (0, 0, 1, 1),
        (width - 1, height - 1, 1, 1),
        (width / 3, height / 4, width / 2, height / 2),
        (width / 2, 0, width - width / 2, height),
        (0, height / 2, width, height - height / 2),
        (16.min(width - 1), 16.min(height - 1), 16, 16),
        (7.min(width - 1), 5.min(height - 1), 9, 11),
    ] {
        let rect = Rect {
            x,
            y,
            w: w.min(width - x).max(1),
            h: h.min(height - y).max(1),
        };
        if !rects.contains(&rect) {
            rects.push(rect);
        }
    }
    rects
}

#[test]
fn scaled_kernels_match_the_generic_kernel_on_whole_images() {
    for subsampling in [
        JpegSubsampling::Ybr444,
        JpegSubsampling::Ybr422,
        JpegSubsampling::Ybr420,
    ] {
        for restart_interval in [None, Some(1), Some(5)] {
            for (width, height) in [(1, 1), (7, 5), (16, 16), (17, 33), (40, 24), (100, 75)] {
                let bytes = noisy_jpeg(width, height, subsampling, restart_interval, width + 3);
                let label = format!("{subsampling:?} {width}x{height} rst {restart_interval:?}");
                for (scale, factor) in SCALES {
                    assert!(has_kernel(&bytes, factor), "{label}");
                    for format in [PixelFormat::Rgb8, PixelFormat::Rgba8, PixelFormat::Gray8] {
                        assert_routes_agree(&bytes, DecodeRequest::scaled(format, scale), &label)
                            .expect("clean fixture decodes");
                    }
                }
            }
        }
    }
}

#[test]
fn scaled_kernels_match_the_generic_kernel_on_regions() {
    for subsampling in [
        JpegSubsampling::Ybr444,
        JpegSubsampling::Ybr422,
        JpegSubsampling::Ybr420,
    ] {
        for restart_interval in [None, Some(3)] {
            for (width, height) in [(33, 17), (64, 48), (100, 75)] {
                let bytes = noisy_jpeg(width, height, subsampling, restart_interval, height + 11);
                let label = format!("{subsampling:?} {width}x{height} rst {restart_interval:?}");
                for (scale, _) in SCALES {
                    for region in regions(width, height) {
                        let request =
                            DecodeRequest::region_scaled(PixelFormat::Rgb8, region, scale);
                        assert_routes_agree(&bytes, request, &label)
                            .expect("clean fixture decodes");
                    }
                }
            }
        }
    }
}

#[test]
fn scaled_kernels_decode_the_reference_matrix_layouts_they_cover() {
    let mut covered = 0;
    for case in scaled_matrix_cases() {
        if case.precision != 8 || !matches!(case.coding, "baseline" | "restart") {
            continue;
        }
        let expected = matches!(case.layout, "444" | "422" | "440" | "420" | "411");
        for (scale, factor) in SCALES {
            assert_eq!(has_kernel(case.jpeg, factor), expected, "{}", case.name);
            if !expected {
                continue;
            }
            covered += 1;
            let (pixels, _) = assert_routes_agree(
                case.jpeg,
                DecodeRequest::scaled(PixelFormat::Rgb8, scale),
                case.name,
            )
            .expect("reference case decodes");
            assert_eq!(
                pixels,
                case.reference(factor.denominator()),
                "{} at 1/{}",
                case.name,
                factor.denominator()
            );
            for region in regions(case.width, case.height) {
                let request = DecodeRequest::region_scaled(PixelFormat::Rgb8, region, scale);
                assert_routes_agree(case.jpeg, request, case.name)
                    .expect("reference case region decodes");
            }
        }
    }
    // Each of the five layouts appears at every scale.
    assert!(covered >= 15, "only {covered} covered decodes");
}

/// Call `check` with a label and the bytes of 240 noisy fixtures (three
/// subsamplings, with and without restart intervals) whose scans are damaged
/// in one place each: cut short, a flipped bit, an overwritten byte or a
/// dropped byte.
pub(in super::super) fn for_each_damaged_scan(mut check: impl FnMut(&str, &[u8])) {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for subsampling in [
        JpegSubsampling::Ybr444,
        JpegSubsampling::Ybr422,
        JpegSubsampling::Ybr420,
    ] {
        for restart_interval in [None, Some(4)] {
            let clean = noisy_jpeg(48, 40, subsampling, restart_interval, 97);
            let scan_start = Decoder::new(&clean)
                .expect("fixture parses")
                .plan
                .scan_offset;
            let label = format!("{subsampling:?} rst {restart_interval:?}");
            for round in 0..40 {
                let mut damaged = clean.clone();
                let span = u64::try_from(damaged.len() - scan_start).expect("scan length");
                let position =
                    scan_start + usize::try_from(next() % span).expect("offset fits usize");
                match round % 4 {
                    // Cut the scan short.
                    0 => damaged.truncate(position),
                    // Flip one bit.
                    1 => damaged[position] ^= 1 << (next() % 8),
                    // Overwrite a byte, sometimes creating a marker.
                    2 => damaged[position] = if next() % 2 == 0 { 0xff } else { 0xd9 },
                    // Drop a byte, shifting every later symbol.
                    _ => {
                        damaged.remove(position);
                    }
                }
                check(&label, &damaged);
            }
        }
    }
}

#[test]
fn scaled_kernels_report_damaged_scans_like_the_generic_kernel() {
    let mut failures = 0;
    for_each_damaged_scan(|label, damaged| {
        for (scale, _) in SCALES {
            let whole = DecodeRequest::scaled(PixelFormat::Rgb8, scale);
            failures += usize::from(assert_routes_agree(damaged, whole, label).is_err());
            let region = Rect {
                x: 9,
                y: 7,
                w: 30,
                h: 26,
            };
            let request = DecodeRequest::region_scaled(PixelFormat::Rgb8, region, scale);
            assert_routes_agree(damaged, request, label).ok();
        }
    });
    // The damage reached the entropy decoder's error paths.
    assert!(failures > 0);
}
