// SPDX-License-Identifier: MIT OR Apache-2.0

//! The luma row kernel against the generic row kernel, which decodes every
//! component: gray output of whole images and regions of every shape at full
//! size and at every scale, with and without restart intervals, and of
//! damaged scans.

use super::super::scaled::tests::{assert_routes_agree, for_each_damaged_scan, regions, SCALES};
use super::LumaRowKernel;
use crate::color::scaled_sampling::ScaledSampling;
use crate::entropy::sequential::stream_tests::noisy_jpeg;
use crate::info::DownscaleFactor;
use crate::{DecodeRequest, Decoder, Downscale, JpegSubsampling, PixelFormat, Rect};
use alloc::format;
use alloc::vec::Vec;
use j2k_test_support::scaled_matrix_cases;

/// Full size and the three reduced sizes.
fn sizes() -> Vec<(Downscale, DownscaleFactor)> {
    let mut sizes = Vec::from([(Downscale::None, DownscaleFactor::Full)]);
    sizes.extend(SCALES);
    sizes
}

/// Whether a luma-only decode of `bytes` at `scale` has the kernel.
fn has_kernel(bytes: &[u8], scale: DownscaleFactor) -> bool {
    let decoder = Decoder::new(bytes).expect("fixture parses");
    let scaled = ScaledSampling::new(decoder.plan.sampling, scale, decoder.plan.dimensions);
    LumaRowKernel::for_scan(&decoder.plan, &scaled).is_some()
}

fn gray(scale: Downscale) -> DecodeRequest {
    DecodeRequest::scaled(PixelFormat::Gray8, scale)
}

fn gray_region(region: Rect, scale: Downscale) -> DecodeRequest {
    DecodeRequest::region_scaled(PixelFormat::Gray8, region, scale)
}

#[test]
fn luma_kernel_matches_the_generic_kernel_on_whole_images() {
    for subsampling in [
        JpegSubsampling::Ybr444,
        JpegSubsampling::Ybr422,
        JpegSubsampling::Ybr420,
    ] {
        for restart_interval in [None, Some(1), Some(5)] {
            for (width, height) in [(1, 1), (7, 5), (16, 16), (17, 33), (40, 24), (100, 75)] {
                let bytes = noisy_jpeg(width, height, subsampling, restart_interval, width + 3);
                let label = format!("{subsampling:?} {width}x{height} rst {restart_interval:?}");
                for (scale, factor) in sizes() {
                    assert!(has_kernel(&bytes, factor), "{label}");
                    assert_routes_agree(&bytes, gray(scale), &label)
                        .expect("clean fixture decodes");
                }
            }
        }
    }
}

#[test]
fn luma_kernel_matches_the_generic_kernel_on_regions() {
    for subsampling in [
        JpegSubsampling::Ybr444,
        JpegSubsampling::Ybr422,
        JpegSubsampling::Ybr420,
    ] {
        for restart_interval in [None, Some(3)] {
            for (width, height) in [(33, 17), (64, 48), (100, 75)] {
                let bytes = noisy_jpeg(width, height, subsampling, restart_interval, height + 11);
                let label = format!("{subsampling:?} {width}x{height} rst {restart_interval:?}");
                for (scale, _) in sizes() {
                    for region in regions(width, height) {
                        assert_routes_agree(&bytes, gray_region(region, scale), &label)
                            .expect("clean fixture decodes");
                    }
                }
            }
        }
    }
}

#[test]
fn luma_kernel_decodes_the_reference_matrix_layouts_it_covers() {
    let mut covered = 0;
    for case in scaled_matrix_cases() {
        if case.precision != 8 || !matches!(case.coding, "baseline" | "restart") {
            continue;
        }
        // Every three-component layout whose chroma is coded 1x1.
        let expected = matches!(
            case.layout,
            "444" | "422" | "440" | "420" | "411" | "410" | "1x4"
        );
        for (scale, factor) in sizes() {
            assert_eq!(has_kernel(case.jpeg, factor), expected, "{}", case.name);
            // Layouts without the kernel still decode, by the generic one.
            assert_routes_agree(case.jpeg, gray(scale), case.name).expect("reference case decodes");
            if !expected {
                continue;
            }
            covered += 1;
            for region in regions(case.width, case.height) {
                assert_routes_agree(case.jpeg, gray_region(region, scale), case.name)
                    .expect("reference case region decodes");
            }
        }
    }
    // Each of the seven layouts appears at every size.
    assert!(covered >= 28, "only {covered} covered decodes");
}

#[test]
fn luma_kernel_reports_damaged_scans_like_the_generic_kernel() {
    let mut failures = 0;
    for_each_damaged_scan(|label, damaged| {
        for (scale, _) in sizes() {
            failures += usize::from(assert_routes_agree(damaged, gray(scale), label).is_err());
            let region = Rect {
                x: 9,
                y: 7,
                w: 30,
                h: 26,
            };
            assert_routes_agree(damaged, gray_region(region, scale), label).ok();
        }
    });
    // The damage reached the entropy decoder's error paths.
    assert!(failures > 0);
}
