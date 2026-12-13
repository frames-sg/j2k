// SPDX-License-Identifier: MIT OR Apache-2.0

//! The by-MCU row kernel against the block-by-block kernels: full-size
//! decodes against the generic kernel, and a check that dense scans with the
//! standard tables reach it wherever the MCU decoder is built, so the
//! comparisons here and in the reduced-size and luma kernel tests cover it.

use super::super::scaled::tests::{assert_routes_agree, for_each_damaged_scan, regions};
use super::ROWS_BY_MCU;
use crate::entropy::block::MCU_DECODE;
use crate::entropy::sequential::stream_tests::noisy_jpeg;
use crate::{DecodeRequest, Decoder, Downscale, JpegSubsampling, PixelFormat, Rect};
use alloc::format;
use j2k_test_support::scaled_matrix_cases;

/// Rows the by-MCU kernel decodes of `request` on `bytes`.
fn rows_by_mcu(bytes: &[u8], request: DecodeRequest) -> usize {
    let before = ROWS_BY_MCU.get();
    Decoder::new(bytes)
        .and_then(|decoder| decoder.decode_request(request))
        .expect("clean fixture decodes");
    ROWS_BY_MCU.get() - before
}

/// A full-size region decode that takes the generic route: the fast routes
/// decode RGB regions of these layouts themselves.
fn rgba_region(region: Rect) -> DecodeRequest {
    DecodeRequest::region(PixelFormat::Rgba8, region)
}

#[test]
fn full_size_regions_match_the_generic_kernel() {
    for subsampling in [JpegSubsampling::Ybr444, JpegSubsampling::Ybr422] {
        for restart_interval in [None, Some(3)] {
            for (width, height) in [(33, 17), (64, 48), (100, 75)] {
                let bytes = noisy_jpeg(width, height, subsampling, restart_interval, height + 11);
                let label = format!("{subsampling:?} {width}x{height} rst {restart_interval:?}");
                for region in regions(width, height) {
                    assert_routes_agree(&bytes, rgba_region(region), &label)
                        .expect("clean fixture decodes");
                }
            }
        }
    }
}

#[test]
fn full_size_reference_matrix_layouts_match_the_generic_kernel() {
    let mut covered = 0;
    for case in scaled_matrix_cases() {
        if case.precision != 8 || !matches!(case.coding, "baseline" | "restart") {
            continue;
        }
        covered += usize::from(matches!(case.layout, "444" | "422" | "440" | "420"));
        let whole = DecodeRequest::scaled(PixelFormat::Rgb8, Downscale::None);
        assert_routes_agree(case.jpeg, whole, case.name).expect("reference case decodes");
        for region in regions(case.width, case.height) {
            assert_routes_agree(case.jpeg, rgba_region(region), case.name)
                .expect("reference case region decodes");
        }
    }
    assert!(covered >= 4, "only {covered} covered layouts");
}

#[test]
fn full_size_regions_of_damaged_scans_fail_like_the_generic_kernel() {
    let mut failures = 0;
    for_each_damaged_scan(|label, damaged| {
        for region in [
            Rect {
                x: 9,
                y: 7,
                w: 30,
                h: 26,
            },
            Rect {
                x: 20,
                y: 24,
                w: 28,
                h: 16,
            },
        ] {
            failures +=
                usize::from(assert_routes_agree(damaged, rgba_region(region), label).is_err());
        }
    });
    // The damage reached the entropy decoder's error paths.
    assert!(failures > 0);
}

#[test]
fn dense_scans_with_standard_tables_decode_by_mcu_where_the_decoder_is_built() {
    let region = Rect {
        x: 20,
        y: 12,
        w: 24,
        h: 20,
    };
    let reduced_and_gray = [
        (
            "half size",
            DecodeRequest::scaled(PixelFormat::Rgb8, Downscale::Half),
        ),
        (
            "eighth size region",
            DecodeRequest::region_scaled(PixelFormat::Rgb8, region, Downscale::Eighth),
        ),
        (
            "gray",
            DecodeRequest::scaled(PixelFormat::Gray8, Downscale::None),
        ),
        (
            "quarter size gray region",
            DecodeRequest::region_scaled(PixelFormat::Gray8, region, Downscale::Quarter),
        ),
    ];
    for subsampling in [
        JpegSubsampling::Ybr444,
        JpegSubsampling::Ybr422,
        JpegSubsampling::Ybr420,
    ] {
        let bytes = noisy_jpeg(64, 48, subsampling, None, 5);
        // The fast 4:2:0 route decodes every full-size RGB region itself.
        let full_size = (subsampling != JpegSubsampling::Ybr420)
            .then(|| ("full-size region", rgba_region(region)));
        for (what, request) in reduced_and_gray.into_iter().chain(full_size) {
            assert_eq!(
                rows_by_mcu(&bytes, request) > 0,
                MCU_DECODE,
                "{subsampling:?} {what}"
            );
        }
    }
}
