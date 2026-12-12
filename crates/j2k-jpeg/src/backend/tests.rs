// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::color::upsample::upsample_h2v2_fancy_rows;
use crate::color::ycbcr::ycbcr_to_rgb;
use alloc::vec;
use alloc::vec::Vec;

use super::scalar;

macro_rules! rgb420_pair {
    (
        $y_top:expr,
        $y_bottom:expr,
        $prev_cb:expr,
        $curr_cb:expr,
        $next_cb:expr,
        $prev_cr:expr,
        $curr_cr:expr,
        $next_cr:expr,
        $dst_top:expr,
        $dst_bottom:expr $(,)?
    ) => {
        super::Rgb420RowPair::new(
            $y_top,
            $y_bottom,
            super::Rgb420ChromaRows::new(
                $prev_cb, $curr_cb, $next_cb, $prev_cr, $curr_cr, $next_cr,
            ),
            $dst_top,
            $dst_bottom,
        )
    };
}

macro_rules! rgb420_cropped_pair {
    (
        $y_top:expr,
        $y_bottom:expr,
        $prev_cb:expr,
        $curr_cb:expr,
        $next_cb:expr,
        $prev_cr:expr,
        $curr_cr:expr,
        $next_cr:expr,
        $crop_start:expr,
        $crop_width:expr,
        $dst_top:expr,
        $dst_bottom:expr $(,)?
    ) => {
        super::Rgb420CroppedRowPair::new(
            rgb420_pair!(
                $y_top,
                $y_bottom,
                $prev_cb,
                $curr_cb,
                $next_cb,
                $prev_cr,
                $curr_cr,
                $next_cr,
                $dst_top,
                $dst_bottom,
            ),
            super::Rgb420Crop::new($crop_start, $crop_width),
        )
    };
}

#[derive(Clone, Copy)]
struct Rgb420Fixture<'a> {
    y_top: &'a [u8],
    y_bottom: Option<&'a [u8]>,
    chroma: super::Rgb420ChromaRows<'a>,
}

impl<'a> Rgb420Fixture<'a> {
    fn new(
        y_top: &'a [u8],
        y_bottom: Option<&'a [u8]>,
        cb: [&'a [u8]; 3],
        cr: [&'a [u8]; 3],
    ) -> Self {
        let [prev_cb, curr_cb, next_cb] = cb;
        let [prev_cr, curr_cr, next_cr] = cr;
        Self {
            y_top,
            y_bottom,
            chroma: super::Rgb420ChromaRows::new(
                prev_cb, curr_cb, next_cb, prev_cr, curr_cr, next_cr,
            ),
        }
    }

    fn request<'b>(
        self,
        dst_top: &'b mut [u8],
        dst_bottom: Option<&'b mut [u8]>,
    ) -> super::Rgb420RowPair<'b>
    where
        'a: 'b,
    {
        super::Rgb420RowPair::new(self.y_top, self.y_bottom, self.chroma, dst_top, dst_bottom)
    }

    fn cropped_request<'b>(
        self,
        crop_start: usize,
        crop_width: usize,
        dst_top: &'b mut [u8],
        dst_bottom: Option<&'b mut [u8]>,
    ) -> super::Rgb420CroppedRowPair<'b>
    where
        'a: 'b,
    {
        super::Rgb420CroppedRowPair::new(
            self.request(dst_top, dst_bottom),
            super::Rgb420Crop::new(crop_start, crop_width),
        )
    }
}

fn assert_ycbcr_rows_match_scalar(
    label: &str,
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    fill: impl FnOnce(&[u8], &[u8], &[u8], &mut [u8]),
) {
    let mut expected = vec![0xAA; y.len() * 3];
    let mut actual = expected.clone();
    scalar::fill_rgb_row_from_ycbcr(y, cb, cr, &mut expected);
    fill(y, cb, cr, &mut actual);
    assert_eq!(actual, expected, "{label}");
}

#[cfg(target_arch = "x86_64")]
fn assert_gray_rows_match_scalar(label: &str, gray: &[u8], fill: impl FnOnce(&[u8], &mut [u8])) {
    let mut expected = vec![0xAA; gray.len() * 3];
    let mut actual = expected.clone();
    scalar::fill_rgb_row_from_gray(gray, &mut expected);
    fill(gray, &mut actual);
    assert_eq!(actual, expected, "{label}");
}

#[cfg(target_arch = "x86_64")]
fn assert_rgb_rows_match_scalar(
    label: &str,
    r: &[u8],
    g: &[u8],
    b: &[u8],
    fill: impl FnOnce(&[u8], &[u8], &[u8], &mut [u8]),
) {
    let mut expected = vec![0xAA; r.len() * 3];
    let mut actual = expected.clone();
    scalar::fill_rgb_row_from_rgb(r, g, b, &mut expected);
    fill(r, g, b, &mut actual);
    assert_eq!(actual, expected, "{label}");
}

fn backend_for_kind(kind: super::BackendKind) -> super::Backend {
    super::Backend::for_test_kind(kind)
        .unwrap_or_else(|| panic!("requested backend {kind:?} is unavailable on this host"))
}

/// Every backend this host can run, scalar first.
fn available_backends() -> impl Iterator<Item = super::Backend> {
    [
        super::BackendKind::Scalar,
        #[cfg(target_arch = "aarch64")]
        super::BackendKind::Neon,
        #[cfg(target_arch = "x86_64")]
        super::BackendKind::Avx2,
    ]
    .into_iter()
    .filter_map(super::Backend::for_test_kind)
}

/// The per-sample reference of a fancy 4:2:0 output row of `output_width`.
fn h2v2_reference_row(rows: [&[u8]; 3], output_width: usize, output_is_bottom: bool) -> Vec<u8> {
    let [prev, curr, next] = rows;
    let near = if output_is_bottom { next } else { prev };
    (0..output_width)
        .map(|x| crate::color::upsample::h2v2_fancy_sample(near, curr, x))
        .collect()
}

/// `backend`'s fancy 4:2:0 output row equals `expected` (see
/// [`h2v2_reference_row`]) and writes nothing past its width.
fn assert_h2v2_row_matches_reference(
    backend: super::Backend,
    rows: [&[u8]; 3],
    expected: &[u8],
    output_is_bottom: bool,
    label: core::fmt::Arguments<'_>,
) {
    let output_width = expected.len();
    let mut actual = vec![0xAA; output_width + 3];
    backend.upsample_h2v2_fancy_row(rows, output_width, output_is_bottom, &mut actual);
    let kind = backend.kind();
    assert_eq!(&actual[..output_width], expected, "{kind:?} {label}");
    assert_eq!(
        &actual[output_width..],
        &[0xAA; 3],
        "{kind:?} {label}: wrote past width"
    );
}

fn assert_rgb420_pair_matches_scalar(
    label: &str,
    kind: super::BackendKind,
    fixture: Rgb420Fixture<'_>,
) {
    let mut expected_top = vec![0xAA; fixture.y_top.len() * 3];
    let mut expected_bottom = fixture.y_bottom.map(|row| vec![0xAA; row.len() * 3]);
    scalar::fill_rgb_row_pair_from_420(
        fixture.request(&mut expected_top, expected_bottom.as_deref_mut()),
    );

    let mut actual_top = vec![0xAA; fixture.y_top.len() * 3];
    let mut actual_bottom = fixture.y_bottom.map(|row| vec![0xAA; row.len() * 3]);
    backend_for_kind(kind)
        .fill_rgb_row_pair_from_420(fixture.request(&mut actual_top, actual_bottom.as_deref_mut()));

    assert_eq!(actual_top, expected_top, "{label}: top row");
    assert_eq!(actual_bottom, expected_bottom, "{label}: bottom row");
}

fn assert_rgb420_cropped_pair_matches_scalar(
    label: &str,
    kind: super::BackendKind,
    fixture: Rgb420Fixture<'_>,
    crop_start: usize,
    crop_width: usize,
) {
    let mut expected_top = vec![0xAA; crop_width * 3];
    let mut expected_bottom = fixture.y_bottom.map(|_| vec![0xAA; crop_width * 3]);
    scalar::fill_rgb_row_pair_from_420_cropped(fixture.cropped_request(
        crop_start,
        crop_width,
        &mut expected_top,
        expected_bottom.as_deref_mut(),
    ));

    let mut actual_top = vec![0xAA; crop_width * 3];
    let mut actual_bottom = fixture.y_bottom.map(|_| vec![0xAA; crop_width * 3]);
    backend_for_kind(kind).fill_rgb_row_pair_from_420_cropped(fixture.cropped_request(
        crop_start,
        crop_width,
        &mut actual_top,
        actual_bottom.as_deref_mut(),
    ));

    assert_eq!(actual_top, expected_top, "{label}: top row");
    assert_eq!(actual_bottom, expected_bottom, "{label}: bottom row");
}

fn assert_rgb420_pair_uses_safe_prefix(
    label: &str,
    kind: super::BackendKind,
    fixture: Rgb420Fixture<'_>,
    safe_width: usize,
) {
    let mut expected_top = vec![0xAA; fixture.y_top.len() * 3];
    let mut expected_bottom = fixture.y_bottom.map(|row| vec![0xAA; row.len() * 3]);
    let expected_y_bottom = fixture.y_bottom.map(|row| &row[..safe_width]);
    let expected_dst_bottom = expected_bottom
        .as_deref_mut()
        .map(|row| &mut row[..safe_width * 3]);
    scalar::fill_rgb_row_pair_from_420(super::Rgb420RowPair::new(
        &fixture.y_top[..safe_width],
        expected_y_bottom,
        fixture.chroma,
        &mut expected_top[..safe_width * 3],
        expected_dst_bottom,
    ));

    let mut actual_top = vec![0xAA; fixture.y_top.len() * 3];
    let mut actual_bottom = fixture.y_bottom.map(|row| vec![0xAA; row.len() * 3]);
    backend_for_kind(kind)
        .fill_rgb_row_pair_from_420(fixture.request(&mut actual_top, actual_bottom.as_deref_mut()));

    assert_eq!(actual_top, expected_top, "{label}: top row");
    assert_eq!(actual_bottom, expected_bottom, "{label}: bottom row");
}

#[cfg(target_arch = "x86_64")]
fn x86_fixture_byte(index: usize) -> u8 {
    u8::try_from(index).expect("x86 fixture index must fit in u8")
}

#[test]
fn scalar_backend_is_always_constructible_without_a_capability_token() {
    let backend = super::Backend::for_test_kind(super::BackendKind::Scalar)
        .expect("scalar backend must always be available");
    assert_eq!(backend.kind(), super::BackendKind::Scalar);
}

#[test]
fn detected_backend_respects_scalar_only_and_runtime_capabilities() {
    let detected = super::Backend::detect().kind();
    if cfg!(feature = "scalar-only") {
        assert_eq!(detected, super::BackendKind::Scalar);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        let expected = if j2k_core::CpuFeatures::detect().avx2 {
            super::BackendKind::Avx2
        } else {
            super::BackendKind::Scalar
        };
        assert_eq!(detected, expected);
    }

    #[cfg(target_arch = "aarch64")]
    assert_eq!(detected, super::BackendKind::Neon);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_backend_requires_a_genuine_runtime_token() {
    assert_eq!(
        super::Backend::for_test_kind(super::BackendKind::Avx2).is_some(),
        j2k_core::CpuFeatures::detect().avx2,
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_backend_uses_a_genuine_fearless_simd_token() {
    let backend = super::Backend::for_test_kind(super::BackendKind::Neon)
        .expect("AArch64 hosts must expose a NEON token");
    assert_eq!(backend.kind(), super::BackendKind::Neon);
}

#[test]
fn detected_backend_matches_scalar_for_unaligned_and_boundary_width_rows() {
    let backend = super::Backend::detect();
    for width in [
        0usize, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 97, 255, 256,
    ] {
        let y_storage: Vec<u8> = (0..=width)
            .map(|i| u8::try_from(i & 0xff).expect("masked fixture byte"))
            .collect();
        let cb_storage: Vec<u8> = (0..=width)
            .map(|i| {
                u8::try_from((i.wrapping_mul(29).wrapping_add(17)) & 0xff)
                    .expect("masked fixture byte")
            })
            .collect();
        let cr_storage: Vec<u8> = (0..=width)
            .map(|i| {
                u8::try_from((i.wrapping_mul(43).wrapping_add(91)) & 0xff)
                    .expect("masked fixture byte")
            })
            .collect();
        let y = &y_storage[1..];
        let cb = &cb_storage[1..];
        let cr = &cr_storage[1..];
        let mut expected = vec![0xA5; width * 3];
        let mut actual = expected.clone();
        scalar::fill_rgb_row_from_ycbcr(y, cb, cr, &mut expected);
        backend.fill_rgb_row_from_ycbcr(y, cb, cr, &mut actual);
        assert_eq!(actual, expected, "unaligned row width {width}");
    }
}

#[test]
fn detected_backend_matches_scalar_for_unaligned_420_crop_and_missing_bottom() {
    let width = 257usize;
    let chroma_width = width.div_ceil(2);
    let make = |len: usize, offset: usize, scale: usize| -> Vec<u8> {
        (0..=len)
            .map(|i| {
                u8::try_from((i.wrapping_mul(scale).wrapping_add(offset)) & 0xff)
                    .expect("masked fixture byte")
            })
            .collect()
    };
    let y = make(width, 3, 37);
    let prev_cb = make(chroma_width, 5, 13);
    let curr_cb = make(chroma_width, 7, 17);
    let next_cb = make(chroma_width, 11, 23);
    let prev_cr = make(chroma_width, 19, 29);
    let curr_cr = make(chroma_width, 31, 31);
    let next_cr = make(chroma_width, 47, 37);
    let fixture = Rgb420Fixture::new(
        &y[1..],
        None,
        [&prev_cb[1..], &curr_cb[1..], &next_cb[1..]],
        [&prev_cr[1..], &curr_cr[1..], &next_cr[1..]],
    );
    assert_rgb420_cropped_pair_matches_scalar(
        "detected unaligned top-only 4:2:0 crop",
        super::Backend::detect().kind(),
        fixture,
        3,
        249,
    );
}

#[test]
fn gray_rows_expand_to_equal_rgb_channels() {
    let gray = [10u8, 40, 90, 200];
    let mut dst = vec![0u8; gray.len() * 3];
    scalar::fill_rgb_row_from_gray(&gray, &mut dst);
    assert_eq!(dst, vec![10, 10, 10, 40, 40, 40, 90, 90, 90, 200, 200, 200]);
}

/// The SIMD converters restructure the fixed-point arithmetic, so check them
/// against the scalar reference for every (Y, Cb, Cr) triple: all 2^24.
#[test]
fn detected_backend_ycbcr_matches_scalar_for_every_chroma_pair() {
    let backend = super::Backend::detect();
    let cb: Vec<u8> = (0..=255u8).collect();
    let mut expected = vec![0u8; 256 * 3];
    let mut actual = vec![0u8; 256 * 3];
    for cr_value in 0..=255u8 {
        let cr = vec![cr_value; 256];
        for y_value in 0..=255u8 {
            let y = vec![y_value; 256];
            scalar::fill_rgb_row_from_ycbcr(&y, &cb, &cr, &mut expected);
            backend.fill_rgb_row_from_ycbcr(&y, &cb, &cr, &mut actual);
            assert_eq!(actual, expected, "y={y_value} cr={cr_value}");
        }
    }
}

#[test]
fn ycbcr_rows_match_per_pixel_reference() {
    let y = [16u8, 40, 90, 200];
    let cb = [128u8, 100, 200, 180];
    let cr = [128u8, 220, 10, 90];
    let mut dst = vec![0u8; y.len() * 3];
    scalar::fill_rgb_row_from_ycbcr(&y, &cb, &cr, &mut dst);

    let expected: Vec<u8> = y
        .iter()
        .zip(cb.iter())
        .zip(cr.iter())
        .flat_map(|((&y, &cb), &cr)| <[u8; 3]>::from(ycbcr_to_rgb(y, cb, cr)))
        .collect();

    assert_eq!(dst, expected);
}

#[test]
fn ycbcr_420_row_pair_matches_reference() {
    let y_top = [16u8, 24, 32, 40, 48, 56, 64, 72];
    let y_bot = [80u8, 88, 96, 104, 112, 120, 128, 136];
    let prev_cb = [120u8, 100, 140, 160];
    let curr_cb = [110u8, 90, 130, 170];
    let next_cb = [100u8, 80, 120, 180];
    let prev_cr = [130u8, 150, 170, 190];
    let curr_cr = [140u8, 160, 180, 200];
    let next_cr = [150u8, 170, 190, 210];
    let mut dst_top = vec![0u8; y_top.len() * 3];
    let mut dst_bot = vec![0u8; y_bot.len() * 3];

    scalar::fill_rgb_row_pair_from_420(rgb420_pair!(
        &y_top,
        Some(&y_bot),
        &prev_cb,
        &curr_cb,
        &next_cb,
        &prev_cr,
        &curr_cr,
        &next_cr,
        &mut dst_top,
        Some(&mut dst_bot),
    ));

    let mut cb_top = vec![0u8; y_top.len()];
    let mut cb_bot = vec![0u8; y_top.len()];
    let mut cr_top = vec![0u8; y_top.len()];
    let mut cr_bot = vec![0u8; y_top.len()];
    upsample_h2v2_fancy_rows(
        &prev_cb,
        &curr_cb,
        &next_cb,
        y_top.len(),
        &mut cb_top,
        &mut cb_bot,
    );
    upsample_h2v2_fancy_rows(
        &prev_cr,
        &curr_cr,
        &next_cr,
        y_top.len(),
        &mut cr_top,
        &mut cr_bot,
    );

    let expected_top: Vec<u8> = y_top
        .iter()
        .zip(cb_top.iter())
        .zip(cr_top.iter())
        .flat_map(|((&y, &cb), &cr)| <[u8; 3]>::from(ycbcr_to_rgb(y, cb, cr)))
        .collect();
    let expected_bot: Vec<u8> = y_bot
        .iter()
        .zip(cb_bot.iter())
        .zip(cr_bot.iter())
        .flat_map(|((&y, &cb), &cr)| <[u8; 3]>::from(ycbcr_to_rgb(y, cb, cr)))
        .collect();

    assert_eq!(dst_top, expected_top);
    assert_eq!(dst_bot, expected_bot);
}

#[test]
fn backend_scalar_420_row_pair_matches_reference_for_odd_widths() {
    let y_top = [16u8, 24, 32, 40, 48, 56, 64];
    let y_bot = [80u8, 88, 96, 104, 112, 120, 128];
    let prev_cb = [120u8, 100, 140, 160];
    let curr_cb = [110u8, 90, 130, 170];
    let next_cb = [100u8, 80, 120, 180];
    let prev_cr = [130u8, 150, 170, 190];
    let curr_cr = [140u8, 160, 180, 200];
    let next_cr = [150u8, 170, 190, 210];

    assert_rgb420_pair_matches_scalar(
        "scalar dispatch odd-width 4:2:0 pair",
        super::BackendKind::Scalar,
        Rgb420Fixture::new(
            &y_top,
            Some(&y_bot),
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        ),
    );
}

#[test]
fn backend_scalar_420_row_pair_handles_missing_bottom_row() {
    let y_top = [16u8, 24, 32, 40, 48];
    let prev_cb = [120u8, 100, 140];
    let curr_cb = [110u8, 90, 130];
    let next_cb = [100u8, 80, 120];
    let prev_cr = [130u8, 150, 170];
    let curr_cr = [140u8, 160, 180];
    let next_cr = [150u8, 170, 190];

    assert_rgb420_pair_matches_scalar(
        "scalar dispatch top-only 4:2:0 pair",
        super::BackendKind::Scalar,
        Rgb420Fixture::new(
            &y_top,
            None,
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        ),
    );
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the synthetic byte pattern intentionally wraps the bounded row index"
)]
fn backend_scalar_420_cropped_row_pair_matches_full_width_crop() {
    let backend = backend_for_kind(super::BackendKind::Scalar);
    let width = 73usize;
    let crop_start = 3usize;
    let crop_width = 53usize;
    let chroma_width = width.div_ceil(2);
    let y_top: Vec<u8> = (0..width)
        .map(|i| ((i as u8).wrapping_mul(37)).wrapping_add(11))
        .collect();
    let y_bot: Vec<u8> = (0..width)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(19)))
        .collect();
    let prev_cb: Vec<u8> = (0..chroma_width)
        .map(|i| ((i as u8).wrapping_mul(17)).wrapping_add(41))
        .collect();
    let curr_cb: Vec<u8> = (0..chroma_width)
        .map(|i| ((i as u8).wrapping_mul(29)).wrapping_add(13))
        .collect();
    let next_cb: Vec<u8> = (0..chroma_width)
        .map(|i| ((i as u8).wrapping_mul(43)).wrapping_add(7))
        .collect();
    let prev_cr: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(11)))
        .collect();
    let curr_cr: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(23)))
        .collect();
    let next_cr: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(31)))
        .collect();

    let mut expected_top = vec![0u8; width * 3];
    let mut expected_bot = vec![0u8; width * 3];
    scalar::fill_rgb_row_pair_from_420(rgb420_pair!(
        &y_top,
        Some(&y_bot),
        &prev_cb,
        &curr_cb,
        &next_cb,
        &prev_cr,
        &curr_cr,
        &next_cr,
        &mut expected_top,
        Some(&mut expected_bot),
    ));

    let mut actual_top = vec![0u8; crop_width * 3];
    let mut actual_bot = vec![0u8; crop_width * 3];
    backend.fill_rgb_row_pair_from_420_cropped(rgb420_cropped_pair!(
        &y_top,
        Some(&y_bot),
        &prev_cb,
        &curr_cb,
        &next_cb,
        &prev_cr,
        &curr_cr,
        &next_cr,
        crop_start,
        crop_width,
        &mut actual_top,
        Some(&mut actual_bot),
    ));

    let crop_bytes = crop_width * 3;
    let crop_byte_start = crop_start * 3;
    assert_eq!(
        actual_top,
        expected_top[crop_byte_start..crop_byte_start + crop_bytes]
    );
    assert_eq!(
        actual_bot,
        expected_bot[crop_byte_start..crop_byte_start + crop_bytes]
    );
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the synthetic byte pattern intentionally wraps the bounded row index"
)]
fn backend_scalar_420_cropped_top_only_matches_full_width_crop() {
    let backend = backend_for_kind(super::BackendKind::Scalar);
    let width = 31usize;
    let crop_start = 1usize;
    let crop_width = 17usize;
    let chroma_width = width.div_ceil(2);
    let y_top: Vec<u8> = (0..width)
        .map(|i| ((i as u8).wrapping_mul(53)).wrapping_add(97))
        .collect();
    let prev_cb: Vec<u8> = (0..chroma_width)
        .map(|i| ((i as u8).wrapping_mul(23)).wrapping_add(19))
        .collect();
    let curr_cb: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(31)))
        .collect();
    let next_cb: Vec<u8> = (0..chroma_width)
        .map(|i| ((i as u8).wrapping_mul(7)).wrapping_add(113))
        .collect();
    let prev_cr: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(13)))
        .collect();
    let curr_cr: Vec<u8> = (0..chroma_width)
        .map(|i| ((i as u8).wrapping_mul(29)).wrapping_add(3))
        .collect();
    let next_cr: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(17)))
        .collect();

    let mut expected_top = vec![0u8; width * 3];
    scalar::fill_rgb_row_pair_from_420(rgb420_pair!(
        &y_top,
        None,
        &prev_cb,
        &curr_cb,
        &next_cb,
        &prev_cr,
        &curr_cr,
        &next_cr,
        &mut expected_top,
        None,
    ));

    let mut actual_top = vec![0u8; crop_width * 3];
    backend.fill_rgb_row_pair_from_420_cropped(rgb420_cropped_pair!(
        &y_top,
        None,
        &prev_cb,
        &curr_cb,
        &next_cb,
        &prev_cr,
        &curr_cr,
        &next_cr,
        crop_start,
        crop_width,
        &mut actual_top,
        None,
    ));

    let crop_bytes = crop_width * 3;
    let crop_byte_start = crop_start * 3;
    assert_eq!(
        actual_top,
        expected_top[crop_byte_start..crop_byte_start + crop_bytes]
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_ycbcr_rows_match_scalar_reference_for_tail_widths() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    let y = [0u8, 16, 33, 64, 96, 127, 128, 129, 160, 192, 224, 255, 12];
    let cb = [255u8, 240, 200, 180, 160, 140, 128, 120, 96, 64, 32, 16, 0];
    let cr = [0u8, 15, 32, 64, 96, 120, 128, 136, 160, 192, 224, 240, 255];
    assert_ycbcr_rows_match_scalar(
        "AVX2 tail width",
        &y,
        &cb,
        &cr,
        super::x86::fill_rgb_row_from_ycbcr_for_test,
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_ycbcr_rows_use_shortest_safe_prefix() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    let y = [16u8, 40, 90, 200, 12, 24, 48, 96];
    let cb = [128u8, 100, 200, 180, 90];
    let cr = [128u8, 220, 10, 90, 70, 60, 50];
    assert_ycbcr_rows_match_scalar(
        "AVX2 shortest safe prefix",
        &y,
        &cb,
        &cr,
        super::x86::fill_rgb_row_from_ycbcr_for_test,
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_gray_rows_match_scalar_reference() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    let gray = [0u8, 16, 33, 64, 96, 127, 128, 129, 160, 192, 224, 255, 12];
    assert_gray_rows_match_scalar(
        "AVX2 gray row",
        &gray,
        super::x86::fill_rgb_row_from_gray_for_test,
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_rgb_rows_match_scalar_reference() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    let r = [0u8, 16, 33, 64, 96, 127, 128, 129, 160, 192, 224, 255, 12];
    let g = [255u8, 240, 200, 180, 160, 140, 128, 120, 96, 64, 32, 16, 0];
    let b = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    assert_rgb_rows_match_scalar(
        "AVX2 RGB row",
        &r,
        &g,
        &b,
        super::x86::fill_rgb_row_from_rgb_for_test,
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_ycbcr_rows_match_scalar_reference_across_multiple_chunks() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    let len = 31usize;
    let y: Vec<u8> = (0..len)
        .map(|i| (x86_fixture_byte(i).wrapping_mul(37)).wrapping_add(11))
        .collect();
    let cb: Vec<u8> = (0..len)
        .map(|i| 255u8.wrapping_sub(x86_fixture_byte(i).wrapping_mul(29)))
        .collect();
    let cr: Vec<u8> = (0..len)
        .map(|i| (x86_fixture_byte(i).wrapping_mul(53)).wrapping_add(97))
        .collect();
    assert_ycbcr_rows_match_scalar(
        "AVX2 multiple chunks",
        &y,
        &cb,
        &cr,
        super::x86::fill_rgb_row_from_ycbcr_for_test,
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_420_row_pair_matches_scalar_reference() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    let y_top = [16u8, 24, 32, 40, 48, 56, 64, 72];
    let y_bot = [80u8, 88, 96, 104, 112, 120, 128, 136];
    let prev_cb = [120u8, 100, 140, 160];
    let curr_cb = [110u8, 90, 130, 170];
    let next_cb = [100u8, 80, 120, 180];
    let prev_cr = [130u8, 150, 170, 190];
    let curr_cr = [140u8, 160, 180, 200];
    let next_cr = [150u8, 170, 190, 210];

    assert_rgb420_pair_matches_scalar(
        "AVX2 even-width 4:2:0 pair",
        super::BackendKind::Avx2,
        Rgb420Fixture::new(
            &y_top,
            Some(&y_bot),
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        ),
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_420_row_pair_matches_scalar_reference_for_odd_widths() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    let y_top = [16u8, 24, 32, 40, 48, 56, 64];
    let y_bot = [80u8, 88, 96, 104, 112, 120, 128];
    let prev_cb = [120u8, 100, 140, 160];
    let curr_cb = [110u8, 90, 130, 170];
    let next_cb = [100u8, 80, 120, 180];
    let prev_cr = [130u8, 150, 170, 190];
    let curr_cr = [140u8, 160, 180, 200];
    let next_cr = [150u8, 170, 190, 210];

    assert_rgb420_pair_matches_scalar(
        "AVX2 odd-width 4:2:0 pair",
        super::BackendKind::Avx2,
        Rgb420Fixture::new(
            &y_top,
            Some(&y_bot),
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        ),
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_420_row_pair_handles_missing_bottom_row() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    let y_top = [16u8, 24, 32, 40, 48];
    let prev_cb = [120u8, 100, 140];
    let curr_cb = [110u8, 90, 130];
    let next_cb = [100u8, 80, 120];
    let prev_cr = [130u8, 150, 170];
    let curr_cr = [140u8, 160, 180];
    let next_cr = [150u8, 170, 190];

    assert_rgb420_pair_matches_scalar(
        "AVX2 top-only 4:2:0 pair",
        super::BackendKind::Avx2,
        Rgb420Fixture::new(
            &y_top,
            None,
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        ),
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_420_cropped_row_pair_matches_scalar_reference() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    let width = 73usize;
    let crop_start = 3usize;
    let crop_width = 53usize;
    let chroma_width = width.div_ceil(2);
    let y_top: Vec<u8> = (0..width)
        .map(|i| (x86_fixture_byte(i).wrapping_mul(37)).wrapping_add(11))
        .collect();
    let y_bot: Vec<u8> = (0..width)
        .map(|i| 255u8.wrapping_sub(x86_fixture_byte(i).wrapping_mul(19)))
        .collect();
    let prev_cb: Vec<u8> = (0..chroma_width)
        .map(|i| (x86_fixture_byte(i).wrapping_mul(17)).wrapping_add(41))
        .collect();
    let curr_cb: Vec<u8> = (0..chroma_width)
        .map(|i| (x86_fixture_byte(i).wrapping_mul(29)).wrapping_add(13))
        .collect();
    let next_cb: Vec<u8> = (0..chroma_width)
        .map(|i| (x86_fixture_byte(i).wrapping_mul(43)).wrapping_add(7))
        .collect();
    let prev_cr: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub(x86_fixture_byte(i).wrapping_mul(11)))
        .collect();
    let curr_cr: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub(x86_fixture_byte(i).wrapping_mul(23)))
        .collect();
    let next_cr: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub(x86_fixture_byte(i).wrapping_mul(31)))
        .collect();

    assert_rgb420_cropped_pair_matches_scalar(
        "AVX2 cropped 4:2:0 pair",
        super::BackendKind::Avx2,
        Rgb420Fixture::new(
            &y_top,
            Some(&y_bot),
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        ),
        crop_start,
        crop_width,
    );
}

/// Every row width up to several 32-pixel chunks, with chroma rows exactly
/// as long as the width needs and one sample longer, paired and alone: the
/// first and last chunks replicate edge chroma, the ones between read it in
/// place, and a partial last chunk goes through padded copies.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_420_row_pair_matches_scalar_reference_across_widths() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut state = 0x0123_4567_89ab_cdef_u64;
    let mut row = |len: usize| -> Vec<u8> {
        (0..len)
            .map(|_| {
                let [byte, ..] =
                    crate::internal::bit_reader::tests::next_random(&mut state).to_le_bytes();
                byte
            })
            .collect()
    };
    for width in 1..=160_usize {
        for extra_chroma in [0, 1] {
            let chroma_width = width.div_ceil(2) + extra_chroma;
            let y_top = row(width);
            let y_bottom = row(width);
            let cb = [row(chroma_width), row(chroma_width), row(chroma_width)];
            let cr = [row(chroma_width), row(chroma_width), row(chroma_width)];
            for bottom in [Some(&y_bottom[..]), None] {
                assert_rgb420_pair_matches_scalar(
                    &format!(
                        "AVX2 4:2:0 width {width}, chroma {chroma_width}, bottom {}",
                        bottom.is_some()
                    ),
                    super::BackendKind::Avx2,
                    Rgb420Fixture::new(
                        &y_top,
                        bottom,
                        [&cb[0], &cb[1], &cb[2]],
                        [&cr[0], &cr[1], &cr[2]],
                    ),
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_420_row_pair_uses_shortest_safe_prefix() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    let y_top = [16u8, 24, 32, 40, 48, 56, 64, 72, 80];
    let y_bot = [80u8, 88, 96, 104];
    let prev_cb = [120u8, 100, 140];
    let curr_cb = [110u8, 90, 130];
    let next_cb = [100u8, 80, 120];
    let prev_cr = [130u8, 150, 170];
    let curr_cr = [140u8, 160, 180];
    let next_cr = [150u8, 170, 190];

    let safe_width = y_bot.len();
    assert_rgb420_pair_uses_safe_prefix(
        "AVX2 shortest safe 4:2:0 prefix",
        super::BackendKind::Avx2,
        Rgb420Fixture::new(
            &y_top,
            Some(&y_bot),
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        ),
        safe_width,
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_ycbcr_rows_match_scalar_reference_for_tail_widths() {
    let y = [0u8, 16, 33, 64, 96, 127, 128, 129, 160, 192, 224, 255, 12];
    let cb = [255u8, 240, 200, 180, 160, 140, 128, 120, 96, 64, 32, 16, 0];
    let cr = [0u8, 15, 32, 64, 96, 120, 128, 136, 160, 192, 224, 240, 255];
    assert_ycbcr_rows_match_scalar(
        "NEON tail width",
        &y,
        &cb,
        &cr,
        super::neon::fill_rgb_row_from_ycbcr_for_test,
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_ycbcr_rows_use_shortest_safe_prefix() {
    let y = [16u8, 40, 90, 200, 12, 24, 48, 96];
    let cb = [128u8, 100, 200, 180, 90];
    let cr = [128u8, 220, 10, 90, 70, 60, 50];
    assert_ycbcr_rows_match_scalar(
        "NEON shortest safe prefix",
        &y,
        &cb,
        &cr,
        super::neon::fill_rgb_row_from_ycbcr_for_test,
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the synthetic byte pattern intentionally wraps the bounded row index"
)]
fn neon_ycbcr_rows_match_scalar_reference_across_multiple_chunks() {
    let len = 31usize;
    let y: Vec<u8> = (0..len)
        .map(|i| ((i as u8).wrapping_mul(37)).wrapping_add(11))
        .collect();
    let cb: Vec<u8> = (0..len)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(29)))
        .collect();
    let cr: Vec<u8> = (0..len)
        .map(|i| ((i as u8).wrapping_mul(53)).wrapping_add(97))
        .collect();
    assert_ycbcr_rows_match_scalar(
        "NEON multiple chunks",
        &y,
        &cb,
        &cr,
        super::neon::fill_rgb_row_from_ycbcr_for_test,
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the synthetic byte pattern intentionally wraps the row index to exercise tails"
)]
fn neon_ycbcr_rows_match_scalar_reference_for_offset_subslice_and_odd_tail_width() {
    let len = 255usize;
    let y_buf: Vec<u8> = (0..len + 3)
        .map(|i| ((i as u8).wrapping_mul(37)).wrapping_add(11))
        .collect();
    let cb_buf: Vec<u8> = (0..len + 3)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(29)))
        .collect();
    let cr_buf: Vec<u8> = (0..len + 3)
        .map(|i| ((i as u8).wrapping_mul(53)).wrapping_add(97))
        .collect();
    let y = &y_buf[1..=len];
    let cb = &cb_buf[1..=len];
    let cr = &cr_buf[1..=len];
    assert_ycbcr_rows_match_scalar(
        "NEON offset subslice and odd tail",
        y,
        cb,
        cr,
        super::neon::fill_rgb_row_from_ycbcr_for_test,
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_420_row_pair_matches_scalar_reference_for_tail_widths() {
    let y_top = [0u8, 16, 33, 64, 96, 127, 128, 129, 160, 192, 224, 255, 12];
    let y_bot = [12u8, 255, 224, 192, 160, 129, 128, 127, 96, 64, 33, 16, 0];
    let prev_cb = [255u8, 240, 200, 180, 160, 140, 128];
    let curr_cb = [240u8, 220, 180, 160, 140, 120, 96];
    let next_cb = [220u8, 200, 160, 140, 120, 96, 64];
    let prev_cr = [0u8, 15, 32, 64, 96, 120, 128];
    let curr_cr = [16u8, 32, 64, 96, 120, 136, 160];
    let next_cr = [32u8, 64, 96, 120, 136, 160, 192];

    assert_rgb420_pair_matches_scalar(
        "NEON tail-width 4:2:0 pair",
        super::BackendKind::Neon,
        Rgb420Fixture::new(
            &y_top,
            Some(&y_bot),
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        ),
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the synthetic byte pattern intentionally wraps the bounded row index"
)]
fn neon_420_row_pair_matches_scalar_reference_across_multiple_chunks() {
    for len in [31usize, 63, 127, 257, 511] {
        let y_top: Vec<u8> = (0..len)
            .map(|i| ((i as u8).wrapping_mul(37)).wrapping_add(11))
            .collect();
        let y_bot: Vec<u8> = (0..len)
            .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(19)))
            .collect();
        let chroma_len = len.div_ceil(2);
        let prev_cb: Vec<u8> = (0..chroma_len)
            .map(|i| ((i as u8).wrapping_mul(17)).wrapping_add(41))
            .collect();
        let curr_cb: Vec<u8> = (0..chroma_len)
            .map(|i| ((i as u8).wrapping_mul(29)).wrapping_add(13))
            .collect();
        let next_cb: Vec<u8> = (0..chroma_len)
            .map(|i| ((i as u8).wrapping_mul(43)).wrapping_add(7))
            .collect();
        let prev_cr: Vec<u8> = (0..chroma_len)
            .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(11)))
            .collect();
        let curr_cr: Vec<u8> = (0..chroma_len)
            .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(23)))
            .collect();
        let next_cr: Vec<u8> = (0..chroma_len)
            .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(31)))
            .collect();
        let fixture = Rgb420Fixture::new(
            &y_top,
            Some(&y_bot),
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        );
        assert_rgb420_pair_matches_scalar(
            "NEON 16k-1 multi-chunk 4:2:0 pair",
            super::BackendKind::Neon,
            fixture,
        );

        let mut dst_top = vec![0xA5; len * 3 + 7];
        let mut dst_bottom = vec![0xA5; len * 3 + 7];
        backend_for_kind(super::BackendKind::Neon)
            .fill_rgb_row_pair_from_420(fixture.request(&mut dst_top, Some(&mut dst_bottom)));
        assert_eq!(&dst_top[len * 3..], &[0xA5; 7], "top suffix width {len}");
        assert_eq!(
            &dst_bottom[len * 3..],
            &[0xA5; 7],
            "bottom suffix width {len}"
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_420_row_pair_uses_shortest_safe_prefix() {
    let y_top = [16u8, 24, 32, 40, 48, 56, 64, 72, 80];
    let y_bot = [80u8, 88, 96, 104];
    let prev_cb = [120u8, 100, 140];
    let curr_cb = [110u8, 90, 130];
    let next_cb = [100u8, 80, 120];
    let prev_cr = [130u8, 150, 170];
    let curr_cr = [140u8, 160, 180];
    let next_cr = [150u8, 170, 190];

    let safe_width = y_bot.len();
    assert_rgb420_pair_uses_safe_prefix(
        "NEON shortest safe 4:2:0 prefix",
        super::BackendKind::Neon,
        Rgb420Fixture::new(
            &y_top,
            Some(&y_bot),
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        ),
        safe_width,
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_420_row_pair_handles_missing_bottom_row() {
    let y_top = [16u8, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96];
    let prev_cb = [120u8, 100, 140, 160, 180, 200];
    let curr_cb = [110u8, 90, 130, 170, 190, 210];
    let next_cb = [100u8, 80, 120, 180, 200, 220];
    let prev_cr = [130u8, 150, 170, 190, 210, 230];
    let curr_cr = [140u8, 160, 180, 200, 220, 240];
    let next_cr = [150u8, 170, 190, 210, 230, 250];

    assert_rgb420_pair_matches_scalar(
        "NEON top-only 4:2:0 pair",
        super::BackendKind::Neon,
        Rgb420Fixture::new(
            &y_top,
            None,
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        ),
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the synthetic byte pattern intentionally wraps the bounded row index"
)]
fn neon_420_cropped_row_pair_matches_scalar_reference_across_chunks() {
    let width = 73usize;
    let crop_start = 3usize;
    let crop_width = 53usize;
    let chroma_width = width.div_ceil(2);
    let y_top: Vec<u8> = (0..width)
        .map(|i| ((i as u8).wrapping_mul(37)).wrapping_add(11))
        .collect();
    let y_bot: Vec<u8> = (0..width)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(19)))
        .collect();
    let prev_cb: Vec<u8> = (0..chroma_width)
        .map(|i| ((i as u8).wrapping_mul(17)).wrapping_add(41))
        .collect();
    let curr_cb: Vec<u8> = (0..chroma_width)
        .map(|i| ((i as u8).wrapping_mul(29)).wrapping_add(13))
        .collect();
    let next_cb: Vec<u8> = (0..chroma_width)
        .map(|i| ((i as u8).wrapping_mul(43)).wrapping_add(7))
        .collect();
    let prev_cr: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(11)))
        .collect();
    let curr_cr: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(23)))
        .collect();
    let next_cr: Vec<u8> = (0..chroma_width)
        .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(31)))
        .collect();

    assert_rgb420_cropped_pair_matches_scalar(
        "NEON cropped 4:2:0 pair",
        super::BackendKind::Neon,
        Rgb420Fixture::new(
            &y_top,
            Some(&y_bot),
            [&prev_cb, &curr_cb, &next_cb],
            [&prev_cr, &curr_cr, &next_cr],
        ),
        crop_start,
        crop_width,
    );
}

#[test]
fn every_backend_matches_the_64_bit_scalar_12bit_idct() {
    // Includes blocks beyond the NEON 32-bit guard, which must fall back.
    let blocks = [
        [0i16; 64],
        core::array::from_fn(|i| if i == 0 { i16::MAX } else { 0 }),
        core::array::from_fn(|i| if i % 3 == 0 { i16::MIN } else { 1_000 }),
        core::array::from_fn(|i| i16::try_from(i * 37 % 211).expect("small") - 100),
        core::array::from_fn(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN }),
    ];
    for backend in available_backends() {
        for (index, block) in blocks.iter().enumerate() {
            let mut expected = [0u16; 64];
            crate::idct::scalar::idct_islow_12bit(block, &mut expected);
            let mut actual = [0u16; 64];
            backend.idct_12bit(block, &mut actual);
            assert_eq!(actual, expected, "{:?} block {index}", backend.kind());
        }
    }
}

#[test]
fn fancy_h2v2_rows_match_the_per_sample_reference_on_every_backend() {
    let mut state = 0x1357_9bdf_u32;
    let mut row = |len: usize| -> Vec<u8> {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                u8::try_from(state >> 24).expect("byte")
            })
            .collect()
    };
    for chroma_width in 1..=70usize {
        let (prev, curr, next) = (row(chroma_width), row(chroma_width), row(chroma_width));
        for output_width in [2 * chroma_width, 2 * chroma_width - 1, chroma_width] {
            for bottom in [false, true] {
                let rows = [&prev[..], &curr[..], &next[..]];
                let expected = h2v2_reference_row(rows, output_width, bottom);
                for backend in available_backends() {
                    assert_h2v2_row_matches_reference(
                        backend,
                        rows,
                        &expected,
                        bottom,
                        format_args!("chroma {chroma_width} width {output_width} bottom {bottom}"),
                    );
                }
            }
        }
    }
}

/// Every interior output of a fancy 4:2:0 row is `(3 * a + b + 7) >> 4` or
/// `(3 * b + a + 8) >> 4` of two adjacent column sums `a`, `b` in
/// `0..=1020`. Rows alternating one column sum with all others cover every
/// ordered `(a, b)` pair, and a row of all 65,536 `(curr, near)` sample
/// pairs covers every way to form a column sum.
#[test]
fn fancy_h2v2_interior_matches_the_reference_for_every_column_sum_pair() {
    // A (curr, near) sample pair with column sum 3 * curr + near == sum.
    let samples = |sum: u16| -> (u8, u8) {
        let curr = (sum / 3).min(255);
        let near = sum - 3 * curr;
        (
            u8::try_from(curr).expect("byte"),
            u8::try_from(near).expect("byte"),
        )
    };
    let rows = (0..=1020u16)
        .map(|left| -> (Vec<u8>, Vec<u8>) {
            (0..=1020u16)
                .flat_map(|right| [samples(left), samples(right)])
                .unzip()
        })
        .chain(core::iter::once(
            (0..=u16::MAX)
                .map(|pair| <(u8, u8)>::from(pair.to_le_bytes()))
                .unzip(),
        ));
    for (curr, near) in rows {
        // `near` serves as the previous row of a top output.
        let rows = [&near[..], &curr[..], &near[..]];
        let expected = h2v2_reference_row(rows, 2 * curr.len(), false);
        for backend in available_backends() {
            assert_h2v2_row_matches_reference(
                backend,
                rows,
                &expected,
                false,
                format_args!("row of {} samples", curr.len()),
            );
        }
    }
}

/// Random bytes from a fixed seed, so failures reproduce.
fn seeded_rows(seed: u64) -> impl FnMut(usize) -> Vec<u8> {
    let mut state = seed;
    move |len| {
        (0..len)
            .map(|_| {
                let [byte, ..] =
                    crate::internal::bit_reader::tests::next_random(&mut state).to_le_bytes();
                byte
            })
            .collect()
    }
}

/// The SIMD backends other than scalar this host can run.
fn vector_backends() -> impl Iterator<Item = super::Backend> {
    available_backends().filter(|backend| backend.kind() != super::BackendKind::Scalar)
}

/// `backend`'s cropped 4:2:0 rows equal the scalar rows of the crop's
/// columns the luma and chroma rows cover, and nothing past those columns is
/// written.
fn assert_rgb420_crop_matches_scalar(
    backend: super::Backend,
    fixture: Rgb420Fixture<'_>,
    crop_start: usize,
    crop_width: usize,
    label: core::fmt::Arguments<'_>,
) {
    let covered = (2 * fixture.chroma.min_width())
        .min(fixture.y_top.len())
        .saturating_sub(crop_start)
        .min(crop_width);
    let mut expected_top = vec![0xAA; crop_width * 3];
    let mut expected_bottom = fixture.y_bottom.map(|_| vec![0xAA; crop_width * 3]);
    if covered > 0 {
        let end = crop_start + covered;
        scalar::fill_rgb_row_pair_from_420_cropped(super::Rgb420CroppedRowPair::new(
            super::Rgb420RowPair::new(
                &fixture.y_top[..end],
                fixture.y_bottom.map(|row| &row[..end]),
                fixture.chroma,
                &mut expected_top[..covered * 3],
                expected_bottom
                    .as_deref_mut()
                    .map(|row| &mut row[..covered * 3]),
            ),
            super::Rgb420Crop::new(crop_start, covered),
        ));
    }

    let mut actual_top = vec![0xAA; crop_width * 3];
    let mut actual_bottom = fixture.y_bottom.map(|_| vec![0xAA; crop_width * 3]);
    backend.fill_rgb_row_pair_from_420_cropped(fixture.cropped_request(
        crop_start,
        crop_width,
        &mut actual_top,
        actual_bottom.as_deref_mut(),
    ));
    let kind = backend.kind();
    assert_eq!(actual_top, expected_top, "{kind:?} {label}: top row");
    assert_eq!(
        actual_bottom, expected_bottom,
        "{kind:?} {label}: bottom row"
    );
}

/// Every crop of rows up to a little over two 32-pixel chunks wide, of odd
/// and even width, paired and alone: odd and even first columns, crops of
/// one or two pixels, and crops touching either end of the row, where edge
/// chroma is replicated.
#[test]
fn every_backend_420_crop_matches_scalar_for_every_small_geometry() {
    let mut row = seeded_rows(0x2468_ace0_1357_9bdf);
    for chroma_width in 1..=36_usize {
        let cb = [row(chroma_width), row(chroma_width), row(chroma_width)];
        let cr = [row(chroma_width), row(chroma_width), row(chroma_width)];
        for row_width in [2 * chroma_width - 1, 2 * chroma_width] {
            let (y_top, y_bottom) = (row(row_width), row(row_width));
            for bottom in [Some(&y_bottom[..]), None] {
                let fixture = Rgb420Fixture::new(
                    &y_top,
                    bottom,
                    cb.each_ref().map(Vec::as_slice),
                    cr.each_ref().map(Vec::as_slice),
                );
                for crop_start in 0..row_width {
                    for crop_width in 1..=row_width - crop_start {
                        for backend in vector_backends() {
                            assert_rgb420_crop_matches_scalar(
                                backend,
                                fixture,
                                crop_start,
                                crop_width,
                                format_args!(
                                    "width {row_width}, crop {crop_start}+{crop_width}, \
                                     bottom {}",
                                    bottom.is_some()
                                ),
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Random crops of random rows several chunks wide. With `overreach == 0`
/// the chroma rows cover the luma rows and the crops stay inside them;
/// otherwise the luma rows may run up to `overreach` columns past what the
/// chroma rows cover and the crops up to `overreach` past the row's end,
/// and only the covered columns may be written.
fn assert_random_420_crops_match_scalar(
    backend: super::Backend,
    seed: u64,
    overreach: usize,
    cases: usize,
) {
    let mut row = seeded_rows(seed);
    let mut state = seed.rotate_left(17) | 1;
    let mut below = |bound: usize| -> usize {
        let value = crate::internal::bit_reader::tests::next_random(&mut state);
        usize::try_from(value % u64::try_from(bound).expect("bound fits u64"))
            .expect("value below a usize bound")
    };
    for case in 0..cases {
        let chroma_width = 2 + below(300);
        let row_width = 2 * chroma_width - 1 + below(2 + overreach);
        let cb = [row(chroma_width), row(chroma_width), row(chroma_width)];
        let cr = [row(chroma_width), row(chroma_width), row(chroma_width)];
        let (y_top, y_bottom) = (row(row_width), row(row_width));
        let crop_start = below(row_width);
        let crop_width = 1 + below(row_width - crop_start + overreach);
        let bottom = (case % 2 == 0).then_some(&y_bottom[..]);
        assert_rgb420_crop_matches_scalar(
            backend,
            Rgb420Fixture::new(
                &y_top,
                bottom,
                cb.each_ref().map(Vec::as_slice),
                cr.each_ref().map(Vec::as_slice),
            ),
            crop_start,
            crop_width,
            format_args!(
                "case {case}: width {row_width}, chroma {chroma_width}, \
                 crop {crop_start}+{crop_width}, bottom {}",
                bottom.is_some()
            ),
        );
    }
}

#[test]
fn every_backend_420_crop_matches_scalar_for_random_rows() {
    for backend in vector_backends() {
        assert_random_420_crops_match_scalar(backend, 0x0f1e_2d3c_4b5a_6978, 0, 2_000);
    }
}

/// The AVX2 kernel cuts a crop to the columns both the luma and the chroma
/// rows cover.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_420_crop_stops_where_the_rows_end() {
    let Some(backend) = super::Backend::for_test_kind(super::BackendKind::Avx2) else {
        return;
    };
    assert_random_420_crops_match_scalar(backend, 0x7766_5544_3322_1100, 4, 1_000);
}

/// Random rows of every width up to five 32-pixel chunks, with chroma rows
/// as long as the width needs and one sample longer, which the right edge
/// rule must not read.
#[test]
fn every_backend_fused_422_matches_scalar_for_random_rows() {
    let mut row = seeded_rows(0x5a5a_1234_c3c3_9876);
    for width in 1..=160_usize {
        for extra_chroma in [0, 1] {
            let chroma_width = width.div_ceil(2) + extra_chroma;
            let (y, cb, cr) = (row(width), row(chroma_width), row(chroma_width));
            let mut expected = vec![0xAA; width * 3 + 3];
            scalar::fill_rgb_row_from_422(super::Rgb422Row::new(
                &y,
                &cb,
                &cr,
                &mut expected[..width * 3],
            ));
            for backend in vector_backends() {
                let mut actual = vec![0xAA; width * 3 + 3];
                backend.fill_rgb_row_from_422(super::Rgb422Row::new(
                    &y,
                    &cb,
                    &cr,
                    &mut actual[..width * 3],
                ));
                assert_eq!(
                    actual,
                    expected,
                    "{:?} width {width}, chroma {chroma_width}",
                    backend.kind()
                );
            }
        }
    }
}

#[test]
fn every_backend_fused_422_matches_separate_fancy_upsample_and_color_conversion() {
    let widths = [
        1usize, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1023, 1024, 1025,
    ];
    for backend in available_backends() {
        let kind = backend.kind();
        for width in widths {
            let chroma_width = width.div_ceil(2);
            for prefix in [0usize, 1, 3] {
                let y_storage = (0..width + prefix)
                    .map(|i| {
                        u8::try_from(i.wrapping_mul(37).wrapping_add(5) & 0xff).expect("masked")
                    })
                    .collect::<Vec<_>>();
                let cb_storage = (0..chroma_width + prefix)
                    .map(|i| {
                        u8::try_from(i.wrapping_mul(17).wrapping_add(41) & 0xff).expect("masked")
                    })
                    .collect::<Vec<_>>();
                let cr_storage = (0..chroma_width + prefix)
                    .map(|i| {
                        u8::try_from(i.wrapping_mul(29).wrapping_add(173) & 0xff).expect("masked")
                    })
                    .collect::<Vec<_>>();
                let y = &y_storage[prefix..];
                let cb = &cb_storage[prefix..];
                let cr = &cr_storage[prefix..];

                let mut cb_up = vec![0u8; width];
                let mut cr_up = vec![0u8; width];
                crate::color::upsample::upsample_h2v1_fancy_row(cb, width, &mut cb_up);
                crate::color::upsample::upsample_h2v1_fancy_row(cr, width, &mut cr_up);
                let mut expected = vec![0u8; width * 3];
                scalar::fill_rgb_row_from_ycbcr(y, &cb_up, &cr_up, &mut expected);

                let mut actual = vec![0xA5; width * 3 + 7];
                backend.fill_rgb_row_from_422(super::Rgb422Row::new(
                    y,
                    cb,
                    cr,
                    &mut actual[..width * 3],
                ));
                assert_eq!(
                    &actual[..width * 3],
                    expected,
                    "{kind:?} width={width} prefix={prefix}"
                );
                assert_eq!(&actual[width * 3..], &[0xA5; 7]);
            }
        }
    }
}
