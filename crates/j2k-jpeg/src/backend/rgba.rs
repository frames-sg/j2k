// SPDX-License-Identifier: MIT OR Apache-2.0

//! In-place expansion of an interleaved RGB row to RGBA.
//!
//! The RGB kernels write three bytes per pixel into the start of the
//! caller's RGBA row; expanding from the last pixel backwards then never
//! overwrites an RGB pixel that is still to be read.

/// Expand the `width` RGB pixels at the start of `row` to `width` RGBA
/// pixels with a constant `alpha`. `row` holds at least `4 * width` bytes;
/// bytes past them are left alone.
pub(super) fn expand_rgb_row_in_place(row: &mut [u8], width: usize, alpha: u8) {
    expand_leading_pixels(&mut row[..width * 4], width, alpha);
}

/// Expand pixels `0..count`, last first. Callers have already expanded the
/// pixels after them.
fn expand_leading_pixels(row: &mut [u8], count: usize, alpha: u8) {
    for x in (0..count).rev() {
        let rgb = [row[x * 3], row[x * 3 + 1], row[x * 3 + 2]];
        row[x * 4..x * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], alpha]);
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) mod avx2 {
    use core::arch::x86_64::{
        _mm256_castsi128_si256, _mm256_inserti128_si256, _mm256_or_si256, _mm256_set1_epi32,
        _mm256_shuffle_epi8,
    };

    use super::expand_leading_pixels;
    use crate::simd::x86::exact_avx2_kernel;
    use crate::simd::x86_memory;

    /// Pixels per step: four in each 128-bit lane.
    const PIXELS: usize = 8;
    /// Source bytes a step loads: a 16-byte window at each lane's four
    /// pixels, the second starting twelve bytes after the first.
    const SOURCE_BYTES: usize = 12 + 16;

    /// `vpshufb` mask spreading four RGB pixels over four RGBA pixels, with
    /// the alpha bytes zeroed.
    const SPREAD: [u8; 16] = [0, 1, 2, 0x80, 3, 4, 5, 0x80, 6, 7, 8, 0x80, 9, 10, 11, 0x80];

    exact_avx2_kernel! {
        /// [`super::expand_rgb_row_in_place`], eight pixels at a time.
        pub(in crate::backend) fn expand_rgb_row_in_place(
            avx2: ExactAvx2,
            row: &mut [u8],
            width: usize,
            alpha: u8,
        ) {
            let row = &mut row[..width * 4];
            let spread = x86_memory::broadcast_u8x16(&SPREAD);
            let alpha_lanes = _mm256_set1_epi32(i32::from_le_bytes([0, 0, 0, alpha]));
            let mut x = width;
            while x >= PIXELS {
                x -= PIXELS;
                // The window ends at byte `3 * x + 28`, inside the row's
                // `4 * (x + 8)` expanded bytes.
                let Some(source) = row[x * 3..].first_chunk::<SOURCE_BYTES>() else {
                    break;
                };
                let (Some(low), Some(high)) = (source.first_chunk::<16>(), source.last_chunk::<16>())
                else {
                    break;
                };
                let pixels = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(x86_memory::load_u8x16(low)),
                    x86_memory::load_u8x16(high),
                );
                let rgba = _mm256_or_si256(_mm256_shuffle_epi8(pixels, spread), alpha_lanes);
                let Some(out) = row[x * 4..].first_chunk_mut::<{ PIXELS * 4 }>() else {
                    break;
                };
                x86_memory::store_u8x32(out, rgba);
            }
            expand_leading_pixels(row, x, alpha);
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) mod neon {
    use core::arch::aarch64::vdupq_n_u8;

    use super::expand_leading_pixels;
    use crate::simd::neon_memory;

    /// Pixels per step.
    const PIXELS: usize = 16;

    fearless_simd::kernel! {
        /// [`super::expand_rgb_row_in_place`], sixteen pixels at a time.
        pub(in crate::backend) fn expand_rgb_row_in_place(
            neon: Neon,
            row: &mut [u8],
            width: usize,
            alpha: u8,
        ) {
            expand_rgb_row_in_place_neon(row, width, alpha);
        }
    }

    #[target_feature(enable = "neon")]
    fn expand_rgb_row_in_place_neon(row: &mut [u8], width: usize, alpha: u8) {
        let row = &mut row[..width * 4];
        let alpha_lanes = vdupq_n_u8(alpha);
        let mut x = width;
        while x >= PIXELS {
            x -= PIXELS;
            let Some(source) = row[x * 3..].first_chunk::<{ PIXELS * 3 }>() else {
                break;
            };
            let (red, green, blue) = neon_memory::load_rgb8x16(source);
            let Some(out) = row[x * 4..].first_chunk_mut::<{ PIXELS * 4 }>() else {
                break;
            };
            neon_memory::store_rgba8x16(out, red, green, blue, alpha_lanes);
        }
        expand_leading_pixels(row, x, alpha);
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::expand_rgb_row_in_place;
    use crate::backend::Backend;

    const GUARD: u8 = 0xA5;

    /// Pseudo-random bytes; each call continues the sequence.
    struct Samples(u32);

    impl Samples {
        fn take(&mut self, len: usize) -> Vec<u8> {
            (0..len)
                .map(|_| {
                    self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    self.0.to_be_bytes()[0]
                })
                .collect()
        }
    }

    /// A row of `width` RGB pixels in RGBA-sized storage followed by guard
    /// bytes, and the RGBA row its expansion must produce.
    fn row_and_expected(samples: &mut Samples, width: usize, alpha: u8) -> (Vec<u8>, Vec<u8>) {
        let mut row = samples.take(width * 3);
        let expected = row
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[red, green, blue]| [red, green, blue, alpha])
            .chain([GUARD; 9])
            .collect();
        // The bytes the expansion grows into start out arbitrary.
        row.extend(samples.take(width));
        row.extend([GUARD; 9]);
        (row, expected)
    }

    #[test]
    fn scalar_expansion_matches_a_fresh_rgba_row_and_stays_in_bounds() {
        let mut samples = Samples(3);
        for width in 0..=70 {
            let (mut row, expected) = row_and_expected(&mut samples, width, 0x7f);
            expand_rgb_row_in_place(&mut row, width, 0x7f);
            assert_eq!(row, expected, "width {width}");
        }
    }

    #[test]
    fn every_backend_expands_like_the_scalar_reference() {
        let mut samples = Samples(11);
        for backend in [Backend::Scalar, Backend::detect()] {
            for width in (0..=70).chain([255, 256, 257, 1023]) {
                for alpha in [0, 1, 0x80, 0xff] {
                    let (mut row, expected) = row_and_expected(&mut samples, width, alpha);
                    backend.expand_rgb_row_to_rgba(&mut row, width, alpha);
                    assert_eq!(row, expected, "{backend:?} width {width} alpha {alpha}");
                }
            }
        }
    }

    #[test]
    fn rgba_fills_match_the_scalar_fills_on_every_backend() {
        let mut samples = Samples(0x2545_f491);
        let backend = Backend::detect();
        for width in (0..=70).chain([255, 256, 257]) {
            let first = samples.take(width);
            let second = samples.take(width);
            let third = samples.take(width);
            // Destinations longer than the rows, and rows of unequal length,
            // stop at the shortest whole pixel.
            let shorter = &second[..width.saturating_sub(1)];
            for (middle, alpha) in [(&second[..], 0xff), (shorter, 7)] {
                let blank = alloc::vec![GUARD; width * 4 + 6];

                let (mut expected, mut actual) = (blank.clone(), blank.clone());
                Backend::Scalar.fill_rgba_row_from_ycbcr(
                    &first,
                    middle,
                    &third,
                    &mut expected,
                    alpha,
                );
                backend.fill_rgba_row_from_ycbcr(&first, middle, &third, &mut actual, alpha);
                assert_eq!(actual, expected, "YCbCr width {width} alpha {alpha}");

                let (mut expected, mut actual) = (blank.clone(), blank.clone());
                Backend::Scalar.fill_rgba_row_from_rgb(
                    &first,
                    middle,
                    &third,
                    &mut expected,
                    alpha,
                );
                backend.fill_rgba_row_from_rgb(&first, middle, &third, &mut actual, alpha);
                assert_eq!(actual, expected, "RGB width {width} alpha {alpha}");

                let (mut expected, mut actual) = (blank.clone(), blank);
                Backend::Scalar.fill_rgba_row_from_gray(middle, &mut expected, alpha);
                backend.fill_rgba_row_from_gray(middle, &mut actual, alpha);
                assert_eq!(actual, expected, "gray width {width} alpha {alpha}");
            }
        }
    }
}
