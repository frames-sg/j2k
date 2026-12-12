// SPDX-License-Identifier: MIT OR Apache-2.0

use core::arch::x86_64::{
    __m256i, _mm256_add_epi16, _mm256_add_epi32, _mm256_castsi128_si256, _mm256_cvtepu8_epi16,
    _mm256_inserti128_si256, _mm256_madd_epi16, _mm256_mulhi_epi16, _mm256_mulhrs_epi16,
    _mm256_or_si256, _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute2x128_si256,
    _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_slli_epi16, _mm256_srai_epi16, _mm256_srai_epi32, _mm256_srli_epi16, _mm256_sub_epi16,
    _mm256_unpackhi_epi16, _mm256_unpackhi_epi8, _mm256_unpacklo_epi16, _mm256_unpacklo_epi8,
};

use crate::color::upsample::h2v2_fancy_pair_blocks;
use crate::color::ycbcr::{FIX_0_34414, FIX_0_71414, FIX_1_40200, FIX_1_77200, ROUND};
use crate::simd::x86::{exact_avx2_kernel, madd_pair, ExactAvx2};
use crate::simd::x86_memory;

use super::row_pair::{normalize_cropped_row_pair, normalize_simd_row_pair, normalize_ycbcr_row};
use super::{scalar, Rgb420ChromaRows, Rgb420Crop, Rgb420CroppedRowPair, Rgb420RowPair};

/// Pixels per colour-conversion step: one 256-bit register of bytes.
const LANES: usize = 32;
const RGB_UNROLL: usize = 8;

#[inline]
pub(crate) fn fill_rgb_row_from_gray(gray_row: &[u8], dst: &mut [u8]) {
    let width = gray_row.len().min(dst.len() / 3);
    let gray_row = &gray_row[..width];
    let dst = &mut dst[..width * 3];
    debug_assert_eq!(dst.len(), gray_row.len() * 3);
    let mut offset = 0;
    while offset + RGB_UNROLL <= gray_row.len() {
        let chunk = &gray_row[offset..offset + RGB_UNROLL];
        let dst_chunk = &mut dst[offset * 3..(offset + RGB_UNROLL) * 3];
        for (gray, pixel) in chunk.iter().zip(dst_chunk.as_chunks_mut::<3>().0) {
            pixel[0] = *gray;
            pixel[1] = *gray;
            pixel[2] = *gray;
        }
        offset += RGB_UNROLL;
    }
    if offset < gray_row.len() {
        scalar::fill_rgb_row_from_gray(&gray_row[offset..], &mut dst[offset * 3..]);
    }
}

pub(crate) fn fill_rgb_row_from_rgb(r_row: &[u8], g_row: &[u8], b_row: &[u8], dst: &mut [u8]) {
    let width = r_row
        .len()
        .min(g_row.len())
        .min(b_row.len())
        .min(dst.len() / 3);
    let r_row = &r_row[..width];
    let g_row = &g_row[..width];
    let b_row = &b_row[..width];
    let dst = &mut dst[..width * 3];
    debug_assert_eq!(r_row.len(), g_row.len());
    debug_assert_eq!(r_row.len(), b_row.len());
    debug_assert_eq!(dst.len(), r_row.len() * 3);
    let mut offset = 0;
    while offset + RGB_UNROLL <= r_row.len() {
        let r_chunk = &r_row[offset..offset + RGB_UNROLL];
        let g_chunk = &g_row[offset..offset + RGB_UNROLL];
        let b_chunk = &b_row[offset..offset + RGB_UNROLL];
        let dst_chunk = &mut dst[offset * 3..(offset + RGB_UNROLL) * 3];
        for (((&r, &g), &b), pixel) in r_chunk
            .iter()
            .zip(g_chunk.iter())
            .zip(b_chunk.iter())
            .zip(dst_chunk.as_chunks_mut::<3>().0)
        {
            pixel[0] = r;
            pixel[1] = g;
            pixel[2] = b;
        }
        offset += RGB_UNROLL;
    }
    if offset < r_row.len() {
        scalar::fill_rgb_row_from_rgb(
            &r_row[offset..],
            &g_row[offset..],
            &b_row[offset..],
            &mut dst[offset * 3..],
        );
    }
}

pub(crate) fn fill_rgb_row_from_ycbcr(
    avx2: ExactAvx2,
    y_row: &[u8],
    cb_row: &[u8],
    cr_row: &[u8],
    dst: &mut [u8],
) {
    let (y_row, cb_row, cr_row, dst) = normalize_ycbcr_row(y_row, cb_row, cr_row, dst);
    debug_assert_eq!(y_row.len(), cb_row.len());
    debug_assert_eq!(y_row.len(), cr_row.len());
    debug_assert_eq!(dst.len(), y_row.len() * 3);
    fill_rgb_row_from_ycbcr_kernel(avx2, y_row, cb_row, cr_row, dst);
}

exact_avx2_kernel! {
    fn fill_rgb_row_from_ycbcr_kernel(
        avx2: ExactAvx2,
        y_row: &[u8],
        cb_row: &[u8],
        cr_row: &[u8],
        dst: &mut [u8],
    ) {
        let width = y_row.len();
        let mut sources = x86_memory::U8x32TripleCursor::new(avx2, y_row, cb_row, cr_row);
        while let Some((offset, (y, cb, cr))) = sources.next() {
            let Some((chunk, _)) = dst[offset * 3..].split_first_chunk_mut::<{ LANES * 3 }>()
            else {
                break;
            };
            store_rgb_chunk(chunk, ycbcr_chunk_to_rgb(y, cb, cr));
        }

        // Convert the last partial chunk through zero-padded copies.
        let offset = sources.offset();
        if offset < width {
            let tail = width - offset;
            let mut padded = [[0u8; LANES]; 3];
            for (buffer, row) in padded.iter_mut().zip([y_row, cb_row, cr_row]) {
                buffer[..tail].copy_from_slice(&row[offset..width]);
            }
            let mut pixels = [0u8; LANES * 3];
            let mut tail_source =
                x86_memory::U8x32TripleCursor::new(avx2, &padded[0], &padded[1], &padded[2]);
            if let Some((_, (y, cb, cr))) = tail_source.next() {
                store_rgb_chunk(&mut pixels, ycbcr_chunk_to_rgb(y, cb, cr));
            }
            dst[offset * 3..width * 3].copy_from_slice(&pixels[..tail * 3]);
        }
    }
}

pub(crate) fn fill_rgb_row_pair_from_420(avx2: ExactAvx2, request: Rgb420RowPair<'_>) {
    let Some(request) = normalize_simd_row_pair(request) else {
        return;
    };
    if request.chroma.min_width() < 2 {
        // One chroma sample per row has its own edge rule; such rows are at
        // most two pixels wide.
        scalar::fill_rgb_row_pair_from_420(request);
        return;
    }
    fill_rgb_row_pair_from_420_kernel(avx2, request, 0);
}

exact_avx2_kernel! {
    /// Fancy 4:2:0 upsampling fused with the colour conversion: each chunk
    /// of 32 pixels upsamples its chroma in registers and converts it
    /// straight away, for both rows of the pair. Needs chroma rows of at
    /// least two samples.
    ///
    /// The luma rows and outputs start at luma column `origin`, which must
    /// be even; the chroma rows are whole, so pixel `x` of the luma rows
    /// reads chroma around sample `(origin + x) / 2`.
    fn fill_rgb_row_pair_from_420_kernel(
        avx2: ExactAvx2,
        request: Rgb420RowPair<'_>,
        origin: usize,
    ) {
        let Rgb420RowPair {
            y_top,
            y_bottom,
            chroma,
            dst_top,
            dst_bottom,
        } = request;
        debug_assert!(origin.is_multiple_of(2));
        let mut bottom = y_bottom.zip(dst_bottom);
        let chroma_width = chroma.min_width();
        let width = y_top.len();
        let first_sample = origin / 2;
        let mut x = 0;
        while x < width {
            let start = first_sample + x / 2;
            let (cb, cr) = if start >= 1 && start + CHROMA_WINDOW - 1 <= chroma_width {
                (
                    upsample_420_chunk(ChromaWindows::direct(
                        [chroma.prev_cb, chroma.curr_cb, chroma.next_cb],
                        start,
                    )),
                    upsample_420_chunk(ChromaWindows::direct(
                        [chroma.prev_cr, chroma.curr_cr, chroma.next_cr],
                        start,
                    )),
                )
            } else {
                let cb = ChromaWindows::padded(
                    [chroma.prev_cb, chroma.curr_cb, chroma.next_cb],
                    chroma_width,
                    start,
                );
                let cr = ChromaWindows::padded(
                    [chroma.prev_cr, chroma.curr_cr, chroma.next_cr],
                    chroma_width,
                    start,
                );
                (
                    upsample_420_chunk(cb.windows()),
                    upsample_420_chunk(cr.windows()),
                )
            };
            store_420_row_chunk(y_top, dst_top, x, cb.top, cr.top);
            if let Some((y_bottom, dst_bottom)) = bottom.as_mut() {
                store_420_row_chunk(y_bottom, dst_bottom, x, cb.bottom, cr.bottom);
            }
            x += LANES;
        }
    }
}

/// Chroma samples a 32-pixel chunk reads: its 16 samples and one on either
/// side.
const CHROMA_WINDOW: usize = LANES / 2 + 2;

/// The three 16-sample windows (`start - 1`, `start`, `start + 1`) of the
/// previous, current and next chroma rows of one component.
#[derive(Clone, Copy)]
struct ChromaWindowRefs<'a> {
    rows: [[&'a [u8; 16]; 3]; 3],
}

impl<'a> ChromaWindowRefs<'a> {
    fn of(rows: [&'a [u8]; 3], first: usize) -> Option<Self> {
        let window = |row: &'a [u8], offset: usize| {
            row.get(first + offset..)
                .and_then(<[u8]>::first_chunk::<16>)
        };
        let windows = |row| Some([window(row, 0)?, window(row, 1)?, window(row, 2)?]);
        Some(Self {
            rows: [windows(rows[0])?, windows(rows[1])?, windows(rows[2])?],
        })
    }
}

/// Edge-replicated copies of the chroma a chunk at the left or right end of
/// a row reads.
struct ChromaWindows {
    rows: [[u8; CHROMA_WINDOW]; 3],
}

impl ChromaWindows {
    /// Windows read in place: samples `start - 1 .. start + 17` must exist.
    fn direct(rows: [&[u8]; 3], start: usize) -> ChromaWindowRefs<'_> {
        ChromaWindowRefs::of(rows, start - 1).expect("interior chroma windows are in bounds")
    }

    /// Sample `i` of the copy is chroma sample `start - 1 + i`, clamped to
    /// the row. Replicating the end samples reproduces the edge rules of
    /// fancy upsampling: the first output pixel is `(4 * cs(0) + 8) >> 4`
    /// and the last of a full-width row `(4 * cs(n - 1) + 7) >> 4`. Samples
    /// further out only reach pixels past the row, which are discarded.
    fn padded(rows: [&[u8]; 3], chroma_width: usize, start: usize) -> Self {
        // Copies before sample 0 (only at `start == 0`) repeat it, the
        // samples in the row follow, and copies past its end repeat the last.
        let lead = usize::from(start == 0);
        let first = (start + lead - 1).min(chroma_width);
        let end = (start + CHROMA_WINDOW - 1).min(chroma_width);
        let mut copies = [[0; CHROMA_WINDOW]; 3];
        for (copy, row) in copies.iter_mut().zip(rows) {
            let row = &row[..chroma_width];
            let inside = &row[first..end];
            let (head, rest) = copy.split_at_mut(lead);
            let (middle, tail) = rest.split_at_mut(inside.len());
            head.fill(row[0]);
            middle.copy_from_slice(inside);
            tail.fill(row[chroma_width - 1]);
        }
        Self { rows: copies }
    }

    fn windows(&self) -> ChromaWindowRefs<'_> {
        ChromaWindowRefs::of([&self.rows[0][..], &self.rows[1][..], &self.rows[2][..]], 0)
            .expect("padded chroma windows hold three 16-sample windows")
    }
}

/// One component's upsampled chroma for a 32-pixel chunk of both rows, as
/// `[even, odd]` pixels in i16 lanes, centred (minus 128): lane `i` of
/// `even` is pixel `2i`.
struct Upsampled420 {
    top: [__m256i; 2],
    bottom: [__m256i; 2],
}

/// Fancy 4:2:0 upsampling of one component for a 32-pixel chunk, exactly
/// as [`crate::color::upsample::emit_h2v2_row_with`]: with column sums
/// `cs(j) = 3 * curr[j] + near[j]`, pixel `2j` is
/// `(3 * cs(j) + cs(j - 1) + 8) >> 4` and pixel `2j + 1` is
/// `(3 * cs(j) + cs(j + 1) + 7) >> 4`. The top row's near row is the
/// previous chroma row and the bottom row's the next. Subtracting
/// `128 << 4` before the arithmetic shift centres each result exactly.
#[inline]
#[target_feature(enable = "avx2")]
fn upsample_420_chunk(windows: ChromaWindowRefs<'_>) -> Upsampled420 {
    let [prev, curr, next] = windows.rows;
    let widen = |window: &[u8; 16]| _mm256_cvtepu8_epi16(x86_memory::load_u8x16(window));
    let curr3 = curr.map(|window| triple(widen(window)));
    let upsample_row = |near: [&[u8; 16]; 3]| {
        let [left, centre, right] = [0, 1, 2].map(|k| _mm256_add_epi16(curr3[k], widen(near[k])));
        // The sums lie in 0..=4080 and the biased ones in -2041..=2040, so
        // the i16 lanes cannot wrap.
        let centre3 = triple(centre);
        [
            _mm256_srai_epi16::<4>(_mm256_add_epi16(
                _mm256_add_epi16(centre3, left),
                _mm256_set1_epi16(8 - (128 << 4)),
            )),
            _mm256_srai_epi16::<4>(_mm256_add_epi16(
                _mm256_add_epi16(centre3, right),
                _mm256_set1_epi16(7 - (128 << 4)),
            )),
        ]
    };
    Upsampled420 {
        top: upsample_row(prev),
        bottom: upsample_row(next),
    }
}

/// Convert pixels `x .. x + 32` of one row (fewer at the row's end) from
/// luma and centred upsampled chroma (`[even, odd]` pixels), and store them
/// as RGB.
#[inline]
#[target_feature(enable = "avx2")]
fn store_420_row_chunk(
    y_row: &[u8],
    dst: &mut [u8],
    x: usize,
    [cb_even, cb_odd]: [__m256i; 2],
    [cr_even, cr_odd]: [__m256i; 2],
) {
    // `unpacklo/hi_epi16` of the even and odd pixels give pixels
    // `[0..8 | 16..24]` and `[8..16 | 24..32]`, the halves
    // `unpacklo/hi_epi8` give of a luma vector.
    let convert = |y: __m256i| {
        let zero = _mm256_setzero_si256();
        rgb_from_centred_halves(
            [_mm256_unpacklo_epi8(y, zero), _mm256_unpackhi_epi8(y, zero)],
            [
                _mm256_unpacklo_epi16(cb_even, cb_odd),
                _mm256_unpackhi_epi16(cb_even, cb_odd),
            ],
            [
                _mm256_unpacklo_epi16(cr_even, cr_odd),
                _mm256_unpackhi_epi16(cr_even, cr_odd),
            ],
        )
    };
    let full = y_row.get(x..).and_then(<[u8]>::first_chunk::<LANES>).zip(
        dst.get_mut(x * 3..)
            .and_then(<[u8]>::first_chunk_mut::<{ LANES * 3 }>),
    );
    if let Some((y, out)) = full {
        store_rgb_chunk(out, convert(load_u8x32(y)));
        return;
    }
    // The last partial chunk, through zero-padded copies.
    let tail = y_row.len() - x;
    let mut y = [0; LANES];
    y[..tail].copy_from_slice(&y_row[x..]);
    let mut pixels = [0; LANES * 3];
    store_rgb_chunk(&mut pixels, convert(load_u8x32(&y)));
    dst[x * 3..(x + tail) * 3].copy_from_slice(&pixels[..tail * 3]);
}

/// 32 bytes as two 16-byte loads.
#[inline]
#[target_feature(enable = "avx2")]
fn load_u8x32(bytes: &[u8; LANES]) -> __m256i {
    let (halves, _) = bytes.as_chunks::<16>();
    _mm256_inserti128_si256::<1>(
        _mm256_castsi128_si256(x86_memory::load_u8x16(&halves[0])),
        x86_memory::load_u8x16(&halves[1]),
    )
}

/// Columns `crop.start .. crop.start + crop.width` of a 4:2:0 row pair,
/// through the fused kernel of [`fill_rgb_row_pair_from_420`]. The chroma
/// rows stay whole, so pixels next to the crop's ends read their real
/// neighbours and only the row's own ends replicate edge samples.
pub(crate) fn fill_rgb_row_pair_from_420_cropped(
    avx2: ExactAvx2,
    request: Rgb420CroppedRowPair<'_>,
) {
    let Some(normalized) = normalize_cropped_row_pair(request) else {
        return;
    };
    let start = normalized.crop.start;
    let width = normalized.width;
    let crop_end = normalized.crop_end;
    let chroma_width = normalized.chroma_width;
    let Rgb420RowPair {
        y_top,
        y_bottom,
        chroma,
        dst_top,
        dst_bottom,
    } = normalized.rows;
    let chroma = Rgb420ChromaRows::new(
        &chroma.prev_cb[..chroma_width],
        &chroma.curr_cb[..chroma_width],
        &chroma.next_cb[..chroma_width],
        &chroma.prev_cr[..chroma_width],
        &chroma.curr_cr[..chroma_width],
        &chroma.next_cr[..chroma_width],
    );
    let y_top = &y_top[..crop_end];
    let dst_top = &mut dst_top[..width * 3];
    // Normalization fits the width to both bottom rows when both are given;
    // a bottom row without its partner is not converted.
    let bottom = y_bottom
        .and_then(|row| row.get(..crop_end))
        .zip(dst_bottom.and_then(|row| row.get_mut(..width * 3)));

    // Leading pixels for the scalar path: every pixel when the chroma rows
    // hold one sample (their own edge rule; at most two pixels), else an odd
    // first column, so that the kernel's chunks start on a chroma sample.
    let lead = if chroma_width < 2 { width } else { start % 2 };
    let (dst_top_lead, dst_top) = dst_top.split_at_mut(lead * 3);
    let (bottom_lead, bottom) = match bottom {
        Some((y_bottom, dst_bottom)) => {
            let (dst_lead, dst_rest) = dst_bottom.split_at_mut(lead * 3);
            (Some((y_bottom, dst_lead)), Some((y_bottom, dst_rest)))
        }
        None => (None, None),
    };
    if lead > 0 {
        let (y_bottom, dst_bottom) = bottom_lead.unzip();
        scalar::fill_rgb_row_pair_from_420_cropped(Rgb420CroppedRowPair::new(
            Rgb420RowPair::new(
                &y_top[..start + lead],
                y_bottom.map(|row| &row[..start + lead]),
                chroma,
                dst_top_lead,
                dst_bottom,
            ),
            Rgb420Crop::new(start, lead),
        ));
    }
    if lead < width {
        let origin = start + lead;
        let (y_bottom, dst_bottom) = bottom.unzip();
        fill_rgb_row_pair_from_420_kernel(
            avx2,
            Rgb420RowPair::new(
                &y_top[origin..],
                y_bottom.map(|row| &row[origin..]),
                chroma,
                dst_top,
                dst_bottom,
            ),
            origin,
        );
    }
}

exact_avx2_kernel! {
    /// Fill the leading interior pairs of a fancy 4:2:0 chroma row, sixteen
    /// chroma samples at a time, with the arithmetic documented on
    /// [`h2v2_fancy_pair_blocks`]. Returns how many pairs were filled; the
    /// caller finishes the rest.
    pub(super) fn h2v2_fancy_pairs(
        avx2: ExactAvx2,
        curr: &[u8],
        near: &[u8],
        interior: &mut [u8],
    ) -> usize {
        h2v2_fancy_pair_blocks(curr, near, interior, |c0, c1, n0, n1, out| {
            // Column sums of samples `i` (left) and `i + 1` (right), in u16.
            let left = column_sums(c0, n0);
            let right = column_sums(c1, n1);
            // At most 3 * 1020 + 1020 + 8 = 4088, so the u16 lanes cannot wrap.
            let odd = _mm256_srli_epi16::<4>(_mm256_add_epi16(
                _mm256_add_epi16(triple(left), right),
                _mm256_set1_epi16(7),
            ));
            let even = _mm256_srli_epi16::<4>(_mm256_add_epi16(
                _mm256_add_epi16(triple(right), left),
                _mm256_set1_epi16(8),
            ));
            // Both fit a byte: lane `i` becomes the byte pair `(odd, even)`.
            x86_memory::store_u8x32(out, _mm256_or_si256(odd, _mm256_slli_epi16::<8>(even)));
        })
    }
}

/// `3 * curr + near` for sixteen samples, widened to u16 lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn column_sums(curr: &[u8; 16], near: &[u8; 16]) -> __m256i {
    let curr = _mm256_cvtepu8_epi16(x86_memory::load_u8x16(curr));
    let near = _mm256_cvtepu8_epi16(x86_memory::load_u8x16(near));
    _mm256_add_epi16(triple(curr), near)
}

#[inline]
#[target_feature(enable = "avx2")]
fn triple(values: __m256i) -> __m256i {
    _mm256_add_epi16(_mm256_add_epi16(values, values), values)
}

#[cfg(test)]
pub(super) fn fill_rgb_row_from_ycbcr_for_test(
    y_row: &[u8],
    cb_row: &[u8],
    cr_row: &[u8],
    dst: &mut [u8],
) {
    let avx2 = ExactAvx2::detect().expect("x86 test requested AVX2 on an unsupported host");
    fill_rgb_row_from_ycbcr(avx2, y_row, cb_row, cr_row, dst);
}

#[cfg(test)]
pub(super) fn fill_rgb_row_from_gray_for_test(gray_row: &[u8], dst: &mut [u8]) {
    fill_rgb_row_from_gray(gray_row, dst);
}

#[cfg(test)]
pub(super) fn fill_rgb_row_from_rgb_for_test(
    r_row: &[u8],
    g_row: &[u8],
    b_row: &[u8],
    dst: &mut [u8],
) {
    fill_rgb_row_from_rgb(r_row, g_row, b_row, dst);
}

/// `R`, `G` and `B` bytes of 32 pixels, bit-exact with
/// [`crate::color::ycbcr::ycbcr_to_rgb`]. The 16-bit halves hold pixels
/// `[0..8 | 16..24]` and `[8..16 | 24..32]`; packing restores the order.
#[inline]
#[target_feature(enable = "avx2")]
fn ycbcr_chunk_to_rgb(y: __m256i, cb: __m256i, cr: __m256i) -> [__m256i; 3] {
    let zero = _mm256_setzero_si256();
    let halves = |bytes| {
        [
            _mm256_unpacklo_epi8(bytes, zero),
            _mm256_unpackhi_epi8(bytes, zero),
        ]
    };
    rgb_from_halves(halves(y), halves(cb), halves(cr))
}

/// [`ycbcr_chunk_to_rgb`] of 32 pixels already widened to u16 lanes, each
/// component as its `[0..8 | 16..24]` and `[8..16 | 24..32]` pixel halves.
#[inline]
#[target_feature(enable = "avx2")]
fn rgb_from_halves(y: [__m256i; 2], cb: [__m256i; 2], cr: [__m256i; 2]) -> [__m256i; 3] {
    let center = _mm256_set1_epi16(128);
    let centred = |halves: [__m256i; 2]| halves.map(|half| _mm256_sub_epi16(half, center));
    rgb_from_centred_halves(y, centred(cb), centred(cr))
}

/// [`rgb_from_halves`] with `Cb` and `Cr` already centred (minus 128).
#[inline]
#[target_feature(enable = "avx2")]
fn rgb_from_centred_halves(
    [y_lo, y_hi]: [__m256i; 2],
    [cb_lo, cb_hi]: [__m256i; 2],
    [cr_lo, cr_hi]: [__m256i; 2],
) -> [__m256i; 3] {
    let [r_lo, g_lo, b_lo] = ycbcr16_to_rgb(y_lo, cb_lo, cr_lo);
    let [r_hi, g_hi, b_hi] = ycbcr16_to_rgb(y_hi, cb_hi, cr_hi);
    // Unsigned saturation is the scalar clamp to [0, 255].
    [
        _mm256_packus_epi16(r_lo, r_hi),
        _mm256_packus_epi16(g_lo, g_hi),
        _mm256_packus_epi16(b_lo, b_hi),
    ]
}

/// Fractional `Cr` gain of red: `FIX_1_40200 = 2^16 + 26,345`.
const R_CR_FRACTION: i32 = FIX_1_40200 - (1 << 16);
/// Fractional `Cb` gain of blue: `FIX_1_77200 = 2 * 2^16 - 14,942`.
const B_CB_FRACTION: i32 = FIX_1_77200 - (2 << 16);
/// Half the blue fraction, the `vpmulhrsw` multiplier.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the fractional gain is asserted below to fit in i16"
)]
const B_CB_HALF_FRACTION: i16 = (B_CB_FRACTION / 2) as i16;
/// `vpmaddwd` gains for `(Cb, Cr)`: `FIX_0_34414` and `FIX_0_71414 - 2^16`.
const G_GAIN_PAIR: i32 = madd_pair(FIX_0_34414, FIX_0_71414 - (1 << 16));

const _: () = {
    // The halving trick and `vpmulhrsw` below round by exactly 2^15.
    assert!(ROUND == 1 << 15);
    assert!(-32_768 < R_CR_FRACTION && R_CR_FRACTION < 32_768);
    // The blue fraction also halves exactly.
    assert!(-32_768 < B_CB_FRACTION && B_CB_FRACTION < 32_768 && B_CB_FRACTION % 2 == 0);
};

/// `(2 * x * fraction) >> 16`, plus one, halved: `vpmulhw` floors the
/// product of the doubled value, and `floor((floor(2v) + 1) / 2)` equals
/// `floor(v + 1/2)`, so this is `(x * fraction + 2^15) >> 16` exactly.
#[inline]
#[target_feature(enable = "avx2")]
fn rounded_fraction(doubled: __m256i, fraction: i32) -> __m256i {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the fractional gains are asserted above to fit in i16"
    )]
    let fraction = fraction as i16;
    _mm256_srai_epi16::<1>(_mm256_add_epi16(
        _mm256_mulhi_epi16(doubled, _mm256_set1_epi16(fraction)),
        _mm256_set1_epi16(1),
    ))
}

/// 16 pixels of `ycbcr_to_rgb` in i16 lanes, before the clamp, from centred
/// `Cb` and `Cr`. Each coefficient splits into a whole multiple of 2^16
/// (added exactly) and a fraction, so every result equals the scalar 32-bit
/// formula: `R = Y + Cr + ((26,345 Cr + 2^15) >> 16)`,
/// `B = Y + 2 Cb + ((-14,942 Cb + 2^15) >> 16)` and
/// `G = Y - Cr - ((22,554 Cb - 18,734 Cr + 2^15) >> 16)`. The blue fraction
/// is `vpmulhrsw`'s `(Cb * (-7,471) + 2^14) >> 15`, the same value. All
/// intermediates stay within [-600, 600].
#[inline]
#[target_feature(enable = "avx2")]
fn ycbcr16_to_rgb(y: __m256i, cb: __m256i, cr: __m256i) -> [__m256i; 3] {
    let cb2 = _mm256_add_epi16(cb, cb);
    let cr2 = _mm256_add_epi16(cr, cr);
    let r = _mm256_add_epi16(
        _mm256_add_epi16(y, cr),
        rounded_fraction(cr2, R_CR_FRACTION),
    );
    let b = _mm256_add_epi16(
        _mm256_add_epi16(y, cb2),
        _mm256_mulhrs_epi16(cb, _mm256_set1_epi16(B_CB_HALF_FRACTION)),
    );
    let gains = _mm256_set1_epi32(G_GAIN_PAIR);
    let round = _mm256_set1_epi32(ROUND);
    let g_lo = _mm256_srai_epi32::<16>(_mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpacklo_epi16(cb, cr), gains),
        round,
    ));
    let g_hi = _mm256_srai_epi32::<16>(_mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpackhi_epi16(cb, cr), gains),
        round,
    ));
    let g = _mm256_sub_epi16(_mm256_sub_epi16(y, cr), _mm256_packs_epi32(g_lo, g_hi));
    [r, g, b]
}

/// `vpshufb` mask placing channel `channel` of sixteen pixels into bytes
/// `16 * part .. 16 * part + 16` of their interleaved RGB.
const fn interleave_mask(part: usize, channel: usize) -> [u8; 16] {
    let mut mask = [0x80; 16];
    let mut byte = 0;
    while byte < 16 {
        let index = 16 * part + byte;
        if index % 3 == channel {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "pixel indices within a 16-pixel lane are below 16"
            )]
            let pixel = (index / 3) as u8;
            mask[byte] = pixel;
        }
        byte += 1;
    }
    mask
}

const INTERLEAVE_MASKS: [[[u8; 16]; 3]; 3] = {
    let mut masks = [[[0; 16]; 3]; 3];
    let mut part = 0;
    while part < 3 {
        let mut channel = 0;
        while channel < 3 {
            masks[part][channel] = interleave_mask(part, channel);
            channel += 1;
        }
        part += 1;
    }
    masks
};

/// Interleave 32 pixels of `R`, `G` and `B` bytes into 96 bytes of RGB.
#[inline]
#[target_feature(enable = "avx2")]
fn store_rgb_chunk(dst: &mut [u8; LANES * 3], [r, g, b]: [__m256i; 3]) {
    // Part `k` of each 128-bit lane is bytes 16k..16k+16 of that lane's
    // sixteen pixels.
    let mut parts = [_mm256_setzero_si256(); 3];
    for (part, masks) in parts.iter_mut().zip(&INTERLEAVE_MASKS) {
        *part = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_shuffle_epi8(r, x86_memory::broadcast_u8x16(&masks[0])),
                _mm256_shuffle_epi8(g, x86_memory::broadcast_u8x16(&masks[1])),
            ),
            _mm256_shuffle_epi8(b, x86_memory::broadcast_u8x16(&masks[2])),
        );
    }
    let [first, second, third] = parts;
    let (out, _) = dst.as_chunks_mut::<32>();
    x86_memory::store_u8x32(
        &mut out[0],
        _mm256_permute2x128_si256::<0x20>(first, second),
    );
    x86_memory::store_u8x32(&mut out[1], _mm256_permute2x128_si256::<0x30>(third, first));
    x86_memory::store_u8x32(
        &mut out[2],
        _mm256_permute2x128_si256::<0x31>(second, third),
    );
}
