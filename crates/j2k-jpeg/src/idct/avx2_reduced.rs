// SPDX-License-Identifier: MIT OR Apache-2.0

//! `x86_64` AVX2 reduced-size ISLOW IDCTs. Bit-exact with
//! [`super::downscale::idct_islow_4x4`] and
//! [`super::downscale::idct_islow_2x2`] on every input, including crafted
//! out-of-range coefficient blocks.
//!
//! Both transforms are two passes of exact integer linear forms. `vpmaddwd`
//! multiplies interleaved pairs of 16-bit inputs by 16-bit gains and adds the
//! two products in 32 bits, so every product is exact, and the sums that
//! follow wrap in 32 bits exactly where the scalar's wrapping `i32` sums do.
//!
//! The first pass therefore matches the scalar for any block. The second pass
//! reads its inputs as 16-bit lanes, which is exact only when every
//! first-pass output fits in `i16`; that is checked after the first pass, and
//! a block that fails the check takes the scalar transform instead.
//!
//! The scalar's zero-AC shortcuts need no counterpart. A first-pass column
//! with zero AC inputs descales `p0 * 2^k` to `p0 * 4` whichever way it is
//! computed, and a second-pass row whose inputs fit in `i16` descales
//! `p0 * 2^k` to `(p0 + 16) >> 5`, the shortcut's value, without overflow.

use core::arch::x86_64::{
    __m256i, _mm256_add_epi16, _mm256_add_epi32, _mm256_blend_epi32, _mm256_castsi256_si128,
    _mm256_cvtepi16_epi32, _mm256_extracti128_si256, _mm256_madd_epi16, _mm256_or_si256,
    _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute2x128_si256, _mm256_set1_epi16,
    _mm256_set1_epi32, _mm256_set_m128i, _mm256_setr_epi32, _mm256_setr_epi8, _mm256_shuffle_epi32,
    _mm256_shuffle_epi8, _mm256_slli_epi32, _mm256_srai_epi32, _mm256_sub_epi32,
    _mm256_testz_si256, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16, _mm_add_epi16, _mm_add_epi32,
    _mm_cvtsi128_si32, _mm_cvtsi128_si64, _mm_packs_epi32, _mm_packus_epi16, _mm_set1_epi16,
    _mm_set1_epi32, _mm_setr_epi32, _mm_shuffle_epi32, _mm_sign_epi32, _mm_srai_epi32,
    _mm_unpackhi_epi16, _mm_unpacklo_epi16,
};
use j2k_codec_math::jpeg::idct::{
    self, FIX_0_211164243, FIX_0_509795579, FIX_0_601344887, FIX_0_720959822, FIX_0_765366865,
    FIX_0_850430095, FIX_0_899976223, FIX_1_061594337, FIX_1_272758580, FIX_1_451774981,
    FIX_1_847759065, FIX_2_172734803, FIX_2_562915447, FIX_3_624509785, PASS1_SHIFT, PASS2_SHIFT,
};

use super::CONST_BITS;
use crate::simd::x86::{exact_avx2_kernel, madd_pair};
use crate::simd::x86_memory;

/// Descale shifts of the 4-point and 2-point passes (`jidctred.c`).
const PASS1_SHIFT_4: i32 = PASS1_SHIFT + 1;
const PASS2_SHIFT_4: i32 = PASS2_SHIFT + 1;
const PASS1_SHIFT_2: i32 = PASS1_SHIFT + 2;
const PASS2_SHIFT_2: i32 = PASS2_SHIFT + 2;

// Gain pairs of the 4-point transform ([`idct::islow_1d_4`]). Index 0 applies
// to the `(p0, p2)` or `(p1, p3)` input pair and index 1 to `(p4, p6)` or
// `(p5, p7)`; `p4` is unused.
/// Even term `tmp10` of outputs 0 and 3.
const EVEN4_OUTER: [i32; 2] = [
    madd_pair(1 << (CONST_BITS + 1), FIX_1_847759065),
    madd_pair(0, -FIX_0_765366865),
];
/// Even term `tmp12` of outputs 1 and 2.
const EVEN4_INNER: [i32; 2] = [
    madd_pair(1 << (CONST_BITS + 1), -FIX_1_847759065),
    madd_pair(0, FIX_0_765366865),
];
/// Odd term of outputs 0 (added) and 3 (subtracted).
const ODD4_OUTER: [i32; 2] = [
    madd_pair(FIX_2_562915447, FIX_0_899976223),
    madd_pair(-FIX_0_601344887, -FIX_0_509795579),
];
/// Odd term of outputs 1 (added) and 2 (subtracted).
const ODD4_INNER: [i32; 2] = [
    madd_pair(FIX_1_061594337, -FIX_2_172734803),
    madd_pair(FIX_1_451774981, -FIX_0_211164243),
];

/// Gain pairs of the odd term of the 2-point transform
/// ([`idct::islow_1d_2`]) for the `(p1, p3)` and `(p5, p7)` input pairs. Its
/// even term is `p0 << (CONST_BITS + 2)`.
const ODD2: [i32; 2] = [
    madd_pair(FIX_3_624509785, -FIX_1_272758580),
    madd_pair(FIX_0_850430095, -FIX_0_720959822),
];
/// `(p0, p0)` gains whose products add up to `p0 << (CONST_BITS + 2)`.
const EVEN2: i32 = madd_pair(1 << (CONST_BITS + 1), 1 << (CONST_BITS + 1));

/// The gain a pair table applies to input `k`.
const fn pair_gain(pairs: [i32; 2], k: usize) -> i32 {
    let packed = pairs[k / 4];
    #[expect(
        clippy::cast_possible_truncation,
        reason = "unpacks one 16-bit gain of a packed pair"
    )]
    let gain = if (k % 4) / 2 == 0 {
        packed as i16
    } else {
        (packed >> 16) as i16
    };
    gain as i32
}

/// Whether the gain tables reproduce the shared 1-D transforms on the unit
/// input at index `k`.
const fn gains_match_unit_input(k: usize) -> bool {
    let mut p = [0i32; 8];
    p[k] = 1;
    let four = idct::islow_1d_4(p);
    let two = idct::islow_1d_2(p);
    if k.is_multiple_of(2) {
        let even2 = if k == 0 {
            pair_gain([EVEN2; 2], 0) + pair_gain([EVEN2; 2], 2)
        } else {
            0
        };
        four[0] == pair_gain(EVEN4_OUTER, k)
            && four[3] == four[0]
            && four[1] == pair_gain(EVEN4_INNER, k)
            && four[2] == four[1]
            && two[0] == even2
            && two[1] == even2
    } else {
        four[0] == pair_gain(ODD4_OUTER, k)
            && four[3] == -four[0]
            && four[1] == pair_gain(ODD4_INNER, k)
            && four[2] == -four[1]
            && two[0] == pair_gain(ODD2, k)
            && two[1] == -two[0]
    }
}

// The gain tables reproduce the shared 1-D transforms on every unit input.
const _: () = {
    let mut k = 0;
    while k < 8 {
        assert!(gains_match_unit_input(k));
        k += 1;
    }
};

exact_avx2_kernel! {
    /// Reduced 4x4 inverse DCT of one block. Output is level-shifted (+128)
    /// and saturated to `[0, 255]`, matching the scalar path byte for byte on
    /// every input.
    pub(crate) fn idct_islow_4x4(avx2: ExactAvx2, input: &[i16; 64], output: &mut [u8; 16]) {
        if !idct_4x4_i16(input, output) {
            idct_4x4_scalar(input, output);
        }
    }
}

exact_avx2_kernel! {
    /// Reduced 2x2 inverse DCT of one block. Output is level-shifted (+128)
    /// and saturated to `[0, 255]`, matching the scalar path byte for byte on
    /// every input.
    pub(crate) fn idct_islow_2x2(avx2: ExactAvx2, input: &[i16; 64], output: &mut [u8; 4]) {
        if !idct_2x2_i16(input, output) {
            idct_2x2_scalar(input, output);
        }
    }
}

#[cold]
#[inline(never)]
fn idct_4x4_scalar(input: &[i16; 64], output: &mut [u8; 16]) {
    idct::islow_block_4x4(input, output);
}

#[cold]
#[inline(never)]
fn idct_2x2_scalar(input: &[i16; 64], output: &mut [u8; 4]) {
    idct::islow_block_2x2(input, output);
}

/// `vpmaddwd` gain pairs: the low 128-bit lane applies `low`, the high lane
/// `high`.
#[inline]
#[target_feature(enable = "avx2")]
fn lane_gains(low: i32, high: i32) -> __m256i {
    _mm256_setr_epi32(low, low, low, low, high, high, high, high)
}

/// `vpmaddwd` gain pairs: even 32-bit lanes apply `even`, odd lanes `odd`.
#[inline]
#[target_feature(enable = "avx2")]
fn alternating_gains(even: i32, odd: i32) -> __m256i {
    _mm256_setr_epi32(even, odd, even, odd, even, odd, even, odd)
}

/// Whether every 32-bit lane of every register holds a value in the `i16`
/// range.
#[inline]
#[target_feature(enable = "avx2")]
fn fit_i16<const COUNT: usize>(values: [__m256i; COUNT]) -> bool {
    // A value fits exactly when adding 2^15 leaves the high 16 bits clear.
    let bias = _mm256_set1_epi32(1 << 15);
    let mut biased = _mm256_add_epi32(values[0], bias);
    let mut index = 1;
    while index < COUNT {
        biased = _mm256_or_si256(biased, _mm256_add_epi32(values[index], bias));
        index += 1;
    }
    _mm256_testz_si256(biased, _mm256_set1_epi32(!0xffff)) == 1
}

/// Reduced 4x4 IDCT in 16-bit lanes. Returns `false`, leaving `output`
/// untouched, when a first-pass output does not fit in `i16`.
///
/// Pass 1: lanes are columns. Unpacking row pairs `(0, 1)` with `(2, 3)` and
/// `(4, 5)` with `(6, 7)` puts the `(p0, p2)` and `(p4, p6)` input pairs in
/// the low 128-bit lane and `(p1, p3)` and `(p5, p7)` in the high lane, so
/// lane-specific gains give a column's even term in one lane and its odd
/// term in the other. Pass 2 packs each row's eight values the same way into
/// two neighbouring 32-bit lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn idct_4x4_i16(input: &[i16; 64], output: &mut [u8; 16]) -> bool {
    let (row_pairs, _) = input.as_chunks::<16>();
    let rows01 = x86_memory::load_i16x16(&row_pairs[0]);
    let rows23 = x86_memory::load_i16x16(&row_pairs[1]);
    let rows45 = x86_memory::load_i16x16(&row_pairs[2]);
    let rows67 = x86_memory::load_i16x16(&row_pairs[3]);

    // `[even term | odd term]` of columns 0..3 (`lo`) and 4..7 (`hi`), for
    // outputs 0 and 3 (`outer`) and outputs 1 and 2 (`inner`).
    let outer_gains = [
        lane_gains(EVEN4_OUTER[0], ODD4_OUTER[0]),
        lane_gains(EVEN4_OUTER[1], ODD4_OUTER[1]),
    ];
    let inner_gains = [
        lane_gains(EVEN4_INNER[0], ODD4_INNER[0]),
        lane_gains(EVEN4_INNER[1], ODD4_INNER[1]),
    ];
    let lo = [
        _mm256_unpacklo_epi16(rows01, rows23),
        _mm256_unpacklo_epi16(rows45, rows67),
    ];
    let hi = [
        _mm256_unpackhi_epi16(rows01, rows23),
        _mm256_unpackhi_epi16(rows45, rows67),
    ];
    let outer_lo = pair_terms(lo, outer_gains);
    let outer_hi = pair_terms(hi, outer_gains);
    let inner_lo = pair_terms(lo, inner_gains);
    let inner_hi = pair_terms(hi, inner_gains);

    let rounding = _mm256_set1_epi32(1 << (PASS1_SHIFT_4 - 1));
    let even_outer = _mm256_add_epi32(
        _mm256_permute2x128_si256::<0x20>(outer_lo, outer_hi),
        rounding,
    );
    let odd_outer = _mm256_permute2x128_si256::<0x31>(outer_lo, outer_hi);
    let even_inner = _mm256_add_epi32(
        _mm256_permute2x128_si256::<0x20>(inner_lo, inner_hi),
        rounding,
    );
    let odd_inner = _mm256_permute2x128_si256::<0x31>(inner_lo, inner_hi);
    // First-pass rows 0..3, each holding columns 0..7.
    let rows = [
        _mm256_add_epi32(even_outer, odd_outer),
        _mm256_add_epi32(even_inner, odd_inner),
        _mm256_sub_epi32(even_inner, odd_inner),
        _mm256_sub_epi32(even_outer, odd_outer),
    ]
    .map(|row| _mm256_srai_epi32::<PASS1_SHIFT_4>(row));
    if !fit_i16(rows) {
        return false;
    }

    // 16-bit lanes `[row a columns 0..3, row b columns 0..3 | row a columns
    // 4..7, row b columns 4..7]`, then each row's columns as `(q0, q2)`,
    // `(q1, q3)` or `(q4, q6)`, `(q5, q7)` pairs.
    let pair_columns = x86_memory::broadcast_u8x16(&PAIR_COLUMNS);
    let rows01 = _mm256_shuffle_epi8(_mm256_packs_epi32(rows[0], rows[1]), pair_columns);
    let rows23 = _mm256_shuffle_epi8(_mm256_packs_epi32(rows[2], rows[3]), pair_columns);
    // 32-bit lanes are rows `[0, 0, 1, 1 | 2, 2, 3, 3]`.
    let pairs = [
        _mm256_permute2x128_si256::<0x20>(rows01, rows23),
        _mm256_permute2x128_si256::<0x31>(rows01, rows23),
    ];
    let outer = pair_terms(
        pairs,
        [
            alternating_gains(EVEN4_OUTER[0], ODD4_OUTER[0]),
            alternating_gains(EVEN4_OUTER[1], ODD4_OUTER[1]),
        ],
    );
    let inner = pair_terms(
        pairs,
        [
            alternating_gains(EVEN4_INNER[0], ODD4_INNER[0]),
            alternating_gains(EVEN4_INNER[1], ODD4_INNER[1]),
        ],
    );
    let rounding = _mm256_set1_epi32(1 << (PASS2_SHIFT_4 - 1));
    // Each row's `(output 0, output 3)` and `(output 1, output 2)`.
    let outputs03 =
        _mm256_srai_epi32::<PASS2_SHIFT_4>(_mm256_add_epi32(sum_and_difference(outer), rounding));
    let outputs12 =
        _mm256_srai_epi32::<PASS2_SHIFT_4>(_mm256_add_epi32(sum_and_difference(inner), rounding));
    let samples = _mm256_add_epi16(
        _mm256_packs_epi32(outputs03, outputs12),
        _mm256_set1_epi16(128),
    );
    // Bytes `[o0, o3, o0', o3', o1, o2, o1', o2']` of rows `(a, a')` in each
    // lane, reordered to the two rows' samples.
    let bytes = _mm256_shuffle_epi8(
        _mm256_packus_epi16(samples, samples),
        x86_memory::broadcast_u8x16(&ROWS_FROM_OUTPUT_PAIRS),
    );
    let (halves, _) = output.as_chunks_mut::<8>();
    halves[0] = _mm_cvtsi128_si64(_mm256_castsi256_si128(bytes)).to_le_bytes();
    halves[1] = _mm_cvtsi128_si64(_mm256_extracti128_si256::<1>(bytes)).to_le_bytes();
    true
}

/// `pshufb` mask turning 16-bit lanes `[a0, a1, a2, a3, b0, b1, b2, b3]` into
/// the pairs `(a0, a2)`, `(a1, a3)`, `(b0, b2)`, `(b1, b3)`.
const PAIR_COLUMNS: [u8; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// `pshufb` mask turning bytes `[o0, o3, o0', o3', o1, o2, o1', o2']` into
/// `[o0, o1, o2, o3, o0', o1', o2', o3']`; the high eight bytes repeat it.
const ROWS_FROM_OUTPUT_PAIRS: [u8; 16] = [0, 4, 5, 1, 2, 6, 7, 3, 0, 4, 5, 1, 2, 6, 7, 3];

/// Sum of the products of two input-pair registers with their gain pairs.
#[inline]
#[target_feature(enable = "avx2")]
fn pair_terms(pairs: [__m256i; 2], gains: [__m256i; 2]) -> __m256i {
    _mm256_add_epi32(
        _mm256_madd_epi16(pairs[0], gains[0]),
        _mm256_madd_epi16(pairs[1], gains[1]),
    )
}

/// For each `(even, odd)` pair of neighbouring 32-bit lanes, `(even + odd,
/// even - odd)`.
#[inline]
#[target_feature(enable = "avx2")]
fn sum_and_difference(terms: __m256i) -> __m256i {
    let swapped = _mm256_shuffle_epi32::<0b10_11_00_01>(terms);
    _mm256_blend_epi32::<0b1010_1010>(
        _mm256_add_epi32(terms, swapped),
        _mm256_sub_epi32(swapped, terms),
    )
}

/// Reduced 2x2 IDCT in 16-bit lanes. Returns `false`, leaving `output`
/// untouched, when a first-pass output does not fit in `i16`.
///
/// The 2-point transform reads inputs 0, 1, 3, 5 and 7. Pass 1 computes all
/// eight columns from those rows; pass 2 reads columns 0, 1, 3, 5 and 7 of
/// its two rows.
#[inline]
#[target_feature(enable = "avx2")]
fn idct_2x2_i16(input: &[i16; 64], output: &mut [u8; 4]) -> bool {
    let (rows, _) = input.as_chunks::<8>();
    let p0 = _mm256_cvtepi16_epi32(x86_memory::load_i16x8(&rows[0]));
    let p1 = x86_memory::load_i16x8(&rows[1]);
    let p3 = x86_memory::load_i16x8(&rows[3]);
    let p5 = x86_memory::load_i16x8(&rows[5]);
    let p7 = x86_memory::load_i16x8(&rows[7]);
    // `(p1, p3)` and `(p5, p7)` pairs of columns 0..7.
    let p13 = _mm256_set_m128i(_mm_unpackhi_epi16(p1, p3), _mm_unpacklo_epi16(p1, p3));
    let p57 = _mm256_set_m128i(_mm_unpackhi_epi16(p5, p7), _mm_unpacklo_epi16(p5, p7));
    let odd = pair_terms(
        [p13, p57],
        [_mm256_set1_epi32(ODD2[0]), _mm256_set1_epi32(ODD2[1])],
    );
    let even = _mm256_add_epi32(
        _mm256_slli_epi32::<{ CONST_BITS + 2 }>(p0),
        _mm256_set1_epi32(1 << (PASS1_SHIFT_2 - 1)),
    );
    let top = _mm256_srai_epi32::<PASS1_SHIFT_2>(_mm256_add_epi32(even, odd));
    let bottom = _mm256_srai_epi32::<PASS1_SHIFT_2>(_mm256_sub_epi32(even, odd));
    if !fit_i16([top, bottom]) {
        return false;
    }

    // 16-bit lanes `[top 0..3, bottom 0..3 | top 4..7, bottom 4..7]`, then
    // 32-bit lanes `[(t1, t3), (b1, b3), (t0, t0), (b0, b0) | (t5, t7),
    // (b5, b7), 0, 0]`.
    let pairs = _mm256_shuffle_epi8(
        _mm256_packs_epi32(top, bottom),
        _mm256_setr_epi8(
            2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 0, 1, 8, 9, 8, 9, //
            2, 3, 6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1,
        ),
    );
    let products = _mm256_madd_epi16(
        pairs,
        _mm256_setr_epi32(ODD2[0], ODD2[0], EVEN2, EVEN2, ODD2[1], ODD2[1], 0, 0),
    );
    // `[odd top, odd bottom, even top, even bottom]`.
    let terms = _mm_add_epi32(
        _mm256_castsi256_si128(products),
        _mm256_extracti128_si256::<1>(products),
    );
    let even = _mm_shuffle_epi32::<0b11_11_10_10>(terms);
    let odd = _mm_sign_epi32(
        _mm_shuffle_epi32::<0b01_01_00_00>(terms),
        _mm_setr_epi32(1, -1, 1, -1),
    );
    // `[top left, top right, bottom left, bottom right]`.
    let outputs = _mm_srai_epi32::<PASS2_SHIFT_2>(_mm_add_epi32(
        _mm_add_epi32(even, odd),
        _mm_set1_epi32(1 << (PASS2_SHIFT_2 - 1)),
    ));
    let samples = _mm_add_epi16(_mm_packs_epi32(outputs, outputs), _mm_set1_epi16(128));
    *output = _mm_cvtsi128_si32(_mm_packus_epi16(samples, samples)).to_le_bytes();
    true
}

#[cfg(test)]
mod tests;
