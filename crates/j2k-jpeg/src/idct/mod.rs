// SPDX-License-Identifier: MIT OR Apache-2.0

//! Inverse discrete cosine transform. The ISLOW maths lives in
//! `j2k_codec_math::jpeg::idct`; the scalar path here calls it and is the
//! parity oracle — every SIMD variant is proptested for bit-exact match
//! against `scalar::idct_islow`.

/// [`j2k_codec_math::jpeg::idct::CONST_BITS`] as `i32`, the type of the SIMD
/// shift-count generics.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "shared IDCT shift constants are small positive compile-time values"
)]
pub(crate) const CONST_BITS: i32 = j2k_codec_math::jpeg::idct::CONST_BITS as i32;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod simd_bounds {
    use j2k_codec_math::jpeg::idct::{
        islow_gain_bounds, ISLOW_GAINS, PASS1_ROUNDING, PASS1_SHIFT, PASS2_ROUNDING, PASS2_SHIFT,
    };

    /// Largest gain magnitude of any input in any 1-D output (11,363), and
    /// the largest L1 norm of one output's gains (61,214).
    const MAX_GAIN: i32 = islow_gain_bounds().0;
    const MAX_GAIN_L1: i32 = islow_gain_bounds().1;

    /// Second-pass rounding with the +128 level shift folded in: adding
    /// `128 << PASS2_SHIFT` before the arithmetic shift adds exactly 128
    /// after it.
    pub(crate) const PASS2_ROUNDING_LEVEL_SHIFTED: i32 = PASS2_ROUNDING + (128 << PASS2_SHIFT);

    /// Largest per-column `sum(|coefficient|)` the 16-bit AVX2 and NEON
    /// kernels accept (5,905).
    ///
    /// Derivation. Every 1-D output of both passes is the exact integer
    /// linear form `sum_k ISLOW_GAINS[j][k] * p[k]`, rounded and shifted:
    ///
    /// 1. Nothing leaves `i32`. Each `i16 * i16` product is exact in `i32`.
    ///    Any output's gains have L1 norm at most `MAX_GAIN_L1` = 61,214, and
    ///    `61,214 * 32,768 + PASS2_ROUNDING_LEVEL_SHIFTED < 2^31`, so no
    ///    first- or second-pass sum, partial or whole, overflows for any `i16`
    ///    inputs (asserted below). The scalar's wrapping `i32` sums are
    ///    therefore the exact integers as well.
    /// 2. The first-pass outputs fit in `i16`, the only narrowing. For column
    ///    `c`, `|sum_k gain[k] * x[k][c]| <= MAX_GAIN * S_c`, where `MAX_GAIN`
    ///    = 11,363 and `S_c = sum_k |x[k][c]|`. The output is
    ///    `floor((sum + 2^10) / 2^11)`; `S_c <= 5,905` gives
    ///    `|sum| <= 67,098,515 <= 32,767 * 2^11 - 2^10`, so it lies in
    ///    `[-32,764, 32,763]`. The bound is tight: `x[1][c] = 5,906` alone
    ///    (gain 11,363 into output row 0) gives 32,769.
    /// 3. The scalar's DC-only row shortcut `(p0 + 16) >> 5` equals the full
    ///    row transform `(p0 * 2^13 + 2^17) >> 18` whenever `p0 * 2^13 + 2^17`
    ///    fits in `i32`, which (2) guarantees; its column shortcuts always
    ///    equal the full transform.
    ///
    /// The second pass needs no further bound: its inputs are `i16` by
    /// construction, and narrowing its results to `u8` with saturation is the
    /// monotone clamp `clamp(v + 128, 0, 255)` the scalar applies. Decoded
    /// photographs stay far below the bound; a block above it is still
    /// exact, it only takes the 32-bit kernel.
    pub(crate) const MAX_COLUMN_ABS_SUM: i32 =
        (32_767 * (1 << PASS1_SHIFT) - PASS1_ROUNDING) / MAX_GAIN;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the column bound is 5,905, asserted below to fit in i16"
    )]
    pub(crate) const MAX_COLUMN_ABS_SUM_I16: i16 = MAX_COLUMN_ABS_SUM as i16;

    const _: () = {
        assert!(MAX_GAIN == 11_363);
        assert!(MAX_GAIN_L1 == 61_214);
        assert!(MAX_COLUMN_ABS_SUM == 5_905);
        // (2): the worst column sum stays inside the i16 output range.
        assert!(MAX_GAIN * MAX_COLUMN_ABS_SUM + PASS1_ROUNDING < 32_767 * (1 << PASS1_SHIFT) + 1);
        // (1): no second-pass sum overflows for any i16 inputs.
        assert!(match MAX_GAIN_L1.checked_mul(1 << 15) {
            Some(sum) => sum.checked_add(PASS2_ROUNDING_LEVEL_SHIFTED).is_some(),
            None => false,
        });
    };

    // The even/odd butterfly the 16-bit kernels rely on: for j < 4, output j
    // is `even[j] + odd[j]` and output 7 - j is `even[j] - odd[j]`, where
    // even[0..4] are tmp10 = tmp0 + tmp3, tmp11 = tmp1 + tmp2,
    // tmp12 = tmp1 - tmp2 and tmp13 = tmp0 - tmp3. Checked against the shared
    // table: outputs j and 7 - j share even gains and negate odd ones, tmp13
    // and tmp12 reuse tmp0/tmp1 and negate tmp3/tmp2, and tmp0/tmp1 are
    // p0 ± p4 with gain 2^CONST_BITS.
    const _: () = {
        let mut k = 0;
        while k < 8 {
            let mut j = 0;
            while j < 4 {
                let (gain, mirrored) = (ISLOW_GAINS[j][k], ISLOW_GAINS[7 - j][k]);
                assert!(if k % 2 == 0 {
                    gain == mirrored
                } else {
                    gain == -mirrored
                });
                j += 1;
            }
            if k % 4 == 0 {
                assert!(
                    ISLOW_GAINS[3][k] == ISLOW_GAINS[0][k]
                        && ISLOW_GAINS[2][k] == ISLOW_GAINS[1][k]
                );
            } else if k % 2 == 0 {
                assert!(
                    ISLOW_GAINS[3][k] == -ISLOW_GAINS[0][k]
                        && ISLOW_GAINS[2][k] == -ISLOW_GAINS[1][k]
                );
            }
            k += 1;
        }
        let one = ISLOW_GAINS[0][0];
        assert!(one == 1 << super::CONST_BITS);
        assert!(ISLOW_GAINS[0][4] == one && ISLOW_GAINS[1][0] == one && ISLOW_GAINS[1][4] == -one);
    };
}

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) use simd_bounds::MAX_COLUMN_ABS_SUM;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) use simd_bounds::{MAX_COLUMN_ABS_SUM_I16, PASS2_ROUNDING_LEVEL_SHIFTED};

pub(crate) mod downscale;
pub(crate) mod scalar;

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon;

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2;

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2_reduced;

pub(crate) use scalar::idct_islow;
pub(crate) use scalar::idct_islow_12bit_dc_only_sample;
pub(crate) use scalar::idct_islow_dc_only;
pub(crate) use scalar::idct_islow_dc_only_pixel;
