// SPDX-License-Identifier: MIT OR Apache-2.0

use super::coefficient::{Coefficient, SignMagnitude};
#[cfg(target_arch = "x86_64")]
use crate::math::{dispatch, Level};
use j2k_codec_math::classic::irreversible_midpoint_bit;
use j2k_codec_math::roi::roi_maxshift_is_region;

/// Reconstruct an irreversible coefficient at the centre of its final
/// decoded quantization interval, as permitted by T.800 E.1.1.2.
#[expect(
    clippy::cast_precision_loss,
    reason = "irreversible JPEG 2000 coefficients enter the codec f32 domain here"
)]
pub(super) fn reconstruct_irreversible_midpoint(
    coefficient: Coefficient,
    decoded_bitplanes: u8,
    number_of_coding_passes: u8,
    roi_shift: u8,
) -> f32 {
    let signed = coefficient.get_i64();
    let magnitude = signed.unsigned_abs();
    if magnitude == 0 || decoded_bitplanes == 0 || number_of_coding_passes == 0 {
        return 0.0;
    }

    let Some(lowest_decoded_bit) = irreversible_midpoint_bit(
        magnitude,
        u32::from(decoded_bitplanes),
        u32::from(number_of_coding_passes),
    ) else {
        // Callers validate pass metadata; keep this shared arithmetic boundary total.
        return signed as f32;
    };

    // A doubled unsigned representation preserves the half-bin term and has
    // headroom for the decoder's 63-bit coefficient limit. The ROI rule reads
    // the undoubled magnitude.
    let mut fixed_magnitude = (u128::from(magnitude) << 1) | (1_u128 << lowest_decoded_bit);
    if roi_maxshift_is_region(magnitude, u32::from(roi_shift)) {
        fixed_magnitude >>= roi_shift;
    }

    let reconstructed = fixed_magnitude as f32 * 0.5;
    if signed < 0 {
        -reconstructed
    } else {
        reconstructed
    }
}

/// Per-block form of [`reconstruct_irreversible_midpoint`] with bit-identical
/// results. The fast path without an ROI shift avoids `u128`, which has no
/// hardware float conversion.
#[derive(Clone, Copy)]
pub(crate) struct MidpointReconstructor {
    /// Lowest decoded bit and whether the final pass was significance
    /// propagation, when the fast path applies.
    fast: Option<(u32, bool)>,
    decoded_bitplanes: u8,
    number_of_coding_passes: u8,
    roi_shift: u8,
}

impl MidpointReconstructor {
    pub(crate) fn new(decoded_bitplanes: u8, number_of_coding_passes: u8, roi_shift: u8) -> Self {
        let fast = if decoded_bitplanes == 0 || number_of_coding_passes == 0 {
            None
        } else {
            let final_pass = u32::from(number_of_coding_passes) - 1;
            u32::from(decoded_bitplanes)
                .checked_sub(final_pass.div_ceil(3) + 1)
                .filter(|&lowest| lowest < u64::BITS)
                .map(|lowest| (lowest, final_pass % 3 == 1))
        };
        Self {
            fast,
            decoded_bitplanes,
            number_of_coding_passes,
            roi_shift,
        }
    }

    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "reconstructed integer coefficients enter the codec f32 domain"
    )]
    pub(crate) fn reconstruct_row(
        self,
        coefficients: &[Coefficient],
        output: &mut [f32],
        step: f32,
        irreversible_midpoint: bool,
    ) {
        if irreversible_midpoint {
            self.dequantize_row(coefficients, output, step);
        } else if self.roi_shift == 0 && self.reversible_is_exact() {
            Self::scale_exact_reversible_row(coefficients, output, step);
        } else {
            for (sample, &coefficient) in output.iter_mut().zip(coefficients) {
                *sample = crate::apply_roi_maxshift_inverse_i64(
                    self.reconstruct_reversible(coefficient),
                    self.roi_shift,
                ) as f32
                    * step;
            }
        }
    }

    /// With at most 31 decoded bitplanes, doubled midpoints fit in `u32`. Exact
    /// halving lets us halve the step before multiplication without changing
    /// rounding. Keep the loop inside SIMD dispatch for AVX2 variable shifts
    /// and unsigned conversion on x86-64.
    pub(crate) fn dequantize_row(
        self,
        coefficients: &[Coefficient],
        output: &mut [f32],
        step: f32,
    ) {
        #[cfg(target_arch = "x86_64")]
        dispatch!(Level::new(), simd => {
            let _ = simd;
            self.dequantize_row_inlined(coefficients, output, step);
        });
        #[cfg(not(target_arch = "x86_64"))]
        self.dequantize_row_inlined(coefficients, output, step);
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::inline_always,
        reason = "magnitudes are below 2^31 on the u32 path, which enters the f32 domain; \
                  inlined into the x86-64 dispatch target"
    )]
    #[inline(always)]
    fn dequantize_row_inlined(self, coefficients: &[Coefficient], output: &mut [f32], step: f32) {
        let Some((lowest, final_sigprop)) = self
            .fast
            .filter(|_| self.roi_shift == 0 && self.decoded_bitplanes <= 31)
        else {
            for (sample, &coefficient) in output.iter_mut().zip(coefficients) {
                *sample = self.reconstruct(coefficient) * step;
            }
            return;
        };
        let half_step = step * 0.5;
        let refine = u32::from(final_sigprop);
        for (sample, &coefficient) in output.iter_mut().zip(coefficients) {
            let magnitude = coefficient as u32;
            let negative = (coefficient >> 63) as u32;
            let bit = lowest + (refine & !(magnitude >> lowest) & 1);
            let value = ((magnitude << 1) | (1 << bit)) as f32 * half_step;
            let value = f32::from_bits(value.to_bits() ^ (negative << 31));
            *sample = if magnitude == 0 { 0.0 } else { value };
        }
    }

    /// True when [`Self::reconstruct_reversible`] adds no midpoint offset and
    /// magnitudes are below 2^31.
    pub(crate) fn reversible_is_exact(self) -> bool {
        self.decoded_bitplanes <= 31
            && self
                .fast
                .is_none_or(|(lowest, final_sigprop)| lowest == 0 && !final_sigprop)
    }

    /// `output[i] = reconstruct_reversible(c[i]) as f32 * step` for as many
    /// elements as both slices hold, for a block whose reconstruction
    /// [`Self::reversible_is_exact`]. A magnitude below 2^31 converts exactly
    /// through `u32`, and negation commutes with the rounding of both the
    /// conversion and the product, so the sign is a bit flip and the row
    /// vectorizes.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "magnitudes are below 2^31 when the reconstruction is exact"
    )]
    pub(crate) fn scale_exact_reversible_row(
        coefficients: &[Coefficient],
        output: &mut [f32],
        step: f32,
    ) {
        for (sample, &coefficient) in output.iter_mut().zip(coefficients) {
            let magnitude = coefficient as u32;
            let negative = (coefficient >> 63) as u32;
            let value = f32::from_bits((magnitude as f32 * step).to_bits() ^ (negative << 31));
            *sample = if magnitude == 0 { 0.0 } else { value };
        }
    }

    /// T.800 E-7 gives exact values for complete blocks. Use the E-8 midpoint
    /// (r = 1/2) for missing low bitplanes, as CUDA and Metal do. Some lossless
    /// encoders (GDCM/`OpenJPEG` 2.0) omit passes matching that midpoint. Undo
    /// ROI maxshift only after reconstruction.
    #[expect(
        clippy::inline_always,
        reason = "reversible coefficients are reconstructed once per coefficient in the hot output loop"
    )]
    #[inline(always)]
    pub(crate) fn reconstruct_reversible(self, coefficient: Coefficient) -> i64 {
        let signed = coefficient.get_i64();
        let magnitude = signed.unsigned_abs();
        let Some((lowest, final_sigprop)) = self.fast else {
            return signed;
        };
        let bit = lowest + u32::from(final_sigprop && magnitude & (1_u64 << lowest) == 0);
        if magnitude == 0 || bit == 0 || bit >= u64::BITS {
            return signed;
        }
        // The undecoded bits are zero, so OR adds the 2^(bit-1) offset.
        let reconstructed = magnitude | (1_u64 << (bit - 1));
        let reconstructed = i64::try_from(reconstructed).unwrap_or(i64::MAX);
        if signed < 0 {
            -reconstructed
        } else {
            reconstructed
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        clippy::inline_always,
        reason = "irreversible coefficients enter the f32 domain here, once per coefficient"
    )]
    #[inline(always)]
    pub(crate) fn reconstruct(self, coefficient: Coefficient) -> f32 {
        let Some((lowest, final_sigprop)) = self.fast.filter(|_| self.roi_shift == 0) else {
            return reconstruct_irreversible_midpoint(
                coefficient,
                self.decoded_bitplanes,
                self.number_of_coding_passes,
                self.roi_shift,
            );
        };
        let signed = coefficient.get_i64();
        let magnitude = signed.unsigned_abs();
        if magnitude == 0 {
            return 0.0;
        }
        // A final significance pass leaves already-significant coefficients
        // unrefined; see `irreversible_midpoint_bit`.
        let bit = lowest + u32::from(final_sigprop && magnitude & (1_u64 << lowest) == 0);
        if bit >= u64::BITS {
            return signed as f32;
        }
        // Magnitudes are below 2^63, so the doubled value fits in a u64.
        let reconstructed = ((magnitude << 1) | (1_u64 << bit)) as f32 * 0.5;
        if signed < 0 {
            -reconstructed
        } else {
            reconstructed
        }
    }
}
