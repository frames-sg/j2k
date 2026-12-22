// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared HTJ2K 9/7 code-block option validation and quantization metadata.

use crate::{Htj2k97CodeBlockAxis, Htj2k97CodeBlockOptions, Htj2k97CodeBlockOptionsError};
use j2k::J2kSubBandType;
use j2k_native::irreversible_quantization_step_for_subband;

// The native encoder's limits for 9/7 coefficient input. j2k-types and
// j2k-native own them and do not export them to this crate, so these are
// copies; `native_rules` and `htj2k97_codeblock_limits` tests tie them to the
// encoder and to `j2k_types`.

/// The most guard bits a QCD/QCC `Sqcd` field signals:
/// `j2k_types::MAX_QUANTIZATION_GUARD_BITS`.
pub(crate) const MAX_QUANTIZATION_GUARD_BITS: u8 = 7;

/// The most coded bitplanes an HTJ2K code-block carries:
/// `j2k_types::MAX_HTJ2K_CODED_BITPLANES`.
pub(crate) const MAX_HTJ2K_CODED_BITPLANES: u8 = 31;

/// The deepest component precision the native 9/7 coefficient-input routes
/// encode: j2k-native's `MAX_COEFFICIENT_97_BIT_DEPTH`.
pub(crate) const MAX_COEFFICIENT_97_BIT_DEPTH: u8 = 16;

/// Deadzone quantization step size `Δ` for a subband.
///
/// `Δ = 2^(range_bits − exponent) · (1 + mantissa/2048)`, with
/// `range_bits = bit_depth + {LL:0, HL:1, LH:1, HH:2}` and the shared
/// `(exponent, mantissa)` derived by this module's quantizer.
#[must_use]
pub fn htj2k97_subband_delta(
    options: Htj2k97CodeBlockOptions,
    sub_band_type: J2kSubBandType,
) -> f64 {
    htj2k97_level_delta(options, sub_band_type, 1, 1)
}

/// Deadzone step `Δ` for a subband at decomposition `level` (1 is finest; LL
/// lies at `levels`) of a `levels`-deep 9/7 decomposition.
pub(crate) fn htj2k97_level_delta(
    options: Htj2k97CodeBlockOptions,
    sub_band_type: J2kSubBandType,
    level: u8,
    levels: u8,
) -> f64 {
    let log_gain = match sub_band_type {
        J2kSubBandType::LowLow => 0,
        J2kSubBandType::HighLow | J2kSubBandType::LowHigh => 1,
        J2kSubBandType::HighHigh => 2,
    };
    let range_bits = i32::from(options.bit_depth) + log_gain;
    let (exponent, mantissa) = htj2k97_level_step(options, sub_band_type, level, levels);
    pow2i_f64(range_bits - i32::from(exponent)) * (1.0 + f64::from(mantissa) / 2048.0)
}

/// Declared bitplanes for every code-block of a subband at decomposition
/// `level` of a `levels`-deep 9/7 decomposition.
pub(crate) fn htj2k97_level_total_bitplanes(
    options: Htj2k97CodeBlockOptions,
    sub_band_type: J2kSubBandType,
    level: u8,
    levels: u8,
) -> u8 {
    let (exponent, _) = htj2k97_level_step(options, sub_band_type, level, levels);
    options
        .guard_bits
        .saturating_add(exponent)
        .saturating_sub(1)
}

/// Total declared bitplanes for every code-block in a subband.
///
/// `saturating(guard_bits + exponent - 1)`. The exponent is derived from the
/// effective global plus per-subband quantization profile, so callers must pass
/// the actual subband kind.
#[must_use]
pub fn htj2k97_subband_total_bitplanes(
    options: Htj2k97CodeBlockOptions,
    sub_band_type: J2kSubBandType,
) -> u8 {
    htj2k97_level_total_bitplanes(options, sub_band_type, 1, 1)
}

/// Validate one-level 9/7 code-block options against the native encoder's
/// limits, returning the decoded `(cb_width, cb_height)`.
///
/// One shared implementation keeps the CPU, Metal and CUDA from drifting: the
/// same options must be accepted or rejected identically by every backend, and
/// nothing is accepted that the native encoder rejects. Errors use a
/// backend-neutral typed taxonomy so adapters never need to parse prose.
///
/// # Errors
/// Rejects bit depths outside 1 to 16 and more than 7 guard bits, non-finite
/// or non-positive quantization scales, code-block dimensions beyond the
/// HTJ2K limits (sides ≤ 1024, area ≤ 4096), and subband deltas or total
/// bitplane counts outside the supported range (at most 31 bitplanes).
pub fn validate_htj2k97_codeblock_options(
    options: Htj2k97CodeBlockOptions,
) -> Result<(usize, usize), Htj2k97CodeBlockOptionsError> {
    if options.bit_depth == 0
        || options.bit_depth > MAX_COEFFICIENT_97_BIT_DEPTH
        || options.guard_bits > MAX_QUANTIZATION_GUARD_BITS
        || !options.irreversible_quantization_scale.is_finite()
        || options.irreversible_quantization_scale <= 0.0
    {
        return Err(Htj2k97CodeBlockOptionsError::NumericOptionsOutOfRange);
    }
    let subband_scales = options.irreversible_quantization_subband_scales;
    if [
        subband_scales.low_low,
        subband_scales.high_low,
        subband_scales.low_high,
        subband_scales.high_high,
    ]
    .iter()
    .any(|scale| !scale.is_finite() || *scale <= 0.0)
    {
        return Err(Htj2k97CodeBlockOptionsError::QuantizationOptionsOutOfRange);
    }

    let cb_width =
        checked_code_block_dim(options.code_block_width_exp, Htj2k97CodeBlockAxis::Width)?;
    let cb_height =
        checked_code_block_dim(options.code_block_height_exp, Htj2k97CodeBlockAxis::Height)?;
    if cb_width > 1024
        || cb_height > 1024
        || cb_width
            .checked_mul(cb_height)
            .is_none_or(|area| area > 4096)
    {
        return Err(Htj2k97CodeBlockOptionsError::DimensionsExceedLimits {
            width: cb_width,
            height: cb_height,
        });
    }

    validate_level_steps(options, 1, 1)?;
    Ok((cb_width, cb_height))
}

/// [`validate_htj2k97_codeblock_options`] for a `levels`-deep decomposition:
/// every subband the native encoder codes, at every level, must have a
/// representable step and at most [`MAX_HTJ2K_CODED_BITPLANES`] bitplanes.
/// Deeper bands take finer steps and so more bitplanes than the one-level
/// bands the shared validator checks.
pub(crate) fn validate_htj2k97_levels(
    options: Htj2k97CodeBlockOptions,
    levels: u8,
) -> Result<(usize, usize), Htj2k97CodeBlockOptionsError> {
    let dimensions = validate_htj2k97_codeblock_options(options)?;
    for level in 1..=levels {
        validate_level_steps(options, level, levels)?;
    }
    Ok(dimensions)
}

/// The detail subbands of decomposition `level`, plus LL at the deepest level.
fn validate_level_steps(
    options: Htj2k97CodeBlockOptions,
    level: u8,
    levels: u8,
) -> Result<(), Htj2k97CodeBlockOptionsError> {
    let low_low = (level == levels).then_some(J2kSubBandType::LowLow);
    for subband in low_low.into_iter().chain([
        J2kSubBandType::HighLow,
        J2kSubBandType::LowHigh,
        J2kSubBandType::HighHigh,
    ]) {
        let delta = htj2k97_level_delta(options, subband, level, levels);
        if !delta.is_finite()
            || delta <= 0.0
            || htj2k97_level_total_bitplanes(options, subband, level, levels)
                > MAX_HTJ2K_CODED_BITPLANES
        {
            return Err(Htj2k97CodeBlockOptionsError::QuantizationOptionsOutOfRange);
        }
    }
    Ok(())
}

fn checked_code_block_dim(
    exp_minus_two: u8,
    axis: Htj2k97CodeBlockAxis,
) -> Result<usize, Htj2k97CodeBlockOptionsError> {
    1usize.checked_shl(u32::from(exp_minus_two) + 2).ok_or(
        Htj2k97CodeBlockOptionsError::DimensionExponentUnsupported {
            axis,
            exponent_minus_two: exp_minus_two,
        },
    )
}

/// Shared `(exponent, mantissa)` for the irreversible 9/7 quantizer.
///
/// Code-block jobs carry one decomposition level, so every subband uses the
/// steps the native encoder signals for a one-level 9/7 decomposition.
#[cfg(test)]
fn htj2k97_step(options: Htj2k97CodeBlockOptions, sub_band_type: J2kSubBandType) -> (u8, u16) {
    htj2k97_level_step(options, sub_band_type, 1, 1)
}

/// `(exponent, mantissa)` the native encoder signals for a subband at
/// decomposition `level` of a `levels`-deep 9/7 decomposition.
fn htj2k97_level_step(
    options: Htj2k97CodeBlockOptions,
    sub_band_type: J2kSubBandType,
    level: u8,
    levels: u8,
) -> (u8, u16) {
    let step = irreversible_quantization_step_for_subband(
        options.bit_depth,
        options.guard_bits,
        options.irreversible_quantization_scale,
        options.irreversible_quantization_subband_scales,
        sub_band_type,
        level,
        levels,
    );
    (step.exponent, step.mantissa)
}

fn pow2i_f64(exp: i32) -> f64 {
    2.0f64.powi(exp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use j2k::IrreversibleQuantizationSubbandScales;

    #[test]
    fn shared_validator_accepts_standard_options_and_returns_dims() {
        let options = Htj2k97CodeBlockOptions {
            bit_depth: 8,
            guard_bits: 2,
            code_block_width_exp: 4,
            code_block_height_exp: 4,
            irreversible_quantization_scale: 1.0,
            irreversible_quantization_subband_scales:
                IrreversibleQuantizationSubbandScales::default(),
        };
        assert_eq!(validate_htj2k97_codeblock_options(options), Ok((64, 64)));
    }

    #[test]
    fn shared_validator_rejects_out_of_spec_options_on_every_backend() {
        let valid = Htj2k97CodeBlockOptions {
            bit_depth: 8,
            guard_bits: 2,
            code_block_width_exp: 4,
            code_block_height_exp: 4,
            irreversible_quantization_scale: 1.0,
            irreversible_quantization_subband_scales:
                IrreversibleQuantizationSubbandScales::default(),
        };

        // Each case was accepted by the old Metal-only validator.
        let oversized_bit_depth = Htj2k97CodeBlockOptions {
            bit_depth: 31,
            ..valid
        };
        let oversized_guard_bits = Htj2k97CodeBlockOptions {
            guard_bits: 31,
            ..valid
        };
        // 1024x1024: each side passes the per-side cap, area breaks the
        // HTJ2K 4096 limit.
        let oversized_area = Htj2k97CodeBlockOptions {
            code_block_width_exp: 8,
            code_block_height_exp: 8,
            ..valid
        };
        for options in [oversized_bit_depth, oversized_guard_bits, oversized_area] {
            assert!(
                validate_htj2k97_codeblock_options(options).is_err(),
                "options must be rejected: {options:?}"
            );
        }

        // guard_bits == 0 stays accepted (the old Metal validator rejected it,
        // CUDA and the native encoder accept it).
        let zero_guard_bits = Htj2k97CodeBlockOptions {
            guard_bits: 0,
            ..valid
        };
        assert!(validate_htj2k97_codeblock_options(zero_guard_bits).is_ok());
    }

    #[test]
    fn shared_validator_returns_each_typed_failure_variant() {
        let valid = Htj2k97CodeBlockOptions {
            bit_depth: 8,
            guard_bits: 2,
            code_block_width_exp: 4,
            code_block_height_exp: 4,
            irreversible_quantization_scale: 1.0,
            irreversible_quantization_subband_scales:
                IrreversibleQuantizationSubbandScales::default(),
        };

        let numeric = Htj2k97CodeBlockOptions {
            bit_depth: 31,
            ..valid
        };
        assert_eq!(
            validate_htj2k97_codeblock_options(numeric),
            Err(Htj2k97CodeBlockOptionsError::NumericOptionsOutOfRange)
        );

        let mut quantization = valid;
        quantization
            .irreversible_quantization_subband_scales
            .low_low = 0.0;
        assert_eq!(
            validate_htj2k97_codeblock_options(quantization),
            Err(Htj2k97CodeBlockOptionsError::QuantizationOptionsOutOfRange)
        );

        let exponent = Htj2k97CodeBlockOptions {
            code_block_width_exp: u8::MAX,
            ..valid
        };
        assert_eq!(
            validate_htj2k97_codeblock_options(exponent),
            Err(Htj2k97CodeBlockOptionsError::DimensionExponentUnsupported {
                axis: Htj2k97CodeBlockAxis::Width,
                exponent_minus_two: u8::MAX,
            })
        );

        let dimensions = Htj2k97CodeBlockOptions {
            code_block_width_exp: 8,
            code_block_height_exp: 8,
            ..valid
        };
        assert_eq!(
            validate_htj2k97_codeblock_options(dimensions),
            Err(Htj2k97CodeBlockOptionsError::DimensionsExceedLimits {
                width: 1024,
                height: 1024,
            })
        );
    }

    #[test]
    fn oracle_subband_profile_changes_only_selected_delta_and_bitplanes() {
        let mut options = Htj2k97CodeBlockOptions {
            bit_depth: 8,
            guard_bits: 2,
            code_block_width_exp: 2,
            code_block_height_exp: 2,
            irreversible_quantization_scale: 1.9,
            irreversible_quantization_subband_scales:
                IrreversibleQuantizationSubbandScales::default(),
        };
        let high_low_delta = htj2k97_subband_delta(options, J2kSubBandType::HighLow);
        let high_high_delta = htj2k97_subband_delta(options, J2kSubBandType::HighHigh);
        let default_hh_bitplanes =
            htj2k97_subband_total_bitplanes(options, J2kSubBandType::HighHigh);

        options.irreversible_quantization_subband_scales.high_high = 1.5;

        assert_eq!(
            htj2k97_subband_delta(options, J2kSubBandType::HighLow).to_bits(),
            high_low_delta.to_bits()
        );
        assert!(htj2k97_subband_delta(options, J2kSubBandType::HighHigh) > high_high_delta);
        assert_ne!(
            htj2k97_subband_total_bitplanes(options, J2kSubBandType::HighHigh),
            default_hh_bitplanes
        );
    }

    /// Guard bits and `(exponent, mantissa)` steps from the main-header QCD.
    fn main_header_qcd(codestream: &[u8]) -> (u8, Vec<(u8, u16)>) {
        let at = codestream
            .windows(2)
            .position(|marker| marker == [0xff, 0x5c])
            .expect("QCD marker");
        let length = usize::from(u16::from_be_bytes([codestream[at + 2], codestream[at + 3]]));
        let steps = codestream[at + 5..at + 2 + length]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| {
                let value = u16::from_be_bytes(pair);
                (u8::try_from(value >> 11).unwrap(), value & 0x7ff)
            })
            .collect();
        (codestream[at + 4] >> 5, steps)
    }

    #[test]
    fn one_level_codeblock_steps_match_the_native_qcd() {
        // GPU code-block jobs quantize with these steps while the native encoder
        // writes the QCD a decoder dequantizes with; they must be identical.
        let pixels = (0..32 * 32)
            .map(|i| u8::try_from((i * 7) % 251).unwrap())
            .collect::<Vec<_>>();
        for (scale, high_high) in [(1.0, 1.0), (1.9, 1.5)] {
            let subband_scales = IrreversibleQuantizationSubbandScales {
                high_high,
                ..IrreversibleQuantizationSubbandScales::default()
            };
            let native = j2k_native::EncodeOptions {
                reversible: false,
                use_mct: false,
                use_ht_block_coding: true,
                num_decomposition_levels: 1,
                guard_bits: 2,
                irreversible_quantization_scale: scale,
                irreversible_quantization_subband_scales: subband_scales,
                ..j2k_native::EncodeOptions::default()
            };
            let codestream = j2k_native::encode(&pixels, 32, 32, 1, 8, false, &native).unwrap();
            let (guard_bits, qcd) = main_header_qcd(&codestream);
            let options = Htj2k97CodeBlockOptions {
                bit_depth: 8,
                guard_bits,
                code_block_width_exp: 4,
                code_block_height_exp: 4,
                irreversible_quantization_scale: scale,
                irreversible_quantization_subband_scales: subband_scales,
            };
            let oracle = [
                J2kSubBandType::LowLow,
                J2kSubBandType::HighLow,
                J2kSubBandType::LowHigh,
                J2kSubBandType::HighHigh,
            ]
            .map(|subband| htj2k97_step(options, subband));
            assert_eq!(qcd, oracle, "scale {scale}");
        }
    }
}
