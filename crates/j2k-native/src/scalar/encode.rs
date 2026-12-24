// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    checked_decode_byte_len3, internal_j2k_code_block_style, internal_j2k_sub_band_type, j2c,
    EncodedHtJ2kCodeBlock, EncodedJ2kCodeBlock, HtCleanupEncodeDistribution, J2kCodeBlockSegment,
    J2kCodeBlockStyle, J2kForwardDwt53Level, J2kForwardDwt53Output, J2kForwardDwt97Level,
    J2kForwardDwt97Output, J2kPacketizationEncodeJob, J2kSubBandType, J2kTier1TokenSegment, Result,
    ValidationError, Vec, MAX_DEINTERLEAVE_REFERENCE_BIT_DEPTH,
};
use crate::{DecodingError, EncodeError, EncodeResult};

/// Reusable scalar HTJ2K encode reservoirs for backend experimentation.
#[doc(hidden)]
pub struct HtCodeBlockEncodeWorkspace {
    inner: j2c::ht_block_encode::HtEncodeWorkspace,
}

impl HtCodeBlockEncodeWorkspace {
    /// Allocate the fixed MEL, VLC, and magnitude/sign reservoirs once.
    ///
    /// # Errors
    ///
    /// Returns a typed allocation error if any fixed reservoir cannot be
    /// allocated within the codec's host-memory constraints.
    pub fn try_new() -> EncodeResult<Self> {
        Ok(Self {
            inner: j2c::ht_block_encode::HtEncodeWorkspace::try_with_all_memory()?,
        })
    }
}

/// Adapter scalar classic J2K encoder helper for backend experimentation.
#[doc(hidden)]
pub fn encode_j2k_code_block_scalar_with_style(
    coefficients: &[i32],
    width: u32,
    height: u32,
    sub_band_kind: J2kSubBandType,
    total_bitplanes: u8,
    style: J2kCodeBlockStyle,
) -> EncodeResult<EncodedJ2kCodeBlock> {
    let encoded = j2c::bitplane_encode::try_encode_code_block_segments(
        coefficients,
        width,
        height,
        internal_j2k_sub_band_type(sub_band_kind),
        total_bitplanes,
        internal_j2k_code_block_style(style),
    )?;
    try_encoded_j2k_code_block_from_internal(encoded)
}

/// Adapter scalar Classic Tier-1 compact token packer for backend experimentation.
///
/// The token format matches the Metal Classic Tier-1 token-emitter contract:
/// arithmetic segments are 6-bit `(context_label, bit)` MQ tokens, while raw
/// bypass segments are one bit per raw bypass event.
#[doc(hidden)]
pub fn pack_j2k_code_block_scalar_from_tier1_tokens(
    token_bytes: &[u8],
    token_segments: &[J2kTier1TokenSegment],
    number_of_coding_passes: u8,
    zero_bit_planes: u8,
) -> EncodeResult<EncodedJ2kCodeBlock> {
    let encoded = j2c::bitplane_encode::try_pack_classic_selective_bypass_tier1_tokens(
        token_bytes,
        token_segments,
        number_of_coding_passes,
        zero_bit_planes,
    )?;
    try_encoded_j2k_code_block_from_internal(encoded)
}

fn try_encoded_j2k_code_block_from_internal(
    encoded: j2c::bitplane_encode::EncodedPart1Block,
) -> EncodeResult<EncodedJ2kCodeBlock> {
    let mut segments = j2c::encode::allocation::try_untracked_vec(
        encoded.segments.len(),
        "public classic Tier-1 segment metadata",
    )?;
    for segment in encoded.segments {
        segments.push(J2kCodeBlockSegment {
            data_offset: segment.byte_offset,
            data_length: segment.byte_count,
            start_coding_pass: segment.first_pass,
            end_coding_pass: segment.end_pass,
            use_arithmetic: segment.arithmetic_coded,
        });
    }

    Ok(EncodedJ2kCodeBlock {
        data: encoded.bytes,
        segments,
        number_of_coding_passes: encoded.pass_count,
        missing_bit_planes: encoded.zero_bit_planes,
    })
}

/// Adapter scalar HTJ2K cleanup-only encoder helper for backend experimentation.
#[doc(hidden)]
pub fn encode_ht_code_block_scalar(
    coefficients: &[i32],
    width: u32,
    height: u32,
    total_bitplanes: u8,
) -> EncodeResult<EncodedHtJ2kCodeBlock> {
    let encoded =
        j2c::ht_block_encode::try_encode_code_block(coefficients, width, height, total_bitplanes)?;
    Ok(EncodedHtJ2kCodeBlock {
        data: encoded.bytes,
        cleanup_length: encoded.ht_lengths.cleanup,
        refinement_length: encoded.ht_lengths.refinement,
        num_coding_passes: encoded.pass_count,
        num_zero_bitplanes: encoded.zero_bit_planes,
    })
}

/// Adapter scalar HTJ2K encoder helper with an explicit coding-pass request.
#[doc(hidden)]
pub fn encode_ht_code_block_scalar_with_passes(
    coefficients: &[i32],
    width: u32,
    height: u32,
    total_bitplanes: u8,
    target_coding_passes: u8,
) -> EncodeResult<EncodedHtJ2kCodeBlock> {
    let encoded = j2c::ht_block_encode::try_encode_code_block_with_passes(
        coefficients,
        width,
        height,
        total_bitplanes,
        target_coding_passes,
    )?;
    Ok(encoded_ht_code_block_from_internal(encoded))
}

/// Adapter scalar HTJ2K encoder helper that reuses caller-owned reservoirs.
#[doc(hidden)]
pub fn encode_ht_code_block_scalar_with_passes_and_workspace(
    coefficients: &[i32],
    width: u32,
    height: u32,
    total_bitplanes: u8,
    target_coding_passes: u8,
    workspace: &mut HtCodeBlockEncodeWorkspace,
) -> EncodeResult<EncodedHtJ2kCodeBlock> {
    let encoded = j2c::ht_block_encode::try_encode_code_block_with_passes_in_workspace(
        coefficients,
        width,
        height,
        total_bitplanes,
        target_coding_passes,
        None,
        &mut workspace.inner,
    )?;
    Ok(encoded_ht_code_block_from_internal(encoded))
}

fn encoded_ht_code_block_from_internal(
    encoded: j2c::bitplane_encode::EncodedBlock,
) -> EncodedHtJ2kCodeBlock {
    EncodedHtJ2kCodeBlock {
        data: encoded.bytes,
        cleanup_length: encoded.ht_lengths.cleanup,
        refinement_length: encoded.ht_lengths.refinement,
        num_coding_passes: encoded.pass_count,
        num_zero_bitplanes: encoded.zero_bit_planes,
    }
}

/// Adapter HTJ2K cleanup-encode distribution helper for benchmark tuning.
#[doc(hidden)]
pub fn collect_ht_cleanup_encode_distribution(
    coefficients: &[i32],
    width: u32,
    height: u32,
    total_bitplanes: u8,
) -> EncodeResult<HtCleanupEncodeDistribution> {
    j2c::ht_block_encode::collect_encode_distribution(coefficients, width, height, total_bitplanes)
}

/// Adapter scalar forward 5/3 DWT reference for CUDA stage parity.
///
/// Runs the native CPU reversible 5/3 forward DWT on `samples` and returns
/// the decomposed subbands packed into the public `J2kForwardDwt53Output`
/// type.  The returned layout matches what the encoder feeds to Tier-1.
///
/// # Errors
///
/// Returns a typed error for invalid caller geometry, arithmetic overflow, or
/// a host allocation failure while materializing the decomposed reference.
#[doc(hidden)]
pub fn forward_dwt53_reference(
    samples: &[f32],
    width: u32,
    height: u32,
    level_count: u8,
) -> EncodeResult<J2kForwardDwt53Output> {
    let decomposition = j2c::fdwt::try_forward_dwt(samples, width, height, level_count, true)?;
    try_public_dwt_output::<Dwt53OutputAdapter>(decomposition)
}

/// Adapter scalar forward 9/7 DWT reference for Metal/CUDA stage parity.
///
/// Runs the native CPU irreversible 9/7 forward DWT on `samples` and returns
/// the decomposed subbands packed into the public `J2kForwardDwt97Output`
/// type. The returned layout matches what the encoder feeds to Tier-1.
///
/// # Errors
///
/// Returns a typed error for invalid caller geometry, arithmetic overflow, or
/// a host allocation failure while materializing the decomposed reference.
#[doc(hidden)]
pub fn forward_dwt97_reference(
    samples: &[f32],
    width: u32,
    height: u32,
    level_count: u8,
) -> EncodeResult<J2kForwardDwt97Output> {
    let decomposition = j2c::fdwt::try_forward_dwt(samples, width, height, level_count, false)?;
    try_public_dwt_output::<Dwt97OutputAdapter>(decomposition)
}

trait PublicDwtOutputAdapter {
    type Level;
    type Output;

    fn level(level: j2c::fdwt::SeparateLevel) -> Self::Level;
    fn output(
        ll: Vec<f32>,
        ll_width: u32,
        ll_height: u32,
        levels: Vec<Self::Level>,
    ) -> Self::Output;
}

macro_rules! impl_public_dwt_adapter {
    ($adapter:ident, $level:ident, $output:ident) => {
        struct $adapter;

        impl PublicDwtOutputAdapter for $adapter {
            type Level = $level;
            type Output = $output;

            fn level(level: j2c::fdwt::SeparateLevel) -> Self::Level {
                $level {
                    hl: level.hl,
                    lh: level.lh,
                    hh: level.hh,
                    width: level.low.width + level.high.width,
                    height: level.low.height + level.high.height,
                    low_width: level.low.width,
                    low_height: level.low.height,
                    high_width: level.high.width,
                    high_height: level.high.height,
                }
            }

            fn output(
                ll: Vec<f32>,
                ll_width: u32,
                ll_height: u32,
                levels: Vec<Self::Level>,
            ) -> Self::Output {
                $output {
                    ll,
                    ll_width,
                    ll_height,
                    levels,
                }
            }
        }
    };
}

impl_public_dwt_adapter!(
    Dwt53OutputAdapter,
    J2kForwardDwt53Level,
    J2kForwardDwt53Output
);
impl_public_dwt_adapter!(
    Dwt97OutputAdapter,
    J2kForwardDwt97Level,
    J2kForwardDwt97Output
);

fn try_public_dwt_output<A: PublicDwtOutputAdapter>(
    decomposition: j2c::fdwt::SeparateSubBands,
) -> EncodeResult<A::Output> {
    let level_count = decomposition.levels.len();
    let requested_bytes = level_count
        .checked_mul(core::mem::size_of::<A::Level>())
        .ok_or(EncodeError::ArithmeticOverflow {
            what: "scalar DWT public level owner bytes",
        })?;
    let mut levels = Vec::new();
    levels
        .try_reserve_exact(level_count)
        .map_err(|_| EncodeError::HostAllocationFailed {
            what: "scalar DWT public level owners",
            bytes: requested_bytes,
        })?;
    levels.extend(decomposition.levels.into_iter().map(A::level));
    Ok(A::output(
        decomposition.ll,
        decomposition.ll_size.width,
        decomposition.ll_size.height,
        levels,
    ))
}

/// Adapter scalar forward RCT reference for CUDA stage parity.
///
/// Applies the native CPU forward Reversible Color Transform to three
/// component planes supplied as owned `Vec<f32>` arrays.  The transform is
/// applied in place and the mutated planes are returned, so callers do not
/// need to pass a mutable slice.
#[doc(hidden)]
#[must_use]
pub fn forward_rct_reference(mut planes: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    j2c::forward_mct::forward_rct(&mut planes);
    planes
}

/// Adapter scalar forward ICT reference for Metal/CUDA stage parity.
///
/// Applies the native CPU forward Irreversible Color Transform to three
/// component planes supplied as owned `Vec<f32>` arrays. The transform is
/// applied in place and the mutated planes are returned.
#[doc(hidden)]
#[must_use]
pub fn forward_ict_reference(mut planes: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    j2c::forward_mct::forward_ict(&mut planes);
    planes
}

/// Adapter scalar sub-band quantization reference for backend stage parity.
#[doc(hidden)]
#[must_use]
pub fn quantize_subband_reference(
    coefficients: &[f32],
    step_exponent: u16,
    step_mantissa: u16,
    range_bits: u8,
    reversible: bool,
) -> Vec<i32> {
    let step = j2c::quantize::ComputedStepSize {
        exponent: step_exponent,
        mantissa: step_mantissa,
    };
    j2c::quantize::quantize_subband(coefficients, &step, range_bits, reversible)
}

/// Adapter scalar reversible sub-band quantization reference for CUDA stage parity.
///
/// Quantizes `coefficients` using the reversible (lossless) integer path of
/// the native CPU quantizer.  `step_exponent` and `step_mantissa` encode the
/// JPEG 2000 `ComputedStepSize` for the sub-band; `range_bits` is the nominal
/// bit depth for the sub-band.  When `reversible` is `true` the step-size
/// parameters are ignored and each coefficient is rounded to the nearest
/// integer.
#[doc(hidden)]
#[must_use]
pub fn quantize_reversible_reference(
    coefficients: &[f32],
    step_exponent: u16,
    step_mantissa: u16,
    range_bits: u8,
    reversible: bool,
) -> Vec<i32> {
    quantize_subband_reference(
        coefficients,
        step_exponent,
        step_mantissa,
        range_bits,
        reversible,
    )
}

fn checked_deinterleave_reference_bytes_per_sample(bit_depth: u8) -> Result<usize> {
    if bit_depth == 0 || bit_depth > MAX_DEINTERLEAVE_REFERENCE_BIT_DEPTH {
        return Err(ValidationError::InvalidComponentMetadata.into());
    }
    Ok(usize::from(bit_depth).div_ceil(8).max(1))
}

/// Checked adapter scalar pixel deinterleave/level-shift reference for backend
/// stage parity.
///
/// Converts interleaved pixel bytes to per-component f32 planes with the
/// same level-shift logic as the native CPU encode path.  The result is one
/// `Vec<f32>` per component, each of length `num_pixels`.
///
/// The input byte slice must exactly contain
/// `num_pixels * num_components * bytes_per_sample(bit_depth)` bytes.
#[doc(hidden)]
pub fn try_deinterleave_reference(
    pixels: &[u8],
    num_pixels: usize,
    num_components: u16,
    bit_depth: u8,
    signed: bool,
) -> Result<Vec<Vec<f32>>> {
    if num_components == 0 {
        return Err(ValidationError::InvalidComponentMetadata.into());
    }
    let bytes_per_sample = checked_deinterleave_reference_bytes_per_sample(bit_depth)?;
    let expected_len =
        checked_decode_byte_len3(num_pixels, usize::from(num_components), bytes_per_sample)?;
    if pixels.len() != expected_len {
        return Err(ValidationError::InvalidComponentMetadata.into());
    }
    j2c::encode::try_deinterleave_to_f32(
        pixels,
        num_pixels,
        num_components,
        bit_depth,
        signed,
        false,
    )
    .map_err(|error| map_deinterleave_encode_error(&error))
}

fn map_deinterleave_encode_error(error: &EncodeError) -> crate::DecodeError {
    match error {
        EncodeError::InvalidInput { .. } | EncodeError::Unsupported { .. } => {
            ValidationError::InvalidComponentMetadata.into()
        }
        EncodeError::ArithmeticOverflow { .. } | EncodeError::AllocationTooLarge { .. } => {
            ValidationError::ImageTooLarge.into()
        }
        EncodeError::HostAllocationFailed { .. } => DecodingError::HostAllocationFailed.into(),
        EncodeError::Accelerator { .. }
        | EncodeError::CodestreamValidation { .. }
        | EncodeError::InternalInvariant { .. } => {
            DecodingError::CodeBlockDecodeFailureWithContext(
                "scalar deinterleave returned an unexpected encode-stage error",
            )
            .into()
        }
    }
}

/// Adapter scalar Tier-2 packetization helper for backend experimentation.
#[doc(hidden)]
pub fn encode_j2k_packetization_scalar(
    job: J2kPacketizationEncodeJob<'_>,
) -> crate::EncodeResult<Vec<u8>> {
    j2c::packet_encode::form_borrowed_packetization_scalar(job, 0)
}
