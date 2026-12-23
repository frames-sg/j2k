// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    CodeBlockRecord, ComponentParameters, DecodingError, J2kCodeBlockStyle, J2kSubBandType,
    QuantizationStyle, Result, SubBandKind, SubBandRecord, Transformation, MAX_BITPLANE_COUNT,
};

pub(crate) struct SubBandDecodeParameters {
    pub(crate) dequantization_step: f32,
    pub(super) irreversible_midpoint: bool,
    pub(super) num_bitplanes: u8,
}

pub(crate) fn sub_band_decode_parameters(
    sub_band: &SubBandRecord,
    resolution: u8,
    component: &ComponentParameters,
) -> Result<SubBandDecodeParameters> {
    let (exponent, mantissa) = component.step_size(sub_band.kind, resolution)?;
    let quantization = &component.quantization;
    let dequantization_step = if quantization.style == QuantizationStyle::None {
        1.0
    } else {
        // Formula (E-3).
        let range_bits = i32::from(component.siz.depth.bits) + i32::from(sub_band.kind.gain_bits());
        crate::math::pow2i(range_bits - i32::from(exponent)) * (1.0 + f32::from(mantissa) / 2048.0)
    };

    let num_bitplanes = u16::from(component.quantization.guard_bits)
        .checked_add(exponent)
        .and_then(|value| value.checked_sub(1))
        .ok_or(DecodingError::InvalidBitplaneCount)?;
    if num_bitplanes > u16::from(MAX_BITPLANE_COUNT) {
        return Err(DecodingError::TooManyBitplanes.into());
    }

    Ok(SubBandDecodeParameters {
        dequantization_step,
        irreversible_midpoint: component.transformation() == Transformation::Irreversible97,
        num_bitplanes: u8::try_from(num_bitplanes).map_err(|_| DecodingError::TooManyBitplanes)?,
    })
}

pub(super) fn classic_decode_job_parameters(
    sub_band_kind: SubBandKind,
    component: &ComponentParameters,
) -> (J2kSubBandType, J2kCodeBlockStyle) {
    let sub_band_kind = match sub_band_kind {
        SubBandKind::LL => J2kSubBandType::LowLow,
        SubBandKind::HL => J2kSubBandType::HighLow,
        SubBandKind::LH => J2kSubBandType::LowHigh,
        SubBandKind::HH => J2kSubBandType::HighHigh,
    };
    let style = &component.coding.parameters.code_block_style;
    (
        sub_band_kind,
        J2kCodeBlockStyle {
            selective_arithmetic_coding_bypass: style.bypass(),
            reset_context_probabilities: style.reset(),
            termination_on_each_pass: style.terminate_each_pass(),
            vertically_causal_context: style.vertically_causal(),
            segmentation_symbols: style.segmentation_symbols(),
        },
    )
}

pub(super) fn ht_code_block_has_decodable_passes(
    code_block: &CodeBlockRecord,
    coded_bitplanes: u8,
    strict: bool,
) -> Result<bool> {
    crate::j2c::ht_block_decode::has_decodable_passes(
        code_block.zero_bit_planes,
        coded_bitplanes,
        code_block.passes_to_decode,
        strict,
    )
}
