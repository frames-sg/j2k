// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fallible, aggregate-budgeted palette resolution.

use alloc::vec::Vec;

use crate::error::{Result, ValidationError};
use crate::image::DecodeOwnerBudget;
use crate::j2c::DecodedComponentPlane;
use crate::jp2::cmap::{ChannelMapping, MappingKind};
use crate::jp2::pclr::PaletteTable;
use crate::jp2::Jp2BoxContents;
use crate::math::{self, PaddedSamples, SIMD_WIDTH};
use crate::measures::SampleFormat;
use crate::{try_reserve_decode_elements, ColorError, DecodingError};

const MAX_EXACT_F32_INTEGER_BITS: u8 = 24;

#[expect(
    clippy::cast_possible_truncation,
    reason = "Rust's saturating float-to-integer conversion is retained before rejecting negative indices"
)]
fn palette_index(sample: f32) -> Result<usize> {
    let rounded = math::round_f32(sample) as i64;
    usize::try_from(rounded).map_err(|_| ColorError::PaletteResolutionFailed.into())
}

fn sign_extend_palette_value(raw: u64, bit_depth: u8) -> i64 {
    if bit_depth == 0 || bit_depth >= 64 {
        return raw.cast_signed();
    }
    let mask = (1_u64 << bit_depth) - 1;
    let value = raw & mask;
    let shift = 64 - u32::from(bit_depth);
    (value << shift).cast_signed() >> shift
}

#[expect(
    clippy::cast_precision_loss,
    reason = "palette integer values are intentionally exposed through the decoder's f32 component representation"
)]
pub(crate) fn resolve_palette_indices(
    components: Vec<DecodedComponentPlane>,
    boxes: &Jp2BoxContents,
    retained_image_bytes: usize,
) -> Result<Vec<DecodedComponentPlane>> {
    let Some(palette) = boxes.palette.as_ref() else {
        return Ok(components);
    };
    let Some(mapping) = boxes.component_mapping.as_ref() else {
        return Err(ColorError::PaletteResolutionFailed.into());
    };
    if mapping.mappings.is_empty() {
        return Err(ColorError::PaletteResolutionFailed.into());
    }

    let mut logical_budget = DecodeOwnerBudget::for_components(
        retained_image_bytes,
        &components,
        components.capacity(),
    )?;
    logical_budget.include_elements::<DecodedComponentPlane>(mapping.mappings.len())?;
    for entry in &mapping.mappings {
        let component = components
            .get(usize::from(entry.component))
            .ok_or(ColorError::PaletteResolutionFailed)?;
        include_mapped_component(&mut logical_budget, component, palette, *entry)?;
    }

    let mut resolved = Vec::new();
    try_reserve_decode_elements(&mut resolved, mapping.mappings.len())?;
    logical_budget.include_capacity_overage::<DecodedComponentPlane>(
        mapping.mappings.len(),
        resolved.capacity(),
    )?;
    for entry in &mapping.mappings {
        let component = components
            .get(usize::from(entry.component))
            .ok_or(ColorError::PaletteResolutionFailed)?;
        let resolved_component = match entry.kind {
            MappingKind::Direct => try_clone_component(component, &mut logical_budget)?,
            MappingKind::Palette => {
                let column_idx = usize::from(entry.palette_column);
                let column_info = palette
                    .column_depths
                    .get(column_idx)
                    .ok_or(ColorError::PaletteResolutionFailed)?;
                let sample_count = component.samples_f32.without_padding().len();
                let mut mapped = PaddedSamples::<SIMD_WIDTH>::try_zeros(sample_count)
                    .map_err(|_| DecodingError::HostAllocationFailed)?;
                let planned_capacity = PaddedSamples::<SIMD_WIDTH>::padded_len(sample_count)
                    .ok_or(ValidationError::ImageTooLarge)?;
                logical_budget
                    .include_capacity_overage::<f32>(planned_capacity, mapped.capacity())?;
                let mut exact_values = if column_info.bits > MAX_EXACT_F32_INTEGER_BITS {
                    let mut values = Vec::new();
                    try_reserve_decode_elements(&mut values, sample_count)?;
                    logical_budget
                        .include_capacity_overage::<i64>(sample_count, values.capacity())?;
                    Some(values)
                } else {
                    None
                };
                for (sample_idx, &sample) in
                    component.samples_f32.without_padding().iter().enumerate()
                {
                    let index = palette_index(sample)?;
                    let raw = palette
                        .value(index, column_idx)
                        .ok_or(ColorError::PaletteResolutionFailed)?;
                    let exact = if column_info.signed {
                        sign_extend_palette_value(raw, column_info.bits)
                    } else {
                        i64::try_from(raw).map_err(|_| ColorError::PaletteResolutionFailed)?
                    };
                    mapped[sample_idx] = exact as f32;
                    if let Some(values) = &mut exact_values {
                        values.push(exact);
                    }
                }
                DecodedComponentPlane {
                    samples_f32: mapped,
                    samples_i64: exact_values,
                    sample_format: SampleFormat {
                        bits: column_info.bits,
                        signed: column_info.signed,
                    },
                }
            }
            MappingKind::Unknown(_) => return Err(ColorError::PaletteResolutionFailed.into()),
        };
        resolved.push(resolved_component);
    }

    let mut actual_budget = DecodeOwnerBudget::for_components(
        retained_image_bytes,
        &components,
        components.capacity(),
    )?;
    actual_budget.include_components(&resolved, resolved.capacity())?;
    Ok(resolved)
}

fn include_mapped_component(
    budget: &mut DecodeOwnerBudget,
    component: &DecodedComponentPlane,
    palette: &PaletteTable,
    mapping: ChannelMapping,
) -> Result<()> {
    match mapping.kind {
        MappingKind::Direct => include_component_clone(budget, component),
        MappingKind::Palette => {
            let column = palette
                .column_depths
                .get(usize::from(mapping.palette_column))
                .ok_or(ColorError::PaletteResolutionFailed)?;
            include_palette_component(budget, component, column.bits)
        }
        MappingKind::Unknown(_) => Err(ColorError::PaletteResolutionFailed.into()),
    }
}

fn include_component_clone(
    budget: &mut DecodeOwnerBudget,
    component: &DecodedComponentPlane,
) -> Result<()> {
    let padded =
        PaddedSamples::<SIMD_WIDTH>::padded_len(component.samples_f32.without_padding().len())
            .ok_or(ValidationError::ImageTooLarge)?;
    budget.include_elements::<f32>(padded)?;
    if let Some(integers) = &component.samples_i64 {
        budget.include_elements::<i64>(integers.len())?;
    }
    Ok(())
}

fn include_palette_component(
    budget: &mut DecodeOwnerBudget,
    component: &DecodedComponentPlane,
    bit_depth: u8,
) -> Result<()> {
    let sample_count = component.samples_f32.without_padding().len();
    let padded = PaddedSamples::<SIMD_WIDTH>::padded_len(sample_count)
        .ok_or(ValidationError::ImageTooLarge)?;
    budget.include_elements::<f32>(padded)?;
    if bit_depth > MAX_EXACT_F32_INTEGER_BITS {
        budget.include_elements::<i64>(sample_count)?;
    }
    Ok(())
}

fn try_clone_component(
    component: &DecodedComponentPlane,
    budget: &mut DecodeOwnerBudget,
) -> Result<DecodedComponentPlane> {
    let sample_count = component.samples_f32.without_padding().len();
    let mut container = PaddedSamples::<SIMD_WIDTH>::try_zeros(sample_count)
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    let planned_capacity = PaddedSamples::<SIMD_WIDTH>::padded_len(sample_count)
        .ok_or(ValidationError::ImageTooLarge)?;
    budget.include_capacity_overage::<f32>(planned_capacity, container.capacity())?;
    container[..sample_count].copy_from_slice(component.samples_f32.without_padding());
    let integer_container = component
        .samples_i64
        .as_ref()
        .map(|source| -> Result<Vec<i64>> {
            let mut cloned = Vec::new();
            try_reserve_decode_elements(&mut cloned, source.len())?;
            budget.include_capacity_overage::<i64>(source.len(), cloned.capacity())?;
            cloned.extend_from_slice(source);
            Ok(cloned)
        })
        .transpose()?;
    Ok(DecodedComponentPlane {
        samples_f32: container,
        samples_i64: integer_container,
        sample_format: SampleFormat {
            bits: component.sample_format.bits,
            signed: component.sample_format.signed,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::palette_index;

    #[test]
    fn palette_indices_reject_negative_samples_without_wrapping() {
        assert!(palette_index(-1.0).is_err());
        assert_eq!(palette_index(2.4).expect("valid palette index"), 2);
    }
}
