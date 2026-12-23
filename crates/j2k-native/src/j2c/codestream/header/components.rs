// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fallible construction of per-component header metadata.

use alloc::vec::Vec;

use super::super::{
    allocation::{try_clone_coding_style, try_clone_quantization_info},
    CodingDefaults, ComponentCoding, ComponentParameters, ComponentQuantization, SizComponent,
    StepSize,
};
use super::allocation::{account_component_metadata_peak, HeaderMarkerBudget};
use crate::error::{Result, ValidationError};

pub(super) fn build_component_infos(
    siz_components: &[SizComponent],
    coding_overrides: &[Option<ComponentCoding>],
    quantization_overrides: &[Option<ComponentQuantization>],
    roi_shifts: &[Option<u8>],
    coding_default: &CodingDefaults,
    quantization_default: &ComponentQuantization,
    budget: &mut HeaderMarkerBudget,
) -> Result<Vec<ComponentParameters>> {
    let component_count = siz_components.len();
    if coding_overrides.len() != component_count
        || quantization_overrides.len() != component_count
        || roi_shifts.len() != component_count
    {
        return Err(ValidationError::InvalidComponentMetadata.into());
    }

    account_component_metadata_peak(
        siz_components,
        coding_overrides,
        quantization_overrides,
        coding_default,
        quantization_default,
        budget,
    )?;

    let mut components = Vec::new();
    crate::try_reserve_decode_elements(&mut components, component_count)?;
    budget
        .account_capacity_overage::<ComponentParameters>(component_count, components.capacity())?;

    for (idx, size_info) in siz_components.iter().copied().enumerate() {
        let coding_source = component_coding_source(coding_overrides[idx].as_ref(), coding_default);
        let mut coding_style = try_clone_coding_style(coding_source)?;
        budget.account_capacity_overage::<(u8, u8)>(
            coding_source.parameters.precinct_exponents.len(),
            coding_style.parameters.precinct_exponents.capacity(),
        )?;
        coding_style.style.0 |= coding_default.component_coding.style.0;

        let quantization_source = quantization_overrides[idx]
            .as_ref()
            .unwrap_or(quantization_default);
        let quantization_info = try_clone_quantization_info(quantization_source)?;
        budget.account_capacity_overage::<StepSize>(
            quantization_source.step_sizes.len(),
            quantization_info.step_sizes.capacity(),
        )?;

        components.push(ComponentParameters {
            siz: size_info,
            coding: coding_style,
            quantization: quantization_info,
            roi_shift: roi_shifts[idx].unwrap_or(0),
        });
    }

    Ok(components)
}

/// The coding style a component's parameters come from: its main-header COC,
/// or else COD (ITU-T T.800 A.6.2).
pub(super) fn component_coding_source<'s>(
    coding_override: Option<&'s ComponentCoding>,
    coding_default: &'s CodingDefaults,
) -> &'s ComponentCoding {
    coding_override.unwrap_or(&coding_default.component_coding)
}
