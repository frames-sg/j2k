// SPDX-License-Identifier: MIT OR Apache-2.0

//! Retained main-header allocation accounting.

use super::super::{
    ComponentParameters, MainHeader, PpmHeaderStretch, ProgressionChange, SizComponent, StepSize,
};
use crate::error::{Result, ValidationError};
use crate::j2c::allocation::include_elements;
use crate::DEFAULT_MAX_DECODE_BYTES;
use core::mem::size_of;

pub(crate) fn retained_header_bytes(main_header: &MainHeader<'_>) -> Result<usize> {
    let mut bytes = size_of::<MainHeader<'static>>();
    include_elements::<SizComponent>(&mut bytes, main_header.grid.components.capacity())?;
    include_elements::<(u8, u8)>(
        &mut bytes,
        main_header
            .coding_defaults
            .component_coding
            .parameters
            .precinct_exponents
            .capacity(),
    )?;
    include_elements::<ComponentParameters>(&mut bytes, main_header.components.capacity())?;
    for component in &main_header.components {
        include_elements::<(u8, u8)>(
            &mut bytes,
            component.coding.parameters.precinct_exponents.capacity(),
        )?;
        include_elements::<StepSize>(&mut bytes, component.quantization.step_sizes.capacity())?;
    }
    include_elements::<ProgressionChange>(&mut bytes, main_header.progression_changes.capacity())?;
    include_elements::<u32>(&mut bytes, main_header.packet_lengths.capacity())?;
    include_elements::<PpmHeaderStretch<'_>>(&mut bytes, main_header.ppm_headers.capacity())?;
    if bytes > DEFAULT_MAX_DECODE_BYTES {
        return Err(ValidationError::ImageTooLarge.into());
    }
    Ok(bytes)
}
