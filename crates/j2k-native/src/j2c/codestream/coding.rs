// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::{
    CodeBlockStyle, CodingStyleComponent, CodingStyleDefault, CodingStyleFlags,
    CodingStyleParameters, ProgressionOrder, WaveletTransform,
};
use crate::error::{MarkerError, Result};
use crate::reader::BitReader;
use crate::try_reserve_decode_elements;

/// Quality layers a decode accepts. Table A.14 allows 65,535; layer records
/// count against the decode's memory budget, and layer indices are `u8`.
/// JJ2000 files stored in DICOM have 33.
pub(crate) const MAX_LAYER_COUNT: u8 = u8::MAX;
const MAX_RESOLUTION_COUNT: u8 = 32;
const MAX_PRECINCT_EXPONENT: u8 = 31;
/// Code-block width and height exponents are at most 10, and their sum is at
/// most 12 (Table A.18).
const MAX_CODE_BLOCK_EXPONENT: u8 = 10;
const MAX_CODE_BLOCK_AREA_EXPONENT: u8 = 12;

/// Whether code-block width and height exponents (`xcb + 2`, `ycb + 2`) lie
/// within Table A.18, as COD and COC parsing requires.
pub(crate) fn code_block_exponents_are_valid(width: u16, height: u16) -> bool {
    width <= u16::from(MAX_CODE_BLOCK_EXPONENT)
        && height <= u16::from(MAX_CODE_BLOCK_EXPONENT)
        && width + height <= u16::from(MAX_CODE_BLOCK_AREA_EXPONENT)
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "the stable codec boundary borrows shared Copy metadata used across nested calls"
)]
fn coding_style_parameters(
    reader: &mut BitReader<'_>,
    coding_style: &CodingStyleFlags,
    marker: &'static str,
) -> Result<CodingStyleParameters> {
    let num_decomposition_levels = reader
        .read_byte()
        .ok_or(MarkerError::ParseFailure(marker))?;

    if num_decomposition_levels > MAX_RESOLUTION_COUNT {
        return Err(MarkerError::ParseFailure(marker).into());
    }

    let num_resolution_levels = num_decomposition_levels
        .checked_add(1)
        .ok_or(MarkerError::ParseFailure(marker))?;
    let code_block_width = reader
        .read_byte()
        .and_then(|value| value.checked_add(2))
        .ok_or(MarkerError::ParseFailure(marker))?;
    let code_block_height = reader
        .read_byte()
        .and_then(|value| value.checked_add(2))
        .ok_or(MarkerError::ParseFailure(marker))?;
    if code_block_width > MAX_CODE_BLOCK_EXPONENT
        || code_block_height > MAX_CODE_BLOCK_EXPONENT
        || code_block_width + code_block_height > MAX_CODE_BLOCK_AREA_EXPONENT
    {
        return Err(MarkerError::ParseFailure(marker).into());
    }
    let code_block_style = CodeBlockStyle::from_u8(
        reader
            .read_byte()
            .ok_or(MarkerError::ParseFailure(marker))?,
    );
    let transformation = WaveletTransform::from_u8(
        reader
            .read_byte()
            .ok_or(MarkerError::ParseFailure(marker))?,
    )
    .map_err(|_| MarkerError::ParseFailure(marker))?;

    let mut precinct_exponents = Vec::new();
    try_reserve_decode_elements(&mut precinct_exponents, usize::from(num_resolution_levels))?;
    if coding_style.has_precincts() {
        // "Entropy coder with precincts defined below."
        for resolution in 0..num_resolution_levels {
            // Table A.21.
            let precinct_size = reader
                .read_byte()
                .ok_or(MarkerError::ParseFailure(marker))?;
            let width_exp = precinct_size & 0xF;
            let height_exp = precinct_size >> 4;

            if width_exp > MAX_PRECINCT_EXPONENT || height_exp > MAX_PRECINCT_EXPONENT {
                return Err(MarkerError::ParseFailure(marker).into());
            }
            // An exponent of 0 is allowed only at the lowest resolution
            // level: above it, B-17 and B-18 use PPx - 1 and PPy - 1.
            if resolution > 0 && (width_exp == 0 || height_exp == 0) {
                return Err(MarkerError::ParseFailure(marker).into());
            }

            precinct_exponents.push((width_exp, height_exp));
        }
    } else {
        // "Entropy coder, precincts with PPx = 15 and PPy = 15"
        for _ in 0..num_resolution_levels {
            precinct_exponents.push((15, 15));
        }
    }

    Ok(CodingStyleParameters {
        num_decomposition_levels,
        num_resolution_levels,
        code_block_width,
        code_block_height,
        code_block_style,
        transformation,
        precinct_exponents,
    })
}

/// COD marker (A.6.1).
pub(crate) fn cod_marker(reader: &mut BitReader<'_>) -> Result<CodingStyleDefault> {
    // Length.
    let _ = reader.read_u16().ok_or(MarkerError::ParseFailure("COD"))?;

    let coding_style_flags =
        CodingStyleFlags::from_u8(reader.read_byte().ok_or(MarkerError::ParseFailure("COD"))?);
    let progression_order =
        ProgressionOrder::from_u8(reader.read_byte().ok_or(MarkerError::ParseFailure("COD"))?)
            .map_err(|_| MarkerError::ParseFailure("COD"))?;

    let num_layers = reader.read_u16().ok_or(MarkerError::ParseFailure("COD"))?;

    if num_layers == 0 || num_layers > u16::from(MAX_LAYER_COUNT) {
        return Err(MarkerError::ParseFailure("COD").into());
    }

    let mct = reader.read_byte().ok_or(MarkerError::ParseFailure("COD"))? == 1;

    let coding_style_parameters = coding_style_parameters(reader, &coding_style_flags, "COD")?;

    Ok(CodingStyleDefault {
        progression_order,
        num_layers: u8::try_from(num_layers).map_err(|_| MarkerError::ParseFailure("COD"))?,
        mct,
        component_parameters: CodingStyleComponent {
            flags: coding_style_flags,
            parameters: coding_style_parameters,
        },
    })
}

/// COC marker (A.6.2).
pub(crate) fn coc_marker(
    reader: &mut BitReader<'_>,
    csiz: u16,
) -> Result<(u16, CodingStyleComponent)> {
    // Length.
    let _ = reader.read_u16().ok_or(MarkerError::ParseFailure("COC"))?;

    let component_index = super::progression::read_component_index(reader, csiz)
        .ok_or(MarkerError::ParseFailure("COC"))?;
    let coding_style =
        CodingStyleFlags::from_u8(reader.read_byte().ok_or(MarkerError::ParseFailure("COC"))?);

    let parameters = coding_style_parameters(reader, &coding_style, "COC")?;

    let coc = CodingStyleComponent {
        flags: coding_style,
        parameters,
    };

    Ok((component_index, coc))
}
