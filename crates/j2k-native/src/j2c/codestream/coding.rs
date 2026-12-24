// SPDX-License-Identifier: MIT OR Apache-2.0

//! What the decoder keeps of COD (T.800 A.6.1) and COC (A.6.2).

use alloc::vec::Vec;

use super::read::read_segment;
use super::{CodingDefaults, ComponentCoding, WaveletAndBlockParameters};
use crate::error::Result;
use crate::headers::segments::{Coc, Cod, CodingParameters, CodingStyle};
use crate::headers::View;
use crate::measures::SizeExponents;
use crate::reader::BitCursor;
use crate::try_reserve_decode_elements;

/// Read COD.
pub(crate) fn cod_marker(reader: &mut BitCursor<'_>) -> Result<CodingDefaults> {
    let cod = read_segment(reader, Cod::parse)?;
    Ok(CodingDefaults {
        progression_order: cod.progression,
        layer_count: cod.layers,
        multiple_component_transformation: cod.component_transformation,
        component_coding: owned_coding_style(cod.style, &cod.parameters)?,
    })
}

/// Read COC of an image with `csiz` components: the component and its style.
pub(crate) fn coc_marker(reader: &mut BitCursor<'_>, csiz: u16) -> Result<(u16, ComponentCoding)> {
    let coc = read_segment(reader, |bytes| Coc::parse(bytes, csiz))?;
    Ok((
        coc.component,
        owned_coding_style(coc.style, &coc.parameters)?,
    ))
}

fn owned_coding_style(
    flags: CodingStyle,
    parameters: &CodingParameters<'_>,
) -> Result<ComponentCoding> {
    let mut precinct_exponents = Vec::new();
    try_reserve_decode_elements(&mut precinct_exponents, parameters.precincts.len())?;
    precinct_exponents.extend(
        parameters
            .precincts
            .iter()
            .map(|precinct| (precinct.width_exponent, precinct.height_exponent)),
    );
    Ok(ComponentCoding {
        style: flags,
        parameters: WaveletAndBlockParameters {
            decomposition_levels: parameters.levels,
            code_block_exponents: SizeExponents {
                width: parameters.code_block_width_exponent,
                height: parameters.code_block_height_exponent,
            },
            code_block_style: parameters.code_block_style,
            transformation: parameters.transformation,
            precinct_exponents,
        },
    })
}
