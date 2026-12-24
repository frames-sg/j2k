// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared fallible cloning for owned codestream metadata.

use alloc::vec::Vec;

use super::{ComponentCoding, ComponentQuantization, WaveletAndBlockParameters};
use crate::error::Result;
use crate::measures::SizeExponents;
use crate::try_reserve_decode_elements;

mod header;
pub(crate) use self::header::retained_header_bytes;

pub(crate) fn try_copy_vec<T: Copy>(source: &[T]) -> Result<Vec<T>> {
    let mut destination = Vec::new();
    try_reserve_decode_elements(&mut destination, source.len())?;
    destination.extend_from_slice(source);
    Ok(destination)
}

pub(crate) fn try_clone_coding_parameters(
    source: &WaveletAndBlockParameters,
) -> Result<WaveletAndBlockParameters> {
    Ok(WaveletAndBlockParameters {
        decomposition_levels: source.decomposition_levels,
        code_block_exponents: SizeExponents {
            width: source.code_block_exponents.width,
            height: source.code_block_exponents.height,
        },
        code_block_style: source.code_block_style,
        transformation: source.transformation,
        precinct_exponents: try_copy_vec(&source.precinct_exponents)?,
    })
}

pub(crate) fn try_clone_coding_style(source: &ComponentCoding) -> Result<ComponentCoding> {
    Ok(ComponentCoding {
        style: source.style,
        parameters: try_clone_coding_parameters(&source.parameters)?,
    })
}

pub(crate) fn try_clone_quantization_info(
    source: &ComponentQuantization,
) -> Result<ComponentQuantization> {
    Ok(ComponentQuantization {
        style: source.style,
        guard_bits: source.guard_bits,
        step_sizes: try_copy_vec(&source.step_sizes)?,
    })
}
