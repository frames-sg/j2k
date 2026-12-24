// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{allocation::checked_add_bytes, native_samples_equal, EncodeOptions};
use crate::measures::BlockCoder;
use crate::measures::SampleFormat;
use crate::{DecodeError, DecodeSettings, DecoderContext, EncodeError, EncodeResult, Image};

#[cfg(test)]
mod tests;

/// What the image in a codestream has to look like.
pub(super) struct OutputShape {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) components: u16,
    pub(super) bit_depth: u8,
    pub(super) signed: bool,
}

/// Decodes what the encoder has just written and compares it with what went in: the shape
/// always, the samples only if the coding is `reversible`.
///
/// `codestream_capacity` is the memory that the codestream takes while it is decoded. It
/// counts towards the memory limit of the decoder.
pub(super) fn check_own_output(
    codestream: &[u8],
    codestream_capacity: usize,
    pixels: &[u8],
    expected: &OutputShape,
    reversible: bool,
) -> EncodeResult<()> {
    let image = Image::new_with_retained_baseline(
        codestream,
        &DecodeSettings::default(),
        codestream_capacity,
    )
    .map_err(map_self_validation_decode_error)?;
    let image_bytes = image
        .retained_allocation_bytes()
        .map_err(map_self_validation_decode_error)?;
    let baseline = checked_add_bytes(
        codestream_capacity,
        image_bytes,
        "HTJ2K self-validation retained output and metadata",
    )?;
    let decoded = image
        .decode_native_with_context_and_retained_baseline(&mut DecoderContext::default(), baseline)
        .map_err(map_self_validation_decode_error)?;

    let same_shape = decoded.width == expected.width
        && decoded.height == expected.height
        && decoded.num_components == expected.components
        && decoded.bit_depth == expected.bit_depth
        && decoded.signed == expected.signed;
    if !same_shape {
        return Err(EncodeError::CodestreamValidation {
            detail: "the encoded image decodes to another size or sample format",
        });
    }
    if reversible && !native_samples_equal(pixels, &decoded.data, expected.bit_depth) {
        return Err(EncodeError::CodestreamValidation {
            detail: "the losslessly encoded image decodes to other samples",
        });
    }
    Ok(())
}

fn map_self_validation_decode_error(error: DecodeError) -> EncodeError {
    match error {
        DecodeError::AllocationTooLarge {
            what,
            requested,
            cap,
        } => EncodeError::AllocationTooLarge {
            what,
            requested,
            cap,
        },
        DecodeError::HostAllocationFailed { what, bytes } => {
            EncodeError::HostAllocationFailed { what, bytes }
        }
        _ => EncodeError::CodestreamValidation {
            detail: "the encoded image cannot be decoded",
        },
    }
}

pub(super) fn validate_reversible_i64_encode_options(
    options: &EncodeOptions,
    block_coding_mode: BlockCoder,
    component_sample_info: &[SampleFormat],
    component_sampling: &[(u8, u8)],
) -> Result<(), &'static str> {
    if !options.reversible {
        return Err("integer encode of samples deeper than 20 bits requires reversible 5/3 coding");
    }
    if !matches!(
        block_coding_mode,
        BlockCoder::Part1 | BlockCoder::HighThroughput
    ) {
        return Err("reversible encode of samples deeper than 20 bits requires classic J2K or HTJ2K block coding");
    }
    if !component_sample_info.is_empty() {
        return Err("reversible encode of samples deeper than 20 bits requires uniform raw-pixel component metadata");
    }
    if component_sampling
        .iter()
        .any(|sampling| *sampling != (1, 1))
    {
        return Err(
            "reversible encode of samples deeper than 20 bits requires full-resolution components",
        );
    }
    Ok(())
}
