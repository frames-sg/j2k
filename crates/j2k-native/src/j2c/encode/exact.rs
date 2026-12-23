// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{allocation::checked_add_bytes, native_samples_equal, EncodeOptions};
use crate::measures::BlockCoder;
use crate::measures::SampleFormat;
use crate::{DecodeError, DecodeSettings, DecoderContext, EncodeError, EncodeResult, Image};

#[cfg(test)]
mod tests;

#[expect(
    clippy::too_many_arguments,
    reason = "this codec boundary keeps geometry, state buffers, and validated options explicit without allocation or indirection"
)]
pub(super) fn validate_htj2k_codestream(
    codestream: &[u8],
    codestream_capacity: usize,
    pixels: &[u8],
    width: u32,
    height: u32,
    num_components: u16,
    bit_depth: u8,
    signed: bool,
    reversible: bool,
) -> EncodeResult<()> {
    let image = Image::new_with_retained_baseline(
        codestream,
        &DecodeSettings::default(),
        codestream_capacity,
    )
    .map_err(map_self_validation_decode_error)?;
    let retained_decode_baseline = checked_add_bytes(
        codestream_capacity,
        image
            .retained_allocation_bytes()
            .map_err(map_self_validation_decode_error)?,
        "HTJ2K self-validation retained output and metadata",
    )?;
    let mut decoder_context = DecoderContext::default();
    let decoded = image
        .decode_native_with_context_and_retained_baseline(
            &mut decoder_context,
            retained_decode_baseline,
        )
        .map_err(map_self_validation_decode_error)?;

    if decoded.width != width
        || decoded.height != height
        || decoded.bit_depth != bit_depth
        || decoded.signed != signed
        || decoded.num_components != num_components
    {
        return Err(EncodeError::CodestreamValidation {
            detail: "generated HTJ2K codestream failed self-validation",
        });
    }

    if reversible && !native_samples_equal(pixels, &decoded.data, bit_depth) {
        return Err(EncodeError::CodestreamValidation {
            detail: "generated HTJ2K codestream did not roundtrip",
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
            detail: "generated HTJ2K codestream failed self-validation",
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
