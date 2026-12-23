// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_native::EncodeError;

use super::batch::htj2k97_codeblock_options;
use super::native_rules::{validate_encode_options, validate_image_options};
use super::{
    map_encode_error, DctToWaveletStageAccelerator, JpegDctComponent, JpegToHtj2kCoefficientPath,
    JpegToHtj2kError, JpegToHtj2kOptions,
};
use crate::allocation::{
    checked_add_allocation_bytes, checked_allocation_bytes, try_vec_with_capacity,
};
use crate::htj2k97_codeblock_oracle::validate_htj2k97_levels;
use crate::{validate_htj2k97_codeblock_options, Htj2k97CodeBlockOptionsError};

/// Reject options before any JPEG is read: the transcoder's own limits, then
/// the native encoder's rules every coefficient route applies.
pub(super) fn validate_transcode_options(
    options: &JpegToHtj2kOptions,
) -> Result<(), JpegToHtj2kError> {
    validate_transcoder_limits(options)?;
    validate_encode_options(&options.encode_options)?;
    if is_irreversible_97(options) {
        validate_htj2k97_codeblock_options(htj2k97_codeblock_options(&options.encode_options))
            .map_err(htj2k97_codeblock_options_error)?;
    }
    Ok(())
}

/// Reject, before any transform, what the native encoder would refuse for
/// this image on every coefficient route: a requested sampling other than
/// the JPEG's, an explicit tile that is not one whole-image tile of
/// unit-sampled components, and 9/7 steps that need more bitplanes than an
/// HTJ2K code-block carries at the image's decomposition depth.
pub(super) fn validate_image_encode_options(
    options: &JpegToHtj2kOptions,
    width: u32,
    height: u32,
    sampling: &[(u8, u8)],
    decomposition_levels: u8,
) -> Result<(), JpegToHtj2kError> {
    validate_image_options(
        &options.encode_options,
        width,
        height,
        sampling,
        decomposition_levels,
    )?;
    if is_irreversible_97(options) {
        validate_htj2k97_levels(
            htj2k97_codeblock_options(&options.encode_options),
            decomposition_levels,
        )
        .map_err(htj2k97_codeblock_options_error)?;
    }
    Ok(())
}

/// The native encoder refuses 9/7 code-block options outside the shared
/// validator's limits as invalid input; every path reports them that way.
pub(super) fn htj2k97_codeblock_options_error(
    error: Htj2k97CodeBlockOptionsError,
) -> JpegToHtj2kError {
    map_encode_error(EncodeError::InvalidInput {
        what: error.reason(),
    })
}

fn is_irreversible_97(options: &JpegToHtj2kOptions) -> bool {
    matches!(
        options.coefficient_path,
        JpegToHtj2kCoefficientPath::FloatDirectLinear97
    )
}

fn validate_transcoder_limits(options: &JpegToHtj2kOptions) -> Result<(), JpegToHtj2kError> {
    validate_option_allocation(options)?;
    if !options.encode_options.use_ht_block_coding {
        return Err(JpegToHtj2kError::Unsupported(
            "jpeg_to_htj2k requires HT block coding",
        ));
    }
    if options.encode_options.use_mct {
        return Err(JpegToHtj2kError::Unsupported(
            "jpeg_to_htj2k requires use_mct=false because JPEG components stay in native color space",
        ));
    }

    match (options.coefficient_path, options.encode_options.reversible) {
        (
            JpegToHtj2kCoefficientPath::IntegerDirect53
            | JpegToHtj2kCoefficientPath::FloatDirectLinear53,
            true,
        )
        | (JpegToHtj2kCoefficientPath::FloatDirectLinear97, false) => Ok(()),
        (
            JpegToHtj2kCoefficientPath::IntegerDirect53
            | JpegToHtj2kCoefficientPath::FloatDirectLinear53,
            false,
        ) => Err(JpegToHtj2kError::Unsupported(
            "5/3 coefficient path requires reversible HTJ2K encode",
        )),
        (JpegToHtj2kCoefficientPath::FloatDirectLinear97, true) => {
            Err(JpegToHtj2kError::Unsupported(
                "9/7 coefficient path requires irreversible HTJ2K encode",
            ))
        }
    }
}

/// Let an explicitly requested accelerator refuse a 9/7 precision it cannot
/// compute (binary64 is CPU-only) instead of silently running on the CPU.
pub(super) fn check_accelerator_precision(
    options: &JpegToHtj2kOptions,
    accelerator: &impl DctToWaveletStageAccelerator,
) -> Result<(), JpegToHtj2kError> {
    if matches!(
        options.coefficient_path,
        JpegToHtj2kCoefficientPath::FloatDirectLinear97
    ) {
        accelerator
            .check_dwt97_precision(options.precision)
            .map_err(JpegToHtj2kError::Accelerator)?;
    }
    Ok(())
}

fn validate_option_allocation(options: &JpegToHtj2kOptions) -> Result<(), JpegToHtj2kError> {
    let quality_bytes =
        checked_allocation_bytes::<u64>(options.encode_options.quality_layer_byte_targets.len())?;
    let sampling_bytes = checked_allocation_bytes::<(u8, u8)>(
        options
            .encode_options
            .component_sampling
            .as_ref()
            .map_or(0, Vec::len),
    )?;
    let precinct_bytes =
        checked_allocation_bytes::<(u8, u8)>(options.encode_options.precinct_exponents.len())?;
    let option_bytes = checked_add_allocation_bytes(quality_bytes, sampling_bytes)?;
    checked_add_allocation_bytes(option_bytes, precinct_bytes)?;
    Ok(())
}

pub(super) fn validate_component_block_grid(
    component: &JpegDctComponent,
) -> Result<(), JpegToHtj2kError> {
    let block_cols = component.block_cols as usize;
    let block_rows = component.block_rows as usize;
    let expected_blocks =
        block_cols
            .checked_mul(block_rows)
            .ok_or(JpegToHtj2kError::Validation(
                "component block grid overflow",
            ))?;
    if component.dequantized_blocks.len() != expected_blocks {
        return Err(JpegToHtj2kError::Validation(
            "component block count does not match block grid",
        ));
    }

    Ok(())
}

pub(super) fn decomposition_levels_for_components(
    components: &[JpegDctComponent],
    requested_levels: u8,
) -> Result<u8, JpegToHtj2kError> {
    if requested_levels == 0 {
        return Err(JpegToHtj2kError::Unsupported(
            "jpeg_to_htj2k requires at least one decomposition level",
        ));
    }

    let available_levels = components
        .iter()
        .map(|component| available_decomposition_levels(component.width, component.height))
        .min()
        .ok_or(JpegToHtj2kError::Unsupported("missing JPEG components"))?;
    let decomposition_levels = requested_levels.min(available_levels);
    if decomposition_levels == 0 {
        return Err(JpegToHtj2kError::Unsupported(
            "component dimensions are too small for a DWT decomposition",
        ));
    }

    Ok(decomposition_levels)
}

/// How often the shorter side can be halved until it is 1. 0 if a side is 0.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the logarithm is less than 32"
)]
pub(super) fn available_decomposition_levels(width: u32, height: u32) -> u8 {
    width.min(height).checked_ilog2().unwrap_or(0) as u8
}

pub(super) fn component_sampling_for_jpeg(
    components: &[JpegDctComponent],
    reference_width: u32,
    reference_height: u32,
) -> Result<Vec<(u8, u8)>, JpegToHtj2kError> {
    let max_h = components
        .iter()
        .map(|component| component.h_samp)
        .max()
        .ok_or(JpegToHtj2kError::Unsupported("missing JPEG components"))?;
    let max_v = components
        .iter()
        .map(|component| component.v_samp)
        .max()
        .ok_or(JpegToHtj2kError::Unsupported("missing JPEG components"))?;

    let mut sampling = try_vec_with_capacity(components.len())?;
    for component in components {
        if component.h_samp == 0 || component.v_samp == 0 {
            return Err(JpegToHtj2kError::Unsupported(
                "JPEG component sampling factors must be non-zero",
            ));
        }
        if max_h % component.h_samp != 0 || max_v % component.v_samp != 0 {
            return Err(JpegToHtj2kError::Unsupported(
                "fractional JPEG component sampling is not supported",
            ));
        }

        let x_rsiz = max_h / component.h_samp;
        let y_rsiz = max_v / component.v_samp;
        let expected_width = reference_width.div_ceil(u32::from(x_rsiz));
        let expected_height = reference_height.div_ceil(u32::from(y_rsiz));
        if component.width != expected_width || component.height != expected_height {
            return Err(JpegToHtj2kError::Unsupported(
                "JPEG component dimensions do not match derived SIZ sampling",
            ));
        }
        sampling.push((x_rsiz, y_rsiz));
    }
    Ok(sampling)
}
