// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{DecodeSettings, J2kError};
use j2k_core::{Colorspace, Downscale, Info};

pub(crate) use j2k_native::{Bitmap, ColorSpace, DecodedComponents, Image, RawBitmap};

pub(crate) fn image(
    bytes: &[u8],
    settings: DecodeSettings,
    target_resolution: Option<(u32, u32)>,
) -> Result<Image<'_>, J2kError> {
    Image::new(bytes, &settings.to_native(target_resolution))
        .map_err(J2kError::from_native_decode_error)
}

pub(crate) fn image_with_reduction(
    bytes: &[u8],
    settings: DecodeSettings,
    reduction_levels: u8,
) -> Result<Image<'_>, J2kError> {
    Image::new_with_reduction(bytes, &settings.to_native(None), reduction_levels)
        .map_err(J2kError::from_native_decode_error)
}

pub(crate) fn image_for_operation<'a>(
    bytes: &'a [u8],
    settings: DecodeSettings,
    reduction_levels: u8,
    retained_bytes: usize,
    control: Option<&crate::J2kDecodeControl>,
) -> Result<Image<'a>, J2kError> {
    let native = control.map_or_else(j2k_native::DecodeOperationControl::default, |control| {
        control.to_native()
    });
    Image::new_with_operation_control(
        bytes,
        &settings.to_native(None),
        reduction_levels,
        retained_bytes,
        &native,
    )
    .map_err(|error| {
        control.map_or_else(
            || J2kError::from_native_decode_error(error),
            |control| control.native_error(error),
        )
    })
}

/// Build the image for a power-of-two [`Downscale`] request.
///
/// Every halving must come from the codestream's resolution ladder. A request
/// deeper than the shortest component ladder is rejected rather than clamped,
/// because a clamped image would leave callers cropping a larger reduction.
pub(crate) fn image_at_scale(
    bytes: &[u8],
    settings: DecodeSettings,
    scale: Downscale,
) -> Result<Image<'_>, J2kError> {
    let levels = u8::try_from(scale.denominator().trailing_zeros())
        .map_err(|_| J2kError::internal_backend("downscale level count overflow"))?;
    if levels == 0 {
        return image(bytes, settings, None);
    }
    image_with_reduction(bytes, settings, levels)
}

pub(crate) fn inspect_info(bytes: &[u8]) -> Result<Info, J2kError> {
    let image = image(bytes, DecodeSettings::strict(), None)?;
    Ok(inspect_info_from_image(&image))
}

/// The summary of `image`, a native image at full resolution, as the header
/// parser reports it: `dimensions` is the image area, not the smaller grid
/// decodes write when every component shares one sampling.
pub(crate) fn inspect_info_from_image(image: &Image<'_>) -> Info {
    let components = image.color_space().num_channels() + u16::from(image.has_alpha());
    Info {
        dimensions: image.image_area_size(),
        components,
        colorspace: map_colorspace(image.color_space()),
        bit_depth: image.original_bit_depth(),
        tile_layout: None,
        coded_unit_layout: None,
        restart_interval: None,
        resolution_levels: 1,
    }
}

pub(crate) fn map_colorspace(color_space: &ColorSpace) -> Colorspace {
    match color_space {
        ColorSpace::Gray => Colorspace::SGray,
        ColorSpace::RGB => Colorspace::Rgb,
        ColorSpace::CMYK => Colorspace::Cmyk,
        ColorSpace::Unknown { .. } | ColorSpace::Icc { .. } => Colorspace::IccTagged,
    }
}
