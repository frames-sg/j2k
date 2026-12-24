// SPDX-License-Identifier: MIT OR Apache-2.0

//! JPEG 2000 color metadata, conversion, packing, and decoded output values.

mod allocation;
#[cfg(test)]
mod boundary_tests;
pub(crate) mod convert;
mod icc;
mod metadata;
mod output_planes;
mod packing;
mod palette;
mod types;

pub(crate) use metadata::{
    resolve_alpha_and_color_space, unassociate_alpha, validate_and_reorder_channels, ResolvedColor,
};
pub(crate) use output_planes::native_component_plane_dimensions;
pub use output_planes::{
    ComponentPlane, ComponentPlaneParts, ComponentRowSink, DecodedComponents,
    DecodedComponentsParts, DecodedNativeComponents, DecodedNativeComponentsParts,
    IntegerComponentRows, NativeComponentPlane, NativeComponentPlaneParts,
};
pub use packing::pack_rgb8;
pub(crate) use packing::{
    interleave_and_convert_after_mct, interleave_and_convert_region,
    validate_interleaved_output_buffer,
};
pub(crate) use palette::resolve_palette_indices;
pub use types::{Bitmap, ColorSpace, RawBitmap};

use self::convert::{LabAxis, LabParameters};
use crate::j2c::DecodedComponentPlane;
use crate::jp2::colr::{self, CieLab, EnumeratedColour};
use crate::jp2::DecodedImage;
use crate::math::{dispatch, Level};
use crate::{ColorError, Result};

/// Convert `sYCC` and `CIELab` components in place: `sYCC` to RGB, and `CIELab`
/// to the sample scale of its ICC profile. Other colour spaces stay as they are.
pub(crate) fn convert_color_space(image: &mut DecodedImage<'_, '_>, bit_depth: u8) -> Result<()> {
    let specification = image.boxes.primary_color_specification();
    match specification.map(|specification| &specification.colour_space) {
        Some(colr::ColourSpace::Enumerated(EnumeratedColour::Sycc)) => {
            sycc_to_rgb(image.decoded_components, bit_depth)
        }
        Some(colr::ColourSpace::Enumerated(EnumeratedColour::CieLab(lab))) => {
            cielab_to_icc(image.decoded_components, bit_depth, lab)
        }
        _ => Ok(()),
    }
}

fn sycc_to_rgb(components: &mut [DecodedComponentPlane], bit_depth: u8) -> Result<()> {
    convert_first_three(
        components,
        ColorError::SyccConversionFailed,
        |planes, _| dispatch!(Level::new(), simd => convert::rgb_from_sycc(simd, planes, bit_depth)),
    )
}

pub(crate) fn cielab_to_icc(
    components: &mut [DecodedComponentPlane],
    bit_depth: u8,
    lab: &CieLab,
) -> Result<()> {
    let axis = |range, offset| LabAxis { range, offset };
    let parameters = LabParameters {
        l: axis(lab.range_l, lab.offset_l),
        a: axis(lab.range_a, lab.offset_a),
        b: axis(lab.range_b, lab.offset_b),
    };
    convert_first_three(
        components,
        ColorError::LabConversionFailed,
        |planes, depths| {
            dispatch!(Level::new(), simd => {
                convert::icc_from_lab(simd, planes, parameters, depths, bit_depth)
            })
        },
    )
}

/// Replace the samples of the first three components with what `conversion`
/// makes of them, given their bit depths.
fn convert_first_three(
    components: &mut [DecodedComponentPlane],
    failure: ColorError,
    conversion: impl FnOnce([&mut [f32]; 3], [u8; 3]) -> core::result::Result<(), convert::Error>,
) -> Result<()> {
    let three = components.first_chunk_mut::<3>().ok_or(failure)?;
    let depths = three
        .each_ref()
        .map(|component| component.sample_format.bits);
    let planes = three
        .each_mut()
        .map(|component| &mut component.samples_f32[..]);
    conversion(planes, depths).map_err(|_| failure)?;
    for component in three {
        // The exact integers are those from before the conversion.
        component.samples_i64 = None;
    }
    Ok(())
}

#[cfg(test)]
use crate::jp2::Jp2BoxContents;
#[cfg(test)]
use alloc::vec::Vec;
