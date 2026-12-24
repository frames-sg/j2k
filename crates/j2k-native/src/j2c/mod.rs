mod allocation;
pub(crate) mod bitplane;
pub(crate) mod bitplane_encode;
pub(crate) mod block;
pub(crate) mod build;
pub(crate) mod capabilities;
pub(crate) mod codestream;
pub(crate) mod codestream_write;
pub(crate) mod coefficient_view;
mod completeness;
mod decode;
#[cfg(all(test, feature = "parallel"))]
pub(crate) use decode::MIN_BAND_WORK;
#[cfg(test)]
pub(crate) use decode::{keeping_wide_samples, with_integer_lanes};
pub(crate) mod encode;
pub(crate) mod fdwt;
pub(crate) mod forward_mct;
pub(crate) mod ht;
pub(crate) mod ht_block_decode;
pub(crate) mod ht_block_encode;
pub(crate) mod ht_tables;
pub(crate) mod idwt;
pub(crate) mod mct;
mod mq;
pub(crate) mod packet_encode;
mod partial;
mod progression;
pub(crate) mod quantize;
pub(crate) mod recode;
mod reversible_range;
mod roi;
mod segment;
mod tag_tree;
pub(crate) mod tag_tree_encode;
mod tile;
pub(crate) mod transform;
pub(crate) mod wavelets;
mod work;

#[cfg(test)]
pub(crate) use tile::{reset_tile_parse_calls, tile_parse_calls};

use alloc::vec::Vec;

use super::jp2::colr::{ColourSpace, EnumeratedColour, KeptColourSpecification};
use super::jp2::Jp2BoxContents;
use crate::error::{FormatError, MarkerError, Result};
use crate::image::{ImageProperties, ImageSource};
use crate::j2c::codestream::markers;
use crate::measures::SampleFormat;
use crate::reader::BitCursor;
use crate::{resolve_alpha_and_color_space, DecodeSettings, Image};

use crate::math::{PaddedSamples, SIMD_WIDTH};
pub(crate) use codestream::MainHeader;
pub(crate) use completeness::codestream_completeness;
pub use completeness::CodestreamCompleteness;
#[cfg(test)]
pub(crate) use decode::decode_with_capacity_retry as decode;
#[cfg(any(test, feature = "std"))]
pub(crate) use decode::is_capacity_error;
#[cfg(test)]
pub(crate) use decode::should_decode_classic_sub_band_in_parallel;
pub(crate) use decode::{
    build_component_grid_color_plan, build_direct_color_plan, build_direct_grayscale_plan,
    decode_preparsed_with_capacity_retry as decode_preparsed,
    decode_rows_with_capacity_retry as decode_rows, full_decode_planes_floor, image_streams_rows,
    prepare_region_tiles, region_rows_plan, BlocksInFileRequest, ReferencedLayout,
};
pub use decode::{CpuDecodeParallelism, DecoderContext, DecoderWorkspace, DecoderWorkspaceStats};
pub use recode::Reversible53CoefficientImage;
pub(crate) use reversible_range::{reversible_transforms_fit_f32, PLAN_TRANSFORMS_NOT_EXACT};
pub(crate) use roi::output_grid_offset;
#[cfg(feature = "std")]
pub(crate) use segment::directory::PacketDirectory;
pub(crate) use segment::MAX_BITPLANE_COUNT;
pub(crate) use tile::{
    max_reduction_levels_with_control, validate_region_bitmap_layout, ParsedTiles,
};

/// What opening a codestream gives.
pub(crate) struct OpenedCodestream<'a> {
    pub(crate) main_header: MainHeader<'a>,
    /// Everything from the first tile-part on.
    pub(crate) tile_part_bytes: &'a [u8],
}

/// Segment containing classic coding pass `pass_idx` in selective-bypass mode.
/// The first ten passes share one. From there on two raw passes and a cleanup
/// pass take turns (T.800 Table D.9).
pub(crate) fn bypass_segment_index(pass_idx: u8) -> u8 {
    match pass_idx.checked_sub(10) {
        None => 0,
        Some(pass) => 1 + pass / 3 * 2 + u8::from(pass % 3 == 2),
    }
}

#[cfg(test)]
pub(crate) use j2k_types::MAX_F32_EXACT_REVERSIBLE_SAMPLE_BIT_DEPTH as MAX_F32_EXACT_REVERSIBLE_PRECISION;
/// The deepest sample precision at which reversible coding may run in `f32`,
/// the deepest samples an `f32` plane holds as whole numbers, and whether
/// reversible coding of a precision needs integers. They live in `j2k-types`,
/// with the reasoning, so the `j2k` facade routes on the same numbers;
/// `tests/reversible_exactness.rs` holds the reversible limit in place from
/// both sides.
pub(crate) use j2k_types::{
    reversible_coding_needs_integers, MAX_F32_PLANE_SAMPLE_BIT_DEPTH as MAX_F32_PLANE_PRECISION,
};

/// The decoded plane of one component.
#[derive(Debug)]
pub(crate) struct DecodedComponentPlane {
    pub(crate) samples_f32: PaddedSamples<{ SIMD_WIDTH }>,
    /// Present if the component was decoded with integers.
    pub(crate) samples_i64: Option<Vec<i64>>,
    pub(crate) sample_format: SampleFormat,
}

j2k_types::assert_move_only!(DecodedComponentPlane);

pub(crate) fn parse<'a>(
    stream: &'a [u8],
    settings: &DecodeSettings,
    exact_reduction_levels: Option<u8>,
) -> Result<Image<'a>> {
    parse_with_retained_baseline(stream, settings, 0, exact_reduction_levels)
}

pub(crate) fn parse_with_retained_baseline<'a>(
    stream: &'a [u8],
    settings: &DecodeSettings,
    retained_baseline_bytes: usize,
    exact_reduction_levels: Option<u8>,
) -> Result<Image<'a>> {
    parse_with_control(
        stream,
        settings,
        retained_baseline_bytes,
        exact_reduction_levels,
        &crate::DecodeOperationControl::default(),
    )
}

pub(crate) fn parse_with_control<'a>(
    stream: &'a [u8],
    settings: &DecodeSettings,
    retained_baseline_bytes: usize,
    exact_reduction_levels: Option<u8>,
    control: &crate::DecodeOperationControl,
) -> Result<Image<'a>> {
    control.check()?;
    let mut strict_settings = *settings;
    strict_settings.strict = true;
    let parsed_codestream = open_codestream_with_control(
        stream,
        &strict_settings,
        retained_baseline_bytes,
        exact_reduction_levels,
        control,
    )?;
    let main_header = &parsed_codestream.main_header;
    // Raw codestreams do not carry JP2 channel definitions. Keep the
    // conventional grayscale/RGB assumptions for 1- and 3-component images,
    // but preserve two-component data as independent channels instead of
    // forcing it through grayscale validation.
    let (cs, enumerated_value) = match main_header.components.len() {
        1 => (
            ColourSpace::Enumerated(EnumeratedColour::Greyscale),
            Some(17),
        ),
        2 => (ColourSpace::Unknown, None),
        _ => (ColourSpace::Enumerated(EnumeratedColour::Srgb), Some(16)),
    };

    let color_specification = KeptColourSpecification {
        method: u8::from(enumerated_value.is_some()),
        enumerated_space: enumerated_value,
        colour_space: cs,
    };
    let boxes = Jp2BoxContents::try_with_synthetic_color_specification(
        main_header,
        color_specification,
        retained_baseline_bytes,
    )?;

    let mut color = resolve_alpha_and_color_space(
        &boxes,
        &parsed_codestream.main_header,
        &strict_settings,
        retained_baseline_bytes,
        false,
    )?;
    color.used_lenient_metadata_recovery = false;
    let properties = ImageProperties::new(boxes, *settings, color);
    if retained_baseline_bytes == 0 {
        Image::from_parsed_parts(
            ImageSource::new(stream, parsed_codestream.tile_part_bytes),
            parsed_codestream.main_header,
            properties,
        )
    } else {
        Image::from_parsed_parts_with_retained_baseline(
            ImageSource::new(stream, parsed_codestream.tile_part_bytes),
            parsed_codestream.main_header,
            properties,
            retained_baseline_bytes,
        )
    }
}

#[cfg(test)]
pub(crate) fn open_codestream<'a>(
    stream: &'a [u8],
    settings: &DecodeSettings,
) -> Result<OpenedCodestream<'a>> {
    open_codestream_with_retained_baseline(stream, settings, 0, None)
}

#[cfg(test)]
pub(crate) fn open_codestream_with_retained_baseline<'a>(
    stream: &'a [u8],
    settings: &DecodeSettings,
    retained_baseline_bytes: usize,
    exact_reduction_levels: Option<u8>,
) -> Result<OpenedCodestream<'a>> {
    open_codestream_with_control(
        stream,
        settings,
        retained_baseline_bytes,
        exact_reduction_levels,
        &crate::DecodeOperationControl::default(),
    )
}

pub(crate) fn open_codestream_with_control<'a>(
    stream: &'a [u8],
    settings: &DecodeSettings,
    retained_baseline_bytes: usize,
    exact_reduction_levels: Option<u8>,
    control: &crate::DecodeOperationControl,
) -> Result<OpenedCodestream<'a>> {
    control.check()?;
    let mut reader = BitCursor::with_stop_flag(stream, control.cancellation());

    if settings.partial_codestream && !partial::header_is_present(stream, 2, markers::SOT) {
        // A partial codestream needs its main header in full.
        return Err(FormatError::TruncatedAt {
            offset: stream.len(),
            segment: "codestream main header",
        }
        .into());
    }
    let marker = reader.take_marker()?;
    if marker != markers::SOC {
        return Err(MarkerError::Expected("SOC").into());
    }

    let mut main_header =
        codestream::read_header(&mut reader, settings, retained_baseline_bytes, None)?;
    let code_stream_data = reader
        .remaining_bytes()
        .ok_or(FormatError::MissingCodestream)?;

    if let Some(levels) = exact_reduction_levels {
        // Tile coding overrides can lengthen the main defaults. Inspect their
        // effective ladders only when the main header cannot admit the request.
        let main_maximum = main_header
            .components
            .iter()
            .map(codestream::ComponentParameters::decomposition_levels)
            .min()
            .ok_or(crate::ValidationError::InvalidComponentMetadata)?;
        if levels > main_maximum {
            let retained = retained_baseline_bytes
                .checked_add(codestream::allocation::retained_header_bytes(&main_header)?)
                .ok_or(crate::ValidationError::ImageTooLarge)?;
            if levels
                > max_reduction_levels_with_control(
                    code_stream_data,
                    &main_header,
                    retained,
                    control,
                )?
            {
                return Err(crate::DecodingError::UnsupportedFeature(
                    "requested reduction exceeds the codestream resolution ladder",
                )
                .into());
            }
        }
        codestream::apply_reduction_to_size(&mut main_header.grid, levels)?;
        main_header.omitted_resolutions = levels;
    }

    Ok(OpenedCodestream {
        main_header,
        tile_part_bytes: code_stream_data,
    })
}
