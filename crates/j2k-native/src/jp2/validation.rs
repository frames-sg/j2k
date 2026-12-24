// SPDX-License-Identifier: MIT OR Apache-2.0

//! JP2/JPH wrapper and codestream consistency validation.

use crate::error::{FormatError, Result};
use crate::headers::BitDepth;

use super::container::Jp2FileKind;
use super::Jp2BoxContents;

/// A JPH file holds an HTJ2K codestream and a JP2 file a Part 1 one, as
/// [`crate::j2c::codestream::MainHeaderSegments::is_htj2k`] tells them apart.
pub(super) fn validate_codestream_file_kind(
    file_kind: Jp2FileKind,
    header: &crate::j2c::MainHeader<'_>,
) -> Result<()> {
    match (file_kind, header.high_throughput) {
        (Jp2FileKind::Jph, false) | (Jp2FileKind::Jp2, true) => {
            Err(FormatError::InvalidFileType.into())
        }
        _ => Ok(()),
    }
}

pub(super) fn validate_image_header_matches_codestream(
    boxes: &Jp2BoxContents,
    header: &crate::j2c::MainHeader<'_>,
) -> Result<()> {
    let Some(image_header) = boxes.image_header else {
        return Err(FormatError::InvalidBox.into());
    };
    if image_header.width != header.grid.image_area_size().width
        || image_header.height != header.grid.image_area_size().height
    {
        return Err(FormatError::InvalidBox.into());
    }
    Ok(())
}

pub(super) fn validate_component_precision_metadata(
    boxes: &Jp2BoxContents,
    header: &crate::j2c::MainHeader<'_>,
) -> Result<()> {
    let Some(image_header) = boxes.image_header else {
        return Err(FormatError::InvalidBox.into());
    };
    let codestream_count = header.components.len();
    if codestream_count != usize::from(image_header.component_count) {
        return Err(FormatError::InvalidBox.into());
    }

    if let Some(descriptor) = image_header.depth {
        if !boxes.bits_per_component.is_empty() {
            return Err(FormatError::InvalidBox.into());
        }
        for component in &header.components {
            let component = BitDepth {
                bits: component.siz.depth.bits,
                signed: component.siz.depth.signed,
            };
            if component != descriptor {
                return Err(FormatError::InvalidBox.into());
            }
        }
    } else {
        if boxes.bits_per_component.len() != usize::from(image_header.component_count) {
            return Err(FormatError::InvalidBox.into());
        }
        for (component, descriptor) in header.components.iter().zip(&boxes.bits_per_component) {
            let component = BitDepth {
                bits: component.siz.depth.bits,
                signed: component.siz.depth.signed,
            };
            if component != *descriptor {
                return Err(FormatError::InvalidBox.into());
            }
        }
    }

    Ok(())
}
