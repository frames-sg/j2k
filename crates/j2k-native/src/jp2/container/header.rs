// SPDX-License-Identifier: MIT OR Apache-2.0

//! JP2 header child traversal and recoverable optional-metadata parsing.

use crate::error::{FormatError, Result};
use crate::headers::boxes::{BitsPerComponent, ImageHeader};
use crate::reader::BitCursor;

use super::{read_recoverable_metadata_box, Jp2FileKind};
use crate::jp2::allocation;
use crate::jp2::cdef;
use crate::jp2::cmap;
use crate::jp2::colr;
use crate::jp2::metadata::Jp2BoxContents;
use crate::jp2::pclr;
use crate::jp2::r#box::BoxType;

pub(super) struct ParsedJp2Header {
    pub(super) boxes: Jp2BoxContents,
    pub(super) used_lenient_metadata_recovery: bool,
}

#[cfg(test)]
pub(in crate::jp2) fn parse_jp2_header_box(
    data: &[u8],
    strict: bool,
    retained_baseline_bytes: usize,
) -> Result<Jp2BoxContents> {
    Ok(parse_jp2_header_box_tracked(
        data,
        strict,
        retained_baseline_bytes,
        Jp2FileKind::Jp2,
        &crate::DecodeOperationControl::default(),
    )?
    .boxes)
}

pub(super) fn parse_jp2_header_box_tracked(
    data: &[u8],
    strict: bool,
    retained_baseline_bytes: usize,
    file_kind: Jp2FileKind,
    control: &crate::DecodeOperationControl,
) -> Result<ParsedJp2Header> {
    let (color_spec_count, mut used_lenient_metadata_recovery) =
        count_color_specification_boxes(data, strict, control)?;
    let mut budget = allocation::Jp2AllocationBudget::from_live_bytes(retained_baseline_bytes)?;
    let mut boxes = Jp2BoxContents {
        colour_specifications: budget.try_vec(color_spec_count, "JP2 COLR metadata")?,
        ..Jp2BoxContents::default()
    };
    let mut saw_image_header = false;
    let mut reader = BitCursor::with_stop_flag(data, control.cancellation());

    while !reader.all_read() {
        let Some(child_box) = read_recoverable_metadata_box(
            &mut reader,
            strict,
            &mut used_lenient_metadata_recovery,
        )?
        else {
            break;
        };
        match child_box.kind {
            BoxType::IMAGE_HEADER => {
                if saw_image_header {
                    return Err(FormatError::InvalidBox.into());
                }
                boxes.image_header = Some(ImageHeader::parse(child_box.contents)?);
                saw_image_header = true;
            }
            BoxType::BITS_PER_COMPONENT => {
                let depths = BitsPerComponent::parse(child_box.contents)?.depths;
                let parsed = budget.try_copy_view(depths, "JP2 BPCC metadata")?;
                let replaced = core::mem::replace(&mut boxes.bits_per_component, parsed);
                budget.release_vec(&replaced)?;
            }
            BoxType::CHANNEL_DEFINITION => {
                let mut attempt = budget;
                match cdef::parse(&mut boxes, child_box.contents, &mut attempt) {
                    Ok(()) => budget = attempt,
                    Err(crate::DecodeError::Format(_)) if !strict => {
                        used_lenient_metadata_recovery = true;
                    }
                    Err(error) => return Err(error),
                }
            }
            BoxType::COLOUR_SPECIFICATION => {
                colr::parse(&mut boxes, child_box.contents, &mut budget)?;
            }
            BoxType::PALETTE => {
                let mut attempt = budget;
                match pclr::parse(&mut boxes, child_box.contents, &mut attempt) {
                    Ok(()) => budget = attempt,
                    Err(crate::DecodeError::Format(_)) if !strict => {
                        used_lenient_metadata_recovery = true;
                    }
                    Err(error) => return Err(error),
                }
            }
            BoxType::COMPONENT_MAPPING => {
                cmap::parse(&mut boxes, child_box.contents, &mut budget)?;
            }
            _ => {
                log_message!(debug: "passing over the box {:?} in the JP2 header", child_box.kind);
            }
        }
    }

    if !saw_image_header {
        return Err(FormatError::MissingRequiredBox("ihdr").into());
    }
    if file_kind == Jp2FileKind::Jp2 && boxes.primary_color_specification().is_none() {
        return Err(FormatError::MissingRequiredBox("colr").into());
    }
    Ok(ParsedJp2Header {
        boxes,
        used_lenient_metadata_recovery,
    })
}

fn count_color_specification_boxes(
    data: &[u8],
    strict: bool,
    control: &crate::DecodeOperationControl,
) -> Result<(usize, bool)> {
    let mut count = 0_usize;
    let mut used_lenient_metadata_recovery = false;
    let mut reader = BitCursor::with_stop_flag(data, control.cancellation());
    while !reader.all_read() {
        let Some(child_box) = read_recoverable_metadata_box(
            &mut reader,
            strict,
            &mut used_lenient_metadata_recovery,
        )?
        else {
            break;
        };
        if child_box.kind == BoxType::COLOUR_SPECIFICATION {
            count = count
                .checked_add(1)
                .ok_or(crate::DecodeError::AllocationTooLarge {
                    what: "JP2 COLR metadata",
                    requested: usize::MAX,
                    cap: crate::DEFAULT_MAX_DECODE_BYTES,
                })?;
        }
    }
    Ok((count, used_lenient_metadata_recovery))
}
