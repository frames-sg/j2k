// SPDX-License-Identifier: MIT OR Apache-2.0

//! JP2/JPH container traversal and native decode parse orchestration.

mod header;

use crate::error::{bail, FormatError, Result};
use crate::image::{ImageProperties, ImageSource};
use crate::reader::BitReader;
use crate::{resolve_alpha_and_color_space, DecodeSettings, Image};

#[cfg(test)]
pub(super) use self::header::parse_jp2_header_box;
use self::header::parse_jp2_header_box_tracked;
use super::allocation;
use super::cmap::{ComponentMappingBox, ComponentMappingEntry, ComponentMappingType};
use super::metadata::{
    public_image_header, public_metadata_from_boxes, ImageBoxes, Jp2FileMetadata,
    Jp2ImageHeaderMetadata,
};
use super::r#box::{self, FILE_TYPE, JP2_SIGNATURE};
use super::validation::{
    validate_codestream_file_kind, validate_component_precision_metadata,
    validate_image_header_matches_codestream,
};

/// Parsed still-image file kind from the JP2/JPH file type box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jp2FileKind {
    /// JP2 still-image file.
    Jp2,
    /// JPH still-image file wrapping HTJ2K codestream data.
    Jph,
}

/// Native-owned JP2/JPH container parse summary.
#[derive(Debug)]
pub struct Jp2Container<'a> {
    /// Parsed still-image file kind.
    pub file_kind: Jp2FileKind,
    /// Byte offset of the codestream payload within the file.
    pub codestream_offset: usize,
    /// Contiguous codestream payload.
    pub codestream: &'a [u8],
    /// Parsed JP2 image header box.
    pub image_header: Jp2ImageHeaderMetadata,
    /// Parsed JP2 file metadata boxes.
    pub metadata: Jp2FileMetadata,
}

struct ParsedJp2Container<'a> {
    file_kind: Jp2FileKind,
    codestream_offset: usize,
    codestream: &'a [u8],
    boxes: ImageBoxes,
    used_lenient_metadata_recovery: bool,
}
const JP2_SIGNATURE_PAYLOAD: [u8; 4] = [0x0D, 0x0A, 0x87, 0x0A];
/// `LBox` and `TBox`, the shortest box header.
const BOX_HEADER_BYTES: usize = 8;

/// Parse JP2/JPH container boxes without decoding the codestream.
///
/// # Errors
///
/// Returns an error when the wrapper is malformed or its metadata is inconsistent.
pub fn inspect_jp2_container(data: &[u8]) -> Result<Jp2Container<'_>> {
    inspect_jp2_container_with_settings(data, &DecodeSettings::default())
}

/// Parse JP2/JPH container boxes as [`Image::new`] parses them under
/// `settings`, without decoding the codestream.
///
/// A lenient `settings` applies the container recoveries a lenient decode
/// applies (see [`DecodeSettings::lenient`]), so the metadata returned is the
/// metadata such a decode uses. Codestream validation stays strict.
///
/// # Errors
///
/// Returns an error when the wrapper is malformed beyond those recoveries or
/// its metadata is inconsistent.
pub fn inspect_jp2_container_with_settings<'a>(
    data: &'a [u8],
    settings: &DecodeSettings,
) -> Result<Jp2Container<'a>> {
    public_container(parse_jp2_container_with_policy(
        data,
        settings.strict,
        settings.partial_codestream,
    )?)
}

/// [`inspect_jp2_container_with_settings`] within one operation's working
/// allowance, stopping at box checkpoints when the operation is cancelled.
///
/// # Errors
///
/// Returns cancellation, the working-allowance allocation error, or the
/// container errors of [`inspect_jp2_container_with_settings`].
#[doc(hidden)]
pub fn inspect_jp2_container_with_operation_control<'a>(
    data: &'a [u8],
    settings: &DecodeSettings,
    control: &crate::DecodeOperationControl,
) -> Result<Jp2Container<'a>> {
    let parsed = parse_jp2_container_with_strict_and_retained_baseline(
        data,
        ContainerPolicy {
            strict: settings.strict,
            partial: settings.partial_codestream,
        },
        control.baseline(0)?,
        control,
    )?;
    control.check()?;
    public_container(parsed)
}

fn public_container(parsed: ParsedJp2Container<'_>) -> Result<Jp2Container<'_>> {
    let image_header = parsed
        .boxes
        .image_header
        .ok_or(FormatError::MissingRequiredBox("ihdr"))?;
    let metadata = public_metadata_from_boxes(parsed.boxes)?;
    Ok(Jp2Container {
        file_kind: parsed.file_kind,
        codestream_offset: parsed.codestream_offset,
        codestream: parsed.codestream,
        image_header: public_image_header(image_header),
        metadata,
    })
}

/// Extract the contiguous codestream payload from a JP2/JPH wrapper.
///
/// # Errors
///
/// Returns an error when required JP2/JPH boxes are missing or malformed.
pub fn extract_jp2_codestream_payload(data: &[u8]) -> Result<(Jp2FileKind, usize, &[u8])> {
    if data.len() < 12 {
        bail!(FormatError::TooShort {
            need: 12,
            have: data.len(),
        });
    }

    let mut reader = BitReader::new(data);
    let signature_box = r#box::read_checked(&mut reader)?;
    if signature_box.box_type != JP2_SIGNATURE || signature_box.data != JP2_SIGNATURE_PAYLOAD {
        bail!(FormatError::InvalidSignature);
    }

    let file_type_box = r#box::read_checked(&mut reader)?;
    if file_type_box.box_type != FILE_TYPE {
        bail!(FormatError::InvalidFileType);
    }
    let file_kind = classify_file_type(file_type_box.data)?;

    while !reader.at_end() {
        let current_box = r#box::read_checked(&mut reader)?;
        if current_box.box_type == r#box::CONTIGUOUS_CODESTREAM {
            let codestream_offset = current_box.data.as_ptr() as usize - data.as_ptr() as usize;
            return Ok((file_kind, codestream_offset, current_box.data));
        }
    }

    bail!(FormatError::MissingCodestream);
}

pub(crate) fn parse(
    data: &[u8],
    settings: DecodeSettings,
    exact_reduction_levels: Option<u8>,
) -> Result<Image<'_>> {
    parse_with_retained_baseline(data, settings, 0, exact_reduction_levels)
}

pub(crate) fn parse_with_retained_baseline(
    data: &[u8],
    settings: DecodeSettings,
    retained_baseline_bytes: usize,
    exact_reduction_levels: Option<u8>,
) -> Result<Image<'_>> {
    parse_with_control(
        data,
        settings,
        retained_baseline_bytes,
        exact_reduction_levels,
        &crate::DecodeOperationControl::default(),
    )
}

pub(crate) fn parse_with_control<'a>(
    data: &'a [u8],
    mut settings: DecodeSettings,
    retained_baseline_bytes: usize,
    exact_reduction_levels: Option<u8>,
    control: &crate::DecodeOperationControl,
) -> Result<Image<'a>> {
    control.check()?;
    let container = parse_jp2_container_with_strict_and_retained_baseline(
        data,
        ContainerPolicy {
            strict: settings.strict,
            partial: settings.partial_codestream,
        },
        retained_baseline_bytes,
        control,
    )?;
    if container.boxes.palette.is_some() {
        settings.target_resolution = None;
    }
    let mut image_boxes = container.boxes;
    let mut retained_box_bytes = image_boxes.allocated_bytes()?;
    allocation::checked_add_bytes(
        &mut retained_box_bytes,
        retained_baseline_bytes,
        "retained JP2 parse owners",
    )?;
    let mut codestream_settings = settings;
    codestream_settings.strict = true;
    let parsed_codestream = crate::j2c::parse_raw_with_control(
        container.codestream,
        &codestream_settings,
        retained_box_bytes,
        exact_reduction_levels,
        control,
    )?;
    image_boxes.file_kind = Some(container.file_kind);
    validate_codestream_file_kind(container.file_kind, &parsed_codestream.header)?;
    validate_image_header_matches_codestream(&image_boxes, &parsed_codestream.header)?;
    validate_component_precision_metadata(&image_boxes, &parsed_codestream.header)?;

    let implicit_mapping_count = image_boxes
        .palette
        .as_ref()
        .filter(|_| image_boxes.component_mapping.is_none())
        .map_or(0, |palette| palette.columns.len());
    if implicit_mapping_count != 0 {
        // In theory, CMAP is required when PCLR is present. Some files omit it,
        // so map every palette column from codestream component zero.
        let retained_container_bytes = crate::image::retained_container_metadata_bytes(
            &parsed_codestream.header,
            &image_boxes,
        )?;
        let mut budget =
            implicit_mapping_budget(retained_container_bytes, retained_baseline_bytes)?;
        let mut mappings =
            budget.try_vec(implicit_mapping_count, "implicit JP2 component mappings")?;
        for index in 0..implicit_mapping_count {
            let column = u8::try_from(index).map_err(|_| FormatError::InvalidBox)?;
            mappings.push(ComponentMappingEntry {
                component_index: 0,
                mapping_type: ComponentMappingType::Palette { column },
            });
        }
        image_boxes.component_mapping = Some(ComponentMappingBox { entries: mappings });
        image_boxes.implicit_mapping = true;
    }

    let mut color = resolve_alpha_and_color_space(
        &image_boxes,
        &parsed_codestream.header,
        &settings,
        retained_baseline_bytes,
        true,
    )?;
    color.used_lenient_metadata_recovery |= container.used_lenient_metadata_recovery;
    let properties = ImageProperties::new(image_boxes, settings, color);
    if retained_baseline_bytes == 0 {
        Image::from_parsed_parts(
            ImageSource::new(data, parsed_codestream.data),
            parsed_codestream.header,
            properties,
        )
    } else {
        Image::from_parsed_parts_with_retained_baseline(
            ImageSource::new(data, parsed_codestream.data),
            parsed_codestream.header,
            properties,
            retained_baseline_bytes,
        )
    }
}

pub(super) fn implicit_mapping_budget(
    retained_container_bytes: usize,
    retained_baseline_bytes: usize,
) -> Result<allocation::Jp2AllocationBudget> {
    let mut live_bytes = retained_container_bytes;
    allocation::checked_add_bytes(
        &mut live_bytes,
        retained_baseline_bytes,
        "retained JP2 parse owners",
    )?;
    allocation::Jp2AllocationBudget::from_live_bytes(live_bytes)
}

/// How strictly a JP2/JPH container is read.
#[derive(Clone, Copy)]
struct ContainerPolicy {
    strict: bool,
    /// The file may be cut off inside its codestream box; see
    /// [`DecodeSettings::partial_codestream`].
    partial: bool,
}

fn parse_jp2_container_with_policy(
    data: &[u8],
    strict: bool,
    partial: bool,
) -> Result<ParsedJp2Container<'_>> {
    parse_jp2_container_with_strict_and_retained_baseline(
        data,
        ContainerPolicy { strict, partial },
        0,
        &crate::DecodeOperationControl::default(),
    )
}

fn parse_jp2_container_with_strict_and_retained_baseline<'a>(
    data: &'a [u8],
    policy: ContainerPolicy,
    retained_baseline_bytes: usize,
    control: &crate::DecodeOperationControl,
) -> Result<ParsedJp2Container<'a>> {
    let strict = policy.strict;
    let mut reader = BitReader::with_cancellation(data, control.cancellation());
    let signature_box = r#box::read_checked(&mut reader)?;
    if signature_box.box_type != JP2_SIGNATURE || signature_box.data != JP2_SIGNATURE_PAYLOAD {
        bail!(FormatError::InvalidSignature);
    }

    let file_type_box = r#box::read_checked(&mut reader)?;
    if file_type_box.box_type != FILE_TYPE {
        bail!(FormatError::InvalidFileType);
    }
    let file_kind = classify_file_type(file_type_box.data)?;

    let mut image_boxes = None;
    let mut codestream = None;
    let mut used_lenient_metadata_recovery = false;
    while !reader.at_end() {
        if codestream.is_some() && ends_in_padding(&reader) {
            break;
        }
        if policy.partial {
            if codestream.is_some() {
                // A partial file ends at or after its codestream box; boxes
                // after it carry nothing the decode reads.
                break;
            }
            if let Some(partial_box) = r#box::read_partial_codestream(&mut reader)? {
                if image_boxes.is_none() {
                    bail!(FormatError::InvalidBox);
                }
                let codestream_offset = partial_box.data.as_ptr() as usize - data.as_ptr() as usize;
                codestream = Some((codestream_offset, partial_box.data));
                continue;
            }
        }
        let Some(current_box) = read_recoverable_metadata_box(
            &mut reader,
            strict,
            &mut used_lenient_metadata_recovery,
        )?
        else {
            break;
        };

        match current_box.box_type {
            r#box::JP2_HEADER => {
                if image_boxes.is_some() || codestream.is_some() {
                    bail!(FormatError::InvalidBox);
                }
                let parsed_header = parse_jp2_header_box_tracked(
                    current_box.data,
                    strict,
                    retained_baseline_bytes,
                    file_kind,
                    control,
                )?;
                used_lenient_metadata_recovery |= parsed_header.used_lenient_metadata_recovery;
                image_boxes = Some(parsed_header.boxes);
            }
            r#box::CONTIGUOUS_CODESTREAM => {
                if image_boxes.is_none() || codestream.is_some() {
                    bail!(FormatError::InvalidBox);
                }
                let codestream_offset = current_box.data.as_ptr() as usize - data.as_ptr() as usize;
                codestream = Some((codestream_offset, current_box.data));
            }
            _ => {}
        }
    }

    if policy.partial && codestream.is_none() && reader.at_end() {
        // The file is cut off before its codestream box.
        bail!(FormatError::TruncatedAt {
            offset: reader.offset(),
            segment: "codestream box",
        });
    }
    let boxes = image_boxes.ok_or(FormatError::MissingRequiredBox("jp2h"))?;
    let (codestream_offset, codestream) = codestream.ok_or(FormatError::MissingCodestream)?;
    Ok(ParsedJp2Container {
        file_kind,
        codestream_offset,
        codestream,
        boxes,
        used_lenient_metadata_recovery,
    })
}

/// Whether only zero bytes too few for a box header are left. DICOM pads each
/// encapsulated frame to an even length, so a JP2 file of odd length stored in
/// one gains a zero byte after its last box.
fn ends_in_padding(reader: &BitReader<'_>) -> bool {
    reader
        .tail()
        .is_some_and(|tail| tail.len() < BOX_HEADER_BYTES && tail.iter().all(|&byte| byte == 0))
}

fn read_recoverable_metadata_box<'a>(
    reader: &mut BitReader<'a>,
    strict: bool,
    used_lenient_metadata_recovery: &mut bool,
) -> Result<Option<r#box::Jp2Box<'a>>> {
    reader.check_cancelled()?;
    match r#box::read_checked(reader) {
        Ok(parsed) => Ok(Some(parsed)),
        Err(error) if strict => Err(error),
        Err(_) => {
            *used_lenient_metadata_recovery = true;
            Ok(None)
        }
    }
}

fn classify_file_type(payload: &[u8]) -> Result<Jp2FileKind> {
    if payload.len() < 8 {
        bail!(FormatError::InvalidFileType);
    }
    if payload[..4] == *b"jph " {
        return Ok(Jp2FileKind::Jph);
    }
    if payload[8..].as_chunks::<4>().0.contains(b"jph ") {
        return Ok(Jp2FileKind::Jph);
    }
    Ok(Jp2FileKind::Jp2)
}
