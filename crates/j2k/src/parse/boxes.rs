// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    allocation::{capacity_bytes, checked_add_bytes, ParseAllocationBudget},
    codestream::{inspect_codestream, InspectedImage},
};
use crate::{
    J2kChannelAssociation, J2kChannelDefinition, J2kChannelType, J2kColorSpec, J2kComponentInfo,
    J2kComponentMapping, J2kComponentMappingType, J2kError, J2kFileMetadata, J2kPaletteColumn,
    J2kPaletteMetadata,
};
use j2k_core::{Colorspace, CompressedPayloadKind, InputError};
use j2k_native::{
    extract_jp2_codestream_payload as native_extract_jp2_codestream_payload,
    inspect_jp2_container_with_settings, DecodeError as NativeDecodeError,
    FormatError as NativeFormatError, Jp2ChannelAssociation as NativeChannelAssociation,
    Jp2ChannelDefinition as NativeChannelDefinition, Jp2ChannelType as NativeChannelType,
    Jp2ColorSpec as NativeColorSpec, Jp2ComponentMapping as NativeComponentMapping,
    Jp2ComponentMappingType as NativeComponentMappingType,
    Jp2ComponentMetadata as NativeComponentMetadata, Jp2FileKind, Jp2FileMetadata,
    Jp2ImageHeaderMetadata, Jp2PaletteColumn as NativePaletteColumn,
    Jp2PaletteMetadata as NativePaletteMetadata,
};

const JP2_SIGNATURE_PREFIX: [u8; 8] = [0, 0, 0, 12, b'j', b'P', b' ', b' '];

pub(crate) fn looks_like_jp2(input: &[u8]) -> bool {
    input.starts_with(&JP2_SIGNATURE_PREFIX)
}

pub(crate) fn extract_jp2_codestream_payload(
    input: &[u8],
) -> Result<(CompressedPayloadKind, usize, &[u8]), J2kError> {
    let (file_kind, codestream_offset, codestream) =
        native_extract_jp2_codestream_payload(input).map_err(map_native_jp2_error)?;
    Ok((
        payload_kind_from_native(file_kind),
        codestream_offset,
        codestream,
    ))
}

/// Parse `input` as a JP2/JPH file with the container recoveries
/// `settings` allows a decode, so that the metadata returned is the
/// metadata that decode uses.
pub(super) fn parse_jp2(
    input: &[u8],
    settings: crate::DecodeSettings,
    control: Option<(&crate::J2kDecodeControl, usize)>,
) -> Result<InspectedImage, J2kError> {
    let native_settings = settings.to_native(None);
    let container = match control {
        None => inspect_jp2_container_with_settings(input, &native_settings),
        Some((control, live_bytes)) => control
            .to_native()
            .beside_retained_bytes(live_bytes)
            .and_then(|native| {
                j2k_native::inspect_jp2_container_with_operation_control(
                    input,
                    &native_settings,
                    &native,
                )
            }),
    }
    .map_err(map_native_jp2_error)?;
    let payload_kind = payload_kind_from_native(container.file_kind);
    let image_header = image_header_from_native(container.image_header);
    let (file_metadata, mut metadata_bytes) = file_metadata_from_native(container.metadata)?;
    if let Some((control, live_bytes)) = control {
        // The copied metadata stays live while the codestream header is
        // inspected, inside the operation's working allowance.
        checked_add_bytes(
            &mut metadata_bytes,
            control.working_baseline().saturating_add(live_bytes),
            "JPEG 2000 inspection metadata",
        )?;
    }
    let mut parsed = inspect_codestream(container.codestream, metadata_bytes)?;

    validate_ihdr_matches_codestream(image_header, parsed.header.dimensions)?;
    validate_component_metadata(image_header, &file_metadata, parsed.components())?;
    validate_file_kind(payload_kind, parsed.header.high_throughput)?;
    parsed.codestream_range.offset = container.codestream_offset;
    parsed.file_metadata = Some(file_metadata);
    Ok(parsed)
}

pub(super) fn validate_file_kind(
    payload_kind: CompressedPayloadKind,
    high_throughput: bool,
) -> Result<(), J2kError> {
    if payload_kind != super::file_kind_for_codestream(high_throughput) {
        return Err(J2kError::InvalidBox {
            offset: 0,
            what: if high_throughput {
                "JP2 file type must not wrap an HTJ2K codestream; use JPH"
            } else {
                "JPH file type requires an HTJ2K codestream"
            },
        });
    }

    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct Jp2ImageHeader {
    offset: usize,
    width: u32,
    height: u32,
    components: u16,
    bits_per_component: Option<J2kComponentInfo>,
}

pub(super) fn payload_kind_from_native(file_kind: Jp2FileKind) -> CompressedPayloadKind {
    match file_kind {
        Jp2FileKind::Jp2 => CompressedPayloadKind::Jp2File,
        Jp2FileKind::Jph => CompressedPayloadKind::JphFile,
    }
}

fn image_header_from_native(header: Jp2ImageHeaderMetadata) -> Jp2ImageHeader {
    Jp2ImageHeader {
        offset: 0,
        width: header.width,
        height: header.height,
        components: header.components,
        bits_per_component: header.bits_per_component.map(component_from_native),
    }
}

fn file_metadata_from_native(
    metadata: Jp2FileMetadata,
) -> Result<(J2kFileMetadata, usize), J2kError> {
    file_metadata_beside(metadata, 0)
}

pub(super) fn file_metadata_beside(
    metadata: Jp2FileMetadata,
    retained: usize,
) -> Result<(J2kFileMetadata, usize), J2kError> {
    let mut live = native_metadata_allocated_bytes(&metadata)?;
    checked_add_bytes(&mut live, retained, "JPEG 2000 inspection metadata")?;
    let mut budget = ParseAllocationBudget::from_live_bytes(live)?;
    let Jp2FileMetadata {
        bits_per_component,
        color_specs,
        palette,
        component_mappings,
        channel_definitions,
        has_palette,
        has_component_mapping,
        has_channel_definition,
    } = metadata;

    let metadata = J2kFileMetadata {
        bits_per_component: components_from_native(bits_per_component, &mut budget)?,
        color_specs: color_specs_from_native(color_specs, &mut budget)?,
        palette: palette_from_native(palette, &mut budget)?,
        component_mappings: component_mappings_from_native(component_mappings, &mut budget)?,
        channel_definitions: channel_definitions_from_native(channel_definitions, &mut budget)?,
        has_palette,
        has_component_mapping,
        has_channel_definition,
    };
    let allocated_bytes = metadata_allocated_bytes(&metadata)?;
    if budget.live_bytes().checked_sub(retained) != Some(allocated_bytes) {
        return Err(J2kError::InternalInvariant {
            what: "JP2 facade metadata allocation accounting mismatch",
        });
    }
    Ok((metadata, allocated_bytes))
}

fn component_from_native(component: NativeComponentMetadata) -> J2kComponentInfo {
    J2kComponentInfo {
        bit_depth: component.bit_depth,
        signed: component.signed,
        x_rsiz: 1,
        y_rsiz: 1,
    }
}

fn components_from_native(
    components: Vec<NativeComponentMetadata>,
    budget: &mut ParseAllocationBudget,
) -> Result<Vec<J2kComponentInfo>, J2kError> {
    let source_capacity = components.capacity();
    let mut facade = budget.try_vec(components.len(), "JP2 facade BPCC metadata")?;
    for component in components {
        facade.push(component_from_native(component));
    }
    budget.release_capacity::<NativeComponentMetadata>(source_capacity)?;
    Ok(facade)
}

fn color_specs_from_native(
    color_specs: Vec<NativeColorSpec>,
    budget: &mut ParseAllocationBudget,
) -> Result<Vec<J2kColorSpec>, J2kError> {
    let source_capacity = color_specs.capacity();
    let mut facade = budget.try_vec(color_specs.len(), "JP2 facade COLR metadata")?;
    for color_spec in color_specs {
        facade.push(color_spec_from_native(color_spec));
    }
    budget.release_capacity::<NativeColorSpec>(source_capacity)?;
    Ok(facade)
}

fn color_spec_from_native(color_spec: NativeColorSpec) -> J2kColorSpec {
    match color_spec {
        NativeColorSpec::Enumerated { value } => J2kColorSpec::Enumerated { value },
        NativeColorSpec::IccProfile { profile } => J2kColorSpec::IccProfile { profile },
        NativeColorSpec::Unknown { method } => J2kColorSpec::Unknown { method },
    }
}

fn palette_from_native(
    palette: Option<NativePaletteMetadata>,
    budget: &mut ParseAllocationBudget,
) -> Result<Option<J2kPaletteMetadata>, J2kError> {
    let Some(NativePaletteMetadata { columns, entries }) = palette else {
        return Ok(None);
    };
    let source_capacity = columns.capacity();
    let mut facade_columns = budget.try_vec(columns.len(), "JP2 facade palette columns")?;
    for column in columns {
        facade_columns.push(palette_column_from_native(column));
    }
    budget.release_capacity::<NativePaletteColumn>(source_capacity)?;
    Ok(Some(J2kPaletteMetadata {
        columns: facade_columns,
        entries,
    }))
}

fn palette_column_from_native(column: NativePaletteColumn) -> J2kPaletteColumn {
    J2kPaletteColumn {
        bit_depth: column.bit_depth,
        signed: column.signed,
    }
}

fn component_mapping_from_native(mapping: NativeComponentMapping) -> J2kComponentMapping {
    J2kComponentMapping {
        component_index: mapping.component_index,
        mapping_type: match mapping.mapping_type {
            NativeComponentMappingType::Direct => J2kComponentMappingType::Direct,
            NativeComponentMappingType::Palette { column } => {
                J2kComponentMappingType::Palette { column }
            }
            NativeComponentMappingType::Unknown { value, column } => {
                J2kComponentMappingType::Unknown { value, column }
            }
        },
    }
}

fn component_mappings_from_native(
    mappings: Vec<NativeComponentMapping>,
    budget: &mut ParseAllocationBudget,
) -> Result<Vec<J2kComponentMapping>, J2kError> {
    let source_capacity = mappings.capacity();
    let mut facade = budget.try_vec(mappings.len(), "JP2 facade component mappings")?;
    for mapping in mappings {
        facade.push(component_mapping_from_native(mapping));
    }
    budget.release_capacity::<NativeComponentMapping>(source_capacity)?;
    Ok(facade)
}

fn channel_definition_from_native(definition: NativeChannelDefinition) -> J2kChannelDefinition {
    J2kChannelDefinition {
        channel_index: definition.channel_index,
        channel_type: match definition.channel_type {
            NativeChannelType::Color => J2kChannelType::Color,
            NativeChannelType::Opacity => J2kChannelType::Opacity,
            NativeChannelType::PremultipliedOpacity => J2kChannelType::PremultipliedOpacity,
            NativeChannelType::Unspecified => J2kChannelType::Unspecified,
            NativeChannelType::Unknown { value } => J2kChannelType::Unknown { value },
        },
        association: match definition.association {
            NativeChannelAssociation::WholeImage => J2kChannelAssociation::WholeImage,
            NativeChannelAssociation::Color { index } => J2kChannelAssociation::Color { index },
            NativeChannelAssociation::Unspecified => J2kChannelAssociation::Unspecified,
        },
    }
}

fn channel_definitions_from_native(
    definitions: Vec<NativeChannelDefinition>,
    budget: &mut ParseAllocationBudget,
) -> Result<Vec<J2kChannelDefinition>, J2kError> {
    let source_capacity = definitions.capacity();
    let mut facade = budget.try_vec(definitions.len(), "JP2 facade channel definitions")?;
    for definition in definitions {
        facade.push(channel_definition_from_native(definition));
    }
    budget.release_capacity::<NativeChannelDefinition>(source_capacity)?;
    Ok(facade)
}

fn native_metadata_allocated_bytes(metadata: &Jp2FileMetadata) -> Result<usize, J2kError> {
    let mut bytes = capacity_bytes::<NativeComponentMetadata>(
        metadata.bits_per_component.capacity(),
        "native JP2 BPCC metadata",
    )?;
    checked_add_bytes(
        &mut bytes,
        capacity_bytes::<NativeColorSpec>(
            metadata.color_specs.capacity(),
            "native JP2 COLR metadata",
        )?,
        "native JP2 metadata",
    )?;
    for color_spec in &metadata.color_specs {
        if let NativeColorSpec::IccProfile { profile } = color_spec {
            checked_add_bytes(&mut bytes, profile.capacity(), "native JP2 ICC profile")?;
        }
    }
    if let Some(palette) = &metadata.palette {
        checked_add_bytes(
            &mut bytes,
            capacity_bytes::<NativePaletteColumn>(
                palette.columns.capacity(),
                "native JP2 palette columns",
            )?,
            "native JP2 metadata",
        )?;
        checked_add_bytes(
            &mut bytes,
            capacity_bytes::<Vec<u64>>(palette.entries.capacity(), "native JP2 palette rows")?,
            "native JP2 metadata",
        )?;
        for row in &palette.entries {
            checked_add_bytes(
                &mut bytes,
                capacity_bytes::<u64>(row.capacity(), "native JP2 palette entries")?,
                "native JP2 metadata",
            )?;
        }
    }
    checked_add_bytes(
        &mut bytes,
        capacity_bytes::<NativeComponentMapping>(
            metadata.component_mappings.capacity(),
            "native JP2 component mappings",
        )?,
        "native JP2 metadata",
    )?;
    checked_add_bytes(
        &mut bytes,
        capacity_bytes::<NativeChannelDefinition>(
            metadata.channel_definitions.capacity(),
            "native JP2 channel definitions",
        )?,
        "native JP2 metadata",
    )?;
    Ok(bytes)
}

pub(super) fn metadata_allocated_bytes(metadata: &J2kFileMetadata) -> Result<usize, J2kError> {
    let mut bytes = capacity_bytes::<J2kComponentInfo>(
        metadata.bits_per_component.capacity(),
        "JP2 BPCC metadata",
    )?;
    checked_add_bytes(
        &mut bytes,
        capacity_bytes::<J2kColorSpec>(metadata.color_specs.capacity(), "JP2 COLR metadata")?,
        "JP2 facade metadata",
    )?;
    for color_spec in &metadata.color_specs {
        if let J2kColorSpec::IccProfile { profile } = color_spec {
            checked_add_bytes(&mut bytes, profile.capacity(), "JP2 ICC profile")?;
        }
    }
    if let Some(palette) = &metadata.palette {
        checked_add_bytes(
            &mut bytes,
            capacity_bytes::<J2kPaletteColumn>(palette.columns.capacity(), "JP2 palette columns")?,
            "JP2 facade metadata",
        )?;
        checked_add_bytes(
            &mut bytes,
            capacity_bytes::<Vec<u64>>(palette.entries.capacity(), "JP2 palette rows")?,
            "JP2 facade metadata",
        )?;
        for row in &palette.entries {
            checked_add_bytes(
                &mut bytes,
                capacity_bytes::<u64>(row.capacity(), "JP2 palette entries")?,
                "JP2 facade metadata",
            )?;
        }
    }
    checked_add_bytes(
        &mut bytes,
        capacity_bytes::<J2kComponentMapping>(
            metadata.component_mappings.capacity(),
            "JP2 component mappings",
        )?,
        "JP2 facade metadata",
    )?;
    checked_add_bytes(
        &mut bytes,
        capacity_bytes::<J2kChannelDefinition>(
            metadata.channel_definitions.capacity(),
            "JP2 channel definitions",
        )?,
        "JP2 facade metadata",
    )?;
    Ok(bytes)
}

pub(super) fn primary_colorspace_from_file_metadata(
    metadata: &J2kFileMetadata,
) -> Option<Colorspace> {
    metadata
        .color_specs
        .first()
        .map(|color_spec| match color_spec {
            J2kColorSpec::Enumerated { value: 16 } => Colorspace::SRgb,
            J2kColorSpec::Enumerated { value: 17 } => Colorspace::SGray,
            J2kColorSpec::Enumerated { value: 18 } => Colorspace::YCbCr,
            J2kColorSpec::Enumerated { .. } | J2kColorSpec::IccProfile { .. } => {
                Colorspace::IccTagged
            }
            J2kColorSpec::Unknown { .. } => Colorspace::IccTagged,
        })
}

fn validate_ihdr_matches_codestream(
    ihdr: Jp2ImageHeader,
    dimensions: (u32, u32),
) -> Result<(), J2kError> {
    if (ihdr.width, ihdr.height) != dimensions {
        return Err(J2kError::InvalidBox {
            offset: ihdr.offset,
            what: "ihdr dimensions must match codestream image dimensions",
        });
    }
    Ok(())
}

fn validate_component_metadata(
    ihdr: Jp2ImageHeader,
    metadata: &J2kFileMetadata,
    components: impl ExactSizeIterator<Item = J2kComponentInfo>,
) -> Result<(), J2kError> {
    let codestream_count = components.len();
    if codestream_count != usize::from(ihdr.components) {
        return Err(J2kError::InvalidBox {
            offset: ihdr.offset,
            what: "ihdr component count must match codestream components",
        });
    }

    if let Some(descriptor) = ihdr.bits_per_component {
        if !metadata.bits_per_component.is_empty() {
            return Err(J2kError::InvalidBox {
                offset: ihdr.offset,
                what: "bpcc must not be present when ihdr bpc is explicit",
            });
        }
        for component in components {
            if !same_component_precision(component, descriptor) {
                return Err(J2kError::InvalidBox {
                    offset: ihdr.offset,
                    what: "ihdr bpc must match codestream component precision",
                });
            }
        }
    } else {
        if metadata.bits_per_component.len() != usize::from(ihdr.components) {
            return Err(J2kError::InvalidBox {
                offset: ihdr.offset,
                what: "bpcc component count must match ihdr component count",
            });
        }
        for (component, descriptor) in components.zip(&metadata.bits_per_component) {
            if !same_component_precision(component, *descriptor) {
                return Err(J2kError::InvalidBox {
                    offset: ihdr.offset,
                    what: "bpcc entries must match codestream component precision",
                });
            }
        }
    }

    Ok(())
}

fn same_component_precision(left: J2kComponentInfo, right: J2kComponentInfo) -> bool {
    left.bit_depth == right.bit_depth && left.signed == right.signed
}

fn map_native_jp2_error(error: NativeDecodeError) -> J2kError {
    match error {
        NativeDecodeError::Format(NativeFormatError::InvalidSignature) => J2kError::InvalidBox {
            offset: 0,
            what: "invalid JP2 signature box",
        },
        NativeDecodeError::Format(NativeFormatError::InvalidFileType) => J2kError::InvalidBox {
            offset: 0,
            what: "invalid JP2/JPH file type box",
        },
        NativeDecodeError::Format(NativeFormatError::TooShort { need, have }) => {
            InputError::TooShort { need, have }.into()
        }
        NativeDecodeError::Format(NativeFormatError::TruncatedAt { offset, segment }) => {
            InputError::TruncatedAt { offset, segment }.into()
        }
        NativeDecodeError::Format(NativeFormatError::MissingRequiredBox(box_type)) => {
            J2kError::MissingRequiredBox { box_type }
        }
        NativeDecodeError::Format(NativeFormatError::MissingCodestream) => {
            J2kError::MissingRequiredBox { box_type: "jp2c" }
        }
        NativeDecodeError::Format(NativeFormatError::InvalidBox) => J2kError::InvalidBox {
            offset: 0,
            what: "invalid JP2/JPH box",
        },
        NativeDecodeError::Format(NativeFormatError::Unsupported) => J2kError::InvalidBox {
            offset: 0,
            what: "unsupported JP2/JPH box metadata",
        },
        source @ NativeDecodeError::Decoding(j2k_native::DecodingError::Cancelled) => {
            J2kError::from_native_decode_error(source)
        }
        // A cap failure classifies as a resource limit.
        source @ NativeDecodeError::AllocationTooLarge { .. } => {
            J2kError::from_native_decode_error_with_context(
                source,
                "JP2/JPH metadata inspection failed",
            )
        }
        source @ NativeDecodeError::HostAllocationFailed { .. } => J2kError::NativeDecode {
            context: "JP2/JPH metadata inspection failed",
            source: crate::NativeBackendError::decode(source),
        },
        _ => J2kError::InvalidBox {
            offset: 0,
            what: "invalid JP2/JPH container",
        },
    }
}

#[cfg(test)]
mod tests;
