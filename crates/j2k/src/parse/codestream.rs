// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    allocation::{capacity_bytes, checked_add_bytes, ParseAllocationBudget},
    CodestreamHeader, ParsedImageInfo,
};
use crate::{J2kComponentInfo, J2kError, J2kFileMetadata};
use j2k_core::{InputError, TileLayout, Unsupported};
use j2k_native::{
    inspect_j2k_codestream_header, looks_like_j2k_codestream, J2kCodestreamComponentHeader,
    J2kCodestreamHeaderError, J2kCodestreamHeaderMetadata,
};

/// Standalone inspection keeps the native descriptors until a caller asks
/// for owned support metadata. A summary only borrows them for validation.
pub(super) struct InspectedImage {
    pub(super) codestream_range: crate::J2kCodestreamRange,
    pub(super) header: CodestreamHeader,
    pub(super) file_metadata: Option<J2kFileMetadata>,
    components: Vec<J2kCodestreamComponentHeader>,
    budget: ParseAllocationBudget,
}

impl InspectedImage {
    pub(super) fn components(&self) -> impl ExactSizeIterator<Item = J2kComponentInfo> + '_ {
        self.components.iter().copied().map(component_info)
    }

    pub(super) fn into_parsed(mut self) -> Result<ParsedImageInfo, J2kError> {
        let components = collect_components(self.components.into_iter(), &mut self.budget)?;
        Ok(self.header.into_parsed(components, self.file_metadata))
    }
}

pub(crate) fn looks_like_codestream(input: &[u8]) -> bool {
    looks_like_j2k_codestream(input)
}

/// Where the image and tiles of raw codestream `input` lie on the reference
/// grid, from its main header alone.
pub(crate) fn parse_reference_grid(input: &[u8]) -> Result<crate::J2kReferenceGrid, J2kError> {
    let grid = j2k_native::inspect_j2k_reference_grid(input).map_err(map_header_error)?;
    Ok(crate::J2kReferenceGrid {
        image_origin: grid.image_origin,
        image_size: grid.image_size,
        tile_origin: grid.tile_origin,
        tile_size: grid.tile_size,
        output_sampling: grid.output_sampling,
    })
}

/// The coding-style defaults of raw codestream `input`'s main-header COD
/// marker.
pub(crate) fn parse_coding_style(input: &[u8]) -> Result<crate::J2kCodingStyle, J2kError> {
    let style = j2k_native::inspect_j2k_coding_style(input).map_err(map_header_error)?;
    coding_style(style)
}

pub(crate) fn coding_style(
    style: j2k_native::J2kCodestreamCodingStyle,
) -> Result<crate::J2kCodingStyle, J2kError> {
    let progression_order = match style.progression_order {
        0 => crate::J2kProgressionOrder::Lrcp,
        1 => crate::J2kProgressionOrder::Rlcp,
        2 => crate::J2kProgressionOrder::Rpcl,
        3 => crate::J2kProgressionOrder::Pcrl,
        4 => crate::J2kProgressionOrder::Cprl,
        _ => {
            return Err(J2kError::InvalidCod {
                what: "progression order is outside Table A.16",
            })
        }
    };
    Ok(crate::J2kCodingStyle {
        progression_order,
        quality_layers: style.quality_layers,
        decomposition_levels: style.decomposition_levels,
        code_block_size: style.code_block_size,
    })
}

impl From<&J2kCodestreamHeaderMetadata> for CodestreamHeader {
    fn from(header: &J2kCodestreamHeaderMetadata) -> Self {
        Self {
            dimensions: header.dimensions,
            components: header.components,
            bit_depth: header.bit_depth,
            tile_layout: tile_layout(header.tile_size, header.tile_count),
            resolution_levels: header.resolution_levels,
            has_mct: header.has_mct,
            reversible: header.reversible,
            high_throughput: header.high_throughput,
        }
    }
}

pub(super) fn inspect_codestream(
    input: &[u8],
    retained_bytes: usize,
) -> Result<InspectedImage, J2kError> {
    let metadata = inspect_j2k_codestream_header(input).map_err(map_header_error)?;
    let source_capacity = metadata.component_info.capacity();
    let source_bytes = capacity_bytes::<J2kCodestreamComponentHeader>(
        source_capacity,
        "native codestream component metadata",
    )?;
    let mut live_bytes = retained_bytes;
    checked_add_bytes(
        &mut live_bytes,
        source_bytes,
        "JPEG 2000 inspection metadata",
    )?;
    Ok(InspectedImage {
        codestream_range: crate::J2kCodestreamRange {
            offset: 0,
            length: input.len(),
        },
        header: CodestreamHeader::from(&metadata),
        components: metadata.component_info,
        file_metadata: None,
        budget: ParseAllocationBudget::from_live_bytes(live_bytes)?,
    })
}

/// A view already owns a validated image. Copy the SIZ descriptors directly
/// into the result, charging only that array beside the retained image.
pub(super) fn from_image(
    image: &j2k_native::Image<'_>,
    retained_bytes: usize,
    file_metadata: Option<(j2k_core::CompressedPayloadKind, J2kFileMetadata)>,
) -> Result<ParsedImageInfo, J2kError> {
    let header = image.codestream_header();
    // The native file check also considers component overrides. Preserve the
    // inspector's check against the main COD and CAP before offering passthrough.
    let file_metadata = match file_metadata {
        Some((kind, file)) => {
            super::boxes::validate_file_kind(kind, header.high_throughput)?;
            Some(file)
        }
        None => None,
    };
    let mut budget = ParseAllocationBudget::from_live_bytes(retained_bytes)?;
    let component_info = collect_components(header.components(), &mut budget)?;
    let header = image_header(image, &header, component_info.iter().copied())?;
    Ok(header.into_parsed(component_info, file_metadata))
}

pub(super) fn image_header(
    image: &j2k_native::Image<'_>,
    header: &j2k_native::ParsedCodestreamHeader<'_>,
    components: impl ExactSizeIterator<Item = J2kComponentInfo>,
) -> Result<CodestreamHeader, J2kError> {
    let count = u16::try_from(components.len()).map_err(|_| J2kError::InvalidSiz {
        what: "component count exceeds JPEG 2000 limit",
    })?;
    let bit_depth = components
        .map(|component| component.bit_depth)
        .max()
        .unwrap_or(0);
    Ok(CodestreamHeader {
        dimensions: image.image_area_size(),
        components: count,
        bit_depth,
        tile_layout: tile_layout(image.tile_grid().1, header.tile_count()),
        resolution_levels: header.resolution_levels,
        has_mct: header.has_mct,
        reversible: header.reversible,
        high_throughput: header.high_throughput,
    })
}

fn tile_layout(
    (tile_width, tile_height): (u32, u32),
    (tiles_x, tiles_y): (u32, u32),
) -> TileLayout {
    TileLayout {
        tile_width,
        tile_height,
        tiles_x,
        tiles_y,
    }
}

fn collect_components(
    source: impl ExactSizeIterator<Item = J2kCodestreamComponentHeader>,
    budget: &mut ParseAllocationBudget,
) -> Result<Vec<J2kComponentInfo>, J2kError> {
    let mut components = budget.try_vec(source.len(), "codestream component metadata")?;
    components.extend(source.map(component_info));
    Ok(components)
}

pub(super) fn component_info(component: J2kCodestreamComponentHeader) -> J2kComponentInfo {
    J2kComponentInfo {
        bit_depth: component.bit_depth,
        signed: component.signed,
        x_rsiz: component.x_rsiz,
        y_rsiz: component.y_rsiz,
    }
}

fn map_header_error(error: J2kCodestreamHeaderError) -> J2kError {
    match error {
        J2kCodestreamHeaderError::TooShort { need, have } => {
            InputError::TooShort { need, have }.into()
        }
        J2kCodestreamHeaderError::TruncatedAt { offset, segment } => {
            InputError::TruncatedAt { offset, segment }.into()
        }
        J2kCodestreamHeaderError::InvalidMarker { offset, marker } => {
            J2kError::InvalidMarker { offset, marker }
        }
        J2kCodestreamHeaderError::MissingRequiredMarker { marker } => {
            J2kError::MissingRequiredMarker { marker }
        }
        J2kCodestreamHeaderError::InvalidSiz { what } => J2kError::InvalidSiz { what },
        J2kCodestreamHeaderError::InvalidCod { what } => J2kError::InvalidCod { what },
        J2kCodestreamHeaderError::Unsupported { what } => {
            J2kError::Unsupported(Unsupported { what })
        }
        // Malformed segments other than SIZ and COD, CAP and CPF faults, and
        // allocation failures keep the native error as their source.
        source => J2kError::CodestreamHeader {
            context: "JPEG 2000 codestream header inspection failed",
            source: crate::NativeBackendError::codestream_header(source),
        },
    }
}
