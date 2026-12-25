// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::allocation;
mod boxes;
pub(crate) use boxes::channel_definition_from_native;
mod codestream;

use self::boxes::{extract_jp2_codestream_payload, parse_jp2};
use self::codestream::{inspect_codestream, InspectedImage};
use crate::{
    DecodeSettings, J2kComponentInfo, J2kDecodeControl, J2kError, J2kFileMetadata, J2kSupportInfo,
};
use j2k_core::{
    Colorspace, CompressedPayloadKind, CompressedTransferSyntax, Info, TileLayout, Unsupported,
};

/// Identify the input family without decoding. A prefix routes a truncated
/// file to the right parser but does not pass the C adapter's signature check.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageSignature {
    Jpeg,
    Jpeg2000,
    Jpeg2000Prefix,
    Unknown,
}

impl ImageSignature {
    #[must_use]
    pub fn detect(input: &[u8]) -> Self {
        if input.starts_with(&[0xff, 0xd8]) {
            Self::Jpeg
        } else if codestream::looks_like_codestream(input)
            || (boxes::looks_like_jp2(input) && input.get(8..12) == Some(&[13, 10, 135, 10]))
        {
            Self::Jpeg2000
        } else if boxes::looks_like_jp2(input) || input.starts_with(&[0xff, 0x4f]) {
            Self::Jpeg2000Prefix
        } else {
            Self::Unknown
        }
    }
}

pub(crate) use codestream::coding_style;

pub(crate) fn parse_info(input: &[u8]) -> Result<Info, J2kError> {
    let image = inspect_image(input, DecodeSettings::strict(), None)?;
    Ok(image.header.info(image.file_metadata.as_ref()))
}

pub(crate) fn parse_image_info(input: &[u8]) -> Result<ParsedImageInfo, J2kError> {
    parse_image_info_with_settings(input, DecodeSettings::strict())
}

/// [`parse_image_info`] with the JP2/JPH metadata recoveries `settings`
/// allows a decode: the metadata of a lenient decode's recovered container.
/// Raw codestream parsing is strict under every setting.
pub(crate) fn parse_image_info_with_settings(
    input: &[u8],
    settings: DecodeSettings,
) -> Result<ParsedImageInfo, J2kError> {
    inspect_image(input, settings, None)?.into_parsed()
}

/// Keep the byte range from the container parse that applied the caller's
/// settings, including a partial final codestream box.
pub(crate) fn parse_batch_image(
    input: &[u8],
    settings: DecodeSettings,
    control: Option<&J2kDecodeControl>,
    live_bytes: usize,
) -> Result<(ParsedImageInfo, crate::J2kCodestreamRange), J2kError> {
    let inspect = || {
        let image = inspect_image(input, settings, control.map(|c| (c, live_bytes)))?;
        let range = image.codestream_range;
        Ok((image.into_parsed()?, range))
    };
    match control {
        Some(control) => with_inspection_control(control, inspect),
        None => inspect(),
    }
}

/// Build just the summary and layout a decoder retains. Only a view needs
/// to materialize owned component descriptors, palettes and ICC profiles.
pub(crate) fn decoder_info(
    image: &j2k_native::Image<'_>,
    settings: DecodeSettings,
) -> Result<(Info, Result<crate::BatchGroupInfo, crate::BatchItemError>), J2kError> {
    let native = image.codestream_header();
    let components = || native.components().map(codestream::component_info);
    let header = codestream::image_header(image, &native, components())?;
    let mut color = None;
    let mut kind = CompressedPayloadKind::Jpeg2000Codestream;
    let file = image.jp2_output_metadata();
    if let Some((brand, layout)) = &file {
        kind = boxes::payload_kind_from_native(*brand);
        boxes::validate_file_kind(kind, header.high_throughput)?;
        color = layout
            .color_specifications()
            .next()
            .map(boxes::color_spec_space);
    }
    let info = header.info_with_color(color);
    let output = crate::BatchGroupInfo::for_decoder(
        &info,
        header.transfer_syntax(),
        kind,
        components(),
        file.map(|(_, file)| file),
        settings,
    );
    Ok((info, output))
}

/// The native image has already checked the boxes against the codestream.
/// Export only the metadata the view owns, beside the retained decoder state.
pub(crate) fn image_info_from_parsed(
    image: &j2k_native::Image<'_>,
    control: Option<&J2kDecodeControl>,
) -> Result<ParsedImageInfo, J2kError> {
    let collect = || {
        let native = control.map_or_else(
            j2k_native::DecodeOperationControl::default,
            J2kDecodeControl::to_native,
        );
        let mut live = image
            .retained_allocation_bytes()
            .and_then(|bytes| native.baseline(bytes))
            .map_err(J2kError::from_native_decode_error)?;
        let file_metadata = image
            .jp2_file_metadata(&native)
            .map_err(J2kError::from_native_decode_error)?
            .map(|(kind, metadata)| {
                let (file, bytes) = boxes::file_metadata_beside(metadata, live)?;
                allocation::checked_add_bytes(&mut live, bytes, "JPEG 2000 inspection metadata")?;
                Ok::<_, J2kError>((boxes::payload_kind_from_native(kind), file))
            })
            .transpose()?;
        codestream::from_image(image, live, file_metadata)
    };
    match control {
        Some(control) => with_inspection_control(control, collect),
        None => collect(),
    }
}

fn with_inspection_control<T>(
    control: &J2kDecodeControl,
    inspect: impl FnOnce() -> Result<T, J2kError>,
) -> Result<T, J2kError> {
    control.check_cancelled()?;
    let parsed = inspect().map_err(|error| {
        match error {
            // Facade inspection charges the same default ceiling the working
            // allowance lowers; report it as that operation's resource limit.
            J2kError::Buffer(j2k_core::BufferError::AllocationTooLarge {
                requested,
                cap: j2k_core::DEFAULT_MAX_HOST_ALLOCATION_BYTES,
                what,
            }) if control.working_baseline() != 0 => {
                control.native_error(j2k_native::DecodeError::AllocationTooLarge {
                    what,
                    requested,
                    cap: j2k_native::DEFAULT_MAX_DECODE_BYTES,
                })
            }
            error => control.normalize_error(error),
        }
    })?;
    control.check_cancelled()?;
    Ok(parsed)
}

fn inspect_image(
    input: &[u8],
    settings: DecodeSettings,
    control: Option<(&J2kDecodeControl, usize)>,
) -> Result<InspectedImage, J2kError> {
    if boxes::looks_like_jp2(input) {
        return parse_jp2(input, settings, control);
    }
    if codestream::looks_like_codestream(input) {
        let live_bytes = control.map_or(0, |(control, live_bytes)| {
            control.working_baseline().saturating_add(live_bytes)
        });
        return inspect_codestream(input, live_bytes);
    }
    Err(J2kError::Unsupported(Unsupported {
        what: "input is not a JP2 container or raw JPEG 2000 codestream",
    }))
}

/// Where the image and tiles of `input`, a raw codestream or JP2/JPH file,
/// lie on the reference grid, from the codestream's main header alone.
pub(crate) fn parse_reference_grid(input: &[u8]) -> Result<crate::J2kReferenceGrid, J2kError> {
    let payload = extract_j2k_codestream_payload(input)?;
    codestream::parse_reference_grid(payload.codestream())
}

/// The main-header coding-style defaults of `input`, a raw codestream or
/// JP2/JPH file.
pub(crate) fn parse_coding_style(input: &[u8]) -> Result<crate::J2kCodingStyle, J2kError> {
    let payload = extract_j2k_codestream_payload(input)?;
    codestream::parse_coding_style(payload.codestream())
}

/// Borrowed raw codestream slice extracted from raw JPEG 2000 bytes or a JP2/JPH wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct J2kCodestreamPayload<'a> {
    codestream: &'a [u8],
    payload_kind: CompressedPayloadKind,
    codestream_offset: usize,
}

impl<'a> J2kCodestreamPayload<'a> {
    /// Raw JPEG 2000 codestream bytes.
    #[must_use]
    pub const fn codestream(self) -> &'a [u8] {
        self.codestream
    }

    /// Encapsulation shape the codestream was extracted from.
    #[must_use]
    pub const fn payload_kind(self) -> CompressedPayloadKind {
        self.payload_kind
    }

    /// Byte offset where the codestream payload starts in the original input.
    #[must_use]
    pub const fn codestream_offset(self) -> usize {
        self.codestream_offset
    }
}

/// Return the raw JPEG 2000 codestream payload from raw codestream, JP2, or JPH input.
///
/// This helper validates only the wrapper framing needed to locate the borrowed
/// codestream slice. Full JP2 metadata and ordering validation remains part of
/// the decoder inspect path.
pub fn extract_j2k_codestream_payload(input: &[u8]) -> Result<J2kCodestreamPayload<'_>, J2kError> {
    if codestream::looks_like_codestream(input) {
        return Ok(J2kCodestreamPayload {
            codestream: input,
            payload_kind: CompressedPayloadKind::Jpeg2000Codestream,
            codestream_offset: 0,
        });
    }
    if boxes::looks_like_jp2(input) {
        let (payload_kind, codestream_offset, codestream) = extract_jp2_codestream_payload(input)?;
        return Ok(J2kCodestreamPayload {
            codestream,
            payload_kind,
            codestream_offset,
        });
    }
    Err(J2kError::Unsupported(Unsupported {
        what: "input is not a JP2 container or raw JPEG 2000 codestream",
    }))
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ParsedImageInfo {
    pub(crate) info: Info,
    pub(crate) transfer_syntax: CompressedTransferSyntax,
    pub(crate) payload_kind: CompressedPayloadKind,
    pub(crate) components: Vec<J2kComponentInfo>,
    pub(crate) file_metadata: Option<J2kFileMetadata>,
}

impl ParsedImageInfo {
    pub(crate) fn into_support_info(self) -> J2kSupportInfo {
        J2kSupportInfo {
            info: self.info,
            transfer_syntax: self.transfer_syntax,
            payload_kind: self.payload_kind,
            components: self.components,
            file_metadata: self.file_metadata,
        }
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize, J2kError> {
        let mut bytes = allocation::element_bytes::<J2kComponentInfo>(
            self.components.capacity(),
            "codestream component metadata",
        )?;
        if let Some(metadata) = &self.file_metadata {
            allocation::checked_add_bytes(
                &mut bytes,
                boxes::metadata_allocated_bytes(metadata)?,
                "JPEG 2000 inspection metadata",
            )?;
        }
        Ok(bytes)
    }
}

/// The JP2-family file a codestream belongs in: JPH when it is HTJ2K, as
/// [`j2k_native::J2kCodestreamHeaderMetadata::high_throughput`] reports it,
/// JP2 otherwise. Native decoding applies the same rule to the files it
/// opens.
pub(crate) const fn file_kind_for_codestream(high_throughput: bool) -> CompressedPayloadKind {
    if high_throughput {
        CompressedPayloadKind::JphFile
    } else {
        CompressedPayloadKind::Jp2File
    }
}

fn infer_colorspace(components: u16, has_mct: bool, reversible: bool) -> Colorspace {
    match (components, has_mct, reversible) {
        (1, _, _) => Colorspace::SGray,
        (3, false, _) => Colorspace::Rgb,
        (3, true, false) => Colorspace::Ict,
        (3, true, true) => Colorspace::Rct,
        _ => Colorspace::IccTagged,
    }
}

#[derive(Debug)]
struct CodestreamHeader {
    dimensions: (u32, u32),
    components: u16,
    bit_depth: u8,
    tile_layout: TileLayout,
    resolution_levels: u8,
    has_mct: bool,
    reversible: bool,
    high_throughput: bool,
}

impl CodestreamHeader {
    fn info(&self, file_metadata: Option<&J2kFileMetadata>) -> Info {
        self.info_with_color(file_metadata.and_then(boxes::primary_colorspace_from_file_metadata))
    }

    fn info_with_color(&self, colorspace: Option<Colorspace>) -> Info {
        Info {
            dimensions: self.dimensions,
            components: self.components,
            colorspace: colorspace.unwrap_or_else(|| {
                infer_colorspace(self.components, self.has_mct, self.reversible)
            }),
            bit_depth: self.bit_depth,
            tile_layout: Some(self.tile_layout),
            coded_unit_layout: None,
            restart_interval: None,
            resolution_levels: self.resolution_levels,
        }
    }

    fn transfer_syntax(&self) -> CompressedTransferSyntax {
        match (self.high_throughput, self.reversible) {
            (false, true) => CompressedTransferSyntax::Jpeg2000Lossless,
            (false, false) => CompressedTransferSyntax::Jpeg2000Lossy,
            (true, true) => CompressedTransferSyntax::HtJpeg2000Lossless,
            (true, false) => CompressedTransferSyntax::HtJpeg2000Lossy,
        }
    }

    fn into_parsed(
        self,
        components: Vec<J2kComponentInfo>,
        file_metadata: Option<J2kFileMetadata>,
    ) -> ParsedImageInfo {
        // Both inspection and decoding have checked the file brand against the header.
        let payload_kind = if file_metadata.is_some() {
            file_kind_for_codestream(self.high_throughput)
        } else {
            CompressedPayloadKind::Jpeg2000Codestream
        };
        ParsedImageInfo {
            info: self.info(file_metadata.as_ref()),
            transfer_syntax: self.transfer_syntax(),
            payload_kind,
            components,
            file_metadata,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{J2kColorSpec, J2kPaletteColumn, J2kPaletteMetadata};
    use core::mem::size_of;

    #[test]
    fn parsed_metadata_retained_bytes_count_nested_actual_capacities_exactly() {
        let mut components = Vec::new();
        components
            .try_reserve_exact(2)
            .expect("test component metadata");
        components.push(J2kComponentInfo {
            bit_depth: 8,
            signed: false,
            x_rsiz: 1,
            y_rsiz: 1,
        });

        let mut profile = Vec::new();
        profile.try_reserve_exact(5).expect("test ICC owner");
        profile.push(1);
        let mut color_specs = Vec::new();
        color_specs
            .try_reserve_exact(2)
            .expect("test COLR metadata");
        color_specs.push(J2kColorSpec::IccProfile { profile });

        let mut columns = Vec::new();
        columns.try_reserve_exact(2).expect("test palette columns");
        columns.push(J2kPaletteColumn {
            bit_depth: 8,
            signed: false,
        });
        let mut row = Vec::new();
        row.try_reserve_exact(3).expect("test palette row");
        row.push(7);
        let mut entries = Vec::new();
        entries.try_reserve_exact(2).expect("test palette rows");
        entries.push(row);

        let parsed = ParsedImageInfo {
            info: Info {
                dimensions: (1, 1),
                components: 1,
                colorspace: Colorspace::IccTagged,
                bit_depth: 8,
                tile_layout: None,
                coded_unit_layout: None,
                restart_interval: None,
                resolution_levels: 1,
            },
            transfer_syntax: CompressedTransferSyntax::Jpeg2000Lossless,
            payload_kind: CompressedPayloadKind::Jp2File,
            components,
            file_metadata: Some(J2kFileMetadata {
                bits_per_component: Vec::new(),
                color_specs,
                palette: Some(J2kPaletteMetadata { columns, entries }),
                component_mappings: Vec::new(),
                channel_definitions: Vec::new(),
                has_palette: true,
                has_component_mapping: false,
                has_channel_definition: false,
            }),
        };

        let metadata = parsed.file_metadata.as_ref().expect("metadata");
        let palette = metadata.palette.as_ref().expect("palette");
        let profile_capacity = match &metadata.color_specs[0] {
            J2kColorSpec::IccProfile { profile } => profile.capacity(),
            _ => 0,
        };
        let expected = parsed.components.capacity() * size_of::<J2kComponentInfo>()
            + metadata.color_specs.capacity() * size_of::<J2kColorSpec>()
            + profile_capacity
            + palette.columns.capacity() * size_of::<J2kPaletteColumn>()
            + palette.entries.capacity() * size_of::<Vec<u64>>()
            + palette.entries[0].capacity() * size_of::<u64>();
        assert_eq!(parsed.allocated_bytes().expect("retained bytes"), expected);
    }
}
