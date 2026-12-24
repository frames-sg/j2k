// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lightweight JPEG 2000 codestream header inspection.

extern crate alloc;

use alloc::vec::Vec;
use core::fmt;

use crate::error::{DecodeError, DecodingError, MarkerError, TileError, ValidationError};
use crate::j2c::capabilities::{CapabilityMarkerError, CapabilityMarkerState, Htj2kCapabilities};
use crate::j2c::codestream::{
    self, markers, MainHeaderPosition, MainHeaderSegments, MainHeaderUse, SegmentFailure,
};
use crate::reader::BitCursor;

/// Parsed JPEG 2000 codestream metadata from the main header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct J2kCodestreamHeaderMetadata {
    /// Reference-grid image dimensions derived from SIZ.
    pub dimensions: (u32, u32),
    /// Number of codestream components.
    pub components: u16,
    /// Maximum component precision in bits.
    pub bit_depth: u8,
    /// Reference tile width and height.
    pub tile_size: (u32, u32),
    /// Number of reference tiles horizontally and vertically.
    pub tile_count: (u32, u32),
    /// Per-component SIZ precision and sampling metadata.
    pub component_info: Vec<J2kCodestreamComponentHeader>,
    /// Number of resolution levels from COD.
    pub resolution_levels: u8,
    /// Whether COD enables the multi-component transform: its `SGcod` MCT
    /// value is 1. Decoding applies no transform for the reserved values.
    pub has_mct: bool,
    /// Whether every component uses the reversible 5/3 transform, as COD or
    /// the component's main-header COC selects.
    pub reversible: bool,
    /// Whether the codestream is HTJ2K (ITU-T T.814): its main header
    /// declares Part 15 in CAP (`Pcap15`), or its COD or one of its COCs
    /// selects HT block coding. Decoding takes a JPH file to need this and a
    /// JP2 file to need it false.
    pub high_throughput: bool,
}

/// Parsed SIZ component metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct J2kCodestreamComponentHeader {
    /// Component precision in bits.
    pub bit_depth: u8,
    /// Whether component samples are signed.
    pub signed: bool,
    /// Horizontal SIZ sampling factor (`XRsiz`).
    pub x_rsiz: u8,
    /// Vertical SIZ sampling factor (`YRsiz`).
    pub y_rsiz: u8,
}

/// Error returned by [`inspect_j2k_codestream_header`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum J2kCodestreamHeaderError {
    /// Input was shorter than the required prefix.
    TooShort {
        /// Required byte count.
        need: usize,
        /// Available byte count.
        have: usize,
    },
    /// Input ended before a marker, before a segment's length field, or
    /// before the end that length declares.
    TruncatedAt {
        /// Byte offset of the missing marker, or of the segment's length
        /// field.
        offset: usize,
        /// Segment being read, or `"marker"`.
        segment: &'static str,
    },
    /// The input does not start with SOC, a byte where a marker should
    /// start is not `0xFF`, or the main header holds a marker it may not: a
    /// second SOC or SIZ, PLT, PPT, SOP or EPH, or a code that is not a
    /// marker (`0xFF00` to `0xFF2F`, `0xFFFF`).
    InvalidMarker {
        /// Byte offset of the marker, or of the byte found instead of `0xFF`.
        offset: usize,
        /// The marker's code, or the byte found instead of `0xFF`.
        marker: u8,
    },
    /// A required codestream marker was absent.
    MissingRequiredMarker {
        /// Missing marker name.
        marker: &'static str,
    },
    /// A marker segment is malformed, or segments that decoding reads
    /// together do not agree: QCD or QCC step sizes too few for the levels
    /// of a component's COD or COC, or PLM or PPM segments that do not make
    /// the series ITU-T T.800 A.7.2 and A.7.4 describe.
    InvalidSegment {
        /// Byte offset of the segment's length field: of the QCD or QCC a
        /// component's step sizes come from, or of the PLM or PPM segment
        /// where reading the series stopped.
        offset: usize,
        /// Description of the invalid segment.
        what: &'static str,
    },
    /// The SIZ marker segment was malformed or unsupported.
    InvalidSiz {
        /// Description of the invalid SIZ segment.
        what: &'static str,
    },
    /// The COD marker segment was malformed or unsupported.
    InvalidCod {
        /// Description of the invalid COD segment.
        what: &'static str,
    },
    /// The CAP marker segment was malformed or internally inconsistent.
    InvalidCap {
        /// Description of the invalid CAP segment.
        what: &'static str,
    },
    /// The CPF marker segment was malformed.
    InvalidCpf {
        /// Description of the invalid CPF segment.
        what: &'static str,
    },
    /// The header uses what decoding does not support: a marker outside
    /// ITU-T T.800 and T.814, such as a Part 2 marker, or explicit ROI
    /// coding (RGN `Srgn` other than 0).
    Unsupported {
        /// Description of the unsupported feature.
        what: &'static str,
    },
    /// Header metadata could not be held: the host allocator refused it, or
    /// it is over decoding's memory limit for main-header metadata.
    HostAllocationFailed {
        /// Requested metadata byte count, or 0 when it is not known.
        bytes: usize,
    },
}

impl fmt::Display for J2kCodestreamHeaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { need, have } => {
                write!(f, "input too short: need {need} bytes, have {have}")
            }
            Self::TruncatedAt { offset, segment } => {
                write!(f, "truncated {segment} at offset {offset}")
            }
            Self::InvalidMarker { offset, marker } => {
                write!(
                    f,
                    "invalid codestream marker FF{marker:02X} at offset {offset}"
                )
            }
            Self::MissingRequiredMarker { marker } => {
                write!(f, "missing required codestream marker {marker}")
            }
            Self::InvalidSegment { offset, what } => {
                write!(f, "invalid marker segment at offset {offset}: {what}")
            }
            Self::InvalidSiz { what } => write!(f, "invalid SIZ segment: {what}"),
            Self::InvalidCod { what } => write!(f, "invalid COD segment: {what}"),
            Self::InvalidCap { what } => write!(f, "invalid CAP segment: {what}"),
            Self::InvalidCpf { what } => write!(f, "invalid CPF segment: {what}"),
            Self::Unsupported { what } => write!(f, "unsupported codestream header: {what}"),
            Self::HostAllocationFailed { bytes } => {
                write!(f, "codestream header allocation failed for {bytes} bytes")
            }
        }
    }
}

impl core::error::Error for J2kCodestreamHeaderError {}

/// Inspect a raw JPEG 2000 codestream main header without decoding tile data.
///
/// The main header, from SOC to the first SOT, is read with the parsers
/// [`crate::Image::new`] uses with default [`crate::DecodeSettings`], so
/// inspection rejects the main headers it rejects and reports the values
/// it uses. Inspection differs from it in these ways only:
///
/// - A main header without QCD is accepted; decoding needs QCD. Without
///   QCD, the step sizes of the components are not checked.
/// - Inspection reads POC, PLM and PPM segments as decoding does, but builds
///   neither decoding's indexes of their contents nor its per-component
///   table, and keeps no header. Decoding counts those, and the header it
///   keeps, against its memory limit for main-header metadata (512 MiB), so
///   a header near that limit can inspect but fail to open. Inspection
///   holds the per-component values and a small entry for each PLM and PPM
///   segment, of which there are at most 256 each.
/// - Tile-part headers, which can change a tile's coding styles and which
///   decoding also reads and checks, are not read.
///
/// # Errors
///
/// Returns an error when the input is not a codestream main header that
/// decoding accepts, apart from the differences above. Each
/// [`J2kCodestreamHeaderError`] variant says which faults it reports.
pub fn inspect_j2k_codestream_header(
    input: &[u8],
) -> Result<J2kCodestreamHeaderMetadata, J2kCodestreamHeaderError> {
    inspect_main_header(input).map(|inspected| inspected.metadata)
}

/// Inspect Part 15 CAP/CPF and main COD style facts without decoding tile data.
///
/// Returns `Ok(None)` for a valid codestream that does not advertise `Pcap15`.
/// The existing [`inspect_j2k_codestream_header`] metadata layout remains
/// unchanged; this expert API carries the additional Part 15 facts.
///
/// # Errors
///
/// Returns the errors of [`inspect_j2k_codestream_header`], which include
/// [`J2kCodestreamHeaderError::InvalidCap`] and
/// [`J2kCodestreamHeaderError::InvalidCpf`] for CAP and CPF values that are
/// duplicated, reserved or inconsistent with each other or with `Rsiz`, and
/// [`J2kCodestreamHeaderError::HostAllocationFailed`] when the CPF profile
/// words cannot be copied.
pub fn inspect_htj2k_capabilities(
    input: &[u8],
) -> Result<Option<Htj2kCapabilities>, J2kCodestreamHeaderError> {
    inspect_main_header(input)?.htj2k()
}

/// Inspect where the image and its tiles lie on the reference grid (SIZ
/// `XOsiz`, `YOsiz`, `XTOsiz`, `YTOsiz`, `XTsiz`, `YTsiz`) without decoding
/// tile data.
///
/// The existing [`inspect_j2k_codestream_header`] metadata layout remains
/// unchanged; this expert API carries the origins it omits.
///
/// # Errors
///
/// Returns the errors of [`inspect_j2k_codestream_header`].
pub fn inspect_j2k_reference_grid(
    input: &[u8],
) -> Result<J2kCodestreamReferenceGrid, J2kCodestreamHeaderError> {
    inspect_main_header(input).map(|inspected| inspected.reference_grid)
}

/// Where a codestream's image and tiles lie on the full-resolution reference
/// grid, from its SIZ marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct J2kCodestreamReferenceGrid {
    /// Offset of the image area from the grid's origin (`XOsiz`, `YOsiz`).
    pub image_origin: (u32, u32),
    /// Width and height of the image area (`Xsiz - XOsiz`, `Ysiz - YOsiz`).
    pub image_size: (u32, u32),
    /// Offset of the first tile from the grid's origin (`XTOsiz`, `YTOsiz`).
    pub tile_origin: (u32, u32),
    /// Nominal width and height of a tile (`XTsiz`, `YTsiz`).
    pub tile_size: (u32, u32),
    /// The sampling (`XRsiz`, `YRsiz`) of the grid decodes write: the one
    /// every component shares, or `(1, 1)` when the components' samplings
    /// differ and decodes upsample them onto the image area.
    pub output_sampling: (u8, u8),
}

/// Inspect the coding-style defaults of a codestream's main-header COD
/// marker (ITU-T T.800 A.6.1) without decoding tile data.
///
/// The existing [`inspect_j2k_codestream_header`] metadata layout remains
/// unchanged; this expert API carries the COD facts it omits. Tile-part COD
/// and COC markers can override these defaults for a tile or component.
///
/// # Errors
///
/// Returns the errors of [`inspect_j2k_codestream_header`], which include
/// [`J2kCodestreamHeaderError::InvalidCod`] when the progression order or the
/// code-block size is outside ITU-T T.800 Tables A.16 and A.18.
pub fn inspect_j2k_coding_style(
    input: &[u8],
) -> Result<J2kCodestreamCodingStyle, J2kCodestreamHeaderError> {
    inspect_main_header(input).map(|inspected| inspected.coding_style)
}

/// Coding-style defaults from a codestream's main-header COD marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct J2kCodestreamCodingStyle {
    /// Progression order from `SGcod` (ITU-T T.800 Table A.16): 0 LRCP,
    /// 1 RLCP, 2 RPCL, 3 PCRL or 4 CPRL.
    pub progression_order: u8,
    /// Number of quality layers from `SGcod`.
    pub quality_layers: u16,
    /// Number of wavelet decomposition levels from `SPcod`.
    pub decomposition_levels: u8,
    /// Nominal code-block width and height from `SPcod`.
    pub code_block_size: (u32, u32),
}

/// What inspection reads from a main header.
struct InspectedMainHeader<'a> {
    metadata: J2kCodestreamHeaderMetadata,
    reference_grid: J2kCodestreamReferenceGrid,
    coding_style: J2kCodestreamCodingStyle,
    capabilities: CapabilityMarkerState<'a>,
    /// The main COD's layer count and HT and mixed code-block style bits.
    cod_defaults: (u8, bool, bool),
}

impl InspectedMainHeader<'_> {
    fn htj2k(&self) -> Result<Option<Htj2kCapabilities>, J2kCodestreamHeaderError> {
        let (quality_layers, ht, mixed) = self.cod_defaults;
        self.capabilities
            .to_public(quality_layers, ht, mixed)
            .map_err(map_capability_error)
    }
}

/// Read the main header of `input` with the decoder's own walk and marker
/// parsers, so that inspection rejects what decoding rejects there and
/// reports the values decoding uses; see [`inspect_j2k_codestream_header`]
/// for the differences.
fn inspect_main_header(input: &[u8]) -> Result<InspectedMainHeader<'_>, J2kCodestreamHeaderError> {
    if !looks_like_j2k_codestream(input) {
        return Err(signature_error(input));
    }

    let mut reader = BitCursor::new(input);
    reader
        .pass_over(2)
        .ok_or(J2kCodestreamHeaderError::TooShort {
            need: 2,
            have: input.len(),
        })?;
    let mut position = MainHeaderPosition::default();
    let mut segments = codestream::read_main_header_segments(
        &mut reader,
        0,
        &mut position,
        MainHeaderUse::Inspect,
    )
    .map_err(|error| walk_error(error, input, position))?;
    check_segments(&mut segments, &reader)?;
    summarize(segments)
}

fn signature_error(input: &[u8]) -> J2kCodestreamHeaderError {
    match input {
        [] | [_] => J2kCodestreamHeaderError::TooShort {
            need: 2,
            have: input.len(),
        },
        [0xff, markers::SOC, ..] => {
            J2kCodestreamHeaderError::MissingRequiredMarker { marker: "SIZ" }
        }
        [0xff, marker, ..] | [marker, ..] => J2kCodestreamHeaderError::InvalidMarker {
            offset: 0,
            marker: *marker,
        },
    }
}

/// The checks decoding makes once its walk has read the main header, in its
/// order, but for requiring QCD: COD, Rsiz against CAP, the PLM and PPM
/// segments, then each component's step sizes.
fn check_segments(
    segments: &mut MainHeaderSegments<'_>,
    tile_parts: &BitCursor<'_>,
) -> Result<(), J2kCodestreamHeaderError> {
    if segments.cod.is_none() {
        return Err(J2kCodestreamHeaderError::MissingRequiredMarker { marker: "COD" });
    }
    segments
        .capabilities
        .validate_rsiz(segments.grid.capabilities)
        .map_err(map_capability_error)?;
    segments.check_plm(tile_parts).map_err(|failure| {
        series_error(
            failure,
            "PLM segments do not list whole packet lengths for each tile-part",
        )
    })?;
    segments.check_ppm().map_err(|failure| {
        series_error(
            failure,
            "PPM segments are out of sequence, or a packet header runs past them",
        )
    })?;
    segments.check_step_sizes().map_err(|(offset, error)| {
        resource_error(error).unwrap_or(J2kCodestreamHeaderError::InvalidSegment {
            offset,
            what: "QCD or QCC lacks step sizes for the decomposition levels",
        })
    })
}

fn summarize(
    segments: MainHeaderSegments<'_>,
) -> Result<InspectedMainHeader<'_>, J2kCodestreamHeaderError> {
    let Some(cod) = segments.cod.as_ref() else {
        return Err(J2kCodestreamHeaderError::MissingRequiredMarker { marker: "COD" });
    };
    let parameters = &cod.component_coding.parameters;
    let high_throughput = segments.is_htj2k();
    let reversible = segments
        .component_coding_parameters()
        .is_some_and(codestream::every_component_is_reversible);
    let cod_defaults = (
        cod.layer_count,
        parameters.code_block_style.high_throughput(),
        parameters.code_block_style.mixed(),
    );
    let coding_style = J2kCodestreamCodingStyle {
        progression_order: cod.progression_order as u8,
        quality_layers: u16::from(cod.layer_count),
        decomposition_levels: parameters.decomposition_levels,
        code_block_size: (
            1 << parameters.code_block_exponents.width,
            1 << parameters.code_block_exponents.height,
        ),
    };
    let resolution_levels = parameters.decomposition_levels + 1;
    let has_mct = cod.multiple_component_transformation;

    let size = &segments.grid;
    let component_parameters = component_headers(&size.components)?;
    let component_len = component_parameters.len();
    let dimensions = (size.image_area_size().width, size.image_area_size().height);
    let tile_size = (size.tile_size.width, size.tile_size.height);
    let metadata = J2kCodestreamHeaderMetadata {
        dimensions,
        components: u16::try_from(component_len).map_err(|_| {
            J2kCodestreamHeaderError::InvalidSiz {
                what: "component count exceeds JPEG 2000 limit",
            }
        })?,
        bit_depth: component_parameters
            .iter()
            .map(|component| component.bit_depth)
            .max()
            .unwrap_or(0),
        tile_size,
        tile_count: (size.tiles_across(), size.tiles_down()),
        component_info: component_parameters,
        resolution_levels,
        has_mct,
        reversible,
        high_throughput,
    };
    let reference_grid = J2kCodestreamReferenceGrid {
        image_origin: (size.image_offset.x, size.image_offset.y),
        image_size: dimensions,
        tile_origin: (size.first_tile_offset.x, size.first_tile_offset.y),
        tile_size,
        output_sampling: crate::image::shared_sampling(
            metadata
                .component_info
                .iter()
                .map(|component| (component.x_rsiz, component.y_rsiz)),
        ),
    };
    Ok(InspectedMainHeader {
        metadata,
        reference_grid,
        coding_style,
        capabilities: segments.capabilities,
        cod_defaults,
    })
}

/// Borrowed main-header fields shared with the facade. The descriptors
/// are read from SIZ and include components omitted from decoded output.
#[doc(hidden)]
pub struct ParsedCodestreamHeader<'a> {
    size: &'a codestream::ImageAndTileGrid,
    /// Resolution levels in the main COD.
    pub resolution_levels: u8,
    /// Multi-component transform selected by COD.
    pub has_mct: bool,
    /// Whether all effective component wavelets are reversible.
    pub reversible: bool,
    /// Part 15 declaration or high-throughput block coding.
    pub high_throughput: bool,
}

impl ParsedCodestreamHeader<'_> {
    /// Number of tiles on the reference grid.
    #[must_use]
    pub fn tile_count(&self) -> (u32, u32) {
        (self.size.tiles_across(), self.size.tiles_down())
    }

    /// Validated component precision, signedness and sampling in file order.
    pub fn components(&self) -> impl ExactSizeIterator<Item = J2kCodestreamComponentHeader> + '_ {
        self.size.components.iter().copied().map(component_header)
    }
}

impl crate::Image<'_> {
    /// Main COD values from an already parsed image, before tile overrides.
    #[doc(hidden)]
    #[must_use]
    pub fn coding_style(&self) -> J2kCodestreamCodingStyle {
        let cod = &self.main_header.coding_defaults;
        let parameters = &cod.component_coding.parameters;
        J2kCodestreamCodingStyle {
            progression_order: cod.progression_order as u8,
            quality_layers: u16::from(cod.layer_count),
            decomposition_levels: parameters.decomposition_levels,
            code_block_size: (
                1 << parameters.code_block_exponents.width,
                1 << parameters.code_block_exponents.height,
            ),
        }
    }

    /// Borrow the validated main header without reading the input or
    /// allocating another array of component descriptors.
    #[doc(hidden)]
    #[must_use]
    pub fn codestream_header(&self) -> ParsedCodestreamHeader<'_> {
        let main_header = &self.main_header;
        let cod = &main_header.coding_defaults;
        ParsedCodestreamHeader {
            size: &main_header.grid,
            resolution_levels: cod.component_coding.parameters.decomposition_levels + 1,
            has_mct: cod.multiple_component_transformation,
            reversible: codestream::every_component_is_reversible(
                main_header
                    .components
                    .iter()
                    .map(|component| &component.coding.parameters),
            ),
            high_throughput: main_header.high_throughput,
        }
    }
}

fn component_headers(
    components: &[crate::j2c::codestream::SizComponent],
) -> Result<Vec<J2kCodestreamComponentHeader>, J2kCodestreamHeaderError> {
    let component_bytes = components
        .len()
        .checked_mul(core::mem::size_of::<J2kCodestreamComponentHeader>())
        .ok_or(J2kCodestreamHeaderError::HostAllocationFailed { bytes: usize::MAX })?;
    let mut headers = Vec::new();
    headers.try_reserve_exact(components.len()).map_err(|_| {
        J2kCodestreamHeaderError::HostAllocationFailed {
            bytes: component_bytes,
        }
    })?;
    headers.extend(components.iter().copied().map(component_header));
    Ok(headers)
}

fn component_header(component: codestream::SizComponent) -> J2kCodestreamComponentHeader {
    J2kCodestreamComponentHeader {
        bit_depth: component.depth.bits,
        signed: component.depth.signed,
        x_rsiz: component.separation_x.get(),
        y_rsiz: component.separation_y.get(),
    }
}

fn map_capability_error(error: CapabilityMarkerError) -> J2kCodestreamHeaderError {
    match error {
        CapabilityMarkerError::Cap(what) => J2kCodestreamHeaderError::InvalidCap { what },
        CapabilityMarkerError::Cpf(what) => J2kCodestreamHeaderError::InvalidCpf { what },
        CapabilityMarkerError::Allocation { bytes } => {
            J2kCodestreamHeaderError::HostAllocationFailed { bytes }
        }
    }
}

/// The inspection error for a main header the decoder's walk rejected at
/// `position`.
fn walk_error(
    error: DecodeError,
    input: &[u8],
    position: MainHeaderPosition,
) -> J2kCodestreamHeaderError {
    let offset = position.marker_offset;
    if let DecodeError::Marker(MarkerError::Expected(marker) | MarkerError::Missing(marker)) = error
    {
        return J2kCodestreamHeaderError::MissingRequiredMarker { marker };
    }
    if let Some(error) = resource_error(error) {
        return error;
    }
    let Some(marker) = position.marker else {
        // No marker starts where the walk needs one.
        return match input.get(offset) {
            Some(&byte) if byte != 0xFF => J2kCodestreamHeaderError::InvalidMarker {
                offset,
                marker: byte,
            },
            _ => J2kCodestreamHeaderError::TruncatedAt {
                offset,
                segment: "marker",
            },
        };
    };
    match error {
        DecodeError::Marker(MarkerError::Unsupported) => {
            return unexpected_marker_error(marker, offset);
        }
        DecodeError::Decoding(DecodingError::UnsupportedFeature(what)) => {
            return J2kCodestreamHeaderError::Unsupported { what };
        }
        _ => {}
    }

    let segment = markers::name(marker);
    let length_offset = offset + 2;
    if segment_runs_past(input, length_offset) {
        return J2kCodestreamHeaderError::TruncatedAt {
            offset: length_offset,
            segment,
        };
    }
    match (marker, error) {
        (markers::SIZ, error) => J2kCodestreamHeaderError::InvalidSiz {
            what: siz_error(error),
        },
        (markers::COD, _) => J2kCodestreamHeaderError::InvalidCod {
            what: "COD segment is outside ITU-T T.800 Tables A.12 to A.21",
        },
        (markers::CAP, DecodeError::Marker(MarkerError::ParseFailure(what))) if what != "CAP" => {
            J2kCodestreamHeaderError::InvalidCap { what }
        }
        (markers::CPF, DecodeError::Marker(MarkerError::ParseFailure(what))) if what != "CPF" => {
            J2kCodestreamHeaderError::InvalidCpf { what }
        }
        _ => J2kCodestreamHeaderError::InvalidSegment {
            offset: length_offset,
            what: "marker segment is malformed",
        },
    }
}

/// Whether the input ends before the length field at `length_offset`, or
/// before the end that length declares.
fn segment_runs_past(input: &[u8], length_offset: usize) -> bool {
    input
        .get(length_offset..length_offset + 2)
        .is_none_or(|length| {
            length_offset + usize::from(u16::from_be_bytes([length[0], length[1]])) > input.len()
        })
}

/// The inspection error for a main header holding `marker`, at `offset`,
/// which the decoder's walk does not take there.
fn unexpected_marker_error(marker: u8, offset: usize) -> J2kCodestreamHeaderError {
    match marker {
        // The tile-part data starts without a tile-part header.
        markers::SOD | markers::EOC => {
            J2kCodestreamHeaderError::MissingRequiredMarker { marker: "SOT" }
        }
        // Markers ITU-T T.800 defines but does not allow in a main header,
        // and codes that are not markers (T.800 A.1).
        markers::SOC
        | markers::SIZ
        | markers::PLT
        | markers::PPT
        | markers::SOP
        | markers::EPH
        | 0x00..=0x2F
        | 0xFF => J2kCodestreamHeaderError::InvalidMarker { offset, marker },
        _ => J2kCodestreamHeaderError::Unsupported {
            what: "main header holds a marker outside ITU-T T.800 and T.814",
        },
    }
}

fn siz_error(error: DecodeError) -> &'static str {
    match error {
        DecodeError::Validation(ValidationError::InvalidDimensions) => {
            "image or tile geometry is outside the reference grid, or the image has no samples"
        }
        DecodeError::Tile(TileError::InvalidOffsets) => {
            "tile origin is inconsistent with the image origin"
        }
        DecodeError::Validation(ValidationError::InvalidComponentMetadata) => {
            "component count, precision or sampling is invalid"
        }
        DecodeError::Validation(ValidationError::TooManyChannels) => {
            "component count exceeds JPEG 2000 limit"
        }
        DecodeError::Validation(ValidationError::TooManyTiles) => "image has too many tiles",
        _ => "SIZ segment is malformed",
    }
}

/// The inspection error for PLM or PPM segments that do not make a series
/// decoding reads: `what`, at the segment where the reading stopped.
fn series_error(failure: SegmentFailure, what: &'static str) -> J2kCodestreamHeaderError {
    resource_error(failure.error).unwrap_or(J2kCodestreamHeaderError::InvalidSegment {
        offset: failure.length_offset,
        what,
    })
}

/// The inspection error for a decoder memory limit or allocation failure.
fn resource_error(error: DecodeError) -> Option<J2kCodestreamHeaderError> {
    match error {
        DecodeError::AllocationTooLarge { requested, .. } => {
            Some(J2kCodestreamHeaderError::HostAllocationFailed { bytes: requested })
        }
        DecodeError::HostAllocationFailed { bytes, .. } => {
            Some(J2kCodestreamHeaderError::HostAllocationFailed { bytes })
        }
        // The decoder does not report the size of these.
        DecodeError::Validation(ValidationError::ImageTooLarge)
        | DecodeError::Decoding(DecodingError::HostAllocationFailed) => {
            Some(J2kCodestreamHeaderError::HostAllocationFailed { bytes: 0 })
        }
        _ => None,
    }
}

/// Return whether bytes start like a raw JPEG 2000 codestream: the SOC
/// marker followed by SIZ, which ITU-T T.800 A.5 requires right after SOC.
/// [`crate::Image::new`] takes such input as a codestream.
#[must_use]
pub fn looks_like_j2k_codestream(input: &[u8]) -> bool {
    input.starts_with(crate::CODESTREAM_START)
}

#[cfg(test)]
mod agreement_tests;
#[cfg(test)]
mod error_tests;

#[cfg(test)]
mod tests {
    use super::{
        inspect_j2k_codestream_header, inspect_j2k_coding_style, J2kCodestreamHeaderError,
    };
    use alloc::{vec, vec::Vec};

    #[test]
    fn raw_detection_requires_siz_immediately_after_soc() {
        let valid = minimal_codestream();
        let mut early_comment = valid.clone();
        early_comment.splice(2..2, [0xff, 0x64, 0, 5, 0, 1, b'x']);
        assert!(super::looks_like_j2k_codestream(&valid));
        for input in [&early_comment[..], &valid[..2], &valid[..3]] {
            assert!(!super::looks_like_j2k_codestream(input));
            assert!(matches!(
                inspect_j2k_codestream_header(input),
                Err(J2kCodestreamHeaderError::MissingRequiredMarker { marker: "SIZ" })
            ));
        }
        assert!(matches!(
            crate::Image::new(&early_comment, &crate::DecodeSettings::default()),
            Err(crate::DecodeError::Format(
                crate::FormatError::InvalidSignature
            ))
        ));
    }

    /// Offset of the first COD payload byte (`Scod`) in `bytes`.
    fn cod_payload_offset(bytes: &[u8]) -> usize {
        bytes
            .windows(2)
            .position(|marker| marker == [0xFF, 0x52])
            .expect("COD marker")
            + 4
    }

    #[test]
    fn inspect_coding_style_reports_main_cod_defaults() {
        let style = inspect_j2k_coding_style(&minimal_codestream()).expect("coding style");

        assert_eq!(style.progression_order, 0);
        assert_eq!(style.quality_layers, 1);
        assert_eq!(style.decomposition_levels, 5);
        assert_eq!(style.code_block_size, (64, 64));
    }

    #[test]
    fn inspect_coding_style_reads_progression_layers_and_block_size() {
        let mut bytes = minimal_codestream();
        let cod = cod_payload_offset(&bytes);
        bytes[cod + 1] = 2; // RPCL
        bytes[cod + 3] = 3; // three quality layers
        bytes[cod + 5] = 2; // two decomposition levels
        bytes[cod + 6] = 3; // 32-wide code-blocks
        bytes[cod + 7] = 2; // 16-high code-blocks

        let style = inspect_j2k_coding_style(&bytes).expect("coding style");

        assert_eq!(style.progression_order, 2);
        assert_eq!(style.quality_layers, 3);
        assert_eq!(style.decomposition_levels, 2);
        assert_eq!(style.code_block_size, (32, 16));
    }

    #[test]
    fn inspect_coding_style_rejects_values_outside_the_cod_tables() {
        let mut bytes = minimal_codestream();
        let cod = cod_payload_offset(&bytes);
        bytes[cod + 1] = 5;
        let err = inspect_j2k_coding_style(&bytes).expect_err("progression order 5");
        assert!(matches!(err, J2kCodestreamHeaderError::InvalidCod { .. }));

        let mut bytes = minimal_codestream();
        bytes[cod + 6] = 7; // a 512-wide code-block
        bytes[cod + 7] = 5; // with a 128-high one exceeds 4096 samples
        let err = inspect_j2k_coding_style(&bytes).expect_err("oversized code-block");
        assert!(matches!(err, J2kCodestreamHeaderError::InvalidCod { .. }));

        // Header inspection rejects what the decoder rejects.
        let err = inspect_j2k_codestream_header(&bytes).expect_err("oversized code-block");
        assert!(matches!(err, J2kCodestreamHeaderError::InvalidCod { .. }));
    }

    #[test]
    fn inspect_j2k_codestream_header_accepts_minimal_main_header() {
        let main_header = inspect_j2k_codestream_header(&minimal_codestream()).expect("header");

        assert_eq!(main_header.dimensions, (128, 64));
        assert_eq!(main_header.components, 3);
        assert_eq!(main_header.bit_depth, 8);
        assert_eq!(main_header.tile_size, (64, 64));
        assert_eq!(main_header.tile_count, (2, 1));
        assert_eq!(main_header.resolution_levels, 6);
        assert!(main_header.reversible);
    }

    #[test]
    fn inspect_skips_parameterless_reserved_main_header_markers() {
        let mut bytes = minimal_codestream();
        let sot = bytes
            .windows(2)
            .position(|marker| marker == [0xFF, 0x90])
            .expect("SOT marker");
        bytes.splice(sot..sot, [0xFF, 0x30]);

        let main_header =
            inspect_j2k_codestream_header(&bytes).expect("header with reserved marker");

        assert_eq!(main_header.dimensions, (128, 64));
    }

    #[test]
    fn inspect_rejects_zero_component_sampling() {
        let mut bytes = minimal_codestream();
        rewrite_component_sampling(&mut bytes, 0, 0, 1);

        let err = inspect_j2k_codestream_header(&bytes).expect_err("zero sampling must reject");

        assert!(matches!(err, J2kCodestreamHeaderError::InvalidSiz { .. }));
    }

    #[test]
    fn inspect_accepts_large_dimensions() {
        let mut bytes = minimal_codestream();
        rewrite_siz_u32(&mut bytes, 2, 60_001);

        let main_header = inspect_j2k_codestream_header(&bytes).expect("large width is valid");
        assert_eq!(main_header.dimensions, (60_001, 64));
    }

    #[test]
    fn inspect_rejects_tile_origin_after_image_origin() {
        let mut bytes = minimal_codestream();
        rewrite_siz_u32(&mut bytes, 26, 1);

        let err = inspect_j2k_codestream_header(&bytes).expect_err("bad tile origin must reject");

        assert!(matches!(err, J2kCodestreamHeaderError::InvalidSiz { .. }));
    }

    #[test]
    fn inspect_accepts_tile_extending_beyond_reference_grid() {
        let mut bytes = minimal_codestream();
        rewrite_siz_u32(&mut bytes, 2, u32::MAX);
        rewrite_siz_u32(&mut bytes, 10, u32::MAX - 1);
        rewrite_siz_u32(&mut bytes, 18, 10);
        rewrite_siz_u32(&mut bytes, 26, u32::MAX - 2);

        let main_header = inspect_j2k_codestream_header(&bytes).expect("tile is clipped to image");
        assert_eq!(main_header.dimensions, (1, 64));
        assert_eq!(main_header.tile_count, (1, 1));
    }

    #[test]
    fn inspect_rejects_excessive_tile_count() {
        let mut bytes = minimal_codestream();
        rewrite_siz_u32(&mut bytes, 2, 257);
        rewrite_siz_u32(&mut bytes, 6, 257);
        rewrite_siz_u32(&mut bytes, 18, 1);
        rewrite_siz_u32(&mut bytes, 22, 1);

        let err = inspect_j2k_codestream_header(&bytes).expect_err("tile count must reject");

        assert!(matches!(err, J2kCodestreamHeaderError::InvalidSiz { .. }));
    }

    #[test]
    fn inspect_accepts_legal_38_bit_component_metadata() {
        let mut bytes = minimal_codestream();
        rewrite_component_descriptor(&mut bytes, 0, 0x25);
        rewrite_component_descriptor(&mut bytes, 1, 0x80 | 0x25);

        let main_header = inspect_j2k_codestream_header(&bytes).expect("legal 38-bit SIZ inspect");

        assert_eq!(main_header.bit_depth, 38);
        assert_eq!(main_header.component_info[0].bit_depth, 38);
        assert!(!main_header.component_info[0].signed);
        assert_eq!(main_header.component_info[1].bit_depth, 38);
        assert!(main_header.component_info[1].signed);
    }

    fn minimal_codestream() -> Vec<u8> {
        let mut bytes = vec![0xFF, 0x4F];
        let mut siz = Vec::new();
        push_u16(&mut siz, 0);
        push_u32(&mut siz, 128);
        push_u32(&mut siz, 64);
        push_u32(&mut siz, 0);
        push_u32(&mut siz, 0);
        push_u32(&mut siz, 64);
        push_u32(&mut siz, 64);
        push_u32(&mut siz, 0);
        push_u32(&mut siz, 0);
        push_u16(&mut siz, 3);
        for _ in 0..3 {
            siz.extend_from_slice(&[0x07, 0x01, 0x01]);
        }
        bytes.extend_from_slice(&[0xFF, 0x51]);
        push_u16(
            &mut bytes,
            u16::try_from(siz.len() + 2).expect("test SIZ segment length fits u16"),
        );
        bytes.extend_from_slice(&siz);

        let cod = [0x00, 0x00, 0x00, 0x01, 0x01, 0x05, 0x04, 0x04, 0x00, 0x01];
        bytes.extend_from_slice(&[0xFF, 0x52]);
        push_u16(
            &mut bytes,
            u16::try_from(cod.len() + 2).expect("test COD segment length fits u16"),
        );
        bytes.extend_from_slice(&cod);
        bytes.extend_from_slice(&[0xFF, 0x90, 0x00, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
        bytes
    }

    fn push_u16(out: &mut Vec<u8>, value: u16) {
        out.extend_from_slice(&value.to_be_bytes());
    }

    fn push_u32(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_be_bytes());
    }

    fn rewrite_siz_u32(bytes: &mut [u8], payload_offset: usize, value: u32) {
        let siz = bytes
            .windows(2)
            .position(|marker| marker == [0xFF, 0x51])
            .expect("SIZ marker");
        let offset = siz + 4 + payload_offset;
        bytes[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
    }

    fn rewrite_component_sampling(bytes: &mut [u8], component: usize, x_rsiz: u8, y_rsiz: u8) {
        let siz = bytes
            .windows(2)
            .position(|marker| marker == [0xFF, 0x51])
            .expect("SIZ marker");
        let component_offset = siz + 40 + component * 3;
        bytes[component_offset + 1] = x_rsiz;
        bytes[component_offset + 2] = y_rsiz;
    }

    fn rewrite_component_descriptor(bytes: &mut [u8], component: usize, descriptor: u8) {
        let siz = bytes
            .windows(2)
            .position(|marker| marker == [0xFF, 0x51])
            .expect("SIZ marker");
        bytes[siz + 40 + component * 3] = descriptor;
    }
}
