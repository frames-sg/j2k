// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lightweight JPEG 2000 codestream header inspection.

extern crate alloc;

use alloc::vec::Vec;
use core::fmt;

use crate::j2c::capabilities::{CapabilityMarkerError, CapabilityMarkerState, Htj2kCapabilities};
use crate::j2c::codestream;
use crate::{MAX_J2K_SPEC_COMPONENTS, MAX_J2K_TILE_COUNT};

const MARKER_SOC: u8 = 0x4F;
const MARKER_CAP: u8 = 0x50;
const MARKER_SIZ: u8 = 0x51;
const MARKER_COD: u8 = 0x52;
const MARKER_CPF: u8 = 0x59;
const MARKER_SOT: u8 = 0x90;
const MARKER_SOD: u8 = 0x93;
const MARKER_EOC: u8 = 0xD9;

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
    /// Whether COD enables a multi-component transform.
    pub has_mct: bool,
    /// Whether COD selects the reversible 5/3 transform.
    pub reversible: bool,
    /// Whether the codestream advertises high-throughput block coding.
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
    /// Input ended while reading a marker or marker segment.
    TruncatedAt {
        /// Byte offset where the truncated segment begins.
        offset: usize,
        /// Segment being read.
        segment: &'static str,
    },
    /// A codestream marker did not start with `0xFF`.
    InvalidMarker {
        /// Byte offset of the invalid marker.
        offset: usize,
        /// Byte found where the marker code was expected.
        marker: u8,
    },
    /// A required codestream marker was absent.
    MissingRequiredMarker {
        /// Missing marker name.
        marker: &'static str,
    },
    /// A generic marker segment was malformed.
    InvalidSegment {
        /// Byte offset of the segment length.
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
    /// The header is valid, but outside the public inspection contract.
    Unsupported {
        /// Description of the unsupported feature.
        what: &'static str,
    },
    /// The host allocator rejected bounded per-component header metadata.
    HostAllocationFailed {
        /// Requested metadata byte count.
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
/// This helper reads SIZ/COD metadata and stops at SOT/SOD/EOC. It intentionally
/// does not require full decode headers such as QCD, so callers can inspect the
/// same lightweight codestreams that later decode construction may reject.
///
/// # Errors
///
/// Returns an error when required markers are missing, truncated, or inconsistent.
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
/// Returns an error when required main-header markers or CAP/CPF values are
/// missing, truncated, duplicated, reserved, or internally inconsistent.
pub fn inspect_htj2k_capabilities(
    input: &[u8],
) -> Result<Option<Htj2kCapabilities>, J2kCodestreamHeaderError> {
    inspect_main_header(input).map(|inspected| inspected.htj2k)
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
/// Returns the errors of [`inspect_j2k_codestream_header`], or
/// [`J2kCodestreamHeaderError::InvalidCod`] when the progression order or the
/// code-block size is outside ITU-T T.800 Tables A.16 and A.18.
pub fn inspect_j2k_coding_style(
    input: &[u8],
) -> Result<J2kCodestreamCodingStyle, J2kCodestreamHeaderError> {
    let cod = inspect_main_header(input)?.cod;
    if cod.progression_order > MAX_PROGRESSION_ORDER {
        return Err(J2kCodestreamHeaderError::InvalidCod {
            what: "progression order is outside Table A.16",
        });
    }
    let (width_exponent, height_exponent) = cod.code_block_exponents;
    if !crate::j2c::codestream::code_block_exponents_are_valid(width_exponent, height_exponent) {
        return Err(J2kCodestreamHeaderError::InvalidCod {
            what: "code-block size is outside Table A.18",
        });
    }
    Ok(J2kCodestreamCodingStyle {
        progression_order: cod.progression_order,
        quality_layers: u16::from(cod.quality_layers),
        decomposition_levels: cod.resolution_levels.saturating_sub(1),
        code_block_size: (1 << width_exponent, 1 << height_exponent),
    })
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

/// Largest progression-order value in ITU-T T.800 Table A.16 (CPRL).
const MAX_PROGRESSION_ORDER: u8 = 4;

struct InspectedMainHeader {
    metadata: J2kCodestreamHeaderMetadata,
    htj2k: Option<Htj2kCapabilities>,
    reference_grid: J2kCodestreamReferenceGrid,
    cod: ParsedCod,
}

fn inspect_main_header(input: &[u8]) -> Result<InspectedMainHeader, J2kCodestreamHeaderError> {
    if !looks_like_j2k_codestream(input) {
        return Err(signature_error(input));
    }

    let mut offset = 2usize;
    let mut siz = None;
    let mut cod = None;
    let mut capabilities = CapabilityMarkerState::default();
    let mut terminated = false;

    while offset < input.len() {
        let marker = read_marker(input, &mut offset)?;
        match marker {
            MARKER_SOT | MARKER_SOD | MARKER_EOC => {
                terminated = true;
                break;
            }
            MARKER_SIZ => {
                let payload = read_segment_payload(input, &mut offset, "SIZ")?;
                siz = Some(parse_siz(payload)?);
            }
            MARKER_COD => {
                let payload = read_segment_payload(input, &mut offset, "COD")?;
                cod = Some(parse_cod(payload)?);
            }
            MARKER_CAP => {
                let payload = read_segment_payload(input, &mut offset, "CAP")?;
                capabilities
                    .record_cap(payload)
                    .map_err(map_capability_error)?;
            }
            MARKER_CPF => {
                let payload = read_segment_payload(input, &mut offset, "CPF")?;
                capabilities
                    .record_cpf(payload)
                    .map_err(map_capability_error)?;
            }
            0x30..=0x3F => {}
            _ => {
                let _ = read_segment_payload(input, &mut offset, "segment")?;
            }
        }
    }

    if !terminated {
        return Err(J2kCodestreamHeaderError::TruncatedAt {
            offset,
            segment: "main header terminator",
        });
    }

    let siz = siz.ok_or(J2kCodestreamHeaderError::MissingRequiredMarker { marker: "SIZ" })?;
    capabilities
        .validate_rsiz(siz.rsiz)
        .map_err(map_capability_error)?;
    let high_throughput_cap = capabilities.high_throughput();
    let cod = cod
        .ok_or(J2kCodestreamHeaderError::MissingRequiredMarker { marker: "COD" })?
        .with_high_throughput_cap(high_throughput_cap);
    let htj2k = capabilities
        .to_public(
            cod.quality_layers,
            cod.default_ht_block_coding,
            cod.default_mixed_block_coding,
        )
        .map_err(map_capability_error)?;

    let reference_grid = J2kCodestreamReferenceGrid {
        image_origin: siz.image_origin,
        image_size: siz.dimensions,
        tile_origin: siz.tile_origin,
        tile_size: siz.tile_size,
        output_sampling: crate::image::shared_sampling(
            siz.component_info
                .iter()
                .map(|component| (component.x_rsiz, component.y_rsiz)),
        ),
    };
    Ok(InspectedMainHeader {
        cod,
        reference_grid,
        metadata: J2kCodestreamHeaderMetadata {
            dimensions: siz.dimensions,
            components: siz.components,
            bit_depth: siz.bit_depth,
            tile_size: siz.tile_size,
            tile_count: siz.tile_count,
            component_info: siz.component_info,
            resolution_levels: cod.resolution_levels,
            has_mct: cod.has_mct,
            reversible: cod.reversible,
            high_throughput: cod.high_throughput,
        },
        htj2k,
    })
}

/// Borrowed main-header fields shared with the facade. The descriptors
/// are read from SIZ and include components omitted from decoded output.
#[doc(hidden)]
pub struct ParsedCodestreamHeader<'a> {
    size: &'a codestream::SizeData,
    /// Resolution levels in the main COD.
    pub resolution_levels: u8,
    /// Multi-component transform selected by COD.
    pub has_mct: bool,
    /// Whether COD selects the reversible 5/3 transform.
    pub reversible: bool,
    /// Part 15 declaration or high-throughput block coding in COD.
    pub high_throughput: bool,
}

impl ParsedCodestreamHeader<'_> {
    /// Number of tiles on the reference grid.
    #[must_use]
    pub fn tile_count(&self) -> (u32, u32) {
        (self.size.num_x_tiles(), self.size.num_y_tiles())
    }

    /// Validated component precision, signedness and sampling in file order.
    pub fn components(&self) -> impl ExactSizeIterator<Item = J2kCodestreamComponentHeader> + '_ {
        self.size
            .component_sizes
            .iter()
            .copied()
            .map(component_header)
    }
}

impl crate::Image<'_> {
    /// Main COD values from an already parsed image, before tile overrides.
    #[doc(hidden)]
    #[must_use]
    pub fn coding_style(&self) -> J2kCodestreamCodingStyle {
        let cod = &self.header.global_coding_style;
        let parameters = &cod.component_parameters.parameters;
        J2kCodestreamCodingStyle {
            progression_order: cod.progression_order.code(),
            quality_layers: u16::from(cod.num_layers),
            decomposition_levels: parameters.num_decomposition_levels,
            code_block_size: (
                1 << parameters.code_block_width,
                1 << parameters.code_block_height,
            ),
        }
    }

    /// Borrow the validated main header without reading the input or
    /// allocating another array of component descriptors.
    #[doc(hidden)]
    #[must_use]
    pub fn codestream_header(&self) -> ParsedCodestreamHeader<'_> {
        let header = &self.header;
        let cod = &header.global_coding_style;
        ParsedCodestreamHeader {
            size: &header.size_data,
            resolution_levels: cod.component_parameters.parameters.num_resolution_levels,
            has_mct: cod.mct,
            reversible: cod.component_parameters.parameters.transformation
                == codestream::WaveletTransform::Reversible53,
            high_throughput: header.declares_part15 || self.uses_high_throughput_block_coding(),
        }
    }
}

fn component_header(component: codestream::ComponentSizeInfo) -> J2kCodestreamComponentHeader {
    J2kCodestreamComponentHeader {
        bit_depth: component.precision,
        signed: component.signed,
        x_rsiz: component.horizontal_resolution,
        y_rsiz: component.vertical_resolution,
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

fn signature_error(input: &[u8]) -> J2kCodestreamHeaderError {
    match input {
        [] | [_] => J2kCodestreamHeaderError::TooShort {
            need: 2,
            have: input.len(),
        },
        [0xff, MARKER_SOC, ..] => J2kCodestreamHeaderError::MissingRequiredMarker { marker: "SIZ" },
        [_, marker, ..] => J2kCodestreamHeaderError::InvalidMarker {
            offset: 0,
            marker: *marker,
        },
    }
}

/// Return whether the input starts with the raw JPEG 2000 signature,
/// SOC followed immediately by SIZ.
#[must_use]
pub fn looks_like_j2k_codestream(input: &[u8]) -> bool {
    input.starts_with(crate::CODESTREAM_MAGIC)
}

#[derive(Debug, Clone)]
struct ParsedSiz {
    rsiz: u16,
    image_origin: (u32, u32),
    tile_origin: (u32, u32),
    dimensions: (u32, u32),
    components: u16,
    bit_depth: u8,
    tile_size: (u32, u32),
    tile_count: (u32, u32),
    component_info: Vec<J2kCodestreamComponentHeader>,
}

#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the flags preserve independent COD and CAP facts for header inspection"
)]
struct ParsedCod {
    resolution_levels: u8,
    quality_layers: u8,
    progression_order: u8,
    /// Code-block width and height exponents (`xcb + 2`, `ycb + 2`), as coded.
    code_block_exponents: (u16, u16),
    has_mct: bool,
    reversible: bool,
    high_throughput: bool,
    default_ht_block_coding: bool,
    default_mixed_block_coding: bool,
}

impl ParsedCod {
    const fn with_high_throughput_cap(mut self, high_throughput_cap: bool) -> Self {
        self.high_throughput |= high_throughput_cap;
        self
    }
}

fn read_marker(input: &[u8], offset: &mut usize) -> Result<u8, J2kCodestreamHeaderError> {
    if *offset + 2 > input.len() {
        return Err(J2kCodestreamHeaderError::TruncatedAt {
            offset: *offset,
            segment: "marker",
        });
    }
    if input[*offset] != 0xFF {
        return Err(J2kCodestreamHeaderError::InvalidMarker {
            offset: *offset,
            marker: input[*offset],
        });
    }
    let marker = input[*offset + 1];
    *offset += 2;
    Ok(marker)
}

fn read_segment_payload<'a>(
    input: &'a [u8],
    offset: &mut usize,
    segment: &'static str,
) -> Result<&'a [u8], J2kCodestreamHeaderError> {
    if *offset + 2 > input.len() {
        return Err(J2kCodestreamHeaderError::TruncatedAt {
            offset: *offset,
            segment,
        });
    }
    let length = u16::from_be_bytes([input[*offset], input[*offset + 1]]) as usize;
    if length < 2 {
        return Err(J2kCodestreamHeaderError::InvalidSegment {
            offset: *offset,
            what: "segment length smaller than header",
        });
    }
    let start = *offset + 2;
    let end = *offset + length;
    if end > input.len() {
        return Err(J2kCodestreamHeaderError::TruncatedAt {
            offset: *offset,
            segment,
        });
    }
    *offset = end;
    Ok(&input[start..end])
}

struct SizGeometry {
    x_size: u32,
    y_size: u32,
    x_origin: u32,
    y_origin: u32,
    tile_width: u32,
    tile_height: u32,
    tile_x_origin: u32,
    tile_y_origin: u32,
}

type SizDimensionsAndTileCount = ((u32, u32), (u32, u32));

fn parse_siz(payload: &[u8]) -> Result<ParsedSiz, J2kCodestreamHeaderError> {
    if payload.len() < 36 {
        return Err(J2kCodestreamHeaderError::InvalidSiz {
            what: "payload shorter than fixed SIZ header",
        });
    }
    let geometry = SizGeometry {
        x_size: read_u32(payload, 2),
        y_size: read_u32(payload, 6),
        x_origin: read_u32(payload, 10),
        y_origin: read_u32(payload, 14),
        tile_width: read_u32(payload, 18),
        tile_height: read_u32(payload, 22),
        tile_x_origin: read_u32(payload, 26),
        tile_y_origin: read_u32(payload, 30),
    };
    let component_count = read_u16(payload, 34);

    let required_len = usize::from(component_count)
        .checked_mul(3)
        .and_then(|component_bytes| 36usize.checked_add(component_bytes))
        .ok_or(J2kCodestreamHeaderError::InvalidSiz {
            what: "component descriptor length overflows",
        })?;
    if payload.len() < required_len {
        return Err(J2kCodestreamHeaderError::InvalidSiz {
            what: "component descriptors truncated",
        });
    }
    let ((width, height), (tiles_x, tiles_y)) = validate_siz_geometry(&geometry, component_count)?;

    let mut bit_depth = 0u8;
    let component_len = usize::from(component_count);
    let component_bytes = component_len
        .checked_mul(core::mem::size_of::<J2kCodestreamComponentHeader>())
        .ok_or(J2kCodestreamHeaderError::HostAllocationFailed { bytes: usize::MAX })?;
    let mut component_info = Vec::new();
    component_info
        .try_reserve_exact(component_len)
        .map_err(|_| J2kCodestreamHeaderError::HostAllocationFailed {
            bytes: component_bytes,
        })?;
    for idx in 0..component_len {
        let ssiz = payload[36 + idx * 3];
        let precision = (ssiz & 0x7F) + 1;
        let x_rsiz = payload[36 + idx * 3 + 1];
        let y_rsiz = payload[36 + idx * 3 + 2];
        if x_rsiz == 0 || y_rsiz == 0 {
            return Err(J2kCodestreamHeaderError::InvalidSiz {
                what: "component sampling factors must be non-zero",
            });
        }
        bit_depth = bit_depth.max(precision);
        component_info.push(J2kCodestreamComponentHeader {
            bit_depth: precision,
            signed: ssiz & 0x80 != 0,
            x_rsiz,
            y_rsiz,
        });
    }

    Ok(ParsedSiz {
        rsiz: read_u16(payload, 0),
        image_origin: (geometry.x_origin, geometry.y_origin),
        tile_origin: (geometry.tile_x_origin, geometry.tile_y_origin),
        dimensions: (width, height),
        components: component_count,
        bit_depth,
        tile_size: (geometry.tile_width, geometry.tile_height),
        tile_count: (tiles_x, tiles_y),
        component_info,
    })
}

fn validate_siz_geometry(
    geometry: &SizGeometry,
    component_count: u16,
) -> Result<SizDimensionsAndTileCount, J2kCodestreamHeaderError> {
    if component_count == 0 {
        return Err(J2kCodestreamHeaderError::InvalidSiz {
            what: "component count must be non-zero",
        });
    }
    if component_count > MAX_J2K_SPEC_COMPONENTS {
        return Err(J2kCodestreamHeaderError::InvalidSiz {
            what: "component count exceeds JPEG 2000 limit",
        });
    }
    if geometry.x_size <= geometry.x_origin || geometry.y_size <= geometry.y_origin {
        return Err(J2kCodestreamHeaderError::InvalidSiz {
            what: "image origin must be smaller than image size",
        });
    }
    if geometry.tile_width == 0 || geometry.tile_height == 0 {
        return Err(J2kCodestreamHeaderError::InvalidSiz {
            what: "tile size must be non-zero",
        });
    }
    if geometry.tile_x_origin >= geometry.x_size || geometry.tile_y_origin >= geometry.y_size {
        return Err(J2kCodestreamHeaderError::InvalidSiz {
            what: "tile origin must be within image bounds",
        });
    }
    if geometry.tile_x_origin > geometry.x_origin || geometry.tile_y_origin > geometry.y_origin {
        return Err(J2kCodestreamHeaderError::InvalidSiz {
            what: "tile origin must not exceed image origin",
        });
    }
    if u64::from(geometry.tile_x_origin) + u64::from(geometry.tile_width)
        <= u64::from(geometry.x_origin)
        || u64::from(geometry.tile_y_origin) + u64::from(geometry.tile_height)
            <= u64::from(geometry.y_origin)
    {
        return Err(J2kCodestreamHeaderError::InvalidSiz {
            what: "first tile must overlap image area",
        });
    }

    let width = geometry.x_size - geometry.x_origin;
    let height = geometry.y_size - geometry.y_origin;
    let tiles_x = (geometry.x_size - geometry.tile_x_origin).div_ceil(geometry.tile_width);
    let tiles_y = (geometry.y_size - geometry.tile_y_origin).div_ceil(geometry.tile_height);
    let tile_count = u64::from(tiles_x) * u64::from(tiles_y);
    if tile_count > MAX_J2K_TILE_COUNT {
        return Err(J2kCodestreamHeaderError::InvalidSiz {
            what: "image has too many tiles",
        });
    }
    Ok(((width, height), (tiles_x, tiles_y)))
}

fn parse_cod(payload: &[u8]) -> Result<ParsedCod, J2kCodestreamHeaderError> {
    if payload.len() < 10 {
        return Err(J2kCodestreamHeaderError::InvalidCod {
            what: "payload shorter than fixed COD header",
        });
    }
    let default_ht_block_coding = payload[8] & 0x40 != 0;
    let default_mixed_block_coding = payload[8] & 0x80 != 0;
    let quality_layers = read_u16(payload, 2);
    if quality_layers == 0 || quality_layers > u16::from(crate::j2c::codestream::MAX_LAYER_COUNT) {
        return Err(J2kCodestreamHeaderError::InvalidCod {
            what: "quality-layer count is outside the supported range",
        });
    }
    Ok(ParsedCod {
        resolution_levels: payload[5].saturating_add(1),
        quality_layers: u8::try_from(quality_layers).map_err(|_| {
            J2kCodestreamHeaderError::InvalidCod {
                what: "quality-layer count does not fit the inspection model",
            }
        })?,
        progression_order: payload[1],
        code_block_exponents: (u16::from(payload[6]) + 2, u16::from(payload[7]) + 2),
        has_mct: payload[4] != 0,
        reversible: payload[9] == 1,
        high_throughput: default_ht_block_coding,
        default_ht_block_coding,
        default_mixed_block_coding,
    })
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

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

        // The lighter header inspection keeps accepting what it accepted.
        assert!(inspect_j2k_codestream_header(&bytes).is_ok());
    }

    #[test]
    fn inspect_j2k_codestream_header_accepts_minimal_main_header() {
        let header = inspect_j2k_codestream_header(&minimal_codestream()).expect("header");

        assert_eq!(header.dimensions, (128, 64));
        assert_eq!(header.components, 3);
        assert_eq!(header.bit_depth, 8);
        assert_eq!(header.tile_size, (64, 64));
        assert_eq!(header.tile_count, (2, 1));
        assert_eq!(header.resolution_levels, 6);
        assert!(header.reversible);
    }

    #[test]
    fn inspect_skips_parameterless_reserved_main_header_markers() {
        let mut bytes = minimal_codestream();
        let sot = bytes
            .windows(2)
            .position(|marker| marker == [0xFF, 0x90])
            .expect("SOT marker");
        bytes.splice(sot..sot, [0xFF, 0x30]);

        let header = inspect_j2k_codestream_header(&bytes).expect("header with reserved marker");

        assert_eq!(header.dimensions, (128, 64));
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

        let header = inspect_j2k_codestream_header(&bytes).expect("large width is valid");
        assert_eq!(header.dimensions, (60_001, 64));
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

        let header = inspect_j2k_codestream_header(&bytes).expect("tile is clipped to image");
        assert_eq!(header.dimensions, (1, 64));
        assert_eq!(header.tile_count, (1, 1));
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

        let header = inspect_j2k_codestream_header(&bytes).expect("legal 38-bit SIZ inspect");

        assert_eq!(header.bit_depth, 38);
        assert_eq!(header.component_info[0].bit_depth, 38);
        assert!(!header.component_info[0].signed);
        assert_eq!(header.component_info[1].bit_depth, 38);
        assert!(header.component_info[1].signed);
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
