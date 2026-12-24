//! Error types for JPEG 2000 codec operations.

use core::fmt;
use j2k_types::J2kEncodeStageError;

/// Why an image could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    /// The JP2 or JPH file around the codestream is damaged.
    Format(FormatError),
    /// Errors related to codestream markers.
    Marker(MarkerError),
    /// Errors related to tile processing.
    Tile(TileError),
    /// The header describes an image that is not valid.
    Validation(ValidationError),
    /// Errors related to decoding operations.
    Decoding(DecodingError),
    /// The components cannot be turned into the image's colours.
    Color(ColorError),
    /// Simultaneously live decode/container allocations exceed the shared cap.
    AllocationTooLarge {
        /// Allocation family or phase being checked.
        what: &'static str,
        /// Requested live bytes, saturated on arithmetic overflow.
        requested: usize,
        /// Maximum permitted live bytes.
        cap: usize,
    },
    /// The host allocator rejected a checked, cap-valid decode allocation.
    HostAllocationFailed {
        /// Allocation being attempted.
        what: &'static str,
        /// Requested allocation bytes, saturated on arithmetic overflow.
        bytes: usize,
    },
}

/// Backend-neutral classification used by codec adapters.
///
/// This preserves the small amount of structured information that adapters
/// need without requiring each adapter to match the complete native error
/// hierarchy independently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeErrorClass {
    /// Input ended before a required fixed-size read.
    InputTooShort {
        /// Required byte count.
        need: usize,
        /// Available byte count.
        have: usize,
    },
    /// Input ended while reading a named segment.
    InputTruncatedAt {
        /// Byte offset where truncation was detected.
        offset: usize,
        /// Stable segment label.
        segment: &'static str,
    },
    /// The codestream or container uses an unsupported feature.
    Unsupported {
        /// Stable user-facing feature label.
        what: &'static str,
    },
    /// All other native decoder failures.
    Backend,
    /// The decode would exceed a resource limit: its live working memory
    /// would pass the decode cap, or the image is too large to size.
    ///
    /// The input may be valid; a smaller request (region, reduced
    /// resolution) or a larger limit can succeed where this one failed.
    ResourceLimit {
        /// Requested live bytes at the rejected boundary, when known.
        requested: Option<usize>,
        /// The cap the request exceeded, when known.
        cap: Option<usize>,
    },
    /// The operation's cooperative cancellation flag was set.
    Cancelled,
    /// A partial codestream does not yet hold every packet the requested
    /// decode needs. More of the codestream, or a deeper reduction, can
    /// succeed.
    IncompleteCodestream,
}

/// Error returned by native JPEG 2000 and HTJ2K encode operations.
///
/// The variants deliberately keep resource failures distinct from malformed
/// requests, accelerator failures, and generated-codestream validation. This
/// lets facade and transcode callers preserve actionable failure categories
/// without parsing display strings.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncodeError {
    /// Caller-provided samples, geometry, metadata, or options are invalid.
    InvalidInput {
        /// Stable description of the invalid condition.
        what: &'static str,
    },
    /// The requested encode feature or shape is not implemented.
    Unsupported {
        /// Stable description of the unsupported condition.
        what: &'static str,
    },
    /// Checked arithmetic overflowed while planning an encode phase.
    ArithmeticOverflow {
        /// Name of the value or phase whose size overflowed.
        what: &'static str,
    },
    /// Simultaneously live host allocations would exceed the shared cap.
    AllocationTooLarge {
        /// Name of the encode phase being checked.
        what: &'static str,
        /// Checked requested live host bytes at the rejected allocation boundary.
        requested: usize,
        /// Maximum permitted live host bytes.
        cap: usize,
    },
    /// The allocator could not reserve a checked, cap-valid host allocation.
    HostAllocationFailed {
        /// Name of the allocation that failed.
        what: &'static str,
        /// Requested allocation bytes, saturated on element-size overflow.
        bytes: usize,
    },
    /// An optional encode-stage accelerator accepted work but failed it.
    Accelerator {
        /// Encode-stage operation that failed.
        operation: &'static str,
        /// Structured stage failure with an optional concrete backend source.
        source: J2kEncodeStageError,
    },
    /// A generated codestream failed the requested validation contract.
    CodestreamValidation {
        /// Stable validation failure detail.
        detail: &'static str,
    },
    /// Internal encode state violated an invariant.
    InternalInvariant {
        /// Stable description of the violated invariant.
        what: &'static str,
    },
}

impl DecodeError {
    /// Classify this error for a facade or accelerator adapter.
    #[must_use]
    pub const fn classify(&self) -> DecodeErrorClass {
        match *self {
            Self::Decoding(DecodingError::Cancelled) => DecodeErrorClass::Cancelled,
            Self::Decoding(DecodingError::IncompleteCodestream) => {
                DecodeErrorClass::IncompleteCodestream
            }
            Self::Format(FormatError::TooShort { need, have }) => {
                DecodeErrorClass::InputTooShort { need, have }
            }
            Self::Format(FormatError::TruncatedAt { offset, segment }) => {
                DecodeErrorClass::InputTruncatedAt { offset, segment }
            }
            Self::Format(FormatError::Unsupported) => DecodeErrorClass::Unsupported {
                what: "JP2 image format",
            },
            Self::Marker(MarkerError::Unsupported) => DecodeErrorClass::Unsupported {
                what: "JPEG 2000 marker",
            },
            Self::Decoding(DecodingError::DirectPlanUnsupported(reason)) => {
                DecodeErrorClass::Unsupported {
                    what: direct_plan_unsupported_what(reason),
                }
            }
            Self::Decoding(DecodingError::UnsupportedFeature(what)) => {
                DecodeErrorClass::Unsupported { what }
            }
            Self::Decoding(DecodingError::UnexpectedEof) => DecodeErrorClass::InputTruncatedAt {
                offset: 0,
                segment: "JPEG 2000 entropy data",
            },
            Self::AllocationTooLarge { requested, cap, .. } => DecodeErrorClass::ResourceLimit {
                requested: Some(requested),
                cap: Some(cap),
            },
            Self::Validation(ValidationError::ImageTooLarge) => DecodeErrorClass::ResourceLimit {
                requested: None,
                cap: None,
            },
            _ => DecodeErrorClass::Backend,
        }
    }
}

/// What is wrong with the boxes of a JP2 or JPH file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FormatError {
    /// Input ended before a required fixed-size box read.
    TooShort {
        /// Required byte count.
        need: usize,
        /// Available byte count.
        have: usize,
    },
    /// Input ended while reading a named box segment.
    TruncatedAt {
        /// Byte offset where truncation was detected.
        offset: usize,
        /// Name of the segment being read.
        segment: &'static str,
    },
    /// Invalid JP2 signature.
    InvalidSignature,
    /// Invalid JP2 file type.
    InvalidFileType,
    /// Invalid or malformed JP2 box.
    InvalidBox,
    /// Required JP2 box is absent.
    MissingRequiredBox(&'static str),
    /// Missing codestream data.
    MissingCodestream,
    /// Unsupported JP2 image format.
    Unsupported,
}

/// Errors related to codestream markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MarkerError {
    /// Invalid marker encountered.
    Invalid,
    /// Unsupported marker encountered.
    Unsupported,
    /// Expected a specific marker.
    Expected(&'static str),
    /// Missing a required marker.
    Missing(&'static str),
    /// The segment of the named marker is damaged.
    ParseFailure(&'static str),
}

/// Errors related to tile processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TileError {
    /// Invalid image tile was encountered.
    Invalid,
    /// Invalid tile index in tile-part header.
    InvalidIndex,
    /// Invalid tile or image offsets.
    InvalidOffsets,
    /// Packet headers are both in the main header (PPM) and in a tile-part (PPT).
    PpmPptConflict,
}

/// What is not valid about the size or the layout of an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ValidationError {
    /// Invalid image dimensions.
    InvalidDimensions,
    /// Image dimensions exceed supported limits.
    ImageTooLarge,
    /// Image has too many channels.
    TooManyChannels,
    /// The SIZ tile grid implies more tiles than any conforming codestream can address.
    TooManyTiles,
    /// Invalid component metadata.
    InvalidComponentMetadata,
    /// Invalid JP2 channel definition metadata.
    InvalidChannelDefinition,
    /// Invalid progression order.
    InvalidProgressionOrder,
    /// Invalid transformation type.
    InvalidTransformation,
    /// Invalid quantization style.
    InvalidQuantizationStyle,
    /// Missing exponents for precinct sizes.
    MissingPrecinctExponents,
    /// Not enough exponents provided in header.
    InsufficientExponents,
    /// Missing exponent step size.
    MissingStepSize,
    /// Invalid quantization exponents.
    InvalidExponents,
}

/// Errors related to decoding operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodingError {
    /// The data of a code-block are damaged.
    CodeBlockDecodeFailure,
    /// A backend-specific code-block decode failure with user-visible context.
    CodeBlockDecodeFailureWithContext(&'static str),
    /// A direct-plan builder rejected an unsupported image or codestream shape.
    DirectPlanUnsupported(DirectPlanUnsupportedReason),
    /// The codestream needs the named feature, which is not supported.
    UnsupportedFeature(&'static str),
    /// A code-block has more bit-planes than are supported.
    TooManyBitplanes,
    /// A code-block has more coding passes than it can have.
    TooManyCodingPasses,
    /// The number of bit-planes of a code-block is not possible.
    InvalidBitplaneCount,
    /// A precinct was invalid.
    InvalidPrecinct,
    /// A packet header or its declared body could not be parsed completely.
    PacketParseFailure(&'static str),
    /// A progression iterator ver invalid.
    InvalidProgressionIterator,
    /// Unexpected end of data.
    UnexpectedEof,
    /// Caller-provided output buffer is too small for the decoded image.
    OutputBufferTooSmall,
    /// A bounded host decode workspace could not be allocated.
    HostAllocationFailed,
    /// Component planes reused without zeroing were not written in full, so
    /// samples from a previous image would have reached the output.
    IncompletePlaneStore,
    /// The row sink of a streamed region decode asked it to stop (see
    /// `ComponentRowSink::stopped`), so the rest of the region was not
    /// decoded. The sink holds the reason.
    SinkStopped,
    /// The current decode operation was cooperatively cancelled.
    Cancelled,
    /// A partial codestream (see
    /// [`crate::DecodeSettings::partial_codestream`]) does not yet hold
    /// every packet this decode needs.
    IncompleteCodestream,
}

/// Why components could not be turned into colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColorError {
    /// Multi-component transform failed.
    Mct,
    /// Failed to resolve palette indices.
    PaletteResolutionFailed,
    /// The components do not fit an sYCC image.
    SyccConversionFailed,
    /// The components do not fit a `CIELab` image.
    LabConversionFailed,
}

/// Structured reasons why a direct JPEG 2000 device plan cannot be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DirectPlanUnsupportedReason {
    /// Grayscale direct plans require grayscale images without alpha.
    GrayscaleImageWithoutAlpha,
    /// Grayscale direct plans require a single-tile codestream.
    GrayscaleSingleTileCodestream,
    /// Grayscale direct plans require a single-component codestream.
    GrayscaleSingleComponentCodestream,
    /// Color direct plans require RGB images without alpha.
    ColorRgbImageWithoutAlpha,
    /// Color direct plans require a single-tile codestream.
    ColorSingleTileCodestream,
    /// Color direct plans require three RGB components.
    ColorThreeComponentRgbCodestream,
    /// RGBA direct plans require an RGB image with explicit alpha.
    RgbaRgbImageWithAlpha,
    /// RGBA direct plans require four components in semantic R, G, B, A order.
    RgbaFourComponentRgbCodestream,
    /// A direct component plan index did not exist.
    ComponentIndexOutOfRange,
    /// Direct component plans require unit-sampled components.
    ComponentUnitSampled,
    /// A direct component decomposition index did not exist.
    ComponentDecompositionIndexOutOfRange,
    /// Direct device plans do not yet represent classic and HT code-blocks in one sub-band.
    MixedCodeBlockCoding,
    /// Component-grid plans require a full unsigned origin-zero image without MCT.
    ComponentGridFullImage,
}

/// `Display` from a text for each variant, which can name the fields.
macro_rules! texts {
    ($error:ident { $($variant:ident $(($($field:ident),+))? $({ $($name:ident),+ })? => $text:literal,)+ }) => {
        impl fmt::Display for $error {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    $(Self::$variant $(($($field),+))? $({ $($name),+ })? => write!(f, $text),)+
                }
            }
        }
    };
}

texts!(DecodeError {
    Format(error) => "{error}",
    Marker(error) => "{error}",
    Tile(error) => "{error}",
    Validation(error) => "{error}",
    Decoding(error) => "{error}",
    Color(error) => "{error}",
    AllocationTooLarge { what, requested, cap }
        => "{what} requires {requested} live host bytes, exceeding the {cap}-byte cap",
    HostAllocationFailed { what, bytes }
        => "host allocation failed for {bytes} bytes while allocating {what}",
});

texts!(EncodeError {
    InvalidInput { what } => "invalid encode input: {what}",
    Unsupported { what } => "unsupported encode request: {what}",
    ArithmeticOverflow { what } => "encode size overflow while planning {what}",
    AllocationTooLarge { what, requested, cap }
        => "{what} requires {requested} live host bytes, exceeding the {cap}-byte cap",
    HostAllocationFailed { what, bytes }
        => "host allocation failed for {bytes} bytes while allocating {what}",
    Accelerator { operation, source } => "encode accelerator failed during {operation}: {source}",
    CodestreamValidation { detail } => "generated codestream validation failed: {detail}",
    InternalInvariant { what } => "native encode invariant failed: {what}",
});

texts!(FormatError {
    TooShort { need, have } => "input too short: need {need} bytes, have {have}",
    TruncatedAt { offset, segment } => "input truncated at offset {offset} while reading {segment}",
    InvalidSignature => "invalid JP2 signature",
    InvalidFileType => "invalid JP2 file type",
    InvalidBox => "invalid JP2 box",
    MissingRequiredBox(box_type) => "missing required JP2 box {box_type}",
    MissingCodestream => "missing codestream data",
    Unsupported => "unsupported JP2 image",
});

texts!(MarkerError {
    Invalid => "invalid marker",
    Unsupported => "unsupported marker",
    Expected(marker) => "expected {marker} marker",
    Missing(marker) => "missing {marker} marker",
    ParseFailure(marker) => "failed to parse {marker} marker",
});

texts!(TileError {
    Invalid => "image contains no tiles",
    InvalidIndex => "invalid tile index in tile-part header",
    InvalidOffsets => "invalid tile offsets",
    PpmPptConflict => "PPT marker present when PPM marker exists in main header",
});

texts!(ValidationError {
    InvalidDimensions => "invalid image dimensions",
    ImageTooLarge => "image is too large",
    TooManyChannels => "image has too many channels",
    TooManyTiles => "image has too many tiles",
    InvalidComponentMetadata => "invalid component metadata",
    InvalidChannelDefinition => "invalid channel definition",
    InvalidProgressionOrder => "invalid progression order",
    InvalidTransformation => "invalid transformation type",
    InvalidQuantizationStyle => "invalid quantization style",
    MissingPrecinctExponents => "missing exponents for precinct sizes",
    InsufficientExponents => "not enough exponents provided in header",
    MissingStepSize => "missing exponent step size",
    InvalidExponents => "invalid quantization exponents",
});

texts!(DecodingError {
    CodeBlockDecodeFailure => "failed to decode code-block",
    CodeBlockDecodeFailureWithContext(context) => "failed to decode code-block: {context}",
    DirectPlanUnsupported(reason) => "unsupported decoding feature: {reason}",
    UnsupportedFeature(feature) => "unsupported decoding feature: {feature}",
    TooManyBitplanes => "number of bitplanes is too large",
    TooManyCodingPasses => "code-block contains too many coding passes",
    InvalidBitplaneCount => "invalid number of bitplanes",
    InvalidPrecinct => "a precinct was invalid",
    PacketParseFailure(context) => "failed to parse JPEG 2000 packet data: {context}",
    InvalidProgressionIterator => "a progression iterator was invalid",
    UnexpectedEof => "unexpected end of data",
    OutputBufferTooSmall => "output buffer is too small",
    HostAllocationFailed => "host decode workspace allocation failed",
    IncompletePlaneStore => "component planes reused without zeroing were not fully written",
    SinkStopped => "the row sink stopped the region decode",
    Cancelled => "decode operation was cancelled",
    IncompleteCodestream
        => "partial codestream does not yet hold the packets this decode needs",
});

impl fmt::Display for DirectPlanUnsupportedReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(direct_plan_unsupported_what(*self))
    }
}

const fn direct_plan_unsupported_what(reason: DirectPlanUnsupportedReason) -> &'static str {
    match reason {
        DirectPlanUnsupportedReason::GrayscaleImageWithoutAlpha => {
            "direct grayscale plan only supports grayscale images without alpha"
        }
        DirectPlanUnsupportedReason::GrayscaleSingleTileCodestream => {
            "direct grayscale plan only supports single-tile codestreams"
        }
        DirectPlanUnsupportedReason::GrayscaleSingleComponentCodestream => {
            "direct grayscale plan only supports single-component codestreams"
        }
        DirectPlanUnsupportedReason::ColorRgbImageWithoutAlpha => {
            "direct color plan only supports RGB images without alpha"
        }
        DirectPlanUnsupportedReason::ColorSingleTileCodestream => {
            "direct color plan only supports single-tile codestreams"
        }
        DirectPlanUnsupportedReason::ColorThreeComponentRgbCodestream => {
            "direct color plan only supports three-component RGB codestreams"
        }
        DirectPlanUnsupportedReason::RgbaRgbImageWithAlpha => {
            "direct RGBA plan only supports RGB images with explicit alpha"
        }
        DirectPlanUnsupportedReason::RgbaFourComponentRgbCodestream => {
            "direct RGBA plan only supports four-component RGB-alpha codestreams"
        }
        DirectPlanUnsupportedReason::ComponentIndexOutOfRange => {
            "direct component plan index is out of range"
        }
        DirectPlanUnsupportedReason::ComponentGridFullImage => {
            "component-grid plans require a full unsigned origin-zero image without MCT"
        }
        DirectPlanUnsupportedReason::ComponentUnitSampled => {
            "direct component plan only supports unit-sampled components"
        }
        DirectPlanUnsupportedReason::ComponentDecompositionIndexOutOfRange => {
            "direct component decomposition index is out of range"
        }
        DirectPlanUnsupportedReason::MixedCodeBlockCoding => {
            "direct device plan does not support mixed classic and HT code-block coding in one sub-band"
        }
    }
}

texts!(ColorError {
    Mct => "multi-component transform failed",
    PaletteResolutionFailed => "failed to resolve palette indices",
    SyccConversionFailed => "failed to convert from sYCC to RGB",
    LabConversionFailed => "failed to convert from LAB to RGB",
});

impl core::error::Error for EncodeError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Accelerator { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl core::error::Error for DecodeError {}
impl core::error::Error for DirectPlanUnsupportedReason {}

/// The errors that a [`DecodeError`] can hold.
macro_rules! parts_of_decode_error {
    ($($part:ident => $variant:ident,)+) => {
        $(
            impl core::error::Error for $part {}

            impl From<$part> for DecodeError {
                fn from(part: $part) -> Self {
                    Self::$variant(part)
                }
            }
        )+
    };
}

parts_of_decode_error! {
    FormatError => Format,
    MarkerError => Marker,
    TileError => Tile,
    ValidationError => Validation,
    DecodingError => Decoding,
    ColorError => Color,
}

impl From<j2k_types::DecodePlanAllocationError> for DecodeError {
    fn from(_: j2k_types::DecodePlanAllocationError) -> Self {
        ValidationError::ImageTooLarge.into()
    }
}

/// What decoding returns.
pub type Result<T> = core::result::Result<T, DecodeError>;

/// Result type for JPEG 2000 and HTJ2K encoding operations.
pub type EncodeResult<T> = core::result::Result<T, EncodeError>;

#[cfg(test)]
mod classification_tests {
    use alloc::string::ToString;

    use super::{
        DecodeError, DecodeErrorClass, DecodingError, DirectPlanUnsupportedReason, EncodeError,
        FormatError, MarkerError, ValidationError,
    };

    #[test]
    fn facade_classification_preserves_structured_input_and_support_details() {
        let cases = [
            (
                DecodeError::Format(FormatError::TooShort { need: 9, have: 3 }),
                DecodeErrorClass::InputTooShort { need: 9, have: 3 },
            ),
            (
                DecodeError::Format(FormatError::TruncatedAt {
                    offset: 17,
                    segment: "SIZ",
                }),
                DecodeErrorClass::InputTruncatedAt {
                    offset: 17,
                    segment: "SIZ",
                },
            ),
            (
                DecodeError::Format(FormatError::Unsupported),
                DecodeErrorClass::Unsupported {
                    what: "JP2 image format",
                },
            ),
            (
                DecodeError::Marker(MarkerError::Unsupported),
                DecodeErrorClass::Unsupported {
                    what: "JPEG 2000 marker",
                },
            ),
            (
                DecodeError::Decoding(DecodingError::UnsupportedFeature("packet marker")),
                DecodeErrorClass::Unsupported {
                    what: "packet marker",
                },
            ),
            (
                DecodeError::Decoding(DecodingError::UnexpectedEof),
                DecodeErrorClass::InputTruncatedAt {
                    offset: 0,
                    segment: "JPEG 2000 entropy data",
                },
            ),
            (
                DecodeError::Validation(ValidationError::InvalidDimensions),
                DecodeErrorClass::Backend,
            ),
        ];

        for (error, expected) in cases {
            assert_eq!(error.classify(), expected, "{error}");
        }
    }

    #[test]
    fn resource_limits_classify_apart_from_invalid_input_and_allocator_failures() {
        let cases = [
            (
                DecodeError::AllocationTooLarge {
                    what: "native decoder context retained components",
                    requested: 513,
                    cap: 512,
                },
                DecodeErrorClass::ResourceLimit {
                    requested: Some(513),
                    cap: Some(512),
                },
            ),
            (
                DecodeError::Validation(ValidationError::ImageTooLarge),
                DecodeErrorClass::ResourceLimit {
                    requested: None,
                    cap: None,
                },
            ),
            // The allocator failing a cap-valid request is not a limit the
            // caller can plan around, and malformed geometry is invalid input.
            (
                DecodeError::HostAllocationFailed {
                    what: "decode coefficients",
                    bytes: 511,
                },
                DecodeErrorClass::Backend,
            ),
            (
                DecodeError::Validation(ValidationError::TooManyTiles),
                DecodeErrorClass::Backend,
            ),
            (
                DecodeError::Validation(ValidationError::InvalidDimensions),
                DecodeErrorClass::Backend,
            ),
        ];

        for (error, expected) in cases {
            assert_eq!(error.classify(), expected, "{error}");
        }
    }

    #[test]
    fn direct_plan_classification_and_display_share_the_same_label() {
        let reason = DirectPlanUnsupportedReason::ColorThreeComponentRgbCodestream;
        let error = DecodeError::Decoding(DecodingError::DirectPlanUnsupported(reason));
        let DecodeErrorClass::Unsupported { what } = error.classify() else {
            panic!("direct-plan errors must classify as unsupported");
        };

        assert_eq!(what, reason.to_string());
    }

    #[test]
    fn encode_resource_errors_keep_cap_and_allocator_failures_distinct() {
        let cap_error = EncodeError::AllocationTooLarge {
            what: "Tier-2 packet assembly",
            requested: 513,
            cap: 512,
        };
        let allocation_error = EncodeError::HostAllocationFailed {
            what: "Tier-2 packet body",
            bytes: 511,
        };

        assert!(cap_error.to_string().contains("513"));
        assert!(cap_error.to_string().contains("512-byte cap"));
        assert!(allocation_error.to_string().contains("511"));
        assert_ne!(cap_error, allocation_error);
    }
}
