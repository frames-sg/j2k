// SPDX-License-Identifier: MIT OR Apache-2.0

//! JPEG inspect, decode, and encode.
//!
//! The primary decode entry point is [`Decoder`]; start with
//! [`Decoder::inspect`] to read the headers without decoding: it parses
//! through the first scan header, and for progressive and multi-scan images
//! also counts the scans after it. [`Decoder::new`] reads on, so it can
//! still reject a file that `inspect` accepts. The crate also has baseline,
//! 12-bit extended, and lossless encoders, ICC profile helpers, and a dense
//! batch decoder.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(unreachable_pub)]
// `missing_docs` remains staged crate-by-crate; see Cargo.toml for rationale.

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("j2k-jpeg currently supports only x86_64 and aarch64 targets");

extern crate alloc;

mod info;
pub use info::{
    ColorSpace, ColorTransform, DecodeOptions, Info, McuGeometry, Rect, RestartIndex,
    RestartSegment, SamplingFactors, SamplingFactorsError, SofKind,
};

mod icc;
pub use icc::{extract_icc_profile, insert_icc_profile, set_icc_profile, IccProfileError};
pub use j2k_core::{
    BatchDecodeError, BatchInfrastructureError, BatchLayout, CacheStats, CodecContext,
    CompressedPayloadKind, CompressedTransferSyntax, DecodeRowsError, Downscale, ImageCodec,
    ImageDecode, ImageDecodeRows, PassthroughCandidate, PassthroughDecision,
    PassthroughRejectReason, PassthroughRequirements, PixelFormat, PixelLayout, RowSink, Sample,
    SampleType, TileBatchDecode, TileDecompress,
};

mod context;
pub use context::DecoderContext;

mod batch_session;
pub use batch_session::JpegBatchSession;
mod owned_batch;
pub use owned_batch::{
    JpegBatchDecodeOptions, JpegBatchDecodeResult, JpegBatchDecoder, JpegBatchGroup, JpegBatchInput,
};

mod capabilities;
pub use capabilities::{
    metal_hybrid_eligibility, JpegBackendEligibility, JpegCapabilityReport, JpegCapabilityRequest,
    JpegDecodeOp, JpegDecodeRequest, JpegResolvedDecode, JpegResolvedDecodePath,
};

mod output_buffer;
pub use output_buffer::JpegOutputBuffer;

mod segment;
pub use segment::{
    find_scan_ranges, is_sof_marker, iter_segments, parse_dri, parse_sof_info,
    prepare_tiff_jpeg_tile, rewrite_sof_dimensions, DuplicateTablePolicy, JpegScanRanges,
    JpegSegment, JpegSegmentIter, JpegSofInfo, JpegTilePrepareOptions, PreparedJpeg,
};

#[doc(hidden)]
pub mod adapter;
pub use adapter::DeviceBatchSummary;

mod error;
pub use error::{
    BuilderConflictReason, HuffmanFailure, JpegError, MarkerKind, ProgressiveScanStateError,
    ProgressiveScanTerminationError, TableKind, UnsupportedReason, Warning,
};

mod allocation;

pub(crate) mod parse;

pub(crate) mod entropy;

pub(crate) mod idct;

pub(crate) mod lossless;

pub(crate) mod internal;

pub(crate) mod color;

pub(crate) mod backend;

mod simd;

pub(crate) mod output;

pub(crate) mod profile;

pub(crate) mod encoded_frame;
pub(crate) mod encoded_output;

mod baseline_encode_contract;
mod baseline_entropy;
mod dct_contract;
mod optimal_huffman;
mod standard_huffman;

/// Baseline, Huffman-optimized baseline, and 12-bit extended JPEG encoder API.
mod encoder;
pub use encoder::{
    encode_jpeg_baseline, encode_jpeg_baseline_optimized, encode_jpeg_extended12, EncodedJpeg,
    JpegBackend, JpegEncodeError, JpegEncodeOptions, JpegSamples, JpegSamples12, JpegSubsampling,
};

/// Lossless (SOF3) JPEG encoder API.
mod lossless_encode;
pub use lossless_encode::{encode_jpeg_lossless, JpegLosslessEncodeOptions, JpegLosslessSamples};

#[doc(hidden)]
pub mod transcode;

mod decoder;
pub use decoder::{
    decode_prepared_jpeg_tiles_rgb8, decode_tile_into, decode_tile_into_in_context,
    decode_tile_into_in_context_with_options, decode_tile_region_into_in_context,
    decode_tile_region_into_in_context_with_options, decode_tile_region_scaled_into_in_context,
    decode_tile_region_scaled_into_in_context_with_options, decode_tile_scaled_into_in_context,
    decode_tile_scaled_into_in_context_with_options, decode_tiles_into,
    decode_tiles_into_with_options, decode_tiles_region_scaled_into,
    decode_tiles_region_scaled_into_with_options, decode_tiles_scaled_into,
    decode_tiles_scaled_into_with_options, ComponentRowWriter, DecodeOutcome, DecodeRequest,
    DecodedTile, Decoder, JpegView, PreparedJpegTileJob, PreparedTileBatchError, TileBatchError,
    TileBatchOptions, TileDecodeJob, TileDecodeOutput, TileRegionScaledDecodeJob,
    TileScaledDecodeJob,
};

pub use internal::scratch::ScratchPool;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
/// JPEG codec marker type for `j2k-core` trait integrations.
pub struct JpegCodec;

#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod bench_support;
