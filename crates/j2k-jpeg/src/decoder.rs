// SPDX-License-Identifier: MIT OR Apache-2.0

//! Public [`Decoder`] entry points.

use crate::backend::Backend;
use crate::context::DecoderContext;
use crate::entropy::block::{decode_block_with_activity, BlockActivity, CoefficientBlock};
use crate::entropy::huffman::{PreparedHuffmanTableId, PreparedHuffmanTables};
use crate::entropy::progressive::{
    decode_progressive, decode_progressive_dct_blocks, PreparedProgressiveComponentPlan,
    PreparedProgressivePlan, PreparedProgressiveScan, PreparedProgressiveScanComponent,
    ProgressiveRows, COMPONENT_IMAGE_METADATA_BYTES,
};
use crate::entropy::sequential::{
    decode_scan_baseline, decode_scan_baseline_luma, decode_scan_baseline_rgb, finish_scan,
    stripe_region_layout, FastRgbRequest, PreparedComponentPlan, PreparedDecodePlan,
    ResolvedPreparedComponentPlan,
};
use crate::entropy::ZIGZAG;
use crate::error::{JpegError, MarkerKind, Warning};
use crate::info::{
    ColorSpace, DecodeOptions, DownscaleFactor, Info, OutputFormat, Rect, RestartIndex,
    RestartSegment, SofKind,
};
use crate::internal::bit_reader::BitReader;
use crate::internal::checkpoint::{checkpoint_before_mcu, CpuCheckpointCache, DeviceCheckpoint};
use crate::internal::scratch::ScratchPool;
use crate::lossless::LosslessSample;
use crate::output::{
    validate_buffer, Gray8Writer, InterleavedRgbWriter, OutputWriter, Rgb8Writer, Rgba8Writer,
};
use crate::parse::header::{parse_info, ParsedHeader};
use crate::profile::{emit_jpeg_profile_fields, jpeg_profile_stages_enabled, ProfileField};
use crate::segment::PreparedJpeg;
use crate::JpegCodec;
use alloc::vec::Vec;
use core::cell::RefCell;
pub use j2k_core::TileBatchOptions;
use j2k_core::{
    CompressedTransferSyntax, DecodeOutcome as CoreDecodeOutcome, DecodeRowsError, Downscale,
    ImageCodec, ImageDecode, ImageDecodeRows, PixelFormat, RowSink, TileBatchDecode,
};
use std::time::{Duration, Instant};

pub(crate) const DEFAULT_MAX_DECODE_BYTES: usize = 512 * 1024 * 1024;
/// The most warnings the ends of a frame's scans can leave: extraneous data
/// after each of a split frame's scans (at most four, one for each
/// component), and a missing EOI.
pub(super) const MAX_DECODE_SCAN_WARNINGS: usize = 5;
const CPU_ROI_CHECKPOINT_MIN_TARGET_MCUS: u32 = 4096;

std::thread_local! {
    static DEFAULT_SCRATCH: RefCell<ScratchPool> = RefCell::new(ScratchPool::new());
    static DEFAULT_CONTEXT: RefCell<DecoderContext> = RefCell::new(DecoderContext::new());
}

mod view;
pub use self::view::JpegView;
mod allocation;
mod output_format;
use self::output_format::{
    allocate_output_buffer_with_live_budget, checked_output_geometry, downscale_profile_name,
    ensure_decodable_rect, jpeg_downscale, output_format_from_parts, output_format_profile_name,
    scaled_dimensions, scaled_rect_covering,
};
mod extended12;
use self::extended12::lossless_color_sampling;
mod lossless_helpers;
pub(crate) use self::lossless_helpers::restart_index_allocation_bytes;
use self::lossless_helpers::{
    emit_decode_scan_profile, lossless_output_order, restart_index_for_stream,
    validate_lossless_color_plan,
};
mod color_convert;
mod lossless_planes;
use self::color_convert::{
    convert_ycbcr16_to_rgb16_in_place, convert_ycbcr8_to_rgb8_in_place, copy_gray16_scaled_rect,
    copy_gray8_scaled_rect, copy_rgb16_to_rgba16, copy_ycbcr16_row_to_rgb16,
    copy_ycbcr8_row_to_rgb8,
};
mod integrity;
use self::integrity::DecodeIntegrity;
mod warning_ownership;
use self::warning_ownership::{merged_warnings, try_clone_warnings};
mod core_traits;
use self::core_traits::CroppedWriter;
mod lossless_region;
use self::lossless_region::{LosslessRegionRequest, LosslessRgbRegionFallback, LosslessRgbaAlpha};
mod scratch;
use self::scratch::{
    additional_decode_scratch_bytes, checked_scratch_len, checked_usize_product,
    compute_decode_scratch_bytes, compute_extended12_planes_scratch_bytes,
    compute_lossless_scratch_bytes,
};
mod sink_writer;
pub(crate) use self::sink_writer::SinkWriter;
mod plan;
use self::plan::find_component_index;
mod routing;
mod rows;
mod sequential;
mod tile;
pub(crate) use self::tile::{
    decode_prepared_jpeg_tile_rgb8_in_context, planned_jpeg_tile_decode_for_decoder,
    planned_jpeg_tile_decode_live_bytes, prepare_jpeg_tile_decode, PlannedJpegTileDecode,
    PreparedJpegTileDecode,
};
pub use self::tile::{
    decode_prepared_jpeg_tiles_rgb8, decode_tile_into, decode_tile_into_in_context,
    decode_tile_into_in_context_with_options, decode_tile_region_into_in_context,
    decode_tile_region_into_in_context_with_options, decode_tile_region_scaled_into_in_context,
    decode_tile_region_scaled_into_in_context_with_options, decode_tile_scaled_into_in_context,
    decode_tile_scaled_into_in_context_with_options, decode_tiles_into,
    decode_tiles_into_with_options, decode_tiles_region_scaled_into,
    decode_tiles_region_scaled_into_with_options, decode_tiles_scaled_into,
    decode_tiles_scaled_into_with_options,
};
mod lossless_render;
pub(crate) use self::lossless_render::DeviceLosslessScan;

/// Non-fatal outcome of a successful decode.
///
/// `DecodeOutcome` lives on `decoder.rs` rather than `info.rs` because it
/// carries `Warning` values from `error.rs`, and moving it into `info` would
/// create a `info → error` cycle (see `info.rs` header note).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeOutcome {
    /// True when explicit leniency accepted recovery or unverified completion.
    pub recovered: bool,
    /// The source-coordinate rectangle represented by the output buffer.
    /// Full-image decodes return `Rect::full(info.dimensions)` even when the
    /// requested output is downscaled; region decodes return their source ROI.
    pub decoded: Rect,
    /// Warnings emitted during parse or decode. Empty when the stream is
    /// syntactically clean and every capability was exercised without fallback.
    pub warnings: Vec<Warning>,
}

impl From<DecodeOutcome> for CoreDecodeOutcome<Warning> {
    fn from(outcome: DecodeOutcome) -> Self {
        Self {
            decoded: outcome.decoded.into(),
            warnings: outcome.warnings,
        }
    }
}

/// Owned-output JPEG decode request.
///
/// This consolidates the full-image, region, and downscale axes for callers
/// that want a freshly allocated tightly packed output buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecodeRequest {
    /// Requested output pixel format.
    pub fmt: PixelFormat,
    /// Optional source-image region to decode.
    pub region: Option<Rect>,
    /// Requested decoder downscale.
    pub scale: Downscale,
}

impl DecodeRequest {
    /// Full-image decode at native scale.
    #[must_use]
    pub const fn full(fmt: PixelFormat) -> Self {
        Self {
            fmt,
            region: None,
            scale: Downscale::None,
        }
    }

    /// Full-image decode with downscale.
    #[must_use]
    pub const fn scaled(fmt: PixelFormat, scale: Downscale) -> Self {
        Self {
            fmt,
            region: None,
            scale,
        }
    }

    /// Region decode at native scale.
    #[must_use]
    pub const fn region(fmt: PixelFormat, region: Rect) -> Self {
        Self {
            fmt,
            region: Some(region),
            scale: Downscale::None,
        }
    }

    /// Region decode with downscale.
    #[must_use]
    pub const fn region_scaled(fmt: PixelFormat, region: Rect, scale: Downscale) -> Self {
        Self {
            fmt,
            region: Some(region),
            scale,
        }
    }
}

/// One tile decode request for [`decode_tiles_into`].
pub type TileDecodeJob<'i, 'o> = j2k_core::TileDecodeJob<'i, 'o>;

/// Caller-owned output target for one context-reused tile decode helper.
pub struct TileDecodeOutput<'o> {
    /// Caller-owned output buffer.
    pub out: &'o mut [u8],
    /// Distance in bytes between output rows.
    pub stride: usize,
    /// Requested output pixel format.
    pub fmt: PixelFormat,
}

/// One decode request for a JPEG tile already normalized by
/// [`prepare_tiff_jpeg_tile`](crate::prepare_tiff_jpeg_tile).
pub struct PreparedJpegTileJob<'i, 'o> {
    /// Decode-ready prepared JPEG bytes.
    pub input: PreparedJpeg<'i>,
    /// Caller-owned RGB8 output buffer for this tile.
    pub out: &'o mut [u8],
    /// Distance in bytes between output rows.
    pub stride: usize,
    /// Per-job JPEG decode options.
    pub options: DecodeOptions,
}

/// Result for one successful prepared JPEG tile decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedTile {
    /// True when explicit leniency accepted recovery or unverified completion.
    pub recovered: bool,
    /// Tile dimensions reported by the prepared JPEG header.
    pub dimensions: (u32, u32),
    /// Rectangle written into the output buffer.
    pub decoded: Rect,
    /// Non-fatal warnings emitted during parse or decode.
    pub warnings: Vec<Warning>,
}

/// One scaled tile decode request for [`decode_tiles_scaled_into`].
pub type TileScaledDecodeJob<'i, 'o> = j2k_core::TileScaledDecodeJob<'i, 'o>;

/// One ROI+scaled tile decode request for
/// [`decode_tiles_region_scaled_into`].
pub type TileRegionScaledDecodeJob<'i, 'o> = j2k_core::TileRegionScaledDecodeJob<'i, 'o>;

/// Error returned by [`decode_tiles_into`], annotated with the failing tile
/// index from the caller's input order when a codec error occurs, or carrying
/// a typed infrastructure error when no tile index applies.
pub type TileBatchError = j2k_core::BatchDecodeError<JpegError>;

/// Allocation, scheduling, or collection failure for a prepared JPEG batch.
///
/// Prepared batches retain codec failures independently in their returned
/// per-tile result vector, so only infrastructure failures use this outer type.
pub type PreparedTileBatchError = j2k_core::BatchInfrastructureError;

/// Receives decoded component rows before they are packed into the final
/// interleaved pixel format.
pub trait ComponentRowWriter {
    /// Receive one grayscale row.
    ///
    /// # Errors
    ///
    /// Returns an error when the destination cannot accept the row.
    fn write_gray_row(&mut self, y: u32, gray_row: &[u8]) -> Result<(), JpegError>;

    /// Receive one full-width Y/Cb/Cr row.
    ///
    /// # Errors
    ///
    /// Returns an error when the destination cannot accept the component row.
    fn write_ycbcr_row(
        &mut self,
        y: u32,
        y_row: &[u8],
        cb_row: &[u8],
        cr_row: &[u8],
    ) -> Result<(), JpegError>;

    /// Receive one full-width planar RGB row.
    ///
    /// # Errors
    ///
    /// Returns an error when the destination cannot accept the component row.
    fn write_rgb_row(
        &mut self,
        y: u32,
        r_row: &[u8],
        g_row: &[u8],
        b_row: &[u8],
    ) -> Result<(), JpegError>;
}

/// A borrowed view of a JPEG stream ready to decode. Constructed via
/// [`Decoder::new`] or [`Decoder::from_view`]. `Decoder<'a>: Send + Sync`.
#[derive(Debug)]
pub struct Decoder<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) info: Info,
    pub(crate) warnings: Vec<Warning>,
    integrity: DecodeIntegrity,
    pub(crate) backend: Backend,
    pub(crate) plan: PreparedDecodePlan,
    pub(crate) progressive_plan: Option<PreparedProgressivePlan>,
    lossless_plan: Option<PreparedLosslessPlan>,
    pub(crate) cpu_entropy_checkpoints: CpuCheckpointCache,
}

struct PreparedDecoderMetadata {
    integrity: DecodeIntegrity,
    info: Info,
    warnings: Vec<Warning>,
    plan: PreparedDecodePlan,
    progressive_plan: Option<PreparedProgressivePlan>,
    lossless_plan: Option<PreparedLosslessPlan>,
}

#[derive(Debug, Clone)]
struct PreparedLosslessPlan {
    predictor: u8,
    bit_depth: u8,
    point_transform: u8,
    dimensions: (u32, u32),
    scan_offset: usize,
    /// Every scan of a split (multi-scan) frame, in stream order; empty when
    /// one scan codes every component. The decode plan's components then
    /// hold each scan's components in this order, with that scan's tables.
    split_scans: Vec<PreparedLosslessScan>,
}

impl PreparedLosslessPlan {
    /// Scans in the frame: one, or every scan of a split frame.
    fn scan_count(&self) -> usize {
        self.split_scans.len().max(1)
    }

    fn retained_allocation_bytes(&self) -> Result<usize, JpegError> {
        crate::allocation::checked_allocation_bytes::<PreparedLosslessScan>(
            self.split_scans.capacity(),
        )
    }
}

/// One scan of a split lossless frame.
#[derive(Debug, Clone, Copy)]
struct PreparedLosslessScan {
    /// First of this scan's components in the decode plan, and their count.
    component_start: usize,
    component_len: usize,
    predictor: u8,
    point_transform: u8,
    restart_interval: Option<u16>,
    entropy_offset: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LosslessColorSampling {
    /// Every component at full resolution.
    S444,
    /// Any other layout whose factors divide the maximum factors; output
    /// replicates each component by its ratio, as libjpeg-turbo's lossless
    /// upsampler does.
    Sampled,
}

impl<'a> Decoder<'a> {
    /// Parse the headers without decoding pixels or allocating. This runs
    /// the header walk of [`Self::new`] up to and including the first scan
    /// header, and stops there, so it also works on a prefix of a file that
    /// holds that header. Where both succeed, they report the same [`Info`]
    /// header fields.
    ///
    /// [`Info::scan_count`] reads no entropy-coded data for a sequential
    /// frame whose first scan codes every component, which has one scan.
    /// For a progressive frame, or one that codes its components in
    /// separate scans, it is the number of SOS markers, the first included,
    /// as far as the input goes; inspect reads the rest of the input for
    /// them, but nothing else after the first scan header. For an intact
    /// file that is the count [`Self::new`] reports.
    ///
    /// # Errors
    /// Returns any structural, unsupported-SOF, or sanity-check error up to
    /// and including the first scan header. See [`JpegError`].
    /// [`Self::new`] can still reject a file this accepts, for what follows
    /// the first scan header (a later scan or segment, or the end of the
    /// input), for the memory its parsed tables and warnings need, or for
    /// what it checks after the headers, such as an unsupported layout, a
    /// missing Huffman table, or, with the default strict options, a
    /// reserved Adobe color transform.
    pub fn inspect(input: &'a [u8]) -> Result<Info, JpegError> {
        let info = parse_info(input)?;
        Ok(info)
    }

    fn from_bytes_with_options(input: &'a [u8], options: DecodeOptions) -> Result<Self, JpegError> {
        let view = JpegView::parse_with_options(input, options)?;
        DEFAULT_CONTEXT.with(|ctx| Self::from_view_in_context(view, &mut ctx.borrow_mut()))
    }

    /// Build a decoder ready for `decode_into`. Parses the full header, pre-
    /// builds every referenced Huffman table, and validates that the stream is
    /// one of the SOFs this release implements.
    ///
    /// # Errors
    /// - Any error [`Self::inspect`] returns, and any parse error after the
    ///   first scan header: in a later scan header or segment, or at the end
    ///   of the input of a progressive or multi-scan frame.
    /// - [`JpegError::NotImplemented`] for SOFs that parse but are not yet
    ///   decodable for the requested shape (for example Progressive12 or
    ///   unsupported Lossless predictors).
    /// - [`JpegError::MissingHuffmanTable`] if the scan references a DC/AC
    ///   table slot that was never defined by a DHT segment.
    pub fn new(input: &'a [u8]) -> Result<Self, JpegError> {
        Self::from_bytes_with_options(input, DecodeOptions::default())
    }

    /// Build a decoder from a previously parsed [`JpegView`].
    ///
    /// # Errors
    ///
    /// Returns an error when the view describes an unsupported JPEG shape or
    /// references missing or invalid coding tables.
    pub fn from_view(view: JpegView<'a>) -> Result<Self, JpegError> {
        DEFAULT_CONTEXT.with(|ctx| Self::from_view_in_context(view, &mut ctx.borrow_mut()))
    }

    /// Build from a parsed view while charging an already-live owner baseline.
    ///
    /// # Errors
    ///
    /// Returns an error when the aggregate host budget is exceeded or the view
    /// describes unsupported or invalid coding state.
    pub(crate) fn from_view_with_external_live(
        view: JpegView<'a>,
        external_live_bytes: usize,
    ) -> Result<Self, JpegError> {
        DEFAULT_CONTEXT.with(|ctx| {
            Self::from_view_in_context_with_external_live(
                view,
                &mut ctx.borrow_mut(),
                external_live_bytes,
            )
        })
    }

    /// Build a decoder from a previously parsed [`JpegView`], reusing shared
    /// compiled DHT/DQT state from `ctx` when table contents repeat.
    ///
    /// # Errors
    ///
    /// Returns an error when the view describes an unsupported JPEG shape or
    /// references missing or invalid coding tables.
    pub fn from_view_in_context(
        view: JpegView<'a>,
        ctx: &mut DecoderContext,
    ) -> Result<Self, JpegError> {
        Self::from_view_in_context_with_external_live(view, ctx, 0)
    }

    fn from_view_in_context_with_external_live(
        view: JpegView<'a>,
        ctx: &mut DecoderContext,
        external_live_bytes: usize,
    ) -> Result<Self, JpegError> {
        let JpegView {
            bytes,
            header,
            info,
            options,
        } = view;
        let backend = Backend::detect();
        let PreparedDecoderMetadata {
            integrity,
            info,
            warnings,
            plan,
            progressive_plan,
            lossless_plan,
        } = Self::prepare_header_with_external_live(
            header,
            info,
            options,
            bytes,
            ctx,
            external_live_bytes,
        )?;
        Ok(Self {
            bytes,
            info,
            warnings,
            integrity,
            backend,
            plan,
            progressive_plan,
            lossless_plan,
            cpu_entropy_checkpoints: CpuCheckpointCache::default(),
        })
    }

    pub(super) fn from_cached_sequential_template_with_external_live(
        bytes: &'a [u8],
        options: DecodeOptions,
        ctx: &mut DecoderContext,
        external_live_bytes: usize,
    ) -> Result<Option<Self>, JpegError> {
        let Some((info, warnings, plan)) =
            ctx.clone_cached_sequential_template(bytes, external_live_bytes)?
        else {
            return Ok(None);
        };
        let integrity = DecodeIntegrity::sequential(options, info.sampling.len());
        // A lenient decode may have cached a header whose interpretation is
        // the libjpeg-turbo default; a strict caller still refuses it upfront.
        integrity.validate_header_warnings(&warnings)?;
        Ok(Some(Self {
            bytes,
            info,
            warnings,
            integrity,
            backend: Backend::detect(),
            plan,
            progressive_plan: None,
            lossless_plan: None,
            cpu_entropy_checkpoints: CpuCheckpointCache::default(),
        }))
    }

    pub(crate) fn with_view_in_context<R>(
        view: JpegView<'a>,
        ctx: &mut DecoderContext,
        operation: impl FnOnce(&Self) -> Result<R, JpegError>,
    ) -> Result<R, JpegError> {
        Self::with_view_in_context_with_external_live(view, ctx, 0, operation)
    }

    pub(super) fn with_view_in_context_with_external_live<R>(
        view: JpegView<'a>,
        ctx: &mut DecoderContext,
        external_live_bytes: usize,
        operation: impl FnOnce(&Self) -> Result<R, JpegError>,
    ) -> Result<R, JpegError> {
        // Split (multi-scan) sequential frames plan through whole-image
        // coefficients, which the single-scan plan cache does not hold.
        let cache_prefix = if view.options.color_transform() == crate::ColorTransform::Auto
            && matches!(
                view.info.sof_kind,
                SofKind::Baseline8 | SofKind::Extended8 | SofKind::Extended12
            )
            && view.header.progressive_scans.is_empty()
        {
            view.header
                .sos_offset
                .and_then(|offset| view.bytes.get(..offset))
        } else {
            None
        };
        let Some(cache_prefix) = cache_prefix else {
            let decoder =
                Self::from_view_in_context_with_external_live(view, ctx, external_live_bytes)?;
            return operation(&decoder);
        };
        let Some((slot, cached_plan)) = ctx.cached_decode_plan(cache_prefix) else {
            let decoder =
                Self::from_view_in_context_with_external_live(view, ctx, external_live_bytes)?;
            return operation(&decoder);
        };
        let integrity = DecodeIntegrity::from_header(&view.header, view.options)?;
        Self::validate_cached_plan_lease(&view.header, ctx, cached_plan, external_live_bytes)?;
        let (lease, plan) = ctx.lease_cached_decode_plan(slot)?;
        let JpegView {
            bytes,
            mut header,
            info,
            options: _,
        } = view;
        let warnings = core::mem::take(&mut header.warnings);
        drop(header);
        let decoder = Self {
            bytes,
            info,
            warnings,
            integrity,
            backend: Backend::detect(),
            plan,
            progressive_plan: None,
            lossless_plan: None,
            cpu_entropy_checkpoints: CpuCheckpointCache::default(),
        };
        let result = operation(&decoder);
        let Self { plan, .. } = decoder;
        lease.restore(plan);
        result
    }

    /// The parsed header as a public [`Info`].
    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Build a restart-marker byte-offset index for the first scan.
    ///
    /// Offsets are absolute byte positions in the original JPEG byte slice.
    /// Returns `Ok(None)` when the stream has no non-zero DRI marker. The
    /// marker after the scan's entropy-coded data is judged as decoding
    /// judges it under this decoder's policy.
    pub(crate) fn restart_index(&self) -> Result<Option<RestartIndex>, JpegError> {
        restart_index_for_stream(
            self.bytes,
            Some(self.plan.scan_offset),
            &self.info,
            self.plan.restart_interval,
            self.integrity,
        )
    }
}

#[cfg(test)]
mod tests;
