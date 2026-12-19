// SPDX-License-Identifier: MIT OR Apache-2.0

//! Safe owned codec state. Parsing, planning, and pixel reconstruction stay in J2K.

#![forbid(unsafe_code)]

#[cfg(feature = "metal")]
use crate::abi::J2K_DECODE_FAILED;
use crate::{
    abi::{
        J2kCColorInfo, J2kCCompleteness, J2kCComponentInfo, J2kCDecodeOptions, J2kCImageInfo,
        J2kCOpenOptions, J2kCOutputInfo, J2K_ALLOCATION_FAILED, J2K_ALPHA_NONE,
        J2K_ALPHA_PREMULTIPLIED, J2K_ALPHA_STRAIGHT, J2K_BUFFER_TOO_SMALL, J2K_COLOR_ENUMERATED,
        J2K_COLOR_ICC, J2K_COLOR_NONE, J2K_COLOR_UNKNOWN, J2K_I16_LE, J2K_INVALID_INPUT,
        J2K_OPEN_FLAGS, J2K_OPEN_LENIENT, J2K_OPEN_PARTIAL, J2K_SYNTAX_HT_JPEG2000_LOSSLESS,
        J2K_SYNTAX_HT_JPEG2000_LOSSY, J2K_SYNTAX_JPEG2000_LOSSLESS, J2K_SYNTAX_JPEG2000_LOSSY,
        J2K_SYNTAX_OTHER, J2K_U16_LE, J2K_U8, J2K_UNSUPPORTED, J2K_WARNING_LENIENT_RECOVERY,
    },
    error::{Error, Result},
};
#[cfg(feature = "metal")]
use j2k::BackendRequest;
use j2k::{
    BatchAlpha, BatchDecodeOptions, BatchLayout, CompressedTransferSyntax, CpuBatchDecoder,
    CpuBatchSamples, DecodeRequest, DecodeSettings, Downscale, EncodedImage, J2kColorSpec,
    J2kDecodeControl, J2kDecodeWarning, J2kDecoder, J2kReferenceGrid, J2kSupportInfo,
    NativeSampleType, PixelFormat, PreparedBatch, Rect,
};
#[cfg(feature = "metal")]
use j2k_metal::MetalBackendSession;
use std::{num::NonZeroUsize, sync::Arc};

const DEFAULT_LIMIT: u64 = 512 * 1024 * 1024;
/// Most decode threads a decoder's own pool may have.
const MAX_WORKERS: u32 = 64;

pub(crate) struct Decoder {
    pub(crate) bytes: Arc<[u8]>,
    pub(crate) settings: DecodeSettings,
    lenient: bool,
    support: J2kSupportInfo,
    grid: J2kReferenceGrid,
    pub(crate) session: CpuBatchDecoder,
    /// The decoder's own threads when `workers` asked for them; otherwise the
    /// codec's shared pool runs its work.
    pub(crate) pool: Option<rayon::ThreadPool>,
    prepared: Option<(DecodeRequest, PreparedBatch, J2kCOutputInfo)>,
    pub(crate) operation_source: Option<crate::operations::OperationSource>,
    max_output: u64,
    /// The input limit this decoder enforces on every feed; set at open.
    max_input: u64,
    /// The persistent Metal session created by `j2k_decoder_metal_init` and
    /// reused by every Metal decode on this decoder.
    #[cfg(feature = "metal")]
    metal: Option<MetalBackendSession>,
    pub(crate) poisoned: bool,
}

// The C contract permits serial ownership transfer between threads.
const _: fn() = || {
    fn require_send<T: Send>() {}
    require_send::<Decoder>();
};

impl Decoder {
    pub(crate) fn input_limit(options: J2kCOpenOptions) -> Result<u64> {
        if options.flags & !J2K_OPEN_FLAGS != 0 || options.workers > MAX_WORKERS {
            return Err(Error::argument("unknown open flags, or workers above 64"));
        }
        Ok(if options.max_input_bytes == 0 {
            DEFAULT_LIMIT
        } else {
            options.max_input_bytes
        })
    }

    pub(crate) fn open(input: &[u8], options: J2kCOpenOptions) -> Result<Self> {
        if input.len() as u64 > Self::input_limit(options)? {
            return Err(Error::limit("encoded input exceeds max_input_bytes"));
        }
        if !is_jpeg2000(input) {
            return Err(Error::new(
                J2K_INVALID_INPUT,
                "input is not a JP2/JPH file or a raw JPEG 2000 codestream",
            ));
        }
        let settings = if options.flags & J2K_OPEN_LENIENT == 0 {
            DecodeSettings::strict()
        } else {
            DecodeSettings::lenient()
        }
        .with_partial_codestream(options.flags & J2K_OPEN_PARTIAL != 0);
        let support = J2kDecoder::inspect_support_with_settings(input, settings)?;
        let grid = inspect_grid(input, settings)?;
        let pool = match options.workers {
            0 => None,
            threads => Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads as usize)
                    .thread_name(|index| format!("j2k-c-{index}"))
                    .build()
                    .map_err(|_| {
                        Error::new(
                            J2K_ALLOCATION_FAILED,
                            "could not start the decoder's threads",
                        )
                    })?,
            ),
        };
        let mut batch_options = BatchDecodeOptions::default();
        batch_options.layout = BatchLayout::Nhwc;
        batch_options.settings = settings;
        // The codec spreads a lone image over the rayon pool it runs in whatever the
        // worker count, so more batch workers would only be allocated and left idle.
        batch_options.workers = NonZeroUsize::new(1);
        Ok(Self {
            // A single infallible allocation: exhaustion aborts, as documented in docs/api.md.
            bytes: Arc::from(input),
            settings,
            lenient: options.flags & J2K_OPEN_LENIENT != 0,
            support,
            grid,
            session: CpuBatchDecoder::new(batch_options),
            pool,
            prepared: None,
            operation_source: None,
            max_output: if options.max_output_bytes == 0 {
                DEFAULT_LIMIT
            } else {
                options.max_output_bytes
            },
            max_input: Self::input_limit(options)?,
            #[cfg(feature = "metal")]
            metal: None,
            poisoned: false,
        })
    }

    /// Replace the codestream this decoder holds, keeping its
    /// threads, session, settings, limits, and Metal session. The new input is
    /// fully inspected before any state is replaced, so a failed feed keeps
    /// the previous codestream inspectable and decodable.
    pub(crate) fn feed(&mut self, input: &[u8]) -> Result<()> {
        if input.is_empty() {
            return Err(Error::new(J2K_INVALID_INPUT, "encoded input is empty"));
        }
        if input.len() as u64 > self.max_input {
            return Err(Error::limit("encoded input exceeds max_input_bytes"));
        }
        if !is_jpeg2000(input) {
            return Err(Error::new(
                J2K_INVALID_INPUT,
                "input is not a JP2/JPH file or a raw JPEG 2000 codestream",
            ));
        }
        let support = J2kDecoder::inspect_support_with_settings(input, self.settings)?;
        let grid = inspect_grid(input, self.settings)?;
        self.bytes = Arc::from(input);
        self.support = support;
        self.grid = grid;
        self.prepared = None;
        self.operation_source = None;
        Ok(())
    }

    /// The compressed transfer syntax class of the held codestream.
    pub(crate) fn transfer_syntax(&self) -> u32 {
        match self.support.transfer_syntax {
            CompressedTransferSyntax::Jpeg2000Lossless => J2K_SYNTAX_JPEG2000_LOSSLESS,
            CompressedTransferSyntax::Jpeg2000Lossy => J2K_SYNTAX_JPEG2000_LOSSY,
            CompressedTransferSyntax::HtJpeg2000Lossless => J2K_SYNTAX_HT_JPEG2000_LOSSLESS,
            CompressedTransferSyntax::HtJpeg2000Lossy => J2K_SYNTAX_HT_JPEG2000_LOSSY,
            _ => J2K_SYNTAX_OTHER,
        }
    }

    /// The native output layout of a full-image, full-resolution
    /// request, derived from header facts alone, without batch-engine planning. The
    /// layout is that of the core whole-image decoder: raw codestreams with one
    /// or three unsigned components of equal 8- to 16-bit precision, without
    /// uniform component subsampling. Any other request returns
    /// `J2K_UNSUPPORTED` so callers keep `prepare`/`prepare_layout` (the batch
    /// route) as their general path. Sub-8-bit samples stay on the batch route
    /// because the core decoder widens them to the full 8-bit container range.
    pub(crate) fn output_info_native(&self, options: J2kCDecodeOptions) -> Result<J2kCOutputInfo> {
        if options.reserved != 0 {
            return Err(Error::argument("reserved decode options must be zero"));
        }
        if [
            options.x,
            options.y,
            options.width,
            options.height,
            options.reduction,
        ] != [0; 5]
        {
            return Err(Error::new(
                J2K_UNSUPPORTED,
                "the core whole-image route covers the full image at full resolution",
            ));
        }
        let precision = self.native_precision()?;
        let (width, height) = self.support.info.dimensions;
        let components = u32::from(self.support.component_count());
        let (sample_type, sample_bytes) = match precision {
            8 => (J2K_U8, 1_u64),
            9..=16 => (J2K_U16_LE, 2),
            _ => {
                return Err(Error::internal(
                    "native output precision is outside the representable range",
                ));
            }
        };
        let row_bytes = u64::from(width) * u64::from(components) * sample_bytes;
        let buffer_bytes = row_bytes
            .checked_mul(u64::from(height))
            .ok_or_else(|| Error::limit("output size overflow"))?;
        self.check_output_limit(buffer_bytes)?;
        Ok(J2kCOutputInfo {
            x: 0,
            y: 0,
            width,
            height,
            channels: components,
            sample_type,
            precision,
            alpha: J2K_ALPHA_NONE,
            row_bytes,
            buffer_bytes,
            warnings: 0,
            ..Default::default()
        })
    }

    /// Return the uniform bit depth when the codestream qualifies for the core
    /// whole-image route.
    fn native_precision(&self) -> Result<u32> {
        if self.support.file_metadata.is_some() {
            return Err(Error::new(
                J2K_UNSUPPORTED,
                "the core whole-image route covers raw codestreams; file-wrapped inputs use the general route",
            ));
        }
        let components = u32::from(self.support.component_count());
        if components != 1 && components != 3 {
            return Err(Error::new(
                J2K_UNSUPPORTED,
                "the core whole-image route covers one or three interleaved components",
            ));
        }
        let precision = self.uniform_precision()?;
        if has_uniform_component_subsampling(&self.support) {
            return Err(Error::new(
                J2K_UNSUPPORTED,
                "the core whole-image route rejects uniform component subsampling",
            ));
        }
        Ok(precision)
    }

    /// The common bit depth of unsigned components; the core whole-image
    /// decoder's interleaved output requires this.
    fn uniform_precision(&self) -> Result<u32> {
        if self.support.has_signed_components() {
            return Err(Error::new(
                J2K_UNSUPPORTED,
                "the core whole-image route covers unsigned components",
            ));
        }
        let first = self
            .support
            .components
            .first()
            .ok_or_else(|| Error::internal("codestream has no components"))?;
        let precision = u32::from(first.bit_depth);
        if self
            .support
            .components
            .iter()
            .any(|component| u32::from(component.bit_depth) != precision)
        {
            return Err(Error::new(
                J2K_UNSUPPORTED,
                "the core whole-image route covers components of uniform precision",
            ));
        }
        if !(8..=16).contains(&precision) {
            return Err(Error::new(
                J2K_UNSUPPORTED,
                "the core whole-image route covers 8- to 16-bit unsigned components",
            ));
        }
        Ok(precision)
    }

    /// Decode a full-image, full-resolution request through the core whole-image
    /// decoder instead of the prepared batch session. The caller may already have
    /// prepared a plan; this method ignores it. For layouts this route represents,
    /// the output bytes match `j2k_decoder_decode_into` on the same codestream.
    pub(crate) fn decode_full_core(
        &mut self,
        options: J2kCDecodeOptions,
        output: &mut [u8],
        stride: usize,
    ) -> Result<J2kCOutputInfo> {
        let info = self.output_info_native(options)?;
        let required = self.output_span(info, stride)?;
        if output.len() < required {
            return Err(Error::new(
                J2K_BUFFER_TOO_SMALL,
                "output buffer is shorter than the requested strided image",
            ));
        }
        let fmt = core_pixel_format(&info).ok_or_else(|| {
            Error::new(
                J2K_UNSUPPORTED,
                "the core whole-image route does not represent this layout",
            )
        })?;
        let bytes = Arc::clone(&self.bytes);
        let settings = self.settings;
        let outcome = in_pool(self.pool.as_ref(), move || {
            let mut decoder = j2k::J2kDecoder::new_with_settings(&bytes, settings)?;
            decoder.decode_into(output, stride, fmt)
        })
        .map_err(|error| Error::codec(&error))?;
        if !outcome.warnings.iter().all(|warning| self.allows(*warning)) {
            return Err(Error::internal(
                "decode reported a warning its settings do not allow",
            ));
        }
        Ok(info)
    }

    pub(crate) fn info(&self) -> J2kCImageInfo {
        J2kCImageInfo {
            width: self.support.info.dimensions.0,
            height: self.support.info.dimensions.1,
            components: self.support.info.components.into(),
            resolution_levels: self.support.info.resolution_levels.into(),
            has_signed_components: self.support.has_signed_components().into(),
            has_icc_profile: self
                .support
                .file_metadata
                .as_ref()
                .is_some_and(j2k::J2kFileMetadata::has_icc_profile)
                .into(),
            image_x0: self.grid.image_origin.0,
            image_y0: self.grid.image_origin.1,
            tile_x0: self.grid.tile_origin.0,
            tile_y0: self.grid.tile_origin.1,
            tile_width: self.grid.tile_size.0,
            tile_height: self.grid.tile_size.1,
            ..Default::default()
        }
    }

    /// Which reductions of the input decode exactly; see
    /// [`J2kDecoder::codestream_completeness`].
    pub(crate) fn completeness(&self) -> Result<J2kCCompleteness> {
        let mut decoder = J2kDecoder::new_with_settings(&self.bytes, self.settings)?;
        let report = match self.pool.as_ref() {
            Some(pool) => pool.install(|| decoder.codestream_completeness()),
            None => decoder.codestream_completeness(),
        }?;
        Ok(J2kCCompleteness {
            complete: report.is_complete().into(),
            has_exact_reduction: report.min_exact_reduction().is_some().into(),
            min_exact_reduction: report.min_exact_reduction().map_or(0, u32::from),
            ..Default::default()
        })
    }

    /// The colour specification decoding applies: the file's first COLR box.
    pub(crate) fn color_info(&self) -> J2kCColorInfo {
        let Some(metadata) = self.support.file_metadata.as_ref() else {
            return J2kCColorInfo::default();
        };
        let (specification, value) = match metadata.primary_color_spec() {
            None => (J2K_COLOR_NONE, 0),
            Some(J2kColorSpec::Enumerated { value }) => (J2K_COLOR_ENUMERATED, *value),
            Some(J2kColorSpec::IccProfile { .. }) => (J2K_COLOR_ICC, 0),
            Some(J2kColorSpec::Unknown { method }) => (J2K_COLOR_UNKNOWN, u32::from(*method)),
        };
        J2kCColorInfo {
            specification,
            value,
            specifications: u32::try_from(metadata.color_specs.len()).unwrap_or(u32::MAX),
            icc_profile_bytes: self.icc_profile().map_or(0, |profile| profile.len() as u64),
            ..Default::default()
        }
    }

    /// The ICC profile decoding applies, when the first COLR box carries one.
    pub(crate) fn icc_profile(&self) -> Option<&[u8]> {
        self.support.file_metadata.as_ref()?.icc_profile()
    }

    /// The source image's width and height.
    pub(crate) fn image_size(&self) -> (u32, u32) {
        self.support.info.dimensions
    }

    pub(crate) fn reference_grid(&self) -> J2kReferenceGrid {
        self.grid
    }

    pub(crate) fn component(&self, index: u32) -> Result<J2kCComponentInfo> {
        let value = self
            .support
            .components
            .get(index as usize)
            .ok_or_else(|| Error::argument("component index is outside the codestream"))?;
        Ok(J2kCComponentInfo {
            precision: value.bit_depth.into(),
            is_signed: value.signed.into(),
            sampling_x: value.x_rsiz.into(),
            sampling_y: value.y_rsiz.into(),
            ..Default::default()
        })
    }

    pub(crate) fn prepare(&mut self, options: J2kCDecodeOptions) -> Result<J2kCOutputInfo> {
        let request = decode_request(options)?;
        // Codec planning cost follows the declared geometry, so reject forged image or
        // tile dimensions before planning when even one byte per output sample exceeds the limit.
        self.check_output_limit(self.minimum_output_bytes(options))?;
        let info = self.prepare_layout(request)?;
        // Row layout probes also populate the cache, without packed-output admission.
        self.check_output_limit(info.buffer_bytes)?;
        Ok(info)
    }

    /// Explicit input preparation, outside later operation controls.
    pub(crate) fn prepare_operations(&mut self) -> Result<()> {
        self.prepare_operations_with(None)
    }

    /// Prepare immutable source facts once, under `control`'s working limit
    /// and cancellation when it is given. Only a successful preparation is
    /// kept, so a cancelled one can be retried with a fresh token.
    pub(crate) fn prepare_operations_with(
        &mut self,
        control: Option<&J2kDecodeControl>,
    ) -> Result<()> {
        if self.operation_source.is_some() {
            return Ok(());
        }
        let input = Vec::from([EncodedImage::operation_source(Arc::clone(&self.bytes))]);
        let Self { session, pool, .. } = self;
        let batch = in_pool(pool.as_ref(), || match control {
            None => session.prepare(input),
            Some(control) => session.prepare_with_control(input, control),
        })
        .map_err(Error::infrastructure)?;
        if let Some(error) = batch.errors().first() {
            return Err(Error::item(&error.source));
        }
        let [group] = batch.groups() else {
            return Err(Error::internal("expected one source group"));
        };
        let [image] = group.images() else {
            return Err(Error::internal("expected one source image"));
        };
        let image = image.clone();
        let max_reduction = match control {
            None => {
                let mut decoder = J2kDecoder::new_with_settings(&self.bytes, self.settings)?;
                in_pool(self.pool.as_ref(), || decoder.max_reduction_levels())?
            }
            Some(control) => {
                let mut decoder =
                    J2kDecoder::new_with_control(&self.bytes, self.settings, control)?;
                in_pool(self.pool.as_ref(), || {
                    decoder.max_reduction_levels_with_control(control)
                })?
            }
        };
        self.operation_source = Some(crate::operations::OperationSource {
            image,
            max_reduction,
        });
        Ok(())
    }

    pub(crate) fn release_legacy_preparation(&mut self) {
        self.prepared = None;
    }

    /// Classify native output without applying the packed-output byte limit.
    pub(crate) fn prepare_layout(&mut self, request: DecodeRequest) -> Result<J2kCOutputInfo> {
        self.prepare_layout_with(request, None)
    }

    fn prepare_layout_with(
        &mut self,
        request: DecodeRequest,
        control: Option<&J2kDecodeControl>,
    ) -> Result<J2kCOutputInfo> {
        if let Some((cached, _, info)) = &self.prepared {
            if *cached == request {
                return Ok(*info);
            }
        }
        // Keep at most one plan; release it before preparing a different request.
        self.prepared = None;
        let input = Vec::from([EncodedImage::new(Arc::clone(&self.bytes), request)]);
        let Self { session, pool, .. } = self;
        let batch = in_pool(pool.as_ref(), || match control {
            None => session.prepare(input),
            Some(control) => session.prepare_with_control(input, control),
        })
        .map_err(Error::infrastructure)?;
        if let Some(error) = batch.errors().first() {
            return Err(Error::item(&error.source));
        }
        let [group] = batch.groups() else {
            return Err(Error::internal("expected one prepared image group"));
        };
        let [image] = group.images() else {
            return Err(Error::internal("expected one prepared image"));
        };
        let output = native_output_info(
            group.info(),
            image.plan().output_rect(),
            image.used_lenient_metadata_recovery(),
        )?;
        self.prepared = Some((request, batch, output));
        Ok(output)
    }

    pub(crate) fn output_span(&self, info: J2kCOutputInfo, stride: usize) -> Result<usize> {
        if (stride as u64) < info.row_bytes {
            return Err(Error::argument("stride is smaller than row_bytes"));
        }
        let required = (stride as u64)
            .checked_mul(u64::from(info.height) - 1)
            .and_then(|prefix| prefix.checked_add(info.row_bytes))
            .ok_or_else(|| Error::limit("strided output size overflow"))?;
        self.check_output_limit(required)?;
        usize::try_from(required)
            .map_err(|_| Error::limit("output does not fit the host address space"))
    }

    /// One byte per sample position of the requested area, clipped to the source, at the
    /// requested resolution, on the grid the decode writes. Never exceeds the prepared
    /// `buffer_bytes` of a valid request.
    fn minimum_output_bytes(&self, options: J2kCDecodeOptions) -> u64 {
        let (width, height) = self.support.info.dimensions;
        let span = |start: u32, length: u32, end: u32| {
            u64::from(start.saturating_add(length).min(end) - start.min(end))
        };
        let (columns, rows) = if [options.x, options.y, options.width, options.height] == [0; 4] {
            (u64::from(width), u64::from(height))
        } else {
            (
                span(options.x, options.width, width),
                span(options.y, options.height, height),
            )
        };
        // A span of pixels holds at least its length divided by the sampling
        // every component shares, rounded down, of that grid's samples.
        let (step_x, step_y) = self.grid.output_sampling;
        ((columns / u64::from(step_x.max(1))) >> options.reduction)
            * ((rows / u64::from(step_y.max(1))) >> options.reduction)
    }

    pub(crate) fn check_output_limit(&self, bytes: u64) -> Result<()> {
        if bytes > self.max_output || bytes > isize::MAX as u64 {
            return Err(Error::limit(
                "output exceeds max_output_bytes or the host address space",
            ));
        }
        Ok(())
    }

    pub(crate) fn decode_prepared(&mut self, output: &mut [u8], stride: usize) -> Result<()> {
        let (_, prepared, info) = self
            .prepared
            .as_ref()
            .ok_or_else(|| Error::internal("decode requires a prepared request"))?;
        let Self { session, pool, .. } = self;
        let result = in_pool(pool.as_ref(), || session.decode_prepared(prepared))
            .map_err(Error::infrastructure)?;
        if let Some(error) = result.errors().first() {
            return Err(Error::item(&error.source));
        }
        let [group] = result.groups() else {
            return Err(Error::internal("expected one decoded image group"));
        };
        let expected_rect = Rect {
            x: info.x,
            y: info.y,
            w: info.width,
            h: info.height,
        };
        if group.source_indices() != [0]
            || group.decoded_rects() != [expected_rect]
            || group.info() != prepared.groups()[0].info()
            || !group
                .warnings()
                .iter()
                .flatten()
                .all(|warning| self.allows(*warning))
        {
            return Err(Error::internal(
                "decoded output disagrees with the prepared contract",
            ));
        }
        write_native_samples(group.samples(), *info, output, stride)
    }
}

#[cfg(feature = "metal")]
impl Decoder {
    /// Create the decoder's persistent Metal session. Idempotent;
    /// `J2K_UNSUPPORTED` when Metal is unavailable on this host. Every
    /// successful `metal_decode_full` call reuses this session.
    pub(crate) fn metal_init(&mut self) -> Result<()> {
        if self.metal.is_none() {
            let session = MetalBackendSession::system_default()
                .map_err(|error| Error::new(J2K_UNSUPPORTED, error.to_string()))?;
            self.metal = Some(session);
        }
        Ok(())
    }

    /// Decode the full image at full resolution on the Metal GPU backend,
    /// strictly without CPU fallback, into a caller-owned strided buffer. The
    /// request must use the full image at reduction 0 and a layout the core
    /// whole-image route represents. Decoding reuses the session created by
    /// [`Self::metal_init`] and every failure leaves the output untouched.
    pub(crate) fn metal_decode_full(
        &mut self,
        options: J2kCDecodeOptions,
        output: &mut [u8],
        stride: usize,
    ) -> Result<J2kCOutputInfo> {
        let info = self.output_info_native(options)?;
        let required = self.output_span(info, stride)?;
        if output.len() < required {
            return Err(Error::new(
                J2K_BUFFER_TOO_SMALL,
                "output buffer is shorter than the requested strided image",
            ));
        }
        let fmt = core_pixel_format(&info).ok_or_else(|| {
            Error::new(
                J2K_UNSUPPORTED,
                "Metal decode does not represent this layout",
            )
        })?;
        let session = self
            .metal
            .as_ref()
            .ok_or_else(|| Error::new(J2K_UNSUPPORTED, "the Metal backend is not initialized"))?;
        let bytes = Arc::clone(&self.bytes);
        let request = j2k_metal::MetalDecodeRequest::full(fmt, BackendRequest::Metal);
        // The whole-image route is raw-codestream-only: `output_info_native`
        // rejects file-wrapped inputs, so `J2K_OPEN_LENIENT` metadata recovery
        // cannot apply, and a partial codestream cannot satisfy a full-image
        // request. Parse with the codec defaults.
        let mut decoder =
            j2k_metal::J2kDecoder::new(&bytes).map_err(|error| metal_error(&error))?;
        let surface = decoder
            .decode_request_to_device_with_session(request, session)
            .map_err(|error| metal_error(&error))?;

        // Download tightly packed rows first so a failed copy cannot leave the
        // caller's destination partially written, then place each row without
        // touching inter-row padding or trailing bytes.
        let row_bytes = usize::try_from(info.row_bytes)
            .map_err(|_| Error::internal("row size does not fit in usize"))?;
        let height = usize::try_from(info.height)
            .map_err(|_| Error::internal("image height does not fit in usize"))?;
        let tight_len = row_bytes
            .checked_mul(height)
            .ok_or_else(|| Error::limit("output size overflow"))?;
        let mut staging = Vec::new();
        staging
            .try_reserve_exact(tight_len)
            .map_err(|_| Error::limit("could not allocate the Metal staging buffer"))?;
        staging.resize(tight_len, 0);
        surface
            .download_into(&mut staging, row_bytes)
            .map_err(|error| metal_error(&error))?;
        for (row, samples) in staging.chunks_exact(row_bytes).enumerate() {
            let start = row * stride;
            output[start..start + row_bytes].copy_from_slice(samples);
        }
        Ok(info)
    }
}

/// Map a Metal backend failure to the C ABI status codes.
#[cfg(feature = "metal")]
fn metal_error(error: &j2k_metal::Error) -> Error {
    let message = error.to_string();
    let code = match error {
        j2k_metal::Error::Decode(source) => return Error::codec(source),
        j2k_metal::Error::BatchInfrastructure(source) => return Error::infrastructure(*source),
        j2k_metal::Error::Buffer(_) => J2K_BUFFER_TOO_SMALL,
        j2k_metal::Error::UnsupportedBackend { .. }
        | j2k_metal::Error::UnsupportedMetalRequest { .. }
        | j2k_metal::Error::MetalUnavailable => J2K_UNSUPPORTED,
        _ => J2K_DECODE_FAILED,
    };
    Error::new(code, message)
}

impl Decoder {
    /// Whether this decoder's settings permit a decode to report `warning`:
    /// a lenient decoder its metadata recoveries, a strict one nothing.
    pub(crate) fn allows(&self, warning: J2kDecodeWarning) -> bool {
        self.lenient && matches!(warning, J2kDecodeWarning::LenientMetadataRecovery)
    }
}

/// Run `operation` on `pool` when the decoder has its own threads, and on the
/// caller's thread (with the codec's shared pool) otherwise.
pub(crate) fn in_pool<T: Send>(
    pool: Option<&rayon::ThreadPool>,
    operation: impl FnOnce() -> T + Send,
) -> T {
    match pool {
        Some(pool) => pool.install(operation),
        None => operation(),
    }
}

/// `J2K_WARNING_*` bits of decode warnings.
pub(crate) fn warning_bits(warnings: &[J2kDecodeWarning]) -> u32 {
    warnings.iter().fold(0, |bits, warning| match warning {
        J2kDecodeWarning::LenientMetadataRecovery => bits | J2K_WARNING_LENIENT_RECOVERY,
        _ => bits,
    })
}

fn inspect_grid(input: &[u8], settings: DecodeSettings) -> Result<J2kReferenceGrid> {
    if settings.is_partial_codestream() {
        // The codestream box may extend past the available bytes.
        Ok(j2k::J2kView::parse_with_settings(input, settings)?.reference_grid())
    } else {
        Ok(J2kDecoder::inspect_reference_grid(input)?)
    }
}

/// JP2/JPH signature box, or the SOC and SIZ markers that open a raw codestream.
fn is_jpeg2000(input: &[u8]) -> bool {
    const JP2_SIGNATURE: [u8; 12] = [0, 0, 0, 12, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A];
    input.starts_with(&JP2_SIGNATURE) || input.starts_with(&[0xFF, 0x4F, 0xFF, 0x51])
}

fn decode_request(options: J2kCDecodeOptions) -> Result<DecodeRequest> {
    if options.reserved != 0 {
        return Err(Error::argument("reserved decode options must be zero"));
    }
    let scale = match options.reduction {
        0 => Downscale::None,
        1 => Downscale::Half,
        2 => Downscale::Quarter,
        3 => Downscale::Eighth,
        _ => {
            return Err(Error::new(
                J2K_UNSUPPORTED,
                "reduction must be between zero and three",
            ))
        }
    };
    let full = [options.x, options.y, options.width, options.height] == [0; 4];
    let roi = Rect {
        x: options.x,
        y: options.y,
        w: options.width,
        h: options.height,
    };
    if !full && (roi.w == 0 || roi.h == 0) {
        return Err(Error::argument("region width and height must be positive"));
    }
    Ok(match (full, options.reduction) {
        (true, 0) => DecodeRequest::Full,
        (true, _) => DecodeRequest::Reduced { scale },
        (false, 0) => DecodeRequest::Region { roi },
        (false, _) => DecodeRequest::RegionReduced { roi, scale },
    })
}

/// The core decoder's whole-image pixel format matching a native C output
/// layout, or `None` when the core whole-image path cannot represent it.
fn core_pixel_format(info: &J2kCOutputInfo) -> Option<PixelFormat> {
    match (info.channels, info.sample_type, info.alpha) {
        (1, J2K_U8, J2K_ALPHA_NONE) => Some(PixelFormat::Gray8),
        (1, J2K_U16_LE, J2K_ALPHA_NONE) => Some(PixelFormat::Gray16),
        (3, J2K_U8, J2K_ALPHA_NONE) => Some(PixelFormat::Rgb8),
        (3, J2K_U16_LE, J2K_ALPHA_NONE) => Some(PixelFormat::Rgb16),
        _ => None,
    }
}

pub(crate) fn native_output_info(
    info: &j2k::BatchGroupInfo,
    rect: Rect,
    used_recovery: bool,
) -> Result<J2kCOutputInfo> {
    let (sample_type, width) = match info.sample_type {
        NativeSampleType::U8 => (J2K_U8, 1_u64),
        NativeSampleType::U16 => (J2K_U16_LE, 2),
        NativeSampleType::I16 => (J2K_I16_LE, 2),
        _ => {
            return Err(Error::new(
                J2K_UNSUPPORTED,
                "unsupported native sample type",
            ))
        }
    };
    let alpha = match info.alpha {
        BatchAlpha::None => J2K_ALPHA_NONE,
        BatchAlpha::Straight => J2K_ALPHA_STRAIGHT,
        BatchAlpha::Premultiplied => J2K_ALPHA_PREMULTIPLIED,
        _ => {
            return Err(Error::new(
                J2K_UNSUPPORTED,
                "unsupported alpha interpretation",
            ))
        }
    };
    if rect.w == 0 || rect.h == 0 {
        return Err(Error::internal("codec planned an empty output rectangle"));
    }
    let channels = u32::try_from(info.color.channels())
        .map_err(|_| Error::internal("channel count does not fit u32"))?;
    let row_bytes = u64::from(rect.w) * u64::from(channels) * width;
    let buffer_bytes = row_bytes
        .checked_mul(u64::from(rect.h))
        .ok_or_else(|| Error::limit("output size overflow"))?;
    if buffer_bytes > isize::MAX as u64 {
        return Err(Error::limit("output exceeds the host address space"));
    }
    let output = J2kCOutputInfo {
        x: rect.x,
        y: rect.y,
        width: rect.w,
        height: rect.h,
        channels,
        sample_type,
        precision: info.precision.into(),
        alpha,
        row_bytes,
        buffer_bytes,
        warnings: if used_recovery {
            J2K_WARNING_LENIENT_RECOVERY
        } else {
            0
        },
        ..Default::default()
    };
    Ok(output)
}

pub(crate) fn write_native_samples(
    samples: &CpuBatchSamples,
    info: J2kCOutputInfo,
    output: &mut [u8],
    stride: usize,
) -> Result<()> {
    let row_samples = info.width as usize * info.channels as usize;
    if samples.len() != row_samples * info.height as usize {
        return Err(Error::internal(
            "decoded sample count disagrees with output geometry",
        ));
    }
    // No writes occur until the complete codec result and layout have succeeded.
    match (samples, info.sample_type) {
        (CpuBatchSamples::U8(samples), J2K_U8) => {
            for (src, dst) in samples
                .chunks_exact(row_samples)
                .zip(output.chunks_mut(stride))
            {
                dst[..src.len()].copy_from_slice(src);
            }
        }
        (CpuBatchSamples::U16(samples), J2K_U16_LE) => {
            for (src, dst) in samples
                .chunks_exact(row_samples)
                .zip(output.chunks_mut(stride))
            {
                for (value, bytes) in src.iter().zip(dst.as_chunks_mut::<2>().0) {
                    bytes.copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        (CpuBatchSamples::I16(samples), J2K_I16_LE) => {
            for (src, dst) in samples
                .chunks_exact(row_samples)
                .zip(output.chunks_mut(stride))
            {
                for (value, bytes) in src.iter().zip(dst.as_chunks_mut::<2>().0) {
                    bytes.copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        _ => {
            return Err(Error::internal(
                "decoded sample type disagrees with output layout",
            ))
        }
    }
    Ok(())
}

fn has_uniform_component_subsampling(support: &J2kSupportInfo) -> bool {
    let Some(first) = support.components.first() else {
        return false;
    };
    let sampling = (first.x_rsiz, first.y_rsiz);
    sampling != (1, 1)
        && support
            .components
            .iter()
            .all(|component| (component.x_rsiz, component.y_rsiz) == sampling)
}
