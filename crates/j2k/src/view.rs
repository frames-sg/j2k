// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    backend::{image as backend_image, inspect_info, inspect_info_from_image, Image},
    decode::{
        decode_full_image_on_route, decode_image_region_into_with_native_context,
        decode_native_components_with_native_context, decode_warnings_for_image, full_image_route,
        native_components_route, native_region_components_route, validate_buffer, validate_region,
        J2kDecodeOutcome, J2kDecodedComponents, J2kDecodedNativeComponents, NativeRoute,
        PlanesBudget, RouteRequest,
    },
    parse::{parse_image_info, parse_info},
    scratch::J2kScratchPool,
    CpuDecodeParallelism, DecodeSettings, J2kCodingStyle, J2kError, J2kReferenceGrid,
    J2kSupportInfo,
};
use j2k_core::{Downscale, Info, PassthroughCandidate, PixelFormat, Rect};

mod completeness;
mod control;
mod deep_scale;
mod device;
pub use completeness::J2kCodestreamCompleteness;
pub use control::{J2kCancellationToken, J2kDecodeControl};
#[doc(hidden)]
pub use device::DevicePlanSource;
mod plan;
mod rows;
pub use plan::{
    J2kDecodePlan, J2kDecodeRoute, J2kNativeRegionDecodePlan, J2kRegionDecodePlan,
    J2kSampleInterpretation, J2kStreamingBlocker,
};
mod srgb8;
mod traits;

fn open_image<'a>(
    input: &'a [u8],
    settings: DecodeSettings,
    control: Option<&J2kDecodeControl>,
) -> Result<Image<'a>, J2kError> {
    match control {
        None => backend_image(input, settings, None),
        Some(control) => crate::backend::image_for_operation(input, settings, 0, 0, Some(control)),
    }
}

/// Borrowed parse result for a JP2 or raw JPEG 2000 / HTJ2K codestream.
///
/// Use this when a caller wants to inspect metadata once and build a decoder
/// later without copying compressed tile bytes.
pub struct J2kView<'a> {
    bytes: &'a [u8],
    reference_grid: J2kReferenceGrid,
    support_info: J2kSupportInfo,
    image: Image<'a>,
    settings: DecodeSettings,
}

impl<'a> J2kView<'a> {
    /// Parse container/codestream metadata into a borrowed view.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the input is not a supported JP2/J2C/HTJ2K
    /// stream or when backend inspection rejects the codestream.
    pub fn parse(input: &'a [u8]) -> Result<Self, J2kError> {
        Self::parse_with_settings(input, DecodeSettings::default())
    }

    /// Parse container/codestream metadata with a per-image validation policy.
    ///
    /// [`DecodeSettings::default`] is strict. Explicit lenient mode is limited
    /// to the JP2/JPH metadata recoveries documented by
    /// [`DecodeSettings::lenient`].
    ///
    /// # Errors
    /// Returns [`J2kError`] when the input is unsupported or malformed outside
    /// the selected policy's documented recovery boundary.
    pub fn parse_with_settings(
        input: &'a [u8],
        settings: DecodeSettings,
    ) -> Result<Self, J2kError> {
        Self::parse_with(input, settings, None)
    }

    /// Parse container/codestream metadata under one operation's controls.
    ///
    /// The native image parse and header inspection stay within the control's
    /// working-memory limit and stop at their cooperative checkpoints when it
    /// is cancelled. The output limit does not apply: parsing allocates no
    /// output. The parsed view retains only what it actually holds; the
    /// control's allowance is not carried into later operations.
    ///
    /// # Errors
    /// Returns the errors of [`Self::parse_with_settings`], or a resource-limit
    /// or cancellation error.
    pub fn parse_with_control(
        input: &'a [u8],
        settings: DecodeSettings,
        control: &J2kDecodeControl,
    ) -> Result<Self, J2kError> {
        Self::parse_with(input, settings, Some(control))
    }

    fn parse_with(
        input: &'a [u8],
        settings: DecodeSettings,
        control: Option<&J2kDecodeControl>,
    ) -> Result<Self, J2kError> {
        let image = open_image(input, settings, control)?;
        let support_info =
            crate::parse::image_info_from_parsed(&image, control)?.into_support_info();
        Ok(Self {
            bytes: input,
            reference_grid: J2kReferenceGrid::of_native(&image, support_info.info.dimensions),
            support_info,
            image,
            settings,
        })
    }

    /// Header-derived image metadata.
    pub fn info(&self) -> &Info {
        &self.support_info.info
    }

    /// Where the image and its tiles lie on the JPEG 2000 reference grid.
    #[must_use]
    pub const fn reference_grid(&self) -> J2kReferenceGrid {
        self.reference_grid
    }

    /// Full JPEG 2000 / HTJ2K metadata from the validated main header and file boxes.
    pub fn support_info(&self) -> Option<&J2kSupportInfo> {
        Some(&self.support_info)
    }

    /// Original compressed bytes backing this view.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Return a byte-preserving passthrough candidate when the native parser
    /// classified the compressed syntax and payload shape.
    pub fn passthrough_candidate(&self) -> Option<PassthroughCandidate<'a>> {
        // Never pass through recovered metadata or an incomplete input.
        if self.image.used_lenient_metadata_recovery() || self.settings.is_partial_codestream() {
            return None;
        }
        Some(PassthroughCandidate::new(
            self.bytes,
            self.support_info.transfer_syntax,
            self.support_info.payload_kind,
            self.support_info.info.clone(),
        ))
    }
}

/// JPEG 2000 / HTJ2K decoder with full-frame, ROI, and scaled output methods.
///
/// The decoder borrows compressed tile bytes and owns reusable native decode
/// context so repeated operations can avoid reparsing backend state.
pub struct J2kDecoder<'a> {
    bytes: &'a [u8],
    info: Info,
    // Retain just the original layout or its refusal across changes of scale.
    native_output: Result<crate::BatchGroupInfo, crate::BatchItemError>,
    reference_grid: J2kReferenceGrid,
    image: Option<Image<'a>>,
    image_reduction_levels: u8,
    source_max_reduction_levels: Option<u8>,
    preparation_cache_limit_bytes: usize,
    preparation_cache_stats: j2k_core::CacheStats,
    settings: DecodeSettings,
    native_context: j2k_native::DecoderContext<'a>,
    /// Set by [`Self::set_full_decode_planes_budget`]; see
    /// [`Self::full_decode_planes_budget`].
    full_decode_planes_budget: Option<usize>,
}

/// Options for bounded J2K row decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct J2kRowDecodeOptions {
    max_rows_per_stripe: u32,
    max_stripe_bytes: usize,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
/// Marker type used by generic tile-batch decode traits.
pub struct J2kCodec;

impl<'a> J2kDecoder<'a> {
    /// Inspect JP2/J2C/HTJ2K metadata without decoding pixels.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the input cannot be parsed or inspected as a
    /// supported JPEG 2000 / HTJ2K image.
    pub fn inspect(input: &'a [u8]) -> Result<Info, J2kError> {
        match parse_info(input) {
            Ok(info) => Ok(info),
            Err(error) if should_retry_with_backend(&error) => inspect_info(input),
            Err(error) => Err(error),
        }
    }

    /// Read header metadata and the tile-specific reduction limit in one open.
    /// The support data stays charged while the tile headers are inspected.
    #[doc(hidden)]
    pub fn inspect_with_tile_headers(
        input: &'a [u8],
    ) -> Result<(J2kSupportInfo, J2kReferenceGrid, J2kCodingStyle, u8), J2kError> {
        let image = backend_image(input, DecodeSettings::strict(), None)?;
        let parsed = crate::parse::image_info_from_parsed(&image, None)?;
        let grid = J2kReferenceGrid::of_native(&image, parsed.info.dimensions);
        let style = crate::parse::coding_style(image.coding_style())?;
        let control = j2k_native::DecodeOperationControl::default()
            .beside_retained_bytes(parsed.allocated_bytes()?)
            .map_err(J2kError::from_native_decode_error)?;
        let max_reduction = image
            .max_reduction_levels_with_operation_control(&control)
            .map_err(J2kError::from_native_decode_error)?;
        Ok((parsed.into_support_info(), grid, style, max_reduction))
    }

    /// Inspect full JPEG 2000 / HTJ2K support metadata without decoding pixels.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the input cannot be parsed as a JP2/JPH file
    /// or raw JPEG 2000 / HTJ2K codestream.
    pub fn inspect_support(input: &'a [u8]) -> Result<J2kSupportInfo, J2kError> {
        parse_image_info(input).map(crate::parse::ParsedImageInfo::into_support_info)
    }

    /// [`Self::inspect_support`] with the JP2/JPH metadata recoveries
    /// `settings` allows a decode: the metadata a decoder made by
    /// [`Self::new_with_settings`] with the same settings decodes with.
    /// Raw codestream inspection is strict under every setting.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the input cannot be parsed as a JP2/JPH file
    /// or raw JPEG 2000 / HTJ2K codestream within the settings' recoveries.
    pub fn inspect_support_with_settings(
        input: &'a [u8],
        settings: DecodeSettings,
    ) -> Result<J2kSupportInfo, J2kError> {
        crate::parse::parse_image_info_with_settings(input, settings)
            .map(crate::parse::ParsedImageInfo::into_support_info)
    }

    /// Inspect where the image and its tiles lie on the JPEG 2000 reference
    /// grid from the codestream's main header, without building a decoder:
    /// what [`Self::reference_grid`] reports for the same input.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the input is not a raw codestream or JP2/JPH
    /// file, or its main header is malformed.
    pub fn inspect_reference_grid(input: &'a [u8]) -> Result<J2kReferenceGrid, J2kError> {
        match crate::parse::parse_reference_grid(input) {
            Ok(grid) => Ok(grid),
            // The decoder reads such headers with the native parser; so does
            // this, for the same grid.
            Err(error) if should_retry_with_backend(&error) => {
                let image = backend_image(input, DecodeSettings::default(), None)?;
                let info = inspect_info_from_image(&image);
                Ok(J2kReferenceGrid::of_native(&image, info.dimensions))
            }
            Err(error) => Err(error),
        }
    }

    /// Inspect the progression order, quality layers, decomposition levels
    /// and code-block size that the codestream's main-header COD marker
    /// declares, without building a decoder. Tile-part markers can override
    /// them; see [`J2kCodingStyle`].
    ///
    /// # Errors
    /// Returns [`J2kError`] when the input is not a raw codestream or JP2/JPH
    /// file, or its main header is malformed.
    pub fn inspect_coding_style(input: &'a [u8]) -> Result<J2kCodingStyle, J2kError> {
        crate::parse::parse_coding_style(input)
    }

    /// Create a decoder from compressed bytes.
    ///
    /// # Errors
    /// Returns [`J2kError`] for unsupported or malformed input.
    pub fn new(input: &'a [u8]) -> Result<Self, J2kError> {
        Self::new_with_settings(input, DecodeSettings::default())
    }

    /// Create a decoder with a per-image validation policy.
    ///
    /// The policy is retained by this decoder and reused by full-resolution,
    /// region, and scaled decode jobs. It does not mutate [`crate::J2kContext`]
    /// or leak into another decoder.
    ///
    /// # Errors
    /// Returns [`J2kError`] for unsupported or malformed input.
    pub fn new_with_settings(input: &'a [u8], settings: DecodeSettings) -> Result<Self, J2kError> {
        Self::open(input, settings, None)
    }

    /// Create a decoder with a per-image validation policy, parsing it under
    /// one operation's controls as [`J2kView::parse_with_control`] does.
    ///
    /// The control applies to this construction only; pass it again to each
    /// later `*_with_control` operation.
    ///
    /// # Errors
    /// Returns [`J2kError`] for unsupported or malformed input, or a
    /// resource-limit or cancellation error.
    pub fn new_with_control(
        input: &'a [u8],
        settings: DecodeSettings,
        control: &J2kDecodeControl,
    ) -> Result<Self, J2kError> {
        Self::open(input, settings, Some(control))
    }

    /// Create a decoder from a previously parsed [`J2kView`].
    ///
    /// # Errors
    /// Returns [`J2kError`] if the parsed view cannot be promoted to a decoder.
    pub fn from_view(view: J2kView<'a>) -> Result<Self, J2kError> {
        let output = crate::BatchGroupInfo::classify_native_output(
            &view.support_info,
            view.support_info.info.dimensions,
            crate::BatchDecodeOptions {
                settings: view.settings,
                ..crate::BatchDecodeOptions::default()
            },
        );
        Ok(Self::from_parts(
            view.bytes,
            view.settings,
            view.image,
            view.support_info.info,
            output,
            view.reference_grid,
        ))
    }

    fn open(
        input: &'a [u8],
        settings: DecodeSettings,
        control: Option<&J2kDecodeControl>,
    ) -> Result<Self, J2kError> {
        let image = open_image(input, settings, control)?;
        let (info, output) = crate::parse::decoder_info(&image, settings)?;
        if let Some(control) = control {
            control.check_cancelled()?;
        }
        let grid = J2kReferenceGrid::of_native(&image, info.dimensions);
        Ok(Self::from_parts(input, settings, image, info, output, grid))
    }

    fn from_parts(
        bytes: &'a [u8],
        settings: DecodeSettings,
        image: Image<'a>,
        info: Info,
        native_output: Result<crate::BatchGroupInfo, crate::BatchItemError>,
        reference_grid: J2kReferenceGrid,
    ) -> Self {
        Self {
            bytes,
            native_output,
            info,
            reference_grid,
            image: Some(image),
            image_reduction_levels: 0,
            source_max_reduction_levels: None,
            preparation_cache_limit_bytes: j2k_native::DEFAULT_MAX_DECODE_BYTES,
            preparation_cache_stats: j2k_core::CacheStats::default(),
            settings,
            native_context: j2k_native::DecoderContext::default(),
            full_decode_planes_budget: None,
        }
    }

    /// Header-derived image metadata.
    ///
    /// Its dimensions are the image area on the reference grid. When every
    /// component shares one sampling other than `(1, 1)`, decodes of the
    /// whole image produce the smaller grid those components lie on instead
    /// (see [`Self::decode_into`]).
    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Where the image and its tiles lie on the JPEG 2000 reference grid.
    ///
    /// Reduced-resolution decodes cover the reduced samples whose
    /// reference-grid footprints overlap the request; build device plans
    /// with [`crate::DeviceDecodePlan::for_reference_grid`] and this grid.
    #[must_use]
    pub const fn reference_grid(&self) -> J2kReferenceGrid {
        self.reference_grid
    }

    /// Decode the full image into borrowed component planes.
    ///
    /// This exposes the native component-plane path for callers that need
    /// arbitrary component counts, per-component bit depths, or non-RGB
    /// component interpretation. The returned planes borrow this decoder's
    /// reusable native decode context.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the codestream cannot be decoded.
    pub fn decode_components(&mut self) -> Result<J2kDecodedComponents<'_>, J2kError> {
        self.ensure_image()?;
        let (Some(image), native_context) = (self.image.as_ref(), &mut self.native_context) else {
            return Err(J2kError::internal_backend("internal image cache missing"));
        };
        let decoded = image
            .decode_components_with_context(native_context)
            .map_err(J2kError::from_native_decode_error);
        trim_image_cache(
            &mut self.image,
            self.preparation_cache_limit_bytes,
            &mut self.preparation_cache_stats,
        );
        let retained_image_bytes = self
            .image
            .as_ref()
            .map_or(Ok(0), component_handoff_image_bytes);
        J2kDecodedComponents::try_from_native(decoded?, retained_image_bytes?)
    }

    /// Decode a source-coordinate region into borrowed component planes.
    ///
    /// The planes cover the rectangle [`Self::decode_region_into`] writes for
    /// `roi`.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the region is invalid or holds no sample of
    /// a shared component grid, or the codestream cannot be decoded.
    pub fn decode_region_components(
        &mut self,
        roi: Rect,
    ) -> Result<J2kDecodedComponents<'_>, J2kError> {
        let region = self.decoded_region(roi)?;
        self.ensure_image()?;
        let (Some(image), native_context) = (self.image.as_ref(), &mut self.native_context) else {
            return Err(J2kError::internal_backend("internal image cache missing"));
        };
        let decoded = image
            .decode_region_components_with_context(
                (region.x, region.y, region.w, region.h),
                native_context,
            )
            .map_err(J2kError::from_native_decode_error);
        trim_image_cache(
            &mut self.image,
            self.preparation_cache_limit_bytes,
            &mut self.preparation_cache_stats,
        );
        let retained_image_bytes = self
            .image
            .as_ref()
            .map_or(Ok(0), component_handoff_image_bytes);
        J2kDecodedComponents::try_from_native(decoded?, retained_image_bytes?)
    }

    /// Decode the full image into owned native-bit-depth component planes.
    ///
    /// This preserves per-component bit depth, signedness, sampling, and byte
    /// width for callers that cannot use a single interleaved packed bitmap.
    /// A decode whose `f32` component planes would pass the native decode
    /// budget runs as a region decode of the whole image, which packs rows
    /// into the returned planes as they are finished.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the codestream cannot be decoded.
    pub fn decode_native_components(&mut self) -> Result<J2kDecodedNativeComponents, J2kError> {
        self.ensure_image()?;
        let planes_budget = self.full_decode_planes_budget();
        let (Some(image), native_context) = (self.image.as_ref(), &mut self.native_context) else {
            return Err(J2kError::internal_backend("internal image cache missing"));
        };
        let planes_budget = match planes_budget {
            PlanesBudget::Default => j2k_native::DEFAULT_MAX_DECODE_BYTES,
            PlanesBudget::Fixed(bytes) => bytes,
        };
        let route = native_components_route(image, planes_budget);
        let decoded =
            decode_native_components_with_native_context(image, native_context, None, route);
        if route == NativeRoute::Rows {
            self.native_context = self.fresh_native_context();
        }
        self.trim_preparation_cache();
        let retained_image_bytes = self.preparation_cache_retained_bytes();
        J2kDecodedNativeComponents::try_from_native(decoded?, retained_image_bytes?)
    }

    /// Extract selected codestream wavelet bands on the CPU, without inverse
    /// DWT, inverse color transformation, ICC conversion, or pixel packing.
    ///
    /// Reversible 5/3 bands use exact I64 storage; irreversible 9/7 bands are
    /// dequantized F32. Tile boundaries and component metadata are preserved.
    /// See [`crate::WaveletSelection`] for selection and memory semantics.
    pub fn decode_wavelets(
        &mut self,
        selection: &crate::WaveletSelection,
    ) -> Result<crate::WaveletImage, J2kError> {
        self.ensure_image()?;
        let (Some(image), context) = (self.image.as_ref(), &mut self.native_context) else {
            return Err(J2kError::internal_backend("internal image cache missing"));
        };
        let result = image
            .decode_wavelets_with_context(context, selection)
            .map_err(J2kError::from_native_decode_error);
        self.trim_preparation_cache();
        result
    }

    /// Decode a source-coordinate region into owned native-bit-depth component
    /// planes.
    ///
    /// Like 16-bit region decodes, it packs rows into the returned planes as
    /// they are finished, without region-sized `f32` planes, for RGB images
    /// without palette, channel definition, sYCC, `CIELab` or image and tile
    /// offsets whose components share one precision, and for other such
    /// images of up to four components when the planes would pass the
    /// native decode budget. The planes cover the rectangle
    /// [`Self::decode_region_into`] writes for `roi`.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the region is invalid or holds no sample of
    /// a shared component grid, or the codestream cannot be decoded.
    pub fn decode_native_region_components(
        &mut self,
        roi: Rect,
    ) -> Result<J2kDecodedNativeComponents, J2kError> {
        let region = self.decoded_region(roi)?;
        self.ensure_image()?;
        let (Some(image), native_context) = (self.image.as_ref(), &mut self.native_context) else {
            return Err(J2kError::internal_backend("internal image cache missing"));
        };
        let route = native_region_components_route(image, region);
        let decoded = decode_native_components_with_native_context(
            image,
            native_context,
            Some(region),
            route,
        );
        if route == NativeRoute::Rows {
            self.native_context = self.fresh_native_context();
        }
        self.trim_preparation_cache();
        let retained_image_bytes = self.preparation_cache_retained_bytes();
        J2kDecodedNativeComponents::try_from_native(decoded?, retained_image_bytes?)
    }

    /// Return the CPU decode parallelism policy for this decoder.
    pub fn cpu_decode_parallelism(&self) -> CpuDecodeParallelism {
        CpuDecodeParallelism::from_native(self.native_context.cpu_decode_parallelism())
    }

    /// Set the CPU decode parallelism policy for this decoder.
    pub fn set_cpu_decode_parallelism(&mut self, parallelism: CpuDecodeParallelism) {
        self.native_context
            .set_cpu_decode_parallelism(parallelism.to_native());
    }

    /// Decode the full image into `out` using `stride` bytes per output row.
    ///
    /// The decode writes the image area, `info().dimensions`, except when
    /// every component shares one sampling other than `(1, 1)`: it then
    /// writes the grid those components lie on (ITU-T T.800 B.2), of
    /// `ceil(Xsiz / XRsiz) - ceil(XOsiz / XRsiz)` columns and
    /// `ceil(Ysiz / YRsiz) - ceil(YOsiz / YRsiz)` rows, and leaves the rest of
    /// `out` as it was. The returned outcome's `decoded` rectangle reports
    /// what it wrote.
    ///
    /// A decode whose component planes would pass the native decode budget
    /// runs as a region decode of the whole image, which writes rows as they
    /// are finished instead of holding the planes: at 8 bits, and at 16 bits
    /// for images whose components share one precision of at most 24 bits.
    /// A 16-bit output holds each sample's value clamped to the 16-bit range
    /// (two's complement when signed); unsigned samples of at most 8 bits are
    /// widened across it.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the format is unsupported, the output buffer
    /// is too small, or the codestream fails during decode. A decode that
    /// runs as a region decode and fails partway may already have written
    /// some rows of `out`.
    pub fn decode_into(
        &mut self,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
    ) -> Result<J2kDecodeOutcome, J2kError> {
        self.decode_into_cached(out, stride, fmt)
    }

    /// Decode the full image with caller-owned scratch.
    ///
    /// Decodes exactly as [`Self::decode_into`], which writes directly into
    /// the caller's output buffer. The pool is accepted to satisfy the shared
    /// codec trait; no decode path currently draws on it. Native decode
    /// allocations are reused through this decoder's own context instead.
    ///
    /// # Errors
    /// Same as [`Self::decode_into`].
    pub fn decode_into_with_scratch(
        &mut self,
        _pool: &mut J2kScratchPool,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
    ) -> Result<J2kDecodeOutcome, J2kError> {
        self.decode_into_cached(out, stride, fmt)
    }

    /// Whether a batch claim that may decode in parallel (see
    /// `scheduler::claim_parallelism`) decodes this image into `fmt` on its
    /// worker's thread instead: a 16-bit HTJ2K image whose rows stream on one
    /// thread. On a pool such an image takes the planes, which allocate
    /// whole-image planes and pack the 16-bit samples from them in a second
    /// pass, or, on x86-64, streams on the pool's threads (see
    /// `decode::route`). Either cost such images more than the pool's
    /// threads gained: on an Apple M5 Max, a batch of 58 512 x 512 CT slices
    /// with the codec's own worker count took 2.25 ms with its late images
    /// on the planes and 2.08 ms with them on their workers' threads, on an
    /// AMD Zen 3 with 16 threads 7.30 ms and 6.75 ms. Classic images keep the
    /// pool, whose threads gain them more: the same slices coded classic
    /// took 41 ms on the M5 Max with their late images on the planes and
    /// 48 ms on their workers' threads.
    pub(crate) fn late_claim_decodes_alone(&mut self, fmt: PixelFormat) -> Result<bool, J2kError> {
        if !matches!(
            fmt,
            PixelFormat::Gray16 | PixelFormat::Rgb16 | PixelFormat::Rgba16
        ) {
            return Ok(false);
        }
        self.ensure_image()?;
        let image = self
            .image
            .as_ref()
            .ok_or_else(|| J2kError::internal_backend("internal image cache missing"))?;
        if !image.uses_high_throughput_block_coding() {
            return Ok(false);
        }
        let request = RouteRequest {
            fmt,
            budget: self.full_decode_planes_budget(),
            parallelism: j2k_native::CpuDecodeParallelism::Serial,
            components: self.info.components,
            coded_bytes: self.bytes.len(),
            scale: Downscale::None,
        };
        Ok(full_image_route(image, request).streams())
    }

    /// Decode like [`Self::decode_into`], borrowing the decoded-component,
    /// Tier-1, and IDWT allocations of a retained worker workspace.
    pub(crate) fn decode_into_with_workspace(
        &mut self,
        workspace: &mut j2k_native::DecoderWorkspace,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
    ) -> Result<J2kDecodeOutcome, J2kError> {
        let parallelism = self.native_context.cpu_decode_parallelism();
        self.native_context =
            j2k_native::DecoderContext::from_workspace(core::mem::take(workspace));
        self.native_context.set_cpu_decode_parallelism(parallelism);
        let result = self.decode_into_cached(out, stride, fmt);
        // Parsed graphs borrow this image; into_workspace releases them even
        // after a failed decode and retains only lifetime-free allocations.
        *workspace = core::mem::take(&mut self.native_context).into_workspace();
        result
    }

    fn decode_into_cached(
        &mut self,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
    ) -> Result<J2kDecodeOutcome, J2kError> {
        self.decode_into_cached_beside(out, stride, fmt, 0, &J2kDecodeControl::default())
    }

    /// Decode the full image on its planned route into `out`, under
    /// `control`, beside `retained_capacity` codec-owned output bytes.
    pub(super) fn decode_into_cached_beside(
        &mut self,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
        retained_capacity: usize,
        control: &J2kDecodeControl,
    ) -> Result<J2kDecodeOutcome, J2kError> {
        control.check_cancelled()?;
        let dimensions = self.full_image_dimensions()?;
        validate_buffer(dimensions, out.len(), stride, fmt)?;
        let budget = self.full_decode_planes_budget();
        let (Some(image), native_context) = (self.image.as_mut(), &mut self.native_context) else {
            return Err(J2kError::internal_backend("internal image cache missing"));
        };
        let request = RouteRequest {
            fmt,
            budget,
            parallelism: native_context.cpu_decode_parallelism(),
            components: self.info.components,
            coded_bytes: self.bytes.len(),
            scale: Downscale::None,
        };
        let native_control = control
            .to_native()
            .beside_retained_bytes(retained_capacity)
            .map_err(|error| control.native_error(error))?;
        let mut operation = image.tile_operation();
        let route = crate::decode::full_image_execution_route(
            &mut operation,
            request,
            native_context
                .retained_allocation_bytes()
                .map_err(J2kError::from_native_decode_error)?,
            &native_control,
        );
        let decoded = native_context
            .with_operation_control(native_control, |context| {
                decode_full_image_on_route(&operation, context, out, stride, request, &route)
            })
            .map_err(|error| control.normalize_error(error));
        drop(operation);
        let warnings = decode_warnings_for_image(image);
        if route.streams() {
            // As after a region decode, release the decode buffers rather
            // than hold them while the decoder is idle.
            self.native_context = self.fresh_native_context();
        }
        self.trim_preparation_cache();
        decoded?;
        Ok(j2k_core::DecodeOutcome::new(
            Rect::full(dimensions),
            warnings,
        ))
    }

    /// Decode a source-coordinate region into `out`.
    ///
    /// `roi` is expressed in full-resolution source pixels. The decode writes
    /// `roi`, except when every component shares one sampling other than
    /// `(1, 1)`: it then writes the component samples `roi` holds on the grid
    /// those components lie on (ITU-T T.800 B.2), as [`Self::decode_into`]
    /// writes that grid for the whole image. Across, they are the samples
    /// from `ceil((XOsiz + x) / XRsiz)` up to `ceil((XOsiz + x + w) / XRsiz)`,
    /// counted from `ceil(XOsiz / XRsiz)`, and likewise down with `YOsiz` and
    /// `YRsiz`: the area `opj_decompress -d` decodes. The returned outcome's
    /// `decoded` rectangle reports what it wrote, in the coordinates of that
    /// grid, and the output buffer must hold that many rows of
    /// `decoded.w * fmt.bytes_per_pixel()` bytes with the provided row stride
    /// ([`J2kReferenceGrid::reduced_region`] at zero levels gives it before
    /// decoding).
    ///
    /// Reduced-resolution and region decoding validate the packets and
    /// structural dependencies needed for the requested output and may leave
    /// other packets unexamined; detected errors in required data remain
    /// fatal, success does not establish whole-codestream validity, and
    /// acceptance is independent of execution route or thread count.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the region is out of bounds, holds no sample
    /// of a shared component grid, the output buffer is too small, the
    /// format is unsupported, or decode fails.
    ///
    /// A decode that fails partway may already have written some rows of
    /// `out`.
    pub fn decode_region_into(
        &mut self,
        _pool: &mut J2kScratchPool,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
        roi: Rect,
    ) -> Result<J2kDecodeOutcome, J2kError> {
        self.decode_region_into_cached(out, stride, fmt, roi)
    }

    fn decode_region_into_cached(
        &mut self,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
        roi: Rect,
    ) -> Result<J2kDecodeOutcome, J2kError> {
        let region = self.decoded_region(roi)?;
        validate_buffer((region.w, region.h), out.len(), stride, fmt)?;
        self.ensure_image()?;
        let (Some(image), native_context) = (self.image.as_ref(), &mut self.native_context) else {
            return Err(J2kError::internal_backend("internal image cache missing"));
        };
        let decoded = decode_image_region_into_with_native_context(
            image,
            native_context,
            out,
            stride,
            fmt,
            region,
        );
        let warnings = decode_warnings_for_image(image);
        // Region planes are zeroed before every region decode, so keeping
        // them would only save their allocation. Release them and the other
        // decode buffers rather than hold them while the decoder is idle.
        self.native_context = self.fresh_native_context();
        self.trim_preparation_cache();
        decoded?;
        Ok(j2k_core::DecodeOutcome::new(region, warnings))
    }

    /// Decode the full image at a reduced resolution.
    ///
    /// `scale` uses the shared [`Downscale`] contract; `Downscale::None`
    /// delegates to full-resolution decode. As with [`Self::decode_into`],
    /// a decode whose component planes would pass the native decode budget
    /// runs as a region decode of the whole reduced image.
    ///
    /// Reduced-resolution and region decoding validate the packets and
    /// structural dependencies needed for the requested output and may leave
    /// other packets unexamined; detected errors in required data remain
    /// fatal, success does not establish whole-codestream validity, and
    /// acceptance is independent of execution route or thread count.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the format or scale request is unsupported,
    /// including a scale deeper than the codestream's resolution ladder, the
    /// output buffer is too small, or decode fails. A decode that runs as a
    /// region decode and fails partway may already have written some rows of
    /// `out`.
    pub fn decode_scaled_into(
        &mut self,
        pool: &mut J2kScratchPool,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
        scale: Downscale,
    ) -> Result<J2kDecodeOutcome, J2kError> {
        if scale == Downscale::None {
            return self.decode_into_with_scratch(pool, out, stride, fmt);
        }
        let levels = u8::try_from(scale.denominator().trailing_zeros())
            .map_err(|_| J2kError::internal_backend("downscale level count overflow"))?;
        let result = (|| {
            self.ensure_image_at_reduction(levels)?;
            self.native_context.release_reusable_allocations();
            let image = self.cached_image()?;
            let warnings = decode_warnings_for_image(image);
            let image_dims = (image.width(), image.height());
            validate_buffer(image_dims, out.len(), stride, fmt)?;
            let mut native_context = self.fresh_native_context();
            let request = RouteRequest {
                fmt,
                budget: self.full_decode_planes_budget(),
                parallelism: native_context.cpu_decode_parallelism(),
                components: self.info.components,
                coded_bytes: self.bytes.len(),
                scale,
            };
            let route = full_image_route(image, request);
            decode_full_image_on_route(image, &mut native_context, out, stride, request, &route)?;
            Ok(j2k_core::DecodeOutcome::new(
                Rect::full(image_dims),
                warnings,
            ))
        })();
        self.trim_preparation_cache();
        result
    }

    /// Decode a source-coordinate region at a reduced resolution.
    ///
    /// `roi` is expressed in full-resolution source pixels. The decoded output
    /// covers the reduced-resolution samples whose reference-grid footprints
    /// overlap `roi`: `roi.scaled_covering(scale)` when the image's
    /// reference-grid origin is a multiple of the scale's denominator. Another
    /// origin shifts the reduced grid against the image's own, as the
    /// standard defines it, and the returned outcome reports the covered
    /// rectangle in reduced-resolution coordinates. When every component
    /// shares one sampling other than `(1, 1)`, the output covers the
    /// reduced samples of those components' grid whose footprints overlap
    /// the component samples `roi` holds (see [`Self::decode_region_into`]
    /// and [`J2kReferenceGrid::reduced_region`]).
    ///
    /// Reduced-resolution and region decoding validate the packets and
    /// structural dependencies needed for the requested output and may leave
    /// other packets unexamined; detected errors in required data remain
    /// fatal, success does not establish whole-codestream validity, and
    /// acceptance is independent of execution route or thread count.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the region is out of bounds, the scale or
    /// pixel format is unsupported (including a scale deeper than the
    /// codestream's resolution ladder), the output buffer is too small, or
    /// decode fails.
    ///
    /// A decode that fails partway may already have written some rows of
    /// `out`.
    pub fn decode_region_scaled_into(
        &mut self,
        pool: &mut J2kScratchPool,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
        roi: Rect,
        scale: Downscale,
    ) -> Result<J2kDecodeOutcome, J2kError> {
        let levels = u8::try_from(scale.denominator().trailing_zeros())
            .map_err(|_| J2kError::internal_backend("downscale level count overflow"))?;
        self.decode_region_scaled_pow2_into(pool, out, stride, fmt, roi, levels)
    }

    fn ensure_image(&mut self) -> Result<(), J2kError> {
        self.ensure_image_at_reduction(0)
    }

    /// The samples a full-resolution decode of the whole image writes: the
    /// image area, or the smaller grid of components that all share one
    /// sampling other than `(1, 1)`, which the native decoder produces.
    pub(super) fn full_image_dimensions(&mut self) -> Result<(u32, u32), J2kError> {
        self.ensure_image()?;
        let image = self.cached_image()?;
        Ok((image.width(), image.height()))
    }

    /// The rectangle a full-resolution decode of image region `roi` writes:
    /// `roi` itself, or, when every component shares one sampling other than
    /// `(1, 1)`, the component samples `roi` holds on their smaller grid
    /// (see [`J2kReferenceGrid::reduced_region`]).
    ///
    /// # Errors
    /// Rejects a region that is empty or leaves the image area, and, as
    /// unsupported, one that holds no sample of the component grid.
    pub(super) fn decoded_region(&self, roi: Rect) -> Result<Rect, J2kError> {
        validate_region(roi, self.info.dimensions)?;
        match self.reference_grid.reduced_region(roi, 0) {
            Some(region) if region.w > 0 && region.h > 0 => Ok(region),
            _ => Err(j2k_core::Unsupported {
                what: "region has no samples at the requested reduction",
            }
            .into()),
        }
    }

    /// Select one cached native image at an exact level. Misses release prior
    /// image and execution owners before parsing, so no external live-byte
    /// snapshot is embedded in an image retained for a later operation.
    pub(super) fn ensure_image_at_reduction(&mut self, levels: u8) -> Result<(), J2kError> {
        self.ensure_image_at_reduction_with_control(levels, &J2kDecodeControl::default())
    }

    pub(super) fn ensure_image_at_reduction_with_control(
        &mut self,
        levels: u8,
        control: &J2kDecodeControl,
    ) -> Result<(), J2kError> {
        control.check_cancelled()?;
        let cap = j2k_native::DEFAULT_MAX_DECODE_BYTES - control.working_baseline();
        let cached_bytes = self
            .image
            .as_ref()
            .and_then(|image| image.retained_allocation_bytes().ok());
        if self.image_reduction_levels == levels && cached_bytes.is_some_and(|bytes| bytes <= cap) {
            if !self
                .native_context
                .retained_allocation_bytes()
                .is_ok_and(|bytes| bytes.saturating_add(cached_bytes.unwrap_or(0)) <= cap)
            {
                self.native_context = self.fresh_native_context();
            }
            self.preparation_cache_stats.hits = self.preparation_cache_stats.hits.saturating_add(1);
            return Ok(());
        }
        self.native_context = self.fresh_native_context();
        self.clear_preparation_image();
        self.preparation_cache_stats.misses = self.preparation_cache_stats.misses.saturating_add(1);
        self.image = Some(crate::backend::image_for_operation(
            self.bytes,
            self.settings,
            levels,
            0,
            Some(control),
        )?);
        self.image_reduction_levels = levels;
        if levels == 0 && self.info.tile_layout.is_none() {
            self.info = inspect_info_from_image(self.cached_image()?);
        }
        Ok(())
    }

    pub(super) fn cached_image(&self) -> Result<&Image<'a>, J2kError> {
        self.image
            .as_ref()
            .ok_or_else(|| J2kError::internal_backend("internal image cache missing"))
    }

    pub(super) fn source_max_reduction_levels(&mut self) -> Result<u8, J2kError> {
        self.source_max_reduction_levels_with_control(&J2kDecodeControl::default())
    }

    pub(super) fn source_max_reduction_levels_with_control(
        &mut self,
        control: &J2kDecodeControl,
    ) -> Result<u8, J2kError> {
        control.check_cancelled()?;
        if let Some(levels) = self.source_max_reduction_levels {
            return Ok(levels);
        }
        // Tile-header planning must not overlap a prior decode's retained
        // component or transform scratch outside its controlled baseline.
        self.native_context = self.fresh_native_context();
        self.ensure_image_at_reduction_with_control(0, control)?;
        let levels = self
            .cached_image()?
            .max_reduction_levels_with_operation_control(&control.to_native())
            .map_err(|error| control.native_error(error))?;
        self.source_max_reduction_levels = Some(levels);
        Ok(levels)
    }

    /// Limit parsed image and packet-directory bytes retained between operations.
    ///
    /// Zero disables this cache. The limit excludes borrowed compressed input,
    /// caller output, and execution scratch; it is not a process-memory limit.
    /// It does not prevent an operation from temporarily parsing larger metadata.
    pub fn set_preparation_cache_limit_bytes(&mut self, bytes: usize) {
        self.preparation_cache_limit_bytes = bytes;
        self.trim_preparation_cache();
    }

    /// Configured parsed-image retention limit.
    #[must_use]
    pub const fn preparation_cache_limit_bytes(&self) -> usize {
        self.preparation_cache_limit_bytes
    }

    /// Actual allocator capacities retained by the parsed-image cache.
    pub fn preparation_cache_retained_bytes(&self) -> Result<usize, J2kError> {
        self.image.as_ref().map_or(Ok(0), |image| {
            image
                .retained_allocation_bytes()
                .map_err(J2kError::from_native_decode_error)
        })
    }

    /// Parsed-image cache lookups and evictions since this decoder was created.
    #[must_use]
    pub fn preparation_cache_stats(&self) -> j2k_core::CacheStats {
        j2k_core::CacheStats {
            occupied_slots: u64::from(self.image.is_some()),
            ..self.preparation_cache_stats
        }
    }

    fn clear_preparation_image(&mut self) {
        if self.image.take().is_some() {
            self.preparation_cache_stats.evictions =
                self.preparation_cache_stats.evictions.saturating_add(1);
        }
    }

    pub(super) fn trim_preparation_cache(&mut self) {
        trim_image_cache(
            &mut self.image,
            self.preparation_cache_limit_bytes,
            &mut self.preparation_cache_stats,
        );
    }

    /// What a full-image decode's component planes may charge: the native
    /// decode budget, past which the planes decode is refused, with
    /// streaming wherever it was measured faster, or on one thread nearly as
    /// fast in far less memory, unless a test set a fixed budget.
    fn full_decode_planes_budget(&self) -> PlanesBudget {
        self.full_decode_planes_budget
            .map_or(PlanesBudget::Default, PlanesBudget::Fixed)
    }

    /// Test hook: hold full-image decodes' component planes to `bytes` and
    /// drop the preference for streaming, so that a decode takes the
    /// streamed region route exactly when its planes would pass `bytes`: 0
    /// streams every decode that can stream, `usize::MAX` keeps every decode
    /// the planes can finish on the planes. The native decode
    /// budget itself is unchanged.
    #[doc(hidden)]
    pub fn set_full_decode_planes_budget(&mut self, bytes: usize) {
        self.full_decode_planes_budget = Some(bytes);
    }

    fn fresh_native_context(&self) -> j2k_native::DecoderContext<'a> {
        let mut native_context = j2k_native::DecoderContext::default();
        native_context.set_cpu_decode_parallelism(self.native_context.cpu_decode_parallelism());
        native_context
    }
}

fn trim_image_cache(image: &mut Option<Image<'_>>, limit: usize, stats: &mut j2k_core::CacheStats) {
    if image.as_ref().is_some_and(|image| {
        image
            .retained_allocation_bytes()
            .map_or(true, |bytes| bytes > limit)
    }) {
        *image = None;
        stats.evictions = stats.evictions.saturating_add(1);
    }
}

fn component_handoff_image_bytes(image: &Image<'_>) -> Result<usize, J2kError> {
    image
        .retained_allocation_bytes()
        .map_err(J2kError::from_native_decode_error)
}

fn should_retry_with_backend(error: &J2kError) -> bool {
    matches!(
        error,
        J2kError::InvalidMarker {
            marker: 0x50
                | 0x53
                | 0x55
                | 0x57
                | 0x58
                | 0x59
                | 0x5C
                | 0x5D
                | 0x5E
                | 0x5F
                | 0x60
                | 0x61
                | 0x63
                | 0x64
                | 0x91
                | 0x92,
            ..
        }
    )
}

#[cfg(test)]
mod tests;
