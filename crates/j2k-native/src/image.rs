// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use crate::error::{err, ValidationError};
use crate::j2c::mct::DeferredMct;
use crate::j2c::{self, ComponentData, Header};
use crate::jp2::colr::EnumeratedColorspace;
use crate::jp2::{self, DecodedImage, ImageBoxes};
use crate::CpuDecodeParallelism;
use crate::{
    checked_decode_byte_len3, convert_color_space, interleave_and_convert_after_mct,
    interleave_and_convert_region, resolve_palette_indices, try_resize_decode_elements,
    validate_and_reorder_channels, validate_interleaved_output_buffer, validate_roi, Bitmap,
    ColorSpace, DecodedComponents, DecodedNativeComponents, DecoderContext, DecodingError,
    FormatError, HtCodeBlockDecoder, ResolvedColor, Result, CODESTREAM_MAGIC, JP2_MAGIC,
};

mod allocation;
mod compare;
#[cfg(test)]
mod contract_tests;
mod direct_api;
mod native;
mod output_api;
pub use self::output_api::RegionRowsBlocker;
#[cfg(feature = "std")]
pub(crate) mod packet_directory;
use self::allocation::retained_metadata_bytes;
pub(crate) use self::allocation::{retained_container_metadata_bytes, DecodeOwnerBudget};
pub(crate) use self::native::{
    direct_rgb_pack_scratch_elements, pack_direct_gray_native, pack_direct_gray_window_row,
    pack_direct_rgb_native, NativeRgbFormat,
};
use self::native::{try_clone_color_space, NativeOutputBudget};

/// Planes and any work left for the interleaved 8-bit pack.
struct DecodedForU8<'ctx, 'boxes> {
    image: DecodedImage<'ctx, 'boxes>,
    retained_bytes: usize,
    mct: Option<DeferredMct>,
    gray: Option<(j2c::idwt::LastLevel, j2c::mct::SampleShift)>,
    first_ll: &'ctx [f32],
    scratch: [&'ctx mut [f32]; 2],
}

impl DecodedForU8<'_, '_> {
    fn pack(&mut self, output: &mut [u8], parallel: bool) -> Result<()> {
        let Self {
            image,
            mct,
            gray,
            first_ll,
            scratch,
            ..
        } = self;
        let [coarse, bands] = scratch;
        let scratch = [&mut **coarse, &mut **bands];
        validate_interleaved_output_buffer(image, output)?;
        if let Some((level, shift)) = gray.take() {
            let plane = image.decoded_components[0].container.truncated();
            return native::pack_last_level_gray_native(
                level,
                shift,
                plane,
                first_ll,
                scratch,
                &mut output[..plane.len()],
                8,
                false,
                parallel,
            );
        }
        interleave_and_convert_after_mct(image, output, mct.take(), first_ll, scratch, parallel)
    }
}

/// Post-decode owners carried into output conversion. Borrowed plane handoff
/// adds the current packet cache itself so that it can evict that optional owner.
struct DecodeOutputBytes {
    total: usize,
    without_packet_cache: usize,
}

/// The sampling every one of `components` shares, or `(1, 1)` when they
/// differ or there are none: the sampling of the grid decodes write. Decodes
/// of components that share one sampling write the grid those components
/// lie on (ITU-T T.800 B.2); other components are upsampled onto the image
/// area.
pub(crate) fn shared_sampling(mut components: impl Iterator<Item = (u8, u8)>) -> (u8, u8) {
    let Some(first) = components.next() else {
        return (1, 1);
    };
    if components.all(|sampling| sampling == first) {
        first
    } else {
        (1, 1)
    }
}

/// The error for input that starts with neither signature. A partial
/// codestream shorter than a signature it begins is cut off, not foreign.
pub(crate) fn unrecognized_signature(data: &[u8], settings: &DecodeSettings) -> crate::DecodeError {
    let prefix_of = |magic: &[u8]| data.len() < magic.len() && magic.starts_with(data);
    if settings.partial_codestream && (prefix_of(JP2_MAGIC) || prefix_of(CODESTREAM_MAGIC)) {
        return FormatError::TooShort {
            need: if prefix_of(JP2_MAGIC) {
                JP2_MAGIC.len()
            } else {
                CODESTREAM_MAGIC.len()
            },
            have: data.len(),
        }
        .into();
    }
    FormatError::InvalidSignature.into()
}

/// Settings to apply during decoding.
#[derive(Debug, Copy, Clone)]
pub struct DecodeSettings {
    /// Whether palette indices should be resolved.
    ///
    /// JPEG2000 images can be stored in two different ways. First, by storing
    /// RGB values (depending on the color space) for each pixel. Secondly, by
    /// only storing a single index for each channel, and then resolving the
    /// actual color using the index.
    ///
    /// If you disable this option, in case you have an image with palette
    /// indices, they will not be resolved, but instead a grayscale image
    /// will be returned, with each pixel value corresponding to the palette
    /// index of the location.
    pub resolve_palette_indices: bool,
    /// Whether strict mode should be enabled when decoding.
    ///
    /// The default is strict. Lenient mode is limited to the recoveries listed
    /// on [`DecodeSettings::lenient`]; it never relaxes codestream, bounds,
    /// overflow, allocation, or resource-limit validation.
    pub strict: bool,
    /// A hint for the target resolution that the image should be decoded at.
    pub target_resolution: Option<(u32, u32)>,
    /// Whether the input may be the beginning of a codestream that was cut
    /// off, as when a progressive viewer has fetched only part of a file.
    ///
    /// The main header must be complete. A tile part the input ends inside is
    /// read up to the last byte present, and its packets after the last
    /// complete one are treated as missing; a parse failure inside that tile
    /// part marks where the usable data ends instead of failing the decode.
    /// Every other tile part is validated as strictly as without this
    /// setting. A decode that needs a missing packet fails with
    /// [`crate::DecodingError::IncompleteCodestream`];
    /// [`crate::Image::codestream_completeness`] reports which reductions can
    /// be decoded. Input that is complete decodes as it would without this
    /// setting.
    pub partial_codestream: bool,
}

impl DecodeSettings {
    /// Compatibility settings for explicitly recoverable JP2/JPH metadata.
    ///
    /// Lenient mode may:
    ///
    /// - ignore a malformed trailing top-level box after the required image
    ///   header and codestream boxes were parsed;
    /// - ignore a malformed trailing child box after the required `ihdr` and
    ///   `colr` boxes were parsed;
    /// - ignore a malformed optional `cdef` or `pclr` box, preserving any
    ///   earlier complete value; and
    /// - infer an undeclared alpha channel when an otherwise consistent JP2
    ///   color declaration has exactly one extra codestream component.
    ///
    /// Raw codestream validation and entropy decoding remain strict. Bounds,
    /// integer-overflow, allocation, and resource-limit checks are identical
    /// in both modes.
    #[must_use]
    pub const fn lenient() -> Self {
        Self {
            resolve_palette_indices: true,
            strict: false,
            target_resolution: None,
            partial_codestream: false,
        }
    }

    /// Strict decode settings: malformed metadata is an error.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            resolve_palette_indices: true,
            strict: true,
            target_resolution: None,
            partial_codestream: false,
        }
    }

    /// These settings, accepting a codestream that may be cut off: see
    /// [`DecodeSettings::partial_codestream`].
    #[must_use]
    pub const fn with_partial_codestream(mut self, partial: bool) -> Self {
        self.partial_codestream = partial;
        self
    }

    /// Whether the settings permit lenient tolerance of malformed optional
    /// metadata.
    #[must_use]
    pub const fn lenient_tolerance_enabled(&self) -> bool {
        !self.strict
    }
}

impl Default for DecodeSettings {
    fn default() -> Self {
        Self::strict()
    }
}

/// A JPEG2000 image or codestream.
pub struct Image<'a> {
    /// Complete encoded input retained by the caller. Referenced execution
    /// plans express compressed payload ranges relative to this owner.
    pub(crate) encoded_input: &'a [u8],
    /// The tile-part payload used by the legacy JPEG 2000 decoder.
    pub(crate) codestream: &'a [u8],
    /// The header of the J2C codestream.
    pub(crate) header: Header<'a>,
    /// The main header and original file boxes are fixed after parsing.
    /// Charge the resolved colour profile and operation state separately.
    container_bytes: usize,
    /// The JP2 boxes of the image. In the case of a raw codestream, we
    /// will synthesize the necessary boxes.
    pub(crate) boxes: ImageBoxes,
    /// Settings that should be applied during decoding.
    pub(crate) settings: DecodeSettings,
    /// Whether parsing used one of the explicitly documented lenient
    /// container-metadata recoveries.
    pub(crate) used_lenient_metadata_recovery: bool,
    /// Whether the image has an alpha channel.
    pub(crate) has_alpha: bool,
    /// The color space of the image.
    pub(crate) color_space: ColorSpace,
    /// Trailing codestream components that decoded output omits: extra
    /// channels no channel definition describes (see [`ResolvedColor`]).
    pub(crate) ignored_components: usize,
    /// Codec-owned bytes already live when this image was parsed, set by
    /// `new_with_retained_baseline`. Only the planning entry points charge it:
    /// `prepare_region_decoder_with_context` and the `build_*_plan*_with_context`
    /// direct and referenced planners. Pixel decode entry points (`decode*`,
    /// `decode_native*`, `decode_into`) charge only this image's metadata;
    /// callers that need the baseline there pass it explicitly through the
    /// `*_with_retained_capacity` variants.
    retained_baseline_bytes: usize,
    #[cfg(feature = "std")]
    pub(crate) packet_cache: packet_directory::PacketDirectoryCache,
}

/// Scoped region decoder that retains one parsed tile graph across calls.
///
/// This implementation-facing session is used by bounded row decode so each
/// stripe repeats only the ROI decode work, not codestream tile parsing.
#[doc(hidden)]
pub struct PreparedRegionDecoder<'image, 'context, 'a> {
    image: &'image Image<'a>,
    decoder_context: &'context mut DecoderContext<'a>,
    tiles: j2c::ParsedTiles<'a>,
    retained_image_bytes: usize,
    retained_session_bytes: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct ImageSource<'a> {
    encoded_input: &'a [u8],
    codestream: &'a [u8],
}

impl<'a> ImageSource<'a> {
    pub(crate) const fn new(encoded_input: &'a [u8], codestream: &'a [u8]) -> Self {
        Self {
            encoded_input,
            codestream,
        }
    }
}

pub(crate) struct ImageProperties {
    boxes: ImageBoxes,
    settings: DecodeSettings,
    color: ResolvedColor,
}

impl ImageProperties {
    pub(crate) const fn new(
        boxes: ImageBoxes,
        settings: DecodeSettings,
        color: ResolvedColor,
    ) -> Self {
        Self {
            boxes,
            settings,
            color,
        }
    }
}

impl<'a> Image<'a> {
    /// Parse and retain the tile graph for repeated region decode calls.
    ///
    /// # Errors
    ///
    /// Returns an error when tile parsing or aggregate allocation validation fails.
    #[doc(hidden)]
    pub fn prepare_region_decoder_with_context<'image, 'context>(
        &'image self,
        decoder_context: &'context mut DecoderContext<'a>,
    ) -> Result<PreparedRegionDecoder<'image, 'context, 'a>> {
        let retained_image_bytes = allocation::combine_retained_bytes(
            self.retained_baseline_bytes,
            self.retained_header_metadata_bytes()?,
        )?;
        let tiles = self.with_packet_cache_retry(|| {
            j2c::prepare_region_tiles(
                self.codestream,
                &self.header,
                decoder_context
                    .operation_control()
                    .baseline(self.retained_planning_bytes()?)?,
                decoder_context,
            )
        })?;
        let retained_session_bytes = retained_image_bytes
            .checked_add(tiles.metadata_owner_bytes())
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(PreparedRegionDecoder {
            image: self,
            decoder_context,
            tiles,
            retained_image_bytes,
            retained_session_bytes,
        })
    }

    pub(crate) fn from_parsed_parts(
        source: ImageSource<'a>,
        header: Header<'a>,
        properties: ImageProperties,
    ) -> Result<Self> {
        Self::from_parsed_parts_with_retained_baseline(source, header, properties, 0)
    }

    pub(crate) fn from_parsed_parts_with_retained_baseline(
        source: ImageSource<'a>,
        header: Header<'a>,
        properties: ImageProperties,
        retained_baseline_bytes: usize,
    ) -> Result<Self> {
        let ImageProperties {
            boxes,
            settings,
            color:
                ResolvedColor {
                    color_space,
                    has_alpha,
                    used_lenient_metadata_recovery,
                    ignored_components,
                },
        } = properties;
        let container_bytes = retained_container_metadata_bytes(&header, &boxes)?;
        let metadata_bytes = retained_metadata_bytes(container_bytes, &color_space)?;
        allocation::combine_retained_bytes(retained_baseline_bytes, metadata_bytes)?;
        Ok(Self {
            encoded_input: source.encoded_input,
            codestream: source.codestream,
            header,
            container_bytes,
            boxes,
            settings,
            used_lenient_metadata_recovery,
            has_alpha,
            color_space,
            ignored_components,
            retained_baseline_bytes,
            #[cfg(feature = "std")]
            packet_cache: packet_directory::PacketDirectoryCache::default(),
        })
    }

    fn retained_header_metadata_bytes(&self) -> Result<usize> {
        let bytes = retained_metadata_bytes(self.container_bytes, &self.color_space)?;
        match &self.header.planning_tiles {
            Some(tiles) => allocation::combine_retained_bytes(bytes, tile_graph_bytes(tiles)?),
            None => Ok(bytes),
        }
    }

    pub(crate) fn retained_metadata_bytes(&self) -> Result<usize> {
        let bytes = self.retained_header_metadata_bytes()?;
        #[cfg(feature = "std")]
        let bytes = allocation::combine_retained_bytes(bytes, self.packet_cache.retained_bytes())?;
        Ok(bytes)
    }

    pub(crate) fn retained_planning_bytes(&self) -> Result<usize> {
        allocation::combine_retained_bytes(
            self.retained_baseline_bytes,
            self.retained_metadata_bytes()?,
        )
    }

    /// Return the allocator capacities retained by this parsed image.
    ///
    /// # Errors
    ///
    /// Returns an error if nested metadata capacity arithmetic overflows or
    /// exceeds the native decode cap.
    #[doc(hidden)]
    pub fn retained_allocation_bytes(&self) -> Result<usize> {
        self.retained_metadata_bytes()
    }

    /// Report which reductions of a partial codestream decode exactly.
    ///
    /// For an image parsed with [`DecodeSettings::partial_codestream`], this
    /// reads the packet headers of every tile, without decoding coefficients,
    /// and reports the resolution levels whose packets are all present. A
    /// complete codestream reports `Some(0)`.
    ///
    /// # Errors
    ///
    /// Returns an error when a tile part that is present in full is
    /// malformed, a resource limit is reached, or the parse is cancelled.
    pub fn codestream_completeness(&self) -> Result<crate::CodestreamCompleteness> {
        crate::j2c::codestream_completeness(
            self.codestream,
            &self.header,
            self.retained_planning_bytes()?,
        )
    }

    /// Whether parsing used an explicitly documented lenient metadata recovery.
    #[doc(hidden)]
    #[must_use]
    pub const fn used_lenient_metadata_recovery(&self) -> bool {
        self.used_lenient_metadata_recovery
    }

    /// Try to create a new JPEG2000 image from the given data.
    ///
    /// # Errors
    ///
    /// Returns an error when the input signature, container, or codestream is invalid.
    pub fn new(data: &'a [u8], settings: &DecodeSettings) -> Result<Self> {
        if data.starts_with(JP2_MAGIC) {
            jp2::parse(data, *settings, None)
        } else if crate::looks_like_j2k_codestream(data) {
            j2c::parse(data, settings, None)
        } else {
            Err(unrecognized_signature(data, settings))
        }
    }

    /// Parse an image at an exact JPEG 2000 resolution reduction level.
    ///
    /// This low-level adapter exists for the `j2k` facade. A reduction of zero
    /// preserves full resolution; each additional level halves both axes.
    ///
    /// # Errors
    ///
    /// Returns an error when a target-resolution hint is also configured, the
    /// reduction is not representable, the codestream has too few resolution
    /// levels, or the input is invalid.
    #[doc(hidden)]
    pub fn new_with_reduction(
        data: &'a [u8],
        settings: &DecodeSettings,
        reduction_levels: u8,
    ) -> Result<Self> {
        Self::new_with_reduction_and_retained_baseline(data, settings, reduction_levels, 0)
    }

    /// Parse an exact reduction beside already-live codec-owned allocations.
    ///
    /// The retained baseline is enforced during parsing and later native
    /// planning, as in [`Self::new_with_retained_baseline`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::new_with_reduction`], or a resource-limit
    /// error when the parsed image and retained baseline exceed the native cap.
    #[doc(hidden)]
    pub fn new_with_reduction_and_retained_baseline(
        data: &'a [u8],
        settings: &DecodeSettings,
        reduction_levels: u8,
        retained_baseline_bytes: usize,
    ) -> Result<Self> {
        if settings.target_resolution.is_some() {
            return err!(DecodingError::UnsupportedFeature(
                "exact reduction cannot be combined with a target-resolution hint",
            ));
        }
        if data.starts_with(JP2_MAGIC) {
            jp2::parse_with_retained_baseline(
                data,
                *settings,
                retained_baseline_bytes,
                Some(reduction_levels),
            )
        } else if crate::looks_like_j2k_codestream(data) {
            j2c::parse_with_retained_baseline(
                data,
                settings,
                retained_baseline_bytes,
                Some(reduction_levels),
            )
        } else {
            Err(unrecognized_signature(data, settings))
        }
    }

    /// Parse an image while accounting already-live codec-owned allocations.
    ///
    /// This adapter is used when validation parses another image while an
    /// encoded output and earlier parsed metadata remain live. The baseline is
    /// retained for later tile and direct-plan allocation phases on this image.
    ///
    /// # Errors
    ///
    /// Returns an error when the input is invalid or aggregate parser-owned
    /// allocations exceed the native decode cap.
    #[doc(hidden)]
    pub fn new_with_retained_baseline(
        data: &'a [u8],
        settings: &DecodeSettings,
        retained_baseline_bytes: usize,
    ) -> Result<Self> {
        if retained_baseline_bytes == 0 {
            return Self::new(data, settings);
        }
        if data.starts_with(JP2_MAGIC) {
            jp2::parse_with_retained_baseline(data, *settings, retained_baseline_bytes, None)
        } else if crate::looks_like_j2k_codestream(data) {
            j2c::parse_with_retained_baseline(data, settings, retained_baseline_bytes, None)
        } else {
            Err(unrecognized_signature(data, settings))
        }
    }

    /// Whether the image has an alpha channel.
    #[must_use]
    pub fn has_alpha(&self) -> bool {
        self.has_alpha
    }

    /// Whether the single, whole-image alpha channel premultiplies the colour
    /// samples. Inferred alpha without channel definitions is straight.
    ///
    /// # Errors
    /// Rejects channel associations that one packed alpha cannot represent.
    #[doc(hidden)]
    pub fn alpha_is_premultiplied(&self) -> Result<bool> {
        use jp2::cdef::{ChannelAssociation, ChannelType};

        if !self.has_alpha {
            return Ok(false);
        }
        let Some(definitions) = self.boxes.channel_definition.as_ref() else {
            return Ok(false);
        };
        let unsupported = || {
            DecodingError::UnsupportedFeature(
                "packed output requires one whole-image alpha channel",
            )
        };
        let mut alpha = None;
        for definition in &definitions.channel_definitions {
            match (definition.channel_type, definition.association) {
                (ChannelType::Colour, ChannelAssociation::Colour(_)) => {}
                (
                    kind @ (ChannelType::Opacity | ChannelType::PremultipliedOpacity),
                    ChannelAssociation::WholeImage,
                ) if alpha.is_none() => alpha = Some(kind),
                _ => return Err(unsupported().into()),
            }
        }
        alpha
            .map(|kind| kind == ChannelType::PremultipliedOpacity)
            .ok_or_else(|| unsupported().into())
    }

    /// Whether a [`DecoderContext::with_straight_alpha_output`] decode undoes
    /// this image's premultiplied alpha in source code values: the alpha is
    /// premultiplied, every component is unsigned and shares one sampling
    /// grid, and no CIE Lab conversion is selected. sYCC chroma is unassociated
    /// about its mid-range zero before conversion to RGB.
    ///
    /// # Errors
    /// Rejects channel associations that one packed alpha cannot represent.
    #[doc(hidden)]
    pub fn unassociates_alpha_in_source_values(&self) -> Result<bool> {
        if !self.alpha_is_premultiplied()? {
            return Ok(false);
        }
        let Some(first) = self.header.component_infos.first() else {
            return Ok(false);
        };
        let sampling = (
            first.size_info.horizontal_resolution,
            first.size_info.vertical_resolution,
        );
        Ok(!self.selects_cielab_conversion()
            && self.header.component_infos.iter().all(|component| {
                !component.size_info.signed
                    && (
                        component.size_info.horizontal_resolution,
                        component.size_info.vertical_resolution,
                    ) == sampling
            }))
    }

    fn selects_cielab_conversion(&self) -> bool {
        matches!(
            self.boxes
                .primary_color_specification()
                .map(|spec| &spec.color_space),
            Some(jp2::colr::ColorSpace::Enumerated(
                EnumeratedColorspace::CieLab(_)
            ))
        )
    }

    /// Return the source alpha convention accepted by eight-bit sRGB output.
    ///
    /// Premultiplied alpha that [`Self::unassociates_alpha_in_source_values`]
    /// covers is accepted at any precision, with or without sYCC conversion.
    /// Otherwise unassociation happens after quantization, so it is accepted
    /// only for eight-bit mapped samples without native colour conversion.
    ///
    /// # Errors
    /// Rejects unrepresentable packed alpha, premultiplied CIE Lab input, and
    /// premultiplied inputs that would lose colour by quantizing before
    /// unassociation.
    #[doc(hidden)]
    pub fn srgb8_alpha_is_premultiplied(&self) -> Result<bool> {
        let premultiplied = self.alpha_is_premultiplied()?;
        if !premultiplied || self.unassociates_alpha_in_source_values()? {
            return Ok(premultiplied);
        }
        if self.selects_cielab_conversion() {
            return Err(DecodingError::UnsupportedFeature(
                "sRGB normalization of premultiplied CIE Lab input is unsupported",
            )
            .into());
        }
        if matches!(
            self.boxes
                .primary_color_specification()
                .map(|spec| &spec.color_space),
            Some(jp2::colr::ColorSpace::Enumerated(
                EnumeratedColorspace::Sycc
            ))
        ) {
            return Err(DecodingError::UnsupportedFeature(
                "sRGB normalization of premultiplied subsampled sYCC input is unsupported",
            )
            .into());
        }
        let component_needs_scaling = || {
            self.header
                .component_infos
                .iter()
                .any(|component| component.size_info.precision != 8)
        };
        let needs_scaling = if self.settings.resolve_palette_indices {
            self.boxes
                .palette
                .as_ref()
                .zip(self.boxes.component_mapping.as_ref())
                .map_or_else(component_needs_scaling, |(palette, mapping)| {
                    mapping
                        .entries
                        .iter()
                        .any(|entry| match entry.mapping_type {
                            jp2::cmap::ComponentMappingType::Direct => self
                                .header
                                .component_infos
                                .get(usize::from(entry.component_index))
                                .is_some_and(|component| component.size_info.precision != 8),
                            jp2::cmap::ComponentMappingType::Palette { column } => palette
                                .columns
                                .get(usize::from(column))
                                .is_some_and(|column| column.bit_depth != 8),
                            jp2::cmap::ComponentMappingType::Unknown { .. } => false,
                        })
                })
        } else {
            component_needs_scaling()
        };
        if needs_scaling {
            return Err(DecodingError::UnsupportedFeature(
                    "sRGB normalization of premultiplied subsampled samples requires eight-bit mapped colour and alpha"
                ).into());
        }
        Ok(premultiplied)
    }

    /// The color space of the image.
    #[must_use]
    pub fn color_space(&self) -> &ColorSpace {
        &self.color_space
    }

    /// Trailing codestream components that decoded output omits.
    ///
    /// Without a channel definition box, ISO/IEC 15444-1 I.5.3.6 leaves the
    /// components after those of the declared color space unspecified: a
    /// JP2 declaring sRGB over four components has three color channels and
    /// an extra component, not CMYK. Decoded components, planes and bitmaps
    /// hold only the color (and alpha) channels.
    #[must_use]
    pub fn ignored_components(&self) -> usize {
        self.ignored_components
    }

    /// Keep every codestream component in decoded output, as a re-encode of
    /// the whole codestream needs.
    #[doc(hidden)]
    pub fn keep_ignored_components(&mut self) {
        self.ignored_components = 0;
    }

    /// Drop the [`Self::ignored_components`] from the end of `components`.
    pub(crate) fn drop_ignored_components(&self, components: &mut Vec<ComponentData>) {
        let kept = components.len().saturating_sub(self.ignored_components);
        components.truncate(kept);
    }

    /// Return the primary JP2 restricted ICC profile, when present.
    #[doc(hidden)]
    #[must_use]
    pub fn primary_icc_profile(&self) -> Option<&[u8]> {
        match self
            .boxes
            .primary_color_specification()
            .map(|specification| &specification.color_space)
        {
            Some(jp2::colr::ColorSpace::Icc(profile)) => Some(profile),
            _ => None,
        }
    }

    /// The width of the image.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.header.size_data.image_width()
    }

    /// The height of the image.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.header.size_data.image_height()
    }

    /// The image area's size on the full-resolution reference grid
    /// (`Xsiz - XOsiz`, `Ysiz - YOsiz`), whatever sampling the components
    /// share and whatever resolution this image decodes at. [`Self::width`]
    /// and [`Self::height`] are the grid decodes write, which is smaller
    /// when every component shares one sampling other than `(1, 1)`.
    #[doc(hidden)]
    #[must_use]
    pub fn image_area_size(&self) -> (u32, u32) {
        (
            self.header.size_data.reference_image_width(),
            self.header.size_data.reference_image_height(),
        )
    }

    /// The image area's offset on the full-resolution reference grid
    /// (`XOsiz`, `YOsiz`). A reduction by `s` spans
    /// `[ceil(origin / s), ceil(extent / s))` on each axis, so an origin that
    /// is not a multiple of `s` can make the image one sample narrower than
    /// `ceil(size / s)`.
    #[doc(hidden)]
    #[must_use]
    pub fn image_origin(&self) -> (u32, u32) {
        (
            self.header.size_data.image_area_x_offset,
            self.header.size_data.image_area_y_offset,
        )
    }

    /// The sampling (`XRsiz`, `YRsiz`) of the grid decodes write: the one
    /// every component shares, or `(1, 1)` when the components' samplings
    /// differ and decodes upsample them onto the image area. On the
    /// reference grid, a reduction by `s` of this image spans
    /// `[ceil(origin / (r * s)), ceil(extent / (r * s)))` on an axis of
    /// sampling `r` (ITU-T T.800 B.2 and B.5).
    #[doc(hidden)]
    #[must_use]
    pub fn output_sampling(&self) -> (u8, u8) {
        shared_sampling(self.header.component_infos.iter().map(|component| {
            (
                component.size_info.horizontal_resolution,
                component.size_info.vertical_resolution,
            )
        }))
    }

    /// The tile grid's offset on the full-resolution reference grid
    /// (`XTOsiz`, `YTOsiz`) and its nominal tile size (`XTsiz`, `YTsiz`).
    #[doc(hidden)]
    #[must_use]
    pub fn tile_grid(&self) -> ((u32, u32), (u32, u32)) {
        let size = &self.header.size_data;
        (
            (size.tile_x_offset, size.tile_y_offset),
            (size.tile_width, size.tile_height),
        )
    }

    /// Whether the main-header COD selects HT block coding (code-block style
    /// bit 0x40). This reads the main COD only: not CAP, a main-header COC
    /// or a tile-part COD or COC, so it is not whether the codestream is
    /// HTJ2K; [`crate::J2kCodestreamHeaderMetadata::high_throughput`] is.
    #[doc(hidden)]
    #[must_use]
    pub fn uses_high_throughput_block_coding(&self) -> bool {
        self.header
            .global_coding_style
            .component_parameters
            .parameters
            .code_block_style
            .uses_high_throughput_block_coding()
    }

    /// The original bit depth of the image. You usually don't need to do anything
    /// with this parameter, it just exists for informational purposes.
    #[must_use]
    pub fn original_bit_depth(&self) -> u8 {
        // Note that this only works if all components have the same precision.
        self.header.component_infos[0].size_info.precision
    }

    /// Whether decode finishes with additional host-side component mutation or reordering.
    #[doc(hidden)]
    #[must_use]
    pub fn supports_direct_device_plane_reuse(&self) -> bool {
        if self.settings.resolve_palette_indices && self.boxes.palette.is_some() {
            return false;
        }
        if self.boxes.channel_definition.is_some() || self.ignored_components != 0 {
            return false;
        }
        !matches!(
            self.boxes
                .primary_color_specification()
                .map(|spec| &spec.color_space),
            Some(jp2::colr::ColorSpace::Enumerated(
                EnumeratedColorspace::Sycc | EnumeratedColorspace::CieLab(_)
            ))
        )
    }

    /// Number of tiles in the codestream's tile grid.
    #[doc(hidden)]
    #[must_use]
    pub fn tile_count(&self) -> u32 {
        self.header.size_data.num_tiles()
    }

    /// Decode the image and return its decoded result as a `Vec<u8>`, with each
    /// channel interleaved.
    ///
    /// # Errors
    ///
    /// Returns an error when image validation, decoding, or output allocation fails.
    pub fn decode(&self) -> Result<Vec<u8>> {
        let bitmap = self.decode_with_context(&mut DecoderContext::default())?;
        Ok(bitmap.data)
    }

    /// Decode the image and return its decoded result using a caller-provided
    /// decoder context so allocations can be reused across repeated decodes.
    ///
    /// # Errors
    ///
    /// Returns an error when image validation, decoding, or output allocation fails.
    pub fn decode_with_context(&self, decoder_context: &mut DecoderContext<'a>) -> Result<Bitmap> {
        decoder_context.without_kept_buffers_on_capacity(|decoder_context| {
            self.with_packet_cache_retry(|| {
                let retained_image_bytes = self.retained_header_metadata_bytes()?;
                let parallel =
                    self.decode_parallelism(decoder_context, None) == CpuDecodeParallelism::Auto;
                let mut decoded = self.decode_image_for_u8(
                    decoder_context,
                    None,
                    retained_image_bytes,
                    parallel,
                )?;
                let retained_image_bytes = decoded.retained_bytes;
                let decoded_image = &mut decoded.image;
                let component_owner_capacity = decoded_image.decoded_components.capacity();
                let buffer_size = checked_decode_byte_len3(
                    self.width() as usize,
                    self.height() as usize,
                    decoded_image.decoded_components.len(),
                )?;
                let mut budget = NativeOutputBudget::for_decoded_channels(
                    retained_image_bytes,
                    decoded_image.decoded_components,
                    component_owner_capacity,
                )?;
                budget.include_elements::<u8>(buffer_size)?;
                budget.include_color_space_clone(&self.color_space)?;

                let color_space = try_clone_color_space(&self.color_space)?;
                budget.include_color_space_clone_overage(&self.color_space, &color_space)?;
                let mut data = Vec::new();
                try_resize_decode_elements(&mut data, buffer_size, 0_u8)?;
                budget.include_capacity_overage::<u8>(buffer_size, data.capacity())?;
                decoded.pack(&mut data, parallel)?;
                let bitmap = Bitmap {
                    color_space,
                    data,
                    has_alpha: self.has_alpha,
                    width: self.width(),
                    height: self.height(),
                    original_bit_depth: self.original_bit_depth(),
                };
                NativeOutputBudget::validate_bitmap_pack(
                    retained_image_bytes,
                    decoded.image.decoded_components,
                    component_owner_capacity,
                    &bitmap,
                )?;
                Ok(bitmap)
            })
        })
    }

    /// Decode the image into borrowed component planes using a caller-provided
    /// decoder context so allocations can be reused across repeated decodes.
    ///
    /// # Errors
    ///
    /// Returns an error when component precision is unsupported or decoding fails.
    pub fn decode_components_with_context<'ctx>(
        &self,
        decoder_context: &'ctx mut DecoderContext<'a>,
    ) -> Result<DecodedComponents<'ctx>> {
        self.decode_borrowed_component_planes(decoder_context, None, None, false)
    }

    /// Decode the image into owned native-bit-depth component planes.
    ///
    /// Unlike [`Self::decode_native`], this preserves per-component bit depth
    /// and signedness metadata and does not require all components to share a
    /// single packed interleaved representation.
    ///
    /// # Errors
    ///
    /// Returns an error when validation, decoding, or native sample packing fails.
    pub fn decode_native_components(&self) -> Result<DecodedNativeComponents> {
        let mut decoder_context = DecoderContext::default();
        self.decode_native_components_with_context(&mut decoder_context)
    }

    /// Decode owned native component planes while accounting an already-live
    /// external allocation, such as the encoded `Vec` being validated.
    ///
    /// `retained_capacity` must be the allocator capacity of that external
    /// owner, not merely its logical length.
    ///
    /// # Errors
    ///
    /// Returns an error when aggregate retained allocation accounting,
    /// decoding, or native component packing fails.
    #[doc(hidden)]
    pub fn decode_native_components_with_retained_capacity(
        &self,
        retained_capacity: usize,
    ) -> Result<DecodedNativeComponents> {
        let retained_baseline_bytes = allocation::combine_retained_bytes(
            retained_capacity,
            self.retained_header_metadata_bytes()?,
        )?;
        let mut decoder_context = DecoderContext::default();
        self.decode_native_components_with_context_and_retained_baseline(
            &mut decoder_context,
            retained_baseline_bytes,
        )
    }

    /// Decode the image into owned native-bit-depth component planes using a
    /// caller-provided decoder context.
    ///
    /// # Errors
    ///
    /// Returns an error when validation, decoding, or native sample packing fails.
    pub fn decode_native_components_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<DecodedNativeComponents> {
        let retained_baseline_bytes = self.retained_header_metadata_bytes()?;
        self.decode_native_components_with_context_and_retained_baseline(
            decoder_context,
            retained_baseline_bytes,
        )
    }

    fn decode_native_components_with_context_and_retained_baseline(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        retained_baseline_bytes: usize,
    ) -> Result<DecodedNativeComponents> {
        decoder_context.without_kept_buffers_on_capacity(|decoder_context| {
            self.with_packet_cache_retry(|| {
                // The pack follows the decode: an image too small to repay waking
                // the pool packs on this thread, its fused last level included.
                let parallel =
                    self.decode_parallelism(decoder_context, None) == CpuDecodeParallelism::Auto;
                let defer_native = self.permits_line_region_idwt()
                    && !self.has_alpha
                    && (self.header.component_infos.len() == 1
                        || (self.header.component_infos.len() == 3
                            && matches!(self.color_space, ColorSpace::RGB)));
                decoder_context.set_defer_native_last_level(defer_native);
                let decoded =
                    self.run_decode(decoder_context, None, None, true, retained_baseline_bytes);
                decoder_context.set_defer_native_last_level(false);
                let retained_baseline_bytes = decoded?;
                let tile_ctx = &mut decoder_context.tile_decode_context;
                #[cfg(all(test, feature = "parallel"))]
                {
                    tile_ctx.debug_counters.native_pack_on_pool = parallel;
                }
                let final_level = tile_ctx.deferred_native_last_level.take();
                let decoded_image = self.finish_decoded_image(
                    &mut tile_ctx.channel_data,
                    retained_baseline_bytes,
                    tile_ctx.straight_alpha_output,
                )?;
                let DecodedImage {
                    decoded_components,
                    boxes: _,
                } = decoded_image;
                let component_owner_capacity = decoded_components.capacity();
                let final_level =
                    final_level.map(|(level, transform)| native::FusedNativeLastLevel {
                        level,
                        transform,
                        ll: tile_ctx.idwt_output.coefficients.as_slice(),
                        scratch: [
                            tile_ctx.idwt_scratch_buffer.as_mut_slice(),
                            tile_ctx.idwt_band_scratch.as_mut_slice(),
                        ],
                    });
                self.pack_native_component_planes(
                    decoded_components,
                    component_owner_capacity,
                    (self.width(), self.height()),
                    retained_baseline_bytes,
                    parallel,
                    final_level,
                )
            })
        })
    }

    /// Decode borrowed component planes while delegating HTJ2K code-block decode.
    #[doc(hidden)]
    pub fn decode_components_with_ht_decoder<'ctx>(
        &self,
        decoder_context: &'ctx mut DecoderContext<'a>,
        ht_decoder: &mut dyn HtCodeBlockDecoder,
    ) -> Result<DecodedComponents<'ctx>> {
        self.decode_borrowed_component_planes(decoder_context, None, Some(ht_decoder), false)
    }

    /// Decode borrowed component planes for a requested region using a
    /// caller-provided decoder context.
    ///
    /// # Errors
    ///
    /// Returns an error when the region is invalid, precision is unsupported, or decoding fails.
    pub fn decode_region_components_with_context<'ctx>(
        &self,
        roi: (u32, u32, u32, u32),
        decoder_context: &'ctx mut DecoderContext<'a>,
    ) -> Result<DecodedComponents<'ctx>> {
        self.decode_borrowed_component_planes(decoder_context, Some(roi), None, false)
    }

    /// Decode a source-coordinate region into owned native-bit-depth component
    /// planes using a caller-provided decoder context.
    ///
    /// # Errors
    ///
    /// Returns an error when the region is invalid or decoding and packing fail.
    pub fn decode_native_region_components_with_context(
        &self,
        roi: (u32, u32, u32, u32),
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<DecodedNativeComponents> {
        decoder_context.without_kept_buffers_on_capacity(|decoder_context| {
            self.with_packet_cache_retry(|| {
                validate_roi((self.width(), self.height()), roi)?;
                let (_x, _y, width, height) = roi;
                let retained_image_bytes = self.retained_header_metadata_bytes()?;
                let parallel =
                    decoder_context.cpu_decode_parallelism() == CpuDecodeParallelism::Auto;
                let (decoded_image, retained_image_bytes) = self.decode_image(
                    decoder_context,
                    Some(roi),
                    None,
                    true,
                    retained_image_bytes,
                )?;
                let DecodedImage {
                    decoded_components,
                    boxes: _,
                } = decoded_image;
                let component_owner_capacity = decoded_components.capacity();
                self.pack_native_component_planes(
                    decoded_components,
                    component_owner_capacity,
                    (width, height),
                    retained_image_bytes.total,
                    parallel,
                    None,
                )
            })
        })
    }

    /// Decode borrowed component planes for a requested region while
    /// delegating code-block/transform stages through the adapter backend hook.
    #[doc(hidden)]
    pub fn decode_region_components_with_ht_decoder<'ctx>(
        &self,
        decoder_context: &'ctx mut DecoderContext<'a>,
        roi: (u32, u32, u32, u32),
        ht_decoder: &mut dyn HtCodeBlockDecoder,
    ) -> Result<DecodedComponents<'ctx>> {
        self.decode_borrowed_component_planes(decoder_context, Some(roi), Some(ht_decoder), false)
    }

    /// Decode a region of the image and return it as an 8-bit interleaved bitmap.
    ///
    /// # Errors
    ///
    /// Returns an error when the region is invalid or decoding fails.
    pub fn decode_region(&self, roi: (u32, u32, u32, u32)) -> Result<Bitmap> {
        self.decode_region_with_context(roi, &mut DecoderContext::default())
    }

    /// Decode a region of the image and return it as an 8-bit interleaved bitmap
    /// using a caller-provided decoder context.
    ///
    /// # Errors
    ///
    /// Returns an error when the region is invalid, decoding fails, or output sizing overflows.
    pub fn decode_region_with_context(
        &self,
        roi: (u32, u32, u32, u32),
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<Bitmap> {
        self.decode_region_with_context_and_retained_capacity(roi, decoder_context, 0)
    }

    /// Decode a bounded eight-bit region beside already-live external owners.
    /// `retained_capacity` counts their allocator capacities, excluding this
    /// image and the context, which the decoder accounts itself.
    ///
    /// # Errors
    /// Returns a region, aggregate memory, decode or packing error.
    #[doc(hidden)]
    pub fn decode_region_with_context_and_retained_capacity(
        &self,
        roi: (u32, u32, u32, u32),
        decoder_context: &mut DecoderContext<'a>,
        retained_capacity: usize,
    ) -> Result<Bitmap> {
        validate_roi((self.width(), self.height()), roi)?;
        decoder_context.without_kept_buffers_on_capacity(|decoder_context| {
            self.with_packet_cache_retry(|| {
                let retained_image_bytes = allocation::combine_retained_bytes(
                    retained_capacity,
                    self.retained_header_metadata_bytes()?,
                )?;
                let parallel =
                    decoder_context.cpu_decode_parallelism() == CpuDecodeParallelism::Auto;
                let mut decoded = self.decode_image_for_u8(
                    decoder_context,
                    Some(roi),
                    retained_image_bytes,
                    parallel,
                )?;
                let retained_image_bytes = decoded.retained_bytes;
                let decoded_image = &mut decoded.image;
                let component_owner_capacity = decoded_image.decoded_components.capacity();
                let (_x, _y, width, height) = roi;
                let data_len = checked_decode_byte_len3(
                    width as usize,
                    height as usize,
                    decoded_image.decoded_components.len(),
                )?;
                let mut budget = NativeOutputBudget::for_decoded_channels(
                    retained_image_bytes,
                    decoded_image.decoded_components,
                    component_owner_capacity,
                )?;
                budget.include_elements::<u8>(data_len)?;
                budget.include_color_space_clone(&self.color_space)?;

                let color_space = try_clone_color_space(&self.color_space)?;
                budget.include_color_space_clone_overage(&self.color_space, &color_space)?;
                let mut data = Vec::new();
                try_resize_decode_elements(&mut data, data_len, 0_u8)?;
                budget.include_capacity_overage::<u8>(data_len, data.capacity())?;
                if decoded.mct.is_some() {
                    decoded.pack(&mut data, parallel)?;
                } else {
                    interleave_and_convert_region(
                        &mut decoded.image,
                        width as usize,
                        (0, 0, width, height),
                        &mut data,
                    )?;
                }
                let bitmap = Bitmap {
                    color_space,
                    data,
                    has_alpha: self.has_alpha,
                    width,
                    height,
                    original_bit_depth: self.original_bit_depth(),
                };
                NativeOutputBudget::validate_bitmap_pack(
                    retained_image_bytes,
                    decoded.image.decoded_components,
                    component_owner_capacity,
                    &bitmap,
                )?;
                Ok(bitmap)
            })
        })
    }

    /// Decode the image into the given buffer.
    ///
    /// This method does the same as [`Image::decode`], but you can provide
    /// a custom buffer for the output, as well as a decoder context. Doing
    /// so allows the internal decode engine to reuse memory allocations, so
    /// this is especially recommended if you plan on converting multiple
    /// images in the same session.
    ///
    /// The buffer must have the correct size.
    ///
    /// # Errors
    ///
    /// Returns an error when decoding fails or `buf` is too small for the image.
    pub fn decode_into(
        &self,
        buf: &mut [u8],
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<()> {
        decoder_context.without_kept_buffers_on_capacity(|decoder_context| {
            #[cfg(feature = "parallel")]
            if self.enters_pool(decoder_context) {
                // One entry into the pool for the whole decode: its parallel
                // stages then start from a pool thread instead of each waking
                // one from the caller's thread and waiting for it there.
                return rayon::scope(|_| self.decode_into_here(buf, decoder_context));
            }
            self.decode_into_here(buf, decoder_context)
        })
    }

    /// Whether [`Self::decode_into`] and the native-depth full decode move
    /// onto the pool: an `Auto` decode
    /// called from outside a pool of two or more threads whose estimated
    /// serial time is at least 1.25 times the fork cost, unless stage
    /// profiling is on (a pool thread would keep its rows). With one thread
    /// the move only adds a hop between threads, and a decode only just worth
    /// forking spends much of its time in serial parts, which then run on a
    /// pool thread.
    #[cfg(feature = "parallel")]
    pub(crate) fn enters_pool(&self, decoder_context: &DecoderContext<'_>) -> bool {
        #[cfg(test)]
        if !decoder_context.tile_decode_context.enter_pool {
            return false;
        }
        // Explicit parallelism is checked first so that it never starts the pool.
        if decoder_context.cpu_decode_parallelism() != CpuDecodeParallelism::Auto
            || rayon::current_thread_index().is_some()
            || crate::profile::profile_stages_enabled()
        {
            return false;
        }
        let threads = rayon::current_num_threads();
        let (serial_ns, fork_ns) = self.full_decode_cost_ns(threads);
        threads >= 2 && serial_ns.saturating_mul(4) >= fork_ns.saturating_mul(5)
    }

    fn decode_into_here(
        &self,
        buf: &mut [u8],
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<()> {
        self.with_packet_cache_retry(|| {
            let parallel =
                self.decode_parallelism(decoder_context, None) == CpuDecodeParallelism::Auto;
            let retained = self.retained_header_metadata_bytes()?;
            self.decode_image_for_u8(decoder_context, None, retained, parallel)?
                .pack(buf, parallel)
        })
    }

    fn decode_image<'ctx>(
        &self,
        decoder_context: &'ctx mut DecoderContext<'a>,
        output_region: Option<(u32, u32, u32, u32)>,
        ht_decoder: Option<&mut dyn HtCodeBlockDecoder>,
        round_irreversible_output: bool,
        retained_baseline_bytes: usize,
    ) -> Result<(DecodedImage<'ctx, '_>, DecodeOutputBytes)> {
        let source_bytes = decoder_context
            .operation_control()
            .baseline(retained_baseline_bytes)?;
        let retained_baseline_bytes = self.run_decode(
            decoder_context,
            output_region,
            ht_decoder,
            round_irreversible_output,
            retained_baseline_bytes,
        )?;
        let without_packet_cache = allocation::combine_retained_bytes(
            source_bytes,
            decoder_context
                .tile_decode_context
                .retained_scratch_bytes()?,
        )?;
        let straight_alpha = decoder_context.tile_decode_context.straight_alpha_output;
        let decoded = self.finish_decoded_image(
            &mut decoder_context.tile_decode_context.channel_data,
            retained_baseline_bytes,
            straight_alpha,
        )?;
        Ok((
            decoded,
            DecodeOutputBytes {
                total: retained_baseline_bytes,
                without_packet_cache,
            },
        ))
    }

    /// Leave inverse MCT and, where possible, the final IDWT level to the
    /// 8-bit pack. Only full-image decodes can defer the final level.
    fn decode_image_for_u8<'ctx>(
        &self,
        decoder_context: &'ctx mut DecoderContext<'a>,
        output_region: Option<(u32, u32, u32, u32)>,
        retained_baseline_bytes: usize,
        parallel: bool,
    ) -> Result<DecodedForU8<'ctx, '_>> {
        let plain = self.permits_line_region_idwt();
        #[cfg(test)]
        let plain = plain && !decoder_context.tile_decode_context.staged_rgb8_pack;
        decoder_context.set_defer_mct(plain);
        // Small images showed mixed results. Use the fused pack once the
        // full f32 plane is large enough for the extra traversal to matter.
        let defer_gray = cfg!(feature = "parallel")
            && plain
            && parallel
            && output_region.is_none()
            && self.tile_count() == 1
            && !self.has_alpha
            && u64::from(self.width()) * u64::from(self.height()) >= 4 * 1024 * 1024
            && matches!(self.header.component_infos.as_slice(), [info]
                if info.size_info.precision == 8
                    && !info.size_info.signed
                    && info.wavelet_transform() == j2c::codestream::WaveletTransform::Irreversible97);
        #[cfg(feature = "parallel")]
        let defer_gray = defer_gray && rayon::current_num_threads() > 1;
        decoder_context.set_defer_native_last_level(defer_gray);
        let decoded = self.run_decode(
            decoder_context,
            output_region,
            None,
            true,
            retained_baseline_bytes,
        );
        decoder_context.set_defer_mct(false);
        decoder_context.set_defer_native_last_level(false);
        let retained_bytes = decoded?;
        let tile_ctx = &mut decoder_context.tile_decode_context;
        let image = self.finish_decoded_image(
            &mut tile_ctx.channel_data,
            retained_bytes,
            tile_ctx.straight_alpha_output,
        )?;
        // Only a one-component image defers its last level here.
        let gray = match tile_ctx.deferred_native_last_level.take() {
            Some((level, j2c::mct::NativePackTransform::Gray(shift))) => Some((level, shift)),
            Some((_, j2c::mct::NativePackTransform::Rgb { .. })) => {
                return Err(DecodingError::IncompletePlaneStore.into());
            }
            None => None,
        };
        Ok(DecodedForU8 {
            image,
            retained_bytes,
            mct: tile_ctx.deferred_mct.take(),
            gray,
            first_ll: &tile_ctx.idwt_output.coefficients,
            scratch: [
                &mut tile_ctx.idwt_scratch_buffer,
                &mut tile_ctx.idwt_band_scratch,
            ],
        })
    }

    // Capacity failures can occur after core decoding, while packing or
    // planning output. Drop an idle cache and retry the complete operation.
    #[cfg_attr(
        not(feature = "std"),
        expect(
            clippy::unused_self,
            reason = "without std there is no packet cache, so only the std retry reads self"
        )
    )]
    fn with_packet_cache_retry<T>(&self, mut operation: impl FnMut() -> Result<T>) -> Result<T> {
        let result = operation();
        #[cfg(feature = "std")]
        if result.as_ref().is_err_and(j2c::is_capacity_error) {
            if let Some(directory) = self.packet_cache.snapshot() {
                if self.packet_cache.evict_if_unshared(&directory) {
                    drop(directory);
                    return operation();
                }
            }
        }
        result
    }

    fn run_decode(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        output_region: Option<(u32, u32, u32, u32)>,
        ht_decoder: Option<&mut dyn HtCodeBlockDecoder>,
        round_irreversible_output: bool,
        retained_baseline_bytes: usize,
    ) -> Result<usize> {
        self.run_decode_rows(
            decoder_context,
            output_region,
            ht_decoder,
            round_irreversible_output,
            retained_baseline_bytes,
            None,
        )
    }

    /// [`Self::run_decode`] that hands a region's samples to `row_sink` as
    /// they are finished when the decode can stream them, in which case it
    /// leaves no component planes (see `TileDecodeContext::stream_rows`).
    pub(super) fn run_decode_rows(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        output_region: Option<(u32, u32, u32, u32)>,
        ht_decoder: Option<&mut dyn HtCodeBlockDecoder>,
        round_irreversible_output: bool,
        retained_baseline_bytes: usize,
        row_sink: Option<&mut dyn crate::ComponentRowSink>,
    ) -> Result<usize> {
        let requested = decoder_context.cpu_decode_parallelism();
        let parallelism = self.decode_parallelism(decoder_context, output_region);
        decoder_context.set_cpu_decode_parallelism(parallelism);
        let decoded = self.run_decode_rows_with_parallelism(
            decoder_context,
            output_region,
            ht_decoder,
            round_irreversible_output,
            retained_baseline_bytes,
            row_sink,
        );
        decoder_context.set_cpu_decode_parallelism(requested);
        decoded
    }

    /// The parallelism a decode with `decoder_context` runs with: an `Auto`
    /// full-image decode whose estimated serial time is shorter than waking
    /// the pool's threads costs runs serially.
    pub(crate) fn decode_parallelism(
        &self,
        decoder_context: &DecoderContext<'_>,
        output_region: Option<(u32, u32, u32, u32)>,
    ) -> CpuDecodeParallelism {
        let requested = decoder_context.cpu_decode_parallelism();
        // Cancellable operations use bounded serial blocks/row bands. Bulk
        // accelerator and pool submissions cannot be interrupted once sent.
        if decoder_context.operation_control().has_cancellation() {
            return CpuDecodeParallelism::Serial;
        }
        if requested != CpuDecodeParallelism::Auto || output_region.is_some() {
            return requested;
        }
        // Only an `Auto` decode asks for the pool, which starts it.
        #[cfg(feature = "parallel")]
        let threads = rayon::current_num_threads();
        #[cfg(not(feature = "parallel"))]
        let threads = 1_usize;
        #[cfg(test)]
        let threads = if decoder_context.tile_decode_context.serial_small_decodes {
            threads
        } else {
            1
        };
        if threads < 2 {
            return requested;
        }
        let (serial_ns, fork_ns) = self.full_decode_cost_ns(threads);
        if serial_ns < fork_ns {
            CpuDecodeParallelism::Serial
        } else {
            requested
        }
    }

    /// A full-image decode's estimated serial nanoseconds, and what waking
    /// `threads` pool threads costs it. The estimate counts the samples and
    /// the coded bytes, which classic code-blocks take far longer to decode
    /// than HT ones.
    pub(crate) fn full_decode_cost_ns(&self, threads: usize) -> (u64, u64) {
        /// Estimated serial nanoseconds per component sample and per coded
        /// byte of HT and of classic code-blocks, and the fork cost per pool
        /// thread that a decode must repay.
        const SAMPLE_NS: u64 = 1;
        const HT_BYTE_NS: u64 = 1;
        const CLASSIC_BYTE_NS: u64 = 72;
        const FORK_NS_PER_THREAD: u64 = 25_000;
        let samples = u64::from(self.width())
            .saturating_mul(u64::from(self.height()))
            .saturating_mul(u64::try_from(self.header.component_infos.len()).unwrap_or(u64::MAX));
        let byte_ns = if self.header.component_infos.iter().all(|component| {
            component
                .coding_style
                .parameters
                .code_block_style
                .uses_high_throughput_block_coding()
        }) {
            HT_BYTE_NS
        } else {
            CLASSIC_BYTE_NS
        };
        let serial_ns = samples.saturating_mul(SAMPLE_NS).saturating_add(
            u64::try_from(self.codestream.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(byte_ns),
        );
        let fork_ns = FORK_NS_PER_THREAD.saturating_mul(u64::try_from(threads).unwrap_or(u64::MAX));
        (serial_ns, fork_ns)
    }

    fn run_decode_rows_with_parallelism(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        output_region: Option<(u32, u32, u32, u32)>,
        ht_decoder: Option<&mut dyn HtCodeBlockDecoder>,
        round_irreversible_output: bool,
        retained_baseline_bytes: usize,
        row_sink: Option<&mut dyn crate::ComponentRowSink>,
    ) -> Result<usize> {
        let retained_baseline_bytes = decoder_context
            .operation_control()
            .baseline(retained_baseline_bytes)?;
        let mut ht_decoder = ht_decoder;
        let mut row_sink = row_sink;
        decoder_context.storage.release_all_allocations();
        #[cfg(feature = "std")]
        let directory = self.region_packet_directory(
            retained_baseline_bytes,
            decoder_context,
            output_region.is_some() && ht_decoder.is_none() && self.permits_line_region_idwt(),
            None,
        );
        self.with_region_decode_context(
            decoder_context,
            output_region,
            round_irreversible_output,
            |context| {
                #[cfg(feature = "std")]
                {
                    self.packet_cache.decode_with_capacity_retry(
                        context,
                        directory,
                        (retained_baseline_bytes, retained_baseline_bytes),
                        |context, source_bytes, directory| {
                            let index_directory = directory
                                .filter(|_| output_region.is_some() && ht_decoder.is_none());
                            j2c::decode_rows(
                                self.codestream,
                                &self.header,
                                source_bytes,
                                context,
                                &mut ht_decoder,
                                &mut row_sink,
                                index_directory,
                            )
                        },
                    )
                }
                #[cfg(not(feature = "std"))]
                {
                    j2c::decode_rows(
                        self.codestream,
                        &self.header,
                        retained_baseline_bytes,
                        context,
                        &mut ht_decoder,
                        &mut row_sink,
                    )
                    .map(|()| retained_baseline_bytes)
                }
            },
        )
    }

    fn with_region_decode_context(
        &self,
        context: &mut DecoderContext<'a>,
        output_region: Option<(u32, u32, u32, u32)>,
        round_irreversible_output: bool,
        decode: impl FnOnce(&mut DecoderContext<'a>) -> Result<usize>,
    ) -> Result<usize> {
        context.operation_control().check()?;
        // This counter describes only the new operation, including failures
        // before the core decoder has initialized its own state.
        context.tile_decode_context.streamed_samples = 0;
        context.tile_decode_context.exact_rct_tiles.clear();
        context.set_output_region(output_region);
        context.set_round_irreversible_output(round_irreversible_output);
        context.permit_line_region_idwt(self.permits_line_region_idwt());
        let result = decode(context);
        context.set_output_region(None);
        context.set_round_irreversible_output(false);
        context.permit_line_region_idwt(false);
        // Tier-1 and transform buffers remain reusable while output conversion
        // runs; account their actual capacities beside the component planes.
        result.and_then(|bytes| {
            allocation::combine_retained_bytes(
                bytes,
                context.tile_decode_context.retained_scratch_bytes()?,
            )
        })
    }

    #[cfg(feature = "std")]
    fn region_packet_directory(
        &self,
        retained_baseline_bytes: usize,
        decoder_context: &DecoderContext<'a>,
        prepare: bool,
        prepared_tiles: Option<&j2c::ParsedTiles<'a>>,
    ) -> Option<alloc::sync::Arc<j2c::PacketDirectory>> {
        if !prepare {
            return self.packet_cache.snapshot();
        }
        self.packet_cache.for_region(|limit| {
            let live = retained_baseline_bytes
                .checked_add(decoder_context.retained_decode_bytes().ok()?)?
                .checked_add(
                    core::mem::size_of::<j2c::PacketDirectory>()
                        + 2 * core::mem::size_of::<usize>(),
                )?;
            if let Some(tiles) = prepared_tiles {
                return tiles.build_packet_directory(&self.header, live, limit);
            }
            let tiles = j2c::prepare_region_tiles(
                self.codestream,
                &self.header,
                live,
                &mut decoder_context.fresh_for_operation(),
            )
            .ok()?;
            let retained = live.checked_add(tiles.metadata_owner_bytes())?;
            tiles.build_packet_directory(&self.header, retained, limit)
        })
    }

    /// Whether a region decode of this image may use the row-streamed region
    /// IDWT: it has no palette, component-definition, sYCC or `CIELab`
    /// post-processing, which keep the whole-window path.
    pub(crate) fn permits_line_region_idwt(&self) -> bool {
        self.boxes.palette.is_none()
            && self.boxes.channel_definition.is_none()
            && !matches!(
                self.boxes
                    .primary_color_specification()
                    .map(|specification| &specification.color_space),
                Some(jp2::colr::ColorSpace::Enumerated(
                    EnumeratedColorspace::Sycc | EnumeratedColorspace::CieLab(_)
                ))
            )
    }

    fn finish_decoded_image<'ctx>(
        &self,
        channel_data: &'ctx mut Vec<ComponentData>,
        retained_baseline_bytes: usize,
        straight_alpha: bool,
    ) -> Result<DecodedImage<'ctx, '_>> {
        let settings = &self.settings;
        let mut decoded_image = DecodedImage {
            decoded_components: channel_data,
            boxes: &self.boxes,
        };

        if settings.resolve_palette_indices {
            let components = core::mem::take(decoded_image.decoded_components);
            *decoded_image.decoded_components =
                resolve_palette_indices(components, decoded_image.boxes, retained_baseline_bytes)?;
        }

        if let Some(cdef) = decoded_image
            .boxes
            .primary_color_specification()
            .and(decoded_image.boxes.channel_definition.as_ref())
        {
            validate_and_reorder_channels(
                cdef,
                decoded_image.decoded_components,
                retained_baseline_bytes,
            )?;
        }
        self.drop_ignored_components(decoded_image.decoded_components);
        // Undo association in source code values, before native colour
        // conversion and before any quantization changes the colour.
        if straight_alpha && self.unassociates_alpha_in_source_values()? {
            let sycc = matches!(
                decoded_image
                    .boxes
                    .primary_color_specification()
                    .map(|spec| &spec.color_space),
                Some(jp2::colr::ColorSpace::Enumerated(
                    EnumeratedColorspace::Sycc
                ))
            );
            crate::color::unassociate_alpha(decoded_image.decoded_components, sycc)?;
        }

        let bit_depth = decoded_image
            .decoded_components
            .first()
            .ok_or(DecodingError::CodeBlockDecodeFailure)?
            .bit_depth;
        convert_color_space(&mut decoded_image, bit_depth)?;
        Ok(decoded_image)
    }
}

impl PreparedRegionDecoder<'_, '_, '_> {
    /// Decode one source-coordinate region using the retained tile graph.
    ///
    /// # Errors
    ///
    /// Returns an error when the region, component precision, or codestream is invalid.
    pub fn decode_region_components(
        &mut self,
        roi: (u32, u32, u32, u32),
    ) -> Result<DecodedComponents<'_>> {
        self.decode_region_component_planes(roi, false)
    }

    /// Rounded-for-integer-output counterpart of
    /// [`Self::decode_region_components`]; see
    /// [`Image::decode_components_for_integer_output_with_context`].
    ///
    /// # Errors
    ///
    /// Returns an error when the region, component precision, or codestream is invalid.
    #[doc(hidden)]
    pub fn decode_region_components_for_integer_output(
        &mut self,
        roi: (u32, u32, u32, u32),
    ) -> Result<DecodedComponents<'_>> {
        self.decode_region_component_planes(roi, true)
    }

    fn decode_region_component_planes(
        &mut self,
        roi: (u32, u32, u32, u32),
        round_irreversible_output: bool,
    ) -> Result<DecodedComponents<'_>> {
        self.image.decode_prepared_region_component_planes(
            &mut self.tiles,
            self.retained_image_bytes,
            self.retained_session_bytes,
            roi,
            round_irreversible_output,
            self.decoder_context,
        )
    }
}

impl<'a> Image<'a> {
    fn decode_prepared_region_component_planes<'ctx>(
        &self,
        tiles: &mut j2c::ParsedTiles<'a>,
        retained_image_bytes: usize,
        retained_session_bytes: usize,
        roi: (u32, u32, u32, u32),
        round_irreversible_output: bool,
        decoder_context: &'ctx mut DecoderContext<'a>,
    ) -> Result<DecodedComponents<'ctx>> {
        let retained_image_bytes = decoder_context
            .operation_control()
            .baseline(retained_image_bytes)?;
        let retained_session_bytes = decoder_context
            .operation_control()
            .baseline(retained_session_bytes)?;
        validate_roi((self.width(), self.height()), roi)?;
        self.validate_component_plane_precision()?;
        #[cfg(feature = "std")]
        tiles.set_packet_directory(None);
        #[cfg(feature = "std")]
        let directory = self.region_packet_directory(
            retained_session_bytes,
            decoder_context,
            self.permits_line_region_idwt(),
            Some(tiles),
        );
        let decode_result = self.with_region_decode_context(
            decoder_context,
            Some(roi),
            round_irreversible_output,
            |context| {
                #[cfg(feature = "std")]
                {
                    self.packet_cache.decode_with_capacity_retry(
                        context,
                        directory,
                        (retained_image_bytes, retained_session_bytes),
                        |context, source_bytes, directory| {
                            tiles.set_packet_directory(directory.cloned());
                            let result =
                                j2c::decode_preparsed(&self.header, source_bytes, tiles, context);
                            // Remove the execution reference before the shared helper
                            // decides whether this cache can be evicted and retried.
                            tiles.set_packet_directory(None);
                            result
                        },
                    )
                }
                #[cfg(not(feature = "std"))]
                {
                    j2c::decode_preparsed(&self.header, retained_image_bytes, tiles, context)
                        .map(|()| retained_session_bytes)
                }
            },
        );
        let charged_session_bytes = decode_result?;
        let retained_session_bytes = allocation::combine_retained_bytes(
            retained_session_bytes,
            decoder_context
                .tile_decode_context
                .retained_scratch_bytes()?,
        )?;
        let (_x, _y, width, height) = roi;
        let straight_alpha = decoder_context.tile_decode_context.straight_alpha_output;
        let decoded_image = self.finish_decoded_image(
            &mut decoder_context.tile_decode_context.channel_data,
            charged_session_bytes,
            straight_alpha,
        )?;
        let DecodedImage {
            decoded_components,
            boxes: _,
        } = decoded_image;
        self.try_borrow_component_planes_with_retained_baseline(
            decoded_components.as_slice(),
            decoded_components.capacity(),
            (width, height),
            retained_session_bytes,
        )
    }
}

fn tile_graph_bytes(tiles: &j2c::ParsedTiles<'_>) -> Result<usize> {
    allocation::combine_retained_bytes(core::mem::size_of_val(tiles), tiles.metadata_owner_bytes())
}

/// A single operation that can share parsed tile headers while borrowing
/// the original input. Dropping the operation releases the tile metadata.
#[doc(hidden)]
pub struct TileOperation<'s, 'a>(&'s mut Image<'a>);

impl<'a> core::ops::Deref for TileOperation<'_, 'a> {
    type Target = Image<'a>;
    fn deref(&self) -> &Self::Target {
        self.0
    }
}
impl Drop for TileOperation<'_, '_> {
    fn drop(&mut self) {
        self.0.header.planning_tiles = None;
    }
}

impl<'a> Image<'a> {
    /// Scope any tile metadata retained across planning calls to this borrow.
    #[doc(hidden)]
    pub fn tile_operation(&mut self) -> TileOperation<'_, 'a> {
        TileOperation(self)
    }
}

impl<'a> TileOperation<'_, 'a> {
    /// Read the tile headers once for a sequence of direct region plans.
    ///
    /// # Errors
    /// Returns tile parsing, cancellation and working-memory errors.
    pub fn prepare_groups(&mut self, context: &mut DecoderContext<'a>) -> Result<()> {
        let control = context.operation_control();
        if self.header.planning_tiles.is_some() {
            let live = control.baseline(self.retained_planning_bytes()?)?;
            allocation::combine_retained_bytes(live, context.retained_allocation_bytes()?)?;
            return Ok(());
        }
        let tiles = self.with_packet_cache_retry(|| {
            let live = context
                .operation_control()
                .baseline(self.retained_planning_bytes()?)?;
            let live = allocation::combine_retained_bytes(
                live,
                core::mem::size_of::<j2c::ParsedTiles<'_>>(),
            )?;
            j2c::prepare_region_tiles(self.codestream, &self.header, live, context)
        })?;
        self.0.header.planning_tiles = Some(alloc::boxed::Box::new(tiles));
        Ok(())
    }

    /// Preserve any tile graph the workspace check actually needed.
    ///
    /// # Errors
    /// Returns the same errors as the standalone decode floor query.
    pub fn plan_full_decode(
        &mut self,
        budget: usize,
        retained: usize,
        control: &crate::DecodeOperationControl,
    ) -> Result<Option<usize>> {
        #[cfg(feature = "std")]
        if self.packet_cache.retained_bytes() != 0 {
            // A directory supplies per-packet state to the decoder's own graph.
            return self.full_decode_planes_floor_with_operation_control(budget, retained, control);
        }
        let mut owner = None;
        let floor = self.0.planes_floor(budget, retained, control, &mut owner)?;
        if let Some(tiles) = owner {
            // Storing the graph is optional. The small outer owner must
            // also fit beside the buffers the operation already holds.
            if allocation::combine_retained_bytes(
                tiles.structural_workspace_bytes(),
                core::mem::size_of_val(&tiles),
            )
            .is_ok()
            {
                self.0.header.planning_tiles = Some(alloc::boxed::Box::new(tiles));
            }
        }
        Ok(floor)
    }
}
