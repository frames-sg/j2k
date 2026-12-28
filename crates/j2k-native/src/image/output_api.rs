// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use crate::color::{
    ComponentPlane, ComponentRowSink, DecodedComponents, DecodedNativeComponents,
    IntegerComponentRows, RawBitmap,
};
use crate::error::{DecodingError, Result, ValidationError};
use crate::j2c::{self, DecodedComponentPlane, DecoderContext, Reversible53CoefficientImage};
use crate::jp2::DecodedImage;
use crate::CpuDecodeParallelism;
use crate::{
    checked_decode_byte_len3, checked_decode_sample_count, native_bytes_per_sample,
    try_reserve_decode_elements, validate_roi, HtCodeBlockDecoder,
};

use super::native::{try_clone_color_space, NativeOutputBudget};
use super::Image;

/// What keeps a region decode from streaming its rows, as an image's main
/// header and boxes say (see [`Image::region_rows_blocker`]).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RegionRowsBlocker {
    /// A JP2 palette maps the samples.
    Palette,
    /// A JP2 channel-definition box reorders or interprets the channels.
    ChannelDefinitions,
    /// An sYCC or `CIELab` colour space is converted after decoding.
    ColorConversion,
    /// A component is deeper than 24 bits.
    PrecisionAbove24Bits,
    /// A component is subsampled.
    SubsampledComponents,
    /// The image or its tile grid is offset from the reference grid's origin.
    GridOffset,
    /// The image has no components or more than four.
    ComponentCount,
}

impl<'a> Image<'a> {
    /// Parse exact geometry under a per-operation policy and explicit live owners.
    ///
    /// Only actual `retained_bytes` are retained as planning owners on the image;
    /// the operation's virtual allowance is never cached as a source fact.
    ///
    /// # Errors
    /// Returns cancellation, metadata or allocation errors under the effective cap.
    #[doc(hidden)]
    pub fn new_with_operation_control(
        data: &'a [u8],
        settings: &crate::DecodeSettings,
        reduction_levels: u8,
        retained_bytes: usize,
        control: &crate::DecodeOperationControl,
    ) -> Result<Self> {
        let baseline = control.baseline(retained_bytes)?;
        if settings.target_resolution.is_some() {
            return Err(DecodingError::UnsupportedFeature(
                "exact reduction cannot be combined with a target-resolution hint",
            )
            .into());
        }
        let mut image = if data.starts_with(super::JP2_FILE_START) {
            crate::jp2::parse_with_control(
                data,
                *settings,
                baseline,
                Some(reduction_levels),
                control,
            )
        } else if crate::looks_like_j2k_codestream(data) {
            j2c::parse_with_control(data, settings, baseline, Some(reduction_levels), control)
        } else {
            Err(super::unrecognized_signature(data, settings))
        }?;
        control.check()?;
        image.retained_baseline_bytes = retained_bytes;
        Ok(image)
    }

    /// Extract selected native wavelet bands without inverse DWT or color conversion.
    ///
    /// See [`crate::WaveletSelection`] for selection and coefficient semantics.
    ///
    /// # Errors
    /// Returns an error for invalid selectors or unsupported coding contracts.
    pub fn decode_wavelets_with_context(
        &self,
        context: &mut DecoderContext<'a>,
        selection: &crate::WaveletSelection,
    ) -> Result<crate::WaveletImage> {
        self.with_packet_cache_retry(|| {
            j2c::wavelets::extract(
                self.tile_part_bytes,
                &self.main_header,
                self.retained_metadata_bytes()?,
                context,
                selection,
            )
        })
    }

    /// Decode without scaling the samples to 8 bits, so that images of 12 or 16
    /// bits, as in DICOM, keep their full range.
    ///
    /// A sample has one byte up to a bit depth of 8, and two bytes above it,
    /// the lower one first.
    ///
    /// # Errors
    ///
    /// Returns an error when decoding or native sample packing fails.
    pub fn decode_native(&self) -> Result<RawBitmap> {
        let mut decoder_context = DecoderContext::default();
        self.decode_native_with_context(&mut decoder_context)
    }

    /// Decode at native bit depth while accounting an already-live external
    /// allocation, such as the encoded `Vec` being round-trip validated.
    ///
    /// `retained_capacity` must be the allocator capacity of that external
    /// owner, not merely its logical length.
    ///
    /// # Errors
    ///
    /// Returns an error when aggregate retained allocation accounting,
    /// decoding, sizing, or native sample packing fails.
    #[doc(hidden)]
    pub fn decode_native_with_retained_capacity(
        &self,
        retained_capacity: usize,
    ) -> Result<RawBitmap> {
        let retained_baseline_bytes = super::allocation::combine_retained_bytes(
            retained_capacity,
            self.retained_header_metadata_bytes()?,
        )?;
        let mut decoder_context = DecoderContext::default();
        self.decode_native_with_context_and_retained_baseline(
            &mut decoder_context,
            retained_baseline_bytes,
        )
    }

    /// Extract reversible 5/3 wavelet coefficients for coefficient-domain
    /// classic JPEG 2000 to HTJ2K recoding.
    ///
    /// This decodes classic Tier-1 code-blocks into dequantized reversible
    /// wavelet coefficients, but does not run inverse DWT or color conversion.
    #[doc(hidden)]
    pub fn decode_reversible_53_coefficients(&self) -> Result<Reversible53CoefficientImage> {
        let mut decoder_context = DecoderContext::default();
        self.decode_reversible_53_coefficients_with_context(&mut decoder_context)
    }

    /// Extract reversible 5/3 wavelet coefficients using a caller-provided
    /// decoder context.
    #[doc(hidden)]
    pub fn decode_reversible_53_coefficients_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<Reversible53CoefficientImage> {
        self.with_packet_cache_retry(|| {
            j2c::recode::extract_reversible_53_coefficients(
                self.tile_part_bytes,
                &self.main_header,
                self.retained_metadata_bytes()?,
                decoder_context,
            )
        })
    }

    /// Decode a region of the image at native bit depth.
    ///
    /// # Errors
    ///
    /// Returns an error when the region is invalid or decoding and packing fail.
    pub fn decode_native_region(&self, roi: (u32, u32, u32, u32)) -> Result<RawBitmap> {
        self.decode_native_region_with_context(roi, &mut DecoderContext::default())
    }

    /// Decode a source-coordinate region into owned native-bit-depth component
    /// planes.
    ///
    /// # Errors
    ///
    /// Returns an error when the region is invalid or decoding and packing fail.
    pub fn decode_native_region_components(
        &self,
        roi: (u32, u32, u32, u32),
    ) -> Result<DecodedNativeComponents> {
        self.decode_native_region_components_with_context(roi, &mut DecoderContext::default())
    }

    /// [`Image::decode_native`] with the buffers of `decoder_context`, which a
    /// later image can use again.
    ///
    /// # Errors
    ///
    /// Returns an error when decoding, sizing, or native sample packing fails.
    pub fn decode_native_with_context(
        &self,
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<RawBitmap> {
        let retained_baseline_bytes = self.retained_header_metadata_bytes()?;
        self.decode_native_with_context_and_retained_baseline(
            decoder_context,
            retained_baseline_bytes,
        )
    }

    pub(crate) fn decode_native_with_context_and_retained_baseline(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        retained_baseline_bytes: usize,
    ) -> Result<RawBitmap> {
        decoder_context.without_kept_buffers_on_capacity(|decoder_context| {
            #[cfg(feature = "parallel")]
            if self.enters_pool(decoder_context) {
                // As in `decode_into`: one entry into the pool for the whole
                // decode, so its later parallel stages start from a pool thread.
                return rayon::scope(|_| {
                    self.decode_native_here(decoder_context, retained_baseline_bytes)
                });
            }
            self.decode_native_here(decoder_context, retained_baseline_bytes)
        })
    }

    fn decode_native_here(
        &self,
        decoder_context: &mut DecoderContext<'a>,
        retained_baseline_bytes: usize,
    ) -> Result<RawBitmap> {
        self.with_packet_cache_retry(|| {
            let bit_depth = self.uniform_header_bit_depth()?;
            let parallel = decoder_context.cpu_decode_parallelism() == CpuDecodeParallelism::Auto;
            let retained_baseline_bytes =
                self.run_decode(decoder_context, None, None, true, retained_baseline_bytes)?;
            self.drop_ignored_components(&mut decoder_context.tile_decode_context.component_planes);

            Self::pack_native_components(
                &decoder_context.tile_decode_context.component_planes,
                retained_baseline_bytes,
                (self.width(), self.height()),
                bit_depth,
                parallel,
            )
        })
    }

    /// Decode a region of the image at native bit depth using a caller-provided
    /// decoder context.
    ///
    /// # Errors
    ///
    /// Returns an error when the region is invalid or decoding, sizing, and packing fail.
    pub fn decode_native_region_with_context(
        &self,
        roi: (u32, u32, u32, u32),
        decoder_context: &mut DecoderContext<'a>,
    ) -> Result<RawBitmap> {
        decoder_context.without_kept_buffers_on_capacity(|decoder_context| {
            self.with_packet_cache_retry(|| {
                validate_roi((self.width(), self.height()), roi)?;
                let bit_depth = self.uniform_header_bit_depth()?;
                let retained_image_bytes = self.retained_header_metadata_bytes()?;
                let parallel =
                    decoder_context.cpu_decode_parallelism() == CpuDecodeParallelism::Auto;
                let retained_image_bytes =
                    self.run_decode(decoder_context, Some(roi), None, true, retained_image_bytes)?;
                self.drop_ignored_components(
                    &mut decoder_context.tile_decode_context.component_planes,
                );

                Self::pack_native_components(
                    &decoder_context.tile_decode_context.component_planes,
                    retained_image_bytes,
                    (roi.2, roi.3),
                    bit_depth,
                    parallel,
                )
            })
        })
    }

    fn pack_native_components(
        components: &Vec<DecodedComponentPlane>,
        retained_bytes: usize,
        dimensions: (u32, u32),
        bit_depth: u8,
        parallel: bool,
    ) -> Result<RawBitmap> {
        let owner_capacity = components.capacity();
        let num_components =
            u16::try_from(components.len()).map_err(|_| ValidationError::TooManyChannels)?;
        let pixel_count = checked_decode_sample_count(dimensions.0, dimensions.1)?;
        let bytes_per_sample = native_bytes_per_sample(bit_depth)?;
        let capacity =
            checked_decode_byte_len3(pixel_count, usize::from(num_components), bytes_per_sample)?;
        let mut budget =
            NativeOutputBudget::for_decoded_channels(retained_bytes, components, owner_capacity)?;
        budget.include_bit_capacity(components.len())?;
        budget.include_elements::<u8>(capacity)?;
        let component_signed = Self::try_component_signedness(components)?;
        budget.include_bit_capacity_overage(components.len(), component_signed.capacity())?;
        let signed = component_signed.iter().all(|signed| *signed);
        let mut data = Vec::new();
        try_reserve_decode_elements(&mut data, capacity)?;
        budget.include_capacity_overage::<u8>(capacity, data.capacity())?;
        if let [component] = components.as_slice() {
            Self::extend_component_native_sample_bytes(
                &mut data,
                component,
                0..pixel_count,
                bit_depth,
                parallel,
            );
        } else {
            Self::extend_interleaved_native_sample_bytes(
                &mut data,
                components,
                pixel_count,
                bit_depth,
                parallel,
            );
        }
        if data.len() != capacity {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let bitmap = RawBitmap {
            data,
            width: dimensions.0,
            height: dimensions.1,
            bit_depth,
            signed,
            component_signed,
            num_components,
            bytes_per_sample: u8::try_from(bytes_per_sample)
                .map_err(|_| ValidationError::ImageTooLarge)?,
        };
        NativeOutputBudget::validate_raw_pack(retained_bytes, components, owner_capacity, &bitmap)?;
        Ok(bitmap)
    }

    fn try_component_signedness(components: &[DecodedComponentPlane]) -> Result<Vec<bool>> {
        let mut signedness = Vec::new();
        try_reserve_decode_elements(&mut signedness, components.len())?;
        signedness.extend(
            components
                .iter()
                .map(|component| component.sample_format.signed),
        );
        Ok(signedness)
    }

    pub(super) fn component_plane_sampling_at(&self, component_index: usize) -> (u8, u8) {
        if self.caller_settings.resolve_palette_indices && self.box_contents.palette.is_some() {
            return (1, 1);
        }
        self.main_header
            .components
            .get(component_index)
            .map_or((1, 1), |component| {
                (
                    component.siz.separation_x.get(),
                    component.siz.separation_y.get(),
                )
            })
    }

    pub(super) fn try_borrow_component_planes_with_retained_baseline<'ctx>(
        &self,
        components: &'ctx [DecodedComponentPlane],
        component_owner_capacity: usize,
        dimensions: (u32, u32),
        retained_image_bytes: usize,
    ) -> Result<DecodedComponents<'ctx>> {
        self.with_packet_cache_retry(|| {
            #[cfg(feature = "std")]
            let retained_image_bytes = super::allocation::combine_retained_bytes(
                retained_image_bytes,
                self.packet_cache.retained_bytes(),
            )?;
            let mut budget = NativeOutputBudget::for_decoded_channels(
                retained_image_bytes,
                components,
                component_owner_capacity,
            )?;
            budget.include_elements::<ComponentPlane<'_>>(components.len())?;
            budget.include_color_space_clone(&self.colour_space)?;
            let color_space = try_clone_color_space(&self.colour_space)?;
            budget.include_color_space_clone_overage(&self.colour_space, &color_space)?;
            let mut planes = Vec::new();
            try_reserve_decode_elements(&mut planes, components.len())?;
            budget.include_capacity_overage::<ComponentPlane<'_>>(
                components.len(),
                planes.capacity(),
            )?;
            for (component_idx, component) in components.iter().enumerate() {
                planes.push(ComponentPlane {
                    samples: component.samples_f32.without_padding(),
                    dimensions,
                    bit_depth: component.sample_format.bits,
                    signed: component.sample_format.signed,
                    sampling: self.component_plane_sampling_at(component_idx),
                });
            }

            let mut packed = DecodedComponents {
                image_size: dimensions,
                colour_space: color_space,
                alpha_present: self.last_channel_alpha,
                planes,
                memory_in_use: 0,
            };
            packed.memory_in_use = NativeOutputBudget::validate_borrowed_pack(
                retained_image_bytes,
                components,
                component_owner_capacity,
                &packed,
            )?;
            Ok(packed)
        })
    }

    fn uniform_header_bit_depth(&self) -> Result<u8> {
        let Some(first) = self.main_header.components.first() else {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        };
        if self
            .main_header
            .components
            .iter()
            .any(|component| component.siz.depth.bits != first.siz.depth.bits)
        {
            return Err(DecodingError::UnsupportedFeature(
                "decode_native requires uniform component bit depths; use decode_components for mixed-depth images"
            ).into());
        }
        if first.siz.depth.bits > j2k_types::MAX_JPEG2000_PART1_SAMPLE_BIT_DEPTH {
            return Err(DecodingError::UnsupportedFeature(
                "decode_native supports JPEG 2000 Part 1 component precision up to 38 bits",
            )
            .into());
        }
        Ok(first.siz.depth.bits)
    }

    pub(super) fn validate_component_plane_precision(&self) -> Result<()> {
        if self
            .main_header
            .components
            .iter()
            .any(|component| component.siz.depth.bits > crate::j2c::MAX_F32_PLANE_PRECISION)
        {
            return Err(DecodingError::UnsupportedFeature(
                "decode_components currently supports component planes up to 24 bits per component",
            )
            .into());
        }
        Ok(())
    }

    /// Validate the header requirements of the selected packed-region sample path.
    ///
    /// `component_planes` selects the float component/row API. Otherwise the
    /// native interleaved bitmap API requires one common component precision.
    /// These are the same checks those execution entry points perform.
    ///
    /// # Errors
    /// Rejects unsupported precision or a mixed-precision interleaved request.
    #[doc(hidden)]
    pub fn validate_region_sample_layout(&self, component_planes: bool) -> Result<()> {
        if component_planes {
            self.validate_component_plane_precision()
        } else {
            self.uniform_header_bit_depth().map(|_| ())
        }
    }
}

/// Borrowed component planes rounded for integer output.
///
/// The plain component-plane methods return unrounded irreversible (9/7)
/// samples with the unsigned level shift already added. Rounding those planes
/// afterwards differs from [`Image::decode`] on exact ties, because adding the
/// shift costs one bit of f32 precision. These methods round each centered
/// sample ties-to-even before the shift, as the interleaved decode paths do, so
/// converting their planes to integer samples reproduces that output.
/// Reversible (5/3) samples are unchanged.
impl<'a> Image<'a> {
    /// Rounded-for-integer-output counterpart of
    /// [`Self::decode_components_with_context`].
    ///
    /// # Errors
    ///
    /// Returns an error when component precision is unsupported or decoding fails.
    #[doc(hidden)]
    pub fn decode_components_for_integer_output_with_context<'ctx>(
        &self,
        decoder_context: &'ctx mut DecoderContext<'a>,
    ) -> Result<DecodedComponents<'ctx>> {
        self.decode_borrowed_component_planes(decoder_context, None, None, true)
    }

    /// Rounded-for-integer-output counterpart of
    /// [`Self::decode_region_components_with_context`].
    ///
    /// # Errors
    ///
    /// Returns an error when the region is invalid, precision is unsupported, or decoding fails.
    #[doc(hidden)]
    pub fn decode_region_components_for_integer_output_with_context<'ctx>(
        &self,
        roi: (u32, u32, u32, u32),
        decoder_context: &'ctx mut DecoderContext<'a>,
    ) -> Result<DecodedComponents<'ctx>> {
        self.decode_borrowed_component_planes(decoder_context, Some(roi), None, true)
    }

    /// [`Self::decode_region_components_for_integer_output_with_context`]
    /// that hands the region's samples to `sink` instead of returning
    /// component planes. A plain region decode streams them as they are
    /// finished and never holds the whole planes, its Tier-1 bands decoded
    /// serially or on the worker pool; any other decode hands over its planes
    /// as one rectangle at the end.
    ///
    /// # Errors
    ///
    /// Returns an error when the region is invalid, precision is unsupported,
    /// or decoding fails. A decode that fails may have handed `sink` some of
    /// the region already.
    #[doc(hidden)]
    pub fn decode_region_rows_for_integer_output_with_context(
        &self,
        roi: (u32, u32, u32, u32),
        decoder_context: &mut DecoderContext<'a>,
        sink: &mut dyn ComponentRowSink,
    ) -> Result<()> {
        self.decode_region_rows_for_integer_output_with_retained_baseline(
            roi,
            decoder_context,
            sink,
            0,
        )
    }

    /// [`Self::decode_region_rows_for_integer_output_with_context`] that
    /// charges `retained_baseline_bytes` to the decode budget besides this
    /// image's own metadata: memory the caller holds while this decode runs,
    /// such as the shares of the decode budget concurrent decodes hold, so
    /// that together they stay within it.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_region_rows_for_integer_output_with_context`], and
    /// a resource limit when the decode does not fit beside the baseline.
    #[doc(hidden)]
    pub fn decode_region_rows_for_integer_output_with_retained_baseline(
        &self,
        roi: (u32, u32, u32, u32),
        decoder_context: &mut DecoderContext<'a>,
        sink: &mut dyn ComponentRowSink,
        retained_baseline_bytes: usize,
    ) -> Result<()> {
        validate_roi((self.width(), self.height()), roi)?;
        self.validate_component_plane_precision()?;
        let baseline = self
            .retained_header_metadata_bytes()?
            .checked_add(retained_baseline_bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        let mut kept_sink = KeptComponentsSink {
            sink: &mut *sink,
            ignored_components: self.trailing_components_omitted,
        };
        let charged_image_bytes = self.run_decode_rows(
            decoder_context,
            Some(roi),
            None,
            true,
            baseline,
            Some(&mut kept_sink),
        )?;
        if decoder_context.tile_decode_context.stream_rows {
            return Ok(());
        }
        let baseline = super::allocation::combine_retained_bytes(
            decoder_context.operation_control().baseline(baseline)?,
            decoder_context
                .tile_decode_context
                .retained_scratch_bytes()?,
        )?;
        let DecodedImage {
            decoded_components,
            boxes: _,
        } = self.finish_decoded_image(
            &mut decoder_context.tile_decode_context.component_planes,
            charged_image_bytes,
            decoder_context.tile_decode_context.straight_alpha_output,
        )?;
        let components = self.try_borrow_component_planes_with_retained_baseline(
            decoded_components.as_slice(),
            decoded_components.capacity(),
            (roi.2, roi.3),
            baseline,
        )?;
        sink.write_rows(0, 0, &components.planes);
        if sink.stopped() {
            return Err(crate::DecodingError::SinkStopped.into());
        }
        Ok(())
    }

    /// Whether [`Self::decode_region_rows_for_integer_output_with_context`]
    /// can stream this image's rows, as far as its main header and boxes
    /// say: the image has no palette, channel definition, sYCC or `CIELab`
    /// (see `permits_line_region_idwt`), its components are at full sampling
    /// with at most 24 bits, and the image and its tiles have no offsets and
    /// one to four components (see `j2c::image_streams_rows`, which the
    /// decode checks before it streams). Any other region decode falls back
    /// to component planes of the region and hands them over at the end.
    /// A tile's own coding can still keep it there (see
    /// [`Self::full_decode_planes_floor`], which plans the full image only
    /// when this holds).
    #[doc(hidden)]
    #[must_use]
    pub fn region_decode_streams_rows(&self) -> bool {
        self.region_rows_blocker().is_none()
    }

    /// What keeps [`Self::region_decode_streams_rows`] from holding, the
    /// first of its conditions in the order it checks them, or `None` when
    /// it holds.
    #[doc(hidden)]
    #[must_use]
    pub fn region_rows_blocker(&self) -> Option<RegionRowsBlocker> {
        if self.box_contents.palette.is_some() {
            return Some(RegionRowsBlocker::Palette);
        }
        if self.box_contents.channel_definitions.is_some() {
            return Some(RegionRowsBlocker::ChannelDefinitions);
        }
        if !self.permits_line_region_idwt() {
            return Some(RegionRowsBlocker::ColorConversion);
        }
        let components = &self.main_header.components;
        if components
            .iter()
            .any(|component| component.siz.depth.bits > crate::j2c::MAX_F32_PLANE_PRECISION)
        {
            return Some(RegionRowsBlocker::PrecisionAbove24Bits);
        }
        if components.iter().any(|component| {
            component.siz.separation_x.get() != 1 || component.siz.separation_y.get() != 1
        }) {
            return Some(RegionRowsBlocker::SubsampledComponents);
        }
        if !(1..=4).contains(&components.len()) {
            return Some(RegionRowsBlocker::ComponentCount);
        }
        if !j2c::image_streams_rows(&self.main_header) {
            return Some(RegionRowsBlocker::GridOffset);
        }
        None
    }

    /// The bytes a full-image decode into component planes charges the
    /// decode budget at least, planned from the codestream's tiles without
    /// decoding, when [`Self::decode_region_rows_for_integer_output_with_context`]
    /// over the whole image could stream its rows instead and so need no
    /// planes. A caller holding the planes to `budget` bytes runs that
    /// region decode when the floor passes it: the planes decode would be
    /// refused, and at full resolution an image it can finish never has a
    /// floor past the budget. At a reduction the floor counts the
    /// full-resolution coefficients, more than the planes decode stores, so
    /// a reduced image whose planes fit the budget only by those streams
    /// instead.
    ///
    /// `None` when the region decode could not stream (see
    /// [`Self::region_decode_streams_rows`], or a tile with an inverse MCT
    /// over fewer than three components or over wavelets that differ), or
    /// when the header alone puts the planes and one tile's coefficients and
    /// IDWT buffers within half of `budget`.
    ///
    /// # Errors
    ///
    /// Returns the error parsing the tiles meets, which the planes decode
    /// meets as well.
    #[doc(hidden)]
    pub fn full_decode_planes_floor(
        &self,
        budget: usize,
        parallelism: CpuDecodeParallelism,
    ) -> Result<Option<usize>> {
        self.full_decode_planes_floor_with_operation_control(
            budget,
            0,
            parallelism,
            &crate::DecodeOperationControl::default(),
        )
    }

    /// Plan the same execution floor while checking metadata allocation beside
    /// additional live owners and the operation's reservations. Those planning
    /// owners do not inflate the returned execution estimate.
    ///
    /// # Errors
    /// Returns cancellation, tile metadata or aggregate allocation errors.
    #[doc(hidden)]
    pub fn full_decode_planes_floor_with_operation_control(
        &self,
        budget: usize,
        retained_capacity: usize,
        parallelism: CpuDecodeParallelism,
        control: &crate::DecodeOperationControl,
    ) -> Result<Option<usize>> {
        self.planes_floor(budget, retained_capacity, parallelism, control, &mut None)
    }

    pub(super) fn planes_floor(
        &self,
        budget: usize,
        retained_capacity: usize,
        parallelism: CpuDecodeParallelism,
        control: &crate::DecodeOperationControl,
        save: &mut Option<j2c::ParsedTiles<'a>>,
    ) -> Result<Option<usize>> {
        control.check()?;
        if !self.region_decode_streams_rows() {
            return Ok(None);
        }
        let image_bytes = self.retained_header_metadata_bytes()?;
        let planning_bytes = super::allocation::combine_retained_bytes(
            control.baseline(self.retained_planning_bytes()?)?,
            retained_capacity,
        )?;
        let planning_extra = planning_bytes
            .checked_sub(image_bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        // A cancellable decode runs serially.
        let parallel = parallelism == CpuDecodeParallelism::Auto && !control.has_cancellation();
        j2c::full_decode_planes_floor(
            self.tile_part_bytes,
            &self.main_header,
            image_bytes,
            (budget, parallel),
            planning_extra,
            control,
            save,
        )
    }

    /// Maximum exact reduction supported by every component and tile header.
    ///
    /// This parses tile-part metadata, including COD/COC overrides, without
    /// decoding samples. The parser's normal aggregate allocation limit applies.
    /// The result describes the complete image, including tiles outside a region.
    ///
    /// # Errors
    /// Returns a header/tile validation or resource-limit error.
    #[doc(hidden)]
    pub fn max_reduction_levels(&self) -> Result<u8> {
        self.max_reduction_levels_with_operation_control(&crate::DecodeOperationControl::default())
    }

    /// Whether every value the reversible 5/3 wavelet and colour transforms
    /// can compute for this codestream, whatever its code blocks hold, is an
    /// integer of magnitude at most 2^24, which `f32` holds exactly.
    ///
    /// The bound follows each sub-band's coefficient range, set by the
    /// quantization exponents, guard bits and ROI shift of every tile
    /// (tile-part overrides included), through each lifting step. Encoders
    /// stay within it for samples of 16 bits and fewer; a crafted exponent
    /// can leave it. Components coded otherwise count as within it;
    /// reversible components of more than 20 bits, which the decoder takes
    /// with integers, don't.
    ///
    /// Decode plans run these transforms in `f32` with no check of the
    /// decoded coefficients, so their builders refuse a tile that fails it,
    /// with an unsupported-feature error; the image decoder decodes such
    /// streams exactly.
    ///
    /// # Errors
    /// Returns a header/tile validation or resource-limit error.
    #[doc(hidden)]
    pub fn reversible_transforms_fit_f32(&self) -> Result<bool> {
        let control = crate::DecodeOperationControl::default();
        j2c::reversible_transforms_fit_f32(
            self.tile_part_bytes,
            &self.main_header,
            control.baseline(self.retained_planning_bytes()?)?,
            &control,
        )
    }

    /// Query effective reductions under this operation's memory and cancellation policy.
    ///
    /// # Errors
    /// Returns cancellation, metadata or resource-limit errors.
    #[doc(hidden)]
    pub fn max_reduction_levels_with_operation_control(
        &self,
        control: &crate::DecodeOperationControl,
    ) -> Result<u8> {
        j2c::max_reduction_levels_with_control(
            self.tile_part_bytes,
            &self.main_header,
            control.baseline(self.retained_planning_bytes()?)?,
            control,
        )
    }

    /// Plan whether this region streams samples using the native execution policy.
    ///
    /// Only headers and bounded tile metadata are parsed. The query models a
    /// fresh context at `parallelism`; retained execution scratch and later
    /// malformed-input failures remain decode-time concerns.
    ///
    /// # Errors
    /// Returns invalid-region, metadata or resource-limit errors.
    #[doc(hidden)]
    pub fn region_rows_plan(
        &self,
        roi: (u32, u32, u32, u32),
        parallelism: CpuDecodeParallelism,
    ) -> Result<bool> {
        self.region_rows_plan_with_operation_control(
            roi,
            parallelism,
            0,
            &crate::DecodeOperationControl::default(),
        )
    }

    /// Plan a region beside actual retained execution owners under operation policy.
    ///
    /// # Errors
    /// Returns invalid geometry, metadata, cancellation or allocation errors.
    #[doc(hidden)]
    pub fn region_rows_plan_with_operation_control(
        &self,
        roi: (u32, u32, u32, u32),
        parallelism: CpuDecodeParallelism,
        retained_capacity: usize,
        control: &crate::DecodeOperationControl,
    ) -> Result<bool> {
        control.check()?;
        validate_roi((self.width(), self.height()), roi)?;
        if !self.region_decode_streams_rows() {
            return Ok(false);
        }
        j2c::region_rows_plan(
            self.tile_part_bytes,
            &self.main_header,
            control.baseline(super::allocation::combine_retained_bytes(
                self.retained_planning_bytes()?,
                retained_capacity,
            )?)?,
            roi,
            parallelism,
            control,
        )
    }

    /// The output rectangles `(x, y, width, height)` of the image's tiles at
    /// this image's resolution, in raster order, leaving out tiles with no
    /// output samples. A region decode of each rectangle decodes that tile
    /// alone, and together they cover the image once.
    ///
    /// # Errors
    ///
    /// Returns an error when the header's sampling factors are invalid.
    #[doc(hidden)]
    pub fn output_tile_rects(&self) -> Result<Vec<(u32, u32, u32, u32)>> {
        let size = &self.main_header.grid;
        let (x_shrink, y_shrink) = (size.output_divisor()?.columns, size.output_divisor()?.rows);
        let (x_origin, y_origin) = j2c::output_grid_offset(size);
        let mut rects = Vec::new();
        for ty in 0..size.tiles_down() {
            for tx in 0..size.tiles_across() {
                let rect = size
                    .tile_area(tx, ty)
                    .ok_or(crate::TileError::InvalidIndex)?;
                let x = rect.x.start().div_ceil(x_shrink).saturating_sub(x_origin);
                let y = rect.y.start().div_ceil(y_shrink).saturating_sub(y_origin);
                let x1 = rect.x.end().div_ceil(x_shrink).saturating_sub(x_origin);
                let y1 = rect.y.end().div_ceil(y_shrink).saturating_sub(y_origin);
                let width = x1.saturating_sub(x);
                let height = y1.saturating_sub(y);
                if width > 0 && height > 0 {
                    rects.push((x, y, width, height));
                }
            }
        }
        Ok(rects)
    }

    /// Rounded-for-integer-output counterpart of
    /// [`Self::decode_components_with_ht_decoder`].
    ///
    /// # Errors
    ///
    /// Returns an error when component precision is unsupported or decoding fails.
    #[doc(hidden)]
    pub fn decode_components_for_integer_output_with_ht_decoder<'ctx>(
        &self,
        decoder_context: &'ctx mut DecoderContext<'a>,
        ht_decoder: &mut dyn HtCodeBlockDecoder,
    ) -> Result<DecodedComponents<'ctx>> {
        self.decode_borrowed_component_planes(decoder_context, None, Some(ht_decoder), true)
    }

    /// Rounded-for-integer-output counterpart of
    /// [`Self::decode_region_components_with_ht_decoder`].
    ///
    /// # Errors
    ///
    /// Returns an error when the region is invalid, precision is unsupported, or decoding fails.
    #[doc(hidden)]
    pub fn decode_region_components_for_integer_output_with_ht_decoder<'ctx>(
        &self,
        decoder_context: &'ctx mut DecoderContext<'a>,
        roi: (u32, u32, u32, u32),
        ht_decoder: &mut dyn HtCodeBlockDecoder,
    ) -> Result<DecodedComponents<'ctx>> {
        self.decode_borrowed_component_planes(decoder_context, Some(roi), Some(ht_decoder), true)
    }

    pub(super) fn decode_borrowed_component_planes<'ctx>(
        &self,
        decoder_context: &'ctx mut DecoderContext<'a>,
        roi: Option<(u32, u32, u32, u32)>,
        ht_decoder: Option<&mut dyn HtCodeBlockDecoder>,
        round_irreversible_output: bool,
    ) -> Result<DecodedComponents<'ctx>> {
        let dimensions = match roi {
            Some(roi) => {
                validate_roi((self.width(), self.height()), roi)?;
                (roi.2, roi.3)
            }
            None => (self.width(), self.height()),
        };
        self.validate_component_plane_precision()?;
        let (decoded_image, charged_image_bytes) = self.decode_image(
            decoder_context,
            roi,
            ht_decoder,
            round_irreversible_output,
            self.retained_header_metadata_bytes()?,
        )?;
        let DecodedImage {
            decoded_components,
            boxes: _,
        } = decoded_image;
        self.try_borrow_component_planes_with_retained_baseline(
            decoded_components.as_slice(),
            decoded_components.capacity(),
            dimensions,
            charged_image_bytes.without_packet_cache,
        )
    }
}

struct KeptComponentsSink<'s> {
    sink: &'s mut dyn ComponentRowSink,
    ignored_components: usize,
}

impl ComponentRowSink for KeptComponentsSink<'_> {
    fn write_rows(&mut self, x: u32, y: u32, planes: &[ComponentPlane<'_>]) {
        let kept = planes.len().saturating_sub(self.ignored_components);
        self.sink.write_rows(x, y, &planes[..kept]);
    }

    fn rgb8_region(&mut self, width: u32, height: u32) -> Option<&mut [u8]> {
        self.sink.rgb8_region(width, height)
    }

    fn takes_integer_rows(&self) -> bool {
        self.sink.takes_integer_rows()
    }

    fn write_integer_rows(&mut self, x: u32, y: u32, planes: &[IntegerComponentRows<'_>]) {
        let kept = planes.len().saturating_sub(self.ignored_components);
        self.sink.write_integer_rows(x, y, &planes[..kept]);
    }

    fn stopped(&self) -> bool {
        self.sink.stopped()
    }
}
