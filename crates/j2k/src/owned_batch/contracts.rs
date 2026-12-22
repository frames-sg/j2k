// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::sync::Arc;
use core::num::NonZeroUsize;

use j2k_core::{
    Colorspace, CompressedPayloadKind, CompressedTransferSyntax, Downscale, PixelFormat,
    PixelLayout, Rect, SampleType,
};

use super::{BatchExecutionShape, BatchItemError, PreparedImage};
use crate::{DecodeSettings, DeviceDecodeRequest};

/// Amount of native execution planning retained by a prepared image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PreparationDepth {
    /// Only inspection and geometry are retained. Decoding reparses native
    /// packet structure because the current general parser is borrowing.
    MetadataOnly,
    /// Per-tile Gray/RGB/RGBA HTJ2K packet and code-block geometry is retained;
    /// compressed payloads remain `(offset, length)` references into the
    /// original [`EncodedImage::bytes`] allocation.
    Htj2kOffsetPlan,
    /// Per-tile Gray/RGB/RGBA classic JPEG 2000 packet and code-block
    /// geometry is retained; compressed fragments remain byte ranges into the
    /// original [`EncodedImage::bytes`] allocation.
    ClassicOffsetPlan,
}

/// Requested pixels from one encoded image.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DecodeRequest {
    /// Decode the complete image at its native resolution.
    #[default]
    Full,
    /// Decode a full-resolution source region.
    Region {
        /// Source-coordinate region of interest.
        roi: Rect,
    },
    /// Decode the complete image at a reduced resolution.
    Reduced {
        /// Power-of-two reduction.
        scale: Downscale,
    },
    /// Decode a source region at a reduced resolution.
    RegionReduced {
        /// Source-coordinate region of interest.
        roi: Rect,
        /// Power-of-two reduction.
        scale: Downscale,
    },
}

impl DecodeRequest {
    pub(super) fn device_request(self) -> DeviceDecodeRequest {
        match self {
            Self::Full => DeviceDecodeRequest::Full,
            Self::Region { roi } => DeviceDecodeRequest::Region { roi },
            Self::Reduced { scale } => DeviceDecodeRequest::Scaled { scale },
            Self::RegionReduced { roi, scale } => DeviceDecodeRequest::RegionScaled { roi, scale },
        }
    }
}

pub use j2k_core::BatchLayout;

/// One owned encoded image submitted to a batch decoder.
#[derive(Debug, Clone)]
pub struct EncodedImage {
    /// Complete J2K, JP2, or JPH bytes.
    pub bytes: Arc<[u8]>,
    /// Pixels requested from the image.
    pub request: DecodeRequest,
}

pub(super) struct PrepareJob {
    pub(super) source_index: usize,
    pub(super) input: Option<EncodedImage>,
}

pub(super) type PrepareImageResult =
    Result<(PreparedImage, BatchGroupInfo, BatchExecutionShape), BatchItemError>;

impl EncodedImage {
    /// Construct an owned image request without copying `bytes`.
    #[must_use]
    pub fn new(bytes: Arc<[u8]>, request: DecodeRequest) -> Self {
        Self { bytes, request }
    }

    /// Construct a full-resolution, full-image request.
    #[must_use]
    pub fn full(bytes: Arc<[u8]>) -> Self {
        Self::new(bytes, DecodeRequest::Full)
    }

    /// Construct an input prepared only as a source for exact operations
    /// ([`crate::PreparedImageOperation`]), which choose their own region and
    /// reduction. Its own request is the smallest region that holds a sample,
    /// so preparation builds no image-sized plan for it: the image's first
    /// pixel, or, when every component shares one sampling, its first pixels
    /// up to one sampling step, which hold one component sample wherever the
    /// image lies on the reference grid.
    #[must_use]
    pub fn operation_source(bytes: Arc<[u8]>) -> Self {
        // An input whose header doesn't parse fails in preparation, with
        // that error.
        let (w, h) = crate::J2kDecoder::inspect_reference_grid(&bytes).map_or((1, 1), |grid| {
            (
                u32::from(grid.output_sampling.0).clamp(1, grid.image_size.0.max(1)),
                u32::from(grid.output_sampling.1).clamp(1, grid.image_size.1.max(1)),
            )
        });
        let roi = Rect { x: 0, y: 0, w, h };
        Self::new(bytes, DecodeRequest::Region { roi })
    }
}

/// Options shared by preparation and CPU batch decode.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct BatchDecodeOptions {
    /// Output channel ordering.
    pub layout: BatchLayout,
    /// Native decoder validation settings. The request controls target resolution.
    pub settings: DecodeSettings,
    /// CPU worker count. `None` uses available parallelism.
    pub workers: Option<NonZeroUsize>,
    /// Working memory the CPU batch decoder may plan for at once. `None`
    /// keeps the default, which scales with the memory the host reports and
    /// never admits fewer than four worst-case decodes.
    ///
    /// A limit lowers the per-image planned execution bound (an image whose
    /// plan passes it streams its rows where its output can stream, and is
    /// otherwise rejected when [`crate::CpuBatchDecoder`] prepares it), the
    /// summed plans of images staged together, and the worker count, to one
    /// worker per worst-case native decode the limit holds and never fewer
    /// than one. CPU sessions apply their current limit when preparing fresh
    /// inputs, regrouping prepared images, and decoding a prepared batch.
    ///
    /// This bounds what the decoder plans before it decodes, not process
    /// memory: inputs and outputs are not included, and a streamed or
    /// admitted decode still runs under the native per-decode budget.
    pub max_working_memory_bytes: Option<NonZeroUsize>,
}

impl BatchDecodeOptions {
    /// The per-decode planned execution bound under these options.
    pub(crate) fn planned_decode_bound(self, default: usize) -> usize {
        self.max_working_memory_bytes
            .map_or(default, |limit| default.min(limit.get()))
    }

    /// The worker setting to schedule `held` retained workers with: the
    /// caller's own unless a working-memory limit made the workers fewer
    /// than it asks for.
    pub(crate) fn scheduled_workers(self, held: usize) -> Option<NonZeroUsize> {
        let requested = self.workers.map_or_else(
            crate::batch::scheduler::batch_pool_threads,
            NonZeroUsize::get,
        );
        if self.max_working_memory_bytes.is_some() && held < requested {
            return NonZeroUsize::new(held);
        }
        self.workers
    }

    /// The worker count these options allow, of `requested`.
    pub(crate) fn worker_limit(self, requested: usize) -> usize {
        let claims = self.max_working_memory_bytes.map_or(usize::MAX, |limit| {
            (limit.get() / crate::batch::allocation::GENERIC_WORKER_CLAIM_BYTES).max(1)
        });
        requested
            .clamp(1, crate::batch::allocation::generic_batch_worker_limit())
            .min(claims)
    }
}

impl Default for BatchDecodeOptions {
    fn default() -> Self {
        Self {
            layout: BatchLayout::Nchw,
            settings: DecodeSettings::strict(),
            workers: None,
            max_working_memory_bytes: None,
        }
    }
}

/// Interpretation of an output alpha channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BatchAlpha {
    /// The group has no alpha channel.
    None,
    /// Color samples are independent of straight opacity.
    Straight,
    /// Color samples are premultiplied by opacity.
    Premultiplied,
}

/// Compressed block-coding route selected during preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BatchCodecRoute {
    /// JPEG 2000 Part 1 block coding.
    Classic,
    /// JPEG 2000 Part 15 high-throughput block coding.
    Htj2k,
}

/// Wavelet transform declared by the compressed syntax.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BatchWaveletTransform {
    /// Reversible integer 5/3 transform.
    Reversible53,
    /// Irreversible floating-point 9/7 transform.
    Irreversible97,
}

/// Metadata shared by every image in one homogeneous output group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchGroupInfo {
    /// Decoded width and height.
    pub dimensions: (u32, u32),
    /// Number and interpretation of output channels.
    pub color: PixelLayout,
    /// Alpha interpretation declared by JP2 channel definitions.
    pub alpha: BatchAlpha,
    /// Exact significant sample precision.
    pub precision: u8,
    /// Whether the codestream samples are signed.
    pub signed: bool,
    /// Native Rust/tensor integer type.
    pub sample_type: SampleType,
    /// Requested output channel ordering.
    pub layout: BatchLayout,
    /// Parsed color-space declaration.
    pub colorspace: Colorspace,
    /// Classic or high-throughput block coding.
    pub route: BatchCodecRoute,
    /// Reversible or irreversible wavelet transform.
    pub transform: BatchWaveletTransform,
    /// Compressed transfer syntax.
    pub transfer_syntax: CompressedTransferSyntax,
    /// Raw codestream or still-image wrapper shape.
    pub payload_kind: CompressedPayloadKind,
}

impl BatchGroupInfo {
    /// Classify native integer output from inspected source metadata and
    /// already validated output dimensions, without retaining encoded input
    /// or building packet/offset plans. Later codec validation can still fail.
    #[doc(hidden)]
    pub fn classify_native_output(
        support: &crate::J2kSupportInfo,
        dimensions: (u32, u32),
        options: BatchDecodeOptions,
    ) -> Result<Self, BatchItemError> {
        super::prepare::image::batch_group_info(support, dimensions, options)
    }

    /// Both admission and execution must select the same scratch layout. Gray8
    /// keeps its group-size-dependent choice of streamed rows or a parallel plan.
    pub(super) fn supports_prepared_native_output(&self) -> bool {
        self.transform == BatchWaveletTransform::Reversible53
            && matches!(
                (self.color, self.sample_type, self.precision),
                (PixelLayout::Rgb, SampleType::U8, 1..=8)
                    | (
                        PixelLayout::Gray | PixelLayout::Rgb,
                        SampleType::I16 | SampleType::U16,
                        9..=16
                    )
            )
    }

    /// Number of samples in one image in this group.
    #[must_use]
    pub fn samples_per_image(&self) -> Option<usize> {
        (self.dimensions.0 as usize)
            .checked_mul(self.dimensions.1 as usize)?
            .checked_mul(self.color.channels())
    }

    /// Bytes in one native sample represented by this group.
    pub(super) const fn sample_bytes(&self) -> Option<usize> {
        match self.sample_type {
            SampleType::U8 => Some(1),
            SampleType::U16 | SampleType::I16 => Some(2),
            _ => None,
        }
    }

    /// Bytes in the dense native output of `image_count` images.
    pub(super) fn output_bytes(&self, image_count: usize) -> Option<usize> {
        self.samples_per_image()?
            .checked_mul(image_count)?
            .checked_mul(self.sample_bytes()?)
    }

    /// Exact native integer pixel format represented by this group.
    ///
    /// `None` reports a newer color/sample contract or metadata that does not
    /// follow the fast-batch width and signedness rules.
    #[doc(hidden)]
    #[must_use]
    pub const fn native_pixel_format(&self) -> Option<PixelFormat> {
        if !matches!(
            (self.sample_type, self.precision, self.signed),
            (SampleType::U8, 1..=8, false)
                | (SampleType::U16, 9..=16, false)
                | (SampleType::I16, 1..=16, true)
        ) {
            return None;
        }
        match (self.color, self.sample_type) {
            (PixelLayout::Gray, SampleType::U8) => Some(PixelFormat::Gray8),
            (PixelLayout::Gray, SampleType::U16) => Some(PixelFormat::Gray16),
            (PixelLayout::Gray, SampleType::I16) => Some(PixelFormat::GrayI16),
            (PixelLayout::Rgb, SampleType::U8) => Some(PixelFormat::Rgb8),
            (PixelLayout::Rgb, SampleType::U16) => Some(PixelFormat::Rgb16),
            (PixelLayout::Rgb, SampleType::I16) => Some(PixelFormat::RgbI16),
            (PixelLayout::Rgba, SampleType::U8) => Some(PixelFormat::Rgba8),
            (PixelLayout::Rgba, SampleType::U16) => Some(PixelFormat::Rgba16),
            (PixelLayout::Rgba, SampleType::I16) => Some(PixelFormat::RgbaI16),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use j2k_core::{
        Colorspace, CompressedPayloadKind, CompressedTransferSyntax, PixelFormat, PixelLayout,
        SampleType,
    };

    use super::{BatchAlpha, BatchCodecRoute, BatchGroupInfo, BatchLayout, BatchWaveletTransform};

    fn group_info(
        color: PixelLayout,
        sample_type: SampleType,
        precision: u8,
        signed: bool,
    ) -> BatchGroupInfo {
        BatchGroupInfo {
            dimensions: (8, 8),
            color,
            alpha: if color == PixelLayout::Rgba {
                BatchAlpha::Straight
            } else {
                BatchAlpha::None
            },
            precision,
            signed,
            sample_type,
            layout: BatchLayout::Nchw,
            colorspace: if color == PixelLayout::Gray {
                Colorspace::Grayscale
            } else {
                Colorspace::SRgb
            },
            route: BatchCodecRoute::Htj2k,
            transform: BatchWaveletTransform::Reversible53,
            transfer_syntax: CompressedTransferSyntax::HtJpeg2000Lossless,
            payload_kind: CompressedPayloadKind::Jpeg2000Codestream,
        }
    }

    #[test]
    fn native_pixel_format_maps_every_representable_color_and_sample_type() {
        for (color, sample_type, precision, signed, expected) in [
            (
                PixelLayout::Gray,
                SampleType::U8,
                8,
                false,
                PixelFormat::Gray8,
            ),
            (
                PixelLayout::Gray,
                SampleType::U16,
                12,
                false,
                PixelFormat::Gray16,
            ),
            (
                PixelLayout::Gray,
                SampleType::I16,
                12,
                true,
                PixelFormat::GrayI16,
            ),
            (
                PixelLayout::Rgb,
                SampleType::U8,
                8,
                false,
                PixelFormat::Rgb8,
            ),
            (
                PixelLayout::Rgb,
                SampleType::U16,
                12,
                false,
                PixelFormat::Rgb16,
            ),
            (
                PixelLayout::Rgb,
                SampleType::I16,
                12,
                true,
                PixelFormat::RgbI16,
            ),
            (
                PixelLayout::Rgba,
                SampleType::U8,
                8,
                false,
                PixelFormat::Rgba8,
            ),
            (
                PixelLayout::Rgba,
                SampleType::U16,
                12,
                false,
                PixelFormat::Rgba16,
            ),
            (
                PixelLayout::Rgba,
                SampleType::I16,
                12,
                true,
                PixelFormat::RgbaI16,
            ),
        ] {
            assert_eq!(
                group_info(color, sample_type, precision, signed).native_pixel_format(),
                Some(expected)
            );
        }
    }

    #[test]
    fn native_pixel_format_rejects_inconsistent_sample_metadata() {
        for info in [
            group_info(PixelLayout::Gray, SampleType::U8, 0, false),
            group_info(PixelLayout::Gray, SampleType::U8, 9, false),
            group_info(PixelLayout::Gray, SampleType::U8, 8, true),
            group_info(PixelLayout::Rgb, SampleType::U16, 8, false),
            group_info(PixelLayout::Rgb, SampleType::U16, 17, false),
            group_info(PixelLayout::Rgba, SampleType::I16, 12, false),
            group_info(PixelLayout::Rgba, SampleType::I16, 17, true),
        ] {
            assert_eq!(info.native_pixel_format(), None);
        }
    }

    #[test]
    fn native_output_bytes_are_checked_once_from_group_metadata() {
        let mut info = group_info(PixelLayout::Rgb, SampleType::U16, 12, false);
        assert_eq!(info.output_bytes(3), Some(8 * 8 * 3 * 2 * 3));

        info.dimensions = (u32::MAX, u32::MAX);
        assert_eq!(info.output_bytes(usize::MAX), None);
    }
}
