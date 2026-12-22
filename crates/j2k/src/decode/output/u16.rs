// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sixteen-bit channel-layout conversion for native decoded samples.

use crate::backend::{ColorSpace, DecodedComponents as NativeDecodedComponents, Image, RawBitmap};
use crate::J2kError;
use core::ops::Range;
use j2k_core::{PixelFormat, Unsupported};

use super::u8::{
    component_sample_count, output_rows, sample_as_u8_depth8, validate_component_planes,
};
use super::IntegerGrayRows;

pub(in crate::decode) fn write_components_u16_output(
    components: &NativeDecodedComponents<'_>,
    out: &mut [u8],
    stride: usize,
    fmt: PixelFormat,
) -> Result<(), J2kError> {
    write_planes_u16(
        components.color_space(),
        components.has_alpha(),
        components.planes(),
        components.dimensions(),
        out,
        stride,
        fmt,
    )
}

/// Whether a region decode of `image` to `fmt` may stream its rows through
/// [`super::U16RowSink`]: they carry the samples `decode_native_region` packs (see
/// `Image::streamed_rows_native_precision`: every component has one
/// precision of at most 24 bits), which `U16Conversion` converts to the
/// bytes [`write_u16_output`] writes from those packed samples, and
/// `fmt` is a layout the image's color space maps to. Images that fail any
/// of these keep the native-bit-depth planes, with their output or error.
pub(in crate::decode) fn rows_match_native_u16(image: &Image<'_>, fmt: PixelFormat) -> bool {
    image.streamed_rows_native_precision().is_some()
        && matches!(
            (image.color_space(), image.has_alpha(), fmt),
            (ColorSpace::Gray, false, PixelFormat::Gray16)
                | (ColorSpace::RGB, _, PixelFormat::Rgb16 | PixelFormat::Rgba16)
        )
}

/// The bytes the planes route charges at least when it packs `image`'s
/// native samples for a 16-bit `fmt` (see [`super::planes_pack_floor`]),
/// when a region decode of `image` may stream its rows to `fmt` instead
/// (see [`rows_match_native_u16`]).
pub(in crate::decode) fn u16_rows_pack_floor(image: &Image<'_>, fmt: PixelFormat) -> Option<usize> {
    let precision = image.streamed_rows_native_precision()?;
    rows_match_native_u16(image, fmt)
        .then(|| super::planes_pack_floor(image, usize::from(precision).div_ceil(8)))
}

/// Whether a 16-bit region decode of `roi` of `image` to `fmt` streams its
/// rows (see [`rows_match_native_u16`] and [`super::region_rows_preferred`])
/// rather than packing the region's native samples.
pub(in crate::decode) fn region_rows_preferred_u16(
    image: &Image<'_>,
    fmt: PixelFormat,
    roi: j2k_core::Rect,
) -> bool {
    image
        .streamed_rows_native_precision()
        .is_some_and(|precision| {
            rows_match_native_u16(image, fmt)
                && super::region_rows_preferred(image, roi, usize::from(precision).div_ceil(8))
        })
}

/// Write `planes`, each `dims` in size, to `out` from its first byte.
pub(super) fn write_planes_u16(
    color_space: &ColorSpace,
    has_alpha: bool,
    planes: &[j2k_native::ComponentPlane<'_>],
    dims: (u32, u32),
    out: &mut [u8],
    stride: usize,
    fmt: PixelFormat,
) -> Result<(), J2kError> {
    let rows = 0..dims.1 as usize;
    write_plane_rows_u16(color_space, has_alpha, planes, dims, rows, out, stride, fmt)
}

/// Write rows `rows` of `planes`, each `dims` in size, to `out` from its
/// first byte, as [`write_planes_u16`] writes those rows of whole planes.
#[expect(
    clippy::too_many_arguments,
    reason = "the row-range writer keeps the planes' layout, the rows and the output layout explicit"
)]
pub(in crate::decode) fn write_plane_rows_u16(
    color_space: &ColorSpace,
    has_alpha: bool,
    planes: &[j2k_native::ComponentPlane<'_>],
    dims: (u32, u32),
    rows: Range<usize>,
    out: &mut [u8],
    stride: usize,
    fmt: PixelFormat,
) -> Result<(), J2kError> {
    let expected_samples = component_sample_count(dims)?;
    let width = dims.0 as usize;
    if rows.start > rows.end || rows.end > dims.1 as usize {
        return Err(J2kError::internal_backend(
            "component rows outside their planes",
        ));
    }
    match (color_space, has_alpha, planes.len(), fmt) {
        (ColorSpace::Gray, false, 1, PixelFormat::Gray16) => {
            validate_component_planes(&planes[..1], expected_samples)?;
            write_component_rows_u16(&planes[0], out, stride, width, rows);
            Ok(())
        }
        (ColorSpace::RGB, false, 3, PixelFormat::Rgb16)
        | (ColorSpace::RGB, true, 4, PixelFormat::Rgb16) => {
            validate_component_planes(&planes[..3], expected_samples)?;
            write_rgb_component_rows_u16(planes, out, stride, width, rows);
            Ok(())
        }
        (ColorSpace::RGB, false, 3, PixelFormat::Rgba16) => {
            validate_component_planes(&planes[..3], expected_samples)?;
            write_rgba_component_rows_u16(planes, out, stride, width, rows, true);
            Ok(())
        }
        (ColorSpace::RGB, true, 4, PixelFormat::Rgba16) => {
            validate_component_planes(&planes[..4], expected_samples)?;
            write_rgba_component_rows_u16(planes, out, stride, width, rows, false);
            Ok(())
        }
        _ => Err(Unsupported {
            what: "backend color space cannot be mapped to requested 16-bit pixel format",
        }
        .into()),
    }
}

/// Rows `rows` of `plane`, `width` samples each, written from the first row
/// of `out` on, at the CPU's SIMD level, as the conversion rounds every
/// sample (see [`j2k_native::at_simd_level`]).
fn write_component_rows_u16(
    plane: &j2k_native::ComponentPlane<'_>,
    out: &mut [u8],
    stride: usize,
    width: usize,
    rows: Range<usize>,
) {
    let conversion = U16Conversion::new(plane.bit_depth(), plane.signed());
    j2k_native::at_simd_level(
        #[inline(always)]
        || {
            for (index, y) in rows.enumerate() {
                conversion.visit(ChannelWriter {
                    src: &plane.samples()[y * width..(y + 1) * width],
                    dst: &mut out[index * stride..index * stride + width * 2],
                    channels: 1,
                    channel: 0,
                });
            }
        },
    );
}

fn write_rgb_component_rows_u16(
    planes: &[j2k_native::ComponentPlane<'_>],
    out: &mut [u8],
    stride: usize,
    width: usize,
    rows: Range<usize>,
) {
    write_color_component_rows_u16(planes, out, stride, width, rows, 3, false);
}

fn write_rgba_component_rows_u16(
    planes: &[j2k_native::ComponentPlane<'_>],
    out: &mut [u8],
    stride: usize,
    width: usize,
    rows: Range<usize>,
    synthesize_alpha: bool,
) {
    write_color_component_rows_u16(planes, out, stride, width, rows, 4, synthesize_alpha);
}

fn write_color_component_rows_u16(
    planes: &[j2k_native::ComponentPlane<'_>],
    out: &mut [u8],
    stride: usize,
    width: usize,
    rows: Range<usize>,
    output_channels: usize,
    synthesize_alpha: bool,
) {
    let color = [0, 1, 2]
        .map(|channel| U16Conversion::new(planes[channel].bit_depth(), planes[channel].signed()));
    let fused = color[1] == color[0] && color[2] == color[0];
    let alpha = (output_channels == 4 && !synthesize_alpha)
        .then(|| U16Conversion::new(planes[3].bit_depth(), planes[3].signed()));
    let opaque = opaque_alpha_u16(
        usize::from(planes[0].bit_depth()).div_ceil(8),
        planes[0].bit_depth(),
    )
    .to_le_bytes();
    // At the CPU's SIMD level, as the conversions round every sample (see
    // `j2k_native::at_simd_level`).
    j2k_native::at_simd_level(
        #[inline(always)]
        || {
            for (index, y) in rows.enumerate() {
                let row = y * width..(y + 1) * width;
                let destination =
                    &mut out[index * stride..index * stride + width * output_channels * 2];
                if fused {
                    color[0].visit(PixelWriter {
                        src: [0, 1, 2].map(|channel| &planes[channel].samples()[row.clone()]),
                        dst: destination,
                        channels: output_channels,
                    });
                } else {
                    for (channel, conversion) in color.iter().enumerate() {
                        conversion.visit(ChannelWriter {
                            src: &planes[channel].samples()[row.clone()],
                            dst: destination,
                            channels: output_channels,
                            channel,
                        });
                    }
                }
                match &alpha {
                    Some(conversion) => conversion.visit(ChannelWriter {
                        src: &planes[3].samples()[row],
                        dst: destination,
                        channels: 4,
                        channel: 3,
                    }),
                    None if output_channels == 4 => {
                        for pixel in destination.as_chunks_mut::<8>().0 {
                            pixel[6..8].copy_from_slice(&opaque);
                        }
                    }
                    None => {}
                }
            }
        },
    );
}

/// How [`U16Conversion`] turns a rounded sample into its output. Every kind
/// rounds and clamps through [`j2k_native::round_clamped_native`], whose low
/// bits hold the clamped value's two's complement, so a signed component
/// differs from an unsigned one of the same kind only in its bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum U16Kind {
    /// Unsigned 8 bits: the byte times 257, which is its widened value.
    Byte,
    /// Unsigned components of fewer than 8 bits: the byte's widened value
    /// from the table.
    Table,
    /// Signed components, unsigned ones of 9 to 16 bits, and deeper
    /// components clamped to 16: the low 16 bits.
    Wide,
}

/// Converts the decoded samples of one component of `bit_depth` bits to
/// 16-bit output: rounded, clamped to the component's signed or unsigned
/// range, and to 16 bits past 16 (two's complement when signed), and, for
/// at most 8 unsigned bits, clamped to a byte and widened across the 16-bit
/// range as [`write_u16_output`] widens native 8-bit samples. The choices
/// are made once per plane.
#[derive(Debug, PartialEq)]
struct U16Conversion {
    kind: U16Kind,
    /// The component's range, or the byte's for at most 8 unsigned bits.
    bounds: (f32, f32),
    /// The widened value of each byte for the table kinds.
    widened: [u16; 256],
}

impl U16Conversion {
    fn new(bit_depth: u8, signed: bool) -> Self {
        if bit_depth <= 8 && !signed {
            // Unsigned samples clamp to a byte, not to their own range, and
            // the table widens every byte.
            let kind = if bit_depth == 8 {
                U16Kind::Byte
            } else {
                U16Kind::Table
            };
            return Self {
                kind,
                bounds: (0.0, f32::from(u8::MAX)),
                widened: widened_u8_samples(bit_depth),
            };
        }
        let bounds = if signed {
            j2k_native::signed_native_bounds(bit_depth)
        } else {
            (0.0, j2k_native::unsigned_native_max(bit_depth))
        };
        Self {
            kind: U16Kind::Wide,
            bounds,
            widened: [0; 256],
        }
    }

    /// Hand `writer` this conversion as a closure of its kind.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "decoded samples are rounded and clamped to the component's declared integer representation; the chosen conversion is inlined into the writer so each kind compiles to its own fixed-size pixel loop"
    )]
    #[inline(always)]
    fn visit(&self, writer: impl U16Writer) {
        let (min, max) = self.bounds;
        let widened = &self.widened;
        match self.kind {
            U16Kind::Byte => writer.write(
                #[inline(always)]
                |sample: f32| u16::from(sample_as_u8_depth8(sample)) * 257,
            ),
            U16Kind::Table => writer.write(
                #[inline(always)]
                |sample: f32| {
                    widened[usize::from(j2k_native::round_clamped_native(sample, min, max) as u8)]
                },
            ),
            U16Kind::Wide => writer.write(
                #[inline(always)]
                |sample: f32| j2k_native::round_clamped_native(sample, min, max) as u16,
            ),
        }
    }
}

impl U16Conversion {
    /// [`Self::visit`] for integer samples to which `addend` is still to be
    /// added: each sample plus `addend`, clamped to the bounds, maps as the
    /// same sample in `f32` rounds and clamps, so the output is the same.
    /// The sample is clamped before the addition, which then can't
    /// overflow.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::inline_always,
        reason = "the clamped value lies within the component's 16-bit range, whose low bits are kept; inlined into the integer writer's loop"
    )]
    #[inline(always)]
    fn visit_integers(&self, addend: i32, writer: impl U16IntegerWriter) {
        let (min, max) = integer_bounds(self.bounds);
        let low = i64::from(min) - i64::from(addend);
        let high = i64::from(max) - i64::from(addend);
        let saturate = |bound: i64| bound.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let (low, high) = (saturate(low), saturate(high));
        let clamp = |sample: i32| sample.clamp(low, high).wrapping_add(addend);
        let widened = &self.widened;
        match self.kind {
            U16Kind::Byte => writer.write(
                #[inline(always)]
                |sample: i32| (clamp(sample) as u16) * 257,
            ),
            U16Kind::Table => writer.write(
                #[inline(always)]
                |sample: i32| widened[clamp(sample) as u8 as usize],
            ),
            U16Kind::Wide => writer.write(
                #[inline(always)]
                |sample: i32| clamp(sample) as u16,
            ),
        }
    }
}

/// The `f32` bounds of a [`U16Conversion`], integers of at most 16 bits,
/// as integers.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the bounds are integers of at most 16 bits"
)]
fn integer_bounds((min, max): (f32, f32)) -> (i32, i32) {
    (min as i32, max as i32)
}

/// Writes rows of integer samples with a [`U16Conversion`]'s closure.
trait U16IntegerWriter {
    fn write(self, convert: impl Fn(i32) -> u16);
}

/// One component's integer samples into a row of 16-bit gray pixels.
struct GrayIntegerWriter<'s, 'd> {
    src: &'s [i32],
    dst: &'d mut [u8],
}

impl U16IntegerWriter for GrayIntegerWriter<'_, '_> {
    #[expect(
        clippy::inline_always,
        reason = "the conversion closure is inlined into the pixel loop it runs in"
    )]
    #[inline(always)]
    fn write(self, convert: impl Fn(i32) -> u16) {
        for (pixel, &sample) in self.dst.as_chunks_mut::<2>().0.iter_mut().zip(self.src) {
            *pixel = convert(sample).to_le_bytes();
        }
    }
}

/// Write one gray component's integer `rows` to `out` from its first byte
/// as Gray16, as [`write_planes_u16`] writes the same samples in `f32`.
pub(super) fn write_integer_gray_rows_u16(
    rows: IntegerGrayRows<'_>,
    out: &mut [u8],
    stride: usize,
) -> Result<(), J2kError> {
    let conversion = U16Conversion::new(rows.bit_depth, rows.signed);
    j2k_native::at_simd_level(
        #[inline(always)]
        || {
            rows.for_each_row(
                out,
                stride,
                2,
                #[inline(always)]
                |src, dst| {
                    conversion.visit_integers(rows.addend, GrayIntegerWriter { src, dst });
                },
            )
        },
    )
}

/// Writes rows of samples with a [`U16Conversion`]'s closure.
trait U16Writer {
    fn write(self, convert: impl Fn(f32) -> u16);
}

/// One component's samples into one channel of interleaved pixels.
struct ChannelWriter<'s, 'd> {
    src: &'s [f32],
    dst: &'d mut [u8],
    channels: usize,
    channel: usize,
}

impl U16Writer for ChannelWriter<'_, '_> {
    #[expect(
        clippy::inline_always,
        reason = "the conversion closure is inlined into the fixed-size pixel loop it runs in"
    )]
    #[inline(always)]
    fn write(self, convert: impl Fn(f32) -> u16) {
        let Self {
            src,
            dst,
            channels,
            channel,
        } = self;
        // Whole pixels of a constant size, which the compiler vectorizes.
        match channels {
            1 => write_channel::<2>(src, dst, channel, convert),
            3 => write_channel::<6>(src, dst, channel, convert),
            _ => write_channel::<8>(src, dst, channel, convert),
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "the conversion closure is inlined into the fixed-size pixel loop it runs in"
)]
#[inline(always)]
fn write_channel<const PIXEL: usize>(
    src: &[f32],
    dst: &mut [u8],
    channel: usize,
    convert: impl Fn(f32) -> u16,
) {
    for (pixel, &sample) in dst.as_chunks_mut::<PIXEL>().0.iter_mut().zip(src) {
        pixel[channel * 2..channel * 2 + 2].copy_from_slice(&convert(sample).to_le_bytes());
    }
}

/// Three components' samples into the first three channels of interleaved
/// pixels, one pixel at a time.
struct PixelWriter<'s, 'd> {
    src: [&'s [f32]; 3],
    dst: &'d mut [u8],
    channels: usize,
}

impl U16Writer for PixelWriter<'_, '_> {
    #[expect(
        clippy::inline_always,
        reason = "the conversion closure is inlined into the fixed-size pixel loop it runs in"
    )]
    #[inline(always)]
    fn write(self, convert: impl Fn(f32) -> u16) {
        let Self { src, dst, channels } = self;
        match channels {
            3 => write_pixels::<6>(src, dst, convert),
            _ => write_pixels::<8>(src, dst, convert),
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "the conversion closure is inlined into the fixed-size pixel loop it runs in"
)]
#[inline(always)]
fn write_pixels<const PIXEL: usize>(
    [red, green, blue]: [&[f32]; 3],
    dst: &mut [u8],
    convert: impl Fn(f32) -> u16,
) {
    let samples = red.iter().zip(green).zip(blue);
    for (pixel, ((&red, &green), &blue)) in dst.as_chunks_mut::<PIXEL>().0.iter_mut().zip(samples) {
        pixel[..2].copy_from_slice(&convert(red).to_le_bytes());
        pixel[2..4].copy_from_slice(&convert(green).to_le_bytes());
        pixel[4..6].copy_from_slice(&convert(blue).to_le_bytes());
    }
}

pub(in crate::decode) fn write_u16_output(
    color_space: &ColorSpace,
    has_alpha: bool,
    raw: &RawBitmap,
    out: &mut [u8],
    stride: usize,
    fmt: PixelFormat,
) -> Result<(), J2kError> {
    let rows = 0..raw.height as usize;
    write_u16_output_rows(color_space, has_alpha, raw, rows, out, stride, fmt)
}

/// Write rows `rows` of `raw` to `out` from its first row, as
/// [`write_u16_output`] writes those rows of the whole bitmap.
pub(in crate::decode) fn write_u16_output_rows(
    color_space: &ColorSpace,
    has_alpha: bool,
    raw: &RawBitmap,
    rows: Range<usize>,
    out: &mut [u8],
    stride: usize,
    fmt: PixelFormat,
) -> Result<(), J2kError> {
    let width = raw.width as usize;
    if rows.start > rows.end || rows.end > raw.height as usize {
        return Err(J2kError::internal_backend("bitmap rows outside the bitmap"));
    }
    let height = rows.len();
    let row_bytes = width
        .checked_mul(usize::from(raw.num_components))
        .and_then(|samples| samples.checked_mul(usize::from(raw.bytes_per_sample)))
        .ok_or(J2kError::DimensionOverflow {
            width: raw.width,
            height: raw.height,
        })?;
    let data = raw
        .data
        .get(rows.start * row_bytes..rows.end * row_bytes)
        .ok_or_else(|| J2kError::internal_backend("bitmap shorter than its rows"))?;
    let signed = channel_signedness(raw);
    match (color_space, has_alpha, raw.num_components, fmt) {
        (ColorSpace::RGB, false, 3, PixelFormat::Rgb16) => {
            convert_or_copy_u16(
                data,
                raw.bytes_per_sample,
                raw.bit_depth,
                &signed[..3],
                out,
                stride,
                (width, height),
            );
            Ok(())
        }
        (ColorSpace::RGB, true, 4, PixelFormat::Rgb16) => {
            write_u16_channel_rows(U16ChannelRows {
                src: data,
                bytes_per_sample: raw.bytes_per_sample,
                bit_depth: raw.bit_depth,
                signed,
                source_channels: 4,
                layout: U16ChannelLayout::Drop,
                out,
                stride,
                dims: (width, height),
            });
            Ok(())
        }
        (ColorSpace::RGB, false, 3, PixelFormat::Rgba16) => {
            write_u16_channel_rows(U16ChannelRows {
                src: data,
                bytes_per_sample: raw.bytes_per_sample,
                bit_depth: raw.bit_depth,
                signed,
                source_channels: 3,
                layout: U16ChannelLayout::Synthesize,
                out,
                stride,
                dims: (width, height),
            });
            Ok(())
        }
        (ColorSpace::RGB, true, 4, PixelFormat::Rgba16) => {
            write_u16_channel_rows(U16ChannelRows {
                src: data,
                bytes_per_sample: raw.bytes_per_sample,
                bit_depth: raw.bit_depth,
                signed,
                source_channels: 4,
                layout: U16ChannelLayout::Preserve,
                out,
                stride,
                dims: (width, height),
            });
            Ok(())
        }
        (ColorSpace::Gray, false, 1, PixelFormat::Gray16) => {
            convert_or_copy_u16(
                data,
                raw.bytes_per_sample,
                raw.bit_depth,
                &signed[..1],
                out,
                stride,
                (width, height),
            );
            Ok(())
        }
        _ => Err(Unsupported {
            what: "backend color space cannot be mapped to requested 16-bit pixel format",
        }
        .into()),
    }
}

#[derive(Debug, Clone, Copy)]
enum U16ChannelLayout {
    Drop,
    Synthesize,
    Preserve,
}

struct U16ChannelRows<'src, 'out> {
    src: &'src [u8],
    bytes_per_sample: u8,
    bit_depth: u8,
    /// Whether each source channel is signed.
    signed: [bool; 4],
    source_channels: usize,
    layout: U16ChannelLayout,
    out: &'out mut [u8],
    stride: usize,
    dims: (usize, usize),
}

fn write_u16_channel_rows(job: U16ChannelRows<'_, '_>) {
    let U16ChannelRows {
        src,
        bytes_per_sample,
        bit_depth,
        signed,
        source_channels,
        layout,
        out,
        stride,
        dims,
    } = job;
    let (width, height) = dims;
    let dst_channels = match layout {
        U16ChannelLayout::Drop => 3,
        U16ChannelLayout::Synthesize | U16ChannelLayout::Preserve => 4,
    };
    let bytes_per_sample = usize::from(bytes_per_sample);
    let src_row_bytes = width * source_channels * bytes_per_sample;
    let dst_row_bytes = width * dst_channels * 2;
    let alpha = opaque_alpha_u16(bytes_per_sample, bit_depth);
    let widened = widened_u8_samples(bit_depth);

    let dst_rows = output_rows(out, stride, dst_row_bytes, height);
    for (src_row, dst_row) in src.chunks_exact(src_row_bytes).zip(dst_rows) {
        for x in 0..width {
            let src_pixel = &src_row[x * source_channels * bytes_per_sample..];
            let dst_pixel = &mut dst_row[x * dst_channels * 2..(x + 1) * dst_channels * 2];
            for channel in 0..3 {
                let sample = output_u16_sample(
                    src_pixel,
                    channel,
                    bytes_per_sample,
                    signed[channel],
                    &widened,
                );
                dst_pixel[channel * 2..channel * 2 + 2].copy_from_slice(&sample.to_le_bytes());
            }
            match layout {
                U16ChannelLayout::Drop => {}
                U16ChannelLayout::Synthesize => {
                    dst_pixel[6..8].copy_from_slice(&alpha.to_le_bytes());
                }
                U16ChannelLayout::Preserve => {
                    let sample =
                        output_u16_sample(src_pixel, 3, bytes_per_sample, signed[3], &widened);
                    dst_pixel[6..8].copy_from_slice(&sample.to_le_bytes());
                }
            }
        }
    }
}

fn opaque_alpha_u16(bytes_per_sample: usize, bit_depth: u8) -> u16 {
    if bytes_per_sample == 1 {
        u16::MAX
    } else {
        u16::try_from(((1_u32 << bit_depth.min(16)) - 1).max(1)).unwrap_or(u16::MAX)
    }
}

/// Whether each channel of `raw`'s pixels is signed (the first four).
fn channel_signedness(raw: &RawBitmap) -> [bool; 4] {
    core::array::from_fn(|channel| {
        raw.component_signed
            .get(channel)
            .copied()
            .unwrap_or(raw.signed)
    })
}

/// `widened` is [`widened_u8_samples`] of the samples' bit depth.
fn output_u16_sample(
    src_pixel: &[u8],
    channel: usize,
    bytes_per_sample: usize,
    signed: bool,
    widened: &[u16; 256],
) -> u16 {
    let offset = channel * bytes_per_sample;
    match bytes_per_sample {
        1 => byte_sample_as_u16(src_pixel[offset], signed, widened),
        2 => u16::from_le_bytes([src_pixel[offset], src_pixel[offset + 1]]),
        _ => clamped_wide_sample(&src_pixel[offset..offset + bytes_per_sample], signed),
    }
}

/// The 16-bit output of a native sample of more than two little-endian
/// bytes, from an image deeper than 16 bits: its value clamped to the
/// 16-bit range, as two's complement when `signed`. This is what
/// [`U16Conversion`] writes for the sample's decoded value, and what scaled
/// decodes, which convert component planes, always wrote.
fn clamped_wide_sample(bytes: &[u8], signed: bool) -> u16 {
    let len = bytes.len().min(8);
    let mut le = [0_u8; 8];
    le[..len].copy_from_slice(&bytes[..len]);
    if signed {
        // Sign-extend from the sample's top byte.
        let unused = 64 - 8 * len;
        let value = (i64::from_le_bytes(le) << unused) >> unused;
        let clamped = value.clamp(i64::from(i16::MIN), i64::from(i16::MAX));
        return u16::from_le_bytes(i16::try_from(clamped).unwrap_or(i16::MAX).to_le_bytes());
    }
    u16::try_from(u64::from_le_bytes(le)).unwrap_or(u16::MAX)
}

/// The 16-bit output of a one-byte native sample: a signed sample's value
/// as 16-bit two's complement, as [`U16Conversion`] writes it, and an
/// unsigned one widened across the 16-bit range by `widened` (see
/// [`widened_u8_samples`]).
fn byte_sample_as_u16(sample: u8, signed: bool, widened: &[u16; 256]) -> u16 {
    if signed {
        return u16::from_le_bytes(i16::from(i8::from_le_bytes([sample])).to_le_bytes());
    }
    widened[usize::from(sample)]
}

fn widen_u8_sample_to_u16(sample: u8, bit_depth: u8) -> u16 {
    let max_value = ((1_u32 << bit_depth.min(16)) - 1).max(1);
    u16::try_from((u32::from(sample) * u32::from(u16::MAX) + (max_value / 2)) / max_value)
        .unwrap_or(u16::MAX)
}

/// [`widen_u8_sample_to_u16`] of every byte at `bit_depth`, so that a
/// conversion looks each sample up instead of dividing.
fn widened_u8_samples(bit_depth: u8) -> [u16; 256] {
    core::array::from_fn(|byte| {
        widen_u8_sample_to_u16(u8::try_from(byte).unwrap_or(u8::MAX), bit_depth)
    })
}

/// `signed` holds whether each of the pixels' channels is signed.
fn convert_or_copy_u16(
    src: &[u8],
    bytes_per_sample: u8,
    bit_depth: u8,
    signed: &[bool],
    out: &mut [u8],
    stride: usize,
    dims: (usize, usize),
) {
    let (width, height) = dims;
    let channels = signed.len();
    let dst_row_bytes = width * channels * 2;
    let src_row_bytes = width * channels * usize::from(bytes_per_sample);
    let widened = widened_u8_samples(bit_depth);
    let dst_rows = output_rows(out, stride, dst_row_bytes, height);
    for (src_row, dst_row) in src.chunks_exact(src_row_bytes).zip(dst_rows) {
        if bytes_per_sample == 2 {
            dst_row.copy_from_slice(src_row);
            continue;
        }
        if bytes_per_sample > 2 {
            let samples = src_row.chunks_exact(usize::from(bytes_per_sample));
            for (index, (sample, dst_sample)) in
                samples.zip(dst_row.as_chunks_mut::<2>().0).enumerate()
            {
                *dst_sample = clamped_wide_sample(sample, signed[index % channels]).to_le_bytes();
            }
            continue;
        }
        if signed.contains(&true) {
            for (index, (sample, dst_sample)) in src_row
                .iter()
                .zip(dst_row.as_chunks_mut::<2>().0)
                .enumerate()
            {
                *dst_sample =
                    byte_sample_as_u16(*sample, signed[index % channels], &widened).to_le_bytes();
            }
            continue;
        }
        for (sample, dst_sample) in src_row.iter().zip(dst_row.as_chunks_mut::<2>().0) {
            *dst_sample = widened[usize::from(*sample)].to_le_bytes();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::u8::write_integer_gray_rows_u8;
    use super::{
        clamped_wide_sample, convert_or_copy_u16, opaque_alpha_u16, widen_u8_sample_to_u16,
        write_integer_gray_rows_u16, ChannelWriter, IntegerGrayRows, PixelWriter, U16Conversion,
    };

    /// The per-sample conversion the component-plane writers used before
    /// they converted a plane at a time.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "decoded samples are rounded and clamped to the component's declared integer representation"
    )]
    fn component_sample_as_u16(sample: f32, bit_depth: u8, signed: bool) -> u16 {
        let rounded = sample.round();
        if signed {
            let magnitude_bits = u32::from(bit_depth.min(16).saturating_sub(1));
            let min = i16::try_from(-(1_i32 << magnitude_bits)).unwrap_or(i16::MIN);
            let max = i16::try_from((1_i32 << magnitude_bits) - 1).unwrap_or(i16::MAX);
            return (rounded.clamp(f32::from(min), f32::from(max)) as i16) as u16;
        }
        if bit_depth <= 8 {
            return widen_u8_sample_to_u16(rounded.clamp(0.0, f32::from(u8::MAX)) as u8, bit_depth);
        }
        let max = u16::try_from((1_u32 << u32::from(bit_depth.min(16))) - 1).unwrap_or(u16::MAX);
        rounded.clamp(0.0, f32::from(max)) as u16
    }

    #[test]
    #[expect(clippy::cast_precision_loss, reason = "test values fit f32 exactly")]
    fn plane_conversion_matches_the_sample_conversion() {
        let mut samples = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            1.0e9,
            -1.0e9,
        ];
        for value in -70_000_i32..70_000 {
            for offset in [-0.5, 0.0, 0.25, 0.5] {
                samples.push(value as f32 + offset);
            }
        }
        for bit_depth in 1..=16 {
            for signed in [false, true] {
                let conversion = U16Conversion::new(bit_depth, signed);
                let mut out = vec![0; samples.len() * 2];
                conversion.visit(ChannelWriter {
                    src: &samples,
                    dst: &mut out,
                    channels: 1,
                    channel: 0,
                });
                let mut pixels = vec![0; samples.len() * 8];
                conversion.visit(PixelWriter {
                    src: [&samples; 3],
                    dst: &mut pixels,
                    channels: 4,
                });
                for (pixel, sample) in pixels.as_chunks::<8>().0.iter().zip(out.as_chunks::<2>().0)
                {
                    assert_eq!(
                        pixel[..6],
                        [*sample; 3].concat(),
                        "{bit_depth} bits, signed {signed}"
                    );
                }
                for (sample, bytes) in samples.iter().zip(out.as_chunks::<2>().0) {
                    assert_eq!(
                        u16::from_le_bytes(*bytes),
                        component_sample_as_u16(*sample, bit_depth, signed),
                        "{sample} at {bit_depth} bits, signed {signed}"
                    );
                }
            }
        }
    }

    #[test]
    #[expect(clippy::cast_precision_loss, reason = "test values fit f32 exactly")]
    fn deep_native_samples_convert_as_their_decoded_values_do() {
        for bit_depth in 17..=24_u8 {
            for signed in [false, true] {
                let (min, max) = if signed {
                    (-(1_i64 << (bit_depth - 1)), (1_i64 << (bit_depth - 1)) - 1)
                } else {
                    (0, (1_i64 << bit_depth) - 1)
                };
                let edges = [-32_769, -32_768, -1, 0, 1, 32_767, 32_768, 65_535, 65_536];
                let values: Vec<i64> = (min..=max)
                    .step_by(997)
                    .chain([min, max])
                    .chain(
                        edges
                            .into_iter()
                            .filter(|value| (min..=max).contains(value)),
                    )
                    .collect();
                let samples: Vec<f32> = values.iter().map(|value| *value as f32).collect();
                let mut expected = vec![0; samples.len() * 2];
                U16Conversion::new(bit_depth, signed).visit(ChannelWriter {
                    src: &samples,
                    dst: &mut expected,
                    channels: 1,
                    channel: 0,
                });
                // Native samples as `decode_native` packs them: three
                // little-endian bytes, two's complement when signed.
                let native: Vec<u8> = values
                    .iter()
                    .flat_map(|value| {
                        let bytes = value.to_le_bytes();
                        [bytes[0], bytes[1], bytes[2]]
                    })
                    .collect();
                let stride = samples.len() * 2;
                let mut out = vec![0; stride];
                convert_or_copy_u16(
                    &native,
                    3,
                    bit_depth,
                    &[signed],
                    &mut out,
                    stride,
                    (samples.len(), 1),
                );
                assert_eq!(out, expected, "{bit_depth} bits, signed {signed}");
                for (sample, bytes) in samples.iter().zip(out.as_chunks::<2>().0) {
                    assert_eq!(
                        u16::from_le_bytes(*bytes),
                        component_sample_as_u16(*sample, bit_depth, signed),
                        "{sample} at {bit_depth} bits, signed {signed}"
                    );
                }
            }
        }
    }

    /// One-byte native samples, as `decode_native` packs components of at
    /// most 8 bits (two's complement when signed), convert as their decoded
    /// values do: a signed one keeps its value as 16-bit two's complement.
    #[test]
    fn narrow_native_samples_convert_as_their_decoded_values_do() {
        for bit_depth in 1..=8_u8 {
            for signed in [false, true] {
                let (min, max) = if signed {
                    (-(1_i16 << (bit_depth - 1)), (1_i16 << (bit_depth - 1)) - 1)
                } else {
                    (0, (1_i16 << bit_depth) - 1)
                };
                let values: Vec<i16> = (min..=max).collect();
                let samples: Vec<f32> = values.iter().map(|value| f32::from(*value)).collect();
                let native: Vec<u8> = values.iter().map(|value| value.to_le_bytes()[0]).collect();
                let mut expected = vec![0; samples.len() * 2];
                U16Conversion::new(bit_depth, signed).visit(ChannelWriter {
                    src: &samples,
                    dst: &mut expected,
                    channels: 1,
                    channel: 0,
                });
                let stride = samples.len() * 2;
                let mut out = vec![0; stride];
                convert_or_copy_u16(
                    &native,
                    1,
                    bit_depth,
                    &[signed],
                    &mut out,
                    stride,
                    (samples.len(), 1),
                );
                assert_eq!(out, expected, "{bit_depth} bits, signed {signed}");
                if signed {
                    let decoded: Vec<i16> = out
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|bytes| i16::from_le_bytes(*bytes))
                        .collect();
                    assert_eq!(decoded, values, "{bit_depth} bits keep their values");
                }
            }
        }
    }

    #[test]
    fn samples_wider_than_three_bytes_clamp_to_sixteen_bits() {
        assert_eq!(clamped_wide_sample(&(-5_i32).to_le_bytes(), true), 0xfffb);
        assert_eq!(
            clamped_wide_sample(&(-70_000_i32).to_le_bytes(), true),
            0x8000
        );
        assert_eq!(clamped_wide_sample(&70_000_i32.to_le_bytes(), true), 0x7fff);
        assert_eq!(clamped_wide_sample(&1234_u32.to_le_bytes(), false), 1234);
        assert_eq!(
            clamped_wide_sample(&(1_u64 << 36).to_le_bytes()[..5], false),
            u16::MAX
        );
        assert_eq!(clamped_wide_sample(&i64::MIN.to_le_bytes(), true), 0x8000);
        assert_eq!(
            clamped_wide_sample(&u64::MAX.to_le_bytes(), false),
            u16::MAX
        );
    }

    #[test]
    fn eight_bit_samples_widen_across_the_complete_u16_domain() {
        assert_eq!(widen_u8_sample_to_u16(0, 8), 0);
        assert_eq!(widen_u8_sample_to_u16(u8::MAX, 8), u16::MAX);
    }

    #[test]
    fn synthesized_alpha_matches_native_sample_storage() {
        assert_eq!(opaque_alpha_u16(1, 8), u16::MAX);
        assert_eq!(opaque_alpha_u16(2, 12), 0x0fff);
        assert_eq!(opaque_alpha_u16(2, 16), u16::MAX);
        assert_eq!(opaque_alpha_u16(3, 20), u16::MAX);
    }

    /// Integer samples around every edge a conversion clamps at, and past
    /// the `f32` range.
    fn integer_samples(bit_depth: u8) -> Vec<i32> {
        let edge = 1_i64 << bit_depth.min(30);
        let mut samples: Vec<i32> = [
            i64::from(i32::MIN),
            i64::from(i32::MIN) + 1,
            i64::from(i32::MAX),
            -(1 << 24) - 3,
            (1 << 24) + 3,
            -70_000,
            70_000,
        ]
        .into_iter()
        .chain((-2 * edge - 3..=-2 * edge + 3).step_by(1))
        .chain((-edge - 300..=edge + 300).step_by(usize::try_from(edge / 64).unwrap_or(1).max(1)))
        .chain(-300..=300)
        .chain((edge - 300..=edge + 300).step_by(1))
        .chain((2 * edge - 3..=2 * edge + 3).step_by(1))
        .filter_map(|value| i32::try_from(value).ok())
        .collect();
        samples.sort_unstable();
        samples.dedup();
        samples
    }

    /// Integer rows convert to the bytes the `f32` conversion writes for
    /// the values the decoder hands it: each sample rounded to `f32`, its
    /// level shift added.
    #[test]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the reference rounds as the decoder rounds"
    )]
    fn integer_gray_rows_convert_as_their_f32_values_do() {
        for bit_depth in 1..=24_u8 {
            for signed in [false, true] {
                let samples = integer_samples(bit_depth);
                let shift = if signed { 0 } else { 1_i32 << (bit_depth - 1) };
                for addend in [shift, 0, -7, 1 << 20] {
                    let values: Vec<f32> = samples
                        .iter()
                        .map(|&sample| sample as f32 + addend as f32)
                        .collect();
                    let conversion = U16Conversion::new(bit_depth, signed);
                    let mut expected = vec![0; samples.len() * 2];
                    conversion.visit(ChannelWriter {
                        src: &values,
                        dst: &mut expected,
                        channels: 1,
                        channel: 0,
                    });
                    let mut expected8 = vec![0; samples.len()];
                    for (byte, &value) in expected8.iter_mut().zip(&values) {
                        *byte = j2k_native::sample_as_u8_native(value, bit_depth);
                    }
                    let rows = IntegerGrayRows {
                        samples: &samples,
                        width: samples.len(),
                        height: 1,
                        bit_depth,
                        signed,
                        addend,
                    };
                    let mut actual = vec![0; samples.len() * 2];
                    write_integer_gray_rows_u16(rows, &mut actual, samples.len() * 2)
                        .expect("16-bit integer rows");
                    let mut actual8 = vec![0; samples.len()];
                    write_integer_gray_rows_u8(rows, &mut actual8, samples.len())
                        .expect("8-bit integer rows");
                    for (index, &sample) in samples.iter().enumerate() {
                        let label =
                            format!("{sample} + {addend} at {bit_depth} bits, signed {signed}");
                        assert_eq!(
                            actual[2 * index..2 * index + 2],
                            expected[2 * index..2 * index + 2],
                            "16-bit: {label}"
                        );
                        assert_eq!(actual8[index], expected8[index], "8-bit: {label}");
                    }
                }
            }
        }
    }

    /// Rows go to their places `stride` bytes apart, and a short output or
    /// samples that don't fill the rectangle fail instead of writing.
    #[test]
    fn integer_gray_rows_keep_their_stride_and_bounds() {
        let samples: Vec<i32> = (-6..6).collect();
        let rows = IntegerGrayRows {
            samples: &samples,
            width: 4,
            height: 3,
            bit_depth: 4,
            signed: false,
            addend: 8,
        };
        let mut out = vec![0xaa; 2 * 10 + 4];
        write_integer_gray_rows_u8(rows, &mut out, 10).expect("strided rows");
        for (row, chunk) in samples.chunks(4).enumerate() {
            let expected: Vec<u8> = chunk
                .iter()
                .map(|&sample| {
                    j2k_native::sample_as_u8_native(
                        f32::from(i16::try_from(sample + 8).unwrap()),
                        4,
                    )
                })
                .collect();
            assert_eq!(out[row * 10..row * 10 + 4], expected[..], "row {row}");
            if row < 2 {
                assert!(out[row * 10 + 4..row * 10 + 10]
                    .iter()
                    .all(|&byte| byte == 0xaa));
            }
        }
        assert!(write_integer_gray_rows_u8(rows, &mut [0; 2 * 10 + 3], 10).is_err());
        assert!(write_integer_gray_rows_u16(rows, &mut [0; 2 * 20 + 7], 20).is_err());
        let mut out = vec![0; 2 * 20 + 8];
        write_integer_gray_rows_u16(rows, &mut out, 20).expect("strided 16-bit rows");
    }
}
