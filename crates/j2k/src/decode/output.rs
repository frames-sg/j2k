// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pixel-layout conversion for decoded native output.

mod native;
mod u16;
mod u8;

use crate::backend::ColorSpace;
use crate::J2kError;
use j2k_core::PixelFormat;

pub(crate) use native::{
    decode_native_components_with_native_context, native_components_route,
    native_region_components_route, NativeRoute,
};
use native::{planes_pack_floor, region_rows_preferred};

pub(super) use u16::{
    region_rows_preferred_u16, rows_match_native_u16, u16_rows_pack_floor,
    write_components_u16_output, write_plane_rows_u16, write_u16_output, write_u16_output_rows,
};
pub(crate) use u8::resolve_u8_color_space;
pub(super) use u8::{
    can_decode_u8_directly, expand_rgb8_to_rgba8, write_components_u8_output, write_plane_rows_u8,
    write_u8_output,
};

/// One gray component's rows as integers, each still without its level
/// shift `addend` (see `j2k_native::IntegerComponentRows`), for the 8- and
/// 16-bit integer row writers.
#[derive(Clone, Copy, Debug)]
struct IntegerGrayRows<'a> {
    samples: &'a [i32],
    width: usize,
    height: usize,
    bit_depth: u8,
    signed: bool,
    addend: i32,
}

impl<'a> IntegerGrayRows<'a> {
    fn new(plane: &j2k_native::IntegerComponentRows<'a>) -> Result<Self, J2kError> {
        let (width, height) = plane.dimensions();
        if plane.samples().len() != u8::component_sample_count(plane.dimensions())? {
            return Err(J2kError::internal_backend(
                "integer component rows don't fill their rectangle",
            ));
        }
        Ok(Self {
            samples: plane.samples(),
            width: width as usize,
            height: height as usize,
            bit_depth: plane.bit_depth(),
            signed: plane.signed(),
            addend: plane.addend(),
        })
    }

    /// Hand `write` each row of samples with its row of `out`, rows
    /// `stride` bytes apart and `bytes_per_sample` bytes to a sample, or
    /// fail when `out` is too short for them.
    #[expect(
        clippy::inline_always,
        reason = "inlined into the writers' SIMD dispatch, whose pixel loops `write` holds"
    )]
    #[inline(always)]
    fn for_each_row(
        &self,
        out: &mut [u8],
        stride: usize,
        bytes_per_sample: usize,
        mut write: impl FnMut(&'a [i32], &mut [u8]),
    ) -> Result<(), J2kError> {
        let overflow = || J2kError::DimensionOverflow {
            width: u32::try_from(self.width).unwrap_or(u32::MAX),
            height: u32::try_from(self.height).unwrap_or(u32::MAX),
        };
        let row_bytes = self
            .width
            .checked_mul(bytes_per_sample)
            .ok_or_else(overflow)?;
        if self.height > 0 {
            let end = (self.height - 1)
                .checked_mul(stride)
                .and_then(|start| start.checked_add(row_bytes))
                .ok_or_else(overflow)?;
            if out.len() < end {
                return Err(J2kError::internal_backend(
                    "integer component rows past the output",
                ));
            }
        }
        if self.width == 0 {
            return Ok(());
        }
        for (row, samples) in self.samples.chunks_exact(self.width).enumerate() {
            write(samples, &mut out[row * stride..row * stride + row_bytes]);
        }
        Ok(())
    }
}

/// Shared destination and error plumbing for the 8- and 16-bit component
/// row sinks. Its pixel format selects the matching plane writer. The 16-bit
/// path matches [`write_u16_output`] through [`rows_match_native_u16`], and
/// the first write error prevents every later write.
pub(in crate::decode) struct ComponentRowOutput<'o> {
    color_space: &'o ColorSpace,
    has_alpha: bool,
    out: &'o mut [u8],
    stride: usize,
    fmt: PixelFormat,
    error: Option<J2kError>,
}

impl<'o> ComponentRowOutput<'o> {
    /// `out` must already hold the region at `stride` in `fmt`.
    pub(in crate::decode) fn new(
        color_space: &'o ColorSpace,
        has_alpha: bool,
        out: &'o mut [u8],
        stride: usize,
        fmt: PixelFormat,
    ) -> Self {
        Self {
            color_space: resolve_u8_color_space(color_space, fmt),
            has_alpha,
            out,
            stride,
            fmt,
            error: None,
        }
    }

    pub(in crate::decode) fn finish(self) -> Result<(), J2kError> {
        self.error.map_or(Ok(()), Err)
    }

    /// The outcome of a region decode into this sink that returned
    /// `decoded`: the sink's own error first, which also stops the decode
    /// (see `ComponentRowSink::stopped`), then the decode's.
    pub(in crate::decode) fn finish_decode(
        self,
        decoded: j2k_native::Result<()>,
    ) -> Result<(), J2kError> {
        if self.error.is_some() {
            return self.finish();
        }
        decoded.map_err(J2kError::from_native_decode_error)?;
        self.finish()
    }
}

pub(in crate::decode) type U8RowSink<'o> = ComponentRowOutput<'o>;
pub(in crate::decode) type U16RowSink<'o> = ComponentRowOutput<'o>;

impl j2k_native::ComponentRowSink for ComponentRowOutput<'_> {
    fn stopped(&self) -> bool {
        self.error.is_some()
    }

    fn write_rows(&mut self, x: u32, y: u32, planes: &[j2k_native::ComponentPlane<'_>]) {
        if self.error.is_some() {
            return;
        }
        let dims = planes
            .first()
            .map_or((0, 0), j2k_native::ComponentPlane::dimensions);
        let offset = (y as usize)
            .checked_mul(self.stride)
            .and_then(|row| row.checked_add((x as usize).checked_mul(self.fmt.bytes_per_pixel())?));
        let result = match offset.and_then(|offset| self.out.get_mut(offset..)) {
            Some(out) => match self.fmt {
                PixelFormat::Gray8 | PixelFormat::Rgb8 | PixelFormat::Rgba8 => u8::write_planes_u8(
                    self.color_space,
                    self.has_alpha,
                    planes,
                    dims,
                    out,
                    self.stride,
                    self.fmt,
                ),
                PixelFormat::Gray16 | PixelFormat::Rgb16 | PixelFormat::Rgba16 => {
                    u16::write_planes_u16(
                        self.color_space,
                        self.has_alpha,
                        planes,
                        dims,
                        out,
                        self.stride,
                        self.fmt,
                    )
                }
                _ => Err(J2kError::internal_backend(
                    "component row sink has unsupported pixel format",
                )),
            },
            None => Err(J2kError::DimensionOverflow {
                width: x,
                height: y,
            }),
        };
        self.error = result.err();
    }

    fn takes_integer_rows(&self) -> bool {
        self.error.is_none()
            && matches!(self.color_space, ColorSpace::Gray)
            && !self.has_alpha
            && matches!(self.fmt, PixelFormat::Gray8 | PixelFormat::Gray16)
    }

    fn write_integer_rows(
        &mut self,
        x: u32,
        y: u32,
        planes: &[j2k_native::IntegerComponentRows<'_>],
    ) {
        if self.error.is_some() {
            return;
        }
        let offset = (y as usize)
            .checked_mul(self.stride)
            .and_then(|row| row.checked_add((x as usize).checked_mul(self.fmt.bytes_per_pixel())?));
        let result = match (offset.and_then(|offset| self.out.get_mut(offset..)), planes) {
            (Some(out), [plane]) => match (self.fmt, IntegerGrayRows::new(plane)) {
                (_, Err(error)) => Err(error),
                (PixelFormat::Gray16, Ok(rows)) => {
                    u16::write_integer_gray_rows_u16(rows, out, self.stride)
                }
                (PixelFormat::Gray8, Ok(rows)) => {
                    u8::write_integer_gray_rows_u8(rows, out, self.stride)
                }
                _ => Err(J2kError::internal_backend(
                    "integer component rows for a format the sink converts in f32",
                )),
            },
            // As `write_rows` fails for gray output from other than one plane.
            (Some(_), _) => Err(j2k_core::Unsupported {
                what: if self.fmt == PixelFormat::Gray16 {
                    "backend color space cannot be mapped to requested 16-bit pixel format"
                } else {
                    "backend color space cannot be mapped to requested 8-bit pixel format"
                },
            }
            .into()),
            (None, _) => Err(J2kError::DimensionOverflow {
                width: x,
                height: y,
            }),
        };
        self.error = result.err();
    }

    fn rgb8_region(&mut self, width: u32, height: u32) -> Option<&mut [u8]> {
        // `write_rows` packs three 8-bit planes as `write_rgb_component_rows_u8`
        // does, so a tight RGB8 buffer can take them packed by the decoder.
        let row_bytes = (width as usize).checked_mul(3)?;
        let tight_rgb8 = self.error.is_none()
            && matches!(self.color_space, ColorSpace::RGB)
            && !self.has_alpha
            && self.fmt == PixelFormat::Rgb8
            && self.stride == row_bytes;
        if !tight_rgb8 {
            return None;
        }
        self.out.get_mut(..row_bytes.checked_mul(height as usize)?)
    }
}
