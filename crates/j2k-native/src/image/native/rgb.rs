// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pack final reversible wavelet rows into native-width RGB samples.

use crate::error::{DecodingError, Result};
use crate::j2c::{codestream::Transformation, mct::DeferredMct};
use crate::measures::SampleFormat;
use crate::{checked_decode_usize_product2, J2kSingleDecompositionIdwtJob};

/// Format of an RGB image whose integer samples are to be encoded.
#[derive(Clone, Copy)]
pub(crate) struct IntegerRgbFormat {
    pub(crate) sample_format: SampleFormat,
    pub(crate) multiple_component_transformation: bool,
    /// Whether each colour has a plane of its own; else R, G, B alternate.
    pub(crate) separate_planes: bool,
}

enum RgbRow<'a> {
    Interleaved(&'a mut [u8]),
    Planar([&'a mut [u8]; 3]),
}

impl IntegerRgbFormat {
    fn sample_bytes(self) -> Result<usize> {
        match (self.sample_format.bits, self.sample_format.signed) {
            (1..=8, false) => Ok(1),
            (9..=16, _) => Ok(2),
            _ => Err(DecodingError::CodeBlockDecodeFailure.into()),
        }
    }

    fn write_rows<const N: usize>(
        self,
        [r, g, b]: [&mut [f32]; 3],
        destination: RgbRow<'_>,
        convert: impl Fn(f32) -> [u8; N],
    ) {
        // For reversible input the unsigned shift is an exactly representable power of two.
        let shift = if self.sample_format.signed {
            0.0
        } else {
            f32::from(1_u16 << (self.sample_format.bits - 1))
        };
        let addend = if self.multiple_component_transformation {
            DeferredMct::new(Transformation::Reversible53, [shift; 3], false)
                .transform_chunk((&mut *r, &mut *g, &mut *b));
            0.0
        } else {
            shift
        };
        write_rgb_samples(destination, [r, g, b], addend, convert);
    }

    /// Store a cropped row span in an image-sized RGB destination. `first_pixel`
    /// is relative to this image; planar offsets use its full pixel count.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the native converter rounds and clamps samples to the selected component precision"
    )]
    pub(crate) fn pack_window_row(
        self,
        output: &mut [u8],
        output_pixels: usize,
        first_pixel: usize,
        rows: [&mut [f32]; 3],
    ) -> Result<()> {
        let bytes = self.sample_bytes()?;
        let span = rows[0].len();
        if rows.iter().any(|row| row.len() != span)
            || first_pixel
                .checked_add(span)
                .is_none_or(|end| end > output_pixels)
        {
            return Err(DecodingError::OutputBufferTooSmall.into());
        }
        let plane_bytes = checked_decode_usize_product2(output_pixels, bytes)?;
        if output.len() != checked_decode_usize_product2(plane_bytes, 3)? {
            return Err(DecodingError::OutputBufferTooSmall.into());
        }
        let range = first_pixel * bytes..(first_pixel + span) * bytes;
        let dest = if self.separate_planes {
            let (r, gb) = output.split_at_mut(plane_bytes);
            let (g, b) = gb.split_at_mut(plane_bytes);
            RgbRow::Planar([r, g, b].map(|plane| &mut plane[range.clone()]))
        } else {
            RgbRow::Interleaved(&mut output[3 * range.start..3 * range.end])
        };
        with_native_converter!(
            self.sample_format.bits, self.sample_format.signed, write_native_rows(self, rows, dest),
            _ => return Err(DecodingError::CodeBlockDecodeFailure.into())
        );
        Ok(())
    }
}

fn write_native_rows<const N: usize>(
    format: IntegerRgbFormat,
    rows: [&mut [f32]; 3],
    destination: RgbRow<'_>,
    convert: impl Fn(f32) -> [u8; N],
) {
    format.write_rows(rows, destination, convert);
}

fn write_rgb_samples<const N: usize>(
    dest: RgbRow<'_>,
    planes: [&[f32]; 3],
    addend: f32,
    convert: impl Fn(f32) -> [u8; N],
) {
    let convert = |value| convert(value + addend);
    match dest {
        RgbRow::Interleaved(out) => {
            crate::math::dispatch!(crate::math::Level::new(), simd =>
                super::interleave::interleave_block(simd, out, &planes, 0, &convert)
            );
        }
        RgbRow::Planar(out) => {
            for (dst, src) in out.into_iter().zip(planes) {
                let samples = dst.as_chunks_mut::<N>().0;
                crate::math::dispatch!(crate::math::Level::new(), simd =>
                    super::convert_samples(simd, samples, src, convert)
                );
            }
        }
    }
}

pub(crate) use crate::j2c::idwt::retained_rgb_pack_scratch as direct_rgb_pack_scratch_elements;

pub(crate) fn pack_direct_rgb_native(
    jobs: &[J2kSingleDecompositionIdwtJob<'_>; 3],
    format: IntegerRgbFormat,
    scratch: &mut [f32],
    output: &mut [u8],
    parallel: bool,
) -> Result<()> {
    let level = crate::j2c::idwt::RgbOutputLevel::referenced(jobs, scratch, parallel)?;
    let size = checked_decode_usize_product2(level.pixels()?, format.sample_bytes()?)?;
    if output.len() != checked_decode_usize_product2(size, 3)? {
        return Err(DecodingError::OutputBufferTooSmall.into());
    }
    let target = if format.separate_planes {
        let (r, gb) = output.split_at_mut(size);
        let (g, b) = gb.split_at_mut(size);
        RgbRow::Planar([r, g, b])
    } else {
        RgbRow::Interleaved(output)
    };
    format.pack_level(level, target)
}

pub(super) fn pack_native_rgb_components(
    level: crate::j2c::idwt::LastLevel,
    planes: [&mut [f32]; 3],
    first_ll: &[f32],
    format: IntegerRgbFormat,
    output: [&mut [u8]; 3],
    parallel: bool,
) -> Result<()> {
    let level = level.native_rgb_level(planes, first_ll, parallel)?;
    let size = checked_decode_usize_product2(level.pixels()?, format.sample_bytes()?)?;
    if output.iter().any(|plane| plane.len() != size) {
        return Err(DecodingError::OutputBufferTooSmall.into());
    }
    format.pack_level(level, RgbRow::Planar(output))
}

impl IntegerRgbFormat {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the native converter rounds and clamps samples to the selected component precision"
    )]
    fn pack_level(
        self,
        level: crate::j2c::idwt::RgbOutputLevel<'_>,
        output: RgbRow<'_>,
    ) -> Result<()> {
        with_native_converter!(
            self.sample_format.bits, self.sample_format.signed, pack_level_with(self, level, output),
            _ => Err(DecodingError::CodeBlockDecodeFailure.into())
        )
    }
}

fn pack_level_with<const N: usize>(
    format: IntegerRgbFormat,
    level: crate::j2c::idwt::RgbOutputLevel<'_>,
    output: RgbRow<'_>,
    convert: impl Fn(f32) -> [u8; N] + Copy + Send + Sync,
) -> Result<()> {
    match output {
        RgbRow::Planar([r, g, b]) => level.pack(
            |pixels| {
                let strip = pixels * N;
                r.chunks_mut(strip)
                    .zip(g.chunks_mut(strip))
                    .zip(b.chunks_mut(strip))
            },
            |rows, ((r, g), b), span| {
                let span = span.start * N..span.end * N;
                format.write_rows(
                    rows,
                    RgbRow::Planar([&mut r[span.clone()], &mut g[span.clone()], &mut b[span]]),
                    convert,
                );
            },
        ),
        RgbRow::Interleaved(out) => {
            let bpp = N * 3;
            level.pack(
                |pixels| out.chunks_mut(pixels * bpp),
                |rows, strip, span| {
                    format.write_rows(
                        rows,
                        RgbRow::Interleaved(&mut strip[span.start * bpp..span.end * bpp]),
                        convert,
                    );
                },
            )
        }
    }
}
