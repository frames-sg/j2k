// SPDX-License-Identifier: MIT OR Apache-2.0

mod fast444;
mod rgb;
mod rgb_grouped;
mod texture;
mod texture_grouped;

pub(super) use fast444::{
    try_decode_fast444_full_rgb_batch_to_surfaces_with_output,
    try_decode_fast444_full_rgba_batch_to_textures,
};
pub(super) use rgb::try_decode_fast_subsampled_full_rgb_batch_to_surfaces;
#[cfg(test)]
pub(super) use rgb::try_decode_fast_subsampled_full_rgb_batch_to_surfaces_with_mode_and_output;
pub(super) use texture::try_decode_fast_subsampled_full_rgba_batch_to_textures;

#[derive(Clone, Copy)]
struct FullBatchGeometry {
    params: super::JpegFast420BatchParams,
    total_decode_threads: u32,
}

impl FullBatchGeometry {
    fn new<P: super::FastSubsampledMetal>(
        first: &P,
        tile_count: usize,
        segments: usize,
        pixel_format: super::PixelFormat,
        label: core::fmt::Arguments<'_>,
    ) -> Result<Self, super::Error> {
        let param = |value: usize, field: &str| {
            u32::try_from(value).map_err(|_| super::Error::MetalKernel {
                message: format!("JPEG Metal {label} {field} does not fit in u32"),
            })
        };
        let tiles = param(tile_count, "tile count")?;
        let segment_count = param(segments, "segment count")?;
        let threads =
            tile_count
                .checked_mul(segments)
                .ok_or_else(|| super::Error::MetalKernel {
                    message: format!("JPEG Metal {label} decode thread count overflowed"),
                })?;
        let total_decode_threads = param(threads, "decode thread count")?;
        let (width, height) = first.dimensions();
        // RGB surfaces use this path for the two horizontally subsampled layouts.
        let chroma_width = if pixel_format == super::PixelFormat::Rgb8 {
            width.div_ceil(2)
        } else {
            P::chroma_width(width)
        };
        let params = super::JpegFast420BatchParams {
            width,
            height,
            chroma_width,
            chroma_height: P::chroma_height(height),
            mcus_per_row: first.mcus_per_row(),
            mcu_rows: first.mcu_rows(),
            segment_count,
            tile_count: tiles,
            out_stride: param(
                width as usize * pixel_format.bytes_per_pixel(),
                "output stride",
            )?,
            alpha: u32::from(u8::MAX),
        };
        Ok(Self {
            params,
            total_decode_threads,
        })
    }

    fn luma_len(self) -> usize {
        self.params.width as usize * self.params.height as usize
    }
    fn chroma_len(self) -> usize {
        self.params.chroma_width as usize * self.params.chroma_height as usize
    }
    fn tile_bytes(self) -> usize {
        self.params.out_stride as usize * self.params.height as usize
    }
}
