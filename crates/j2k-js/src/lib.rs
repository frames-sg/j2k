// SPDX-License-Identifier: MIT OR Apache-2.0

//! WebAssembly bindings behind the `@frames-sg/j2k` npm package.
//!
//! `js/worker.ts` is the only caller. The package's public API is in
//! `js/index.ts`.

use j2k::{J2kDecoder, J2kError, J2kSrgb8Layout, Rect};
use wasm_bindgen::prelude::*;

/// A JP2 or JPH file or raw codestream, held in WebAssembly memory.
#[wasm_bindgen]
pub struct Image {
    bytes: Vec<u8>,
}

/// What the headers say about an [`Image`].
#[wasm_bindgen]
pub struct Info {
    pub width: u32,
    pub height: u32,
    pub components: u16,
    #[wasm_bindgen(js_name = bitDepth)]
    pub bit_depth: u8,
    #[wasm_bindgen(js_name = tileWidth)]
    pub tile_width: u32,
    #[wasm_bindgen(js_name = tileHeight)]
    pub tile_height: u32,
    #[wasm_bindgen(js_name = tileColumns)]
    pub tile_columns: u32,
    #[wasm_bindgen(js_name = tileRows)]
    pub tile_rows: u32,
    #[wasm_bindgen(js_name = maxReduction)]
    pub max_reduction: u8,
}

/// Decoded RGBA pixels, 8 bits per channel with straight alpha.
#[wasm_bindgen]
pub struct Pixels {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

#[wasm_bindgen]
impl Pixels {
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Free the pixels and return them as a `Uint8Array`.
    #[wasm_bindgen(js_name = intoRgba)]
    #[must_use]
    pub fn into_rgba(self) -> Vec<u8> {
        self.rgba
    }
}

#[wasm_bindgen]
impl Image {
    #[wasm_bindgen(constructor)]
    #[must_use]
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    /// Read the headers.
    ///
    /// # Errors
    /// Throws if the headers are invalid or unsupported.
    pub fn info(&self) -> Result<Info, JsError> {
        self.read_info().map_err(JsError::from)
    }

    /// Decode a region given in full-resolution pixels, dropping `reduction`
    /// resolution levels.
    ///
    /// # Errors
    /// Throws if the region or reduction is invalid or the data can't be decoded.
    pub fn decode(
        &self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        reduction: u8,
    ) -> Result<Pixels, JsError> {
        let region = Rect {
            x,
            y,
            w: width,
            h: height,
        };
        self.decode_region(region, reduction).map_err(JsError::from)
    }
}

impl Image {
    fn read_info(&self) -> Result<Info, J2kError> {
        let mut decoder = J2kDecoder::new(&self.bytes)?;
        let max_reduction = decoder.max_reduction_levels()?;
        let info = decoder.info();
        let (width, height) = info.dimensions;
        let tiles = info
            .tile_layout
            .expect("J2kDecoder always reports a tile layout");
        Ok(Info {
            width,
            height,
            components: info.components,
            bit_depth: info.bit_depth,
            tile_width: tiles.tile_width,
            tile_height: tiles.tile_height,
            tile_columns: tiles.tiles_x,
            tile_rows: tiles.tiles_y,
            max_reduction,
        })
    }

    fn decode_region(&self, region: Rect, reduction: u8) -> Result<Pixels, J2kError> {
        let image =
            J2kDecoder::new(&self.bytes)?.decode_region_srgb8_at_reduction(region, reduction)?;
        let (width, height) = image.dimensions();
        let layout = image.layout();
        Ok(Pixels {
            width,
            height,
            rgba: to_rgba(layout, image.into_data()),
        })
    }
}

fn to_rgba(layout: J2kSrgb8Layout, samples: Vec<u8>) -> Vec<u8> {
    match layout {
        J2kSrgb8Layout::Gray => samples.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        J2kSrgb8Layout::Rgb => samples
            .as_chunks()
            .0
            .iter()
            .flat_map(|&[r, g, b]| [r, g, b, 255])
            .collect(),
        J2kSrgb8Layout::Rgba => samples,
        _ => unreachable!("J2kSrgb8Layout has no other layouts"),
    }
}

#[cfg(test)]
mod tests;
