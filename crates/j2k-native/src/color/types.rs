// SPDX-License-Identifier: MIT OR Apache-2.0

//! Public decoded color and packed bitmap value types.

use alloc::vec::Vec;

/// The color space of the image.
#[derive(Debug)]
pub enum ColorSpace {
    /// A grayscale image.
    Gray,
    /// An RGB image.
    RGB,
    /// A CMYK image.
    CMYK,
    /// An unknown color space.
    Unknown {
        /// Channels per pixel.
        num_channels: u16,
    },
    /// Colours that an ICC profile describes.
    Icc {
        /// The profile as it is in the file.
        profile: Vec<u8>,
        /// Channels per pixel, as the profile's colour space has them.
        num_channels: u16,
    },
}

impl ColorSpace {
    /// How many channels a pixel has in this colour space.
    #[must_use]
    pub fn num_channels(&self) -> u16 {
        match *self {
            Self::Gray => 1,
            Self::RGB => 3,
            Self::CMYK => 4,
            Self::Unknown { num_channels } | Self::Icc { num_channels, .. } => num_channels,
        }
    }
}

/// A decoded image with 8 bits per sample.
pub struct Bitmap {
    /// The color space of the image.
    pub color_space: ColorSpace,
    /// Interleaved 8-bit pixel data, with alpha last when present.
    pub data: Vec<u8>,
    /// Whether the last channel is alpha.
    pub has_alpha: bool,
    /// The width of the image.
    pub width: u32,
    /// The height of the image.
    pub height: u32,
    /// Bits per sample in the file.
    pub original_bit_depth: u8,
}

/// A decoded image whose samples keep the bit depth of the file.
///
/// Samples are interleaved. Samples above eight bits use little-endian packed
/// storage with [`Self::bytes_per_sample`] bytes per sample.
pub struct RawBitmap {
    /// Interleaved samples, row by row.
    pub data: Vec<u8>,
    /// Pixels per row.
    pub width: u32,
    /// Number of rows.
    pub height: u32,
    /// The original bit depth per sample.
    pub bit_depth: u8,
    /// Whether every component in this packed bitmap is signed.
    pub signed: bool,
    /// Per-component signedness in codestream/component order.
    pub component_signed: Vec<bool>,
    /// The number of components.
    pub num_components: u16,
    /// Bytes per sample in the packed little-endian native representation.
    pub bytes_per_sample: u8,
}
