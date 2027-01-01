// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{to_rgba, Image};
use j2k::{
    encode_j2k_lossless, J2kLosslessEncodeOptions, J2kLosslessSamples, J2kSrgb8Layout, Rect,
};

fn tiled_gray() -> Image {
    let samples: Vec<u8> = (0..256 * 192)
        .map(|i| u8::try_from(i % 251).unwrap())
        .collect();
    let samples = J2kLosslessSamples::new(&samples, 256, 192, 1, 8, false).unwrap();
    let options = J2kLosslessEncodeOptions::default()
        .with_tile_size(Some((128, 128)))
        .with_max_decomposition_levels(Some(2));
    Image::new(encode_j2k_lossless(samples, &options).unwrap().codestream)
}

#[test]
fn info_reports_size_tiles_and_reductions() {
    let info = tiled_gray().read_info().unwrap();
    assert_eq!((info.width, info.height), (256, 192));
    assert_eq!((info.components, info.bit_depth), (1, 8));
    assert_eq!((info.tile_width, info.tile_height), (128, 128));
    assert_eq!((info.tile_columns, info.tile_rows), (2, 2));
    assert_eq!(info.max_reduction, 2);
}

#[test]
fn decodes_a_region_across_tiles_to_rgba() {
    let region = Rect {
        x: 126,
        y: 127,
        w: 4,
        h: 2,
    };
    let pixels = tiled_gray().decode_region(region, 0).unwrap();
    assert_eq!((pixels.width(), pixels.height()), (4, 2));
    let expected: Vec<u8> = (127..129)
        .flat_map(|y| (126..130).map(move |x| u8::try_from((y * 256 + x) % 251).unwrap()))
        .flat_map(|g| [g, g, g, 255])
        .collect();
    assert_eq!(pixels.into_rgba(), expected);
}

#[test]
fn rejects_a_reduction_past_the_last_level() {
    let region = Rect {
        x: 0,
        y: 0,
        w: 256,
        h: 192,
    };
    assert!(tiled_gray().decode_region(region, 3).is_err());
}

#[test]
fn rejects_bytes_that_are_not_jpeg_2000() {
    assert!(Image::new(b"not an image".to_vec()).read_info().is_err());
}

#[test]
fn expands_every_layout_to_rgba() {
    assert_eq!(to_rgba(J2kSrgb8Layout::Gray, vec![7]), [7, 7, 7, 255]);
    assert_eq!(to_rgba(J2kSrgb8Layout::Rgb, vec![1, 2, 3]), [1, 2, 3, 255]);
    assert_eq!(
        to_rgba(J2kSrgb8Layout::Rgba, vec![1, 2, 3, 4]),
        [1, 2, 3, 4]
    );
}
