// SPDX-License-Identifier: MIT OR Apache-2.0

//! Write synthetic images and their native decodes for the browser tests.

use j2k::{
    encode_j2k_lossless, encode_j2k_lossy, wrap_j2k_codestream, J2kBlockCodingMode, J2kDecoder,
    J2kFileWrapOptions, J2kLosslessEncodeOptions, J2kLosslessSamples, J2kLossyEncodeOptions,
    J2kLossySamples, J2kSrgb8Layout, Rect,
};
use std::{error::Error, fs, path::PathBuf};

const WIDTH: u32 = 512;
const HEIGHT: u32 = 384;

fn main() -> Result<(), Box<dyn Error>> {
    let directory = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("usage: browser_fixtures DIR")?,
    );
    fs::create_dir_all(&directory)?;

    let gray = samples(1);
    let rgb = samples(3);
    let ht = J2kBlockCodingMode::HighThroughput;
    let lossless = J2kLosslessEncodeOptions::default();
    let tiled = encode_j2k_lossless(
        J2kLosslessSamples::new(&rgb, WIDTH, HEIGHT, 3, 8, false)?,
        &lossless.with_tile_size(Some((128, 128))),
    )?;
    let gray = encode_j2k_lossless(
        J2kLosslessSamples::new(&gray, WIDTH, HEIGHT, 1, 8, false)?,
        &lossless,
    )?;
    let lossy = encode_j2k_lossy(
        J2kLossySamples::new(&rgb, WIDTH, HEIGHT, 3, 8, false)?,
        &J2kLossyEncodeOptions::default().with_block_coding_mode(ht),
    )?;

    let images = [
        ("tiled.j2c", tiled.codestream),
        (
            "gray.jp2",
            wrap_j2k_codestream(&gray.codestream, J2kFileWrapOptions::jp2())?,
        ),
        (
            "lossy.jph",
            wrap_j2k_codestream(&lossy.codestream, J2kFileWrapOptions::jph())?,
        ),
        (
            "alpha.jp2",
            include_bytes!("../../j2k-python/tests/fixtures/rgba8.jp2").to_vec(),
        ),
    ];
    for (name, bytes) in images {
        fs::write(directory.join(name), &bytes)?;
        let mut decoder = J2kDecoder::new(&bytes)?;
        let (width, height) = decoder.info().dimensions;
        let full = Rect {
            x: 0,
            y: 0,
            w: width,
            h: height,
        };
        let part = Rect {
            x: width / 4 + 1,
            y: height / 4 + 1,
            w: width / 2,
            h: height / 2,
        };
        let reduction = decoder.max_reduction_levels()?.min(2);
        for (case, region, reduction) in [
            ("full", full, 0),
            ("region", part, 0),
            ("reduced", part, reduction),
        ] {
            let image = decoder.decode_region_srgb8_at_reduction(region, reduction)?;
            let channels = match image.layout() {
                J2kSrgb8Layout::Gray => 1,
                J2kSrgb8Layout::Rgb => 3,
                _ => 4,
            };
            let rgba: Vec<u8> = image.data().chunks_exact(channels).flat_map(rgba).collect();
            fs::write(directory.join(format!("{name}.{case}.rgba")), rgba)?;
        }
    }
    Ok(())
}

fn samples(channels: u32) -> Vec<u8> {
    (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            (0..channels).map(move |c| (x * (c + 1) + y * 2 + (x * y) / 64).to_le_bytes()[0])
        })
        .collect()
}

fn rgba(pixel: &[u8]) -> [u8; 4] {
    match *pixel {
        [g] => [g, g, g, 255],
        [r, g, b] => [r, g, b, 255],
        [r, g, b, a] => [r, g, b, a],
        _ => unreachable!("sRGB output has 1, 3 or 4 channels"),
    }
}
