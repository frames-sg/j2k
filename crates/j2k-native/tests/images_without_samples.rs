// SPDX-License-Identifier: MIT OR Apache-2.0

//! A nonempty image rectangle can contain no samples after subsampling or
//! reduction.

use j2k_native::{
    inspect_j2k_codestream_header, inspect_j2k_reference_grid, DecodeError, DecodeSettings,
    DecodingError, Image, J2kCodestreamHeaderError, ValidationError,
};

#[derive(Clone, Copy)]
struct Siz {
    extent: (u32, u32),
    origin: (u32, u32),
    tile: (u32, u32),
}

fn marker(code: u8, body: &[u8]) -> Vec<u8> {
    let length = u16::try_from(body.len() + 2).expect("marker segment length");
    [&[0xff, code][..], &length.to_be_bytes(), body].concat()
}

/// Empty packets in this reversible 8-bit stream decode to mid-gray.
fn codestream(siz: Siz, sampling: &[(u8, u8)], levels: u8) -> Vec<u8> {
    let mut body = Vec::from([0_u8, 0]);
    let (tiles_x, tiles_y) = (
        siz.extent.0.div_ceil(siz.tile.0),
        siz.extent.1.div_ceil(siz.tile.1),
    );
    for value in [
        siz.extent.0,
        siz.extent.1,
        siz.origin.0,
        siz.origin.1,
        siz.tile.0,
        siz.tile.1,
        0,
        0,
    ] {
        body.extend_from_slice(&value.to_be_bytes());
    }
    body.extend_from_slice(
        &u16::try_from(sampling.len())
            .expect("component count")
            .to_be_bytes(),
    );
    for &(x, y) in sampling {
        body.extend_from_slice(&[7, x, y]);
    }
    let mut bytes = Vec::from([0xff, 0x4f]);
    bytes.extend(marker(0x51, &body));
    // COD: LRCP, one layer, no MCT, 16 x 16 code-blocks, reversible 5/3.
    bytes.extend(marker(0x52, &[0, 0, 0, 1, 0, levels, 2, 2, 0, 1]));
    // QCD: no quantization, two guard bits, exponent 8 in every sub-band.
    let mut qcd = Vec::from([2_u8 << 5]);
    qcd.extend(core::iter::repeat_n(8_u8 << 3, 1 + 3 * usize::from(levels)));
    bytes.extend(marker(0x5c, &qcd));
    for tile in 0..tiles_x * tiles_y {
        let index = u16::try_from(tile).expect("tile index");
        bytes.extend_from_slice(&[0xff, 0x90, 0, 10]);
        bytes.extend_from_slice(&index.to_be_bytes());
        bytes.extend_from_slice(&22_u32.to_be_bytes());
        bytes.extend_from_slice(&[0, 1, 0xff, 0x93]);
        bytes.extend_from_slice(&[0; 8]);
    }
    bytes.extend_from_slice(&[0xff, 0xd9]);
    bytes
}

/// No multiple of two lies in `[1, 2)`.
fn sampled_2x2_without_samples() -> Vec<u8> {
    let siz = Siz {
        extent: (2, 2),
        origin: (1, 0),
        tile: (2, 2),
    };
    codestream(siz, &[(2, 2)], 0)
}

#[test]
fn subsampled_components_reach_the_image_edges() {
    // WHY: The two-pixel tile at the origin has no chroma. With three-pixel
    // tiles, the sample at 2 also covers 3 in the next tile.
    for (origin, tile, levels) in [
        (1, 17, 0),
        (2, 18, 1),
        (1, 2, 0),
        (1, 3, 0),
        (u32::MAX - 16, u32::MAX, 0),
    ] {
        let siz = Siz {
            extent: (origin + 16, origin + 16),
            origin: (origin, origin),
            tile: (tile, tile),
        };
        for chroma in [(2, 1), (2, 2)] {
            let bytes = codestream(siz, &[(1, 1), chroma, chroma], 1);
            let image = Image::new_with_reduction(&bytes, &DecodeSettings::strict(), levels)
                .expect("parse subsampled image");
            let full = image.decode().expect("decode image");
            assert_eq!(full.len(), 3 * (16 >> levels) * (16 >> levels));
            assert!(
                full.iter().all(|&sample| sample == 128),
                "origin {origin} tile {tile} {chroma:?} reduction {levels}, corner {:?}",
                &full[..3]
            );
            for at in [0, 2] {
                let pixel = image.decode_region((at, at, 1, 1)).expect("decode pixel");
                assert_eq!(
                    pixel.data, [128; 3],
                    "origin {origin} tile {tile} {chroma:?} reduction {levels} at {at}"
                );
            }
        }
    }
}

#[test]
fn image_without_samples_on_its_component_grid_is_rejected_at_parse() {
    let bytes = sampled_2x2_without_samples();
    assert_eq!(bytes.len(), 89);
    assert!(matches!(
        Image::new(&bytes, &DecodeSettings::strict()).map(|image| (image.width(), image.height())),
        Err(DecodeError::Validation(ValidationError::InvalidDimensions))
    ));
    assert!(matches!(
        Image::new(&bytes, &DecodeSettings::lenient()).map(|image| (image.width(), image.height())),
        Err(DecodeError::Validation(ValidationError::InvalidDimensions))
    ));
    for inspected in [
        inspect_j2k_codestream_header(&bytes).map(|header| header.dimensions),
        inspect_j2k_reference_grid(&bytes).map(|grid| grid.image_size),
    ] {
        assert!(
            matches!(inspected, Err(J2kCodestreamHeaderError::InvalidSiz { .. })),
            "{inspected:?}"
        );
    }

    let siz = Siz {
        extent: (4, 6),
        origin: (0, 5),
        tile: (4, 6),
    };
    for sampling in [&[(1_u8, 3_u8)][..], &[(2, 6), (2, 6), (2, 6)][..]] {
        let bytes = codestream(siz, sampling, 0);
        assert!(
            matches!(
                Image::new(&bytes, &DecodeSettings::strict()).map(|image| image.height()),
                Err(DecodeError::Validation(ValidationError::InvalidDimensions))
            ),
            "{sampling:?}"
        );
        assert!(
            matches!(
                inspect_j2k_codestream_header(&bytes),
                Err(J2kCodestreamHeaderError::InvalidSiz { .. })
            ),
            "{sampling:?}"
        );
    }
}

#[test]
fn reduction_that_leaves_no_sample_is_refused_and_a_target_stops_above_it() {
    // One sample at reference-grid (1, 1): the half-resolution grid's
    // samples lie at even positions, so none is in the image area.
    let siz = Siz {
        extent: (2, 2),
        origin: (1, 1),
        tile: (2, 2),
    };
    let bytes = codestream(siz, &[(1, 1)], 2);
    let full = Image::new(&bytes, &DecodeSettings::strict()).expect("parse");
    assert_eq!((full.width(), full.height()), (1, 1));
    assert_eq!(full.decode_native().expect("decode").data, [128]);
    for levels in [1, 2] {
        assert!(
            matches!(
                Image::new_with_reduction(&bytes, &DecodeSettings::strict(), levels)
                    .map(|image| (image.width(), image.height())),
                Err(DecodeError::Decoding(DecodingError::UnsupportedFeature(
                    "image has no samples at the requested reduction"
                )))
            ),
            "{levels} levels"
        );
    }

    // The interval [1, 6) contains a multiple of four but none of eight. A size
    // hint must still select a nonempty level.
    let siz = Siz {
        extent: (6, 6),
        origin: (1, 1),
        tile: (6, 6),
    };
    let bytes = codestream(siz, &[(1, 1)], 3);
    for target in [(1, 1), (2, 2), (3, 3), (5, 5)] {
        let settings = DecodeSettings {
            target_resolution: Some(target),
            ..DecodeSettings::strict()
        };
        let image = Image::new(&bytes, &settings).expect("parse at a target resolution");
        let (width, height) = (image.width(), image.height());
        assert!(width > 0 && height > 0, "{target:?}: {width} x {height}");
        let decoded = image
            .decode_native()
            .expect("decode at a target resolution");
        assert_eq!(
            decoded.data.len(),
            width as usize * height as usize,
            "{target:?}"
        );
    }

    // Uniform sampling reduces on its own grid: 1 x 2 samples at (1, 0) of
    // the component grid have none at half resolution either.
    let siz = Siz {
        extent: (4, 4),
        origin: (2, 0),
        tile: (4, 4),
    };
    let bytes = codestream(siz, &[(2, 2)], 1);
    let full = Image::new(&bytes, &DecodeSettings::strict()).expect("parse");
    assert_eq!((full.width(), full.height()), (1, 2));
    assert!(matches!(
        Image::new_with_reduction(&bytes, &DecodeSettings::strict(), 1)
            .map(|image| (image.width(), image.height())),
        Err(DecodeError::Decoding(DecodingError::UnsupportedFeature(
            "image has no samples at the requested reduction"
        )))
    ));
}
