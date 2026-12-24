// SPDX-License-Identifier: MIT OR Apache-2.0

//! An image area can hold no sample: of the grid that all components share,
//! or of a lower resolution. Such an image or reduction is an error, and the
//! caller's buffer stays as it was.

use j2k::{
    decode_tiles_into, DecodeSettings, Downscale, J2kDecoder, J2kError, J2kScratchPool, J2kView,
    PixelFormat, Rect, TileBatchOptions, TileDecodeJob,
};

/// What a decode must never leave in a caller's buffer.
const SENTINEL: u8 = 0xa5;

fn marker(code: u8, body: &[u8]) -> Vec<u8> {
    let length = u16::try_from(body.len() + 2).expect("marker segment length");
    [&[0xff, code][..], &length.to_be_bytes(), body].concat()
}

/// A reversible 5/3 codestream from `origin` to `extent` on the reference
/// grid in tiles of `tile`, with one 8-bit unsigned component per
/// `(XRsiz, YRsiz)` in `sampling`, `levels` decomposition levels and empty
/// packets, which decode to mid-grey.
fn empty_codestream(
    extent: (u32, u32),
    origin: (u32, u32),
    tile: (u32, u32),
    sampling: &[(u8, u8)],
    levels: u8,
) -> Vec<u8> {
    let mut body = Vec::from([0_u8, 0]);
    for value in [extent.0, extent.1, origin.0, origin.1, tile.0, tile.1, 0, 0] {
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
    let tiles = extent.0.div_ceil(tile.0) * extent.1.div_ceil(tile.1);
    for index in 0..tiles {
        let index = u16::try_from(index).expect("tile index");
        bytes.extend_from_slice(&[0xff, 0x90, 0, 10]);
        bytes.extend_from_slice(&index.to_be_bytes());
        bytes.extend_from_slice(&[0, 0, 0, 22, 0, 1, 0xff, 0x93]);
        bytes.extend_from_slice(&[0; 8]);
    }
    bytes.extend_from_slice(&[0xff, 0xd9]);
    bytes
}

/// 89 bytes: [1, 2) x [0, 2) sampled by 2 holds no sample.
fn image_without_samples() -> Vec<u8> {
    empty_codestream((2, 2), (1, 0), (2, 2), &[(2, 2)], 0)
}

#[test]
fn image_without_samples_is_a_typed_error_everywhere() {
    let bytes = image_without_samples();
    assert_eq!(bytes.len(), 89);
    for inspected in [
        J2kDecoder::inspect(&bytes).map(|info| info.dimensions),
        J2kDecoder::inspect_support(&bytes).map(|support| support.info.dimensions),
        J2kDecoder::inspect_reference_grid(&bytes).map(|grid| grid.image_size),
    ] {
        assert!(
            matches!(inspected, Err(J2kError::InvalidSiz { .. })),
            "{inspected:?}"
        );
    }
    for settings in [DecodeSettings::strict(), DecodeSettings::lenient()] {
        let decoder =
            J2kDecoder::new_with_settings(&bytes, settings).map(|decoder| decoder.info().clone());
        assert!(
            matches!(decoder, Err(J2kError::NativeDecode { .. })),
            "{decoder:?}"
        );
        let view = J2kView::parse_with_settings(&bytes, settings).map(|view| view.info().clone());
        assert!(
            matches!(view, Err(J2kError::NativeDecode { .. })),
            "{view:?}"
        );
    }
    let mut out = [SENTINEL; 4];
    let mut jobs = [TileDecodeJob {
        input: &bytes,
        out: &mut out,
        stride: 2,
    }];
    decode_tiles_into(&mut jobs, PixelFormat::Gray8, TileBatchOptions::default())
        .expect_err("a tile without samples");
    assert_eq!(out, [SENTINEL; 4]);
}

#[test]
fn reduction_that_leaves_no_sample_is_a_typed_error() {
    // One sample at reference-grid (1, 1), and one of a uniformly sampled
    // image at (1, 1) of its component grid: neither lies on the
    // half-resolution grid, whose samples are at even positions.
    for (name, bytes) in [
        (
            "unsampled",
            empty_codestream((2, 2), (1, 1), (2, 2), &[(1, 1)], 2),
        ),
        (
            "sampled 2",
            empty_codestream((4, 4), (2, 2), (4, 4), &[(2, 2), (2, 2), (2, 2)], 2),
        ),
    ] {
        let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
        let fmt = if decoder.info().components == 1 {
            PixelFormat::Gray8
        } else {
            PixelFormat::Rgb8
        };
        let mut pool = J2kScratchPool::new();
        let mut out = [SENTINEL; 16];
        decoder
            .decode_into(
                &mut out[..fmt.bytes_per_pixel()],
                fmt.bytes_per_pixel(),
                fmt,
            )
            .expect("full resolution");
        assert!(
            out[..fmt.bytes_per_pixel()]
                .iter()
                .all(|&byte| byte == 0x80),
            "{name}"
        );

        for scale in [Downscale::Half, Downscale::Quarter] {
            let mut out = [SENTINEL; 16];
            let whole = decoder.decode_scaled_into(&mut pool, &mut out, 4, fmt, scale);
            assert!(
                matches!(
                    whole,
                    Err(J2kError::Unsupported(j2k_core::Unsupported {
                        what: "image has no samples at the requested reduction"
                    }))
                ),
                "{name}, {scale:?}: {whole:?}"
            );
            let region = decoder.decode_region_scaled_into(
                &mut pool,
                &mut out,
                4,
                fmt,
                Rect::full((1, 1)),
                scale,
            );
            assert!(
                matches!(
                    region,
                    Err(J2kError::Unsupported(j2k_core::Unsupported {
                        what: "region has no samples at the requested reduction"
                    }))
                ),
                "{name}, {scale:?}: {region:?}"
            );
            assert_eq!(out, [SENTINEL; 16], "{name}, {scale:?}");
        }
        for levels in [1, 2] {
            let planes = decoder
                .decode_native_components_at_reduction(levels)
                .map(|planes| planes.dimensions());
            assert!(
                matches!(planes, Err(J2kError::Unsupported(_))),
                "{name}, {levels} levels: {planes:?}"
            );
        }
        // The decoder still decodes at full resolution afterwards.
        let mut out = [SENTINEL; 3];
        decoder
            .decode_into(
                &mut out[..fmt.bytes_per_pixel()],
                fmt.bytes_per_pixel(),
                fmt,
            )
            .expect("full resolution after refused reductions");
    }
}
