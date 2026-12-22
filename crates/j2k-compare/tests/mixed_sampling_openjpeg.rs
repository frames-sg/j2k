// SPDX-License-Identifier: MIT OR Apache-2.0

//! Whole-image RGB decodes of images whose components differ in sampling
//! write, for every pixel, the component sample whose footprint covers it:
//! `OpenJPEG`'s component samples, replicated onto the image grid.
//!
//! The GPU decoders are tested against this CPU decode, so this is also what
//! their output of these images is compared with.

use j2k::J2kDecoder;
use j2k_compare::openjpeg;
use j2k_core::PixelFormat;
use j2k_native::{EncodeOptions, EncodeTypedComponentPlane};

/// The samplings of three components that differ: 4:2:2, 4:4:0, 4:2:0, a
/// factor of three, a subsampled first component, three different samplings,
/// one subsampled component between two others, and no component on the
/// image grid.
const MIXED_SAMPLINGS: [[(u8, u8); 3]; 8] = [
    [(1, 1), (2, 1), (2, 1)],
    [(1, 1), (1, 2), (1, 2)],
    [(1, 1), (2, 2), (2, 2)],
    [(1, 1), (3, 2), (3, 2)],
    [(2, 2), (1, 1), (1, 1)],
    [(1, 1), (2, 1), (1, 2)],
    [(1, 1), (4, 4), (1, 1)],
    [(2, 1), (1, 2), (2, 2)],
];

/// A lossless `size` image of three unsigned components of `bit_depth` bits
/// with `samplings`, two decomposition levels and no colour transform.
fn fixture(samplings: [(u8, u8); 3], size: (u32, u32), bit_depth: u8, ht: bool) -> Vec<u8> {
    let samples = samplings
        .iter()
        .zip(0_u32..)
        .map(|(&(sx, sy), component)| {
            let grid = (
                size.0.div_ceil(u32::from(sx)),
                size.1.div_ceil(u32::from(sy)),
            );
            (0..grid.0 * grid.1)
                .flat_map(|index| {
                    let value = (index * 37 + component * 911 + index / grid.0 * 113)
                        % (1_u32 << bit_depth);
                    let bytes = u16::try_from(value).expect("sample fits u16").to_le_bytes();
                    bytes.into_iter().take(usize::from(bit_depth.div_ceil(8)))
                })
                .collect::<Vec<u8>>()
        })
        .collect::<Vec<_>>();
    let planes = samples
        .iter()
        .zip(&samplings)
        .map(|(data, &(x_rsiz, y_rsiz))| EncodeTypedComponentPlane {
            data,
            x_rsiz,
            y_rsiz,
            bit_depth,
            signed: false,
        })
        .collect::<Vec<_>>();
    j2k_native::encode_typed_component_planes_53(
        &planes,
        size.0,
        size.1,
        &EncodeOptions {
            num_decomposition_levels: 2,
            use_mct: false,
            use_ht_block_coding: ht,
            ..EncodeOptions::default()
        },
    )
    .expect("encode mixed-sampling fixture")
}

/// `OpenJPEG`'s component samples of `bytes`, each replicated over its
/// footprint on the image grid: one value per pixel and channel.
fn openjpeg_pixels(bytes: &[u8], size: (u32, u32)) -> Vec<u16> {
    let image = openjpeg::decode_components(bytes).expect("OpenJPEG decode");
    assert_eq!(image.dimensions, size);
    assert_eq!(image.components.len(), 3);
    let mut pixels = Vec::with_capacity(size.0 as usize * size.1 as usize * 3);
    for y in 0..size.1 {
        for x in 0..size.0 {
            for component in &image.components {
                let (sx, sy) = component.sampling;
                let index = (y / sy) * component.dimensions.0 + x / sx;
                pixels.push(
                    u16::try_from(component.samples[index as usize]).expect("unsigned sample"),
                );
            }
        }
    }
    pixels
}

/// The CPU decode of `bytes` as `fmt`, one value per pixel and channel.
fn cpu_pixels(bytes: &[u8], size: (u32, u32), fmt: PixelFormat) -> Vec<u16> {
    let stride = size.0 as usize * fmt.bytes_per_pixel();
    let mut out = vec![0_u8; stride * size.1 as usize];
    J2kDecoder::new(bytes)
        .expect("decoder")
        .decode_into(&mut out, stride, fmt)
        .expect("CPU decode");
    if fmt == PixelFormat::Rgb8 {
        out.into_iter().map(u16::from).collect()
    } else {
        out.as_chunks::<2>()
            .0
            .iter()
            .map(|sample| u16::from_ne_bytes(*sample))
            .collect()
    }
}

#[test]
fn whole_image_decodes_replicate_openjpegs_component_samples() {
    let mut compared = 0;
    for samplings in MIXED_SAMPLINGS {
        for size in [(45_u32, 38_u32), (64, 48)] {
            for ht in [false, true] {
                for (bit_depth, fmt) in [(8_u8, PixelFormat::Rgb8), (12, PixelFormat::Rgb16)] {
                    let bytes = fixture(samplings, size, bit_depth, ht);
                    let expected = openjpeg_pixels(&bytes, size);
                    let actual = cpu_pixels(&bytes, size, fmt);
                    let first = actual
                        .iter()
                        .zip(&expected)
                        .position(|(actual, expected)| actual != expected);
                    assert_eq!(
                        first.map(|index| (index, actual[index], expected[index])),
                        None,
                        "{samplings:?} {size:?} ht={ht} {bit_depth}-bit: first differing value"
                    );
                    assert_eq!(actual.len(), expected.len());
                    compared += 1;
                }
            }
        }
    }
    assert_eq!(compared, 64);
}
