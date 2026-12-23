// SPDX-License-Identifier: MIT OR Apache-2.0

//! Compares the HTJ2K encoder of an accelerator with the CPU's, byte for byte.

use j2k_native::{
    encode, encode_ht_code_block_scalar_with_passes, encode_with_accelerator, EncodeOptions,
    EncodedHtJ2kCodeBlock, J2kEncodeStageAccelerator, J2kHtCodeBlockEncodeJob,
};

struct Block {
    width: u32,
    height: u32,
    total_bitplanes: u8,
    coefficients: Vec<i32>,
}

/// Its `SigProp` bits are eight ones, so the byte after them must be 0.
const ENDS_WITH_ONES: [i32; 8] = [-1, -1, 9, 9, -3, -7, -1, -1];

/// Blocks of many shapes: dense and sparse, with samples that only the last
/// pass can code, with long runs of ones in the refinement data, and with
/// nothing in the bit-planes of the cleanup pass.
fn blocks() -> Vec<Block> {
    let mut blocks = vec![Block {
        width: 2,
        height: 4,
        total_bitplanes: 5,
        coefficients: ENDS_WITH_ONES.to_vec(),
    }];
    let shapes = [
        (1, 1),
        (1, 9),
        (2, 4),
        (4, 1),
        (6, 4),
        (4, 64),
        (9, 13),
        (33, 19),
        (64, 64),
        (256, 8),
    ];
    for (shape, (width, height)) in (0_u32..).zip(shapes) {
        for (kind, total_bitplanes) in [(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 1), (3, 2)] {
            let limit = (1_u32 << total_bitplanes) - 1;
            let coefficients = (0..width * height)
                .map(|index| {
                    let hash = (index + 5003 * (shape * 8 + kind)).wrapping_mul(0x9E37_79B1);
                    let hash = (hash ^ (hash >> 15)).wrapping_mul(0x85EB_CA77) >> 12;
                    let (low, high) = (hash & 1, hash & limit);
                    let rare = (hash >> 6).is_multiple_of(5);
                    let magnitude = match kind {
                        1 | 2 if rare => high,
                        0 | 1 | 5 => low,
                        2 => 0,
                        4 if rare => high | 2,
                        4 => 1,
                        _ => high,
                    };
                    let negative = kind == 4 || (hash >> 11) & 1 == 1;
                    if negative {
                        -magnitude.cast_signed()
                    } else {
                        magnitude.cast_signed()
                    }
                })
                .collect();
            blocks.push(Block {
                width,
                height,
                total_bitplanes,
                coefficients,
            });
        }
    }
    blocks
}

/// Has `encode_blocks` encode batches of blocks with one to three passes.
///
/// # Panics
///
/// If a block differs from the CPU encoder's.
pub fn assert_ht_blocks_match_cpu(
    mut encode_blocks: impl FnMut(&[J2kHtCodeBlockEncodeJob<'_>]) -> Vec<EncodedHtJ2kCodeBlock>,
) {
    let blocks = blocks();
    for passes in 1..=3 {
        let jobs: Vec<_> = blocks
            .iter()
            .map(|block| J2kHtCodeBlockEncodeJob {
                coefficients: &block.coefficients,
                width: block.width,
                height: block.height,
                total_bitplanes: block.total_bitplanes,
                target_coding_passes: passes,
            })
            .collect();
        let encoded = encode_blocks(&jobs);
        assert_eq!(encoded.len(), blocks.len());
        for (index, (block, actual)) in blocks.iter().zip(&encoded).enumerate() {
            // One bit-plane has none below it to refine.
            let passes = if block.total_bitplanes == 1 {
                1
            } else {
                passes
            };
            let expected = encode_ht_code_block_scalar_with_passes(
                &block.coefficients,
                block.width,
                block.height,
                block.total_bitplanes,
                passes,
            )
            .expect("CPU block encode");
            let name = format!("block {index}, {}x{}", block.width, block.height);
            assert_eq!(
                (
                    actual.num_coding_passes,
                    actual.num_zero_bitplanes,
                    actual.cleanup_length,
                    actual.refinement_length
                ),
                (
                    expected.num_coding_passes,
                    expected.num_zero_bitplanes,
                    expected.cleanup_length,
                    expected.refinement_length
                ),
                "{name}, {passes} passes: passes, empty bit-planes and lengths"
            );
            assert_eq!(actual.data, expected.data, "{name}, {passes} passes");
        }
        if passes == 2 {
            let refinement = &encoded[0].data[encoded[0].cleanup_length as usize..];
            assert_eq!(refinement, [0xFF, 0]);
        }
    }
}

/// Encodes images with one to five quality layers, with and without byte
/// targets. `used` tells whether the accelerator coded blocks.
///
/// # Panics
///
/// If a file differs from the CPU encoder's, or the accelerator was not used.
pub fn assert_layered_files_match_cpu<A: J2kEncodeStageAccelerator>(
    accelerator: impl Fn() -> A,
    used: impl Fn(&A) -> bool,
) {
    let targets: [&[u64]; 8] = [
        &[0],
        &[0, 0],
        &[0, 0, 0],
        &[0, 0, 0, 0, 0],
        &[8000, 16_000],
        &[4000, 8000, 16_000],
        &[1000, 2000, 4000, 8000, 16_000],
        &[600, 30_000],
    ];
    for (width, height, components) in [(256_u32, 256_u32, 1_u16), (131, 97, 3)] {
        let pixels: Vec<u8> = (0..width * height * u32::from(components))
            .map(|index| {
                let x = (index / u32::from(components)) % width;
                let noise = (index.wrapping_mul(0x9E37_79B1) >> 27) & 15;
                u8::try_from((x / 2 + noise + index / 4099) & 0xFF).expect("masked sample")
            })
            .collect();
        for layers in targets {
            for scale in [1.0, 16.0] {
                let options = EncodeOptions {
                    reversible: false,
                    use_ht_block_coding: true,
                    num_layers: u8::try_from(layers.len()).expect("few layers"),
                    quality_layer_byte_targets: layers
                        .iter()
                        .copied()
                        .filter(|&target| target > 0)
                        .collect(),
                    irreversible_quantization_scale: scale,
                    ..EncodeOptions::default()
                };
                let name = format!(
                    "{width}x{height}, {components} components, layers {layers:?}, scale {scale}"
                );
                let cpu = encode(&pixels, width, height, components, 8, false, &options)
                    .unwrap_or_else(|error| panic!("{name}: CPU: {error}"));
                let mut accelerator = accelerator();
                let accelerated = encode_with_accelerator(
                    &pixels,
                    width,
                    height,
                    components,
                    8,
                    false,
                    &options,
                    &mut accelerator,
                )
                .unwrap_or_else(|error| panic!("{name}: {error}"));
                assert!(used(&accelerator), "{name}: no blocks on the accelerator");
                assert_eq!(accelerated.len(), cpu.len(), "{name}: length");
                assert!(accelerated == cpu, "{name}: bytes");
            }
        }
    }
}
