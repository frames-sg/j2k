// SPDX-License-Identifier: MIT OR Apache-2.0

//! Batch groups of multi-tile images.

use std::sync::Arc;

use j2k::{BatchDecodeOptions, BatchLayout, CpuBatchDecoder, CpuBatchSamples, EncodedImage};
use j2k_native::{encode, encode_htj2k, EncodeOptions};

use super::MetalBatchDecoder;
use crate::engine::{
    reset_retired_tier1_status_checks_for_test, retired_tier1_status_checks_for_test,
};

fn options() -> BatchDecodeOptions {
    let mut options = BatchDecodeOptions::default();
    options.layout = BatchLayout::Nhwc;
    options
}

/// A 200 x 136 image in 64 x 64 tiles (4 x 3 of them, the last column and
/// row narrow), textured by `seed` so images of one geometry differ.
fn encoded(components: u16, ht: bool, seed: u32, tile_size: Option<(u32, u32)>) -> Arc<[u8]> {
    let (width, height) = (200_u32, 136_u32);
    let pixels: Vec<u8> = (0..width * height * u32::from(components))
        .map(|index| {
            let pixel = index / u32::from(components);
            let (x, y) = (pixel % width, pixel / width);
            u8::try_from((x * 7 + y * (13 + seed) + (x * y) / (5 + seed) + index % 3 * 41) & 0xff)
                .expect("masked")
        })
        .collect();
    let options = EncodeOptions {
        reversible: true,
        tile_size,
        ..EncodeOptions::default()
    };
    let encoder = if ht { encode_htj2k } else { encode };
    encoder(&pixels, width, height, components, 8, false, &options)
        .expect("encode tiled fixture")
        .into()
}

pub(super) fn tiled(components: u16, ht: bool, seed: u32) -> Arc<[u8]> {
    encoded(components, ht, seed, Some((64, 64)))
}

pub(super) fn single_tile(components: u16, ht: bool, seed: u32) -> Arc<[u8]> {
    encoded(components, ht, seed, None)
}

fn cpu_images(inputs: &[EncodedImage]) -> Vec<Vec<u8>> {
    cpu_images_in(inputs, BatchLayout::Nhwc)
}

/// The CPU's images of `inputs` in `layout`, by input index.
pub(super) fn cpu_images_in(inputs: &[EncodedImage], layout: BatchLayout) -> Vec<Vec<u8>> {
    let mut options = options();
    options.layout = layout;
    let result = CpuBatchDecoder::new(options)
        .decode(inputs.to_vec())
        .expect("CPU oracle");
    assert!(result.errors().is_empty(), "{:?}", result.errors());
    let mut images = vec![Vec::new(); inputs.len()];
    for group in result.groups() {
        let CpuBatchSamples::U8(samples) = group.samples() else {
            panic!("8-bit fixtures decode to U8");
        };
        let per_image = samples.len() / group.source_indices().len();
        for (position, &index) in group.source_indices().iter().enumerate() {
            images[index] = samples[position * per_image..][..per_image].to_vec();
        }
    }
    images
}

/// The images of a Metal batch decode, and its Tier-1 dispatch groups.
fn metal_images(inputs: &[EncodedImage]) -> (Vec<Vec<u8>>, usize) {
    let mut decoder =
        MetalBatchDecoder::system_default_with_options(options()).expect("Metal decoder");
    let prepared = decoder.prepare(inputs.to_vec()).expect("prepare batch");
    assert!(prepared.errors().is_empty(), "{:?}", prepared.errors());
    reset_retired_tier1_status_checks_for_test();
    let (groups, errors, group_errors) = decoder
        .decode_prepared(&prepared)
        .expect("decode batch")
        .into_parts();
    let tier1_groups = retired_tier1_status_checks_for_test();
    assert!(errors.is_empty(), "{errors:?}");
    assert!(group_errors.is_empty(), "{group_errors:?}");
    let mut images = vec![Vec::new(); inputs.len()];
    for group in groups {
        let (_, indices, _, _, surfaces) = group.into_parts();
        for (index, surface) in indices.into_iter().zip(surfaces) {
            images[index] = surface.as_bytes().expect("batch surface").into_owned();
        }
    }
    (images, tier1_groups)
}

/// The tiles of each image in a batch group share Tier-1 dispatches, and
/// so do the images, whose stacked execution keeps later tiles' decoded
/// bands at each tile's store. Each tile took its own dispatch per
/// component, so a 2048 x 2048 RGB8 image in 256 x 256 tiles took 360 ms;
/// merging the tiles without keeping their bands failed the group.
#[test]
fn tiled_images_in_a_batch_group_merge_their_tier1_dispatches() {
    if !j2k_test_support::metal_runtime_gate(module_path!())
        || !j2k_test_support::run_under_metal_api_validation(
            module_path!(),
            "tiled_images_in_a_batch_group_merge_their_tier1_dispatches",
        )
    {
        return;
    }
    for ht in [false, true] {
        for components in [1, 3] {
            let label = format!("ht={ht} components={components}");
            for count in [1, 3] {
                let inputs: Vec<_> = (0..count)
                    .map(|seed| EncodedImage::full(tiled(components, ht, seed)))
                    .collect();
                let (images, tier1_groups) = metal_images(&inputs);
                assert_eq!(images, cpu_images(&inputs), "{label} images={count}");
                assert!(
                    tier1_groups <= usize::from(components) * count as usize,
                    "{label} images={count}: {tier1_groups} Tier-1 dispatch groups for 12 tiles each"
                );
            }
        }
    }
}
