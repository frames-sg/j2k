// SPDX-License-Identifier: MIT OR Apache-2.0

//! Copying a large HTJ2K payload must not start Rayon's global pool. This
//! needs its own process, because any other test may start that pool.

#![cfg(target_os = "macos")]

use std::num::NonZeroUsize;

use j2k::{BatchDecodeOptions, BatchLayout, EncodedImage};
use j2k_metal::MetalBatchDecoder;
use j2k_native::{encode_htj2k, EncodeOptions};
use j2k_test_support::metal_runtime_gate;

const SIDE: u32 = 1024;
const PARALLEL_COPY_BYTES: usize = 4 << 20;

fn noise(seed: u32) -> Vec<u8> {
    let mut state = seed;
    (0..SIDE * SIDE * 3)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()[0]
        })
        .collect()
}

#[test]
fn copying_a_large_payload_leaves_the_global_pool_unstarted() {
    if !metal_runtime_gate(module_path!()) {
        return;
    }
    let sources = [noise(1), noise(2)];
    let settings = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 3,
        ..EncodeOptions::default()
    };
    let encoder = rayon::ThreadPoolBuilder::new()
        .build()
        .expect("encoder pool");
    let streams = encoder.install(|| {
        sources
            .each_ref()
            .map(|pixels| encode_htj2k(pixels, SIDE, SIDE, 3, 8, false, &settings).expect("encode"))
    });
    assert!(streams.iter().map(Vec::len).sum::<usize>() > PARALLEL_COPY_BYTES);

    let mut options = BatchDecodeOptions::default();
    options.layout = BatchLayout::Nhwc;
    // WHY: Preparing a batch with one worker starts the global pool by itself.
    options.workers = NonZeroUsize::new(2);
    let mut decoder =
        MetalBatchDecoder::system_default_with_options(options).expect("Metal batch decoder");
    let inputs = streams.map(|stream| EncodedImage::full(stream.into()));
    let result = decoder.decode_batch(inputs.into()).expect("decode batch");
    assert!(result.errors().is_empty() && result.group_errors().is_empty());
    let surfaces = result.groups()[0].surfaces();
    assert_eq!(surfaces.len(), sources.len());
    for (index, (surface, pixels)) in surfaces.iter().zip(&sources).enumerate() {
        let output = surface.as_bytes().expect("pixels");
        assert!(output.as_ref() == pixels.as_slice(), "image {index}");
    }

    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .expect("decoding must not start the global pool");
}
