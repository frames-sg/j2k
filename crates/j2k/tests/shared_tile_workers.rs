// SPDX-License-Identifier: MIT OR Apache-2.0

//! The free batch API's retained workspaces are process-wide, so this binary
//! holds a single test to observe them without interference.

use std::num::NonZeroUsize;

use j2k::{
    decode_tiles_into, release_tile_batch_workspaces, retained_tile_batch_workspace_bytes,
    J2kDecoder, PixelFormat, TileBatchOptions, TileDecodeJob,
};
use j2k_native::{encode_htj2k, EncodeOptions};

#[test]
fn decode_tiles_into_retains_workspaces_until_released() {
    let pixels = (0..32_u32 * 32 * 3)
        .map(|index| u8::try_from((index * 11) & 0xff).expect("masked"))
        .collect::<Vec<_>>();
    let input = encode_htj2k(
        &pixels,
        32,
        32,
        3,
        8,
        false,
        &EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..EncodeOptions::default()
        },
    )
    .expect("encode RGB8 tile");
    let mut expected = std::iter::repeat_n(0_u8, pixels.len()).collect::<Vec<_>>();
    J2kDecoder::new(&input)
        .expect("reference decoder")
        .decode_into(&mut expected, 32 * 3, PixelFormat::Rgb8)
        .expect("reference decode");
    assert_eq!(retained_tile_batch_workspace_bytes(), 0);

    let mut outputs = (0..2)
        .map(|_| std::iter::repeat_n(0_u8, pixels.len()).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut jobs = outputs
        .iter_mut()
        .map(|out| TileDecodeJob {
            input: &input,
            out,
            stride: 32 * 3,
        })
        .collect::<Vec<_>>();
    decode_tiles_into(
        &mut jobs,
        PixelFormat::Rgb8,
        TileBatchOptions {
            workers: NonZeroUsize::new(2),
        },
    )
    .expect("batch decode");
    drop(jobs);
    assert!(outputs.iter().all(|out| *out == expected));
    assert!(retained_tile_batch_workspace_bytes() > 0);

    release_tile_batch_workspaces();
    assert_eq!(retained_tile_batch_workspace_bytes(), 0);

    kept_workspaces_spare_a_repeated_batch_its_large_allocations();
}

/// Once a batch of 384 x 384 RGB tiles has run, the next batch of the same
/// shape allocates no buffer of 1 MiB or more: every image-sized buffer
/// (component planes, Tier-1 coefficient storage, IDWT rows) is reused. The
/// coefficients alone of one such tile take 1.7 MiB.
fn kept_workspaces_spare_a_repeated_batch_its_large_allocations() {
    const SIDE: u32 = 384;
    let tiles = (0..3_u32)
        .map(|seed| {
            let pixels = (0..SIDE * SIDE * 3)
                .map(|index| {
                    u8::try_from((index * 7 + seed * 31 + index / 517) & 0xff).expect("masked")
                })
                .collect::<Vec<_>>();
            encode_htj2k(
                &pixels,
                SIDE,
                SIDE,
                3,
                8,
                false,
                &EncodeOptions {
                    reversible: true,
                    num_decomposition_levels: 3,
                    ..EncodeOptions::default()
                },
            )
            .expect("encode large RGB8 tile")
        })
        .collect::<Vec<_>>();
    let stride = SIDE as usize * 3;
    let mut outputs = (0..tiles.len())
        .map(|_| std::iter::repeat_n(0_u8, stride * SIDE as usize).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    // One worker, so the second call decodes on the workspace the first
    // call filled whatever the scheduling.
    let options = TileBatchOptions {
        workers: NonZeroUsize::new(1),
    };
    let decode = |outputs: &mut [Vec<u8>]| {
        let mut jobs = tiles
            .iter()
            .zip(outputs.iter_mut())
            .map(|(input, out)| TileDecodeJob { input, out, stride })
            .collect::<Vec<_>>();
        decode_tiles_into(&mut jobs, PixelFormat::Rgb8, options).expect("large batch");
    };
    decode(&mut outputs);
    let first = outputs.clone();
    let ((), stats) = j2k_alloc_probe::measure(|| decode(&mut outputs));
    assert_eq!(outputs, first);
    assert!(
        stats.largest_request_bytes < 1024 * 1024,
        "a repeated batch allocated a {} byte buffer",
        stats.largest_request_bytes
    );
    release_tile_batch_workspaces();
}
