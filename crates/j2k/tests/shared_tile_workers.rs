// SPDX-License-Identifier: MIT OR Apache-2.0

//! The free batch API's retained workspaces are process-wide, so this binary
//! holds a single test to observe them without interference.

use std::num::NonZeroUsize;

use j2k::{
    decode_tiles_into, encode_j2k_lossless, release_tile_batch_workspaces,
    retained_tile_batch_workspace_bytes, EncodeBackendPreference, J2kBlockCodingMode, J2kDecoder,
    J2kEncodeValidation, J2kLosslessEncodeOptions, J2kLosslessSamples, PixelFormat,
    TileBatchOptions, TileDecodeJob,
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
    late_gray16_images_keep_streaming();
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

/// 512 x 512 12-bit HTJ2K images, lossless: a 16-bit output this size streams
/// its rows on one thread.
fn gray12_ct_like_inputs(count: u32) -> Vec<Vec<u8>> {
    const SIDE: u32 = 512;
    let mut options = J2kLosslessEncodeOptions::default();
    options.backend = EncodeBackendPreference::CpuOnly;
    options.validation = J2kEncodeValidation::External;
    options.block_coding_mode = J2kBlockCodingMode::HighThroughput;
    (0..count)
        .map(|seed| {
            let pixels = (0..SIDE * SIDE)
                .flat_map(|index| {
                    let (x, y) = (index % SIDE, index / SIDE);
                    let noise = index.wrapping_mul(2_654_435_761) >> 28;
                    let sample = (x * 5 + y * 3 + seed * 97 + noise) & 0x0fff;
                    u16::try_from(sample).expect("12 bits").to_ne_bytes()
                })
                .collect::<Vec<_>>();
            let samples =
                J2kLosslessSamples::new(&pixels, SIDE, SIDE, 1, 12, false).expect("gray12 samples");
            encode_j2k_lossless(samples, &options)
                .expect("encode gray12 image")
                .codestream
        })
        .collect()
}

/// With the codec's own worker count and more images than workers, the
/// HTJ2K images claimed late in the batch, which may decode in parallel,
/// still stream their 16-bit rows as on one thread instead of filling
/// whole-image planes: a repeated batch allocates no buffer of 512 KiB or more. A
/// streamed image allocates its 256 KiB of band coefficients; the planes of
/// one take 1 MiB.
fn late_gray16_images_keep_streaming() {
    const SIDE: usize = 512;
    let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    // Two images more than workers: at least one claim comes after the first
    // round, with fewer images left than other workers.
    let inputs = gray12_ct_like_inputs(u32::try_from(cores + 2).expect("core count"));
    let stride = SIDE * 2;
    let mut expected = inputs
        .iter()
        .map(|_| std::iter::repeat_n(0_u8, stride * SIDE).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    for (input, out) in inputs.iter().zip(expected.iter_mut()) {
        J2kDecoder::new(input)
            .expect("reference decoder")
            .decode_into(out, stride, PixelFormat::Gray16)
            .expect("reference decode");
    }
    for workers in [NonZeroUsize::new(1), None] {
        let options = TileBatchOptions { workers };
        let mut outputs = expected
            .iter()
            .map(|out| std::iter::repeat_n(0_u8, out.len()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let decode = |outputs: &mut [Vec<u8>]| {
            let mut jobs = inputs
                .iter()
                .zip(outputs.iter_mut())
                .map(|(input, out)| TileDecodeJob { input, out, stride })
                .collect::<Vec<_>>();
            decode_tiles_into(&mut jobs, PixelFormat::Gray16, options).expect("gray16 batch");
        };
        decode(&mut outputs);
        decode(&mut outputs);
        let ((), stats) = j2k_alloc_probe::measure(|| decode(&mut outputs));
        assert_eq!(outputs, expected, "workers {workers:?}");
        assert!(
            stats.largest_request_bytes < 512 * 1024,
            "workers {workers:?}: a repeated batch allocated a {} byte buffer",
            stats.largest_request_bytes
        );
        release_tile_batch_workspaces();
    }
}
