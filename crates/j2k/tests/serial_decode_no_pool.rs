// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(not(feature = "parallel"))]

use core::num::NonZeroUsize;

use j2k::{
    decode_tiles_into, BatchDecodeOptions, CpuBatchDecoder, PixelFormat, TileBatchOptions,
    TileDecodeJob,
};
use j2k_native::{encode, EncodeOptions};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;

fn fixture() -> (Vec<u8>, Vec<u8>) {
    let pixels: Vec<u8> = (0..WIDTH * HEIGHT)
        .map(|index| (index.wrapping_mul(17) & 0xff) as u8)
        .collect();
    let codestream = encode(
        &pixels,
        WIDTH,
        HEIGHT,
        1,
        8,
        false,
        &EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..EncodeOptions::default()
        },
    )
    .expect("encode fixture");
    (pixels, codestream)
}

#[test]
fn serial_decode_reproduces_the_source_bytes() {
    let (pixels, codestream) = fixture();

    let stride = WIDTH as usize;
    let mut output = vec![0_u8; stride * HEIGHT as usize];
    let mut jobs = [TileDecodeJob {
        input: &codestream,
        out: &mut output,
        stride,
    }];
    let outcomes = decode_tiles_into(&mut jobs, PixelFormat::Gray8, TileBatchOptions::default())
        .expect("decode tiles");

    assert_eq!(outcomes.len(), 1, "one outcome per tile");
    assert_eq!(
        (outcomes[0].decoded.w, outcomes[0].decoded.h),
        (WIDTH, HEIGHT)
    );
    assert!(outcomes[0].warnings.is_empty(), "no decode warnings");
    assert_eq!(output, pixels, "decoded bytes match the source");
}

#[test]
fn a_serial_session_retains_one_worker_even_when_more_are_requested() {
    let mut options = BatchDecodeOptions::default();
    options.workers = NonZeroUsize::new(4);
    let decoder = CpuBatchDecoder::new(options);
    assert_eq!(decoder.retained_worker_count(), 1);
}
