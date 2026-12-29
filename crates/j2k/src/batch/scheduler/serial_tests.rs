// SPDX-License-Identifier: MIT OR Apache-2.0

//! A build without `parallel` links no rayon, so a batch has to decode inline
//! on the thread that called it. The scheduler records which thread ran the
//! last batch so this module can assert that instead of assuming it.

use std::thread;

use crate::{decode_tiles_into, PixelFormat, TileBatchOptions, TileDecodeJob};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;

fn fixture() -> (Vec<u8>, Vec<u8>) {
    let pixels: Vec<u8> = (0..WIDTH * HEIGHT)
        .map(|index| (index.wrapping_mul(17) & 0xff) as u8)
        .collect();
    let codestream = j2k_native::encode(
        &pixels,
        WIDTH,
        HEIGHT,
        1,
        8,
        false,
        &j2k_native::EncodeOptions {
            reversible: true,
            num_decomposition_levels: 2,
            ..j2k_native::EncodeOptions::default()
        },
    )
    .expect("encode fixture");
    (pixels, codestream)
}

#[test]
fn serial_decode_runs_inline_on_the_caller_thread() {
    let (pixels, codestream) = fixture();
    let caller = thread::current().id();
    let (before, _) = super::dynamic::serial_inline_snapshot();

    let stride = WIDTH as usize;
    let mut output = vec![0_u8; stride * HEIGHT as usize];
    let mut jobs = [TileDecodeJob {
        input: &codestream,
        out: &mut output,
        stride,
    }];
    let outcomes = decode_tiles_into(&mut jobs, PixelFormat::Gray8, TileBatchOptions::default())
        .expect("decode tiles");

    let (after, ran_on) = super::dynamic::serial_inline_snapshot();
    assert_eq!(outcomes.len(), 1, "one outcome per tile");
    assert_eq!(
        (outcomes[0].decoded.w, outcomes[0].decoded.h),
        (WIDTH, HEIGHT)
    );
    assert!(outcomes[0].warnings.is_empty(), "no decode warnings");
    assert_eq!(output, pixels, "decoded bytes match the source");
    assert!(after > before, "the serial inline scheduler ran");
    assert_eq!(ran_on, Some(caller), "decode ran on the caller's thread");
}
