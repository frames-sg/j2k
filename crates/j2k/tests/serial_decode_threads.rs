// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rayon's global pool is built once per process, so this file holds a single
//! test.

use core::convert::Infallible;

use j2k::{
    CpuDecodeParallelism, ImageDecodeRows, J2kDecoder, J2kScratchPool, PixelFormat, Rect, RowSink,
};
use j2k_native::EncodeOptions;

const WIDTH: u32 = 512;
const HEIGHT: u32 = 512;

struct DiscardRows;

impl RowSink<u8> for DiscardRows {
    type Error = Infallible;

    fn write_row(&mut self, _y: u32, _row: &[u8]) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Encodes on a pool of its own, which leaves the global one alone.
fn codestream(reversible: bool, use_ht_block_coding: bool) -> Vec<u8> {
    let pixels: Vec<u8> = (0..WIDTH * HEIGHT * 3)
        .map(|index| (index.wrapping_mul(0x9e37_79b9) >> 24) as u8)
        .collect();
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("encode pool")
        .install(|| {
            j2k_native::encode(
                &pixels,
                WIDTH,
                HEIGHT,
                3,
                8,
                false,
                &EncodeOptions {
                    reversible,
                    use_ht_block_coding,
                    num_decomposition_levels: 3,
                    ..EncodeOptions::default()
                },
            )
        })
        .expect("encode fixture")
}

fn decode_serially(bytes: &[u8], policy: CpuDecodeParallelism) {
    let decoder = || {
        let mut decoder = J2kDecoder::new(bytes).expect("decoder");
        decoder.set_cpu_decode_parallelism(policy);
        decoder
    };

    let stride = WIDTH as usize * 3;
    let mut pixels = vec![0; stride * HEIGHT as usize];
    decoder()
        .decode_into(&mut pixels, stride, PixelFormat::Rgb8)
        .expect("packed decode");
    decoder()
        .decode_region_into(
            &mut J2kScratchPool::new(),
            &mut pixels,
            stride,
            PixelFormat::Rgb8,
            Rect {
                x: 32,
                y: 16,
                w: 400,
                h: 400,
            },
        )
        .expect("region decode");
    decoder()
        .decode_native_components()
        .expect("component decode");
    decoder().decode_rows(&mut DiscardRows).expect("row decode");
}

#[test]
fn serial_decodes_do_not_start_the_global_pool() {
    for (reversible, ht) in [(false, false), (true, false), (true, true)] {
        let bytes = codestream(reversible, ht);
        decode_serially(&bytes, CpuDecodeParallelism::Serial);
        #[cfg(not(feature = "parallel"))]
        {
            use j2k::{prepare_batch, BatchDecodeOptions, CpuBatchDecoder, EncodedImage};
            use std::sync::Arc;

            let mut pixels = vec![0; (WIDTH * HEIGHT * 3) as usize];
            let mut decoder = J2kDecoder::new(&bytes).expect("decoder");
            assert_eq!(
                decoder.cpu_decode_parallelism(),
                CpuDecodeParallelism::Serial
            );
            decoder
                .decode_into(&mut pixels, WIDTH as usize * 3, PixelFormat::Rgb8)
                .expect("default decode");
            decode_serially(&bytes, CpuDecodeParallelism::Auto);

            let mut options = BatchDecodeOptions::default();
            options.workers = std::num::NonZeroUsize::new(4);
            let inputs = vec![EncodedImage::full(Arc::from(bytes)); 3];
            let prepared = prepare_batch(inputs.clone(), options).expect("prepare");
            assert_eq!(prepared.errors(), []);
            let mut session = CpuBatchDecoder::new(options);
            let result = session.decode(inputs).expect("owned decode");
            assert_eq!(result.errors(), []);
        }
    }

    rayon::ThreadPoolBuilder::new()
        .build_global()
        .expect("a serial decode started the global pool");
}
