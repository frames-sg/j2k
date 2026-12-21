// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared J2K CPU-operation fixtures for accelerator tests.

use std::sync::Arc;

use j2k::{
    BatchDecodeOptions, BatchLayout, CpuBatchDecoder, CpuBatchSamples, EncodedImage, PreparedBatch,
    PreparedImageOperation,
};
use j2k_core::Rect;
use j2k_native::{encode, encode_htj2k, EncodeOptions};

use crate::fixtures::Htj2kRgbaAlpha;
use crate::rgba::{wrap_rgba_jp2, wrap_rgba_jph};

/// Decoded rectangle and native sample bytes of one prepared operation.
pub type DecodedOperation = (Rect, Vec<u8>);

/// Batch options with the requested interleaved or planar layout.
pub fn batch_options(layout: BatchLayout) -> BatchDecodeOptions {
    let mut options = BatchDecodeOptions::default();
    options.layout = layout;
    options
}

/// Build the odd-sized textured fixture used by exact accelerator operations.
///
/// # Panics
///
/// Panics if the native fixture encoder or RGBA container writer fails.
pub fn deep_textured(components: u16, ht: bool, reversible: bool) -> Arc<[u8]> {
    let (width, height) = (301_u32, 259_u32);
    let pixels: Vec<u8> = (0..width * height * u32::from(components))
        .map(|index| {
            let pixel = index / u32::from(components);
            let (x, y) = (pixel % width, pixel / width);
            u8::try_from((x * 7 + y * 13 + (x * y) / 5 + index % 3 * 41) & 0xff).expect("masked")
        })
        .collect();
    let options = EncodeOptions {
        reversible,
        use_mct: components == 3,
        num_decomposition_levels: 5,
        code_block_width_exp: 4,
        code_block_height_exp: 4,
        ..EncodeOptions::default()
    };
    let encoder = if ht { encode_htj2k } else { encode };
    let codestream = encoder(&pixels, width, height, components, 8, false, &options)
        .expect("encode deep textured fixture");
    if components != 4 {
        return codestream.into();
    }
    if ht {
        wrap_rgba_jph(&codestream, Htj2kRgbaAlpha::Straight).into()
    } else {
        wrap_rgba_jp2(&codestream, Htj2kRgbaAlpha::Straight).into()
    }
}

/// Prepare one full-image fixture for operation tests.
///
/// # Panics
///
/// Panics if preparation rejects the valid fixture.
pub fn prepare_single(bytes: Arc<[u8]>, layout: BatchLayout) -> PreparedBatch {
    let prepared = j2k::prepare_batch(vec![EncodedImage::full(bytes)], batch_options(layout))
        .expect("prepare source");
    assert!(prepared.errors().is_empty(), "{:?}", prepared.errors());
    prepared
}

/// Exact full, edge and interior operations used by CUDA and Metal parity tests.
pub fn exact_operations(prepared: &PreparedBatch) -> Vec<PreparedImageOperation<'_>> {
    let image = &prepared.groups()[0].images()[0];
    let full = Rect::full((301, 259));
    let edge = Rect {
        x: 260,
        y: 200,
        w: 41,
        h: 59,
    };
    let interior = Rect {
        x: 37,
        y: 21,
        w: 129,
        h: 97,
    };
    [
        (full, 0),
        (full, 4),
        (full, 5),
        (edge, 0),
        (edge, 4),
        (interior, 2),
        (interior, 5),
    ]
    .into_iter()
    .map(|(roi, levels)| PreparedImageOperation::new(image, roi, levels))
    .collect()
}

/// Decode prepared operations through the CPU oracle in the requested layout.
///
/// # Panics
///
/// Panics if the valid fixture is rejected or does not produce 8-bit samples.
pub fn cpu_operations(
    operations: &[PreparedImageOperation<'_>],
    layout: BatchLayout,
) -> Vec<DecodedOperation> {
    let result = CpuBatchDecoder::new(batch_options(layout))
        .decode_operations(operations)
        .expect("CPU operation oracle");
    assert!(result.errors().is_empty(), "{:?}", result.errors());
    let mut images = vec![(Rect::full((0, 0)), Vec::new()); operations.len()];
    for group in result.groups() {
        let CpuBatchSamples::U8(samples) = group.samples() else {
            panic!("8-bit fixtures decode to U8");
        };
        let per_image = samples.len() / group.source_indices().len();
        for (position, &index) in group.source_indices().iter().enumerate() {
            images[index] = (
                group.decoded_rects()[position],
                samples[position * per_image..][..per_image].to_vec(),
            );
        }
    }
    images
}
