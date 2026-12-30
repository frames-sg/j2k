// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{cell::OnceCell, sync::mpsc::sync_channel, time::Instant};

use j2k_metal::SubmittedMetalPreparedBatch;

use super::{
    encode_htj2k, require_success, resident_bytes, Arc, BatchDecodeOptions, BatchLayout, Criterion,
    EncodeOptions, EncodedImage, MetalBatchDecoder, Throughput, BATCH_SIZE,
};

// WHY: Each pass exceeds the 128-entry image plan cache.
const IMAGES: u32 = 192;

fn pixels(side: u32, index: u32) -> Vec<u8> {
    let mut state = 0xabcd_ef01 + index;
    let mut bytes = Vec::with_capacity((3 * side * side) as usize);
    for y in 0..side {
        for x in 0..side {
            for c in 0..3 {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                bytes.push((7 * x + 9 * y + 43 * c + index + (state & 63)).to_le_bytes()[0]);
            }
        }
    }
    bytes
}

fn fixtures(side: u32) -> Vec<EncodedImage> {
    let options = EncodeOptions {
        reversible: true,
        num_decomposition_levels: 3,
        guard_bits: 2,
        ..EncodeOptions::default()
    };
    (0..IMAGES)
        .map(|i| {
            let bytes = encode_htj2k(&pixels(side, i), side, side, 3, 8, false, &options)
                .expect("encode HT stream image");
            EncodedImage::full(Arc::from(bytes))
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Schedule {
    Synchronous,
    Queued,
    PrepareAhead,
}

fn decode(
    decoder: &mut MetalBatchDecoder,
    inputs: &[EncodedImage],
    schedule: Schedule,
    passes: u64,
    check_side: Option<u32>,
) {
    let mut image = 0;
    let mut finish = |submission: SubmittedMetalPreparedBatch| {
        let result = submission.wait().expect("complete HT stream batch");
        require_success(&result);
        assert_eq!(result.groups().len(), 1);
        let group = &result.groups()[0];
        assert_eq!(group.surfaces().len(), BATCH_SIZE);
        assert!(group.dispatch_report().ht_tier1 > 0);
        assert_eq!(group.dispatch_report().cpu_tier1_images, 0);
        if let Some(side) = check_side {
            for surface in group.surfaces() {
                let actual = surface.as_bytes().expect("verify stream output");
                assert_eq!(actual, pixels(side, image), "stream image {image}");
                image += 1;
            }
        }
        std::hint::black_box(resident_bytes(&result));
    };
    let (chunks, remainder) = inputs.as_chunks::<BATCH_SIZE>();
    assert!(remainder.is_empty());
    std::thread::scope(|scope| {
        let batches = || (0..passes).flat_map(|_| chunks);
        let (tx, rx) = sync_channel(1);
        if matches!(schedule, Schedule::PrepareAhead) {
            let options = decoder.options();
            scope.spawn(move || {
                for batch in batches() {
                    let prepared =
                        j2k::prepare_batch(batch.to_vec(), options).expect("prepare batch");
                    tx.send(prepared).expect("queue prepared batch");
                }
            });
        }
        let mut pending = None;
        for batch in batches() {
            let next = match schedule {
                Schedule::PrepareAhead => decoder.submit_prepared(&rx.recv().expect("next batch")),
                _ => decoder.submit_batch(batch.to_vec()),
            }
            .expect("submit HT stream batch");
            if matches!(schedule, Schedule::Synchronous) {
                finish(next);
            } else if let Some(oldest) = pending.replace(next) {
                finish(oldest);
            }
        }
        if let Some(last) = pending {
            finish(last);
        }
    });
    if check_side.is_some() {
        assert_eq!(image, IMAGES);
    }
}

pub(super) fn bench(criterion: &mut Criterion) {
    for side in [256, 512, 1024] {
        let inputs = OnceCell::new();
        let mut group = criterion.benchmark_group(format!("metal_ht_stream/{side}x{side}"));
        group.throughput(Throughput::Elements(u64::from(IMAGES * side * side)));
        for (label, schedule) in [
            ("synchronous", Schedule::Synchronous),
            ("queued", Schedule::Queued),
            ("prepare_ahead", Schedule::PrepareAhead),
        ] {
            let mut options = BatchDecodeOptions::default();
            options.layout = BatchLayout::Nhwc;
            let mut decoder = MetalBatchDecoder::system_default_with_options(options)
                .expect("Metal stream decoder");
            let mut verified = false;
            group.bench_function(label, |bencher| {
                let images = inputs.get_or_init(|| fixtures(side));
                if !verified {
                    decode(&mut decoder, images, schedule, 1, Some(side));
                    verified = true;
                }
                bencher.iter_custom(|passes| {
                    let start = Instant::now();
                    decode(&mut decoder, images, schedule, passes, None);
                    start.elapsed()
                });
            });
        }
        group.finish();
    }
}
