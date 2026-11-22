// SPDX-License-Identifier: MIT OR Apache-2.0

//! The staged route, which groups no longer take by default (see
//! `cpu_execute::STAGES_ENTROPY_ACROSS_IMAGES`): its retained arena, its
//! cross-image dispatch and its pass buckets still decode what each image
//! decodes on its own.

use std::num::NonZeroUsize;
use std::sync::Arc;

use j2k_native::{encode_htj2k, EncodeOptions};
use j2k_test_support::{
    openhtj2k_refinement_fixture, openhtj2k_refinement_odd_fixture, openhtj2k_sigprop_fixture,
    openhtj2k_sigprop_overlap_fixture,
};

use super::cpu_execute::StageEntropyForTest;
use super::{prepare_batch, BatchDecodeOptions, BatchLayout, CpuBatchDecoder, EncodedImage};

fn one_worker(layout: BatchLayout) -> BatchDecodeOptions {
    BatchDecodeOptions {
        layout,
        workers: NonZeroUsize::new(1),
        ..BatchDecodeOptions::default()
    }
}

fn htj2k_gray8(width: u32, height: u32, num_layers: u8, reversible: bool) -> Arc<[u8]> {
    let pixels = (0..width * height)
        .map(|index| u8::try_from((index * 73 + index / 7) & 0xff).expect("masked"))
        .collect::<Vec<_>>();
    let encoded = encode_htj2k(
        &pixels,
        width,
        height,
        1,
        8,
        false,
        &EncodeOptions {
            reversible,
            num_decomposition_levels: u8::from(reversible),
            guard_bits: 2,
            num_layers,
            use_mct: false,
            ..EncodeOptions::default()
        },
    )
    .expect("encode HTJ2K gray8");
    Arc::from(encoded)
}

/// Repeated decodes of one staged group share one retained compressed arena,
/// dispatch every flattened code-block as scheduler work in one window per
/// decode, and allocate one dense output per group.
#[test]
fn staged_group_uses_one_flattened_arena_and_one_direct_output_allocation() {
    let options = one_worker(BatchLayout::Nchw);
    let encoded = htj2k_gray8(16, 16, 1, true);
    let prepared = prepare_batch(
        vec![
            EncodedImage::full(Arc::clone(&encoded)),
            EncodedImage::full(encoded),
        ],
        options,
    )
    .expect("prepare repeated group");
    let payloads = u64::try_from(
        prepared.groups()[0].images()[0]
            .htj2k_plan()
            .expect("HT offset plan")
            .payload_count(),
    )
    .expect("payload count");
    let mut unstaged = CpuBatchDecoder::new(options);
    let reference = unstaged
        .decode_prepared(&prepared)
        .expect("per-image decode");
    assert_eq!(unstaged.workspace_stats().flattened_group_plans(), 0);

    let _staged = StageEntropyForTest::hold();
    let mut session = CpuBatchDecoder::new(options);
    let first = session
        .decode_prepared(&prepared)
        .expect("first staged decode");
    let first_stats = session.workspace_stats();
    let second = session
        .decode_prepared(&prepared)
        .expect("second staged decode");
    let second_stats = session.workspace_stats();

    assert!(first.errors().is_empty(), "{:?}", first.errors());
    assert_eq!(first.groups(), reference.groups());
    assert_eq!(second.groups(), reference.groups());
    assert_eq!(first_stats.flattened_group_plans(), 1);
    assert_eq!(first_stats.flattened_payload_jobs(), 2 * payloads);
    assert_eq!(first_stats.entropy_job_dispatches(), 2 * payloads);
    assert_eq!(first_stats.cross_image_entropy_windows(), 1);
    assert_eq!(first_stats.output_group_allocations(), 1);
    assert_eq!(first_stats.output_compaction_copied_samples(), 0);
    assert!(first_stats.retained_compressed_arena_bytes() > 0);
    assert_eq!(second_stats.flattened_group_plans(), 2);
    assert_eq!(second_stats.entropy_job_dispatches(), 4 * payloads);
    assert_eq!(second_stats.cross_image_entropy_windows(), 2);
    assert_eq!(second_stats.output_group_allocations(), 2);
    assert_eq!(second_stats.compressed_arena_reuses(), 1);
    assert_eq!(
        second_stats.retained_compressed_arena_bytes(),
        first_stats.retained_compressed_arena_bytes()
    );
}

/// Cleanup-only, `SigProp` and `MagRef` code-blocks, generated and from
/// `OpenHTJ2K`, decode on the staged route's pass buckets to the samples each
/// image decodes to on its own.
#[test]
fn staged_pass_buckets_decode_what_each_image_decodes_alone() {
    let options = one_worker(BatchLayout::Nhwc);
    let inputs = vec![
        EncodedImage::full(htj2k_gray8(8, 8, 1, false)),
        EncodedImage::full(htj2k_gray8(8, 8, 2, false)),
        EncodedImage::full(htj2k_gray8(8, 8, 3, false)),
        EncodedImage::full(Arc::from(openhtj2k_refinement_fixture())),
        EncodedImage::full(Arc::from(openhtj2k_refinement_odd_fixture())),
        EncodedImage::full(Arc::from(openhtj2k_sigprop_fixture())),
        EncodedImage::full(Arc::from(openhtj2k_sigprop_overlap_fixture())),
    ];
    let prepared = prepare_batch(inputs, options).expect("prepare HT pass matrix");
    assert!(prepared.errors().is_empty(), "{:?}", prepared.errors());
    let reference = CpuBatchDecoder::new(options)
        .decode_prepared(&prepared)
        .expect("per-image decode");

    let _staged = StageEntropyForTest::hold();
    let mut decoder = CpuBatchDecoder::new(options);
    let staged = decoder.decode_prepared(&prepared).expect("staged decode");
    assert!(staged.errors().is_empty(), "{:?}", staged.errors());
    assert_eq!(staged.groups(), reference.groups());
    let stats = decoder.workspace_stats();
    assert!(stats.flattened_group_plans() > 0);
    assert_eq!(
        stats.flattened_payload_jobs(),
        stats.flattened_cleanup_jobs()
            + stats.flattened_sigprop_jobs()
            + stats.flattened_magref_jobs()
    );
    assert!(stats.flattened_cleanup_jobs() > 0);
    assert!(stats.flattened_sigprop_jobs() > 0);
    assert!(stats.flattened_magref_jobs() > 0);
    assert_eq!(stats.flattened_classic_jobs(), 0);
}
