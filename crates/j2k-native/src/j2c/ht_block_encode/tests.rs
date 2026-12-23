// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::{vec, vec::Vec};

use super::{
    collect_encode_distribution, ht_worker_allocation, select_tile_code_block_candidates,
    try_encode_code_block, try_encode_code_block_candidate_sets_with_workspace,
    try_encode_code_block_set_with_workspace, try_encode_code_block_with_passes,
    try_encode_code_block_with_passes_in_workspace, HtCandidateRange, HtEncodeWorkspace, HtSet,
};
use crate::j2c::coefficient_view::CoefficientBlockView;
use crate::measures::{Dimensions, HtSegmentLengths};

#[test]
fn reusable_workspace_is_byte_exact_across_shrinking_and_growing_blocks() {
    let large = (0_i32..64 * 64)
        .map(|index| match index % 5 {
            0 => 0,
            1 => index & 255,
            2 => -(index & 127),
            3 => 31 - (index & 63),
            _ => index & 7,
        })
        .collect::<Vec<_>>();
    let small = [0, 3, -2, 1];
    let mut workspace = HtEncodeWorkspace::new();

    for (coefficients, width, height) in [
        (large.as_slice(), 64, 64),
        (small.as_slice(), 2, 2),
        (large.as_slice(), 64, 64),
    ] {
        let expected = try_encode_code_block_with_passes(coefficients, width, height, 10, 1)
            .expect("fresh-workspace encode");
        let actual = try_encode_code_block_with_passes_in_workspace(
            coefficients,
            width,
            height,
            10,
            1,
            None,
            &mut workspace,
        )
        .expect("reused-workspace encode");
        assert_eq!(actual.bytes, expected.bytes);
        assert_eq!(actual.pass_count, expected.pass_count);
        assert_eq!(actual.zero_bit_planes, expected.zero_bit_planes);
        assert_eq!(actual.ht_lengths.cleanup, expected.ht_lengths.cleanup);
        assert_eq!(actual.ht_lengths.refinement, expected.ht_lengths.refinement);
    }
}

#[test]
fn ht_strided_block_is_byte_exact_for_cleanup_and_refinement_passes() {
    const WIDTH: usize = 7;
    const HEIGHT: usize = 5;
    const STRIDE: usize = 12;
    const OFFSET: usize = 14;
    let contiguous = (0_i32..i32::try_from(WIDTH * HEIGHT).expect("test size fits i32"))
        .map(|index| match index % 6 {
            0 => 0,
            1 => index * 5,
            2 => -(index * 3),
            3 => 31 - index,
            4 => -17 + index,
            _ => index / 2,
        })
        .collect::<Vec<_>>();
    let mut padded = vec![i32::MIN; OFFSET + STRIDE * HEIGHT + 7];
    for y in 0..HEIGHT {
        padded[OFFSET + y * STRIDE..OFFSET + y * STRIDE + WIDTH]
            .copy_from_slice(&contiguous[y * WIDTH..(y + 1) * WIDTH]);
    }
    let view = CoefficientBlockView::try_new(&padded, OFFSET, WIDTH, HEIGHT, STRIDE)
        .expect("valid strided HT block");

    for coding_passes in [1, 3] {
        let expected = try_encode_code_block_with_passes(
            &contiguous,
            u32::try_from(WIDTH).expect("test width fits u32"),
            u32::try_from(HEIGHT).expect("test height fits u32"),
            10,
            coding_passes,
        )
        .expect("contiguous HT encode");
        let mut workspace = HtEncodeWorkspace::new();
        let actual = HtSet::finest(10, coding_passes)
            .encode(view, None, false, &mut workspace)
            .expect("strided HT encode");

        assert_eq!(actual.bytes, expected.bytes);
        assert_eq!(actual.pass_count, expected.pass_count);
        assert_eq!(actual.zero_bit_planes, expected.zero_bit_planes);
        assert_eq!(actual.ht_lengths.cleanup, expected.ht_lengths.cleanup);
        assert_eq!(actual.ht_lengths.refinement, expected.ht_lengths.refinement);
    }
}

/// Encode `coefficients` with `passes` coding passes. Returns the refinement
/// bytes and what the decoder makes of the block.
fn refinement_round_trip(
    coefficients: &[i32],
    width: u32,
    height: u32,
    passes: u8,
) -> (Vec<u8>, Vec<f32>) {
    const BITPLANES: u8 = 5;
    let encoded = try_encode_code_block_with_passes(coefficients, width, height, BITPLANES, passes)
        .expect("HT refinement encode");
    let mut decoded = vec![0.0; coefficients.len()];
    crate::decode_ht_code_block_scalar(
        crate::HtCodeBlockDecodeJob {
            data: &encoded.bytes,
            cleanup_length: encoded.ht_lengths.cleanup,
            refinement_length: encoded.ht_lengths.refinement,
            width,
            height,
            output_stride: width as usize,
            missing_bit_planes: encoded.zero_bit_planes,
            number_of_coding_passes: encoded.pass_count,
            num_bitplanes: BITPLANES,
            roi_shift: 0,
            stripe_causal: false,
            strict: true,
            dequantization_step: 1.0,
        },
        &mut decoded,
    )
    .expect("HT refinement decode");
    let refinement = encoded.bytes[encoded.ht_lengths.cleanup as usize..].to_vec();
    (refinement, decoded)
}

#[test]
fn sigprop_reads_the_stripe_above_for_every_column_group() {
    // One block of 6 x 4 samples, worked through by hand from T.814 7.4.
    #[rustfmt::skip]
    let block = [
        1,  1, -13, 0, -1,  0,
        0,  0,   3, 0,  1, -1,
        1,  1,  -1, 1,  0,  9,
        0,  1,  -1, 0,  1,  3,
    ];
    let (refinement, _) = refinement_round_trip(&block, 6, 4, 2);
    assert_eq!(refinement, [0x3D, 0x61, 0x95]);

    for (width, height) in [(4_u32, 64_u32), (8, 4), (8, 8), (33, 19), (64, 64)] {
        let coefficients: Vec<i32> = (0..width * height)
            .map(|idx| {
                let mix = idx.wrapping_mul(0x9E37_79B1) >> 16;
                let magnitude = match mix & 7 {
                    0..=2 => 0,
                    3..=6 => 1,
                    _ => i32::try_from((mix >> 3) & 15).expect("four bits"),
                };
                if (mix >> 8) & 1 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect();
        for passes in [2, 3] {
            let (_, decoded) = refinement_round_trip(&coefficients, width, height, passes);
            for (index, (&source, &sample)) in coefficients.iter().zip(&decoded).enumerate() {
                // Isolated ones are not coded; everything else keeps its sign.
                let kept = if sample == 0.0 {
                    source.abs() <= 1
                } else {
                    source != 0 && (sample < 0.0) == (source < 0)
                };
                assert!(
                    kept,
                    "{width}x{height}, {passes} passes: sample {index} is {source}, decoded {sample}"
                );
            }
        }
    }
}

#[test]
fn all_zero_distribution_input_remains_a_zero_distribution() {
    for bitplanes in [0, 1] {
        let distribution = collect_encode_distribution(&[0], 1, 1, bitplanes)
            .expect("all-zero distribution input is valid");
        assert_eq!(distribution.total_quads, 0);
        assert_eq!(distribution.mag_sign_calls, 0);
        assert_eq!(distribution.mag_sign_encoded_samples, 0);
    }
}

#[test]
fn maximum_axis_code_blocks_encode_without_marker_row_overflow() {
    for (width, height) in [(1024_u32, 4_u32), (4, 1024)] {
        let mut coefficients = vec![0_i32; width as usize * height as usize];
        coefficients[0] = 3;
        let last = coefficients.len() - 1;
        coefficients[last] = -2;
        let encoded = try_encode_code_block_with_passes(&coefficients, width, height, 2, 3)
            .expect("maximum-axis HT block encodes");
        assert_eq!(encoded.pass_count, 3);
        assert!(encoded.ht_lengths.cleanup > 0);
        assert!(encoded.bytes.len() <= encoded.bytes.capacity());
    }
}

#[test]
fn cleanup_encode_distribution_counts_quads_and_mag_sign_payloads() {
    let coefficients: Vec<i32> = (0..8 * 6)
        .map(|index| {
            if index % 7 == 0 {
                0
            } else {
                let value = ((index * 29) & 0x1ff) - 255;
                if index % 3 == 0 {
                    -value
                } else {
                    value
                }
            }
        })
        .collect();

    let distribution =
        collect_encode_distribution(&coefficients, 8, 6, 10).expect("collect distribution");

    assert_eq!(distribution.total_quads, 12);
    assert_eq!(distribution.initial_quads, 4);
    assert_eq!(distribution.non_initial_quads, 8);
    assert_eq!(distribution.rho_counts.iter().sum::<u64>(), 12);
    assert_eq!(distribution.initial_rho_counts.iter().sum::<u64>(), 4);
    assert_eq!(distribution.non_initial_rho_counts.iter().sum::<u64>(), 8);
    assert_eq!(distribution.non_initial_u_q_counts.iter().sum::<u64>(), 8);
    assert!(distribution.mag_sign_calls > 0);
    assert!(distribution.mag_sign_encoded_samples > 0);
}

#[cfg(feature = "std")]
#[test]
#[ignore = "prints HT cleanup encode rho/e_q/u_q distribution for manual tuning"]
fn ht_cleanup_encode_distribution_report() {
    fn nonzero_histogram<const N: usize>(counts: &[u64; N]) -> Vec<(usize, u64)> {
        counts
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, count)| count != 0)
            .collect()
    }

    let coefficients: Vec<i32> = (0usize..64 * 64)
        .map(|index| {
            let value = i32::try_from(((index * 73) ^ (index >> 2)) & 0x01ff)
                .expect("masked test coefficient fits i32")
                - 255;
            if index % 13 == 0 {
                0
            } else {
                value
            }
        })
        .collect();
    let distribution =
        collect_encode_distribution(&coefficients, 64, 64, 10).expect("collect distribution");

    let mut rho_u_q = Vec::new();
    for (rho, counts) in distribution.non_initial_rho_u_q_counts.iter().enumerate() {
        for (u_q, count) in counts.iter().copied().enumerate() {
            if count != 0 {
                rho_u_q.push((rho, u_q, count));
            }
        }
    }
    rho_u_q.sort_by_key(|&(_, _, count)| core::cmp::Reverse(count));

    println!(
        "quads total={} initial={} non_initial={}",
        distribution.total_quads, distribution.initial_quads, distribution.non_initial_quads
    );
    println!("rho={:?}", nonzero_histogram(&distribution.rho_counts));
    println!(
        "non_initial_u_q={:?}",
        nonzero_histogram(&distribution.non_initial_u_q_counts)
    );
    println!(
        "non_initial_e_qmax={:?}",
        nonzero_histogram(&distribution.non_initial_e_qmax_counts)
    );
    println!(
        "non_initial_kappa={:?}",
        nonzero_histogram(&distribution.non_initial_kappa_counts)
    );
    println!(
        "mag_sign_sample_bits={:?}",
        nonzero_histogram(&distribution.mag_sign_sample_bit_counts)
    );
    println!(
        "top_non_initial_rho_u_q={:?}",
        &rho_u_q[..rho_u_q.len().min(8)]
    );
}

#[test]
fn test_encode_cleanup_only_nonzero_block() {
    let encoded = try_encode_code_block(&[1], 1, 1, 5).expect("encode HT block");
    assert_eq!(encoded.pass_count, 1);
    assert_eq!(encoded.zero_bit_planes, 4);
    assert!(encoded.bytes.len() >= 2);
}

#[test]
fn explicit_cleanup_bitplane_selects_the_requested_ht_set() {
    let coefficients = [0, 7, -6, 3];
    let mut workspace = HtEncodeWorkspace::new();

    let coarse =
        try_encode_code_block_set_with_workspace(&coefficients, 2, 2, 8, 2, 3, &mut workspace)
            .expect("encode p=2 HT set");
    let fine =
        try_encode_code_block_set_with_workspace(&coefficients, 2, 2, 8, 1, 3, &mut workspace)
            .expect("encode p=1 HT set");

    assert_eq!(coarse.zero_bit_planes, 5);
    assert_eq!(fine.zero_bit_planes, 6);
    assert_eq!(coarse.pass_count, 3);
    assert_eq!(fine.pass_count, 3);
    assert_eq!(
        coarse.sig_prop_length + coarse.mag_ref_length,
        coarse.ht_lengths.refinement
    );
    assert_eq!(
        fine.sig_prop_length + fine.mag_ref_length,
        fine.ht_lengths.refinement
    );
    assert!(coarse.error_reductions.iter().all(|delta| *delta > 0.0));
    assert!(fine.error_reductions.iter().all(|delta| *delta > 0.0));
    assert_ne!(coarse.bytes, fine.bytes);
}

#[test]
fn explicit_cleanup_bitplane_rejects_impossible_refinement() {
    let mut workspace = HtEncodeWorkspace::new();
    for bitplanes in [0, 1] {
        let error =
            try_encode_code_block_set_with_workspace(&[0], 1, 1, bitplanes, 0, 2, &mut workspace)
                .expect_err("p=0 has no lower refinement bitplane");
        assert!(matches!(error, crate::EncodeError::InvalidInput { .. }));
    }
}

#[test]
fn zero_bitplane_candidates_are_empty_and_reject_nonzero_coefficients() {
    let mut workspace = HtEncodeWorkspace::new();
    let candidates =
        try_encode_code_block_candidate_sets_with_workspace(&[0; 4], 2, 2, 0, &mut workspace)
            .expect("an all-zero subband needs no coded bitplanes");
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].bytes, [] as [u8; 0]);
    assert_eq!(candidates[0].pass_count, 0);
    assert_eq!(candidates[0].zero_bit_planes, 0);
    assert_eq!(candidates[0].ht_lengths.cleanup, 0);
    assert_eq!(candidates[0].ht_lengths.refinement, 0);
    assert_eq!(
        try_encode_code_block_candidate_sets_with_workspace(&[0, 1, 0, 0], 2, 2, 0, &mut workspace)
            .unwrap_err(),
        crate::EncodeError::InvalidInput {
            what: "HTJ2K block magnitude exceeds configured bitplane count",
        }
    );
}

#[test]
fn bounded_candidate_generation_produces_two_consecutive_ht_sets() {
    let coefficients = [0, 7, -6, 3];
    let mut workspace = HtEncodeWorkspace::new();

    let candidates =
        try_encode_code_block_candidate_sets_with_workspace(&coefficients, 2, 2, 8, &mut workspace)
            .expect("encode bounded HT candidates");

    assert_eq!(candidates.len(), 2);
    assert_eq!(candidates[0].zero_bit_planes, 5);
    assert_eq!(candidates[1].zero_bit_planes, 6);
    assert!(candidates.iter().all(|candidate| candidate.pass_count == 3));
}

#[test]
fn tile_candidate_selection_spends_the_shared_budget_on_the_best_block() {
    let candidates = [
        synthetic_candidate(2, 4, [10.0, 10.0, 0.0]),
        synthetic_candidate(2, 1, [10.0, 100.0, 0.0]),
    ];
    let ranges = [
        HtCandidateRange { start: 0, len: 1 },
        HtCandidateRange { start: 1, len: 1 },
    ];

    let selected = select_tile_code_block_candidates(&candidates, &ranges, 5)
        .expect("tile candidate selection");

    assert_eq!(selected[0].candidate_index, 0);
    assert_eq!(selected[0].pass_count, 1);
    assert_eq!(selected[1].candidate_index, 1);
    assert_eq!(selected[1].pass_count, 2);
}

#[test]
fn tile_candidate_hull_can_switch_to_a_better_alternate_set() {
    let candidates = [
        synthetic_candidate(3, 2, [30.0, 5.0, 0.0]),
        synthetic_candidate(6, 0, [90.0, 0.0, 0.0]),
    ];
    let ranges = [HtCandidateRange { start: 0, len: 2 }];

    let selected = select_tile_code_block_candidates(&candidates, &ranges, 6)
        .expect("tile candidate selection");

    assert_eq!(selected[0].candidate_index, 1);
    assert_eq!(selected[0].pass_count, 1);
}

#[test]
fn tile_candidate_selection_keeps_the_cheapest_cleanup_when_under_budget() {
    let candidates = [
        synthetic_candidate(5, 0, [20.0, 0.0, 0.0]),
        synthetic_candidate(7, 0, [100.0, 0.0, 0.0]),
    ];
    let ranges = [HtCandidateRange { start: 0, len: 2 }];

    let selected = select_tile_code_block_candidates(&candidates, &ranges, 1)
        .expect("tile candidate selection");

    assert_eq!(selected[0].candidate_index, 0);
    assert_eq!(selected[0].pass_count, 1);
}

fn synthetic_candidate(
    cleanup_length: u32,
    refinement_length: u32,
    distortion: [f64; 3],
) -> crate::j2c::bitplane_encode::EncodedBlock {
    let sigprop_length = refinement_length.min(1);
    let magref_length = refinement_length - sigprop_length;
    let pass_count = 1 + u8::from(sigprop_length != 0) + u8::from(magref_length != 0);
    crate::j2c::bitplane_encode::EncodedBlock {
        bytes: vec![0; (cleanup_length + refinement_length) as usize],
        pass_count,
        zero_bit_planes: 0,
        ht_lengths: HtSegmentLengths {
            cleanup: cleanup_length,
            refinement: refinement_length,
        },
        sig_prop_length: sigprop_length,
        mag_ref_length: magref_length,
        error_reductions: distortion,
    }
}

/// Noise with as many bits as there are bit-planes, the longest that a block
/// can get, stays within what the encoder accounts for.
#[test]
fn coded_blocks_stay_within_their_allocation() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for (width, height) in [
        (1, 1),
        (3, 1),
        (1, 5),
        (7, 9),
        (64, 64),
        (1024, 4),
        (4, 1024),
    ] {
        for total_bitplanes in [1_u8, 2, 8, 24, 31] {
            for style in 0..3 {
                let samples: Vec<i32> = (0..width * height)
                    .map(|_| {
                        let word = next();
                        let mask = (1_u64 << total_bitplanes) - 1;
                        let magnitude = match style {
                            0 => word & mask,
                            1 => mask,
                            _ => (word & mask) | 1 << (total_bitplanes - 1),
                        };
                        let magnitude = i32::try_from(magnitude).expect("31 bits fit");
                        if word >> 63 == 0 {
                            magnitude
                        } else {
                            -magnitude
                        }
                    })
                    .collect();
                for passes in 1..=if total_bitplanes > 1 { 3 } else { 1 } {
                    let encoded = try_encode_code_block_with_passes(
                        &samples,
                        width,
                        height,
                        total_bitplanes,
                        passes,
                    )
                    .expect("encode noise");
                    let allocation = ht_worker_allocation(width as usize, height as usize, passes)
                        .expect("allocation");
                    assert!(
                        encoded.bytes.len() <= allocation.output_bytes,
                        "{width}x{height}, {total_bitplanes} bit-planes, {passes} passes: {}",
                        encoded.bytes.len()
                    );
                }
            }
        }
    }
    assert!(ht_worker_allocation(1, 1, 0).is_err());
    assert!(ht_worker_allocation(1, 1, 4).is_err());
}

/// Even samples leave nothing for the refinement passes to say. The block
/// still has as many passes as were asked for.
#[test]
fn refinement_without_content_is_short() {
    let samples: Vec<i32> = (0..256).map(|index| (index * 37 % 101 - 50) * 2).collect();
    for total_bitplanes in [8, 31] {
        let coded = |passes| {
            try_encode_code_block_with_passes(&samples, 16, 16, total_bitplanes, passes)
                .expect("encode")
        };
        let sigprop = coded(2);
        let (cleanup, refinement) = sigprop.bytes.split_at(sigprop.ht_lengths.cleanup as usize);
        assert_eq!(sigprop.pass_count, 2);
        assert_eq!(sigprop.zero_bit_planes, total_bitplanes - 2);
        assert_eq!(refinement, [0]);
        assert_eq!(
            (sigprop.ht_lengths.refinement, sigprop.sig_prop_length),
            (1, 1)
        );

        let magref = coded(3);
        assert_eq!(magref.pass_count, 3);
        assert_eq!(magref.bytes[..cleanup.len()], *cleanup);
    }
}

/// Encoder and decoder have to agree on which samples the refinement passes
/// code. With three passes down to bit-plane 0, every sample decodes to its own
/// value, but for a lone 1 or -1 that no pass codes. That one becomes 0.
#[test]
fn refinement_passes_code_the_samples_that_the_decoder_expects() {
    // Few samples above 1, so that it matters which of the others have a
    // significant neighbour.
    let sample = |seed: u32, every: u32, index: u32| {
        let hash = (index + 4099 * seed).wrapping_mul(0x9E37_79B1);
        let hash = (hash ^ hash >> 15).wrapping_mul(0x85EB_CA77) >> 16;
        let limit = if index.is_multiple_of(every) { 100 } else { 2 };
        (hash % (2 * limit - 1)).cast_signed() - (limit - 1).cast_signed()
    };
    for (width, height) in [(6_u32, 4_u32), (8, 8), (9, 13), (16, 5), (33, 31), (64, 64)] {
        for (seed, every) in (0..40).flat_map(|seed| [(seed, 7), (seed, 9), (seed, 31)]) {
            let samples: Vec<i32> = (0..width * height)
                .map(|index| sample(seed, every, index))
                .collect();
            let encoded =
                try_encode_code_block_with_passes(&samples, width, height, 8, 3).expect("encode");
            let mut words = vec![0; samples.len()];
            let block = crate::j2c::ht_block_decode::HtBlockToDecode {
                segments: crate::j2c::ht_block_decode::HtCodeBlockSegments::from_combined_payload(
                    &encoded.bytes,
                    encoded.ht_lengths.cleanup,
                    encoded.ht_lengths.refinement,
                )
                .expect("both segments"),
                size: Dimensions { width, height },
                zero_bit_planes: encoded.zero_bit_planes,
                magnitude_bit_planes: 8,
                pass_count: encoded.pass_count,
                vertically_causal: false,
                damage_is_error: true,
            };
            crate::j2c::ht_block_decode::HtBlockDecoder::new()
                .decode(&block, &mut words, width as usize)
                .expect("decode");
            for (index, (&sample, &word)) in samples.iter().zip(&words).enumerate() {
                let decoded = crate::j2c::ht_block_decode::coefficient_to_i32(word, 8);
                assert!(
                    decoded == sample || decoded == 0 && sample.abs() == 1,
                    "{width}x{height}, sample {index}: {sample} became {decoded}"
                );
            }
        }
    }
}
