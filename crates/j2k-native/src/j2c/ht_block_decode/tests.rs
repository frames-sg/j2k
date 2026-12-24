// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::{vec, vec::Vec};

use super::coefficients::{coefficient_to_i32, store_coefficient_row};
use super::{
    ht_decode_workspace_bytes, HtBlockDecodeStats, HtBlockDecoder, HtBlockToDecode,
    HtCodeBlockSegments,
};
use crate::error::{DecodeError, DecodingError};
use crate::j2c::bitplane_encode::EncodedBlock;
use crate::j2c::ht_block_encode::try_encode_code_block_with_passes;
use crate::measures::Dimensions;

fn block(
    encoded: &EncodedBlock,
    width: u32,
    height: u32,
    total_bitplanes: u8,
) -> HtBlockToDecode<'_> {
    HtBlockToDecode {
        segments: HtCodeBlockSegments::from_combined_payload(
            &encoded.bytes,
            encoded.ht_lengths.cleanup,
            encoded.ht_lengths.refinement,
        )
        .expect("the segments fill the data"),
        size: Dimensions { width, height },
        zero_bit_planes: encoded.zero_bit_planes,
        magnitude_bit_planes: total_bitplanes,
        pass_count: encoded.pass_count,
        vertically_causal: false,
        damage_is_error: true,
    }
}

fn assert_round_trip(samples: &[i32], width: u32, height: u32, total_bitplanes: u8) {
    let encoded = try_encode_code_block_with_passes(samples, width, height, total_bitplanes, 1)
        .expect("encode");
    let mut words = vec![0; samples.len()];
    HtBlockDecoder::new()
        .decode(
            &block(&encoded, width, height, total_bitplanes),
            &mut words,
            width as usize,
        )
        .expect("decode");
    let decoded: Vec<_> = words
        .iter()
        .map(|&word| coefficient_to_i32(word, total_bitplanes))
        .collect();
    assert_eq!(decoded, samples, "encoded={:02x?}", encoded.bytes);
}

#[test]
fn small_blocks_survive_a_round_trip() {
    let varied = [0, 1, -2, 3, 4, -5, 6, -7, 8, -9, 10, -11, 12, -13, 14, -15];
    assert_round_trip(&varied, 4, 4, 6);
    assert_round_trip(&varied.map(i32::abs), 4, 4, 6);
    let largest = i32::MAX;
    assert_round_trip(&[largest, -largest, 1, 0], 2, 2, 31);
    assert_round_trip(&[largest, 0, 1, -1, 1 << 29, 0], 3, 2, 31);
}

/// Magnitudes of every size next to each other, with both signs.
#[test]
fn blocks_of_31_bitplanes_survive_a_round_trip() {
    let mut samples = vec![i32::MAX, -i32::MAX, 0, 0];
    for bit in 0..31 {
        let power = 1_i32 << bit;
        samples.extend([power, -power, power - 1, 1 - power]);
    }
    assert_round_trip(&samples, 16, 8, 31);
    assert_round_trip(&samples, 8, 16, 31);
}

/// Blocks can share a decoder: what one leaves behind doesn't change the next.
#[test]
fn a_used_decoder_decodes_like_a_new_one() {
    let samples = |seed: i32| -> Vec<i32> {
        (0..16 * 16)
            .map(|index| ((index * 37 + seed) % 47 - 23) * i32::from(index % 5 != 0))
            .collect()
    };
    let mut used = HtBlockDecoder::new();
    used.plan(16, 16).expect("prepare");
    let bytes = used.charged_bytes();
    for passes in [3, 1, 2, 1] {
        let encoded =
            try_encode_code_block_with_passes(&samples(i32::from(passes)), 16, 16, 6, passes)
                .expect("encode");
        let block = block(&encoded, 16, 16, 6);
        let (mut first, mut second) = (vec![1; 256], vec![2; 256]);
        used.decode(&block, &mut first, 16).expect("used decoder");
        HtBlockDecoder::new()
            .decode(&block, &mut second, 16)
            .expect("new decoder");
        assert_eq!(first, second, "{passes} passes");
        assert_eq!(used.charged_bytes(), bytes);
    }
}

/// A cleanup pass of bit-plane 0 has nothing below it to refine, so refinement
/// passes after it are ignored.
#[test]
fn refinement_after_a_bitplane_0_cleanup_is_ignored() {
    let samples = [1, -1, 0, 1, 0, 0, -1, 1, 1, 0, 1, -1, 0, 1, 0, 1];
    let encoded = try_encode_code_block_with_passes(&samples, 4, 4, 31, 1).expect("encode");
    let mut data = encoded.bytes.clone();
    data.extend_from_slice(&[0x35, 0x7A, 0x12]);
    let cleanup = block(&encoded, 4, 4, 31);
    let refined = HtBlockToDecode {
        segments: HtCodeBlockSegments::from_combined_payload(&data, encoded.ht_lengths.cleanup, 3)
            .expect("both segments"),
        pass_count: 3,
        damage_is_error: false,
        ..cleanup
    };
    let (mut expected, mut actual) = ([0; 16], [0; 16]);
    let mut decoder = HtBlockDecoder::new();
    decoder.decode(&cleanup, &mut expected, 4).expect("cleanup");
    decoder.decode(&refined, &mut actual, 4).expect("refined");
    assert_eq!(actual, expected);
}

/// A lenient decode takes a block that can't have any passes as zeros, and a
/// strict one refuses it without touching the output.
#[test]
fn invalid_bitplane_and_pass_counts() {
    let mut decoder = HtBlockDecoder::new();
    for (missing_bit_planes, total_bitplanes, number_of_coding_passes, expected) in [
        (2, 1, 1, DecodingError::InvalidBitplaneCount),
        (0, 1, 2, DecodingError::TooManyCodingPasses),
        (16, 0, 1, DecodingError::InvalidBitplaneCount),
        (0, 0, 1, DecodingError::TooManyCodingPasses),
        (0, 32, 1, DecodingError::TooManyBitplanes),
    ] {
        let strict = HtBlockToDecode {
            segments: HtCodeBlockSegments::default(),
            size: Dimensions {
                width: 1,
                height: 1,
            },
            zero_bit_planes: missing_bit_planes,
            magnitude_bit_planes: total_bitplanes,
            pass_count: number_of_coding_passes,
            vertically_causal: false,
            damage_is_error: true,
        };
        let mut words = [0xDEAD_BEEF];
        assert_eq!(
            decoder.decode(&strict, &mut words, 1),
            Err(DecodeError::Decoding(expected))
        );
        assert_eq!(words, [0xDEAD_BEEF]);
        let lenient = HtBlockToDecode {
            damage_is_error: false,
            ..strict
        };
        if missing_bit_planes >= total_bitplanes {
            decoder.decode(&lenient, &mut words, 1).expect("zeros");
            assert_eq!(words, [0]);
        }
    }
}

/// An HT set has at most three passes, but only a refinement segment makes the
/// ones after the first count.
#[test]
fn more_than_three_passes_need_a_refinement_segment_to_fail() {
    let samples: Vec<i32> = (0..64).map(|index| index * 5 % 63 - 31).collect();
    let encoded = try_encode_code_block_with_passes(&samples, 8, 8, 6, 3).expect("encode");
    let four_passes = HtBlockToDecode {
        pass_count: 4,
        ..block(&encoded, 8, 8, 6)
    };
    let mut decoder = HtBlockDecoder::new();
    let mut words = [0; 64];
    for most_passes in 1..=3 {
        assert_eq!(
            decoder.decode_some_passes(&four_passes, most_passes, &mut words, 8),
            Err(DecodeError::Decoding(DecodingError::CodeBlockDecodeFailure))
        );
    }
    let without = HtBlockToDecode {
        segments: HtCodeBlockSegments {
            refinement: &[],
            ..four_passes.segments
        },
        ..four_passes
    };
    let cleanup = HtBlockToDecode {
        pass_count: 1,
        ..four_passes
    };
    let mut expected = [0; 64];
    decoder.decode(&without, &mut words, 8).expect("no segment");
    decoder.decode(&cleanup, &mut expected, 8).expect("cleanup");
    assert_eq!(words, expected);
}

#[test]
fn segments_that_do_not_fit_the_data_are_an_error() {
    for (cleanup, refinement) in [(2, 2), (4, 0), (u32::MAX, 1)] {
        let segments = HtCodeBlockSegments::from_combined_payload(&[1, 2, 3], cleanup, refinement);
        assert_eq!(
            segments.map(|_| ()),
            Err(DecodeError::Decoding(DecodingError::CodeBlockDecodeFailure))
        );
    }
    let segments =
        HtCodeBlockSegments::from_combined_payload(&[1, 2, 3, 4], 1, 2).expect("they fit");
    assert_eq!(
        (segments.cleanup, segments.refinement),
        (&[1][..], &[2, 3][..])
    );
}

/// Timing a block separates its passes, which must not change the result.
#[test]
fn timed_decoding_gives_the_same_words() {
    let samples: Vec<i32> = (0..32 * 16).map(|index| index * 7 % 255 - 127).collect();
    let mut decoder = HtBlockDecoder::new();
    let mut stats = HtBlockDecodeStats::default();
    for passes in 1..=3 {
        let encoded =
            try_encode_code_block_with_passes(&samples, 32, 16, 8, passes).expect("encode");
        let block = block(&encoded, 32, 16, 8);
        let (mut expected, mut actual) = (vec![0; 512], vec![0; 512]);
        decoder.decode(&block, &mut expected, 32).expect("decode");
        decoder
            .decode_with_stats(&block, &mut actual, 32, &mut stats, true)
            .expect("timed decode");
        assert_eq!(actual, expected, "{passes} passes");
    }
    assert_eq!((stats.blocks, stats.refinement_blocks), (3, 2));
    assert!(stats.cleanup_bytes > 0 && stats.refinement_bytes > 0);

    let counted = stats;
    let encoded = try_encode_code_block_with_passes(&samples, 32, 16, 8, 1).expect("encode");
    decoder
        .decode_with_stats(
            &block(&encoded, 32, 16, 8),
            &mut vec![0; 512],
            32,
            &mut stats,
            false,
        )
        .expect("counted decode");
    assert_eq!(stats.blocks, 4);
    assert_eq!(
        (stats.ht_cleanup_us, stats.ht_sigprop_us, stats.ht_magref_us),
        (
            counted.ht_cleanup_us,
            counted.ht_sigprop_us,
            counted.ht_magref_us
        )
    );
}

#[test]
fn the_plan_is_what_a_decoder_can_allocate() {
    for (width, height) in [(4, 4), (64, 64), (1024, 4), (4, 1024), (1024, 1024)] {
        let mut decoder = HtBlockDecoder::new();
        decoder.plan(width, height).expect("plan");
        let planned = decoder.charged_bytes();
        decoder.allocate(width, height).expect("allocate");
        assert_eq!(decoder.charged_bytes(), planned, "{width}x{height}");
        // Smaller blocks need no more.
        decoder.plan(4, 4).expect("plan");
        assert_eq!(decoder.charged_bytes(), planned, "{width}x{height}");
    }
}

/// The memory for the largest width and the largest height of several blocks is
/// enough for each of them.
#[test]
fn workspace_for_two_shapes_has_room_for_both() {
    let mut decoder = HtBlockDecoder::new();
    decoder.plan(1024, 1024).expect("prepare");
    let bytes = decoder.charged_bytes();
    assert_eq!(
        ht_decode_workspace_bytes(1024, 1024).expect("workspace bytes"),
        bytes + 1024 * 1024 * 4
    );
    for (width, height) in [(1024, 4), (4, 1024), (64, 64)] {
        let samples = vec![3; 4096];
        let encoded =
            try_encode_code_block_with_passes(&samples, width, height, 4, 3).expect("encode");
        decoder
            .decode(
                &block(&encoded, width, height, 4),
                &mut vec![0; 4096],
                width as usize,
            )
            .expect("decode");
        assert_eq!(decoder.charged_bytes(), bytes);
    }
}

#[test]
fn midpoint_output_keeps_the_fraction() {
    let words = [3_u32 << 25, 1 << 31 | 3 << 25];
    let (mut whole, mut fraction) = ([0.0; 2], [0.0; 2]);
    store_coefficient_row(&words, &mut whole, 5, 0, false, 2.0);
    store_coefficient_row(&words, &mut fraction, 5, 0, true, 2.0);
    assert_eq!(whole.map(f32::to_bits), [2.0_f32, -2.0].map(f32::to_bits));
    assert_eq!(
        fraction.map(f32::to_bits),
        [3.0_f32, -3.0].map(f32::to_bits)
    );
}

/// Rows against the definition, one sample at a time.
#[test]
#[expect(clippy::cast_precision_loss, reason = "samples are handed on as f32")]
fn coefficient_rows_match_the_per_sample_conversion() {
    let mut words = vec![0, 1, 0x8000_0000, 0x8000_0001, 0x7FFF_FFFF, 0xFFFF_FFFF];
    let mut state = 0x1234_5678_u32;
    for _ in 0..200 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        words.push(state);
    }
    for bitplanes in [1_u8, 6, 16, 17, 30, 31] {
        for roi_shift in [0_u8, 3] {
            for midpoint in [false, true] {
                for step in [1.0_f32, 0.375] {
                    let mut row = vec![f32::NAN; words.len()];
                    store_coefficient_row(&words, &mut row, bitplanes, roi_shift, midpoint, step);
                    for (&word, sample) in words.iter().zip(&row) {
                        let magnitude = word & 0x7FFF_FFFF;
                        let negative = word >> 31 != 0;
                        let expected = if midpoint {
                            let unit = crate::math::pow2i(i32::from(bitplanes) - 31);
                            let value = magnitude as f32 * unit;
                            let value = if negative { -value } else { value };
                            crate::roi::apply_roi_maxshift_inverse_f32(value, roi_shift)
                        } else {
                            let whole = (magnitude >> (31 - bitplanes)).cast_signed();
                            let value = if negative { -whole } else { whole };
                            crate::roi::apply_roi_maxshift_inverse_i32(value, roi_shift) as f32
                        } * step;
                        assert_eq!(
                            sample.to_bits(),
                            expected.to_bits(),
                            "{word:#x}, {bitplanes} bit-planes, shift {roi_shift}, {midpoint}"
                        );
                    }
                }
            }
        }
    }
}

/// A 41 x 1 block, found by fuzzing, whose cleanup pass marks samples in rows
/// 1 to 3 as significant. Refinement must stay inside the block.
#[test]
fn refinement_of_samples_below_a_one_row_block_stays_inside_it() {
    let data = [
        0xca, 0x36, 0xf6, 0x9d, 0xab, 0xe3, 0xf0, 0x71, 0xfb, 0x35, 0xfb, 0x5a, 0x36, 0xb5, 0x1e,
        0x45, 0xa7, 0x0f, 0xce, 0xe7, 0x7b, 0xa4, 0x8d, 0xff, 0x1f, 0x64, 0x01, 0x8b, 0x5b, 0x00,
        0x3d, 0x82, 0x0d,
    ];
    let job = crate::HtCodeBlockDecodeJob {
        data: &data,
        cleanup_length: 27,
        refinement_length: 6,
        width: 41,
        height: 1,
        output_stride: 41,
        missing_bit_planes: 7,
        number_of_coding_passes: 3,
        num_bitplanes: 14,
        roi_shift: 0,
        stripe_causal: false,
        strict: true,
        dequantization_step: 1.0,
    };
    let mut output = [7.0_f32; 43];
    crate::decode_ht_code_block_scalar(job, &mut output[..41]).expect("decodes");
    assert_eq!(output[41..], [7.0; 2]);
}
