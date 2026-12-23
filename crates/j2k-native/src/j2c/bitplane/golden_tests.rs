// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::{string::String, vec::Vec};

use super::super::bitplane_encode;
use super::super::block::{PassKind, PassObserver};
use super::coefficient::SignMagnitude;
use super::tests::{as_i32, decode_code_block_segments_validated};
use super::{
    decode_job_observed, decode_job_profiled, ClassicBlockWorkspace, J2kBlockDecodeStats,
    Part1BlockToDecode,
};
use crate::error::{DecodeError, DecodingError};
use crate::j2c::build::SubBandKind;
use crate::j2c::codestream::CodeBlockStyle;
use crate::measures::Dimensions;
use crate::J2kCodeBlockSegment;

fn generated_coefficients(width: u32, height: u32, seed: u32) -> Vec<i32> {
    let mut coefficients = Vec::with_capacity(width as usize * height as usize);
    let mut state = seed ^ 0x9e37_79b9;
    for idx in 0..width * height {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let value =
            i32::try_from((state >> 16) & 0x01ff).expect("masked coefficient fits i32") - 255;
        coefficients.push(if (idx + seed).is_multiple_of(11) {
            0
        } else {
            value
        });
    }
    coefficients
}

fn hash_bytes<'a>(chunks: impl IntoIterator<Item = &'a [u8]>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for chunk in chunks {
        for byte in chunk {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

fn segment_hash(segments: &[J2kCodeBlockSegment]) -> u64 {
    let bytes = segments
        .iter()
        .flat_map(|segment| {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&segment.data_offset.to_le_bytes());
            bytes.extend_from_slice(&segment.data_length.to_le_bytes());
            bytes.push(segment.start_coding_pass);
            bytes.push(segment.end_coding_pass);
            bytes.push(u8::from(segment.use_arithmetic));
            bytes
        })
        .collect::<Vec<_>>();
    hash_bytes([bytes.as_slice()])
}

fn coefficient_hash(coefficients: &[i32]) -> u64 {
    let bytes = coefficients
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    hash_bytes([bytes.as_slice()])
}

/// Writes down which passes were decoded.
#[derive(Default)]
struct PassOrder(String);

impl PassObserver for PassOrder {
    fn end(&mut self, kind: PassKind, raw: bool) {
        self.0.push(match kind {
            _ if raw => 'B',
            PassKind::Significance => 'S',
            PassKind::Refinement => 'M',
            PassKind::Cleanup => 'C',
        });
    }
}

struct ExpectedStyleGolden {
    name: &'static str,
    data_len: usize,
    missing_bitplanes: u8,
    coding_passes: u8,
    segment_count: usize,
    data_hash: u64,
    segment_hash: u64,
    coefficient_hash: u64,
    pass_order: &'static str,
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the complete style matrix and byte-exact golden expectations stay together for review"
)]
fn classic_style_pass_and_segment_goldens_are_bit_exact() {
    let width = 13u32;
    let height = 9u32;
    let total_bitplanes = 10u8;
    let cases = [
        (
            ExpectedStyleGolden {
                name: "normal_ll",
                data_len: 137,
                missing_bitplanes: 2,
                coding_passes: 22,
                segment_count: 1,
                data_hash: 0xCF5D_F13B_FF54_765E,
                segment_hash: 0x844C_3D7B_5646_6BE5,
                coefficient_hash: 0x4846_FAD8_71AE_2D4A,
                pass_order: "CSMCSMCSMCSMCSMCSMCSMC",
            },
            CodeBlockStyle::default(),
            SubBandKind::LL,
            0x5100u32,
        ),
        (
            ExpectedStyleGolden {
                name: "bypass_lh",
                data_len: 146,
                missing_bitplanes: 2,
                coding_passes: 22,
                segment_count: 9,
                data_hash: 0xBF45_3854_26E5_30D1,
                segment_hash: 0x7EEB_406D_6994_5230,
                coefficient_hash: 0xC779_1B2B_276C_7033,
                pass_order: "CSMCSMCSMCBBCBBCBBCBBC",
            },
            CodeBlockStyle::BYPASS,
            SubBandKind::LH,
            0x5200,
        ),
        (
            ExpectedStyleGolden {
                name: "term_reset_hl",
                data_len: 156,
                missing_bitplanes: 1,
                coding_passes: 25,
                segment_count: 25,
                data_hash: 0x524A_F3F7_58B6_7380,
                segment_hash: 0xFF09_919B_6E87_3218,
                coefficient_hash: 0xB4FE_5BFF_E52E_6151,
                pass_order: "CSMCSMCSMCSMCSMCSMCSMCSMC",
            },
            CodeBlockStyle::TERMINATE_EACH_PASS | CodeBlockStyle::RESET,
            SubBandKind::HL,
            0x5300,
        ),
        (
            ExpectedStyleGolden {
                name: "segmentation_hh",
                data_len: 141,
                missing_bitplanes: 2,
                coding_passes: 22,
                segment_count: 1,
                data_hash: 0x0A2E_50AD_8350_5853,
                segment_hash: 0x6F8A_3F52_0F6A_9EE1,
                coefficient_hash: 0x762A_A534_6BCD_308A,
                pass_order: "CSMCSMCSMCSMCSMCSMCSMC",
            },
            CodeBlockStyle::SEGMENTATION_SYMBOLS,
            SubBandKind::HH,
            0x5400,
        ),
        (
            ExpectedStyleGolden {
                name: "vcausal_ll",
                data_len: 133,
                missing_bitplanes: 2,
                coding_passes: 22,
                segment_count: 1,
                data_hash: 0x3122_2A08_2355_550F,
                segment_hash: 0x4489_A2FF_806F_A2E9,
                coefficient_hash: 0xB515_9929_9126_C857,
                pass_order: "CSMCSMCSMCSMCSMCSMCSMC",
            },
            CodeBlockStyle::VERTICALLY_CAUSAL,
            SubBandKind::LL,
            0x5500,
        ),
    ];

    for (expected, style, subband, seed) in cases {
        let coefficients = generated_coefficients(width, height, seed);
        let encoded = bitplane_encode::encode_code_block_segments_with_style(
            &coefficients,
            width,
            height,
            subband,
            total_bitplanes,
            style,
        );
        let segments = encoded
            .segments
            .iter()
            .map(|segment| J2kCodeBlockSegment {
                data_offset: segment.byte_offset,
                data_length: segment.byte_count,
                start_coding_pass: segment.first_pass,
                end_coding_pass: segment.end_pass,
                use_arithmetic: segment.arithmetic_coded,
            })
            .collect::<Vec<_>>();
        let mut ctx = ClassicBlockWorkspace::default();
        let mut observer = PassOrder::default();

        decode_job_observed(
            &encoded.bytes,
            &segments,
            &Part1BlockToDecode {
                size: Dimensions { width, height },
                zero_bit_planes: encoded.zero_bit_planes,
                pass_count: encoded.pass_count,
                magnitude_bit_planes: total_bitplanes,
                sub_band_kind: subband,
                style,
                damage_is_error: true,
            },
            &mut ctx,
            &mut observer,
        )
        .expect("decode style golden");

        let decoded = ctx
            .coefficients_for_test()
            .iter()
            .map(as_i32)
            .collect::<Vec<_>>();
        assert_eq!(decoded, coefficients, "{} coefficients", expected.name);
        assert_eq!(
            encoded.bytes.len(),
            expected.data_len,
            "{} len",
            expected.name
        );
        assert_eq!(
            encoded.zero_bit_planes, expected.missing_bitplanes,
            "{} missing bitplanes",
            expected.name
        );
        assert_eq!(
            encoded.pass_count, expected.coding_passes,
            "{} coding passes",
            expected.name
        );
        assert_eq!(
            segments.len(),
            expected.segment_count,
            "{} segments",
            expected.name
        );
        assert_eq!(
            hash_bytes([encoded.bytes.as_slice()]),
            expected.data_hash,
            "{} data hash",
            expected.name
        );
        assert_eq!(
            segment_hash(&segments),
            expected.segment_hash,
            "{} segment hash",
            expected.name
        );
        assert_eq!(
            coefficient_hash(&decoded),
            expected.coefficient_hash,
            "{} coefficient hash",
            expected.name
        );
        assert_eq!(
            observer.0, expected.pass_order,
            "{} pass order",
            expected.name
        );
    }
}

#[test]
fn disabled_profile_counters_and_output_match_unprofiled_decode() {
    let width = 9u32;
    let height = 7u32;
    let total_bitplanes = 10u8;
    let coefficients = generated_coefficients(width, height, 0xA510);
    let style = CodeBlockStyle::default();
    let encoded = bitplane_encode::encode_code_block_segments_with_style(
        &coefficients,
        width,
        height,
        SubBandKind::LL,
        total_bitplanes,
        style,
    );
    let segments = encoded
        .segments
        .iter()
        .map(|segment| J2kCodeBlockSegment {
            data_offset: segment.byte_offset,
            data_length: segment.byte_count,
            start_coding_pass: segment.first_pass,
            end_coding_pass: segment.end_pass,
            use_arithmetic: segment.arithmetic_coded,
        })
        .collect::<Vec<_>>();
    let mut ctx = ClassicBlockWorkspace::default();
    let mut stats = J2kBlockDecodeStats::default();

    decode_job_profiled(
        &encoded.bytes,
        &segments,
        &Part1BlockToDecode {
            size: Dimensions { width, height },
            zero_bit_planes: encoded.zero_bit_planes,
            pass_count: encoded.pass_count,
            magnitude_bit_planes: total_bitplanes,
            sub_band_kind: SubBandKind::LL,
            style,
            damage_is_error: true,
        },
        &mut ctx,
        &mut stats,
        false,
    )
    .expect("profile-disabled decode");

    let decoded = ctx
        .coefficients_for_test()
        .iter()
        .map(as_i32)
        .collect::<Vec<_>>();
    assert_eq!(decoded, coefficients);
    assert_eq!(stats, J2kBlockDecodeStats::default());
}

#[test]
fn strict_metadata_and_segment_failures_keep_exact_error_classes() {
    let style = CodeBlockStyle::default();
    let mut ctx = ClassicBlockWorkspace::default();

    let error = decode_code_block_segments_validated(
        &[],
        &[],
        2,
        2,
        2,
        1,
        1,
        SubBandKind::LL,
        &style,
        true,
        &mut ctx,
    )
    .expect_err("missing bitplanes above total must fail");
    assert_eq!(
        error,
        DecodeError::Decoding(DecodingError::InvalidBitplaneCount)
    );

    let error = decode_code_block_segments_validated(
        &[],
        &[],
        2,
        2,
        0,
        2,
        1,
        SubBandKind::LL,
        &style,
        true,
        &mut ctx,
    )
    .expect_err("passes above available bitplanes must fail");
    assert_eq!(
        error,
        DecodeError::Decoding(DecodingError::TooManyCodingPasses)
    );

    let discontinuous = [J2kCodeBlockSegment {
        data_offset: 0,
        data_length: 0,
        start_coding_pass: 1,
        end_coding_pass: 1,
        use_arithmetic: true,
    }];
    let error = decode_code_block_segments_validated(
        &[],
        &discontinuous,
        2,
        2,
        0,
        1,
        1,
        SubBandKind::LL,
        &style,
        true,
        &mut ctx,
    )
    .expect_err("discontinuous segment order must fail");
    assert_eq!(
        error,
        DecodeError::Decoding(DecodingError::CodeBlockDecodeFailure)
    );
    assert!(ctx
        .coefficients_for_test()
        .iter()
        .all(|coefficient| coefficient.get_i64() == 0));
}
