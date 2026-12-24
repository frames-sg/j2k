// SPDX-License-Identifier: MIT OR Apache-2.0

//! Move-only adaptation from Tier-1 results into packet-owned code blocks.

use super::super::{
    bitplane_encode, EncodedJ2kCodeBlock, NativeEncodePipelineError, NativeEncodePipelineResult,
    PacketCodeBlock, PacketSubBand, PreparedEncodeSubband, Vec,
};

mod validation;
use crate::measures::{BlockCoder, HtSegmentLengths};
pub(super) use validation::{
    validate_classic_batch_outputs, validate_ht_batch_outputs, validated_classic_output,
    validated_ht_output,
};

pub(super) fn move_public_ht_outputs(
    encoded: Vec<crate::EncodedHtJ2kCodeBlock>,
    prepared_subbands: &[PreparedEncodeSubband],
    precincts: &mut [PacketSubBand],
) -> NativeEncodePipelineResult<()> {
    move_native_output_iter(
        encoded
            .into_iter()
            .map(ht_encoded_code_block_from_accelerator),
        prepared_subbands,
        precincts,
        BlockCoder::HighThroughput,
    )
}

pub(super) fn move_public_classic_outputs(
    encoded: Vec<EncodedJ2kCodeBlock>,
    prepared_subbands: &[PreparedEncodeSubband],
    precincts: &mut [PacketSubBand],
) -> NativeEncodePipelineResult<()> {
    move_native_output_iter(
        encoded.into_iter().map(encoded_code_block_from_accelerator),
        prepared_subbands,
        precincts,
        BlockCoder::Part1,
    )
}

fn move_native_output_iter(
    mut encoded: impl Iterator<Item = bitplane_encode::EncodedBlock>,
    prepared_subbands: &[PreparedEncodeSubband],
    precincts: &mut [PacketSubBand],
    expected_mode: BlockCoder,
) -> NativeEncodePipelineResult<()> {
    for (subband, precinct) in prepared_subbands.iter().zip(precincts) {
        if !subband.code_blocks.is_empty() && subband.block_coding_mode != expected_mode {
            return Err(NativeEncodePipelineError::internal_invariant(
                "Tier-1 output coding mode mismatch",
            ));
        }
        for _ in &subband.code_blocks {
            push_packet_block(
                precinct,
                encoded.next().ok_or_else(|| {
                    NativeEncodePipelineError::internal_invariant(
                        "encoded code-block count mismatch",
                    )
                })?,
                subband.block_coding_mode,
            )?;
        }
    }
    if encoded.next().is_some() {
        return Err(NativeEncodePipelineError::internal_invariant(
            "encoded code-block count mismatch",
        ));
    }
    Ok(())
}

pub(super) fn move_native_result_iter(
    encoded: impl Iterator<Item = crate::EncodeResult<bitplane_encode::EncodedBlock>>,
    prepared_subbands: &[PreparedEncodeSubband],
    precincts: &mut [PacketSubBand],
    expected_mode: BlockCoder,
) -> NativeEncodePipelineResult<()> {
    let mut encoded = encoded;
    for (subband, precinct) in prepared_subbands.iter().zip(precincts) {
        if !subband.code_blocks.is_empty() && subband.block_coding_mode != expected_mode {
            return Err(NativeEncodePipelineError::internal_invariant(
                "Tier-1 output coding mode mismatch",
            ));
        }
        for _ in &subband.code_blocks {
            push_packet_block(
                precinct,
                encoded.next().ok_or_else(|| {
                    NativeEncodePipelineError::internal_invariant(
                        "encoded code-block count mismatch",
                    )
                })??,
                subband.block_coding_mode,
            )?;
        }
    }
    if encoded.next().is_some() {
        return Err(NativeEncodePipelineError::internal_invariant(
            "encoded code-block count mismatch",
        ));
    }
    Ok(())
}

pub(super) fn push_packet_block(
    precinct: &mut PacketSubBand,
    encoded: bitplane_encode::EncodedBlock,
    block_coding_mode: BlockCoder,
) -> NativeEncodePipelineResult<()> {
    if precinct.code_blocks.len() == precinct.code_blocks.capacity() {
        return Err(crate::EncodeError::InternalInvariant {
            what: "Tier-1 packet code-block owner exceeded its planned capacity",
        }
        .into());
    }
    precinct.code_blocks.push(PacketCodeBlock {
        bytes: encoded.bytes,
        ht_lengths: HtSegmentLengths {
            cleanup: if block_coding_mode == BlockCoder::HighThroughput {
                encoded.ht_lengths.cleanup
            } else {
                0
            },
            refinement: if block_coding_mode == BlockCoder::HighThroughput {
                encoded.ht_lengths.refinement
            } else {
                0
            },
        },
        sig_prop_length: if block_coding_mode == BlockCoder::HighThroughput {
            encoded.sig_prop_length
        } else {
            0
        },
        mag_ref_length: if block_coding_mode == BlockCoder::HighThroughput {
            encoded.mag_ref_length
        } else {
            0
        },
        error_reductions: encoded.error_reductions,
        pass_count: encoded.pass_count,
        segment_lengths: Vec::new(),
        zero_bit_planes: encoded.zero_bit_planes,
        included_before: false,
        lblock: 3,
        block_coder: block_coding_mode,
    });
    Ok(())
}

pub(super) fn ht_encoded_code_block_from_accelerator(
    encoded: crate::EncodedHtJ2kCodeBlock,
) -> bitplane_encode::EncodedBlock {
    bitplane_encode::EncodedBlock {
        bytes: encoded.data,
        pass_count: encoded.num_coding_passes,
        zero_bit_planes: encoded.num_zero_bitplanes,
        ht_lengths: HtSegmentLengths {
            cleanup: encoded.cleanup_length,
            refinement: encoded.refinement_length,
        },
        sig_prop_length: encoded.refinement_length,
        mag_ref_length: 0,
        error_reductions: [f64::EPSILON; 3],
    }
}

pub(super) fn encoded_code_block_from_accelerator(
    encoded: EncodedJ2kCodeBlock,
) -> bitplane_encode::EncodedBlock {
    bitplane_encode::EncodedBlock {
        bytes: encoded.data,
        pass_count: encoded.number_of_coding_passes,
        zero_bit_planes: encoded.missing_bit_planes,
        ht_lengths: HtSegmentLengths {
            cleanup: 0,
            refinement: 0,
        },
        sig_prop_length: 0,
        mag_ref_length: 0,
        error_reductions: [0.0; 3],
    }
}
