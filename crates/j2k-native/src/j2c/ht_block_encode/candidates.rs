// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded consecutive-set generation for HT post-compression selection.

use alloc::vec::Vec;

use super::{
    pass_distortion_deltas, try_encode_code_block_set_with_workspace, HtEncodeWorkspace,
    TOO_MANY_BITPLANES,
};
use crate::j2c::bitplane_encode::EncodedBlock;
use crate::j2c::coefficient_view::CoefficientBlockView;
use crate::{EncodeError, EncodeResult};
use j2k_types::MAX_HTJ2K_CODED_BITPLANES;

pub(crate) fn candidate_cleanup_bitplanes(total_bitplanes: u8) -> EncodeResult<&'static [u8]> {
    match total_bitplanes {
        0 | 1 => Ok(&[0]),
        2 => Ok(&[1]),
        3..=MAX_HTJ2K_CODED_BITPLANES => Ok(&[2, 1]),
        _ => Err(TOO_MANY_BITPLANES),
    }
}

pub(crate) fn code_block_set_distortion_deltas(
    coefficients: &[i32],
    width: u32,
    height: u32,
    cleanup_bitplane: u8,
    pass_count: u8,
) -> EncodeResult<[f64; 3]> {
    let coefficients =
        CoefficientBlockView::try_contiguous(coefficients, width as usize, height as usize)?;
    Ok(pass_distortion_deltas(
        coefficients,
        cleanup_bitplane,
        pass_count,
    ))
}

pub(crate) fn try_encode_code_block_candidate_sets_with_workspace(
    coefficients: &[i32],
    width: u32,
    height: u32,
    total_bitplanes: u8,
    workspace: &mut HtEncodeWorkspace,
) -> EncodeResult<Vec<EncodedBlock>> {
    let cleanup_bitplanes = candidate_cleanup_bitplanes(total_bitplanes)?;
    let mut candidates = Vec::new();
    candidates
        .try_reserve_exact(cleanup_bitplanes.len())
        .map_err(|_| EncodeError::HostAllocationFailed {
            what: "HTJ2K candidate set owners",
            bytes: cleanup_bitplanes
                .len()
                .saturating_mul(core::mem::size_of::<EncodedBlock>()),
        })?;
    for &cleanup_bitplane in cleanup_bitplanes {
        candidates.push(try_encode_code_block_set_with_workspace(
            coefficients,
            width,
            height,
            total_bitplanes,
            cleanup_bitplane,
            if cleanup_bitplane == 0 { 1 } else { 3 },
            workspace,
        )?);
    }
    Ok(candidates)
}

pub(crate) fn truncate_code_block_candidate(
    mut candidate: EncodedBlock,
    pass_count: u8,
) -> EncodeResult<EncodedBlock> {
    if pass_count == 0 || pass_count > candidate.pass_count {
        return Err(EncodeError::InternalInvariant {
            what: "HTJ2K selected candidate pass count is invalid",
        });
    }
    let refinement_length = match pass_count {
        1 => 0,
        2 => candidate.sig_prop_length,
        _ => candidate.ht_lengths.refinement,
    };
    let data_length = candidate
        .ht_lengths
        .cleanup
        .checked_add(refinement_length)
        .and_then(|length| usize::try_from(length).ok())
        .ok_or(EncodeError::ArithmeticOverflow {
            what: "HTJ2K selected candidate length",
        })?;
    candidate.bytes.truncate(data_length);
    // Without a refinement segment there are no passes after the first.
    candidate.pass_count = if refinement_length == 0 {
        1
    } else {
        pass_count
    };
    candidate.ht_lengths.refinement = refinement_length;
    if pass_count < 3 {
        candidate.mag_ref_length = 0;
        candidate.error_reductions[2] = 0.0;
    }
    if pass_count < 2 {
        candidate.sig_prop_length = 0;
        candidate.error_reductions[1] = 0.0;
    }
    Ok(candidate)
}
