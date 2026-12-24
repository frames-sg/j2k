// SPDX-License-Identifier: MIT OR Apache-2.0

//! The codeword segments of a code-block that are decoded: the cleanup and the
//! refinement segment of its last HT set. Segments of earlier sets are not
//! needed.

use alloc::vec::Vec;

use crate::error::{DecodingError, Result, ValidationError};
use crate::j2c::build::CodeBlockRecord;
use crate::j2c::decode::{DecodeAllocationBudget, TileRecords};
use crate::measures::HtSegmentLengths;
use crate::try_reserve_decode_elements;

/// The segments of an HT set one after the other, joined from all packets.
pub(crate) struct JoinedHtSegments {
    pub(crate) bytes: Vec<u8>,
    pub(crate) lengths: HtSegmentLengths,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct HtCodeBlockSegments<'a> {
    pub(crate) cleanup: &'a [u8],
    pub(crate) refinement: &'a [u8],
}

impl<'a> HtCodeBlockSegments<'a> {
    /// The segments from `data`, where the refinement segment follows the
    /// cleanup segment. Bytes after them are left out.
    pub(crate) fn from_combined_payload(
        data: &'a [u8],
        cleanup_length: u32,
        refinement_length: u32,
    ) -> Result<Self> {
        let split = data.split_at_checked(cleanup_length as usize);
        let (cleanup, rest) = split.ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let refinement = rest.get(..refinement_length as usize);
        Ok(Self {
            cleanup,
            refinement: refinement.ok_or(DecodingError::CodeBlockDecodeFailure)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HtCodeBlockSegmentKind {
    Cleanup,
    Refinement,
}

/// Why the segments of a code-block can't be put together.
enum Fault {
    /// A second piece of the cleanup segment.
    FragmentedCleanup,
    /// A refinement segment before the cleanup segment.
    EarlyRefinement,
    /// There is no HT set, no cleanup segment, or a segment of a later set.
    Inconsistent,
}

/// Call `visit` with the segments of the last HT set, in packet order. The
/// refinement segment can come in several pieces.
fn visit_selected<'a>(
    code_block: &CodeBlockRecord,
    records: &'a TileRecords<'a>,
    mut visit: impl FnMut(HtCodeBlockSegmentKind, &'a [u8]) -> Result<()>,
) -> core::result::Result<Result<()>, Fault> {
    // Set number n has the segments 2n and 2n + 1.
    let set = code_block.decoded_set.ok_or(Fault::Inconsistent)?;
    let cleanup = u16::from(set) * 2;
    let mut has_cleanup = false;
    let layers = &records.layers[code_block.layers.clone()];
    for range in layers.iter().filter_map(|layer| layer.segment_shares()) {
        for segment in &records.segment_shares[range] {
            let index = u16::from(segment.segment_index);
            let kind = if index < cleanup {
                continue;
            } else if index == cleanup {
                if has_cleanup {
                    return Err(Fault::FragmentedCleanup);
                }
                has_cleanup = true;
                HtCodeBlockSegmentKind::Cleanup
            } else if index > cleanup + 1 {
                return Err(Fault::Inconsistent);
            } else if has_cleanup {
                HtCodeBlockSegmentKind::Refinement
            } else {
                return Err(Fault::EarlyRefinement);
            };
            if let Err(error) = visit(kind, segment.bytes) {
                return Ok(Err(error));
            }
        }
    }
    if has_cleanup {
        Ok(Ok(()))
    } else {
        Err(Fault::Inconsistent)
    }
}

/// Call `visit` with each piece of the segments that are decoded.
pub(crate) fn visit_code_block_segments<'a>(
    code_block: &CodeBlockRecord,
    records: &'a TileRecords<'a>,
    visit: impl FnMut(HtCodeBlockSegmentKind, &'a [u8]) -> Result<()>,
) -> Result<()> {
    visit_selected(code_block, records, visit).unwrap_or_else(|fault| {
        Err(match fault {
            Fault::FragmentedCleanup => {
                DecodingError::UnsupportedFeature("fragmented HTJ2K cleanup segment")
            }
            Fault::EarlyRefinement => {
                DecodingError::UnsupportedFeature("fragmented HTJ2K refinement segment")
            }
            Fault::Inconsistent => DecodingError::CodeBlockDecodeFailure,
        }
        .into())
    })
}

/// The lengths of the cleanup and of the refinement segment.
pub(crate) fn selected_code_block_segment_lengths(
    code_block: &CodeBlockRecord,
    records: &TileRecords<'_>,
) -> Result<(usize, usize)> {
    let (mut cleanup, mut refinement) = (0, 0_usize);
    visit_selected(code_block, records, |kind, data| {
        match kind {
            HtCodeBlockSegmentKind::Cleanup => cleanup = data.len(),
            HtCodeBlockSegmentKind::Refinement => {
                let sum = refinement.checked_add(data.len());
                refinement = sum.ok_or(ValidationError::ImageTooLarge)?;
            }
        }
        Ok(())
    })
    .map_err(|_| DecodingError::CodeBlockDecodeFailure)??;
    Ok((cleanup, refinement))
}

/// Append the segments of `code_block` to `data`, which is empty and has room
/// for them. Returns the length of the cleanup segment.
pub(super) fn gather(
    code_block: &CodeBlockRecord,
    records: &TileRecords<'_>,
    data: &mut Vec<u8>,
) -> Result<usize> {
    let mut cleanup_length = 0;
    visit_selected(code_block, records, |kind, piece| {
        if data.capacity() - data.len() < piece.len() {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        data.extend_from_slice(piece);
        if kind == HtCodeBlockSegmentKind::Cleanup {
            cleanup_length = data.len();
        }
        Ok(())
    })
    .map_err(|_| DecodingError::CodeBlockDecodeFailure)??;
    Ok(cleanup_length)
}

/// A copy of the segments of `code_block`, charged to `budget`.
pub(crate) fn collect_code_block_data<'a>(
    code_block: &CodeBlockRecord,
    records: &'a TileRecords<'a>,
    budget: &mut DecodeAllocationBudget,
) -> Result<JoinedHtSegments> {
    let (cleanup, refinement) = selected_code_block_segment_lengths(code_block, records)?;
    let length = cleanup
        .checked_add(refinement)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    budget.include_elements::<u8>(length)?;
    let mut data = Vec::new();
    try_reserve_decode_elements(&mut data, length)?;
    budget.include_capacity_overage::<u8>(length, data.capacity())?;
    gather(code_block, records, &mut data)?;
    let narrow = |length| u32::try_from(length).map_err(|_| DecodingError::CodeBlockDecodeFailure);
    Ok(JoinedHtSegments {
        bytes: data,
        lengths: HtSegmentLengths {
            cleanup: narrow(cleanup)?,
            refinement: narrow(refinement)?,
        },
    })
}

#[cfg(test)]
mod tests;
