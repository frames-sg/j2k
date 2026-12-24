// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decoding of classic (Part 1) code-blocks for the codec: the workspace, the
//! checks on what the headers say about a block, and the reconstruction of
//! its coefficients. The coding passes themselves are in [`super::block`].

mod coefficient;
mod joined;
mod observer;
mod reconstruction;
mod workspace;

pub(crate) use coefficient::Coefficient;
pub(crate) use joined::JoinedSegments;
pub(crate) use observer::J2kBlockDecodeStats;
pub(crate) use workspace::{
    classic_decode_workspace_bytes, ClassicBlockWorkspace, Part1BlockToDecode,
};

use super::block::{PassObserver, Segment};
use super::build::CodeBlockRecord;
use super::decode::TileRecords;
use crate::error::{DecodingError, Result};
use crate::J2kCodeBlockSegment;
use observer::RecordedPasses;

/// Magnitude bits a [`Coefficient`] holds. Part 1 allows samples of 38 bits;
/// guard bits and ROI shifts come on top.
pub(crate) const BITPLANE_BIT_SIZE: u32 = u64::BITS - 1;

/// Decode the data that all layers read so far hold for `code_block`. The
/// coefficients stay in `workspace`.
pub(crate) fn decode(
    code_block: &CodeBlockRecord,
    header: &Part1BlockToDecode,
    records: &TileRecords<'_>,
    joined: &mut JoinedSegments,
    workspace: &mut ClassicBlockWorkspace,
) -> Result<()> {
    workspace.start(header)?;
    let single_segment = header.style.one_codeword_segment();
    if joined.join(code_block, records, single_segment).is_none() {
        workspace.discard();
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    workspace.decode(header, joined.segments(), &mut ())
}

/// Decode a code-block from `data` and the list of its codeword segments. The
/// coefficients stay in `workspace`.
pub(crate) fn decode_job(
    data: &[u8],
    segments: &[J2kCodeBlockSegment],
    header: &Part1BlockToDecode,
    workspace: &mut ClassicBlockWorkspace,
) -> Result<()> {
    decode_job_observed(data, segments, header, workspace, &mut ())
}

/// [`decode_job`], adding the time spent in each kind of pass to `stats` if
/// `profile_enabled`.
pub(crate) fn decode_job_profiled(
    data: &[u8],
    segments: &[J2kCodeBlockSegment],
    header: &Part1BlockToDecode,
    workspace: &mut ClassicBlockWorkspace,
    stats: &mut J2kBlockDecodeStats,
    profile_enabled: bool,
) -> Result<()> {
    if profile_enabled {
        let mut observer = RecordedPasses::new(stats);
        decode_job_observed(data, segments, header, workspace, &mut observer)
    } else {
        decode_job(data, segments, header, workspace)
    }
}

fn decode_job_observed(
    data: &[u8],
    segments: &[J2kCodeBlockSegment],
    header: &Part1BlockToDecode,
    workspace: &mut ClassicBlockWorkspace,
    observer: &mut impl PassObserver,
) -> Result<()> {
    workspace.start(header)?;
    if workspace.has_passes(header) && !segments_are_consistent(data, segments, header) {
        workspace.discard();
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    let segments = segments.iter().map(|segment| Segment {
        data: segment_bytes(data, segment).unwrap_or_default(),
        passes: segment.end_coding_pass - segment.start_coding_pass,
    });
    workspace.decode(header, segments, observer)
}

fn segment_bytes<'a>(data: &'a [u8], segment: &J2kCodeBlockSegment) -> Option<&'a [u8]> {
    let start = usize::try_from(segment.data_offset).ok()?;
    let length = usize::try_from(segment.data_length).ok()?;
    data.get(start..)?.get(..length)
}

/// Whether `segments` cover the block's coding passes in order, lie inside
/// `data`, and use the arithmetic coder exactly where the style does.
fn segments_are_consistent(
    data: &[u8],
    segments: &[J2kCodeBlockSegment],
    header: &Part1BlockToDecode,
) -> bool {
    let style = header.block_style();
    let mut next_pass = 0;
    for segment in segments {
        let (start, end) = (segment.start_coding_pass, segment.end_coding_pass);
        if start != next_pass || end < start || segment_bytes(data, segment).is_none() {
            return false;
        }
        if end > start && segment.use_arithmetic == style.is_raw(start.into()) {
            return false;
        }
        next_pass = end;
    }
    next_pass == header.pass_count
}

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod tests;
