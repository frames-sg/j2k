// SPDX-License-Identifier: MIT OR Apache-2.0

//! Checked lookup of layered packet segment-assignment destinations.

use super::super::super::super::{
    LayeredPreparedBlock, LayeredPreparedPacket, NativeEncodePipelineError,
    NativeEncodePipelineResult, SegmentLocation,
};

pub(super) fn segment_layer_mut<'a>(
    packets: &'a mut [LayeredPreparedPacket],
    location: &SegmentLocation,
    mode: super::BlockCodingMode,
) -> NativeEncodePipelineResult<&'a mut usize> {
    use super::BlockCodingMode::{Classic, HighThroughput};
    macro_rules! mismatch {
        ($index:literal) => {
            NativeEncodePipelineError::internal_invariant(match mode {
                Classic => concat!("classic PCRD ", $index, " index mismatch"),
                HighThroughput => concat!("HTJ2K ", $index, " index mismatch"),
            })
        };
    }
    let block = packets
        .get_mut(location.packet_idx)
        .ok_or_else(|| mismatch!("packet"))?
        .subbands
        .get_mut(location.subband_idx)
        .ok_or_else(|| mismatch!("subband"))?
        .blocks
        .get_mut(location.block_idx)
        .ok_or_else(|| mismatch!("block"))?;
    let layers = match (mode, block) {
        (Classic, LayeredPreparedBlock::Classic { segment_layers, .. })
        | (HighThroughput, LayeredPreparedBlock::HighThroughput { segment_layers, .. }) => {
            segment_layers
        }
        (Classic, _) => {
            return Err(NativeEncodePipelineError::internal_invariant(
                "classic PCRD assignment referenced HT block",
            ))
        }
        (HighThroughput, _) => {
            return Err(NativeEncodePipelineError::internal_invariant(
                "HTJ2K segment assignment referenced classic block",
            ))
        }
    };
    layers
        .get_mut(location.segment_idx)
        .ok_or_else(|| mismatch!("segment"))
}
