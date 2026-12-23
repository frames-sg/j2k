// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::super::allocation::{include_elements, push_preallocated};
use super::super::block::Segment;
use super::super::build::CodeBlockRecord;
use super::super::decode::TileRecords;
use crate::error::Result;
use crate::try_reserve_decode_elements;

/// The codeword segments of one code-block, each joined from the pieces that
/// the packets of all layers contribute to it (T.800 B.10.7).
///
/// Its buffers are sized before decoding starts and never grow after that.
#[derive(Default)]
pub(crate) struct JoinedSegments {
    /// The bytes of all segments, one after the other.
    bytes: Vec<u8>,
    /// Where each segment ends in `bytes`.
    ends: Vec<usize>,
    /// Coding passes in each segment.
    passes: Vec<u8>,
}

impl JoinedSegments {
    /// Make room for blocks of up to `data_len` bytes in up to `segments`
    /// segments.
    pub(crate) fn prepare(&mut self, data_len: usize, segments: usize) -> Result<()> {
        self.clear();
        try_reserve_decode_elements(&mut self.bytes, data_len)?;
        try_reserve_decode_elements(&mut self.ends, segments)?;
        try_reserve_decode_elements(&mut self.passes, segments)
    }

    fn clear(&mut self) {
        self.bytes.clear();
        self.ends.clear();
        self.passes.clear();
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize> {
        let mut bytes = 0;
        include_elements::<u8>(&mut bytes, self.bytes.capacity())?;
        include_elements::<usize>(&mut bytes, self.ends.capacity())?;
        include_elements::<u8>(&mut bytes, self.passes.capacity())?;
        Ok(bytes)
    }

    #[cfg(test)]
    pub(crate) fn bytes_owner_for_test(&self) -> (*const u8, usize) {
        (self.bytes.as_ptr(), self.bytes.capacity())
    }

    /// Join the pieces that `storage` holds for `code_block`. With
    /// `single_segment` the coder is never terminated inside the block, so
    /// all pieces belong together, however they are numbered.
    ///
    /// `None` if the pieces are out of order, don't add up to the block's
    /// coding passes, or don't fit in the prepared buffers.
    pub(super) fn join(
        &mut self,
        code_block: &CodeBlockRecord,
        records: &TileRecords<'_>,
        single_segment: bool,
    ) -> Option<()> {
        self.clear();
        let mut number = 0;
        let mut passes = 0_u8;
        let mut passes_before = 0_u8;
        for layer in records.layers.get(code_block.layers.clone())? {
            let Some(pieces) = layer.segment_shares() else {
                continue;
            };
            for piece in records.segment_shares.get(pieces)? {
                if piece.segment_index != number {
                    if piece.segment_index.checked_sub(number) != Some(1) {
                        return None;
                    }
                    number = piece.segment_index;
                    if !single_segment {
                        self.close(passes - passes_before)?;
                        passes_before = passes;
                    }
                }
                if piece.bytes.len() > self.bytes.capacity() - self.bytes.len() {
                    return None;
                }
                self.bytes.extend_from_slice(piece.bytes);
                passes = passes.checked_add(piece.pass_count)?;
            }
        }
        self.close(passes - passes_before)?;
        (passes == code_block.passes_to_decode).then_some(())
    }

    /// End a segment behind the bytes joined so far.
    fn close(&mut self, passes: u8) -> Option<()> {
        push_preallocated(&mut self.ends, self.bytes.len())?;
        push_preallocated(&mut self.passes, passes)
    }

    pub(super) fn segments(&self) -> impl Iterator<Item = Segment<'_>> {
        let mut start = 0;
        self.ends
            .iter()
            .zip(&self.passes)
            .map(move |(&end, &passes)| {
                let data = self.bytes.get(start..end).unwrap_or_default();
                start = end;
                Segment { data, passes }
            })
    }
}
