// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::{DecodingError, Result};
use crate::{try_reserve_decode_elements, HtCodeBlockPayloadRanges};

#[cfg(test)]
mod tests;

pub(super) fn validate_payload_ranges(
    encoded_input: &[u8],
    payloads: &[HtCodeBlockPayloadRanges],
) -> Result<()> {
    for payload in payloads {
        payload_slice(encoded_input, payload.cleanup)?;
        if let Some(refinement) = payload.refinement {
            payload_slice(encoded_input, refinement)?;
        }
    }
    Ok(())
}

pub(in crate::direct_cpu) struct ReferencedPayloadCursor<'input> {
    pub(super) encoded_input: &'input [u8],
    payloads: &'input [HtCodeBlockPayloadRanges],
    next: usize,
}

impl<'input> ReferencedPayloadCursor<'input> {
    pub(super) fn new(
        encoded_input: &'input [u8],
        payloads: &'input [HtCodeBlockPayloadRanges],
    ) -> Self {
        Self {
            encoded_input,
            payloads,
            next: 0,
        }
    }

    pub(super) fn next_data<'scratch>(
        &'scratch mut self,
        cleanup_length: u32,
        refinement_length: u32,
        combined: &'scratch mut alloc::vec::Vec<u8>,
    ) -> Result<&'scratch [u8]> {
        let payload = *self
            .payloads
            .get(self.next)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        self.next = self
            .next
            .checked_add(1)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        if payload.cleanup.length != cleanup_length as usize {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let cleanup = payload_slice(self.encoded_input, payload.cleanup)?;
        let expected_refinement_len = refinement_length as usize;
        let first_refinement = payload
            .refinement
            .map(|range| payload_slice(self.encoded_input, range))
            .transpose()?
            .unwrap_or(&[]);
        if first_refinement.len() > expected_refinement_len {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        if first_refinement.len() == expected_refinement_len {
            let Some(refinement_range) = payload.refinement else {
                return Ok(cleanup);
            };
            if payload.cleanup.end() == Some(refinement_range.offset) {
                return payload_slice(
                    self.encoded_input,
                    crate::J2kCodestreamRange {
                        offset: payload.cleanup.offset,
                        length: cleanup
                            .len()
                            .checked_add(first_refinement.len())
                            .ok_or(DecodingError::CodeBlockDecodeFailure)?,
                    },
                );
            }
        }

        let combined_len = cleanup
            .len()
            .checked_add(expected_refinement_len)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        combined.clear();
        try_reserve_decode_elements(combined, combined_len)?;
        combined.extend_from_slice(cleanup);
        combined.extend_from_slice(first_refinement);
        let mut collected_refinement_len = first_refinement.len();
        while collected_refinement_len < expected_refinement_len {
            let continuation = *self
                .payloads
                .get(self.next)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            self.next = self
                .next
                .checked_add(1)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            if continuation.cleanup.length != 0 {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            payload_slice(self.encoded_input, continuation.cleanup)?;
            let refinement_range = continuation
                .refinement
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            let refinement = payload_slice(self.encoded_input, refinement_range)?;
            if refinement.is_empty() {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            collected_refinement_len = collected_refinement_len
                .checked_add(refinement.len())
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            if collected_refinement_len > expected_refinement_len {
                return Err(DecodingError::CodeBlockDecodeFailure.into());
            }
            combined.extend_from_slice(refinement);
        }
        Ok(combined)
    }

    pub(super) fn ensure_exhausted(&self) -> Result<()> {
        super::super::ensure_payload_cursor_exhausted(self.next, self.payloads.len())
    }
}

#[cfg(feature = "parallel")]
impl<'input> super::rows::RowPayloads for ReferencedPayloadCursor<'input> {
    type Job = crate::HtOwnedCodeBlockBatchJob;
    type Data = &'input [u8];

    fn position(&self) -> usize {
        self.next
    }
    fn rewind(&mut self, checkpoint: usize) {
        self.next = checkpoint;
    }

    /// The next payload as one slice of the input when its cleanup and
    /// refinement bytes are adjacent there; `None` (without advancing) when
    /// they must be gathered, or when [`Self::next_data`] would reject them.
    fn next_for_row(&mut self, job: &Self::Job) -> Result<Option<Self::Data>> {
        let cleanup_length = job.cleanup_length;
        let refinement_length = job.refinement_length;
        let Some(&payload) = self.payloads.get(self.next) else {
            return Ok(None);
        };
        if payload.cleanup.length != cleanup_length as usize {
            return Ok(None);
        }
        let cleanup = payload_slice(self.encoded_input, payload.cleanup)?;
        let data = match payload.refinement {
            None if refinement_length == 0 => cleanup,
            Some(range)
                if range.length == refinement_length as usize
                    && payload.cleanup.end() == Some(range.offset) =>
            {
                payload_slice(
                    self.encoded_input,
                    crate::J2kCodestreamRange {
                        offset: payload.cleanup.offset,
                        length: cleanup
                            .len()
                            .checked_add(range.length)
                            .ok_or(DecodingError::CodeBlockDecodeFailure)?,
                    },
                )?
            }
            _ => return Ok(None),
        };
        self.next += 1;
        Ok(Some(data))
    }
}

pub(in crate::direct_cpu) fn payload_slice(
    input: &[u8],
    range: crate::J2kCodestreamRange,
) -> Result<&[u8]> {
    let end = range
        .offset
        .checked_add(range.length)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    input
        .get(range.offset..end)
        .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
}
