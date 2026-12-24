// SPDX-License-Identifier: MIT OR Apache-2.0

//! PPM tile-part packet-header stream assembly.

use alloc::vec::Vec;

use super::super::{PpmHeaderStretch, PpmPayload, SegmentFailure};
use super::allocation::HeaderMarkerBudget;
use crate::error::{MarkerError, Result, ValidationError};

/// The packed packet headers of the main header's PPM segments, sorted by
/// `Zppm`, in packet order.
pub(super) fn try_flatten_ppm_packets<'a>(
    mut markers: Vec<PpmPayload<'a>>,
    budget: &mut HeaderMarkerBudget,
) -> Result<Vec<PpmHeaderStretch<'a>>> {
    let marker_capacity = markers.capacity();
    let mut packets = Vec::new();
    visit_ppm_packets(&mut markers, |packet| {
        budget.try_reserve_next(&mut packets)?;
        packets.push(packet);
        Ok(())
    })
    .map_err(|failure| failure.error)?;
    drop(markers);
    budget.release_capacity::<PpmPayload<'_>>(marker_capacity)?;
    Ok(packets)
}

/// Check the main header's PPM segments as [`try_flatten_ppm_packets`] does,
/// without building the packet index.
pub(super) fn check_ppm_markers(
    markers: &mut [PpmPayload<'_>],
) -> core::result::Result<(), SegmentFailure> {
    visit_ppm_packets(markers, |_| Ok(()))
}

/// Sort `markers` by `Zppm`, which must number them 0, 1, 2 and so on (ITU-T
/// T.800 A.7.4), then pass each packet header of their joined data to
/// `visit`: a 4-byte `Nppm`, then that many bytes, which may continue into
/// the next segment.
fn visit_ppm_packets<'a>(
    markers: &mut [PpmPayload<'a>],
    mut visit: impl FnMut(PpmHeaderStretch<'a>) -> Result<()>,
) -> core::result::Result<(), SegmentFailure> {
    // A repeated index fails the check below whatever order it sorts in.
    markers.sort_unstable_by_key(|marker| marker.index);
    for (expected, marker) in markers.iter().enumerate() {
        if u8::try_from(expected).ok() != Some(marker.index) {
            return Err(SegmentFailure {
                length_offset: marker.length_offset,
                error: MarkerError::ParseFailure("PPM").into(),
            });
        }
    }

    let mut cursor = PpmPayloadCursor::new(markers);
    cursor
        .visit_packets(&mut visit)
        .map_err(|error| SegmentFailure {
            length_offset: cursor.length_offset(),
            error,
        })
}

struct PpmPayloadCursor<'markers, 'data> {
    markers: &'markers [PpmPayload<'data>],
    marker: usize,
    offset: usize,
}

impl<'markers, 'data> PpmPayloadCursor<'markers, 'data> {
    const fn new(markers: &'markers [PpmPayload<'data>]) -> Self {
        Self {
            markers,
            marker: 0,
            offset: 0,
        }
    }

    fn visit_packets(
        &mut self,
        visit: &mut impl FnMut(PpmHeaderStretch<'data>) -> Result<()>,
    ) -> Result<()> {
        while let Some(packet_len) = self.read_u32()? {
            let mut remaining =
                usize::try_from(packet_len).map_err(|_| ValidationError::ImageTooLarge)?;
            if remaining == 0 {
                visit(PpmHeaderStretch {
                    bytes: &[],
                    ends_tile_part: true,
                })?;
                continue;
            }
            while remaining != 0 {
                let data = self
                    .take_fragment(remaining)
                    .ok_or(MarkerError::ParseFailure("PPM"))?;
                remaining -= data.len();
                visit(PpmHeaderStretch {
                    bytes: data,
                    ends_tile_part: remaining == 0,
                })?;
            }
        }
        Ok(())
    }

    /// The `Lppm` offset of the segment the cursor is in, or of the last
    /// segment once it has read them all.
    fn length_offset(&self) -> usize {
        self.markers
            .get(self.marker)
            .or_else(|| self.markers.last())
            .map_or(0, |marker| marker.length_offset)
    }

    fn read_u32(&mut self) -> Result<Option<u32>> {
        let Some(first) = self.next_byte() else {
            return Ok(None);
        };
        let mut bytes = [first, 0, 0, 0];
        for byte in &mut bytes[1..] {
            *byte = self.next_byte().ok_or(MarkerError::ParseFailure("PPM"))?;
        }
        Ok(Some(u32::from_be_bytes(bytes)))
    }

    fn next_byte(&mut self) -> Option<u8> {
        loop {
            let data = self.markers.get(self.marker)?.bytes;
            if let Some(byte) = data.get(self.offset).copied() {
                self.offset += 1;
                return Some(byte);
            }
            self.marker += 1;
            self.offset = 0;
        }
    }

    fn take_fragment(&mut self, max_len: usize) -> Option<&'data [u8]> {
        loop {
            let data = self.markers.get(self.marker)?.bytes;
            if self.offset == data.len() {
                self.marker += 1;
                self.offset = 0;
                continue;
            }
            let end = self.offset.saturating_add(max_len).min(data.len());
            let fragment = data.get(self.offset..end)?;
            self.offset = end;
            return Some(fragment);
        }
    }
}

#[cfg(test)]
mod tests;
