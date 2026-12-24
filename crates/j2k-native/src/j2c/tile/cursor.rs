// SPDX-License-Identifier: MIT OR Apache-2.0

//! Allocation-free decode cursors over immutable retained tile-part metadata.

use super::{PltPacketLengths, TilePartPackets};
use crate::reader::BitCursor;

pub(crate) enum TilePartCursor<'part, 'data> {
    Merged {
        data: BitCursor<'data>,
        packet_lengths: PacketLengthCursor<'part>,
    },
    Separated {
        retained_headers: &'part [BitCursor<'data>],
        active_header_reader: usize,
        header: BitCursor<'data>,
        body: BitCursor<'data>,
        packet_lengths: PacketLengthCursor<'part>,
    },
}

pub(crate) struct PacketLengthCursor<'part> {
    present: bool,
    lengths: &'part [u32],
    next: usize,
}

impl<'part> PacketLengthCursor<'part> {
    fn new(metadata: &'part PltPacketLengths) -> Self {
        Self {
            present: metadata.plt_present,
            lengths: &metadata.lengths,
            next: 0,
        }
    }

    fn next(&mut self) -> Option<PacketLengthExpectation> {
        if !self.present {
            return Some(PacketLengthExpectation::NotTracked);
        }
        let packet_length = self.lengths.get(self.next).copied()?;
        self.next += 1;
        Some(PacketLengthExpectation::Length(packet_length))
    }

    fn fully_consumed(&self) -> bool {
        !self.present || self.next == self.lengths.len()
    }
}

enum PacketLengthExpectation {
    NotTracked,
    Length(u32),
}

impl<'data> TilePartPackets<'data> {
    pub(crate) fn cursor<'part>(&'part self) -> Option<TilePartCursor<'part, 'data>> {
        match self {
            Self::InlineHeaders(part) => Some(TilePartCursor::Merged {
                data: part.packets.clone(),
                packet_lengths: PacketLengthCursor::new(&part.plt_lengths),
            }),
            Self::PackedHeaders(part) => Some(TilePartCursor::Separated {
                retained_headers: &part.headers,
                active_header_reader: 0,
                header: part.headers.first()?.clone(),
                body: part.bodies.clone(),
                packet_lengths: PacketLengthCursor::new(&part.plt_lengths),
            }),
        }
    }
}

impl<'data> TilePartCursor<'_, 'data> {
    #[cfg(feature = "std")]
    pub(crate) fn inline_offset(&self) -> Option<usize> {
        match self {
            Self::Merged { data, .. } => Some(data.byte_position()),
            Self::Separated { .. } => None,
        }
    }

    /// Advance a validated derived range, without touching PLT expectations.
    #[cfg(feature = "std")]
    pub(crate) fn skip_derived_packet(&mut self, start: usize, end: usize) -> Option<()> {
        let Self::Merged {
            data,
            packet_lengths,
        } = self
        else {
            return None;
        };
        if packet_lengths.present || data.byte_position() != start || end <= start {
            return None;
        }
        data.pass_over(end.checked_sub(start)?)
    }

    pub(crate) fn header(&mut self) -> &mut BitCursor<'data> {
        match self {
            Self::Merged { data, .. } => data,
            Self::Separated {
                retained_headers,
                active_header_reader,
                header,
                ..
            } => {
                while header.all_read() && *active_header_reader + 1 < retained_headers.len() {
                    *active_header_reader += 1;
                    *header = retained_headers[*active_header_reader].clone();
                }
                header
            }
        }
    }

    pub(crate) fn body(&mut self) -> &mut BitCursor<'data> {
        match self {
            Self::Merged { data, .. } => data,
            Self::Separated { body, .. } => body,
        }
    }

    pub(crate) fn packet_start_offset(&self) -> Option<usize> {
        match self {
            Self::Merged {
                data,
                packet_lengths,
            } if packet_lengths.present => Some(data.byte_position()),
            Self::Merged { .. } | Self::Separated { .. } => None,
        }
    }

    pub(crate) fn validate_packet_length(&mut self, packet_start: Option<usize>) -> Option<()> {
        let expected = match self {
            Self::Merged { packet_lengths, .. } | Self::Separated { packet_lengths, .. } => {
                packet_lengths.next()?
            }
        };
        let PacketLengthExpectation::Length(expected) = expected else {
            return Some(());
        };
        let actual = match self {
            Self::Merged { data, .. } => data.byte_position().checked_sub(packet_start?)?,
            Self::Separated { .. } => {
                // PLT entries still advance one-for-one when packet headers
                // live in PPM/PPT, but there is no single interleaved range
                // from which to validate the combined header-and-body length.
                return Some(());
            }
        };
        (actual == expected as usize).then_some(())
    }

    /// Skip up to `count` whole packets, header and body, by their PLT
    /// lengths, stopping after a packet that ends the tile-part's data. Only
    /// in-band packet headers can be skipped this way. Returns how many were
    /// skipped and whether the next skip would have succeeded: `false` when
    /// the length is not signalled, the headers live in PPM/PPT, or the length
    /// runs past the tile-part, which consumes nothing of that packet.
    ///
    /// # Errors
    ///
    /// A length below `min_length`, the fewest bytes a packet with an in-band
    /// header takes (its header's first byte, and an EPH marker where the
    /// coding style requires one): skipping by it would read the next packet
    /// from the bytes of the one it skips.
    pub(crate) fn skip_packets(
        &mut self,
        count: usize,
        min_length: u32,
    ) -> Result<(usize, bool), &'static str> {
        let Self::Merged {
            data,
            packet_lengths,
        } = self
        else {
            return Ok((0, false));
        };
        if !packet_lengths.present {
            return Ok((0, false));
        }
        let mut skipped = 0;
        while skipped < count {
            if skipped > 0 && data.all_read() {
                break;
            }
            let Some(&length) = packet_lengths.lengths.get(packet_lengths.next) else {
                return Ok((skipped, false));
            };
            if length < min_length {
                return Err("PLT packet length is shorter than any packet");
            }
            if data.pass_over(length as usize).is_none() {
                return Ok((skipped, false));
            }
            packet_lengths.next += 1;
            skipped += 1;
        }
        Ok((skipped, true))
    }

    pub(crate) fn validate_all_packet_lengths_consumed(&self) -> Option<()> {
        let consumed = match self {
            Self::Merged { packet_lengths, .. } | Self::Separated { packet_lengths, .. } => {
                packet_lengths.fully_consumed()
            }
        };
        consumed.then_some(())
    }
}

#[cfg(test)]
mod tests;
