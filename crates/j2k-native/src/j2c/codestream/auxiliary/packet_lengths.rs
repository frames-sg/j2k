// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded parsing of PLM/PLT packet-length metadata.

use alloc::vec::Vec;
use core::mem::size_of;

use super::super::{PacketLengthSegment, SegmentFailure};
use crate::error::{MarkerError, Result, ValidationError};
use crate::reader::BitCursor;
use crate::try_reserve_decode_elements;
#[cfg(test)]
use crate::DEFAULT_MAX_DECODE_BYTES;

/// A main-header PLM segment (ITU-T T.800 A.7.2): its index `Zplm`, the
/// bytes after it, and the offset of its `Lplm`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlmSegment<'a> {
    pub(crate) length_offset: usize,
    pub(crate) sequence_idx: u8,
    legacy: bool,
    pub(crate) payload: &'a [u8],
}

/// Read the PLM segment at `reader`, just after its marker. Its packet
/// lengths are read with the other PLM segments', by
/// [`count_plm_packet_lengths`].
pub(crate) fn plm_segment<'a>(reader: &mut BitCursor<'a>) -> Result<PlmSegment<'a>> {
    let length_offset = reader.byte_position();
    let segment_len = reader
        .take_u16()
        .and_then(|length| length.checked_sub(2))
        .ok_or(MarkerError::ParseFailure("PLM"))? as usize;
    let segment = reader
        .take_bytes(segment_len)
        .ok_or(MarkerError::ParseFailure("PLM"))?;
    let (&sequence_idx, payload) = segment
        .split_first()
        .ok_or(MarkerError::ParseFailure("PLM"))?;
    Ok(PlmSegment {
        length_offset,
        sequence_idx,
        legacy: false,
        payload,
    })
}

/// Put `segments` in increasing `Zplm` order, repeated indexes in codestream
/// order, and count the packet lengths they list together (see
/// [`visit_plm_runs`]). On failure, the segment the reading stopped in.
pub(crate) fn count_plm_packet_lengths(
    segments: &mut [PlmSegment<'_>],
    tile_parts: &BitCursor<'_>,
) -> core::result::Result<usize, SegmentFailure> {
    // Codestream offsets differ, so this order is the stable one by Zplm.
    segments.sort_unstable_by_key(|segment| (segment.sequence_idx, segment.length_offset));
    // Below 256 bytes the three zero bytes before a legacy count are
    // empty entries in the standard layout and yield the same lengths.
    let ambiguous = segments
        .iter()
        .any(|s| s.payload.len() > 4 + usize::from(u8::MAX))
        && segments.iter().all(|s| legacy_plm_run(s.payload).is_some());
    if ambiguous
        && !standard_entries_match_tiles(segments, tile_parts.clone()).map_err(|error| {
            SegmentFailure {
                length_offset: segments.first().map_or(0, |segment| segment.length_offset),
                error,
            }
        })?
    {
        for segment in &mut *segments {
            segment.legacy = true;
        }
    }
    let mut packet_count = 0_usize;
    visit_plm_runs(segments, |run| {
        packet_count = packet_count
            .checked_add(packet_length_slots(run, "PLM")?)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(())
    })?;
    Ok(packet_count)
}

/// Pass `visit` each packet length that `segments`, put in order by
/// [`count_plm_packet_lengths`], list.
pub(crate) fn visit_plm_packet_lengths(
    segments: &[PlmSegment<'_>],
    mut visit: impl FnMut(u32),
) -> Result<()> {
    visit_plm_runs(segments, |run| {
        visit_packet_lengths(run, "PLM", &mut visit)?;
        Ok(())
    })
    .map_err(|failure| failure.error)
}

/// Pass `visit` the packet-length bytes of `segments`, in order, a run at a
/// time. Their bytes after `Zplm` make one series of entries (T.800 A.7.2,
/// Table A.36): a one-byte count `Nplm`, then that many bytes of packet
/// lengths for one tile-part. An entry may continue into the next segment,
/// which then starts with its lengths rather than an `Nplm`. Each run lies
/// in one entry and one segment, and must end on a complete length: an
/// entry ends on one, and so does every segment. The series must not end
/// inside an entry.
///
/// A segment that releases 0.13 to 0.15.0 of this library wrote is read as
/// they wrote it; see [`legacy_plm_run`].
fn visit_plm_runs<'a>(
    segments: &[PlmSegment<'a>],
    mut visit: impl FnMut(&'a [u8]) -> Result<()>,
) -> core::result::Result<(), SegmentFailure> {
    let mut entry_left = 0_usize;
    for segment in segments {
        let fail = |error| SegmentFailure {
            length_offset: segment.length_offset,
            error,
        };
        if segment.legacy {
            legacy_plm_run(segment.payload)
                .ok_or_else(|| MarkerError::ParseFailure("PLM").into())
                .and_then(&mut visit)
                .map_err(fail)?;
            continue;
        }
        let mut rest = segment.payload;
        while let Some((&count, after_count)) = rest.split_first() {
            if entry_left == 0 {
                entry_left = usize::from(count);
                rest = after_count;
            } else {
                let (run, after_run) = rest.split_at(entry_left.min(rest.len()));
                entry_left -= run.len();
                rest = after_run;
                visit(run).map_err(fail)?;
            }
        }
    }
    if entry_left != 0 {
        return Err(SegmentFailure {
            length_offset: segments.last().map_or(0, |segment| segment.length_offset),
            error: MarkerError::ParseFailure("PLM").into(),
        });
    }
    Ok(())
}

/// The packet lengths of a PLM segment as releases 0.13 to 0.15.0 of this
/// library wrote it: after `Zplm`, a four-byte big-endian byte count `n`,
/// then exactly `n` bytes of lengths, one run for every tile-part together.
/// `None` for a payload of any other shape.
fn legacy_plm_run(payload: &[u8]) -> Option<&[u8]> {
    let (count, run) = payload.split_first_chunk::<4>()?;
    let count = usize::try_from(u32::from_be_bytes(*count)).ok()?;
    (count == run.len()).then_some(run)
}

/// Two leading empty tile-parts can make a standard PLM look like an
/// old four-byte count. Prefer the standard reading if it describes one
/// entry per tile-part. Only ambiguous legacy-shaped inputs take this
/// path. Follow Psot offsets without reading packet bodies.
fn standard_entries_match_tiles(
    segments: &[PlmSegment<'_>],
    mut reader: BitCursor<'_>,
) -> Result<bool> {
    use crate::j2c::codestream::markers;
    let mut payload = segments.iter().flat_map(|s| s.payload.iter());
    while let Some(&size) = payload.next() {
        reader.check_stop_flag()?;
        if size != 0 && payload.nth(usize::from(size) - 1).is_none() {
            return Ok(false);
        }
        let Some(&[0xff, markers::SOT, 0, 10, _, _, a, b, c, d]) = reader.peek_bytes(10) else {
            return Ok(false);
        };
        let length = u32::from_be_bytes([a, b, c, d]) as usize;
        if length == 0 {
            // An open-ended tile-part must be the last.
            return Ok(payload.next().is_none());
        }
        if length < 14 || reader.pass_over(length).is_none() {
            return Ok(false);
        }
    }
    Ok(reader.peek_marker() == Some(markers::EOC))
}

pub(crate) fn plt_marker(
    reader: &mut BitCursor<'_>,
    max_owned_bytes: usize,
) -> Result<PacketLengthSegment> {
    let segment_len = reader
        .take_u16()
        .and_then(|length| length.checked_sub(2))
        .ok_or(MarkerError::ParseFailure("PLT"))? as usize;
    let segment = reader
        .take_bytes(segment_len)
        .ok_or(MarkerError::ParseFailure("PLT"))?;
    let (&sequence_idx, payload) = segment
        .split_first()
        .ok_or(MarkerError::ParseFailure("PLT"))?;
    let packet_lengths = decode_packet_lengths_with_limit(payload, max_owned_bytes, "PLT")?;

    Ok(PacketLengthSegment {
        index: sequence_idx,
        packet_lengths,
    })
}

#[cfg(test)]
pub(crate) fn decode_packet_lengths(data: &[u8]) -> Result<Vec<u32>> {
    decode_packet_lengths_with_limit(data, DEFAULT_MAX_DECODE_BYTES, "packet lengths")
}

fn decode_packet_lengths_with_limit(
    data: &[u8],
    max_owned_bytes: usize,
    marker: &'static str,
) -> Result<Vec<u32>> {
    let packet_count = packet_length_slots(data, marker)?;
    validate_output_bytes(packet_count, max_owned_bytes)?;

    let mut packet_lengths = Vec::new();
    try_reserve_decode_elements(&mut packet_lengths, packet_count)?;
    visit_packet_lengths(data, marker, |length| packet_lengths.push(length))?;
    Ok(packet_lengths)
}

fn validate_output_bytes(packet_count: usize, max_owned_bytes: usize) -> Result<()> {
    let output_bytes = packet_count
        .checked_mul(size_of::<u32>())
        .ok_or(ValidationError::ImageTooLarge)?;
    if output_bytes > max_owned_bytes {
        return Err(ValidationError::ImageTooLarge.into());
    }
    Ok(())
}

/// Each byte with a clear high bit ends one length. Reserve that many
/// slots, then check the values as we fill them.
fn packet_length_slots(data: &[u8], marker: &'static str) -> Result<usize> {
    if data.last().is_some_and(|byte| byte & 0x80 != 0) {
        return Err(MarkerError::ParseFailure(marker).into());
    }
    Ok(data.iter().filter(|&&byte| byte & 0x80 == 0).count())
}

fn visit_packet_lengths(
    data: &[u8],
    marker: &'static str,
    mut visit: impl FnMut(u32),
) -> Result<usize> {
    let mut packet_count = 0_usize;
    let mut value = 0_u32;

    for &byte in data {
        value |= u32::from(byte & 0x7F);
        if byte & 0x80 != 0 {
            // Make room for the next group without discarding high bits.
            value = value
                .checked_mul(128)
                .ok_or(MarkerError::ParseFailure(marker))?;
        } else {
            visit(value);
            // Every packet consumes at least one input byte.
            packet_count += 1;
            value = 0;
        }
    }
    if data.last().is_some_and(|byte| byte & 0x80 != 0) {
        return Err(MarkerError::ParseFailure(marker).into());
    }
    Ok(packet_count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::DecodeError;

    #[test]
    fn packet_length_counts_match_the_decoding_walk() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2000 {
            let len = usize::try_from(next() % 16).expect("small length");
            let data: Vec<u8> = (0..len)
                .map(|_| match next() % 3 {
                    0 => 0x80 | u8::try_from(next() >> 57).expect("seven bits"),
                    _ => u8::try_from(next() >> 56).expect("top byte"),
                })
                .collect();
            // The fixtures have up to 15 groups of seven bits, so a u128
            // can hold every value before we check the u32 range.
            let expected: Option<Vec<u32>> = data
                .split_inclusive(|byte| byte & 0x80 == 0)
                .map(|groups| {
                    if groups.last()? & 0x80 != 0 {
                        return None;
                    }
                    let value = groups
                        .iter()
                        .fold(0_u128, |acc, byte| (acc << 7) | u128::from(byte & 0x7f));
                    u32::try_from(value).ok()
                })
                .collect();
            let slots = packet_length_slots(&data, "PLT");
            assert_eq!(
                slots.is_ok(),
                data.last().is_none_or(|byte| byte & 0x80 == 0),
                "{data:02x?}"
            );
            let walked = visit_packet_lengths(&data, "PLT", |_| {}).ok();
            assert_eq!(walked, expected.as_ref().map(Vec::len), "{data:02x?}");
            if let Some(count) = walked {
                assert_eq!(slots, Ok(count), "{data:02x?}");
            }
            assert_eq!(decode_packet_lengths(&data).ok(), expected, "{data:02x?}");
        }
    }

    /// The packet lengths the PLM segments in `data`, each from its marker
    /// on, list together.
    fn plm_lengths(data: &[u8]) -> Result<Vec<u32>> {
        let mut reader = BitCursor::new(data);
        let mut segments = Vec::new();
        while reader.peek_marker() == Some(0x57) {
            assert_eq!(reader.take_marker()?, 0x57, "fixture holds PLM segments");
            segments.push(plm_segment(&mut reader)?);
        }
        count_plm_packet_lengths(&mut segments, &reader).map_err(|failure| failure.error)?;
        let mut lengths = Vec::new();
        visit_plm_packet_lengths(&segments, |length| lengths.push(length))?;
        Ok(lengths)
    }

    fn plm_failure() -> DecodeError {
        DecodeError::Marker(MarkerError::ParseFailure("PLM"))
    }

    #[test]
    fn plm_lists_each_tile_part_behind_a_one_byte_count() {
        // Lplm=12, Zplm=3, then Nplm=4 with lengths 0, 127 and 128, and
        // Nplm=3 with the length 16384.
        let data = [0, 12, 3, 4, 0x00, 0x7f, 0x81, 0x00, 3, 0x81, 0x80, 0x00];
        let mut reader = BitCursor::new(&data);
        let segment = plm_segment(&mut reader).expect("PLM segment");
        assert_eq!(segment.sequence_idx, 3);
        assert_eq!(reader.byte_position(), data.len());

        let mut segments = [segment];
        assert_eq!(
            count_plm_packet_lengths(&mut segments, &reader).expect("count"),
            4
        );
        let mut lengths = Vec::new();
        visit_plm_packet_lengths(&segments, |length| lengths.push(length)).expect("lengths");
        assert_eq!(lengths, [0, 127, 128, 16384]);
    }

    #[test]
    fn plm_accepts_a_tile_part_without_packets() {
        // Nplm=0 for the first tile-part, then one length for the second.
        let data = [0xFF, 0x57, 0, 6, 0, 0, 1, 0x05];
        assert_eq!(plm_lengths(&data).expect("PLM parses"), [5]);
    }

    #[test]
    fn plm_tile_part_lengths_continue_into_the_next_segment() {
        // Zplm=0: Nplm=3 with lengths 5 and 6; Zplm=1: no Nplm, the length 7.
        let first = [0xFF, 0x57, 0, 6, 0, 3, 0x05, 0x06];
        let second = [0xFF, 0x57, 0, 4, 1, 0x07];
        assert_eq!(
            plm_lengths(&[&first[..], &second].concat()).expect("continued"),
            [5, 6, 7]
        );
        // Segments are read in Zplm order, wherever they are.
        assert_eq!(
            plm_lengths(&[&second[..], &first].concat()).expect("continued"),
            [5, 6, 7]
        );
    }

    #[test]
    fn plm_series_that_ends_inside_a_tile_part_is_rejected() {
        for data in [
            // Nplm=3 with only two bytes in the only segment.
            &[0xFF, 0x57, 0, 6, 0, 3, 0x05, 0x06][..],
            // Nplm=4 with three bytes.
            &[0xFF, 0x57, 0, 7, 0, 4, 0x01, 0x02, 0x03][..],
        ] {
            assert_eq!(plm_lengths(data).unwrap_err(), plm_failure(), "{data:02x?}");
        }
    }

    #[test]
    fn plm_segment_that_ends_inside_a_packet_length_is_rejected() {
        for data in [
            // The first segment ends on 0x86, which continues into 0x07.
            &[
                0xFF, 0x57, 0, 6, 0, 3, 0x05, 0x86, 0xFF, 0x57, 0, 4, 1, 0x07,
            ][..],
            // Nplm=1 whose only byte continues into a second byte.
            &[0xFF, 0x57, 0, 5, 0, 1, 0x81][..],
        ] {
            assert_eq!(plm_lengths(data).unwrap_err(), plm_failure(), "{data:02x?}");
        }
    }

    #[test]
    fn plm_keeps_accepting_an_empty_segment_and_repeated_indexes() {
        // Lplm=3 lists nothing; two segments with Zplm=0 are read in
        // codestream order.
        let data = [
            0xFF, 0x57, 0, 3, 0, 0xFF, 0x57, 0, 5, 0, 1, 0x02, 0xFF, 0x57, 0, 5, 0, 1, 0x03,
        ];
        assert_eq!(plm_lengths(&data).expect("PLM parses"), [2, 3]);
    }

    /// A PLM segment as releases 0.13 to 0.15.0 wrote it: Zplm, a four-byte
    /// byte count, then the lengths of every tile-part in one run.
    fn legacy_plm(sequence_idx: u8, lengths: &[u8]) -> Vec<u8> {
        let segment_len = u16::try_from(7 + lengths.len()).expect("legacy PLM length");
        let mut segment = vec![0xFF, 0x57];
        segment.extend_from_slice(&segment_len.to_be_bytes());
        segment.push(sequence_idx);
        let count = u32::try_from(lengths.len()).expect("legacy PLM count");
        segment.extend_from_slice(&count.to_be_bytes());
        segment.extend_from_slice(lengths);
        segment
    }

    #[test]
    fn standard_plm_after_two_empty_tile_parts_can_look_like_a_legacy_count() {
        // 00 00 01 00 can mean two empty entries followed by a one-byte
        // zero length, or a legacy count of 256. The lengths that follow
        // are the same bytes in both streams.
        let mut lengths = vec![255];
        lengths.extend_from_slice(&[1; 255]);
        let mut data = legacy_plm(0, &lengths);
        for index in 0..4 {
            data.extend([0xff, 0x90, 0, 10, 0, 0, 0, 0, 0, 14, index, 4, 0xff, 0x93]);
        }
        data.extend([0xff, 0xd9]);
        let mut expected = vec![0];
        expected.extend_from_slice(&[1; 255]);
        assert_eq!(plm_lengths(&data).expect("four tile-parts"), expected);
        assert_eq!(
            plm_lengths(&legacy_plm(0, &lengths)).expect("legacy run")[0],
            16_257
        );
    }

    #[test]
    fn plm_segments_written_by_releases_0_13_to_0_15_are_read_as_written() {
        // 300 bytes of lengths: 100 of one byte, then 100 of two.
        let mut expected = Vec::new();
        let mut run = Vec::new();
        for value in 0..100_u8 {
            expected.push(u32::from(value));
            run.push(value);
        }
        for value in 200..300_u32 {
            expected.push(value);
            run.extend_from_slice(&[
                0x80 | u8::try_from(value >> 7).expect("high"),
                (value & 0x7F) as u8,
            ]);
        }
        assert_eq!(run.len(), 300);
        assert_eq!(
            plm_lengths(&legacy_plm(0, &run)).expect("legacy PLM"),
            expected
        );

        // A second, short legacy segment continues the run.
        let data = [legacy_plm(1, &[0x09]), legacy_plm(0, &run)].concat();
        expected.push(9);
        assert_eq!(plm_lengths(&data).expect("two legacy PLM"), expected);

        // As before, a legacy run must end on a complete length.
        assert_eq!(
            plm_lengths(&legacy_plm(0, &[0x01, 0x81])).unwrap_err(),
            plm_failure()
        );
    }

    #[test]
    fn plt_output_limit_is_checked_before_reservation() {
        // Lplt=6: one sequence byte followed by three one-byte packet lengths.
        let data = [0, 6, 0, 1, 2, 3];
        let mut reader = BitCursor::new(&data);

        assert_eq!(
            plt_marker(&mut reader, 2 * size_of::<u32>()).unwrap_err(),
            DecodeError::Validation(ValidationError::ImageTooLarge)
        );
        assert_eq!(reader.byte_position(), data.len());
    }
}
