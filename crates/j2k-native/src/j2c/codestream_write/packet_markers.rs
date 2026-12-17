// SPDX-License-Identifier: MIT OR Apache-2.0

//! Allocation-free packet-length and separated-header marker serialization.

use alloc::vec::Vec;

use super::{markers, write_marker, TilePartData};
use crate::j2c::encode::allocation::checked_add_bytes;
use crate::{EncodeError, EncodeResult};

pub(super) const PACKET_HEADER_MARKER_PAYLOAD_LIMIT: usize = u16::MAX as usize - 3;
pub(super) const PPM_PACKET_HEADER_LIMIT: usize = PACKET_HEADER_MARKER_PAYLOAD_LIMIT - 4;
const MAX_PACKET_MARKERS: usize = u8::MAX as usize + 1;
/// Bytes one PLT or PLM segment holds after its length and index.
const PACKET_LENGTH_SEGMENT_PAYLOAD: usize = u16::MAX as usize - 3;
/// Marker, segment length and segment index.
const PACKET_LENGTH_SEGMENT_OVERHEAD: usize = 5;
/// `Nplm` is one byte (T.800 Table A.35), so PLM can list a tile-part only
/// while its packet lengths take at most 255 bytes.
const PLM_TILE_PART_PAYLOAD_LIMIT: usize = u8::MAX as usize;

pub(super) fn plt_marker_bytes(packet_lengths: &[u32]) -> EncodeResult<usize> {
    let mut total = 0usize;
    let mut segments = 0usize;
    let mut start = 0usize;
    while let Some((end, payload)) = next_plt_segment(packet_lengths, start) {
        total = add_packet_length_segment(
            total,
            payload,
            &mut segments,
            "PLT packet lengths require more than 256 marker segments",
            "PLT marker byte length overflow",
        )?;
        start = end;
    }
    Ok(total)
}

pub(super) fn plm_marker_bytes(tiles: &[TilePartData<'_>]) -> EncodeResult<usize> {
    let mut total = 0usize;
    let mut segments = 0usize;
    let mut start = 0usize;
    while let Some((end, payload)) = next_plm_segment(tiles, start)? {
        total = add_packet_length_segment(
            total,
            payload,
            &mut segments,
            "PLM packet lengths require more than 256 marker segments",
            "PLM marker byte length overflow",
        )?;
        start = end;
    }
    Ok(total)
}

pub(super) fn ppm_marker_bytes(tiles: &[TilePartData<'_>]) -> EncodeResult<usize> {
    if tiles.iter().any(|tile| tile.packet_headers.is_empty()) {
        return invalid("PPM encode requires separated packet headers");
    }
    let mut total = 0usize;
    let mut marker_count = 0usize;
    let mut cursor = HeaderCursor::default();
    while let Some((end, payload)) = next_ppm_chunk(tiles, cursor)? {
        total = add_ppm_marker(total, payload, &mut marker_count)?;
        cursor = end;
    }
    Ok(total)
}

pub(super) fn ppt_marker_bytes(packet_headers: &[Vec<u8>]) -> EncodeResult<usize> {
    let payload = packet_headers.iter().try_fold(0usize, |bytes, header| {
        checked_add_bytes(bytes, header.len(), "PPT marker payload length")
    })?;
    chunked_marker_bytes(
        payload,
        PACKET_HEADER_MARKER_PAYLOAD_LIMIT,
        5,
        "PPT packet headers require more than 256 marker segments",
        "PPT marker byte length overflow",
    )
}

pub(super) fn write_plt_markers(out: &mut Vec<u8>, packet_lengths: &[u32]) -> EncodeResult<()> {
    plt_marker_bytes(packet_lengths)?;
    let mut start = 0usize;
    let mut sequence = 0usize;
    while let Some((end, payload)) = next_plt_segment(packet_lengths, start) {
        begin_packet_length_segment(out, markers::PLT, sequence, payload)?;
        write_packet_lengths(out, &packet_lengths[start..end]);
        sequence += 1;
        start = end;
    }
    Ok(())
}

/// Write the PLM segments of the main header: for each tile-part in
/// codestream order, the one-byte count `Nplm` of the bytes its packet
/// lengths take, then those lengths (T.800 A.7.2).
pub(super) fn write_plm_markers(out: &mut Vec<u8>, tiles: &[TilePartData<'_>]) -> EncodeResult<()> {
    plm_marker_bytes(tiles)?;
    let mut start = 0usize;
    let mut sequence = 0usize;
    while let Some((end, payload)) = next_plm_segment(tiles, start)? {
        begin_packet_length_segment(out, markers::PLM, sequence, payload)?;
        for tile in &tiles[start..end] {
            let length_bytes = packet_length_payload_len(tile.packet_lengths)?;
            out.push(
                u8::try_from(length_bytes).map_err(|_| EncodeError::InternalInvariant {
                    what: "validated PLM tile-part length count exceeds u8",
                })?,
            );
            write_packet_lengths(out, tile.packet_lengths);
        }
        sequence += 1;
        start = end;
    }
    Ok(())
}

pub(super) fn write_ppm_markers(out: &mut Vec<u8>, tiles: &[TilePartData<'_>]) -> EncodeResult<()> {
    ppm_marker_bytes(tiles)?;
    let mut cursor = HeaderCursor::default();
    let mut sequence = 0usize;
    while let Some((end, payload)) = next_ppm_chunk(tiles, cursor)? {
        write_marker(out, markers::PPM);
        let marker_len =
            u16::try_from(payload + 3).map_err(|_| EncodeError::InternalInvariant {
                what: "validated PPM marker length exceeds u16",
            })?;
        out.extend_from_slice(&marker_len.to_be_bytes());
        out.push(
            u8::try_from(sequence).map_err(|_| EncodeError::InternalInvariant {
                what: "validated PPM marker sequence exceeds u8",
            })?,
        );
        while cursor != end {
            let header =
                next_ppm_header(tiles, &mut cursor)?.ok_or(EncodeError::InternalInvariant {
                    what: "validated PPM header cursor ended early",
                })?;
            if let Some(tile_part_len) = header.tile_part_len {
                out.extend_from_slice(&tile_part_len.to_be_bytes());
            }
            out.extend_from_slice(header.data);
        }
        sequence += 1;
    }
    Ok(())
}

pub(super) fn write_ppt_markers(out: &mut Vec<u8>, packet_headers: &[Vec<u8>]) -> EncodeResult<()> {
    let total_payload = packet_headers.iter().try_fold(0usize, |bytes, header| {
        checked_add_bytes(bytes, header.len(), "PPT marker payload length")
    })?;
    ppt_marker_bytes(packet_headers)?;
    let mut payload_remaining = total_payload;
    let mut chunk_remaining = 0usize;
    let mut sequence = 0usize;
    for header in packet_headers {
        let mut remaining = header.as_slice();
        while !remaining.is_empty() {
            if chunk_remaining == 0 {
                let chunk_len = payload_remaining.min(PACKET_HEADER_MARKER_PAYLOAD_LIMIT);
                write_marker(out, markers::PPT);
                let marker_len =
                    u16::try_from(chunk_len + 3).map_err(|_| EncodeError::InternalInvariant {
                        what: "validated PPT marker length exceeds u16",
                    })?;
                out.extend_from_slice(&marker_len.to_be_bytes());
                out.push(
                    u8::try_from(sequence).map_err(|_| EncodeError::InternalInvariant {
                        what: "validated PPT marker sequence exceeds u8",
                    })?,
                );
                sequence += 1;
                chunk_remaining = chunk_len;
                payload_remaining -= chunk_len;
            }
            let take = chunk_remaining.min(remaining.len());
            out.extend_from_slice(&remaining[..take]);
            remaining = &remaining[take..];
            chunk_remaining -= take;
        }
    }
    Ok(())
}

/// The packet lengths from `start` that fit one PLT segment. A segment ends
/// on a completed packet length (T.800 A.7.3), so a length is never split
/// across two. Returns the index after the last length taken and the
/// segment's payload bytes, or `None` once every length is placed.
fn next_plt_segment(packet_lengths: &[u32], start: usize) -> Option<(usize, usize)> {
    if start >= packet_lengths.len() {
        return None;
    }
    let mut end = start;
    let mut payload = 0usize;
    while let Some(&length) = packet_lengths.get(end) {
        let bytes = encoded_packet_length_len(length);
        if payload + bytes > PACKET_LENGTH_SEGMENT_PAYLOAD {
            break;
        }
        payload += bytes;
        end += 1;
    }
    Some((end, payload))
}

/// The tile-parts from `start` whose `Nplm` byte and packet lengths fit one
/// PLM segment whole. Returns the index after the last tile-part taken and
/// the segment's payload bytes, or `None` once every tile-part is placed.
fn next_plm_segment(
    tiles: &[TilePartData<'_>],
    start: usize,
) -> EncodeResult<Option<(usize, usize)>> {
    if start >= tiles.len() {
        return Ok(None);
    }
    let mut end = start;
    let mut payload = 0usize;
    while let Some(tile) = tiles.get(end) {
        let length_bytes = packet_length_payload_len(tile.packet_lengths)?;
        if length_bytes > PLM_TILE_PART_PAYLOAD_LIMIT {
            return invalid(
                "PLM holds at most 255 bytes of packet lengths per tile-part. Use PLT or fewer packets per tile-part",
            );
        }
        let entry = length_bytes + 1;
        if payload + entry > PACKET_LENGTH_SEGMENT_PAYLOAD {
            break;
        }
        payload += entry;
        end += 1;
    }
    Ok(Some((end, payload)))
}

fn add_packet_length_segment(
    total: usize,
    payload: usize,
    segments: &mut usize,
    count_error: &'static str,
    overflow_what: &'static str,
) -> EncodeResult<usize> {
    *segments += 1;
    if *segments > MAX_PACKET_MARKERS {
        return invalid(count_error);
    }
    checked_add_bytes(
        total,
        payload + PACKET_LENGTH_SEGMENT_OVERHEAD,
        overflow_what,
    )
}

fn begin_packet_length_segment(
    out: &mut Vec<u8>,
    marker_code: u8,
    sequence: usize,
    payload: usize,
) -> EncodeResult<()> {
    write_marker(out, marker_code);
    let segment_len = u16::try_from(payload + 3).map_err(|_| EncodeError::InternalInvariant {
        what: "validated packet-length marker length exceeds u16",
    })?;
    out.extend_from_slice(&segment_len.to_be_bytes());
    out.push(
        u8::try_from(sequence).map_err(|_| EncodeError::InternalInvariant {
            what: "validated packet-length marker sequence exceeds u8",
        })?,
    );
    Ok(())
}

fn write_packet_lengths(out: &mut Vec<u8>, packet_lengths: &[u32]) {
    for &packet_length in packet_lengths {
        let (encoded, start) = encode_packet_length(packet_length);
        out.extend_from_slice(&encoded[start..]);
    }
}

fn packet_length_payload_len(packet_lengths: &[u32]) -> EncodeResult<usize> {
    packet_lengths.iter().try_fold(0usize, |bytes, &length| {
        checked_add_bytes(
            bytes,
            encoded_packet_length_len(length),
            "packet length marker payload",
        )
    })
}

fn encoded_packet_length_len(value: u32) -> usize {
    let bits = value.bit_width();
    if bits == 0 {
        1
    } else {
        bits.div_ceil(7) as usize
    }
}

fn encode_packet_length(mut value: u32) -> ([u8; 5], usize) {
    let mut encoded = [0_u8; 5];
    let mut start = encoded.len();
    loop {
        start -= 1;
        encoded[start] = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            break;
        }
    }
    let final_index = encoded.len() - 1;
    for byte in &mut encoded[start..final_index] {
        *byte |= 0x80;
    }
    (encoded, start)
}

fn chunked_marker_bytes(
    payload: usize,
    chunk_size: usize,
    marker_overhead: usize,
    count_error: &'static str,
    overflow_what: &'static str,
) -> EncodeResult<usize> {
    if payload == 0 {
        return Ok(0);
    }
    let marker_count = payload.div_ceil(chunk_size);
    if marker_count > MAX_PACKET_MARKERS {
        return invalid(count_error);
    }
    let overhead =
        marker_count
            .checked_mul(marker_overhead)
            .ok_or(EncodeError::ArithmeticOverflow {
                what: overflow_what,
            })?;
    checked_add_bytes(payload, overhead, overflow_what)
}

fn add_ppm_marker(total: usize, payload: usize, marker_count: &mut usize) -> EncodeResult<usize> {
    *marker_count = marker_count
        .checked_add(1)
        .ok_or(EncodeError::ArithmeticOverflow {
            what: "packet-header marker count",
        })?;
    if *marker_count > MAX_PACKET_MARKERS {
        return invalid("PPM packet headers require more than 256 marker segments");
    }
    checked_add_bytes(
        total,
        payload
            .checked_add(5)
            .ok_or(EncodeError::ArithmeticOverflow {
                what: "packet-header marker byte length",
            })?,
        "packet-header marker byte length",
    )
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct HeaderCursor {
    tile: usize,
    header: usize,
}

struct PpmHeader<'a> {
    tile_part_len: Option<u32>,
    data: &'a [u8],
}

fn next_ppm_chunk(
    tiles: &[TilePartData<'_>],
    start: HeaderCursor,
) -> EncodeResult<Option<(HeaderCursor, usize)>> {
    let mut end = start;
    let mut payload = 0usize;
    loop {
        let before = end;
        let Some(header) = next_ppm_header(tiles, &mut end)? else {
            break;
        };
        if header.data.len() > PPM_PACKET_HEADER_LIMIT {
            return invalid("PPM packet header exceeds marker payload limit");
        }
        let entry_len = header
            .data
            .len()
            .checked_add(usize::from(header.tile_part_len.is_some()) * 4)
            .ok_or(EncodeError::ArithmeticOverflow {
                what: "PPM marker payload length",
            })?;
        if payload != 0
            && payload
                .checked_add(entry_len)
                .is_none_or(|bytes| bytes > PACKET_HEADER_MARKER_PAYLOAD_LIMIT)
        {
            end = before;
            break;
        }
        payload = checked_add_bytes(payload, entry_len, "PPM marker payload length")?;
    }
    Ok((payload != 0).then_some((end, payload)))
}

fn next_ppm_header<'a>(
    tiles: &[TilePartData<'a>],
    cursor: &mut HeaderCursor,
) -> EncodeResult<Option<PpmHeader<'a>>> {
    loop {
        let Some(tile) = tiles.get(cursor.tile) else {
            return Ok(None);
        };
        if let Some(header) = tile.packet_headers.get(cursor.header) {
            let tile_part_len = if cursor.header == 0 {
                Some(ppm_tile_part_header_len(tile.packet_headers)?)
            } else {
                None
            };
            cursor.header += 1;
            if cursor.header == tile.packet_headers.len() {
                cursor.tile += 1;
                cursor.header = 0;
            }
            return Ok(Some(PpmHeader {
                tile_part_len,
                data: header,
            }));
        }
        cursor.tile += 1;
        cursor.header = 0;
    }
}

fn ppm_tile_part_header_len(headers: &[Vec<u8>]) -> EncodeResult<u32> {
    let len = headers.iter().try_fold(0usize, |total, header| {
        checked_add_bytes(total, header.len(), "PPM tile-part packet headers")
    })?;
    u32::try_from(len).map_err(|_| EncodeError::InvalidInput {
        what: "PPM tile-part packet headers exceed u32",
    })
}

fn invalid<T>(what: &'static str) -> EncodeResult<T> {
    Err(EncodeError::InvalidInput { what })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn tile_part(packet_lengths: &[u32]) -> TilePartData<'_> {
        TilePartData {
            tile_index: 0,
            tile_part_index: 0,
            num_tile_parts: 1,
            data: &[],
            packet_lengths,
            packet_headers: &[],
        }
    }

    /// The payload after `Zplt` or `Zplm` of every segment of `marker_code`
    /// in `bytes`, which holds nothing but such segments.
    fn segment_payloads(bytes: &[u8], marker_code: u8) -> Vec<&[u8]> {
        let mut payloads = Vec::new();
        let mut offset = 0;
        while offset < bytes.len() {
            assert_eq!(bytes[offset..offset + 2], [0xff, marker_code]);
            let length = usize::from(u16::from_be_bytes([bytes[offset + 2], bytes[offset + 3]]));
            assert_eq!(
                usize::from(bytes[offset + 4]),
                payloads.len(),
                "segment index"
            );
            payloads.push(&bytes[offset + 5..offset + 2 + length]);
            offset += 2 + length;
        }
        payloads
    }

    #[test]
    fn plm_counts_each_tile_part_in_one_byte() {
        let first = [0, 127, 128];
        let second: [u32; 0] = [];
        let third = [16_384];
        let tiles = [tile_part(&first), tile_part(&second), tile_part(&third)];
        let mut out = Vec::new();

        write_plm_markers(&mut out, &tiles).expect("PLM writes");

        assert_eq!(
            out,
            [
                0xff, 0x57, 0x00, 0x0d, 0x00, // PLM, Lplm, Zplm
                0x04, 0x00, 0x7f, 0x81, 0x00, // Nplm and three lengths
                0x00, // a tile-part without packets
                0x03, 0x81, 0x80, 0x00, // Nplm and one length
            ]
        );
        assert_eq!(plm_marker_bytes(&tiles).expect("PLM size"), out.len());
    }

    #[test]
    fn plm_refuses_a_tile_part_whose_lengths_need_more_than_one_count_byte() {
        // 255 one-byte lengths fit Nplm; one more does not.
        let fits = vec![1_u32; 255];
        let too_many = vec![1_u32; 256];

        let mut out = Vec::new();
        write_plm_markers(&mut out, &[tile_part(&fits)]).expect("255 bytes fit");
        assert_eq!(out[5], 255);

        for result in [
            plm_marker_bytes(&[tile_part(&too_many)]).map(|_| ()),
            write_plm_markers(&mut Vec::new(), &[tile_part(&too_many)]),
        ] {
            assert!(matches!(result, Err(EncodeError::InvalidInput { .. })));
        }
    }

    #[test]
    fn plm_starts_a_new_segment_instead_of_splitting_a_tile_part() {
        // Each tile-part takes 256 bytes (Nplm and 255 lengths); 255 of them
        // fill 65280 of a segment's 65532 bytes and the next one does not fit.
        let lengths = vec![1_u32; 255];
        let tiles: Vec<_> = (0..300).map(|_| tile_part(&lengths)).collect();
        let mut out = Vec::new();

        write_plm_markers(&mut out, &tiles).expect("PLM writes");

        let payloads = segment_payloads(&out, 0x57);
        assert_eq!(
            payloads
                .iter()
                .map(|payload| payload.len())
                .collect::<Vec<_>>(),
            [255 * 256, 45 * 256]
        );
        assert_eq!(plm_marker_bytes(&tiles).expect("PLM size"), out.len());
    }

    #[test]
    fn plt_segments_end_on_a_completed_packet_length() {
        // Two-byte lengths, with one one-byte length first so that a segment
        // filled to its last byte would end inside a length.
        let mut lengths = vec![128_u32; 40_000];
        lengths[0] = 1;
        let mut out = Vec::new();

        write_plt_markers(&mut out, &lengths).expect("PLT writes");

        let payloads = segment_payloads(&out, 0x58);
        assert_eq!(payloads.len(), 2);
        assert_eq!(payloads[0].len(), PACKET_LENGTH_SEGMENT_PAYLOAD - 1);
        for payload in &payloads {
            assert_eq!(payload.last().expect("segment holds lengths") & 0x80, 0);
        }
        assert_eq!(
            payloads.iter().map(|payload| payload.len()).sum::<usize>(),
            1 + 39_999 * 2
        );
        assert_eq!(plt_marker_bytes(&lengths).expect("PLT size"), out.len());
    }
}
