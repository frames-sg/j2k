// SPDX-License-Identifier: MIT OR Apache-2.0

use super::markers;
use super::read::read_segment;
use super::PpmPayload;
use crate::error::{DecodingError, MarkerError, Result};
use crate::headers::segments::{Ppm, Rgn, Uninterpreted};
use crate::reader::BitCursor;

mod packet_lengths;

#[cfg(test)]
pub(crate) use packet_lengths::decode_packet_lengths;
pub(crate) use packet_lengths::plt_marker;
pub(super) use packet_lengths::{
    count_plm_packet_lengths, plm_segment, visit_plm_packet_lengths, PlmSegment,
};

/// Read PPM (A.7.4).
pub(super) fn ppm_marker<'a>(reader: &mut BitCursor<'a>) -> Result<PpmPayload<'a>> {
    let length_offset = reader.byte_position();
    let ppm = read_segment(reader, Ppm::parse)?;
    Ok(PpmPayload {
        length_offset,
        index: ppm.index,
        bytes: ppm.data,
    })
}

/// Read RGN (A.6.3) of an image with `csiz` components.
pub(crate) fn rgn_marker(reader: &mut BitCursor<'_>, csiz: u16) -> Result<Rgn> {
    let rgn = read_segment(reader, |bytes| Rgn::parse(bytes, csiz))?;
    if rgn.style != 0 {
        return Err(DecodingError::UnsupportedFeature("explicit ROI coding").into());
    }
    Ok(rgn)
}

pub(crate) fn skip_marker_segment(reader: &mut BitCursor<'_>, marker: u8) -> Result<()> {
    match marker_segment_payload(reader) {
        Some(_) => Ok(()),
        None => Err(MarkerError::ParseFailure(markers::name(marker)).into()),
    }
}

/// Return a reader bounded by the segment length `L`, starting at the length
/// field (ITU-T T.800 A.1.3), and advance `reader` past the segment. Trailing
/// bytes inside `L` may remain unread.
pub(crate) fn declared_segment<'a>(
    reader: &mut BitCursor<'a>,
    marker: &'static str,
) -> Result<BitCursor<'a>> {
    let length = reader
        .peek_bytes(2)
        .map(|length| usize::from(u16::from_be_bytes([length[0], length[1]])))
        .filter(|&length| length >= 2)
        .ok_or(MarkerError::ParseFailure(marker))?;
    let segment = reader
        .take_bytes(length)
        .ok_or(MarkerError::ParseFailure(marker))?;
    Ok(reader.over_other_bytes(segment))
}

/// Read a segment whose fields must fill its declared length. `read` starts at
/// the length field and sees only the bytes of the segment.
pub(super) fn filled_segment<'a, T>(
    reader: &mut BitCursor<'a>,
    marker: &'static str,
    read: impl FnOnce(&mut BitCursor<'a>) -> Result<T>,
) -> Result<T> {
    let mut segment = declared_segment(reader, marker)?;
    let fields = read(&mut segment)?;
    if !segment.all_read() {
        return Err(MarkerError::ParseFailure(marker).into());
    }
    Ok(fields)
}

pub(crate) fn marker_segment_payload<'a>(reader: &mut BitCursor<'a>) -> Option<&'a [u8]> {
    read_segment(reader, Uninterpreted::parse)
        .ok()
        .map(|segment| segment.contents)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppm_retains_payload_for_cross_marker_accumulation() {
        let data = [0, 7, 3, 0, 0, 1, 0];
        let mut reader = BitCursor::new(&data);

        let marker = ppm_marker(&mut reader).expect("valid PPM marker segment");

        assert_eq!(marker.index, 3);
        assert_eq!(marker.bytes, [0, 0, 1, 0]);
        assert_eq!(reader.byte_position(), data.len());
    }
}
