// SPDX-License-Identifier: MIT OR Apache-2.0

//! Parsing of tile-part marker segments and their packet data readers.

use alloc::vec::Vec;

use super::metadata::{
    try_clone_coding_parameters, try_clone_quantization_info, TileMetadataBudget,
    TileMetadataTransaction,
};
use super::{MergedTilePart, PacketLengthMetadata, SeparatedTilePart, Tile, TilePart, TilePartEnd};
use crate::error::{bail, err, DecodingError, MarkerError, Result, TileError, ValidationError};
use crate::j2c::codestream::{
    self, markers, skip_marker_segment, CodingStyleDefault, Header, PacketLengthMarker,
    QuantizationInfo,
};
use crate::reader::BitReader;

#[expect(
    clippy::too_many_lines,
    reason = "the ordered JPEG 2000 state machine stays cohesive to preserve marker, packet, pass, and sample order"
)]
pub(super) fn parse_tile_part<'a>(
    reader: &mut BitReader<'a>,
    main_header: &Header<'a>,
    tiles: &mut [Tile<'a>],
    ppm_packet_idx: &mut usize,
    metadata_budget: &mut TileMetadataBudget,
) -> Result<TilePartEnd> {
    if main_header.partial && !tile_part_header_is_present(reader) {
        // The data ends inside this tile part's header: none of it is used,
        // and nothing after it is present.
        return Ok(TilePartEnd::Truncated);
    }
    let mut allocations = metadata_budget.transaction();
    if reader.read_marker()? != markers::SOT {
        bail!(MarkerError::Expected("SOT"));
    }

    let tile_part_header = sot_marker(reader).ok_or(MarkerError::ParseFailure("SOT"))?;

    if u32::from(tile_part_header.tile_index) >= main_header.size_data.num_tiles() {
        bail!(TileError::InvalidIndex);
    }

    let data_len = match tile_part_header.tile_part_length {
        0 => None,
        psot => Some((psot as usize).checked_sub(12).ok_or(TileError::Invalid)?),
    };
    let start = reader.offset();

    let tile = &mut tiles[tile_part_header.tile_index as usize];
    let num_components =
        u16::try_from(tile.component_infos.len()).map_err(|_| ValidationError::TooManyChannels)?;

    let mut packet_length_markers = Vec::new();
    let mut packet_lengths_present = false;
    let mut ppt_headers = Vec::new();

    if !matches!(reader.peek_bytes(2), Some([0xff, markers::SOD])) {
        apply_tile_part_defaults(reader.clone(), tile, &mut allocations)?;
    }
    loop {
        reader.check_cancelled()?;
        let Some(&[0xff, marker]) = reader.peek_bytes(2) else {
            return if main_header.strict {
                err!(MarkerError::Invalid)
            } else {
                Ok(TilePartEnd::Complete)
            };
        };

        if marker == markers::EOC {
            break;
        }
        reader.skip_bytes(2).ok_or(MarkerError::Invalid)?;
        match marker {
            markers::SOD => break,
            // COD, COC, QCD and QCC should only be used in the _first_
            // tile-part header, if they appear at all.
            markers::COD | markers::QCD => {
                // `apply_tile_part_defaults` applied them already.
                skip_marker_segment(reader).ok_or(MarkerError::ParseFailure("COD/QCD"))?;
            }
            markers::COC => {
                let (component_index, coc) = codestream::coc_marker(
                    &mut codestream::declared_segment(reader, "COC")?,
                    num_components,
                )?;
                allocations.track_temporary_vec(&coc.parameters.precinct_exponents)?;

                let component_index = component_index as usize;
                let component = tile
                    .component_infos
                    .get_mut(component_index)
                    .ok_or(ValidationError::InvalidComponentMetadata)?;
                allocations.replace_coding_parameters(
                    &mut component.coding_style.parameters,
                    coc.parameters,
                )?;
                component.coding_style.flags.raw |= coc.flags.raw;
            }
            markers::QCC => {
                let (component_index, qcc) = codestream::qcc_marker(
                    &mut codestream::declared_segment(reader, "QCC")?,
                    num_components,
                )?;
                allocations.track_temporary_vec(&qcc.step_sizes)?;

                let component_index = component_index as usize;
                let component = tile
                    .component_infos
                    .get_mut(component_index)
                    .ok_or(ValidationError::InvalidComponentMetadata)?;
                allocations.replace_quantization(&mut component.quantization_info, qcc)?;
            }
            markers::POC => {
                let progression_changes = codestream::poc_marker(
                    reader,
                    num_components,
                    allocations.remaining_bytes() / 2,
                )?;
                allocations.track_temporary_vec(&progression_changes)?;
                allocations.append_temporary(&mut tile.progression_changes, progression_changes)?;
            }
            markers::RGN => {
                let rgn = codestream::rgn_marker(reader, num_components)
                    .ok_or(MarkerError::ParseFailure("RGN"))?;
                if rgn.style != 0 {
                    bail!(DecodingError::UnsupportedFeature("explicit ROI coding"));
                }
                tile.component_infos
                    .get_mut(rgn.component_index as usize)
                    .ok_or(ValidationError::InvalidComponentMetadata)?
                    .roi_shift = rgn.shift;
            }
            markers::PPT => {
                if !main_header.ppm_packets.is_empty() {
                    bail!(TileError::PpmPptConflict);
                }

                let target_len = ppt_headers
                    .len()
                    .checked_add(1)
                    .ok_or(ValidationError::ImageTooLarge)?;
                allocations.try_reserve_temporary(&mut ppt_headers, target_len)?;
                ppt_headers.push(ppt_marker(reader).ok_or(MarkerError::ParseFailure("PPT"))?);
            }
            markers::PLT => {
                packet_lengths_present = true;
                let target_len = packet_length_markers
                    .len()
                    .checked_add(1)
                    .ok_or(ValidationError::ImageTooLarge)?;
                allocations.try_reserve_temporary(&mut packet_length_markers, target_len)?;
                let marker = codestream::plt_marker(reader, allocations.remaining_bytes())?;
                allocations.track_temporary_vec(&marker.packet_lengths)?;
                packet_length_markers.push(marker);
            }
            markers::COM => {
                skip_marker_segment(reader).ok_or(MarkerError::ParseFailure("COM"))?;
            }
            (0x30..=0x3F) => {
                // Reserved marker codes without marker segment parameters.
            }
            _ => {
                bail!(MarkerError::Unsupported);
            }
        }
    }

    if tile
        .component_infos
        .iter()
        .any(|component| component.num_resolution_levels() <= main_header.skipped_resolution_levels)
    {
        bail!(DecodingError::UnsupportedFeature(
            "tile coding style has fewer levels than the requested reduction",
        ));
    }

    let mut truncated = false;
    let mut remaining_bytes = if let Some(data_len) = data_len {
        let Some(len) = data_len.checked_sub(reader.offset() - start) else {
            return if main_header.strict {
                err!(TileError::Invalid)
            } else {
                Ok(TilePartEnd::Complete)
            };
        };
        len
    } else {
        let (len, found_eoc) =
            open_ended_packet_length(reader, main_header.strict && !main_header.partial)?;
        truncated = main_header.partial && !found_eoc;
        len
    };
    if main_header.partial {
        // A partial codestream holds the tile part's data up to its last
        // byte present; the packets past it are missing.
        let available = reader.tail().map_or(0, <[u8]>::len);
        if remaining_bytes > available {
            remaining_bytes = available;
            truncated = true;
        }
    }

    let packet_length_marker_capacity = packet_length_markers.capacity();
    let temporary_packet_length_capacity =
        packet_length_markers
            .iter()
            .try_fold(0_usize, |total, marker| -> Result<usize> {
                total
                    .checked_add(marker.packet_lengths.capacity())
                    .ok_or(ValidationError::ImageTooLarge.into())
            })?;
    let temporary_packet_length_count =
        packet_length_markers
            .iter()
            .try_fold(0_usize, |total, marker| -> Result<usize> {
                total
                    .checked_add(marker.packet_lengths.len())
                    .ok_or(ValidationError::ImageTooLarge.into())
            })?;
    let ppt_header_capacity = ppt_headers.capacity();

    ppt_headers.sort_by_key(|ppt_header| ppt_header.sequence_idx);
    let ppm_header_count = ppm_header_count(main_header, *ppm_packet_idx)?;
    let header_count = ppt_headers
        .len()
        .checked_add(ppm_header_count)
        .ok_or(ValidationError::ImageTooLarge)?;
    let mut headers = Vec::new();
    allocations.try_reserve_temporary(&mut headers, header_count)?;
    headers.extend(
        ppt_headers
            .iter()
            .map(|ppt_header| reader.child(ppt_header.data)),
    );
    packet_length_markers.sort_by_key(|marker| marker.sequence_idx);
    let use_main_header_packet_lengths = !packet_lengths_present
        && !main_header.plm_packet_lengths.is_empty()
        && main_header.size_data.num_tiles() == 1
        && tile_part_header.tile_part_index == 0
        && tile_part_header.num_tile_parts == 1;
    let packet_lengths = if use_main_header_packet_lengths {
        PacketLengthMetadata::new(
            true,
            allocations.try_copy_temporary(&main_header.plm_packet_lengths)?,
        )
    } else {
        let mut packet_lengths = Vec::new();
        allocations.try_reserve_temporary(&mut packet_lengths, temporary_packet_length_count)?;
        for marker in &mut packet_length_markers {
            packet_lengths.append(&mut marker.packet_lengths);
        }
        PacketLengthMetadata::new(packet_lengths_present, packet_lengths)
    };

    let ppm_packet_end = ppm_packet_idx
        .checked_add(ppm_header_count)
        .ok_or(ValidationError::ImageTooLarge)?;
    let ppm_packets = main_header
        .ppm_packets
        .get(*ppm_packet_idx..ppm_packet_end)
        .ok_or(TileError::Invalid)?;
    headers.extend(
        ppm_packets
            .iter()
            .map(|ppm_packet| reader.child(ppm_packet.data)),
    );
    *ppm_packet_idx = ppm_packet_end;

    drop(packet_length_markers);
    allocations.release_temporary_capacity::<PacketLengthMarker>(packet_length_marker_capacity)?;
    allocations.release_temporary_capacity::<u32>(temporary_packet_length_capacity)?;
    drop(ppt_headers);
    allocations.release_temporary_capacity::<PptMarkerData<'_>>(ppt_header_capacity)?;

    let data = reader
        .read_bytes(remaining_bytes)
        .ok_or(TileError::Invalid)?;

    let tile_part = if headers.is_empty() {
        TilePart::Merged(MergedTilePart {
            data: reader.child(data),
            packet_lengths,
        })
    } else {
        TilePart::Separated(SeparatedTilePart {
            headers,
            body: reader.child(data),
            packet_lengths,
        })
    };

    let tile_part_count = tile
        .tile_parts
        .len()
        .checked_add(1)
        .ok_or(ValidationError::ImageTooLarge)?;
    allocations.try_reserve_retained(&mut tile.tile_parts, tile_part_count)?;
    retain_tile_part_metadata(&mut allocations, &tile_part)?;
    tile.tile_parts.push(tile_part);

    if truncated {
        tile.truncated_last_part = true;
        return Ok(TilePartEnd::Truncated);
    }
    Ok(TilePartEnd::Complete)
}

/// Whether a partial codestream holds the tile-part header that starts at
/// `reader`'s SOT marker in full, up to its SOD marker. A header that is
/// present but malformed counts as present, for the parser to reject.
fn tile_part_header_is_present(reader: &BitReader<'_>) -> bool {
    let Some(data) = reader.tail() else {
        return false;
    };
    if data.len() >= 2 && data[..2] != [0xff, markers::SOT] {
        return true;
    }
    // After the SOT marker and its fixed ten-byte segment.
    data.len() >= 12 && crate::j2c::partial::header_is_present(data, 12, markers::SOD)
}

/// Psot=0 extends the final tile part up to, but excludes, EOC (T.800 A.4.2).
/// Start after SOD so marker-like bytes in header segments are never examined.
/// Returns the data length and whether EOC was found; without `strict`, data
/// with no EOC runs to the end of the input.
fn open_ended_packet_length(reader: &BitReader<'_>, strict: bool) -> Result<(usize, bool)> {
    let data = reader.tail().ok_or(TileError::Invalid)?;
    let mut offset = 0;
    while let Some(tail) = data.get(offset..) {
        reader.check_cancelled()?;
        let Some(skip) = tail.iter().position(|&byte| byte == 0xff) else {
            break;
        };
        offset += skip;
        match data.get(offset + 1) {
            Some(&markers::EOC) => return Ok((offset, true)),
            // The two-byte SOP packet sequence number can itself equal FFD9.
            Some(&markers::SOP) => {
                if !strict && data.len() < offset + 6 {
                    // The data ends inside this SOP marker segment.
                    return Ok((data.len(), false));
                }
                if !data[offset + 2..].starts_with(&[0, 4]) {
                    bail!(MarkerError::ParseFailure("SOP"));
                }
                offset += 6;
            }
            Some(&markers::SOT) => bail!(TileError::Invalid),
            _ => offset += 1,
        }
    }
    if strict {
        err!(MarkerError::Expected("EOC"))
    } else {
        Ok((data.len(), false))
    }
}

/// Apply the COD and QCD of the tile-part header `reader` starts in to every
/// component of `tile`. The header loop then applies its COC and QCC, which
/// take precedence over them for their components wherever they appear in
/// the header (T.800 Annex A). Stops at a segment it cannot skip, for the
/// loop to reject.
fn apply_tile_part_defaults(
    mut reader: BitReader<'_>,
    tile: &mut Tile<'_>,
    allocations: &mut TileMetadataTransaction<'_>,
) -> Result<()> {
    // Validate every segment. Only the last default of each kind applies,
    // so repeated markers need not copy tables into every component.
    let mut last_cod = None;
    let mut last_qcd = None;
    loop {
        reader.check_cancelled()?;
        let Some(&[0xff, marker]) = reader.read_bytes(2) else {
            break;
        };
        match marker {
            markers::COD => {
                let cod =
                    codestream::cod_marker(&mut codestream::declared_segment(&mut reader, "COD")?)?;
                allocations
                    .track_temporary_vec(&cod.component_parameters.parameters.precinct_exponents)?;
                if let Some(old) = last_cod.replace(cod) {
                    allocations.release_temporary_capacity::<(u8, u8)>(
                        old.component_parameters
                            .parameters
                            .precinct_exponents
                            .capacity(),
                    )?;
                }
            }
            markers::QCD => {
                let qcd =
                    codestream::qcd_marker(&mut codestream::declared_segment(&mut reader, "QCD")?)?;
                allocations.track_temporary_vec(&qcd.step_sizes)?;
                if let Some(old) = last_qcd.replace(qcd) {
                    allocations.release_temporary_capacity::<codestream::StepSize>(
                        old.step_sizes.capacity(),
                    )?;
                }
            }
            markers::SOD | markers::EOC => break,
            // Reserved marker codes without marker segment parameters.
            0x30..=0x3F => {}
            _ => {
                if skip_marker_segment(&mut reader).is_none() {
                    break;
                }
            }
        }
    }
    if let Some(cod) = last_cod {
        apply_tile_cod(cod, tile, allocations)?;
    }
    if let Some(qcd) = last_qcd {
        apply_tile_qcd(qcd, tile, allocations)?;
    }
    Ok(())
}

fn apply_tile_cod(
    cod: CodingStyleDefault,
    tile: &mut Tile<'_>,
    allocations: &mut TileMetadataTransaction<'_>,
) -> Result<()> {
    tile.mct = cod.mct;
    tile.num_layers = cod.num_layers;
    tile.progression_order = cod.progression_order;

    let component_count = tile.component_infos.len();
    if component_count == 0 {
        return Err(ValidationError::InvalidComponentMetadata.into());
    }
    let flags = cod.component_parameters.flags;
    let mut source = Some(cod.component_parameters.parameters);
    for (component_idx, component) in tile.component_infos.iter_mut().enumerate() {
        let replacement = if component_idx + 1 == component_count {
            source
                .take()
                .ok_or(ValidationError::InvalidComponentMetadata)?
        } else {
            try_clone_coding_parameters(
                source
                    .as_ref()
                    .ok_or(ValidationError::InvalidComponentMetadata)?,
                allocations,
            )?
        };
        allocations
            .replace_coding_parameters(&mut component.coding_style.parameters, replacement)?;
        component.coding_style.flags = flags;
    }
    Ok(())
}

fn apply_tile_qcd(
    qcd: QuantizationInfo,
    tile: &mut Tile<'_>,
    allocations: &mut TileMetadataTransaction<'_>,
) -> Result<()> {
    let component_count = tile.component_infos.len();
    if component_count == 0 {
        return Err(ValidationError::InvalidComponentMetadata.into());
    }
    let mut source = Some(qcd);
    for (component_idx, component) in tile.component_infos.iter_mut().enumerate() {
        let replacement = if component_idx + 1 == component_count {
            source
                .take()
                .ok_or(ValidationError::InvalidComponentMetadata)?
        } else {
            try_clone_quantization_info(
                source
                    .as_ref()
                    .ok_or(ValidationError::InvalidComponentMetadata)?,
                allocations,
            )?
        };
        allocations.replace_quantization(&mut component.quantization_info, replacement)?;
    }
    Ok(())
}

fn retain_tile_part_metadata(
    allocations: &mut TileMetadataTransaction<'_>,
    tile_part: &TilePart<'_>,
) -> Result<()> {
    match tile_part {
        TilePart::Merged(part) => {
            allocations.retain_temporary_vec(&part.packet_lengths.lengths)?;
        }
        TilePart::Separated(part) => {
            allocations.retain_temporary_vec(&part.headers)?;
            allocations.retain_temporary_vec(&part.packet_lengths.lengths)?;
        }
    }
    Ok(())
}

fn ppm_header_count(main_header: &Header<'_>, ppm_packet_idx: usize) -> Result<usize> {
    if main_header.ppm_packets.is_empty() {
        return Ok(0);
    }
    main_header
        .ppm_packets
        .get(ppm_packet_idx..)
        .ok_or(TileError::Invalid)?
        .iter()
        .position(|packet| packet.ends_tile_part)
        .and_then(|offset| offset.checked_add(1))
        .ok_or(TileError::Invalid.into())
}

struct TilePartHeader {
    tile_index: u16,
    tile_part_length: u32,
    tile_part_index: u8,
    num_tile_parts: u8,
}

struct PptMarkerData<'a> {
    data: &'a [u8],
    sequence_idx: u8,
}

fn ppt_marker<'a>(reader: &mut BitReader<'a>) -> Option<PptMarkerData<'a>> {
    let length = reader.read_u16()?.checked_sub(2)?;
    let header_len = length.checked_sub(1)?;
    let sequence_idx = reader.read_byte()?;
    Some(PptMarkerData {
        data: reader.read_bytes(header_len as usize)?,
        sequence_idx,
    })
}

fn sot_marker(reader: &mut BitReader<'_>) -> Option<TilePartHeader> {
    if reader.read_u16()? != 10 {
        return None;
    }

    let tile_index = reader.read_u16()?;
    let tile_part_length = reader.read_u32()?;

    // We infer those ourselves.
    let tile_part_index = reader.read_byte()?;
    let num_tile_parts = reader.read_byte()?;

    Some(TilePartHeader {
        tile_index,
        tile_part_length,
        tile_part_index,
        num_tile_parts,
    })
}

#[cfg(test)]
mod tests;
