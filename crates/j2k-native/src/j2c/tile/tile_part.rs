// SPDX-License-Identifier: MIT OR Apache-2.0

//! Parsing of tile-part marker segments and their packet data readers.

use alloc::vec::Vec;

use super::metadata::{
    try_clone_coding_parameters, try_clone_quantization_info, TileMetadataBudget,
    TileMetadataTransaction,
};
use super::{
    InlineHeaderPackets, PackedHeaderPackets, PltPacketLengths, TilePartEnd, TilePartPackets,
    TileToDecode,
};
use crate::error::{DecodingError, MarkerError, Result, TileError, ValidationError};
use crate::headers::segments::{Ppm, Sot};
use crate::j2c::codestream::{
    self, markers, skip_marker_segment, CodingDefaults, ComponentCoding, ComponentQuantization,
    MainHeader, PacketLengthSegment,
};
use crate::reader::BitCursor;

#[expect(
    clippy::too_many_lines,
    reason = "the ordered JPEG 2000 state machine stays cohesive to preserve marker, packet, pass, and sample order"
)]
pub(super) fn parse_tile_part<'a>(
    reader: &mut BitCursor<'a>,
    main_header: &MainHeader<'a>,
    tiles: &mut [TileToDecode<'a>],
    ppm_packet_idx: &mut usize,
    metadata_budget: &mut TileMetadataBudget,
) -> Result<TilePartEnd> {
    if main_header.truncation_allowed && !tile_part_header_is_present(reader) {
        // The data ends inside this tile part's header: none of it is used,
        // and nothing after it is present.
        return Ok(TilePartEnd::Truncated);
    }
    let mut allocations = metadata_budget.transaction();
    if reader.take_marker()? != markers::SOT {
        return Err(MarkerError::Expected("SOT").into());
    }

    let sot = codestream::read_segment(reader, Sot::parse)?;

    if u32::from(sot.tile) >= main_header.grid.tile_count() {
        return Err(TileError::InvalidIndex.into());
    }

    let data_len = match sot.length {
        0 => None,
        psot => Some((psot as usize).checked_sub(12).ok_or(TileError::Invalid)?),
    };
    let start = reader.byte_position();

    let tile = &mut tiles[usize::from(sot.tile)];
    let num_components =
        u16::try_from(tile.components.len()).map_err(|_| ValidationError::TooManyChannels)?;

    let mut packet_length_markers = Vec::new();
    let mut packet_lengths_present = false;
    let mut ppt_headers = Vec::new();
    let mut coding = TilePartCoding::default();

    loop {
        reader.check_stop_flag()?;
        let Some(marker) = reader.peek_marker() else {
            return if main_header.damage_is_error {
                Err(MarkerError::Invalid.into())
            } else {
                coding.apply(tile, &mut allocations)?;
                Ok(TilePartEnd::Complete)
            };
        };

        if marker == markers::EOC {
            break;
        }
        // Every other marker is taken here, with its segment still to read.
        reader.take_marker()?;
        match marker {
            markers::SOD => break,
            // Only the first tile-part of a tile may have COD, COC, QCD and QCC.
            markers::COD => {
                coding.read_cod(reader, &mut allocations)?;
            }
            markers::QCD => {
                coding.read_qcd(reader, &mut allocations)?;
            }
            markers::COC => {
                coding.read_coc(reader, num_components, &mut allocations)?;
            }
            markers::QCC => {
                coding.read_qcc(reader, num_components, &mut allocations)?;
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
                let rgn = codestream::rgn_marker(reader, num_components)?;
                tile.components
                    .get_mut(usize::from(rgn.component))
                    .ok_or(ValidationError::InvalidComponentMetadata)?
                    .roi_shift = rgn.shift;
            }
            markers::PPT => {
                if !main_header.ppm_headers.is_empty() {
                    return Err(TileError::PpmPptConflict.into());
                }

                let target_len = ppt_headers
                    .len()
                    .checked_add(1)
                    .ok_or(ValidationError::ImageTooLarge)?;
                allocations.try_reserve_temporary(&mut ppt_headers, target_len)?;
                ppt_headers.push(ppt_marker(reader)?);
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
            markers::COM => skip_marker_segment(reader, marker)?,
            // These have no segment (A.1).
            0x30..=0x3F => {}
            _ => return Err(MarkerError::Unsupported.into()),
        }
    }

    coding.apply(tile, &mut allocations)?;
    if tile
        .components
        .iter()
        .any(|component| component.resolution_levels() <= main_header.omitted_resolutions)
    {
        return Err(DecodingError::UnsupportedFeature(
            "tile coding style has fewer levels than the requested reduction",
        )
        .into());
    }

    let mut truncated = false;
    let mut remaining_bytes = if let Some(data_len) = data_len {
        let Some(len) = data_len.checked_sub(reader.byte_position() - start) else {
            return if main_header.damage_is_error {
                Err(TileError::Invalid.into())
            } else {
                Ok(TilePartEnd::Complete)
            };
        };
        len
    } else {
        let (len, found_eoc) = open_ended_packet_length(
            reader,
            main_header.damage_is_error && !main_header.truncation_allowed,
        )?;
        truncated = main_header.truncation_allowed && !found_eoc;
        len
    };
    if main_header.truncation_allowed {
        // A partial codestream holds the tile part's data up to its last
        // byte present; the packets past it are missing.
        let available = reader.remaining_bytes().map_or(0, <[u8]>::len);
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

    ppt_headers.sort_by_key(|ppt_header| ppt_header.index);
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
            .map(|ppt_header| reader.over_other_bytes(ppt_header.data)),
    );
    packet_length_markers.sort_by_key(|marker| marker.index);
    let use_main_header_packet_lengths = !packet_lengths_present
        && !main_header.packet_lengths.is_empty()
        && main_header.grid.tile_count() == 1
        && sot.part == 0
        && sot.part_count == 1;
    let packet_lengths = if use_main_header_packet_lengths {
        PltPacketLengths::new(
            true,
            allocations.try_copy_temporary(&main_header.packet_lengths)?,
        )
    } else {
        let mut packet_lengths = Vec::new();
        allocations.try_reserve_temporary(&mut packet_lengths, temporary_packet_length_count)?;
        for marker in &mut packet_length_markers {
            packet_lengths.append(&mut marker.packet_lengths);
        }
        PltPacketLengths::new(packet_lengths_present, packet_lengths)
    };

    let ppm_packet_end = ppm_packet_idx
        .checked_add(ppm_header_count)
        .ok_or(ValidationError::ImageTooLarge)?;
    let ppm_packets = main_header
        .ppm_headers
        .get(*ppm_packet_idx..ppm_packet_end)
        .ok_or(TileError::Invalid)?;
    headers.extend(
        ppm_packets
            .iter()
            .map(|ppm_packet| reader.over_other_bytes(ppm_packet.bytes)),
    );
    *ppm_packet_idx = ppm_packet_end;

    drop(packet_length_markers);
    allocations.release_temporary_capacity::<PacketLengthSegment>(packet_length_marker_capacity)?;
    allocations.release_temporary_capacity::<u32>(temporary_packet_length_capacity)?;
    drop(ppt_headers);
    allocations.release_temporary_capacity::<Ppm<'_>>(ppt_header_capacity)?;

    let data = reader
        .take_bytes(remaining_bytes)
        .ok_or(TileError::Invalid)?;

    let tile_part = if headers.is_empty() {
        TilePartPackets::InlineHeaders(InlineHeaderPackets {
            packets: reader.over_other_bytes(data),
            plt_lengths: packet_lengths,
        })
    } else {
        TilePartPackets::PackedHeaders(PackedHeaderPackets {
            headers,
            bodies: reader.over_other_bytes(data),
            plt_lengths: packet_lengths,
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
        tile.last_part_truncated = true;
        return Ok(TilePartEnd::Truncated);
    }
    Ok(TilePartEnd::Complete)
}

/// Whether a partial codestream holds the tile-part header that starts at
/// `reader`'s SOT marker in full, up to its SOD marker. A header that is
/// present but malformed counts as present, for the parser to reject.
fn tile_part_header_is_present(reader: &BitCursor<'_>) -> bool {
    let Some(data) = reader.remaining_bytes() else {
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
fn open_ended_packet_length(reader: &BitCursor<'_>, strict: bool) -> Result<(usize, bool)> {
    let data = reader.remaining_bytes().ok_or(TileError::Invalid)?;
    let mut offset = 0;
    while let Some(tail) = data.get(offset..) {
        reader.check_stop_flag()?;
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
                    return Err(MarkerError::ParseFailure("SOP").into());
                }
                offset += 6;
            }
            Some(&markers::SOT) => return Err(TileError::Invalid.into()),
            _ => offset += 1,
        }
    }
    if strict {
        Err(MarkerError::Expected("EOC").into())
    } else {
        Ok((data.len(), false))
    }
}

/// The COD, QCD, COC and QCC segments of one tile-part header, read in the
/// header's one walk and applied when it ends: COD and QCD to every
/// component, then COC and QCC, which take precedence for their components
/// wherever they appear in the header (T.800 Annex A). Of several COCs or
/// QCCs for one component the last is used, so one slot per component holds
/// them. Each segment is read inside its declared length: its fields must
/// fit in it, and bytes after them are skipped. The main header reads COD,
/// COC, QCD and QCC by their fields, whatever their lengths say, as earlier
/// releases did.
#[derive(Default)]
struct TilePartCoding {
    cod: Option<CodingDefaults>,
    qcd: Option<ComponentQuantization>,
    /// Empty until the header holds a COC, then one slot per component.
    cocs: Vec<Option<ComponentCoding>>,
    /// Empty until the header holds a QCC, then one slot per component.
    qccs: Vec<Option<ComponentQuantization>>,
}

impl TilePartCoding {
    fn read_cod(
        &mut self,
        reader: &mut BitCursor<'_>,
        allocations: &mut TileMetadataTransaction<'_>,
    ) -> Result<()> {
        let cod = codestream::cod_marker(&mut codestream::declared_segment(reader, "COD")?)?;
        allocations.track_temporary_vec(&cod.component_coding.parameters.precinct_exponents)?;
        if let Some(replaced) = self.cod.replace(cod) {
            release_coding_style(&replaced.component_coding, allocations)?;
        }
        Ok(())
    }

    fn read_qcd(
        &mut self,
        reader: &mut BitCursor<'_>,
        allocations: &mut TileMetadataTransaction<'_>,
    ) -> Result<()> {
        let qcd = codestream::qcd_marker(&mut codestream::declared_segment(reader, "QCD")?)?;
        allocations.track_temporary_vec(&qcd.step_sizes)?;
        if let Some(replaced) = self.qcd.replace(qcd) {
            release_quantization(&replaced, allocations)?;
        }
        Ok(())
    }

    fn read_coc(
        &mut self,
        reader: &mut BitCursor<'_>,
        num_components: u16,
        allocations: &mut TileMetadataTransaction<'_>,
    ) -> Result<()> {
        let (component_index, mut coc) = codestream::coc_marker(
            &mut codestream::declared_segment(reader, "COC")?,
            num_components,
        )?;
        allocations.track_temporary_vec(&coc.parameters.precinct_exponents)?;
        let slot = component_slot(&mut self.cocs, num_components, component_index, allocations)?;
        if let Some(replaced) = slot.take() {
            // Every COC's Scoc flags apply, as when each was applied in turn.
            coc.style.0 |= replaced.style.0;
            release_coding_style(&replaced, allocations)?;
        }
        *slot = Some(coc);
        Ok(())
    }

    fn read_qcc(
        &mut self,
        reader: &mut BitCursor<'_>,
        num_components: u16,
        allocations: &mut TileMetadataTransaction<'_>,
    ) -> Result<()> {
        let (component_index, qcc) = codestream::qcc_marker(
            &mut codestream::declared_segment(reader, "QCC")?,
            num_components,
        )?;
        allocations.track_temporary_vec(&qcc.step_sizes)?;
        let slot = component_slot(&mut self.qccs, num_components, component_index, allocations)?;
        if let Some(replaced) = slot.replace(qcc) {
            release_quantization(&replaced, allocations)?;
        }
        Ok(())
    }

    fn apply(
        self,
        tile: &mut TileToDecode<'_>,
        allocations: &mut TileMetadataTransaction<'_>,
    ) -> Result<()> {
        let Self {
            cod,
            qcd,
            cocs,
            qccs,
        } = self;
        if let Some(cod) = cod {
            apply_tile_cod(cod, tile, allocations)?;
        }
        if let Some(qcd) = qcd {
            apply_tile_qcd(qcd, tile, allocations)?;
        }
        let coc_capacity = cocs.capacity();
        for (component_index, coc) in cocs.into_iter().enumerate() {
            let Some(coc) = coc else {
                continue;
            };
            let component = tile
                .components
                .get_mut(component_index)
                .ok_or(ValidationError::InvalidComponentMetadata)?;
            allocations
                .replace_coding_parameters(&mut component.coding.parameters, coc.parameters)?;
            component.coding.style.0 |= coc.style.0;
        }
        allocations.release_temporary_capacity::<Option<ComponentCoding>>(coc_capacity)?;
        let qcc_capacity = qccs.capacity();
        for (component_index, qcc) in qccs.into_iter().enumerate() {
            let Some(qcc) = qcc else {
                continue;
            };
            let component = tile
                .components
                .get_mut(component_index)
                .ok_or(ValidationError::InvalidComponentMetadata)?;
            allocations.replace_quantization(&mut component.quantization, qcc)?;
        }
        allocations.release_temporary_capacity::<Option<ComponentQuantization>>(qcc_capacity)?;
        Ok(())
    }
}

/// The slot of component `index` in `slots`, which hold one per component
/// once the first is needed.
fn component_slot<'s, T>(
    slots: &'s mut Vec<Option<T>>,
    num_components: u16,
    index: u16,
    allocations: &mut TileMetadataTransaction<'_>,
) -> Result<&'s mut Option<T>> {
    if index >= num_components {
        return Err(ValidationError::InvalidComponentMetadata.into());
    }
    if slots.is_empty() {
        let len = usize::from(num_components);
        allocations.try_reserve_temporary(slots, len)?;
        slots.resize_with(len, || None);
    }
    slots
        .get_mut(usize::from(index))
        .ok_or_else(|| ValidationError::InvalidComponentMetadata.into())
}

/// Release the precinct sizes of a coding style that another replaced.
fn release_coding_style(
    style: &ComponentCoding,
    allocations: &mut TileMetadataTransaction<'_>,
) -> Result<()> {
    allocations
        .release_temporary_capacity::<(u8, u8)>(style.parameters.precinct_exponents.capacity())
}

/// Release the step sizes of a quantization that another replaced.
fn release_quantization(
    quantization: &ComponentQuantization,
    allocations: &mut TileMetadataTransaction<'_>,
) -> Result<()> {
    allocations.release_temporary_capacity::<crate::j2c::codestream::StepSize>(
        quantization.step_sizes.capacity(),
    )
}

fn apply_tile_cod(
    cod: CodingDefaults,
    tile: &mut TileToDecode<'_>,
    allocations: &mut TileMetadataTransaction<'_>,
) -> Result<()> {
    tile.multiple_component_transformation = cod.multiple_component_transformation;
    tile.layer_count = cod.layer_count;
    tile.progression_order = cod.progression_order;

    let component_count = tile.components.len();
    if component_count == 0 {
        return Err(ValidationError::InvalidComponentMetadata.into());
    }
    let flags = cod.component_coding.style;
    let mut source = Some(cod.component_coding.parameters);
    for (component_idx, component) in tile.components.iter_mut().enumerate() {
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
        allocations.replace_coding_parameters(&mut component.coding.parameters, replacement)?;
        component.coding.style = flags;
    }
    Ok(())
}

fn apply_tile_qcd(
    qcd: ComponentQuantization,
    tile: &mut TileToDecode<'_>,
    allocations: &mut TileMetadataTransaction<'_>,
) -> Result<()> {
    let component_count = tile.components.len();
    if component_count == 0 {
        return Err(ValidationError::InvalidComponentMetadata.into());
    }
    let mut source = Some(qcd);
    for (component_idx, component) in tile.components.iter_mut().enumerate() {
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
        allocations.replace_quantization(&mut component.quantization, replacement)?;
    }
    Ok(())
}

fn retain_tile_part_metadata(
    allocations: &mut TileMetadataTransaction<'_>,
    tile_part: &TilePartPackets<'_>,
) -> Result<()> {
    match tile_part {
        TilePartPackets::InlineHeaders(part) => {
            allocations.retain_temporary_vec(&part.plt_lengths.lengths)?;
        }
        TilePartPackets::PackedHeaders(part) => {
            allocations.retain_temporary_vec(&part.headers)?;
            allocations.retain_temporary_vec(&part.plt_lengths.lengths)?;
        }
    }
    Ok(())
}

fn ppm_header_count(main_header: &MainHeader<'_>, ppm_packet_idx: usize) -> Result<usize> {
    if main_header.ppm_headers.is_empty() {
        return Ok(0);
    }
    main_header
        .ppm_headers
        .get(ppm_packet_idx..)
        .ok_or(TileError::Invalid)?
        .iter()
        .position(|packet| packet.ends_tile_part)
        .and_then(|offset| offset.checked_add(1))
        .ok_or(TileError::Invalid.into())
}

/// Read PPT (A.7.5), which has the fields of PPM.
fn ppt_marker<'a>(reader: &mut BitCursor<'a>) -> Result<Ppm<'a>> {
    codestream::read_segment(reader, Ppm::parse)
        .map_err(|_| MarkerError::ParseFailure("PPT").into())
}

#[cfg(test)]
mod tests;
