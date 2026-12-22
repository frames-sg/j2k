// SPDX-License-Identifier: MIT OR Apache-2.0

//! Allocation-free DQT/DHT definition parsing and TIFF table normalization.

use super::{
    is_sof_marker, iter_segments, parse_sof_info_allowing_zero_dimensions,
    planned_dimension_repair, validate_tile_scan, DuplicateTablePolicy, JpegSofInfo,
    JpegTilePrepareOptions, TilePlan,
};
use crate::error::{JpegError, MarkerKind};
use crate::info::SofKind;
use crate::parse::markers::{check_header_marker, MarkerPlace};
use crate::parse::scan::{parse_scan_header, ParsedScan};
use crate::parse::tables::{for_each_table_definition, TableDefinition, TableKey};
use alloc::vec::Vec;

const JPEG_TABLE_SLOTS: usize = 4;
const JPEG_HUFFMAN_CLASSES: usize = 2;
const MAX_DISTINCT_TABLES: usize = JPEG_TABLE_SLOTS + JPEG_TABLE_SLOTS * JPEG_HUFFMAN_CLASSES;

#[derive(Clone, Copy, Debug)]
pub(super) enum NormalizedSegment<'a> {
    Borrowed(&'a [u8]),
    FilteredTable {
        marker: u8,
        definitions: [&'a [u8]; MAX_DISTINCT_TABLES],
        definition_count: usize,
        payload_len: usize,
    },
}

impl NormalizedSegment<'_> {
    pub(super) fn byte_len(self) -> usize {
        match self {
            Self::Borrowed(bytes) => bytes.len(),
            Self::FilteredTable { payload_len, .. } => payload_len + 4,
        }
    }

    pub(super) fn append_to(self, output: &mut Vec<u8>) -> Result<(), JpegError> {
        match self {
            Self::Borrowed(bytes) => output.extend_from_slice(bytes),
            Self::FilteredTable {
                marker,
                definitions,
                definition_count,
                payload_len,
            } => {
                let segment_len =
                    u16::try_from(payload_len + 2).map_err(|_| JpegError::InternalInvariant {
                        reason: "normalized JPEG table segment exceeded the marker length ABI",
                    })?;
                output.extend_from_slice(&[0xff, marker]);
                output.extend_from_slice(&segment_len.to_be_bytes());
                for definition in definitions.iter().take(definition_count) {
                    output.extend_from_slice(definition);
                }
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct NormalizationState<'a> {
    quant: [Option<&'a [u8]>; JPEG_TABLE_SLOTS],
    huffman_dc: [Option<&'a [u8]>; JPEG_TABLE_SLOTS],
    huffman_ac: [Option<&'a [u8]>; JPEG_TABLE_SLOTS],
}

impl<'a> NormalizationState<'a> {
    fn table_slot_mut(&mut self, key: TableKey) -> &mut Option<&'a [u8]> {
        match key {
            TableKey::Quant(id) => &mut self.quant[usize::from(id)],
            TableKey::HuffmanDc(id) => &mut self.huffman_dc[usize::from(id)],
            TableKey::HuffmanAc(id) => &mut self.huffman_ac[usize::from(id)],
        }
    }
}

pub(super) fn for_each_normalized_segment<'a>(
    input: &'a [u8],
    policy: DuplicateTablePolicy,
    mut visit: impl FnMut(NormalizedSegment<'a>) -> Result<(), JpegError>,
) -> Result<(), JpegError> {
    let mut state = NormalizationState::default();
    let mut saw_soi = false;
    let mut parsed_through = 0usize;
    for segment in iter_segments(input) {
        let segment = match segment {
            Ok(segment) => segment,
            // TIFF already supplies an exact byte boundary for JPEGTables.
            // Accept a missing terminal EOI only after a valid SOI and wholly
            // parsed marker segments; partial marker bytes remain errors.
            Err(JpegError::Truncated {
                offset,
                expected: 2,
            }) if saw_soi && offset == input.len() && parsed_through == input.len() => break,
            Err(error) => return Err(error),
        };
        saw_soi |= segment.marker == 0xd8;
        parsed_through = segment
            .payload_offset
            .checked_add(segment.payload.len())
            .ok_or(JpegError::InternalInvariant {
                reason: "parsed JPEGTables segment boundary overflowed",
            })?;
        if matches!(segment.marker, 0xd8 | 0xd9) {
            continue;
        }
        let total_end = segment
            .payload_offset
            .checked_add(segment.payload.len())
            .ok_or(JpegError::InternalInvariant {
                reason: "parsed JPEG segment range overflowed",
            })?;
        let segment_bytes =
            input
                .get(segment.marker_offset..total_end)
                .ok_or(JpegError::InternalInvariant {
                    reason: "parsed JPEG segment range escaped its input",
                })?;
        match segment.marker {
            0xdb | 0xc4 => normalize_table_segment(
                &mut state,
                segment.marker,
                segment.payload,
                segment.payload_offset,
                segment_bytes,
                policy,
                &mut visit,
            )?,
            // TIFF JPEGTables supplies shared coding tables, not per-tile
            // restart or arithmetic-conditioning state. Importing DRI or DAC
            // here would silently change the tile's entropy interpretation.
            0xcc | 0xdd => {}
            _ => visit(NormalizedSegment::Borrowed(segment_bytes))?,
        }
    }
    Ok(())
}

fn normalize_table_segment<'a>(
    state: &mut NormalizationState<'a>,
    marker: u8,
    payload: &'a [u8],
    payload_offset: usize,
    segment_bytes: &'a [u8],
    policy: DuplicateTablePolicy,
    visit: &mut impl FnMut(NormalizedSegment<'a>) -> Result<(), JpegError>,
) -> Result<(), JpegError> {
    let mut definitions = [&[][..]; MAX_DISTINCT_TABLES];
    let mut definition_count = 0usize;
    let mut payload_len = 0usize;
    let mut filtered_duplicate = false;

    for_each_table_definition(marker, payload, payload_offset, |definition| {
        let slot = state.table_slot_mut(definition.key);
        if let Some(existing) = *slot {
            if existing != definition.bytes {
                return Err(conflicting_duplicate_error(definition));
            }
            if policy == DuplicateTablePolicy::AllowIdentical {
                filtered_duplicate = true;
                return Ok(());
            }
        } else {
            *slot = Some(definition.bytes);
        }

        if policy == DuplicateTablePolicy::AllowIdentical {
            let Some(output_slot) = definitions.get_mut(definition_count) else {
                return Err(JpegError::InternalInvariant {
                    reason: "normalized JPEG marker exceeded distinct DQT/DHT table capacity",
                });
            };
            *output_slot = definition.bytes;
            definition_count += 1;
            payload_len += definition.bytes.len();
        }
        Ok(())
    })?;

    if policy == DuplicateTablePolicy::RejectConflicting || !filtered_duplicate {
        return visit(NormalizedSegment::Borrowed(segment_bytes));
    }
    if definition_count == 0 {
        return Ok(());
    }
    visit(NormalizedSegment::FilteredTable {
        marker,
        definitions,
        definition_count,
        payload_len,
    })
}

#[derive(Default)]
struct CodingTablePresence {
    quant: [bool; JPEG_TABLE_SLOTS],
    huffman_dc: [bool; JPEG_TABLE_SLOTS],
    huffman_ac: [bool; JPEG_TABLE_SLOTS],
}

impl CodingTablePresence {
    fn observe(&mut self, definition: TableDefinition<'_>) {
        let slot = usize::from(definition.key.id());
        match definition.key {
            TableKey::Quant(_) => self.quant[slot] = true,
            TableKey::HuffmanDc(_) => self.huffman_dc[slot] = true,
            TableKey::HuffmanAc(_) => self.huffman_ac[slot] = true,
        }
    }

    fn satisfies_scan(&self, sof: &JpegSofInfo, scan: &ParsedScan) -> bool {
        scan.components.iter().all(|component| {
            let Some(component_index) = sof.component_ids.iter().position(|&id| id == component.id)
            else {
                // External coding tables cannot repair an unknown component;
                // leave that structural error to normal tile validation.
                return true;
            };
            let quant_present = sof.sof_kind == SofKind::Lossless
                || sof
                    .quant_table_ids
                    .get(component_index)
                    .and_then(|&id| self.quant.get(usize::from(id)))
                    .copied()
                    .unwrap_or(false);
            let dc_present = self
                .huffman_dc
                .get(usize::from(component.dc_table))
                .copied()
                .unwrap_or(false);
            let ac_present = self
                .huffman_ac
                .get(usize::from(component.ac_table))
                .copied()
                .unwrap_or(false);
            match sof.sof_kind {
                SofKind::Lossless => dc_present,
                SofKind::Progressive8 | SofKind::Progressive12 if scan.ss == 0 => {
                    quant_present && dc_present
                }
                SofKind::Progressive8 | SofKind::Progressive12 => quant_present && ac_present,
                SofKind::Baseline8 | SofKind::Extended8 | SofKind::Extended12 => {
                    quant_present && dc_present && ac_present
                }
            }
        })
    }
}

/// Check the frame, coding tables and first scan in one header walk.
/// An abbreviated tile needs its shared tables before it can be validated.
pub(super) fn plan_tile(input: &[u8], opts: JpegTilePrepareOptions) -> Result<TilePlan, JpegError> {
    let mut tables = CodingTablePresence::default();
    let mut sof = None;
    let mut repair = Ok(None);
    let mut header = None;
    for segment in iter_segments(input) {
        let segment = segment?;
        if !matches!(segment.marker, 0xd8 | 0xda) && matches!(repair, Ok(None)) {
            repair = check_header_marker(
                segment.marker,
                segment.marker_offset,
                MarkerPlace::BeforeFirstScan,
            )
            .map(|()| None);
        }
        match segment.marker {
            0xdb | 0xc4 => for_each_table_definition(
                segment.marker,
                segment.payload,
                segment.payload_offset,
                |definition| {
                    tables.observe(definition);
                    Ok(())
                },
            )?,
            marker if is_sof_marker(marker) => {
                let frame = parse_sof_info_allowing_zero_dimensions(
                    marker,
                    segment.payload,
                    segment.payload_offset,
                )?;
                // Missing tables take precedence over a dimension error. The
                // assembled header may also have different marker offsets.
                if matches!(repair, Ok(None)) {
                    repair = planned_dimension_repair(segment, &frame, opts);
                }
                sof = Some(frame);
            }
            0xda => {
                let Some(sof) = sof.as_ref() else {
                    break;
                };
                let scan = parse_scan_header(segment.payload, segment.payload_offset)?;
                if !tables.satisfies_scan(sof, &scan) {
                    return Ok(TilePlan::NeedsTables);
                }
                header = Some(segment);
                break;
            }
            _ => {}
        }
    }
    if let Some(repair) = repair? {
        return Ok(TilePlan::Repair(repair));
    }
    if sof.is_none() {
        return Err(JpegError::MissingMarker {
            marker: MarkerKind::Sof,
        });
    }
    let header = header.ok_or(JpegError::MissingMarker {
        marker: MarkerKind::Sos,
    })?;
    validate_tile_scan(input, header, opts)?;
    Ok(TilePlan::Ready)
}

fn conflicting_duplicate_error(definition: TableDefinition<'_>) -> JpegError {
    JpegError::ConflictingDuplicateTable {
        offset: definition.offset,
        table: definition.key.table_kind(),
        id: definition.key.id(),
    }
}

#[cfg(test)]
mod tests;
