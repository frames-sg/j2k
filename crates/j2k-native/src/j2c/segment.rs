//! Reads the packets of a tile (T.800 Annex B), to find the data of each code-block.

use alloc::vec::Vec;
use core::mem::size_of;
use core::num::NonZeroU8;

use super::build::{
    CodeBlockRecord, ParseScratch, PrecinctRecord, PrecinctSelection, PrecinctUse,
    SegmentShareRecord,
};
use super::codestream::markers::{EPH, SOP};
use super::codestream::{ComponentParameters, MainHeader};
use super::decode::{DecodeAllocationBudget, TileRecords};
use super::progression::{Packet, PacketPlan, Packets};
use super::tag_tree::{TagTree, TagTreeNode};
use super::tile::{TilePartCursor, TileToDecode};
use crate::error::{DecodeError, DecodingError, Result, ValidationError};
use crate::j2c::work::StructureWork;
use crate::reader::BitCursor;
use crate::tiles::header::{self, CodeBlockPlace, HeaderBits, HeaderError};
use crate::{try_reserve_decode_elements, DEFAULT_MAX_DECODE_BYTES};

mod classic;
#[cfg(feature = "std")]
pub(crate) mod directory;
mod ht;

#[derive(Default)]
pub(crate) struct PacketParseStats {
    #[cfg(test)]
    pub(crate) parsed_headers: usize,
    #[cfg(test)]
    pub(crate) skipped_packets: usize,
}

#[derive(Default)]
struct PacketWalk<'d> {
    stats: PacketParseStats,
    #[cfg(feature = "std")]
    recording: Option<&'d mut Vec<u64>>,
    #[cfg(feature = "std")]
    indexed: Option<&'d directory::PacketDirectory>,
    next_packet: usize,
    /// Component and resolution of the packet being read, until it has been
    /// read in full: where a walk over a partial codestream stopped.
    in_flight: Option<(u16, u8)>,
    /// For a completeness scan of a partial codestream: each component's
    /// count of leading resolution levels whose packets were all read. The
    /// walk lowers it for every packet it did not read, and no decode guard
    /// applies.
    completeness: Option<&'d mut Vec<u8>>,
    marker: core::marker::PhantomData<&'d ()>,
}

pub(crate) const MAX_BITPLANE_COUNT: u8 = 63;
type PacketResult<T = ()> = core::result::Result<T, &'static str>;

/// Where packet-header parsing puts a code-block contribution's segments.
pub(super) enum SegmentSink<'s, 'a> {
    /// Record each segment, for a code-block the decode reads.
    Record {
        segments: &'s mut Vec<SegmentShareRecord<'a>>,
        structural_workspace_bytes: usize,
        packet_workspace_error: &'s mut Option<DecodeError>,
    },
    /// Add up the segment lengths, for a code-block whose body is skipped.
    Skip(&'s mut usize),
}

impl<'a> SegmentSink<'_, 'a> {
    fn push(&mut self, segment: SegmentShareRecord<'a>) -> Option<()> {
        match self {
            Self::Record {
                segments,
                structural_workspace_bytes,
                packet_workspace_error,
            } => push_segment_or_record_error(
                segments,
                *structural_workspace_bytes,
                packet_workspace_error,
                segment,
            ),
            Self::Skip(bytes) => {
                **bytes = bytes.checked_add(usize::try_from(segment.byte_count).ok()?)?;
                Some(())
            }
        }
    }
}

/// The body bytes of one packet that belong to code-blocks the decode does
/// not read, in body order, so the body can be skipped without recording
/// their segments.
pub(super) struct PacketSkips {
    /// (code-block index, body bytes) for each contribution to skip.
    entries: Vec<(usize, usize)>,
    /// The entries' bytes added up, saturating: more than any body holds.
    bytes: usize,
    #[cfg(feature = "std")]
    discard_contributions: bool,
}

impl PacketSkips {
    /// Room for every code-block of one packet: a packet holds one precinct
    /// of each of a resolution's (at most three) sub-bands, built or borrowing
    /// scratch. Code-blocks are
    /// only skipped this way when an ROI plan leaves some out.
    fn new(records: &TileRecords<'_>, live_bytes: usize) -> Result<Self> {
        let capacity = if records.region_plan.is_some() || records.parse_scratch.is_some() {
            records
                .precincts
                .iter()
                .map(|precinct| precinct.code_blocks.len())
                .chain(records.parse_scratch.map(|scratch| scratch.code_blocks()))
                .max()
                .unwrap_or(0)
                .checked_mul(3)
                .ok_or(ValidationError::ImageTooLarge)?
        } else {
            0
        };
        let mut entries = Vec::new();
        DecodeAllocationBudget::from_live_bytes(live_bytes)?.reserve_new(&mut entries, capacity)?;
        Ok(Self {
            entries,
            bytes: 0,
            #[cfg(feature = "std")]
            discard_contributions: false,
        })
    }

    fn owned_bytes(&self) -> usize {
        self.entries.capacity() * size_of::<(usize, usize)>()
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }

    pub(super) fn push(&mut self, code_block: usize, bytes: usize) -> PacketResult {
        if bytes == 0 {
            return Ok(());
        }
        if self.entries.len() == self.entries.capacity() {
            return Err("packet has more skipped contributions than code-blocks");
        }
        self.entries.push((code_block, bytes));
        self.bytes = self.bytes.saturating_add(bytes);
        Ok(())
    }
}

pub(crate) fn parse<'a>(
    tile: &TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    records: &mut TileRecords<'a>,
) -> Result<()> {
    parse_selected(tile, main_header, records, None).map(|_| ())
}

/// For each component of `tile`, how many of its resolution levels, counted
/// from the lowest, have every packet present in a partial codestream. Reads
/// packet headers only; no coefficients are allocated.
pub(crate) fn complete_resolution_levels(
    tile: &TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    live_bytes: usize,
    work: &StructureWork,
) -> Result<Vec<u8>> {
    let mut levels = Vec::new();
    try_reserve_decode_elements(&mut levels, tile.components.len())?;
    levels.extend(
        tile.components
            .iter()
            .map(ComponentParameters::resolution_levels),
    );
    if !tile.end_marker_missing {
        return Ok(levels);
    }
    let live_bytes = live_bytes
        .checked_add(levels.capacity())
        .ok_or(ValidationError::ImageTooLarge)?;
    let mut records = TileRecords::counted_in(work);
    super::build::build(
        tile,
        &mut records,
        live_bytes,
        false,
        super::build::BuildWorkspace::MetadataOnly,
        None,
    )?;
    parse_with_walk(
        tile,
        main_header,
        &mut records,
        None,
        &mut PacketWalk {
            completeness: Some(&mut levels),
            ..PacketWalk::default()
        },
    )?;
    Ok(levels)
}

/// Parse a tile's packets. With a region decode's `selection`, packets of
/// unused precincts are skipped or parsed only to reach later packets, and
/// parsing stops once every required packet has been read.
pub(crate) fn parse_selected<'a>(
    tile: &TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    records: &mut TileRecords<'a>,
    selection: Option<&PrecinctSelection>,
) -> Result<PacketParseStats> {
    let mut walk = PacketWalk {
        #[cfg(feature = "std")]
        indexed: tile.packet_index.as_deref(),
        ..PacketWalk::default()
    };
    parse_with_walk(tile, main_header, records, selection, &mut walk)?;
    Ok(walk.stats)
}

fn parse_with_walk<'a>(
    tile: &TileToDecode<'a>,
    main_header: &MainHeader<'_>,
    records: &mut TileRecords<'a>,
    selection: Option<&PrecinctSelection>,
    walk: &mut PacketWalk<'_>,
) -> Result<()> {
    if selection.is_some_and(|selection| selection.required_packets() == 0) {
        return Ok(());
    }
    let retained_live_bytes = DecodeAllocationBudget::for_storage(records)?.live_bytes();
    let mut order = PacketPlan::new(tile, retained_live_bytes, &records.structure_work)?;
    let order_bytes = order.owned_bytes();
    let mut packets = order.packets()?;
    let mut skips = PacketSkips::new(
        records,
        retained_live_bytes
            .checked_add(order_bytes)
            .ok_or(ValidationError::ImageTooLarge)?,
    )?;
    #[cfg(feature = "std")]
    {
        skips.discard_contributions = walk.recording.is_some();
    }
    let parse_bytes = order_bytes
        .checked_add(skips.owned_bytes())
        .ok_or(ValidationError::ImageTooLarge)?;
    records.structural_workspace_bytes = records
        .structural_workspace_bytes
        .checked_add(parse_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    let result = parse_selected_inner(
        tile,
        &mut packets,
        &mut skips,
        main_header,
        records,
        selection,
        walk,
    )
    .and_then(|remaining_required| {
        if tile.end_marker_missing {
            finish_partial_walk(
                tile,
                main_header,
                &mut packets,
                selection.is_some(),
                remaining_required,
                walk,
            )
        } else {
            Ok(())
        }
    });
    #[cfg(feature = "std")]
    let result = result.and_then(|()| {
        if walk.recording.is_some() && packets.next().is_some() {
            return Err(DecodingError::PacketParseFailure(
                "packet directory has incomplete progression coverage",
            )
            .into());
        }
        Ok(())
    });
    records.structural_workspace_bytes = records
        .structural_workspace_bytes
        .checked_sub(parse_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    result
}

fn parse_selected_inner<'a>(
    tile: &TileToDecode<'a>,
    packets: &mut Packets<'_>,
    skips: &mut PacketSkips,
    main_header: &MainHeader<'_>,
    records: &mut TileRecords<'a>,
    selection: Option<&PrecinctSelection>,
    walk: &mut PacketWalk<'_>,
) -> Result<usize> {
    let mut relevance = selection.map(|selection| PacketRelevance::new(selection, records));
    let result = parse_tile_parts(
        tile,
        packets,
        skips,
        main_header,
        records,
        relevance.as_mut(),
        walk,
    );
    let remaining_required = relevance
        .as_ref()
        .map_or(0, |relevance| relevance.remaining_packets);
    if let Some(mut scratch) = relevance.and_then(|relevance| relevance.scratch) {
        scratch.give_all_back(&mut records.precincts);
    }
    result.map(|()| remaining_required)
}

/// End a walk over a tile of a partial codestream. The packet it stopped in
/// and every packet the progression had yet to reach are missing. A
/// completeness scan records them; a decode fails if it needs one: one of
/// the resolutions it keeps or, for a region, a packet its plan requires.
fn finish_partial_walk(
    tile: &TileToDecode<'_>,
    main_header: &MainHeader<'_>,
    packets: &mut Packets<'_>,
    selection: bool,
    remaining_required: usize,
    walk: &mut PacketWalk<'_>,
) -> Result<()> {
    if let Some(levels) = walk.completeness.as_deref_mut() {
        let mut lower = |component: u16, resolution: u8| {
            if let Some(level) = levels.get_mut(usize::from(component)) {
                *level = (*level).min(resolution);
            }
        };
        if let Some((component, resolution)) = walk.in_flight {
            lower(component, resolution);
        }
        for (index, packet) in packets.by_ref().enumerate() {
            if index.is_multiple_of(4096) {
                tile.check_cancelled()?;
            }
            lower(packet.component, packet.resolution);
        }
        return Ok(());
    }
    if selection {
        if remaining_required > 0 {
            return Err(DecodingError::IncompleteCodestream.into());
        }
        return Ok(());
    }
    let needed = |component: u16, resolution: u8| {
        tile.components
            .get(usize::from(component))
            .is_none_or(|info| {
                resolution
                    < info
                        .resolution_levels()
                        .saturating_sub(main_header.omitted_resolutions)
            })
    };
    if walk
        .in_flight
        .is_some_and(|(component, resolution)| needed(component, resolution))
    {
        return Err(DecodingError::IncompleteCodestream.into());
    }
    for (index, packet) in packets.by_ref().enumerate() {
        if index.is_multiple_of(4096) {
            tile.check_cancelled()?;
        }
        if needed(packet.component, packet.resolution) {
            return Err(DecodingError::IncompleteCodestream.into());
        }
    }
    Ok(())
}

fn parse_tile_parts<'a>(
    tile: &TileToDecode<'a>,
    packets: &mut Packets<'_>,
    skips: &mut PacketSkips,
    main_header: &MainHeader<'_>,
    records: &mut TileRecords<'a>,
    mut relevance: Option<&mut PacketRelevance<'_>>,
    walk: &mut PacketWalk<'_>,
) -> Result<()> {
    #[cfg(feature = "std")]
    let strict = main_header.damage_is_error || walk.recording.is_some();
    #[cfg(not(feature = "std"))]
    let strict = main_header.damage_is_error;
    let last_part = tile.tile_parts.len().checked_sub(1);
    for (part_index, tile_part) in tile.tile_parts.iter().enumerate() {
        if relevance
            .as_ref()
            .is_some_and(|relevance| relevance.remaining_packets == 0)
        {
            // Every packet the ROI plan needs has been read; the rest of the
            // tile can only hold code-blocks the region does not use.
            break;
        }
        let parsed = tile_part
            .cursor()
            .ok_or("tile-part cursor is inconsistent")
            .and_then(|cursor| {
                parse_inner(
                    cursor,
                    packets,
                    &tile.components,
                    tile.layer_count,
                    records,
                    skips,
                    relevance.as_deref_mut(),
                    walk,
                    strict,
                )
            });
        if let Some(mut cursor) = tile_part.cursor() {
            cursor.header().check_stop_flag()?;
        }
        if let Some(error) = records.packet_workspace_error.take() {
            return Err(error);
        }
        if let Err(context) = parsed {
            if tile.last_part_truncated && Some(part_index) == last_part {
                // A partial codestream ends inside this tile part: the packet
                // that failed and every one after it are missing.
                log_message!(warn: "partial codestream ends inside a packet: {context}");
                break;
            }
            if strict {
                return Err(DecodingError::PacketParseFailure(context).into());
            }
        }
    }

    Ok(())
}

/// Packets a region decode still needs, read from its precinct selection.
///
/// A packet carries one precinct of one component and resolution for one
/// layer. It matters only if one of that precinct's code-blocks is required by
/// the ROI plan, independent of the layer, so an unneeded precinct's packets
/// can be skipped without ever updating its tag trees.
struct PacketRelevance<'s> {
    selection: &'s PrecinctSelection,
    remaining_packets: usize,
    /// The scratch precincts parsed-only precincts borrow, taken from the
    /// storage while parsing.
    scratch: Option<ParseScratch>,
}

impl<'s> PacketRelevance<'s> {
    fn new(selection: &'s PrecinctSelection, records: &mut TileRecords<'_>) -> Self {
        Self {
            selection,
            remaining_packets: selection.required_packets(),
            scratch: records.parse_scratch.take(),
        }
    }

    /// Lend a parsed-only packet's precincts their scratch precincts, one per
    /// sub-band, before its header is parsed. Returns whether it did: the
    /// packet's code-blocks then have no layer records, so the header skips
    /// every contribution.
    fn lend_scratch(
        relevance: Option<&mut Self>,
        packet: &Packet,
        precinct_offset: usize,
        sub_bands: impl Iterator<Item = usize>,
        records: &mut TileRecords<'_>,
    ) -> PacketResult<bool> {
        let Some(relevance) = relevance else {
            return Ok(false);
        };
        let Some(scratch) = relevance.scratch.as_mut() else {
            return Ok(false);
        };
        if relevance.selection.packet_use(packet) != Some(PrecinctUse::Parsed) {
            return Ok(false);
        }
        for (slot, sub_band_idx) in sub_bands.enumerate() {
            let precinct = records.sub_bands[sub_band_idx]
                .precincts
                .start
                .checked_add(precinct_offset)
                .ok_or("packet precinct index overflows")?;
            scratch
                .lend(
                    slot,
                    precinct,
                    packet.layer,
                    &mut records.precincts,
                    &mut records.code_blocks,
                    &mut records.tag_tree_nodes,
                )
                .ok_or("parsed-only precinct cannot borrow its scratch precinct")?;
        }
        Ok(true)
    }

    /// Whether a packet must be parsed: always without a selection. A packet
    /// for a precinct the tile lacks counts as required so the parser reports
    /// it.
    fn requires(relevance: Option<&Self>, packet: &Packet) -> bool {
        relevance.is_none_or(|relevance| {
            relevance.selection.packet_use(packet) != Some(PrecinctUse::Unused)
        })
    }

    /// Count one parsed packet. Returns whether it was the last required one.
    fn record_parsed(relevance: Option<&mut Self>, packet: &Packet) -> bool {
        relevance.is_some_and(|relevance| {
            if relevance.selection.packet_use(packet) == Some(PrecinctUse::Required) {
                relevance.remaining_packets = relevance.remaining_packets.saturating_sub(1);
            }
            relevance.remaining_packets == 0
        })
    }
}

/// Parse packets until the tile-part or the tile's progression ends, or
/// until `relevance` has seen every packet the ROI plan needs, which returns
/// `Ok(true)`.
#[expect(
    clippy::too_many_lines,
    reason = "one ordered pass keeps packet skipping, header parsing, body reads, and length checks together"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the packet walk shares parser state and optional boundary observation"
)]
fn parse_inner<'a>(
    mut tile_part: TilePartCursor<'_, 'a>,
    packets: &mut Packets<'_>,
    components: &[ComponentParameters],
    layer_count: u8,
    records: &mut TileRecords<'a>,
    skips: &mut PacketSkips,
    mut relevance: Option<&mut PacketRelevance<'_>>,
    walk: &mut PacketWalk<'_>,
    strict: bool,
) -> PacketResult<bool> {
    // The last precinct's place among its sub-bands' records, by (component,
    // resolution, precinct): position-major progressions read all of a
    // precinct's layers in a row, so it is looked up once for them.
    let mut last_record: Option<((u16, u8, u64), usize)> = None;
    while !tile_part.header().all_read() {
        // The outer parser restores the typed cancellation error before any
        // lenient packet recovery; this internal error only unwinds the walk.
        tile_part
            .header()
            .check_stop_flag()
            .map_err(|_| "decode cancelled")?;
        let Some(packet) = packets.next() else {
            // Every packet of the tile has been read. Bytes the tile-part
            // holds after them belong to no packet and are left unread, as
            // a region decode leaves the packets after its last required one.
            log_message!(warn: "tile-part data continues after the tile's last packet");
            return Ok(false);
        };
        let ordinal = walk.next_packet;
        walk.next_packet = ordinal.checked_add(1).ok_or("packet ordinal overflows")?;
        walk.in_flight = Some((packet.component, packet.resolution));
        #[cfg(feature = "std")]
        {
            if let Some(directory) = walk.indexed {
                if relevance.as_ref().is_some_and(|relevance| {
                    matches!(
                        relevance.selection.packet_use(&packet),
                        Some(PrecinctUse::Parsed | PrecinctUse::Unused)
                    )
                }) {
                    let (start, end) = directory
                        .range(ordinal)
                        .ok_or("derived packet range is missing")?;
                    tile_part
                        .skip_derived_packet(start, end)
                        .ok_or("derived packet range disagrees with the cursor")?;
                    #[cfg(test)]
                    {
                        walk.stats.skipped_packets += 1;
                    }
                    walk.in_flight = None;
                    continue;
                }
            }
        }
        let resolution = packet.resolution;
        let precinct_index = usize::try_from(packet.precinct)
            .map_err(|_| "packet precinct index does not fit the platform")?;
        let component_index = usize::from(packet.component);
        let component_parameters = components
            .get(component_index)
            .ok_or("packet progression references a missing component")?;
        let tile_decompositions = records
            .tile_components
            .get_mut(component_index)
            .ok_or("packet storage has no matching component")?;
        let sub_band_iter =
            tile_decompositions.sub_bands_added(resolution, &records.decomposition_levels);
        let packet_required = PacketRelevance::requires(relevance.as_deref(), &packet);
        // When PLT lengths cover every packet of the tile, an unneeded packet
        // is skipped without parsing its header. Otherwise it is parsed to
        // find where the next one starts. Skipping is decided for the whole
        // tile: once one packet of a precinct is skipped, its tag trees and
        // Lblock state are stale, so none of its later packets can be parsed.
        if !packet_required
            && relevance
                .as_ref()
                .is_some_and(|relevance| relevance.selection.skip_by_length())
        {
            // Need is decided per precinct, so the precinct's remaining
            // layers, which a position-major progression reads next, are
            // skipped with this one, up to the end of the tile-part.
            #[cfg(feature = "std")]
            let layers = if walk.recording.is_none() {
                packets.layers_left()
            } else {
                0
            };
            #[cfg(not(feature = "std"))]
            let layers = packets.layers_left();
            // A packet header takes a byte at least, and its EPH marker two
            // more where the coding style requires one.
            let min_length = if component_parameters.coding.style.end_of_packet_header() {
                3
            } else {
                1
            };
            let (skipped, complete) = tile_part.skip_packets(1 + layers, min_length)?;
            // The packets a one-by-one walk would have taken from the
            // progression after this one: each skipped, plus a failing one.
            let further = if complete {
                skipped.saturating_sub(1)
            } else {
                skipped
            };
            packets.skip_layers(further);
            walk.next_packet = walk
                .next_packet
                .checked_add(further)
                .ok_or("packet ordinal overflows")?;
            if !complete {
                return Err("PLT packet length runs past the tile-part");
            }
            walk.in_flight = None;
            continue;
        }

        // Where the packet's precinct lies among each of its sub-bands'
        // precinct records. A region decode keeps none for unused
        // precincts. A packet for a precinct without a record gets an offset
        // past them all, so it fails below as one for a missing precinct.
        let key = (packet.component, packet.resolution, packet.precinct);
        let precinct_offset = match last_record {
            Some((last, offset)) if last == key => offset,
            _ => {
                let offset = relevance
                    .as_deref()
                    .map_or(Some(precinct_index), |relevance| {
                        relevance.selection.record_offset(&packet)
                    })
                    .unwrap_or(usize::MAX);
                last_record = Some((key, offset));
                offset
            }
        };

        let packet_start = tile_part.packet_start_offset();
        let body_reader = tile_part.body();

        if component_parameters.coding.style.start_of_packet()
            && body_reader.peek_marker() == Some(SOP)
        {
            parse_sop_marker(body_reader, ordinal)?;
        }

        let header_reader = tile_part.header();

        let zero_length = header_reader
            .take_header_bits(1)
            .ok_or("packet empty/non-empty flag is truncated")?
            == 0;

        // A packet without data has a header of a single 0 bit (B.10.3).
        skips.clear();
        // Even an empty packet starts its precinct: a precinct's first packet
        // is the one that borrows its scratch.
        let in_scratch = PacketRelevance::lend_scratch(
            relevance.as_deref_mut(),
            &packet,
            precinct_offset,
            sub_band_iter.clone(),
            records,
        )?;
        if !zero_length {
            for sub_band in sub_band_iter.clone() {
                resolve_segments(
                    sub_band,
                    &packet,
                    precinct_offset,
                    header_reader,
                    records,
                    component_parameters,
                    layer_count,
                    skips,
                )?;
            }
        }

        header_reader.leave_partial_byte();

        if component_parameters.coding.style.end_of_packet_header()
            && header_reader
                .take_marker()
                .map_err(|_| "EPH marker is truncated")?
                != EPH
        {
            return Err("EPH marker is missing");
        }

        // Now read the packet body.
        let body_reader = tile_part.body();

        if !zero_length && in_scratch {
            // Every contribution was skipped: the body is just their bytes.
            body_reader
                .pass_over(skips.bytes)
                .ok_or("skipped packet body is shorter than its segment lengths")?;
        } else if !zero_length {
            let mut skipped = skips.entries.iter().peekable();
            for sub_band_index in sub_band_iter {
                let sub_band = &records.sub_bands[sub_band_index];
                let precinct = &records.precincts[sub_band.precincts.clone()][precinct_offset];

                for code_block_idx in precinct.code_blocks.clone() {
                    // A code-block the decode doesn't read has no layers; its
                    // contribution, if any, is skipped as one run.
                    if let Some(&(_, bytes)) =
                        skipped.next_if(|&&(block, _)| block == code_block_idx)
                    {
                        body_reader
                            .pass_over(bytes)
                            .ok_or("skipped packet body is shorter than its segment lengths")?;
                        continue;
                    }
                    let code_block = &records.code_blocks[code_block_idx];
                    if code_block.layers.is_empty() {
                        continue;
                    }
                    let required = code_block_is_read(records, sub_band_index, code_block);
                    let layer =
                        &mut records.layers[code_block.layers.clone()][packet.layer as usize];

                    if let Some(segments) = layer.segment_shares() {
                        let segments = &mut records.segment_shares[segments.clone()];

                        for segment in segments {
                            if required {
                                segment.bytes = body_reader
                                    .take_bytes(segment.byte_count as usize)
                                    .ok_or("packet body is shorter than its segment lengths")?;
                            } else {
                                body_reader.pass_over(segment.byte_count as usize).ok_or(
                                    "skipped packet body is shorter than its segment lengths",
                                )?;
                            }
                        }
                    }
                }
            }
        }

        tile_part
            .validate_packet_length(packet_start)
            .ok_or("packet length marker disagrees with consumed bytes")?;

        #[cfg(test)]
        {
            walk.stats.parsed_headers += 1;
        }
        #[cfg(feature = "std")]
        {
            if let Some(boundaries) = walk.recording.as_mut() {
                let end = tile_part
                    .inline_offset()
                    .ok_or("packet headers are separated")?;
                let end = u64::try_from(end).map_err(|_| "packet offset overflows")?;
                if boundaries.len() == boundaries.capacity()
                    || boundaries.last().is_none_or(|&start| start >= end)
                {
                    return Err("packet boundary capacity or order is invalid");
                }
                boundaries.push(end);
            }
            if let Some(directory) = walk.indexed {
                let (_, end) = directory
                    .range(ordinal)
                    .ok_or("derived packet range is missing")?;
                if tile_part.inline_offset() != Some(end) {
                    return Err("parsed packet disagrees with its derived boundary");
                }
            }
        }

        walk.in_flight = None;
        if PacketRelevance::record_parsed(relevance.as_deref_mut(), &packet) {
            return Ok(true);
        }
    }

    // PLT entries left once the tile's last packet has been read describe no
    // packet, like bytes after it. Only a walk that stops at an error looks
    // ahead: one that goes on needs the next packet for the next tile-part.
    if tile_part.validate_all_packet_lengths_consumed().is_some() {
        return Ok(false);
    }
    if !strict {
        return Err("packet length markers contain unused entries");
    }
    if let Some(next) = packets.next() {
        // The look-ahead took the next packet from the progression. A
        // partial codestream that ends here doesn't hold it, so it is the
        // packet the walk stopped in.
        walk.in_flight = Some((next.component, next.resolution));
        return Err("packet length markers contain unused entries");
    }

    Ok(false)
}

fn parse_sop_marker(body_reader: &mut BitCursor<'_>, packet_ordinal: usize) -> PacketResult {
    if body_reader
        .take_marker()
        .map_err(|_| "SOP marker is truncated")?
        != SOP
    {
        return Err("packet does not start with an SOP marker");
    }
    let length = body_reader
        .take_u16()
        .ok_or("SOP marker segment is truncated")?;
    if length != 4 {
        return Err("SOP marker segment length is not 4");
    }
    let sequence = body_reader
        .take_u16()
        .ok_or("SOP marker segment is truncated")?;
    let modulus = usize::from(u16::MAX) + 1;
    let expected = u16::try_from(packet_ordinal % modulus)
        .map_err(|_| "SOP packet sequence does not fit u16")?;
    if sequence != expected {
        return Err("SOP marker sequence number disagrees with the packet ordinal");
    }
    Ok(())
}

fn try_push_segment_with_budget<'a>(
    segments: &mut Vec<SegmentShareRecord<'a>>,
    structural_workspace_bytes: usize,
    segment: SegmentShareRecord<'a>,
) -> Result<()> {
    let available_bytes = DEFAULT_MAX_DECODE_BYTES
        .checked_sub(structural_workspace_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    let max_segment_count = available_bytes / size_of::<SegmentShareRecord<'_>>();
    let required_count = segments
        .len()
        .checked_add(1)
        .ok_or(ValidationError::ImageTooLarge)?;
    if required_count > max_segment_count {
        return Err(ValidationError::ImageTooLarge.into());
    }

    if required_count > segments.capacity() {
        let old_capacity = segments.capacity();
        let doubled_capacity = old_capacity.checked_mul(2).unwrap_or(max_segment_count);
        let target_capacity = doubled_capacity
            .max(4)
            .max(required_count)
            .min(max_segment_count);
        let target_capacity = segment_growth_capacity(
            structural_workspace_bytes,
            old_capacity,
            required_count,
            target_capacity,
        )?;
        // Grow into a fresh allocation, not by `realloc`: macOS 26 never
        // reuses a freed block that realloc grew, so every decode's last
        // segment block would stay dirty in its large-allocation cache.
        let mut grown = Vec::new();
        try_reserve_decode_elements(&mut grown, target_capacity)?;
        grown.append(segments);
        *segments = grown;
        validate_segment_reallocation_peak(
            structural_workspace_bytes,
            old_capacity,
            segments.capacity(),
        )?;
    }
    segments.push(segment);
    Ok(())
}

fn segment_growth_capacity(
    structural_workspace_bytes: usize,
    old_capacity: usize,
    required_count: usize,
    preferred_capacity: usize,
) -> Result<usize> {
    if validate_segment_reallocation_peak(
        structural_workspace_bytes,
        old_capacity,
        preferred_capacity,
    )
    .is_ok()
    {
        return Ok(preferred_capacity);
    }
    validate_segment_reallocation_peak(structural_workspace_bytes, old_capacity, required_count)?;
    Ok(required_count)
}

fn validate_segment_reallocation_peak(
    structural_workspace_bytes: usize,
    old_capacity: usize,
    new_capacity: usize,
) -> Result<()> {
    let simultaneous_capacity = old_capacity
        .checked_add(new_capacity)
        .ok_or(ValidationError::ImageTooLarge)?;
    let segment_bytes = simultaneous_capacity
        .checked_mul(size_of::<SegmentShareRecord<'_>>())
        .ok_or(ValidationError::ImageTooLarge)?;
    let peak = structural_workspace_bytes
        .checked_add(segment_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    if peak > DEFAULT_MAX_DECODE_BYTES {
        return Err(ValidationError::ImageTooLarge.into());
    }
    Ok(())
}

fn push_segment_or_record_error<'a>(
    segments: &mut Vec<SegmentShareRecord<'a>>,
    structural_workspace_bytes: usize,
    packet_workspace_error: &mut Option<DecodeError>,
    segment: SegmentShareRecord<'a>,
) -> Option<()> {
    match try_push_segment_with_budget(segments, structural_workspace_bytes, segment) {
        Ok(()) => Some(()),
        Err(error) => {
            *packet_workspace_error = Some(error);
            None
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the packet, its precinct's offset among the records, and the parser state it fills stay explicit"
)]
fn resolve_segments(
    sub_band_index: usize,
    packet: &Packet,
    precinct_offset: usize,
    reader: &mut BitCursor<'_>,
    records: &mut TileRecords<'_>,
    component: &ComponentParameters,
    layer_count: u8,
    skips: &mut PacketSkips,
) -> PacketResult {
    if component
        .coding
        .parameters
        .code_block_style
        .high_throughput()
    {
        ht::resolve_segments(
            sub_band_index,
            packet,
            precinct_offset,
            reader,
            records,
            component,
            layer_count,
            skips,
        )
    } else {
        classic::resolve_segments(
            sub_band_index,
            packet,
            precinct_offset,
            reader,
            records,
            component,
            layer_count,
            skips,
        )
    }
}

/// Whether the decode reads `code_block` of `sub_band_index`: always without an
/// ROI plan. Only these code-blocks have layer records.
fn code_block_is_read(
    records: &TileRecords<'_>,
    sub_band_index: usize,
    code_block: &CodeBlockRecord,
) -> bool {
    records
        .region_plan
        .as_ref()
        .is_none_or(|plan| plan.code_block_required(sub_band_index, code_block.area))
}

/// What a packet header says about a code-block's place in the packet.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Inclusion {
    /// The packet has nothing for the code-block.
    No,
    /// The packet is the first with something for it.
    First,
    Again,
}

/// Read whether the packet includes `code_block` (B.10.4), and with the first
/// inclusion its zero bit-planes (B.10.5).
fn read_inclusion(
    code_block: &mut CodeBlockRecord,
    precinct: &mut PrecinctRecord,
    layer: u8,
    reader: &mut BitCursor<'_>,
    tag_tree_nodes: &mut [TagTreeNode],
) -> core::result::Result<Inclusion, HeaderError> {
    if code_block.included {
        return Ok(if header::read_included_again(reader)? {
            Inclusion::Again
        } else {
            Inclusion::No
        });
    }
    let place = CodeBlockPlace {
        layer,
        column: code_block.column,
        row: code_block.row,
    };
    let mut inclusion = PlacedTree(&mut precinct.first_layer_tree, tag_tree_nodes);
    if !header::read_first_inclusion(&mut inclusion, place, reader)? {
        return Ok(Inclusion::No);
    }
    let mut zero_bit_planes = PlacedTree(&mut precinct.zero_planes_tree, tag_tree_nodes);
    code_block.zero_bit_planes = header::read_zero_bit_planes(&mut zero_bit_planes, place, reader)?;
    code_block.included = true;
    Ok(Inclusion::First)
}

/// A tag tree with the node list that its nodes lie in.
struct PlacedTree<'a>(&'a mut TagTree, &'a mut [TagTreeNode]);

impl header::TagTree for PlacedTree<'_> {
    fn below<B: HeaderBits>(
        &mut self,
        column: u32,
        row: u32,
        threshold: u32,
        bits: &mut B,
    ) -> Option<Option<u32>> {
        let value = self.0.read(column, row, bits, threshold, self.1)?;
        Some((value < threshold).then_some(value))
    }
}

impl HeaderBits for BitCursor<'_> {
    fn bits(&mut self, count: u32) -> Option<u32> {
        self.take_header_bits(u8::try_from(count).ok()?)
    }
}

fn decode_num_coding_passes(reader: &mut BitCursor<'_>) -> Option<u8> {
    header::read_coding_passes(reader).ok().map(NonZeroU8::get)
}

fn read_segment_length(
    reader: &mut BitCursor<'_>,
    l_block: u32,
    coding_passes: u8,
) -> PacketResult<u32> {
    let passes = NonZeroU8::new(coding_passes).ok_or("code-block segment has no coding passes")?;
    header::read_length(l_block, passes, reader).map_err(|error| match error {
        HeaderError::EndOfData => "code-block segment length is truncated",
        _ => "code-block segment-length field is too wide",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn sop_sequence_number_wraps_after_u16_max() {
        for (ordinal, sequence) in [
            (0, 0_u16),
            (usize::from(u16::MAX), u16::MAX),
            (usize::from(u16::MAX) + 1, 0),
            (usize::from(u16::MAX) + 2, 1),
        ] {
            let sequence = sequence.to_be_bytes();
            let bytes = [0xff, SOP, 0, 4, sequence[0], sequence[1]];
            let mut reader = BitCursor::new(&bytes);
            assert_eq!(parse_sop_marker(&mut reader, ordinal), Ok(()));
            assert!(reader.all_read());
        }
    }

    /// Table B.4 of T.800, one codeword after the other, as the reference for
    /// `decode_num_coding_passes`.
    fn coding_passes_by_table(reader: &mut BitCursor<'_>) -> Option<u8> {
        // Codeword, its length, how many bits follow, and the passes if they are 0.
        const CODEWORDS: [(u32, u8, u8, u32); 7] = [
            (0b0, 1, 0, 1),
            (0b10, 2, 0, 2),
            (0b1100, 4, 0, 3),
            (0b1101, 4, 0, 4),
            (0b1110, 4, 0, 5),
            (0b1_1111_1111, 9, 7, 37),
            (0b1111, 4, 5, 6),
        ];
        let (_, len, more, passes) = CODEWORDS
            .into_iter()
            .find(|&(word, len, ..)| reader.peek_header_bits(len) == Some(word))?;
        reader.take_header_bits(len)?;
        let extra = match more {
            0 => 0,
            more => reader.take_header_bits(more)?,
        };
        u8::try_from(passes + extra).ok()
    }

    #[test]
    fn coding_pass_counts_match_separate_prefix_peeks() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..3000 {
            let len = usize::try_from(next() % 6).expect("small length");
            let data: Vec<u8> = (0..len)
                .map(|_| match next() % 3 {
                    0 => 0xff,
                    _ => u8::try_from(next() >> 56).expect("top byte"),
                })
                .collect();
            let skip = u8::try_from(next() % 8).expect("bit offset");
            let mut fast = BitCursor::new(&data);
            if fast.take_header_bits(skip).is_none() {
                continue;
            }
            let mut reference = fast.clone();
            loop {
                let (a, b) = (
                    decode_num_coding_passes(&mut fast),
                    coding_passes_by_table(&mut reference),
                );
                assert_eq!(a, b, "{data:02x?} skip {skip}");
                if a.is_none() {
                    break;
                }
                assert_eq!(fast.byte_position(), reference.byte_position());
                assert_eq!(
                    fast.clone().take_header_bits(1),
                    reference.clone().take_header_bits(1)
                );
            }
        }
    }

    /// The segments a non-strict walk records for `codestream`'s tile.
    fn non_strict_segments(codestream: &[u8]) -> Vec<(u8, u8, u32)> {
        use crate::j2c::{build, tile};

        let mut parsed = crate::j2c::open_codestream(codestream, &crate::DecodeSettings::default())
            .expect("parse codestream");
        parsed.main_header.damage_is_error = false;
        let tiles = tile::parse(
            &mut BitCursor::new(parsed.tile_part_bytes),
            &parsed.main_header,
            0,
        )
        .expect("parse tiles");
        let tile = tiles.iter().next().expect("one tile");
        let mut records = TileRecords::default();
        build::build(
            tile,
            &mut records,
            tiles.structural_workspace_bytes(),
            false,
            build::BuildWorkspace::MetadataOnly,
            None,
        )
        .expect("plan code-blocks");
        parse(tile, &parsed.main_header, &mut records).expect("non-strict walk");
        records
            .segment_shares
            .iter()
            .map(|segment| {
                (
                    segment.segment_index,
                    segment.pass_count,
                    segment.byte_count,
                )
            })
            .collect()
    }

    /// A walk that goes on past a tile-part's error, as a non-strict one
    /// does, parses the next tile-parts from where the progression stands: a
    /// PLT length left after the first tile-part's packet takes no packet
    /// from it.
    #[test]
    fn non_strict_walk_keeps_the_progression_past_surplus_packet_lengths() {
        let mut state = 0x2545_f491_u32;
        let pixels: Vec<u8> = (0..16 * 16)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state.to_be_bytes()[0]
            })
            .collect();
        let options = crate::EncodeOptions {
            num_decomposition_levels: 1,
            num_layers: 2,
            tile_part_packet_limit: Some(1),
            write_plt: true,
            ..crate::EncodeOptions::default()
        };
        let clean = crate::encode(&pixels, 16, 16, 1, 8, false, &options).expect("encode");
        let sot = clean
            .windows(2)
            .position(|window| window == [0xff, 0x90])
            .expect("SOT marker");
        let plt = sot
            + clean[sot..]
                .windows(2)
                .position(|window| window == [0xff, 0x58])
                .expect("PLT marker");
        let mut edited = clean.clone();
        let plt_length = u16::from_be_bytes([edited[plt + 2], edited[plt + 3]]);
        edited.insert(plt + 2 + usize::from(plt_length), 5);
        edited[plt + 2..plt + 4].copy_from_slice(&(plt_length + 1).to_be_bytes());
        let psot = u32::from_be_bytes(edited[sot + 6..sot + 10].try_into().expect("Psot"));
        edited[sot + 6..sot + 10].copy_from_slice(&(psot + 1).to_be_bytes());

        let segments = non_strict_segments(&clean);
        assert!(segments.len() > 1, "packets after the first tile-part");
        assert_eq!(non_strict_segments(&edited), segments);
    }

    #[test]
    fn packet_segment_growth_respects_remaining_workspace_budget() {
        let segment_bytes = size_of::<SegmentShareRecord<'_>>();
        let structural_bytes = DEFAULT_MAX_DECODE_BYTES - segment_bytes;
        let mut segments = Vec::new();

        try_push_segment_with_budget(
            &mut segments,
            structural_bytes,
            SegmentShareRecord {
                segment_index: 0,
                pass_count: 1,
                byte_count: 0,
                bytes: &[],
            },
        )
        .unwrap();
        let error = try_push_segment_with_budget(
            &mut segments,
            structural_bytes,
            SegmentShareRecord {
                segment_index: 1,
                pass_count: 1,
                byte_count: 0,
                bytes: &[],
            },
        )
        .unwrap_err();

        assert_eq!(
            error,
            DecodeError::Validation(ValidationError::ImageTooLarge)
        );
        assert_eq!(segments.len(), 1);
    }

    #[test]
    fn packet_segment_growth_falls_back_to_the_exact_transient_boundary() {
        let mut segments = Vec::new();
        segments
            .try_reserve_exact(4)
            .expect("small retained segment buffer");
        let old_capacity = segments.capacity();
        for idx in 0..old_capacity {
            segments.push(SegmentShareRecord {
                segment_index: u8::try_from(idx).unwrap_or(u8::MAX),
                pass_count: 1,
                byte_count: 0,
                bytes: &[],
            });
        }
        let required_count = old_capacity + 1;
        let transient_count = old_capacity + required_count;
        let structural_bytes =
            DEFAULT_MAX_DECODE_BYTES - transient_count * size_of::<SegmentShareRecord<'_>>();

        try_push_segment_with_budget(
            &mut segments,
            structural_bytes,
            SegmentShareRecord {
                segment_index: u8::MAX,
                pass_count: 1,
                byte_count: 0,
                bytes: &[],
            },
        )
        .expect("exact old-plus-required reallocation peak fits");

        assert_eq!(segments.len(), required_count);
    }

    #[test]
    fn packet_segment_growth_rejects_old_plus_new_transient_over_cap() {
        let segment_bytes = size_of::<SegmentShareRecord<'_>>();
        let structural_bytes = DEFAULT_MAX_DECODE_BYTES - 8 * segment_bytes;
        assert_eq!(
            segment_growth_capacity(structural_bytes, 4, 5, 8),
            Err(DecodeError::Validation(ValidationError::ImageTooLarge))
        );
    }
}
