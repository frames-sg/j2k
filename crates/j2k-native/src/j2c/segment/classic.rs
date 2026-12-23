// SPDX-License-Identifier: MIT OR Apache-2.0

//! Original JPEG 2000 code-block packet contributions.

use super::{
    code_block_is_read, decode_num_coding_passes, read_inclusion, read_segment_length, Inclusion,
    PacketResult, PacketSkips, SegmentSink, MAX_BITPLANE_COUNT,
};
use crate::j2c::build::{CodeBlockRecord, LayerRecord, SegmentShareRecord};
use crate::j2c::bypass_segment_index;
use crate::j2c::codestream::{CodeBlockStyle, ComponentParameters};
use crate::j2c::decode::TileRecords;
use crate::j2c::progression::Packet;
use crate::measures::BlockCoder;
use crate::reader::BitCursor;
use crate::tiles::header::{read_lblock, HeaderError};

#[expect(
    clippy::too_many_arguments,
    reason = "the packet, its precinct's offset among the records, and the parser state it fills stay explicit"
)]
pub(super) fn resolve_segments(
    sub_band_index: usize,
    packet: &Packet,
    precinct_offset: usize,
    reader: &mut BitCursor<'_>,
    storage: &mut TileRecords<'_>,
    component: &ComponentParameters,
    layer_count: u8,
    skips: &mut PacketSkips,
) -> PacketResult {
    let sub_band = &storage.sub_bands[sub_band_index];
    let precinct_range = sub_band.precincts.clone();
    let Some(code_block_range) = storage.precincts[precinct_range.clone()]
        .get(precinct_offset)
        .map(|precinct| precinct.code_blocks.clone())
    else {
        log_message!(warn: "a packet of layer {} is for a precinct the tile lacks", packet.layer);
        return Err("classic packet references a missing precinct");
    };

    for code_block_idx in code_block_range {
        let precinct = &mut storage.precincts[precinct_range.clone()][precinct_offset];
        let code_block = &mut storage.code_blocks[code_block_idx];
        let inclusion = read_inclusion(
            code_block,
            precinct,
            packet.layer,
            reader,
            &mut storage.tag_tree_nodes,
        )
        .map_err(|_| "classic code-block inclusion or zero-bitplane tree is truncated")?;
        if inclusion == Inclusion::No {
            continue;
        }

        // Only code-blocks the decode reads have layer records; the others'
        // contributions are checked the same way and then skipped.
        let read = code_block_is_read(
            storage,
            sub_band_index,
            &storage.code_blocks[code_block_idx],
        );
        #[cfg(feature = "std")]
        let read = read && !skips.discard_contributions;
        let layer_num = usize::from(packet.layer);
        let code_block = &mut storage.code_blocks[code_block_idx];
        let layer = if read {
            Some(
                storage.layers[code_block.layers.clone()]
                    .get_mut(layer_num)
                    .ok_or("classic packet references a missing quality layer")?,
            )
        } else if layer_num < usize::from(layer_count) {
            None
        } else {
            return Err("classic packet references a missing quality layer");
        };
        let added_coding_passes = decode_num_coding_passes(reader)
            .ok_or("classic coding-pass count is truncated or invalid")?;
        code_block.lblock =
            read_lblock(code_block.lblock, reader).map_err(|error| match error {
                HeaderError::Lblock => "classic Lblock increment overflows",
                _ => "classic Lblock increment is truncated",
            })?;

        if let Some(layer) = layer {
            let start = storage.segment_shares.len();
            parse_contribution_lengths(
                reader,
                added_coding_passes,
                None,
                code_block,
                component.code_block_style(),
                &mut SegmentSink::Record {
                    segments: &mut storage.segment_shares,
                    structural_workspace_bytes: storage.structural_workspace_bytes,
                    packet_workspace_error: &mut storage.packet_workspace_error,
                },
            )?;
            *layer = LayerRecord::with_segments(start..storage.segment_shares.len())
                .ok_or("classic segment records exceed the layer record range")?;
        } else {
            let mut bytes = 0;
            parse_contribution_lengths(
                reader,
                added_coding_passes,
                None,
                code_block,
                component.code_block_style(),
                &mut SegmentSink::Skip(&mut bytes),
            )?;
            skips.push(code_block_idx, bytes)?;
        }
        code_block.block_coder = Some(BlockCoder::Part1);
        code_block.contributing_layers = code_block
            .contributing_layers
            .checked_add(1)
            .ok_or("classic non-empty layer count overflows")?;
    }
    Ok(())
}

pub(super) fn parse_contribution_lengths(
    reader: &mut BitCursor<'_>,
    added_coding_passes: u8,
    mut first_length: Option<u32>,
    code_block: &mut CodeBlockRecord,
    style: CodeBlockStyle,
    sink: &mut SegmentSink<'_, '_>,
) -> PacketResult {
    const MOST_PASSES: u8 = 1 + 3 * (MAX_BITPLANE_COUNT - 1);

    let previous_passes = code_block.passes_to_decode;
    let cumulative_passes = previous_passes
        .checked_add(added_coding_passes)
        .ok_or("classic cumulative coding-pass count overflows")?;
    if cumulative_passes > MOST_PASSES {
        return Err("classic cumulative coding-pass count exceeds the supported maximum");
    }

    let segment_idx = |pass_idx: u8| {
        if style.terminate_each_pass() {
            pass_idx
        } else if style.bypass() {
            bypass_segment_index(pass_idx)
        } else {
            code_block.contributing_layers
        }
    };
    let mut push_segment = |idx: u8, coding_passes: u8| -> PacketResult {
        let length = if let Some(length) = first_length.take() {
            length
        } else {
            read_segment_length(reader, code_block.lblock, coding_passes)?
        };
        sink.push(SegmentShareRecord {
            segment_index: idx,
            byte_count: length,
            pass_count: coding_passes,
            bytes: &[],
        })
        .ok_or("classic segment metadata allocation failed")
    };

    if !style.terminate_each_pass() && !style.bypass() {
        // Every pass of the contribution goes to the layer's one segment.
        if added_coding_passes != 0 {
            push_segment(code_block.contributing_layers, added_coding_passes)?;
        }
        if first_length.is_some() {
            return Err("classic contribution did not consume its prefetched length");
        }
        code_block.passes_to_decode = cumulative_passes;
        return Ok(());
    }
    let mut last_segment = segment_idx(previous_passes);
    let mut passes_in_segment = 0;
    for coding_pass in previous_passes..cumulative_passes {
        let segment = segment_idx(coding_pass);
        if segment == last_segment {
            passes_in_segment += 1;
        } else {
            push_segment(last_segment, passes_in_segment)?;
            last_segment = segment;
            passes_in_segment = 1;
        }
    }
    if passes_in_segment != 0 {
        push_segment(last_segment, passes_in_segment)?;
    }
    if first_length.is_some() {
        return Err("classic contribution did not consume its prefetched length");
    }
    code_block.passes_to_decode = cumulative_passes;
    Ok(())
}
