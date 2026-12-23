// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::j2c::codestream::CodeBlockStyle;
use crate::measures::BlockCoder;
use crate::tiles::Rect;
use crate::writer::StuffedBitWriter;
use alloc::vec::Vec;

fn code_block(zero_bit_planes: u8) -> CodeBlockRecord {
    CodeBlockRecord {
        area: Rect::with_size(0, 0, 1, 1),
        column: 0,
        row: 0,
        layers: 0..1,
        included: true,
        zero_bit_planes,
        passes_to_decode: 0,
        passes_announced: 0,
        first_filled_cleanup: None,
        decoded_set: None,
        block_coder: None,
        lblock: 3,
        contributing_layers: 0,
    }
}

fn parse_packet(
    writer: StuffedBitWriter,
    num_passes: u8,
    block: &mut CodeBlockRecord,
    segments: &mut Vec<SegmentShareRecord<'static>>,
) -> PacketResult {
    let data = writer.finish();
    let mut reader = BitCursor::new(&data);
    let mut allocation_error = None;
    let result = parse_segment_lengths(
        &mut reader,
        num_passes,
        CodeBlockStyle::HIGH_THROUGHPUT,
        block,
        &mut SegmentSink::Record {
            segments,
            structural_workspace_bytes: 0,
            packet_workspace_error: &mut allocation_error,
        },
    );
    assert!(allocation_error.is_none());
    result
}

fn parse_mixed_length(data: &[u8]) -> (CodeBlockRecord, Vec<SegmentShareRecord<'static>>) {
    let mut reader = BitCursor::new(data);
    let mut allocation_error = None;
    let mut block = code_block(1);
    let mut segments = Vec::new();
    parse_segment_lengths(
        &mut reader,
        1,
        CodeBlockStyle::HIGH_THROUGHPUT | CodeBlockStyle::MIXED,
        &mut block,
        &mut SegmentSink::Record {
            segments: &mut segments,
            structural_workspace_bytes: 0,
            packet_workspace_error: &mut allocation_error,
        },
    )
    .unwrap();
    assert!(allocation_error.is_none());
    (block, segments)
}

#[test]
fn mixed_length_without_ht_discriminator_selects_classic() {
    let mut writer = StuffedBitWriter::new();
    writer.push_bit(0);
    writer.push_bits(5, 3);
    let data = writer.finish();
    let (block, segments) = parse_mixed_length(&data);

    assert_eq!(block.block_coder, Some(BlockCoder::Part1));
    assert_eq!(block.passes_to_decode, 1);
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].pass_count, 1);
    assert_eq!(segments[0].byte_count, 5);
}

#[test]
fn mixed_length_with_zero_msb_selects_ht_cleanup() {
    let mut writer = StuffedBitWriter::new();
    writer.push_bits(0b10, 2);
    writer.push_bits(5, 4);
    let data = writer.finish();
    let (block, segments) = parse_mixed_length(&data);

    assert_eq!(block.block_coder, Some(BlockCoder::HighThroughput));
    assert_eq!(block.first_filled_cleanup, Some(0));
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].byte_count, 5);
}

#[test]
fn mixed_placeholder_consumes_the_full_classic_width_once() {
    let mut writer = StuffedBitWriter::new();
    writer.push_bit(0);
    writer.push_bits(0, 4);
    writer.push_bit(1);
    let data = writer.finish();
    let mut reader = BitCursor::new(&data);
    let mut allocation_error = None;
    let mut block = code_block(1);
    let mut segments = Vec::new();

    parse_segment_lengths(
        &mut reader,
        3,
        CodeBlockStyle::HIGH_THROUGHPUT | CodeBlockStyle::MIXED,
        &mut block,
        &mut SegmentSink::Record {
            segments: &mut segments,
            structural_workspace_bytes: 0,
            packet_workspace_error: &mut allocation_error,
        },
    )
    .unwrap();

    assert_eq!(block.block_coder, None);
    assert_eq!(block.passes_announced, 3);
    assert!(segments.is_empty());
    assert_eq!(reader.take_header_bits(1), Some(1));
}

fn encode_num_passes(num_passes: u8) -> Vec<u8> {
    let mut writer = StuffedBitWriter::new();

    match num_passes {
        1 => writer.push_bit(0),
        2 => writer.push_bits(0b10, 2),
        3..=5 => {
            writer.push_bits(0b11, 2);
            writer.push_bits(u32::from(num_passes - 3), 2);
        }
        6..=36 => {
            writer.push_bits(0b11, 2);
            writer.push_bits(0b11, 2);
            writer.push_bits(u32::from(num_passes - 6), 5);
        }
        37..=164 => {
            writer.push_bits(0b11, 2);
            writer.push_bits(0b11, 2);
            writer.push_bits(31, 5);
            writer.push_bits(u32::from(num_passes - 37), 7);
        }
        _ => unreachable!(),
    }

    writer.finish()
}

#[test]
fn code_block_style_detects_high_throughput() {
    let style = CodeBlockStyle::HIGH_THROUGHPUT;
    assert!(style.high_throughput());

    let style = CodeBlockStyle::default();
    assert!(!style.high_throughput());
}

#[test]
fn coding_pass_count_round_trips() {
    for num_passes in [1u8, 2, 3, 4, 5, 6, 19, 37, 38, 100, 164] {
        let data = encode_num_passes(num_passes);
        let mut reader = BitCursor::new(&data);

        assert_eq!(decode_num_coding_passes(&mut reader), Some(num_passes));
    }
}

#[test]
fn first_cleanup_folds_placeholder_passes() {
    let mut writer = StuffedBitWriter::new();
    writer.push_bit(0);
    writer.push_bits(5, 5);
    let mut block = code_block(2);
    let mut segments = Vec::new();

    parse_packet(writer, 4, &mut block, &mut segments).unwrap();

    assert_eq!(block.passes_announced, 4);
    assert_eq!(block.first_filled_cleanup, Some(3));
    assert_eq!(block.decoded_set, Some(0));
    assert_eq!(block.zero_bit_planes, 3);
    assert_eq!(block.passes_to_decode, 1);
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].segment_index, 0);
    assert_eq!(segments[0].pass_count, 4);
    assert_eq!(segments[0].byte_count, 5);
    assert_eq!(block.lblock, 3);
}

#[test]
fn placeholder_only_contribution_is_accepted() {
    let mut writer = StuffedBitWriter::new();
    writer.push_bit(0);
    writer.push_bits(0, 4);
    let mut block = code_block(2);
    let mut segments = Vec::new();

    parse_packet(writer, 3, &mut block, &mut segments).unwrap();

    assert_eq!(block.passes_announced, 3);
    assert_eq!(block.first_filled_cleanup, None);
    assert_eq!(block.decoded_set, None);
    assert_eq!(block.zero_bit_planes, 2);
    assert_eq!(block.passes_to_decode, 0);
    assert!(segments.is_empty());
}

#[test]
fn first_cleanup_after_an_earlier_placeholder_packet_is_selected() {
    let mut placeholder = StuffedBitWriter::new();
    placeholder.push_bit(0);
    placeholder.push_bits(0, 4);
    let mut block = code_block(2);
    let mut segments = Vec::new();
    parse_packet(placeholder, 3, &mut block, &mut segments).unwrap();

    let mut cleanup = StuffedBitWriter::new();
    cleanup.push_bit(0);
    cleanup.push_bits(5, 3);
    cleanup.push_bits(7, 4);
    parse_packet(cleanup, 3, &mut block, &mut segments).unwrap();

    assert_eq!(block.passes_announced, 6);
    assert_eq!(block.first_filled_cleanup, Some(3));
    assert_eq!(block.decoded_set, Some(0));
    assert_eq!(block.zero_bit_planes, 3);
    assert_eq!(block.passes_to_decode, 3);
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].segment_index, 0);
    assert_eq!(segments[0].byte_count, 5);
    assert_eq!(segments[1].segment_index, 1);
    assert_eq!(segments[1].pass_count, 2);
    assert_eq!(segments[1].byte_count, 7);
}

#[test]
fn first_cleanup_reads_refinement_segment() {
    let mut writer = StuffedBitWriter::new();
    writer.push_bits(0b110, 3);
    writer.push_bits(9, 5);
    writer.push_bits(17, 6);
    let mut block = code_block(1);
    let mut segments = Vec::new();

    parse_packet(writer, 3, &mut block, &mut segments).unwrap();

    assert_eq!(block.passes_to_decode, 3);
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].byte_count, 9);
    assert_eq!(segments[1].pass_count, 2);
    assert_eq!(segments[1].byte_count, 17);
    assert_eq!(block.lblock, 5);
}

#[test]
fn later_non_empty_ht_set_replaces_the_selected_set() {
    let mut first = StuffedBitWriter::new();
    first.push_bit(0);
    first.push_bits(5, 3);
    first.push_bits(7, 4);
    let mut block = code_block(1);
    let mut segments = Vec::new();
    parse_packet(first, 3, &mut block, &mut segments).unwrap();

    let mut second = StuffedBitWriter::new();
    second.push_bit(0);
    second.push_bits(6, 3);
    second.push_bits(8, 4);
    parse_packet(second, 3, &mut block, &mut segments).unwrap();

    assert_eq!(block.passes_announced, 6);
    assert_eq!(block.decoded_set, Some(1));
    assert_eq!(block.zero_bit_planes, 2);
    assert_eq!(block.passes_to_decode, 3);
    assert_eq!(segments.len(), 4);
    assert_eq!(segments[2].segment_index, 2);
    assert_eq!(segments[2].byte_count, 6);
    assert_eq!(segments[3].segment_index, 3);
    assert_eq!(segments[3].byte_count, 8);
}

#[test]
fn empty_later_ht_set_preserves_the_selected_set() {
    let mut first = StuffedBitWriter::new();
    first.push_bit(0);
    first.push_bits(5, 3);
    first.push_bits(7, 4);
    let mut block = code_block(1);
    let mut segments = Vec::new();
    parse_packet(first, 3, &mut block, &mut segments).unwrap();

    let mut empty = StuffedBitWriter::new();
    empty.push_bit(0);
    empty.push_bits(0, 3);
    empty.push_bits(0, 4);
    parse_packet(empty, 3, &mut block, &mut segments).unwrap();

    assert_eq!(block.passes_announced, 6);
    assert_eq!(block.decoded_set, Some(0));
    assert_eq!(block.zero_bit_planes, 1);
    assert_eq!(block.passes_to_decode, 3);
    assert_eq!(segments.len(), 2);
}

#[test]
fn refinement_segment_may_be_split_across_packets() {
    let mut cleanup = StuffedBitWriter::new();
    cleanup.push_bit(0);
    cleanup.push_bits(5, 3);
    let mut block = code_block(1);
    let mut segments = Vec::new();
    parse_packet(cleanup, 1, &mut block, &mut segments).unwrap();

    let mut sigprop = StuffedBitWriter::new();
    sigprop.push_bit(0);
    sigprop.push_bits(3, 3);
    parse_packet(sigprop, 1, &mut block, &mut segments).unwrap();

    let mut magref = StuffedBitWriter::new();
    magref.push_bit(0);
    magref.push_bits(4, 3);
    parse_packet(magref, 1, &mut block, &mut segments).unwrap();

    assert_eq!(block.passes_to_decode, 3);
    assert_eq!(segments.len(), 3);
    assert_eq!(segments[1].segment_index, 1);
    assert_eq!(segments[1].pass_count, 1);
    assert_eq!(segments[1].byte_count, 3);
    assert_eq!(segments[2].segment_index, 1);
    assert_eq!(segments[2].pass_count, 1);
    assert_eq!(segments[2].byte_count, 4);
}
