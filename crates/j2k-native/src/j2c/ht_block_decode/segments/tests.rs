// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::j2c::build::{LayerRecord, SegmentShareRecord};
use crate::j2c::decode::DecodeAllocationBudget;
use crate::tiles::Rect;

#[test]
fn collector_uses_the_selected_non_empty_ht_set() {
    let block = CodeBlockRecord {
        area: Rect::with_size(0, 0, 1, 1),
        column: 0,
        row: 0,
        layers: 0..1,
        included: true,
        zero_bit_planes: 2,
        passes_to_decode: 3,
        passes_announced: 6,
        first_filled_cleanup: Some(0),
        decoded_set: Some(1),
        block_coder: Some(crate::measures::BlockCoder::HighThroughput),
        lblock: 3,
        contributing_layers: 1,
    };
    let mut records = TileRecords::default();
    records
        .layers
        .push(LayerRecord::with_segments(0..4).expect("test segment range"));
    records.segment_shares.extend([
        SegmentShareRecord {
            segment_index: 0,
            pass_count: 1,
            byte_count: 1,
            bytes: &[0x10],
        },
        SegmentShareRecord {
            segment_index: 1,
            pass_count: 2,
            byte_count: 1,
            bytes: &[0x20],
        },
        SegmentShareRecord {
            segment_index: 2,
            pass_count: 1,
            byte_count: 2,
            bytes: &[0x30, 0x31],
        },
        SegmentShareRecord {
            segment_index: 3,
            pass_count: 2,
            byte_count: 1,
            bytes: &[0x40],
        },
    ]);

    let mut selected = Vec::new();
    visit_code_block_segments(&block, &records, |kind, data| {
        selected.push((kind, data));
        Ok(())
    })
    .unwrap();

    assert_eq!(
        selected,
        [
            (HtCodeBlockSegmentKind::Cleanup, &[0x30, 0x31][..]),
            (HtCodeBlockSegmentKind::Refinement, &[0x40][..]),
        ]
    );
}

fn fragmented_refinement_block() -> (CodeBlockRecord, TileRecords<'static>) {
    let block = CodeBlockRecord {
        area: Rect::with_size(0, 0, 1, 1),
        column: 0,
        row: 0,
        layers: 0..2,
        included: true,
        zero_bit_planes: 1,
        passes_to_decode: 3,
        passes_announced: 3,
        first_filled_cleanup: Some(0),
        decoded_set: Some(0),
        block_coder: Some(crate::measures::BlockCoder::HighThroughput),
        lblock: 3,
        contributing_layers: 2,
    };
    let mut records = TileRecords::default();
    records.layers.extend([
        LayerRecord::with_segments(0..2).expect("test segment range"),
        LayerRecord::with_segments(2..3).expect("test segment range"),
    ]);
    records.segment_shares.extend([
        SegmentShareRecord {
            segment_index: 0,
            pass_count: 1,
            byte_count: 2,
            bytes: &[0x10, 0x11],
        },
        SegmentShareRecord {
            segment_index: 1,
            pass_count: 1,
            byte_count: 1,
            bytes: &[0x20],
        },
        SegmentShareRecord {
            segment_index: 1,
            pass_count: 1,
            byte_count: 2,
            bytes: &[0x21, 0x22],
        },
    ]);
    (block, records)
}

#[test]
fn referenced_collector_visits_refinement_fragments_in_packet_order() {
    let (block, storage) = fragmented_refinement_block();
    let mut selected = Vec::new();

    visit_code_block_segments(&block, &storage, |kind, data| {
        selected.push((kind, data));
        Ok(())
    })
    .unwrap();

    assert_eq!(
        selected,
        [
            (HtCodeBlockSegmentKind::Cleanup, &[0x10, 0x11][..]),
            (HtCodeBlockSegmentKind::Refinement, &[0x20][..]),
            (HtCodeBlockSegmentKind::Refinement, &[0x21, 0x22][..]),
        ]
    );
}

#[test]
fn owned_collector_concatenates_refinement_fragments_in_packet_order() {
    let (block, storage) = fragmented_refinement_block();
    let mut budget = DecodeAllocationBudget::for_storage(&storage).unwrap();

    let selected = collect_code_block_data(&block, &storage, &mut budget).unwrap();

    assert_eq!(selected.lengths.cleanup, 2);
    assert_eq!(selected.lengths.refinement, 3);
    assert_eq!(selected.bytes, [0x10, 0x11, 0x20, 0x21, 0x22]);
}
