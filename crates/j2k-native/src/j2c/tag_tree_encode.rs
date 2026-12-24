// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tag tree encoder for packet headers (T.800 B.10.2).

use super::encode::allocation::{BudgetedVec, EncodeAllocationLedger};
use super::tag_tree::{Shape, TagTreeNode};
use crate::writer::FallibleBitSink;
use crate::{EncodeError, EncodeResult};

#[derive(Debug, Clone, Copy)]
struct Node {
    value: u32,
    /// What the decoder knows about `value` from the bits written so far.
    sent: TagTreeNode,
}

/// Writes the values of a tag tree's leaves a threshold at a time.
#[derive(Debug)]
pub(crate) struct TagTreeEncoder<'a> {
    shape: Shape,
    nodes: BudgetedVec<'a, Node>,
}

impl<'a> TagTreeEncoder<'a> {
    /// A tree of `width` by `height` leaves, all zero. A tree without leaves
    /// is allowed.
    pub(crate) fn try_new(
        width: u32,
        height: u32,
        allocations: &'a EncodeAllocationLedger,
    ) -> EncodeResult<Self> {
        let shape = Shape { width, height };
        let count = match (width, height) {
            (0, 0) => 0,
            (0, _) | (_, 0) => {
                return Err(EncodeError::InvalidInput {
                    what: "tag-tree dimensions must both be zero or both be nonzero",
                })
            }
            _ => shape.node_count().ok_or(EncodeError::ArithmeticOverflow {
                what: "tag-tree node count",
            })?,
        };
        let mut nodes =
            allocations.try_vec_with_capacity(count, "tag-tree node capacity exhausted")?;
        for _ in 0..count {
            nodes.try_push(Node {
                value: 0,
                sent: TagTreeNode::default(),
            })?;
        }
        Ok(Self { shape, nodes })
    }

    /// Give the leaves their values, in raster order, and every node above
    /// them the smallest value below it.
    pub(crate) fn set_leaves(
        &mut self,
        values: impl ExactSizeIterator<Item = u32>,
    ) -> EncodeResult<()> {
        let nodes = self.nodes.as_mut_slice();
        let leaves = self.shape.width as usize * self.shape.height as usize;
        if values.len() != leaves {
            return Err(EncodeError::InvalidInput {
                what: "tag-tree leaf count differs from its grid",
            });
        }
        // The leaves are the last level.
        let mut level_start = nodes.len() - leaves;
        for (leaf, value) in nodes[level_start..].iter_mut().zip(values) {
            leaf.value = value;
        }
        if leaves == 0 {
            return Ok(());
        }
        for halvings in 1..self.shape.levels() {
            let child_width = self.shape.level_size(halvings - 1).0;
            let (width, height) = self.shape.level_size(halvings);
            let (above, children) = nodes.split_at_mut(level_start);
            level_start -= width * height;
            let parents = &mut above[level_start..];
            for parent in &mut *parents {
                parent.value = u32::MAX;
            }
            let child_rows = children.chunks(child_width);
            let child_count = self.shape.level_size(halvings - 1).1;
            for (y, row) in child_rows.take(child_count).enumerate() {
                let parents = &mut parents[y / 2 * width..][..width];
                for (parent, pair) in parents.iter_mut().zip(row.chunks(2)) {
                    for child in pair {
                        parent.value = parent.value.min(child.value);
                    }
                }
            }
        }
        Ok(())
    }

    /// Write the bits a decoder needs to tell whether the value of leaf
    /// (`x`, `y`) is below `threshold`, except those written before.
    pub(crate) fn encode(
        &mut self,
        x: u32,
        y: u32,
        threshold: u32,
        writer: &mut impl FallibleBitSink,
    ) -> EncodeResult<()> {
        if x >= self.shape.width || y >= self.shape.height {
            return Err(EncodeError::InvalidInput {
                what: "tag-tree encode coordinate is out of range",
            });
        }
        let nodes = self.nodes.as_mut_slice();
        let mut minimum = 0;
        for index in self.shape.path(x, y) {
            let Node { value, sent } = &mut nodes[index];
            sent.current = sent.current.max(minimum);
            while !sent.fixed && sent.current < threshold {
                if *value > sent.current {
                    writer.try_put_bit(0)?;
                    sent.current += 1;
                } else {
                    writer.try_put_bit(1)?;
                    sent.fixed = true;
                }
            }
            minimum = sent.current;
            if minimum >= threshold {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::j2c::encode::allocation::EncodeAllocationLedger;
    use crate::j2c::tag_tree::TagTree;
    use crate::reader::BitCursor;
    use crate::writer::CheckedBitWriter;
    use alloc::vec::Vec;

    fn checked_writer(allocations: &EncodeAllocationLedger) -> CheckedBitWriter<'_> {
        CheckedBitWriter::try_with_capacity(allocations, 64 * 1024, "test tag-tree header")
            .expect("checked tag-tree writer")
    }

    #[test]
    fn test_single_value() {
        let allocations = EncodeAllocationLedger::new(0).expect("test allocation ledger");
        let mut tree = TagTreeEncoder::try_new(1, 1, &allocations).expect("valid tree");
        tree.set_leaves(core::iter::once(3)).expect("valid leaves");

        let mut writer = checked_writer(&allocations);
        tree.encode(0, 0, 4, &mut writer).expect("encode tree");
        let data = writer.try_finish().expect("finish tag-tree header");
        // A 0 for each value that is too low, then a 1.
        assert_eq!(data.as_slice(), &[0b0001_0000]);
    }

    #[test]
    fn test_2x2_tree() {
        assert_values_round_trip(2, 2, &[0, 1, 2, 3]);
    }

    #[test]
    fn test_new_tree_dimensions() {
        let allocations = EncodeAllocationLedger::new(0).expect("test allocation ledger");
        let tree = TagTreeEncoder::try_new(4, 4, &allocations).expect("valid tree");
        // With 4, 2 and 1 nodes to a side.
        assert_eq!(tree.shape.levels(), 3);
        // 16 + 4 + 1 = 21 nodes
        assert_eq!(tree.nodes.len(), 21);
    }

    #[test]
    fn one_row_odd_width_tree_sets_all_leaf_values() {
        assert_values_round_trip(31, 1, &(0..31).collect::<Vec<_>>());
    }

    #[test]
    fn one_column_odd_height_tree_sets_all_leaf_values() {
        assert_values_round_trip(1, 31, &(0..31).collect::<Vec<_>>());
    }

    #[test]
    fn varied_8x8_values_round_trip_against_decoder_tag_tree() {
        let values = [
            2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 2, 3, 2, 1, 1, 1, 1, 2, 3, 2, 2, 1,
            1, 1, 1, 2, 3, 2, 2, 1, 1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 2,
            2, 2, 2, 1, 1, 1,
        ];
        assert_values_round_trip(8, 8, &values);
    }

    fn assert_values_round_trip(width: u32, height: u32, values: &[u32]) {
        assert_eq!(values.len(), usize::try_from(width * height).unwrap());
        let allocations = EncodeAllocationLedger::new(0).expect("test allocation ledger");
        let mut encoder = TagTreeEncoder::try_new(width, height, &allocations).expect("valid tree");
        encoder
            .set_leaves(values.iter().copied())
            .expect("valid leaves");

        let mut writer = checked_writer(&allocations);
        for (idx, value) in values.iter().copied().enumerate() {
            let index = u32::try_from(idx).expect("test tag-tree index fits u32");
            encoder
                .encode(index % width, index / width, value + 1, &mut writer)
                .expect("encode tree");
        }
        let bytes = writer.try_finish().expect("finish tag-tree header");

        let mut nodes = Vec::<TagTreeNode>::new();
        let mut decoder = TagTree::new(width, height, &mut nodes);
        let mut reader = BitCursor::new(&bytes);
        for (idx, expected) in values.iter().copied().enumerate() {
            let index = u32::try_from(idx).expect("test tag-tree index fits u32");
            let actual = decoder
                .read(
                    index % width,
                    index / width,
                    &mut reader,
                    u32::MAX,
                    &mut nodes,
                )
                .expect("tag tree decode");
            assert_eq!(actual, expected, "index {idx}");
        }
    }
}
