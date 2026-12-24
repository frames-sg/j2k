// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tag trees (T.800 B.10.2): the node order, and the decoder that packet
//! headers fill in.
//!
//! A tag tree codes a two-dimensional array of numbers. Halving the array
//! again and again, with each element the smallest of the up to four below
//! it, ends in a single number. Reading a leaf starts there, and every bit
//! read says something about all leaves below a node.

use alloc::vec::Vec;

use crate::tiles::header::HeaderBits;

/// The leaf array's dimensions, and the node order that follows from them:
/// level by level from the single top node down to the leaves, each level in
/// raster order.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shape {
    pub(super) width: u32,
    pub(super) height: u32,
}

impl Shape {
    /// How often the array is halved to reach a single node, at most 32.
    const fn halvings(self) -> u32 {
        // One halving for each significant bit of the largest coordinate.
        (self.width.saturating_sub(1) | self.height.saturating_sub(1)).bit_width()
    }

    pub(super) const fn levels(self) -> u32 {
        self.halvings() + 1
    }

    /// Width and height after `halvings` halvings, rounding up each time. A
    /// side without leaves counts as one, so that every tree has a top node.
    pub(super) const fn level_size(self, halvings: u32) -> (usize, usize) {
        (
            self.width.saturating_sub(1).unbounded_shr(halvings) as usize + 1,
            self.height.saturating_sub(1).unbounded_shr(halvings) as usize + 1,
        )
    }

    /// Nodes of all levels. An array without leaves keeps a lone top node.
    /// `None` if the number doesn't fit.
    pub(super) fn node_count(self) -> Option<usize> {
        if self.width == 0 || self.height == 0 {
            return Some(1);
        }
        (0..=self.halvings()).try_fold(0_usize, |nodes, halvings| {
            let (width, height) = self.level_size(halvings);
            nodes.checked_add(width.checked_mul(height)?)
        })
    }

    /// Node indices from the top node to leaf (`x`, `y`), which must exist.
    #[inline]
    pub(super) fn path(self, x: u32, y: u32) -> impl Iterator<Item = usize> {
        debug_assert!(x < self.width && y < self.height);
        let mut level_start = 0;
        (0..self.levels()).rev().map(move |halvings| {
            let (width, height) = self.level_size(halvings);
            let (column, row) = (x.unbounded_shr(halvings), y.unbounded_shr(halvings));
            let index = level_start + row as usize * width + column as usize;
            level_start += width * height;
            index
        })
    }
}

/// What the bits seen so far say about one node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TagTreeNode {
    /// The node's value is not below this.
    pub(super) current: u32,
    /// Whether the node's 1 bit was seen, which makes `current` its value.
    pub(super) fixed: bool,
}

/// A tag tree being decoded. Its nodes are a run of a node list that many
/// trees share, so a tree itself is small and `Copy`.
#[derive(Clone, Copy)]
pub(crate) struct TagTree {
    shape: Shape,
    /// Where the tree's nodes start, once it has any.
    start: Option<usize>,
}

impl TagTree {
    /// A tree of `width` by `height` leaves on nodes appended to `nodes`.
    pub(crate) fn new(width: u32, height: u32, nodes: &mut Vec<TagTreeNode>) -> Self {
        let shape = Shape { width, height };
        let count = shape.node_count().unwrap_or(0);
        #[cfg(test)]
        tests::BUILD_VISITS.with(|visits| visits.set(visits.get() + count));
        let start = nodes.len();
        nodes.resize(start + count, TagTreeNode::default());
        Self {
            shape,
            start: Some(start),
        }
    }

    /// A tree that has no nodes until [`Self::place`] gives it some. It can't
    /// be read before that.
    pub(crate) const fn unplaced(width: u32, height: u32) -> Self {
        Self {
            shape: Shape { width, height },
            start: None,
        }
    }

    pub(crate) const fn width(&self) -> u32 {
        self.shape.width
    }

    pub(crate) const fn height(&self) -> u32 {
        self.shape.height
    }

    /// Nodes the tree needs.
    pub(crate) fn node_count(&self) -> usize {
        self.shape.node_count().unwrap_or(usize::MAX)
    }

    /// Put the tree on the `count` nodes from `start`, with nothing read yet.
    /// `count` is [`Self::node_count`], which the caller has at hand. Fails if
    /// `nodes` is too short.
    pub(crate) fn place(
        &mut self,
        start: usize,
        count: usize,
        nodes: &mut [TagTreeNode],
    ) -> Option<()> {
        let end = start.checked_add(count)?;
        nodes.get_mut(start..end)?.fill(TagTreeNode::default());
        self.start = Some(start);
        Some(())
    }

    /// Give up the nodes. The tree keeps its dimensions.
    pub(crate) fn unplace(&mut self) {
        self.start = None;
    }

    /// Read just enough bits to tell whether the value of leaf (`x`, `y`) is
    /// below `threshold`. Returns the value if it is, and otherwise a number
    /// that isn't below `threshold`. `None` if the bits end.
    ///
    /// What the bits say about nodes is kept, so later reads for this and
    /// other leaves only need the bits that are still missing.
    pub(crate) fn read(
        &mut self,
        x: u32,
        y: u32,
        reader: &mut impl HeaderBits,
        threshold: u32,
        nodes: &mut [TagTreeNode],
    ) -> Option<u32> {
        let nodes = nodes.get_mut(self.start?..)?;
        let mut value = 0;
        for index in self.shape.path(x, y) {
            let node = nodes.get_mut(index)?;
            // No node is smaller than the one above it.
            node.current = node.current.max(value);
            while !node.fixed && node.current < threshold {
                if reader.bits(1)? == 1 {
                    node.fixed = true;
                } else {
                    node.current += 1;
                }
            }
            value = node.current;
            if value >= threshold {
                break;
            }
        }
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use crate::{DecodeError, DecodeSettings, DecoderContext, DecodingError, Image};
    use core::cell::Cell;

    std::thread_local! {
        pub(super) static BUILD_VISITS: Cell<usize> = const { Cell::new(0) };
    }

    #[test]
    fn truncated_tall_codestream_bounds_tag_tree_work() {
        let data = [
            255, 79, 255, 81, 0, 47, 0, 0, 0, 0, 0, 16, 0, 0, 90, 21, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 16, 32, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 7, 1, 1, 7, 1, 1, 7, 1, 1, 255, 82,
            0, 12, 0, 0, 0, 4, 0, 2, 0, 0, 38, 1, 255, 92, 0, 17, 66, 32, 82, 80, 5, 80, 5, 80, 71,
            87, 211, 87, 211, 87, 98, 255, 100, 0, 37, 0, 1, 67, 114, 101, 97, 68, 101, 100, 32,
            98, 121, 32, 79, 10, 101, 111, 110, 32, 50, 46, 53, 46, 52, 255, 144, 0, 10, 80, 32,
            101, 46, 53, 46, 52, 255, 144, 0, 10, 0, 0, 0, 0, 0, 41, 0, 1, 255, 147, 139, 186, 199,
            233, 198, 8, 40, 97, 69, 24, 38, 53, 12, 80, 199, 10, 0, 0, 0, 0, 0, 0, 0, 18, 0, 133,
            128, 255, 217,
        ];
        for reduction in 0..=2 {
            let image = Image::new_with_reduction(&data, &DecodeSettings::default(), reduction)
                .expect("valid header");

            let mut context = DecoderContext::default();
            BUILD_VISITS.with(|visits| visits.set(0));
            let result = image.decode_region_components_for_integer_output_with_context(
                (0, 0, 1, 1),
                &mut context,
            );
            assert!(matches!(
                result,
                Err(DecodeError::Decoding(DecodingError::PacketParseFailure(_)))
            ));
            // Even a full tile should require only linear tree construction work,
            // independent of the enclosing square of its highly skewed grid.
            let visits = BUILD_VISITS.with(Cell::get);
            assert!(
                visits < 1_000_000,
                "excessive tag-tree work at reduction {reduction}: {visits} visits"
            );
        }
    }
}
