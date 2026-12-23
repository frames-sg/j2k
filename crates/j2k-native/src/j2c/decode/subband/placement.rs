// SPDX-License-Identifier: MIT OR Apache-2.0

//! Where a decoded code-block's samples land in its sub-band's storage.

use alloc::vec::Vec;
use core::ops::Range;

use crate::error::{DecodingError, Result, ValidationError};
use crate::j2c::decode::DecodeAllocationBudget;
use crate::tiles::Rect;

/// The part of a code-block that its sub-band stores.
///
/// Region decode stores only the window of each sub-band that the IDWT reads,
/// so a code-block on the edge of that window keeps only some of its rows and
/// columns. `source_*` is the first kept sample inside the code-block, and
/// `target_*` is where it lands in the stored rectangle. Every other decode
/// stores whole code-blocks, with zero source offsets and the full size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockPlacement {
    pub(crate) source_x: u32,
    pub(crate) source_y: u32,
    pub(crate) target_x: u32,
    pub(crate) target_y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

impl BlockPlacement {
    /// Place `code_block` in a sub-band that stores `stored`.
    pub(crate) fn new(code_block: Rect, stored: Rect) -> Self {
        let x0 = code_block.x.start().max(stored.x.start());
        let y0 = code_block.y.start().max(stored.y.start());
        let x1 = code_block.x.end().min(stored.x.end());
        let y1 = code_block.y.end().min(stored.y.end());
        if x0 >= x1 || y0 >= y1 {
            return Self::whole(0, 0, 0, 0);
        }
        Self {
            source_x: x0 - code_block.x.start(),
            source_y: y0 - code_block.y.start(),
            target_x: x0 - stored.x.start(),
            target_y: y0 - stored.y.start(),
            width: x1 - x0,
            height: y1 - y0,
        }
    }

    /// A whole `width` x `height` code-block stored at `target`.
    pub(crate) fn whole(target_x: u32, target_y: u32, width: u32, height: u32) -> Self {
        Self {
            source_x: 0,
            source_y: 0,
            target_x,
            target_y,
            width,
            height,
        }
    }

    /// Whether the whole `width` x `height` code-block is stored.
    pub(crate) fn is_whole(self, width: u32, height: u32) -> bool {
        self.source_x == 0 && self.source_y == 0 && self.width == width && self.height == height
    }

    /// Where a whole `width` x `height` code-block lands, for writers that
    /// store whole code-blocks only.
    pub(crate) fn whole_target(self, width: u32, height: u32) -> Result<(u32, u32)> {
        if self.is_whole(width, height) {
            Ok((self.target_x, self.target_y))
        } else {
            Err(DecodingError::CodeBlockDecodeFailure.into())
        }
    }

    /// Index of the first kept sample in a row-major `stride`-wide store.
    pub(crate) fn target_index(self, stride: usize) -> Result<usize> {
        (self.target_y as usize)
            .checked_mul(stride)
            .and_then(|offset| offset.checked_add(self.target_x as usize))
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    /// Check that the kept samples fit a `block_width` x `block_height`
    /// code-block and a `stored_width` x `stored_height` store.
    #[cfg_attr(
        not(any(test, feature = "parallel")),
        expect(dead_code, reason = "only the parallel writers validate placements")
    )]
    pub(crate) fn validate(
        self,
        block_width: u32,
        block_height: u32,
        stored_width: u32,
        stored_height: u32,
    ) -> Result<()> {
        let fits = |offset: u32, len: u32, bound: u32| {
            offset.checked_add(len).is_some_and(|end| end <= bound)
        };
        if fits(self.source_x, self.width, block_width)
            && fits(self.source_y, self.height, block_height)
            && fits(self.target_x, self.width, stored_width)
            && fits(self.target_y, self.height, stored_height)
        {
            Ok(())
        } else {
            Err(DecodingError::CodeBlockDecodeFailure.into())
        }
    }

    /// Copy the kept rows of `rows` into `store`, whose rows are `stride`
    /// samples apart. Each item of `rows` is one row of the code-block.
    pub(crate) fn store_rows<'r, S: 'r, T>(
        self,
        rows: impl Iterator<Item = &'r [S]>,
        store: &mut [T],
        stride: usize,
        mut write_row: impl FnMut(&[S], &mut [T]),
    ) -> Result<()> {
        let kept = self.kept_rows();
        for (index, row) in rows.enumerate().skip(kept.start).take(kept.len()) {
            self.store_row((index, row), store, stride, &mut write_row)?;
        }
        Ok(())
    }

    /// The rows of the code-block that are stored.
    pub(crate) fn kept_rows(self) -> Range<usize> {
        let first = self.source_y as usize;
        first..first + self.height as usize
    }

    /// Copy row `index` of the code-block, one of [`Self::kept_rows`], to its
    /// place in `store`.
    pub(crate) fn store_row<S, T>(
        self,
        (index, row): (usize, &[S]),
        store: &mut [T],
        stride: usize,
        write_row: impl FnOnce(&[S], &mut [T]),
    ) -> Result<()> {
        let width = self.width as usize;
        let start = index
            .checked_sub(self.source_y as usize)
            .and_then(|row| row.checked_mul(stride))
            .and_then(|offset| offset.checked_add(self.target_index(stride).ok()?))
            .ok_or(ValidationError::ImageTooLarge)?;
        let source = row
            .get(self.source_x as usize..)
            .and_then(|row| row.get(..width))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let target = store
            .get_mut(start..)
            .and_then(|row| row.get_mut(..width))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        write_row(source, target);
        Ok(())
    }

    /// Copy the kept samples of a row-major `block_width`-wide code-block.
    pub(crate) fn copy_from_block<T: Copy>(
        self,
        block: &[T],
        block_width: u32,
        store: &mut [T],
        stride: usize,
    ) -> Result<()> {
        if block_width == 0 {
            return Ok(());
        }
        self.store_rows(
            block.chunks_exact(block_width as usize),
            store,
            stride,
            |source, target| target.copy_from_slice(source),
        )
    }
}

/// Zero columns `columns` of the first `rows` rows of a `stride`-wide
/// row-major store.
pub(crate) fn zero_columns(
    store: &mut [f32],
    stride: usize,
    rows: usize,
    columns: Range<usize>,
) -> Result<()> {
    if columns.is_empty() || columns.end > stride {
        return if columns.is_empty() {
            Ok(())
        } else {
            Err(DecodingError::CodeBlockDecodeFailure.into())
        };
    }
    for row in 0..rows {
        let start = row
            .checked_mul(stride)
            .ok_or(ValidationError::ImageTooLarge)?;
        store
            .get_mut(start + columns.start..start + columns.end)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?
            .fill(0.0);
    }
    Ok(())
}

/// Zeroed room for a whole `width` x `height` code-block, for writers that
/// decode straight into strided storage and so cannot drop samples a clipped
/// [`BlockPlacement`] leaves out. Grows `scratch` under `budget` when short.
pub(crate) fn zeroed_block_scratch<'s>(
    scratch: &'s mut Vec<f32>,
    width: u32,
    height: u32,
    budget: &mut DecodeAllocationBudget,
) -> Result<&'s mut [f32]> {
    let len = (width as usize)
        .checked_mul(height as usize)
        .ok_or(ValidationError::ImageTooLarge)?;
    if scratch.len() < len {
        budget.resize_new(scratch, len, 0.0)?;
    }
    let block = &mut scratch[..len];
    block.fill(0.0);
    Ok(block)
}

#[cfg(test)]
mod tests {
    use super::{BlockPlacement, Rect};

    #[test]
    fn a_contained_code_block_is_placed_whole() {
        let placement =
            BlockPlacement::new(Rect::spanning(8..12, 4..8), Rect::spanning(4..16, 2..10));
        assert_eq!(placement, BlockPlacement::whole(4, 2, 4, 4));
        assert!(placement.is_whole(4, 4));
    }

    #[test]
    fn an_edge_code_block_keeps_only_its_stored_samples() {
        let placement = BlockPlacement::new(Rect::spanning(0..4, 0..4), Rect::spanning(1..3, 2..9));
        assert_eq!(
            placement,
            BlockPlacement {
                source_x: 1,
                source_y: 2,
                target_x: 0,
                target_y: 0,
                width: 2,
                height: 2,
            }
        );
        assert!(!placement.is_whole(4, 4));
        assert!(placement.whole_target(4, 4).is_err());

        let block = (0..16).collect::<Vec<i32>>();
        let mut store = vec![-1; 2 * 7];
        placement
            .copy_from_block(&block, 4, &mut store, 2)
            .expect("copy");
        assert_eq!(&store[..4], &[9, 10, 13, 14]);
        assert!(store[4..].iter().all(|&sample| sample == -1));
    }

    #[test]
    fn a_disjoint_code_block_keeps_nothing() {
        let placement = BlockPlacement::new(Rect::spanning(0..4, 0..4), Rect::spanning(4..8, 0..4));
        assert_eq!((placement.width, placement.height), (0, 0));
    }

    #[test]
    fn validation_rejects_samples_outside_the_block_or_store() {
        let placement = BlockPlacement::new(Rect::spanning(0..4, 0..4), Rect::spanning(2..6, 2..6));
        assert!(placement.validate(4, 4, 4, 4).is_ok());
        assert!(placement.validate(3, 4, 4, 4).is_err());
        assert!(placement.validate(4, 4, 1, 4).is_err());
    }
}
