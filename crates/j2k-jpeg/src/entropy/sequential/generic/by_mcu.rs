// SPDX-License-Identifier: MIT OR Apache-2.0

//! MCU-row kernel that entropy-decodes an MCU at a time, for dense scans of
//! three components in output order whose second and third are coded 1x1:
//! 4:4:4, 4:2:2, 4:4:0 and 4:2:0.
//!
//! [`decode_mcu`] decodes or skips each block as the block-by-block kernels
//! in [`super::row`], [`super::scaled`] and [`super::luma`] do, so a row
//! decoded here deposits the blocks they deposit, including those of an MCU
//! that fails part-way.

use super::super::deposit::{
    assert_stripe_deposit_capacity, deposit_block_1x1, deposit_block_2x2, deposit_block_4x4,
    idct_deposit_fast_tile_block, FastTile420Components, PlaneBlockTarget,
};
use super::super::StripeBuffer;
use super::row::{McuRowContext, McuRowState};
use crate::backend::Backend;
use crate::entropy::block::{
    decode_mcu, BlockActivity, BlockTables, CoefficientBlock, McuFailure, MCU_DECODE,
};
use crate::error::JpegError;
use crate::idct::idct_islow_dc_only_pixel;
use crate::internal::bit_reader::BitReader;

#[cfg(test)]
std::thread_local! {
    /// Rows [`decode_mcu_row_by_mcu`] has decoded on this thread.
    static ROWS_BY_MCU: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Scan bytes per coded block from which a row that skips some of its MCU
/// columns decodes an MCU at a time. Skipping gains the most from the loop
/// the blocks of an MCU share, so such rows take sparser scans than rows
/// that decode every MCU.
const PARTIAL_ROW_MIN_BYTES_PER_BLOCK: u64 = 3;

/// Scan bytes per coded block from which a row of whole 4:2:0 MCUs, six
/// blocks each, decodes an MCU at a time.
const WHOLE_ROW_MIN_BYTES_PER_BLOCK_OF_SIX: u64 = 5;

/// Scan bytes per coded block from which a row of whole MCUs of three or
/// four blocks decodes an MCU at a time. Their block-by-block kernels keep
/// less state than the 4:2:0 ones and more of their blocks are chroma, so
/// the MCU decoder pays off later.
const WHOLE_ROW_MIN_BYTES_PER_BLOCK: u64 = 9;

/// Whether a row of `context`'s scan may decode an MCU at a time:
/// [`decode_mcu`] is built and the scan holds the fewest bytes per MCU that
/// any shape decodes by MCU from. The row wrappers test this before their
/// dense entries, so a sparse scan pays one comparison per row.
#[expect(
    clippy::inline_always,
    reason = "one comparison per row ahead of an out-of-line call"
)]
#[inline(always)]
pub(super) fn may_decode_by_mcu(context: &McuRowContext<'_>, state: &McuRowState<'_, '_>) -> bool {
    MCU_DECODE
        && context
            .columns
            .codes_at_least(state.br.input().len(), 3 * PARTIAL_ROW_MIN_BYTES_PER_BLOCK)
}

/// The tables of `context`'s scan in the form [`decode_mcu`] takes, when it
/// serves them and the scan of MCUs of `blocks` blocks is dense enough for a
/// row to decode an MCU at a time; `None` when a block-by-block kernel should
/// decode the row.
pub(super) fn dense_scan_tables<'a, const N: usize>(
    context: &McuRowContext<'a>,
    state: &McuRowState<'_, '_>,
    blocks: u64,
) -> Option<[BlockTables<'a, N>; 3]> {
    let bytes_per_block = match (context.columns.is_whole_row(), blocks) {
        (false, _) => PARTIAL_ROW_MIN_BYTES_PER_BLOCK,
        (true, 6) => WHOLE_ROW_MIN_BYTES_PER_BLOCK_OF_SIX,
        (true, _) => WHOLE_ROW_MIN_BYTES_PER_BLOCK,
    };
    let bytes_per_mcu = blocks * bytes_per_block;
    if !context
        .columns
        .codes_at_least(state.br.input().len(), bytes_per_mcu)
    {
        return None;
    }
    // A scan whose tables do not resolve is the block-by-block kernel's to
    // report.
    FastTile420Components::<N>::resolve(context.plan, context.wide_huffman)
        .ok()?
        .mcu_tables()
}

/// Decode MCU row `mcu_y` into `stripe` with one [`decode_mcu`] call per MCU
/// of `B` blocks, the first `LUMA` of them luma in `luma.0` columns and
/// `luma.1` rows.
///
/// Luma blocks are deposited at `LUMA_SIZE` and chroma blocks at
/// `CHROMA_SIZE`: 8 is the full-size transform, 4 and 2 the reduced ones, and
/// 1 the DC coefficient alone, whose block has its AC coefficients skipped. A
/// `CHROMA_SIZE` of 0 skips the chroma blocks and leaves their planes as they
/// were, for luma-only output. MCUs outside the decoded columns are skipped,
/// as are the blocks of a region decode that lie outside its rectangle.
pub(super) fn decode_mcu_row_by_mcu<
    const N: usize,
    const B: usize,
    const LUMA: usize,
    const LUMA_SIZE: u32,
    const CHROMA_SIZE: u32,
>(
    tables: &[BlockTables<'_, N>; 3],
    (luma_h, luma_v): (u32, u32),
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Result<(), JpegError> {
    #[cfg(test)]
    ROWS_BY_MCU.set(ROWS_BY_MCU.get() + 1);
    let columns = context.columns;
    let stripe_mcus = columns.stripe_mcus_per_row;
    assert_stripe_deposit_capacity(stripe, 0, luma_h, luma_v, stripe_mcus, LUMA_SIZE, 0);
    if CHROMA_SIZE != 0 {
        assert_stripe_deposit_capacity(stripe, 1, 1, 1, stripe_mcus, CHROMA_SIZE, 0);
        assert_stripe_deposit_capacity(stripe, 2, 1, 1, stripe_mcus, CHROMA_SIZE, 0);
    }
    let dc = state
        .prev_dc
        .first_chunk_mut()
        .ok_or(JpegError::InternalInvariant {
            reason: "MCU row decode requires three DC predictors",
        })?;
    let mut blocks: [CoefficientBlock; B] = core::array::from_fn(|_| CoefficientBlock::default());
    let mut activities = [BlockActivity::DcOnly; B];

    for mx in 0..columns.mcus_per_row {
        if state
            .restart
            .begin_mcu(state.br, columns.mcu_position(mx, mcu_y))?
        {
            *dc = [0; 3];
        }
        if !columns.contains(mx) {
            decode_mcu::<N, B, LUMA, false, false>(
                state.br,
                tables,
                dc,
                &mut blocks,
                &mut activities,
            )
            .map_err(|failure| failure.error)?;
            state.restart.end_mcu();
            continue;
        }

        let decoded = decode_mcu_with_ac::<N, B, LUMA>(
            (LUMA_SIZE != 1, CHROMA_SIZE > 1),
            state.br,
            tables,
            dc,
            &mut blocks,
            &mut activities,
        );
        // Blocks that decoded before an error are still deposited, as a
        // block-by-block kernel has done by then.
        let decoded_blocks = match &decoded {
            Ok(()) => B,
            Err(failure) => failure.decoded_blocks,
        };
        deposit_mcu::<B, LUMA, LUMA_SIZE, CHROMA_SIZE>(
            (&blocks, &activities, decoded_blocks),
            (luma_h, luma_v),
            context,
            (mx, mcu_y),
            state.pixels,
            stripe,
        );
        decoded.map_err(|failure| failure.error)?;

        state.restart.end_mcu();
    }

    Ok(())
}

/// Deposit the first `decoded.2` blocks of the MCU at column `mx` of row
/// `mcu_y` that `context`'s output rectangle shows: luma blocks in `luma.0`
/// columns and `luma.1` rows at `LUMA_SIZE`, then one block of each chroma
/// plane at `CHROMA_SIZE` unless that is 0.
fn deposit_mcu<const B: usize, const LUMA: usize, const LUMA_SIZE: u32, const CHROMA_SIZE: u32>(
    (blocks, activities, decoded_blocks): (&[CoefficientBlock; B], &[BlockActivity; B], usize),
    (luma_h, luma_v): (u32, u32),
    context: &McuRowContext<'_>,
    (mx, mcu_y): (u32, u32),
    pixels: &mut [u8; 64],
    stripe: &mut StripeBuffer,
) {
    let backend = context.backend;
    let whole_image = context.full_output_rect;
    let rect = context.output_rect;
    // A luma block covers `LUMA_SIZE` output pixels each way, a chroma block
    // the whole MCU.
    let is_visible = |x: u32, y: u32, width: u32, height: u32| {
        whole_image
            || (x < rect.x + rect.w
                && x + width > rect.x
                && y < rect.y + rect.h
                && y + height > rect.y)
    };
    let mcu_width = luma_h * LUMA_SIZE;
    let mcu_height = luma_v * LUMA_SIZE;
    let mcu_left = mx * mcu_width;
    let mcu_top = mcu_y * mcu_height;
    let local_mx = context.columns.local(mx);
    let mut index = 0;
    for vy in 0..luma_v {
        for vx in 0..luma_h {
            let (x, y) = (mcu_left + vx * LUMA_SIZE, mcu_top + vy * LUMA_SIZE);
            if index < decoded_blocks && is_visible(x, y, LUMA_SIZE, LUMA_SIZE) {
                deposit_decoded_block::<LUMA_SIZE>(
                    activities[index],
                    &blocks[index],
                    pixels,
                    backend,
                    PlaneBlockTarget {
                        plane: &mut stripe.planes[0],
                        stride: stripe.plane_strides[0],
                        x: (local_mx * luma_h + vx) * LUMA_SIZE,
                        y: vy * LUMA_SIZE,
                    },
                );
            }
            index += 1;
        }
    }
    if CHROMA_SIZE != 0 && is_visible(mcu_left, mcu_top, mcu_width, mcu_height) {
        for (plane, index) in [(1, LUMA), (2, LUMA + 1)] {
            if index < decoded_blocks {
                deposit_decoded_block::<CHROMA_SIZE>(
                    activities[index],
                    &blocks[index],
                    pixels,
                    backend,
                    PlaneBlockTarget {
                        plane: &mut stripe.planes[plane],
                        stride: stripe.plane_strides[plane],
                        x: local_mx * CHROMA_SIZE,
                        y: 0,
                    },
                );
            }
        }
    }
}

/// [`decode_mcu`] with the luma and the chroma AC coefficients decoded when
/// the matching flag of `ac` is set and skipped otherwise.
#[expect(
    clippy::inline_always,
    reason = "selects one out-of-line MCU decoder from flags its callers know at compile time"
)]
#[inline(always)]
fn decode_mcu_with_ac<const N: usize, const B: usize, const LUMA: usize>(
    ac: (bool, bool),
    br: &mut BitReader<'_>,
    tables: &[BlockTables<'_, N>; 3],
    prev_dc: &mut [i32; 3],
    blocks: &mut [CoefficientBlock; B],
    activities: &mut [BlockActivity; B],
) -> Result<(), McuFailure> {
    match ac {
        (true, true) => {
            decode_mcu::<N, B, LUMA, true, true>(br, tables, prev_dc, blocks, activities)
        }
        (true, false) => {
            decode_mcu::<N, B, LUMA, true, false>(br, tables, prev_dc, blocks, activities)
        }
        (false, true) => {
            decode_mcu::<N, B, LUMA, false, true>(br, tables, prev_dc, blocks, activities)
        }
        (false, false) => {
            decode_mcu::<N, B, LUMA, false, false>(br, tables, prev_dc, blocks, activities)
        }
    }
}

/// Deposit the `SIZE`x`SIZE` IDCT of a decoded `block` at `target`: 8 is the
/// full-size transform and 1 the DC coefficient alone.
fn deposit_decoded_block<const SIZE: u32>(
    activity: BlockActivity,
    block: &CoefficientBlock,
    pixels: &mut [u8; 64],
    backend: Backend,
    target: PlaneBlockTarget<'_>,
) {
    if SIZE == 8 {
        return idct_deposit_fast_tile_block(activity, backend, block, pixels, target);
    }
    let PlaneBlockTarget {
        plane,
        stride,
        x,
        y,
    } = target;
    if SIZE == 1 || activity == BlockActivity::DcOnly {
        let pixel = idct_islow_dc_only_pixel(block.dc_coeff());
        match SIZE {
            4 => deposit_block_4x4(plane, stride, x, y, &[pixel; 16]),
            2 => deposit_block_2x2(plane, stride, x, y, [pixel; 4]),
            _ => deposit_block_1x1(plane, stride, x, y, pixel),
        }
    } else if SIZE == 4 {
        let mut reduced = [0u8; 16];
        backend.idct_4x4(block.coefficients(), &mut reduced);
        deposit_block_4x4(plane, stride, x, y, &reduced);
    } else {
        let mut reduced = [0u8; 4];
        backend.idct_2x2(block.coefficients(), &mut reduced);
        deposit_block_2x2(plane, stride, x, y, reduced);
    }
}

#[cfg(test)]
mod tests;
