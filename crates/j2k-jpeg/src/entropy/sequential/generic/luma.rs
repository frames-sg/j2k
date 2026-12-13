// SPDX-License-Identifier: MIT OR Apache-2.0

//! MCU-row kernel for luma-only decodes of YCbCr scans whose chroma
//! components are coded 1x1: 4:4:4, 4:2:2, 4:4:0, 4:2:0, 4:1:1 and the other
//! layouts with full-resolution luma, at full size and at every reduced size.
//!
//! Gray output reads the luma plane alone, so the chroma blocks are
//! entropy-skipped: nothing of them is stored, dequantized, transformed or
//! deposited. Luma blocks are decoded, skipped and deposited exactly as the
//! generic kernel in [`super::row`] would, in the same order.

use super::super::deposit::{
    assert_stripe_deposit_capacity, FastTile420Components, PlaneBlockTarget,
};
use super::super::restart::RestartState;
use super::super::{PreparedDecodePlan, StripeBuffer};
use super::by_mcu::{decode_mcu_row_by_mcu, dense_scan_tables, may_decode_by_mcu};
use super::row::{McuRowContext, McuRowState};
use super::scaled::{decode_or_skip_block, luma_sampling_with_1x1_chroma, BlockScratch};
use crate::color::scaled_sampling::ScaledSampling;
use crate::entropy::block::skip_block;
use crate::error::JpegError;
use crate::info::ColorSpace;
use crate::internal::bit_reader::BitReader;

/// The coded luma shape and IDCT size of a scan the kernel here decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LumaRowKernel {
    /// Coded luma sampling factors: 4:1:1 is 4 by 1.
    h: u32,
    v: u32,
    /// IDCT output size of a luma block: 8 at full size, else 4, 2 or 1.
    block_size: u32,
}

impl LumaRowKernel {
    /// The kernel for a luma-only decode of `plan`'s scan, when it is YCbCr
    /// in one of the shapes above with its components in output order.
    pub(super) fn for_scan(plan: &PreparedDecodePlan, scaled: &ScaledSampling) -> Option<Self> {
        if plan.color_space != ColorSpace::YCbCr {
            return None;
        }
        let (luma_h, luma_v) = luma_sampling_with_1x1_chroma(plan)?;
        let block_size = scaled.component(0).idct_size;
        matches!(block_size, 1 | 2 | 4 | 8).then_some(Self {
            h: u32::from(luma_h),
            v: u32::from(luma_v),
            block_size,
        })
    }
}

/// Decode MCU row `mcu_y` of a scan `kernel` describes into plane 0 of
/// `stripe`. The other planes are left as they were.
pub(super) fn decode_mcu_row_luma<const N: usize>(
    kernel: LumaRowKernel,
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Result<(), JpegError> {
    if may_decode_by_mcu(context, state) {
        if let Some(result) = decode_mcu_row_luma_dense::<N>(kernel, context, state, mcu_y, stripe)
        {
            return result;
        }
    }
    match kernel.block_size {
        8 => decode_mcu_row_luma_size::<N, 8>(kernel, context, state, mcu_y, stripe),
        4 => decode_mcu_row_luma_size::<N, 4>(kernel, context, state, mcu_y, stripe),
        2 => decode_mcu_row_luma_size::<N, 2>(kernel, context, state, mcu_y, stripe),
        1 => decode_mcu_row_luma_size::<N, 1>(kernel, context, state, mcu_y, stripe),
        _ => Err(JpegError::InternalInvariant {
            reason: "luma row kernel selected for an IDCT size it does not decode",
        }),
    }
}

/// The row decoded an MCU at a time, when the scan is dense enough for it;
/// `None` when the kernel below should decode it.
#[inline(never)]
fn decode_mcu_row_luma_dense<const N: usize>(
    kernel: LumaRowKernel,
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Option<Result<(), JpegError>> {
    let luma = (kernel.h, kernel.v);
    macro_rules! by_mcu {
        ($blocks:literal, $luma:literal, $luma_size:literal) => {{
            let tables = dense_scan_tables::<N>(context, state, $blocks)?;
            decode_mcu_row_by_mcu::<N, $blocks, $luma, $luma_size, 0>(
                &tables, luma, context, state, mcu_y, stripe,
            )
        }};
    }
    Some(match (kernel.h * kernel.v, kernel.block_size) {
        (4, 8) => by_mcu!(6, 4, 8),
        (4, 4) => by_mcu!(6, 4, 4),
        (4, 2) => by_mcu!(6, 4, 2),
        (4, 1) => by_mcu!(6, 4, 1),
        (2, 8) => by_mcu!(4, 2, 8),
        (2, 4) => by_mcu!(4, 2, 4),
        (2, 2) => by_mcu!(4, 2, 2),
        (2, 1) => by_mcu!(4, 2, 1),
        (1, 8) => by_mcu!(3, 1, 8),
        (1, 4) => by_mcu!(3, 1, 4),
        (1, 2) => by_mcu!(3, 1, 2),
        (1, 1) => by_mcu!(3, 1, 1),
        _ => return None,
    })
}

fn decode_mcu_row_luma_size<const N: usize, const LUMA_SIZE: u32>(
    kernel: LumaRowKernel,
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Result<(), JpegError> {
    assert_stripe_deposit_capacity(
        stripe,
        0,
        kernel.h,
        kernel.v,
        context.columns.stripe_mcus_per_row,
        LUMA_SIZE,
        0,
    );
    let components = FastTile420Components::<N>::resolve(context.plan, context.wide_huffman)?;
    let dc = state
        .prev_dc
        .first_chunk_mut()
        .ok_or(JpegError::InternalInvariant {
            reason: "luma row decode requires three DC predictors",
        })?;
    // Decode against locals so the bit accumulator and DC predictors live in
    // registers for the whole row. They are written back even when the row
    // fails.
    let mut br = state.br.clone();
    let [mut y_dc, mut cb_dc, mut cr_dc] = *dc;
    let result = decode_mcu_row_luma_local::<N, LUMA_SIZE>(
        kernel,
        context,
        components,
        RowEntropy {
            br: &mut br,
            y_dc: &mut y_dc,
            cb_dc: &mut cb_dc,
            cr_dc: &mut cr_dc,
        },
        RowScratch {
            pixels: &mut *state.pixels,
            restart: &mut *state.restart,
        },
        (mcu_y, stripe),
    );
    *state.br = br;
    *dc = [y_dc, cb_dc, cr_dc];
    result
}

/// The entropy reader and DC predictors a row decodes against.
struct RowEntropy<'a, 'b> {
    br: &'a mut BitReader<'b>,
    y_dc: &'a mut i32,
    cb_dc: &'a mut i32,
    cr_dc: &'a mut i32,
}

/// The row state the kernel keeps behind pointers: the full-size pixel block
/// it decodes into and the restart bookkeeping.
struct RowScratch<'a> {
    pixels: &'a mut [u8; 64],
    restart: &'a mut RestartState,
}

#[expect(
    clippy::inline_always,
    reason = "inlining into the row wrapper is what keeps the local reader out of memory"
)]
#[inline(always)]
fn decode_mcu_row_luma_local<const N: usize, const LUMA_SIZE: u32>(
    kernel: LumaRowKernel,
    context: &McuRowContext<'_>,
    components: FastTile420Components<'_, N>,
    entropy: RowEntropy<'_, '_>,
    scratch: RowScratch<'_>,
    (mcu_y, stripe): (u32, &mut StripeBuffer),
) -> Result<(), JpegError> {
    let RowScratch { pixels, restart } = scratch;
    let RowEntropy {
        br,
        y_dc,
        cb_dc,
        cr_dc,
    } = entropy;
    let LumaRowKernel {
        h: luma_h,
        v: luma_v,
        ..
    } = kernel;
    let backend = context.backend;
    let columns = context.columns;
    let whole_image = context.full_output_rect;
    let rect = context.output_rect;
    // A region decode skips the luma blocks of its MCU columns that lie
    // outside the requested rectangle. A block covers `LUMA_SIZE` output
    // pixels each way.
    let is_visible = |x: u32, y: u32| {
        whole_image
            || (x < rect.x + rect.w
                && x + LUMA_SIZE > rect.x
                && y < rect.y + rect.h
                && y + LUMA_SIZE > rect.y)
    };
    let mut coefficients = [0i16; 64];
    let mcu_top = mcu_y * luma_v * LUMA_SIZE;

    for mx in 0..columns.mcus_per_row {
        if restart.begin_mcu(br, columns.mcu_position(mx, mcu_y))? {
            *y_dc = 0;
            *cb_dc = 0;
            *cr_dc = 0;
        }

        let in_columns = columns.contains(mx);
        let local_mx = columns.local(mx);
        let mcu_left = mx * luma_h * LUMA_SIZE;
        for vy in 0..luma_v {
            for vx in 0..luma_h {
                let visible = is_visible(mcu_left + vx * LUMA_SIZE, mcu_top + vy * LUMA_SIZE);
                decode_or_skip_block::<N, LUMA_SIZE>(
                    in_columns && visible,
                    br,
                    components.y,
                    y_dc,
                    BlockScratch {
                        coefficients: &mut coefficients,
                        pixels: &mut *pixels,
                        backend,
                    },
                    PlaneBlockTarget {
                        plane: &mut stripe.planes[0],
                        stride: stripe.plane_strides[0],
                        x: (local_mx * luma_h + vx) * LUMA_SIZE,
                        y: vy * LUMA_SIZE,
                    },
                )?;
            }
        }
        skip_block(br, components.cb.dc_table, components.cb.ac_table, cb_dc)?;
        skip_block(br, components.cr.dc_table, components.cr.ac_table, cr_dc)?;

        restart.end_mcu();
    }

    Ok(())
}

#[cfg(test)]
mod tests;
