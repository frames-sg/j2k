// SPDX-License-Identifier: MIT OR Apache-2.0

//! MCU-row entropy decode and component-plane deposit.

use super::super::deposit::{
    assert_stripe_deposit_capacity, deposit_block, deposit_block_1x1, deposit_block_2x2,
    deposit_block_4x4, FastRowState, FastTile420Components,
};
use super::super::layout::{component_block_intersects_rect, ComponentBlockPosition, McuColumns};
use super::super::restart::RestartState;
use super::super::rgb444::{decode_mcu_row_fast_rgb, FastRgbMcuRowContext};
use super::super::{PreparedDecodePlan, StripeBuffer};
use super::by_mcu::{decode_mcu_row_by_mcu, dense_scan_tables, may_decode_by_mcu};
use super::luma::{decode_mcu_row_luma, LumaRowKernel};
use super::scaled::{decode_mcu_row_scaled, luma_sampling_with_1x1_chroma, ScaledRowKernel};
use crate::backend::Backend;
use crate::color::scaled_sampling::ScaledSampling;
use crate::entropy::block::{
    decode_block_with_activity, skip_block, BlockActivity, CoefficientBlock,
};
use crate::error::JpegError;
use crate::idct::downscale;
use crate::info::{DownscaleFactor, Rect};
use crate::internal::bit_reader::BitReader;

pub(super) struct McuRowContext<'a> {
    pub(super) plan: &'a PreparedDecodePlan,
    pub(super) backend: Backend,
    pub(super) downscale: DownscaleFactor,
    /// Per-component IDCT sizes; planes are laid out for its effective
    /// sampling.
    pub(super) scaled: &'a ScaledSampling,
    pub(super) output_rect: Rect,
    pub(super) full_output_rect: bool,
    pub(super) columns: McuColumns,
    pub(super) wide_huffman: bool,
    /// The dedicated kernel of a reduced-size decode, when the scan has one.
    pub(super) scaled_kernel: Option<ScaledRowKernel>,
    /// The kernel of a luma-only decode, when the scan has one.
    pub(super) luma_kernel: Option<LumaRowKernel>,
}

pub(super) struct McuRowState<'a, 'b> {
    pub(super) br: &'a mut BitReader<'b>,
    pub(super) prev_dc: &'a mut [i32],
    pub(super) coeff: &'a mut CoefficientBlock,
    pub(super) pixels: &'a mut [u8; 64],
    pub(super) restart: &'a mut RestartState,
}

pub(super) fn decode_mcu_row<const N: usize>(
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Result<(), JpegError> {
    if let Some(kernel) = context.luma_kernel {
        return decode_mcu_row_luma::<N>(kernel, context, state, mcu_y, stripe);
    }
    if let Some(kernel) = context.scaled_kernel {
        return decode_mcu_row_scaled::<N>(kernel, context, state, mcu_y, stripe);
    }
    if may_decode_by_mcu(context, state) {
        if let Some(result) = decode_mcu_row_full_size_dense::<N>(context, state, mcu_y, stripe) {
            return result;
        }
    }
    if context.downscale == DownscaleFactor::Full
        && context.full_output_rect
        && context.columns.is_whole_row()
    {
        if context.plan.matches_fast_422_shape() {
            return decode_mcu_row_rgb422::<N>(context, state, mcu_y, stripe);
        }
        decode_mcu_row_specialized::<N, true>(context, state, mcu_y, stripe)
    } else {
        decode_mcu_row_specialized::<N, false>(context, state, mcu_y, stripe)
    }
}

/// A full-size row decoded an MCU at a time, when the scan has a shape
/// [`decode_mcu_row_by_mcu`] decodes and is dense enough for it; `None` when
/// the kernels below should decode it.
#[inline(never)]
fn decode_mcu_row_full_size_dense<const N: usize>(
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Option<Result<(), JpegError>> {
    #[cfg(test)]
    if super::driver::generic_rows_only() {
        return None;
    }
    if context.downscale != DownscaleFactor::Full {
        return None;
    }
    let whole_image = context.full_output_rect && context.columns.is_whole_row();
    if whole_image && context.plan.matches_fast_422_shape() {
        return None;
    }
    let (luma_h, luma_v) = luma_sampling_with_1x1_chroma(context.plan)?;
    let luma = (u32::from(luma_h), u32::from(luma_v));
    macro_rules! row {
        ($blocks:literal, $luma:literal) => {{
            let tables = dense_scan_tables::<N>(context, state, $blocks)?;
            decode_mcu_row_by_mcu::<N, $blocks, $luma, 8, 8>(
                &tables, luma, context, state, mcu_y, stripe,
            )
        }};
    }
    Some(match luma {
        (2, 2) => row!(6, 4),
        (2, 1) | (1, 2) => row!(4, 2),
        (1, 1) => row!(3, 1),
        _ => return None,
    })
}

fn decode_mcu_row_rgb422<const N: usize>(
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Result<(), JpegError> {
    let row_context = FastRgbMcuRowContext {
        components: FastTile420Components::resolve(context.plan, context.wide_huffman)?,
        backend: context.backend,
        columns: context.columns,
    };
    let mut row_state = FastRowState {
        br: &mut *state.br,
        dc: state
            .prev_dc
            .first_chunk_mut()
            .ok_or(JpegError::InternalInvariant {
                reason: "fast sequential decode requires three DC predictors",
            })?,
        coeff: &mut *state.coeff,
        restart: &mut *state.restart,
    };
    decode_mcu_row_fast_rgb::<N, 2>(&row_context, &mut row_state, state.pixels, mcu_y, stripe)
}

fn decode_mcu_row_specialized<const N: usize, const FULL_SIZE: bool>(
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Result<(), JpegError> {
    // Decode against locals so the bit accumulator and DC predictors live in
    // registers for the whole row instead of round-tripping through `state`
    // on every symbol. They are written back even when the row fails.
    let mut prev_dc = [0i32; 4];
    let Some(local_dc) = prev_dc.get_mut(..state.prev_dc.len()) else {
        return decode_mcu_row_local::<N, false>(context, state, mcu_y, stripe);
    };
    local_dc.copy_from_slice(state.prev_dc);
    let mut br = state.br.clone();
    let mut local_state = McuRowState {
        br: &mut br,
        prev_dc: &mut *local_dc,
        coeff: &mut *state.coeff,
        pixels: &mut *state.pixels,
        restart: &mut *state.restart,
    };
    let result = decode_mcu_row_local::<N, FULL_SIZE>(context, &mut local_state, mcu_y, stripe);
    *state.br = br;
    state.prev_dc.copy_from_slice(local_dc);
    result
}

#[expect(
    clippy::too_many_lines,
    reason = "the MCU kernel traverses component sampling factors while preserving entropy, predictor, IDCT, and deposit order"
)]
#[expect(
    clippy::inline_always,
    reason = "inlining into the row wrapper is what keeps the local reader out of memory"
)]
#[inline(always)]
fn decode_mcu_row_local<const N: usize, const FULL_SIZE: bool>(
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Result<(), JpegError> {
    let columns = context.columns;
    for comp in &context.plan.components {
        assert_stripe_deposit_capacity(
            stripe,
            comp.output_index,
            u32::from(comp.h),
            u32::from(comp.v),
            columns.stripe_mcus_per_row,
            context.scaled.component(comp.output_index).idct_size,
            0,
        );
    }
    let mut pixels_4x4 = [0u8; 16];
    let mut pixels_2x2 = [0u8; 4];
    // Resolve immutable Huffman handles outside the MCU loop, including the
    // generic grayscale, restart, and subsampled paths.
    let resolved = context
        .plan
        .resolved_components_with_entries::<N>(context.wide_huffman)?;
    for mx in 0..columns.mcus_per_row {
        if state
            .restart
            .begin_mcu(state.br, columns.mcu_position(mx, mcu_y))?
        {
            state.prev_dc.fill(0);
        }

        for (comp, tables) in context.plan.components.iter().zip(&resolved) {
            let plane_idx = comp.output_index;
            let dc_table = tables.dc_table;
            let ac_table = tables.ac_table;
            let in_region = FULL_SIZE || columns.contains(mx);
            // libjpeg-turbo may decode a subsampled component with a larger
            // reduced IDCT than the scale's own block size.
            let block_size = if FULL_SIZE {
                8
            } else {
                context.scaled.component(plane_idx).idct_size
            };
            let local_mcu_x0_px = columns.local(mx) * u32::from(comp.h) * block_size;
            for vy in 0..u32::from(comp.v) {
                for vx in 0..u32::from(comp.h) {
                    let should_output = FULL_SIZE
                        || in_region
                            && (context.full_output_rect
                                || component_block_intersects_rect(
                                    context.plan,
                                    comp,
                                    context.downscale,
                                    ComponentBlockPosition {
                                        mcu_x: mx,
                                        mcu_y,
                                        block_x: vx,
                                        block_y: vy,
                                    },
                                    context.output_rect,
                                ));
                    if !should_output {
                        skip_block(state.br, dc_table, ac_table, &mut state.prev_dc[plane_idx])?;
                        continue;
                    }

                    let activity = decode_block_with_activity(
                        state.br,
                        dc_table,
                        ac_table,
                        &mut state.prev_dc[plane_idx],
                        &comp.quant,
                        state.coeff,
                    )?;
                    let block_x = local_mcu_x0_px + vx * block_size;
                    let block_y = vy * block_size;
                    let plane = &mut stripe.planes[plane_idx];
                    let stride = stripe.plane_strides[plane_idx];
                    match (block_size, activity) {
                        (8, BlockActivity::DcOnly) => {
                            crate::idct::idct_islow_dc_only(state.coeff.dc_coeff(), state.pixels);
                            deposit_block(plane, stride, block_x, block_y, state.pixels);
                        }
                        (8, BlockActivity::TopLeft2x2) => {
                            context
                                .backend
                                .idct_top_left_2x2(state.coeff.coefficients(), state.pixels);
                            deposit_block(plane, stride, block_x, block_y, state.pixels);
                        }
                        (8, BlockActivity::TopLeftQuadrant) => {
                            context
                                .backend
                                .idct_top_left_quadrant(state.coeff.coefficients(), state.pixels);
                            deposit_block(plane, stride, block_x, block_y, state.pixels);
                        }
                        (8, BlockActivity::RightHalfZero) => {
                            context
                                .backend
                                .idct_right_half_zero(state.coeff.coefficients(), state.pixels);
                            deposit_block(plane, stride, block_x, block_y, state.pixels);
                        }
                        (8, BlockActivity::BottomHalfZero) => {
                            context
                                .backend
                                .idct_bottom_half_zero(state.coeff.coefficients(), state.pixels);
                            deposit_block(plane, stride, block_x, block_y, state.pixels);
                        }
                        (8, BlockActivity::General) => {
                            context
                                .backend
                                .idct(state.coeff.coefficients(), state.pixels);
                            deposit_block(plane, stride, block_x, block_y, state.pixels);
                        }
                        (4, BlockActivity::DcOnly) => {
                            downscale::idct_islow_4x4_dc_only(
                                state.coeff.dc_coeff(),
                                &mut pixels_4x4,
                            );
                            deposit_block_4x4(plane, stride, block_x, block_y, &pixels_4x4);
                        }
                        (4, _) => {
                            context
                                .backend
                                .idct_4x4(state.coeff.coefficients(), &mut pixels_4x4);
                            deposit_block_4x4(plane, stride, block_x, block_y, &pixels_4x4);
                        }
                        (2, BlockActivity::DcOnly) => {
                            downscale::idct_islow_2x2_dc_only(
                                state.coeff.dc_coeff(),
                                &mut pixels_2x2,
                            );
                            deposit_block_2x2(plane, stride, block_x, block_y, pixels_2x2);
                        }
                        (2, _) => {
                            context
                                .backend
                                .idct_2x2(state.coeff.coefficients(), &mut pixels_2x2);
                            deposit_block_2x2(plane, stride, block_x, block_y, pixels_2x2);
                        }
                        _ => {
                            debug_assert_eq!(block_size, 1, "IDCT sizes are 8, 4, 2 or 1");
                            let pixel = downscale::idct_islow_1x1(state.coeff.coefficients());
                            deposit_block_1x1(plane, stride, block_x, block_y, pixel);
                        }
                    }
                }
            }
        }
        state.restart.end_mcu();
    }

    Ok(())
}
