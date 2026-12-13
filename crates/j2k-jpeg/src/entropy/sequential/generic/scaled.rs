// SPDX-License-Identifier: MIT OR Apache-2.0

//! MCU-row kernels for reduced-size decodes of three-component scans whose
//! second and third components are coded 1x1: 4:4:4, 4:2:2, 4:4:0, 4:2:0 and
//! 4:1:1.
//!
//! Each kernel is compiled for one luma sampling and one pair of reduced IDCT
//! sizes, so the per-block work has no sampling loops or size dispatch and
//! the entropy reader and DC predictors stay in registers, as in the
//! full-size fast routes. A 1x1 block needs only its DC coefficient: its AC
//! coefficients are entropy-skipped, never stored or dequantized.
//!
//! The kernels decode, skip and deposit exactly the blocks the generic
//! kernel in [`super::row`] would, in the same order.

use super::super::deposit::{
    assert_stripe_deposit_capacity, deposit_block, deposit_block_1x1, deposit_block_2x2,
    deposit_block_4x4, deposit_dc_block, FastTile420Components, PlaneBlockTarget,
};
use super::super::restart::RestartState;
use super::super::{PreparedDecodePlan, ResolvedPreparedComponentPlan, StripeBuffer};
use super::by_mcu::{decode_mcu_row_by_mcu, dense_scan_tables, may_decode_by_mcu};
use super::row::{McuRowContext, McuRowState};
use crate::backend::Backend;
use crate::color::scaled_sampling::ScaledSampling;
use crate::entropy::block::{
    clamp_i16, decode_block_dequantized_into_with_activity, skip_block, BlockActivity,
};
use crate::error::JpegError;
use crate::idct::idct_islow_dc_only_pixel;
use crate::info::DownscaleFactor;
use crate::internal::bit_reader::BitReader;

/// The coded shape and reduced IDCT sizes of a scan the kernels here decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ScaledRowKernel {
    /// Coded luma sampling factors; both chroma components are 1x1.
    luma: (u8, u8),
    /// Reduced IDCT output size of a luma block: 4, 2 or 1.
    luma_size: u32,
    /// Reduced IDCT output size of a chroma block; twice the luma size for
    /// 4:2:0, whose chroma libjpeg-turbo decodes at output resolution.
    chroma_size: u32,
}

impl ScaledRowKernel {
    /// The kernel for a reduced-size decode of `plan`'s scan, when it has one
    /// of the shapes above with its components in output order.
    pub(super) fn for_scan(
        plan: &PreparedDecodePlan,
        downscale: DownscaleFactor,
        scaled: &ScaledSampling,
    ) -> Option<Self> {
        if downscale == DownscaleFactor::Full {
            return None;
        }
        let luma = luma_sampling_with_1x1_chroma(plan)?;
        let luma_size = scaled.component(0).idct_size;
        let chroma_size = scaled.component(1).idct_size;
        let kernel = Self {
            luma,
            luma_size,
            chroma_size,
        };
        (scaled.component(2).idct_size == chroma_size && kernel.is_compiled()).then_some(kernel)
    }

    /// Whether [`decode_mcu_row_scaled`] has a kernel for this shape.
    const fn is_compiled(self) -> bool {
        matches!(
            (self.luma, self.luma_size, self.chroma_size),
            ((2, 2), 4, 8)
                | ((2, 2), 2, 4)
                | ((2, 2), 1, 2)
                | ((1 | 2 | 4, 1) | (1, 2), 4, 4)
                | ((1 | 2 | 4, 1) | (1, 2), 2, 2)
                | ((1 | 2 | 4, 1) | (1, 2), 1, 1)
        )
    }
}

/// The sampling factors of the first component of `plan`'s scan, when the
/// scan codes three components in output order and the other two 1x1.
pub(super) fn luma_sampling_with_1x1_chroma(plan: &PreparedDecodePlan) -> Option<(u8, u8)> {
    let in_output_order = plan
        .components
        .iter()
        .enumerate()
        .all(|(index, component)| {
            component.output_index == index
                && plan.sampling.component(index) == Some((component.h, component.v))
        });
    let &[luma, (1, 1), (1, 1)] = plan.sampling.components() else {
        return None;
    };
    (in_output_order && plan.components.len() == 3).then_some(luma)
}

/// Decode MCU row `mcu_y` of a scan `kernel` describes into `stripe`.
pub(super) fn decode_mcu_row_scaled<const N: usize>(
    kernel: ScaledRowKernel,
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Result<(), JpegError> {
    if may_decode_by_mcu(context, state) {
        if let Some(result) =
            decode_mcu_row_scaled_dense::<N>(kernel, context, state, mcu_y, stripe)
        {
            return result;
        }
    }
    macro_rules! row {
        ($luma_h:literal, $luma_v:literal, $luma_size:literal, $chroma_size:literal) => {
            decode_mcu_row_scaled_shape::<N, $luma_h, $luma_v, $luma_size, $chroma_size>(
                context, state, mcu_y, stripe,
            )
        };
    }
    match (kernel.luma, kernel.luma_size, kernel.chroma_size) {
        ((2, 2), 4, 8) => row!(2, 2, 4, 8),
        ((2, 2), 2, 4) => row!(2, 2, 2, 4),
        ((2, 2), 1, 2) => row!(2, 2, 1, 2),
        ((1, 1), 4, 4) => row!(1, 1, 4, 4),
        ((1, 1), 2, 2) => row!(1, 1, 2, 2),
        ((1, 1), 1, 1) => row!(1, 1, 1, 1),
        ((2, 1), 4, 4) => row!(2, 1, 4, 4),
        ((2, 1), 2, 2) => row!(2, 1, 2, 2),
        ((2, 1), 1, 1) => row!(2, 1, 1, 1),
        ((1, 2), 4, 4) => row!(1, 2, 4, 4),
        ((1, 2), 2, 2) => row!(1, 2, 2, 2),
        ((1, 2), 1, 1) => row!(1, 2, 1, 1),
        ((4, 1), 4, 4) => row!(4, 1, 4, 4),
        ((4, 1), 2, 2) => row!(4, 1, 2, 2),
        ((4, 1), 1, 1) => row!(4, 1, 1, 1),
        _ => Err(JpegError::InternalInvariant {
            reason: "reduced-size row kernel selected for a shape it does not decode",
        }),
    }
}

/// The row decoded an MCU at a time, when the scan is dense enough for it;
/// `None` when the kernels below should decode it.
#[inline(never)]
fn decode_mcu_row_scaled_dense<const N: usize>(
    kernel: ScaledRowKernel,
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Option<Result<(), JpegError>> {
    let luma = (u32::from(kernel.luma.0), u32::from(kernel.luma.1));
    macro_rules! by_mcu {
        ($blocks:literal, $luma:literal, $luma_size:literal, $chroma_size:literal) => {{
            let tables = dense_scan_tables::<N>(context, state, $blocks)?;
            decode_mcu_row_by_mcu::<N, $blocks, $luma, $luma_size, $chroma_size>(
                &tables, luma, context, state, mcu_y, stripe,
            )
        }};
    }
    Some(
        match (luma.0 * luma.1, kernel.luma_size, kernel.chroma_size) {
            (4, 4, 8) => by_mcu!(6, 4, 4, 8),
            (4, 2, 4) => by_mcu!(6, 4, 2, 4),
            (4, 1, 2) => by_mcu!(6, 4, 1, 2),
            (2, 4, 4) => by_mcu!(4, 2, 4, 4),
            (2, 2, 2) => by_mcu!(4, 2, 2, 2),
            (2, 1, 1) => by_mcu!(4, 2, 1, 1),
            (1, 4, 4) => by_mcu!(3, 1, 4, 4),
            (1, 2, 2) => by_mcu!(3, 1, 2, 2),
            (1, 1, 1) => by_mcu!(3, 1, 1, 1),
            _ => return None,
        },
    )
}

fn decode_mcu_row_scaled_shape<
    const N: usize,
    const LUMA_H: u32,
    const LUMA_V: u32,
    const LUMA_SIZE: u32,
    const CHROMA_SIZE: u32,
>(
    context: &McuRowContext<'_>,
    state: &mut McuRowState<'_, '_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Result<(), JpegError> {
    for (plane_idx, h, v, size) in [
        (0, LUMA_H, LUMA_V, LUMA_SIZE),
        (1, 1, 1, CHROMA_SIZE),
        (2, 1, 1, CHROMA_SIZE),
    ] {
        assert_stripe_deposit_capacity(
            stripe,
            plane_idx,
            h,
            v,
            context.columns.stripe_mcus_per_row,
            size,
            0,
        );
    }
    let components = FastTile420Components::<N>::resolve(context.plan, context.wide_huffman)?;
    let dc = state
        .prev_dc
        .first_chunk_mut()
        .ok_or(JpegError::InternalInvariant {
            reason: "reduced-size row decode requires three DC predictors",
        })?;
    // Decode against locals so the bit accumulator and DC predictors live in
    // registers for the whole row. They are written back even when the row
    // fails. Separate locals, not one struct: a use that keeps one of them
    // in memory then leaves the others in registers.
    let mut br = state.br.clone();
    let [mut y_dc, mut cb_dc, mut cr_dc] = *dc;
    let result = decode_mcu_row_scaled_local::<N, LUMA_H, LUMA_V, LUMA_SIZE, CHROMA_SIZE>(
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
        mcu_y,
        stripe,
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

/// The row state a kernel keeps behind pointers: the full-size pixel block it
/// decodes into and the restart bookkeeping.
struct RowScratch<'a> {
    pixels: &'a mut [u8; 64],
    restart: &'a mut RestartState,
}

#[expect(
    clippy::inline_always,
    reason = "inlining into the row wrapper is what keeps the local reader out of memory"
)]
#[inline(always)]
fn decode_mcu_row_scaled_local<
    const N: usize,
    const LUMA_H: u32,
    const LUMA_V: u32,
    const LUMA_SIZE: u32,
    const CHROMA_SIZE: u32,
>(
    context: &McuRowContext<'_>,
    components: FastTile420Components<'_, N>,
    entropy: RowEntropy<'_, '_>,
    scratch: RowScratch<'_>,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
) -> Result<(), JpegError> {
    let RowScratch { pixels, restart } = scratch;
    let RowEntropy {
        br,
        y_dc,
        cb_dc,
        cr_dc,
    } = entropy;
    let backend = context.backend;
    let columns = context.columns;
    let whole_image = context.full_output_rect;
    let rect = context.output_rect;
    // A region decode skips the blocks of its MCU columns that lie outside
    // the requested rectangle. A luma block covers `LUMA_SIZE` output pixels
    // each way, a chroma block the whole MCU.
    let is_visible = |x: u32, y: u32, width: u32, height: u32| {
        whole_image
            || (x < rect.x + rect.w
                && x + width > rect.x
                && y < rect.y + rect.h
                && y + height > rect.y)
    };
    let mut coefficients = [0i16; 64];
    let mcu_width = LUMA_H * LUMA_SIZE;
    let mcu_height = LUMA_V * LUMA_SIZE;
    let mcu_top = mcu_y * mcu_height;

    for mx in 0..columns.mcus_per_row {
        if restart.begin_mcu(br, columns.mcu_position(mx, mcu_y))? {
            *y_dc = 0;
            *cb_dc = 0;
            *cr_dc = 0;
        }

        let in_columns = columns.contains(mx);
        let local_mx = columns.local(mx);

        let mcu_left = mx * mcu_width;
        for vy in 0..LUMA_V {
            for vx in 0..LUMA_H {
                let visible = is_visible(
                    mcu_left + vx * LUMA_SIZE,
                    mcu_top + vy * LUMA_SIZE,
                    LUMA_SIZE,
                    LUMA_SIZE,
                );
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
                        x: (local_mx * LUMA_H + vx) * LUMA_SIZE,
                        y: vy * LUMA_SIZE,
                    },
                )?;
            }
        }
        let chroma_visible = in_columns && is_visible(mcu_left, mcu_top, mcu_width, mcu_height);
        decode_or_skip_block::<N, CHROMA_SIZE>(
            chroma_visible,
            br,
            components.cb,
            cb_dc,
            BlockScratch {
                coefficients: &mut coefficients,
                pixels: &mut *pixels,
                backend,
            },
            PlaneBlockTarget {
                plane: &mut stripe.planes[1],
                stride: stripe.plane_strides[1],
                x: local_mx * CHROMA_SIZE,
                y: 0,
            },
        )?;
        decode_or_skip_block::<N, CHROMA_SIZE>(
            chroma_visible,
            br,
            components.cr,
            cr_dc,
            BlockScratch {
                coefficients: &mut coefficients,
                pixels: &mut *pixels,
                backend,
            },
            PlaneBlockTarget {
                plane: &mut stripe.planes[2],
                stride: stripe.plane_strides[2],
                x: local_mx * CHROMA_SIZE,
                y: 0,
            },
        )?;

        restart.end_mcu();
    }

    Ok(())
}

/// What a block decode works in besides the entropy state.
pub(super) struct BlockScratch<'a> {
    /// Dequantized coefficients of the block being decoded; its AC
    /// coefficients are zero between blocks.
    pub(super) coefficients: &'a mut [i16; 64],
    pub(super) pixels: &'a mut [u8; 64],
    pub(super) backend: Backend,
}

/// Entropy-decode one block and, when `decode` is set, deposit its
/// `SIZE`x`SIZE` reduced IDCT (8 is the full-size transform) at `target`;
/// otherwise only its entropy state advances.
#[expect(
    clippy::inline_always,
    reason = "called once per block; out of line the entropy reader round-trips through memory"
)]
#[inline(always)]
pub(super) fn decode_or_skip_block<const N: usize, const SIZE: u32>(
    decode: bool,
    br: &mut BitReader<'_>,
    component: ResolvedPreparedComponentPlan<'_, N>,
    dc: &mut i32,
    scratch: BlockScratch<'_>,
    target: PlaneBlockTarget<'_>,
) -> Result<(), JpegError> {
    if !decode {
        return skip_block(br, component.dc_table, component.ac_table, dc);
    }
    let PlaneBlockTarget {
        plane,
        stride,
        x,
        y,
    } = target;
    if SIZE == 1 {
        // `jpeg_idct_1x1` reads the DC coefficient alone.
        skip_block(br, component.dc_table, component.ac_table, dc)?;
        let dc_coeff = clamp_i16(dc.wrapping_mul(i32::from(component.quant[0])));
        deposit_block_1x1(plane, stride, x, y, idct_islow_dc_only_pixel(dc_coeff));
        return Ok(());
    }

    let BlockScratch {
        coefficients,
        pixels,
        backend,
    } = scratch;
    let activity = decode_block_dequantized_into_with_activity(
        br,
        component.dc_table,
        component.ac_table,
        dc,
        component.quant,
        coefficients,
    )?;
    if activity == BlockActivity::DcOnly {
        let pixel = idct_islow_dc_only_pixel(coefficients[0]);
        match SIZE {
            8 => deposit_dc_block(plane, stride, x, y, pixel),
            4 => deposit_block_4x4(plane, stride, x, y, &[pixel; 16]),
            _ => deposit_block_2x2(plane, stride, x, y, [pixel; 4]),
        }
        return Ok(());
    }
    match SIZE {
        8 => {
            match activity {
                BlockActivity::TopLeft2x2 => backend.idct_top_left_2x2(coefficients, pixels),
                BlockActivity::TopLeftQuadrant => {
                    backend.idct_top_left_quadrant(coefficients, pixels);
                }
                BlockActivity::RightHalfZero => backend.idct_right_half_zero(coefficients, pixels),
                BlockActivity::BottomHalfZero => {
                    backend.idct_bottom_half_zero(coefficients, pixels);
                }
                BlockActivity::DcOnly | BlockActivity::General => {
                    backend.idct(coefficients, pixels);
                }
            }
            deposit_block(plane, stride, x, y, pixels);
        }
        4 => {
            let mut block = [0u8; 16];
            backend.idct_4x4(coefficients, &mut block);
            deposit_block_4x4(plane, stride, x, y, &block);
        }
        _ => {
            let mut block = [0u8; 4];
            backend.idct_2x2(coefficients, &mut block);
            deposit_block_2x2(plane, stride, x, y, block);
        }
    }
    *coefficients = [0; 64];
    Ok(())
}

#[cfg(test)]
pub(super) mod tests;
