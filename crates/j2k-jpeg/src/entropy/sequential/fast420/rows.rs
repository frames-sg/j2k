// SPDX-License-Identifier: MIT OR Apache-2.0

//! Entropy and IDCT row kernels for the fast 4:2:0 sequential route.

use super::super::deposit::{
    assert_stripe_deposit_capacity, idct_deposit_fast_tile_block, FastRowState,
    FastTile420Components, FastTile420Window, PlaneBlockTarget,
};
use super::super::profile::Fast420Profiler;
use super::super::StripeBuffer;
use super::FAST420_HALO_ROWS as HALO_ROWS;
use crate::backend::Backend;
use crate::entropy::block::{
    decode_block_with_activity, decode_mcu, skip_block, BlockActivity, BlockTables,
    CoefficientBlock, MCU_DECODE,
};
use crate::error::JpegError;

/// Decode one MCU row into `stripe`, below its halo row.
pub(in crate::entropy::sequential) fn decode_mcu_row_fast_tile_420<const N: usize>(
    components: FastTile420Components<'_, N>,
    backend: Backend,
    state: &mut FastRowState<'_, '_>,
    window: FastTile420Window,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
    profiler: &mut impl Fast420Profiler,
) -> Result<(), JpegError> {
    let clip_padding = !(window.right_luma && window.bottom_luma);
    if MCU_DECODE {
        if let Some(result) = decode_mcu_row_fast_tile_420_dense(
            components, backend, state, window, mcu_y, stripe, profiler,
        ) {
            return result;
        }
    }
    match (clip_padding, state.restart.interval != 0) {
        (false, false) => decode_mcu_row_fast_tile_420_specialized::<N, false, false>(
            components, backend, state, window, mcu_y, stripe, profiler,
        ),
        (false, true) => decode_mcu_row_fast_tile_420_specialized::<N, false, true>(
            components, backend, state, window, mcu_y, stripe, profiler,
        ),
        (true, false) => decode_mcu_row_fast_tile_420_specialized::<N, true, false>(
            components, backend, state, window, mcu_y, stripe, profiler,
        ),
        (true, true) => decode_mcu_row_fast_tile_420_specialized::<N, true, true>(
            components, backend, state, window, mcu_y, stripe, profiler,
        ),
    }
}

fn decode_mcu_row_fast_tile_420_specialized<
    const N: usize,
    const CLIP_PADDING: bool,
    const RESTART: bool,
>(
    components: FastTile420Components<'_, N>,
    backend: Backend,
    state: &mut FastRowState<'_, '_>,
    window: FastTile420Window,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
    profiler: &mut impl Fast420Profiler,
) -> Result<(), JpegError> {
    let mut local = state.take_local();
    let result = decode_mcu_row_fast_tile_420_local::<N, CLIP_PADDING, RESTART>(
        components,
        backend,
        &mut local.state(state),
        window,
        mcu_y,
        stripe,
        profiler,
    );
    state.restore_local(local);
    result
}

#[expect(
    clippy::too_many_lines,
    reason = "the MCU-row kernel keeps six block decodes and plane deposits in JPEG sampling order"
)]
#[expect(
    clippy::inline_always,
    reason = "inlining into the row wrapper is what keeps the local reader out of memory"
)]
#[inline(always)]
fn decode_mcu_row_fast_tile_420_local<
    const N: usize,
    const CLIP_PADDING: bool,
    const RESTART: bool,
>(
    components: FastTile420Components<'_, N>,
    backend: Backend,
    state: &mut FastRowState<'_, '_>,
    window: FastTile420Window,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
    profiler: &mut impl Fast420Profiler,
) -> Result<(), JpegError> {
    let columns = window.columns;
    let br = &mut *state.br;
    let [y_dc, cb_dc, cr_dc] = &mut *state.dc;
    let coeff = &mut *state.coeff;
    let restart = &mut *state.restart;
    for (plane_idx, h, v) in [(0, 2, 2), (1, 1, 1), (2, 1, 1)] {
        assert_stripe_deposit_capacity(
            stripe,
            plane_idx,
            h,
            v,
            columns.stripe_mcus_per_row,
            8,
            HALO_ROWS,
        );
    }
    let mut pixels = [0u8; 64];
    for mx in 0..columns.mcus_per_row {
        if RESTART && restart.begin_mcu(&mut *br, columns.mcu_position(mx, mcu_y))? {
            *y_dc = 0;
            *cb_dc = 0;
            *cr_dc = 0;
        }
        if !columns.contains(mx) {
            // Direct skips keep the DC predictors in registers; see
            // `FastTile420Components::skip_mcu`.
            for _ in 0..4 {
                skip_block(
                    &mut *br,
                    components.y.dc_table,
                    components.y.ac_table,
                    &mut *y_dc,
                )?;
            }
            skip_block(
                &mut *br,
                components.cb.dc_table,
                components.cb.ac_table,
                &mut *cb_dc,
            )?;
            skip_block(
                &mut *br,
                components.cr.dc_table,
                components.cr.ac_table,
                &mut *cr_dc,
            )?;
            if RESTART {
                restart.end_mcu();
            }
            continue;
        }

        let local_mx = columns.local(mx);
        let y_x = local_mx * 16;
        let c_x = local_mx * 8;
        let emit_right = !CLIP_PADDING || window.right_luma || mx + 1 < columns.mcus_per_row;
        let emit_bottom = !CLIP_PADDING || window.bottom_luma;

        let y0_activity = decode_block_with_activity(
            &mut *br,
            components.y.dc_table,
            components.y.ac_table,
            &mut *y_dc,
            components.y.quant,
            coeff,
        )?;
        profiler.record_activity(y0_activity);
        idct_deposit_fast_tile_block(
            y0_activity,
            backend,
            coeff,
            &mut pixels,
            PlaneBlockTarget {
                plane: &mut stripe.planes[0],
                stride: stripe.plane_strides[0],
                x: y_x,
                y: HALO_ROWS,
            },
        );

        let y1_activity = decode_block_with_activity(
            &mut *br,
            components.y.dc_table,
            components.y.ac_table,
            &mut *y_dc,
            components.y.quant,
            coeff,
        )?;
        profiler.record_activity(y1_activity);
        if emit_right {
            idct_deposit_fast_tile_block(
                y1_activity,
                backend,
                coeff,
                &mut pixels,
                PlaneBlockTarget {
                    plane: &mut stripe.planes[0],
                    stride: stripe.plane_strides[0],
                    x: y_x + 8,
                    y: HALO_ROWS,
                },
            );
        }

        let y2_activity = decode_block_with_activity(
            &mut *br,
            components.y.dc_table,
            components.y.ac_table,
            &mut *y_dc,
            components.y.quant,
            coeff,
        )?;
        profiler.record_activity(y2_activity);
        if emit_bottom {
            idct_deposit_fast_tile_block(
                y2_activity,
                backend,
                coeff,
                &mut pixels,
                PlaneBlockTarget {
                    plane: &mut stripe.planes[0],
                    stride: stripe.plane_strides[0],
                    x: y_x,
                    y: HALO_ROWS + 8,
                },
            );
        }

        let y3_activity = decode_block_with_activity(
            &mut *br,
            components.y.dc_table,
            components.y.ac_table,
            &mut *y_dc,
            components.y.quant,
            coeff,
        )?;
        profiler.record_activity(y3_activity);
        if emit_right && emit_bottom {
            idct_deposit_fast_tile_block(
                y3_activity,
                backend,
                coeff,
                &mut pixels,
                PlaneBlockTarget {
                    plane: &mut stripe.planes[0],
                    stride: stripe.plane_strides[0],
                    x: y_x + 8,
                    y: HALO_ROWS + 8,
                },
            );
        }

        let cb_activity = decode_block_with_activity(
            &mut *br,
            components.cb.dc_table,
            components.cb.ac_table,
            &mut *cb_dc,
            components.cb.quant,
            coeff,
        )?;
        profiler.record_activity(cb_activity);
        idct_deposit_fast_tile_block(
            cb_activity,
            backend,
            coeff,
            &mut pixels,
            PlaneBlockTarget {
                plane: &mut stripe.planes[1],
                stride: stripe.plane_strides[1],
                x: c_x,
                y: HALO_ROWS,
            },
        );

        let cr_activity = decode_block_with_activity(
            &mut *br,
            components.cr.dc_table,
            components.cr.ac_table,
            &mut *cr_dc,
            components.cr.quant,
            coeff,
        )?;
        profiler.record_activity(cr_activity);
        idct_deposit_fast_tile_block(
            cr_activity,
            backend,
            coeff,
            &mut pixels,
            PlaneBlockTarget {
                plane: &mut stripe.planes[2],
                stride: stripe.plane_strides[2],
                x: c_x,
                y: HALO_ROWS,
            },
        );

        if RESTART {
            restart.end_mcu();
        }
    }

    Ok(())
}

/// The row decoded an MCU at a time, when the tables allow it and the scan
/// holds at least [`MCU_DECODE_MIN_BYTES_PER_MCU`] for each MCU it codes, or
/// [`PARTIAL_ROW_MIN_BYTES_PER_MCU`] for a row that skips some of its MCU
/// columns; `None` when the block-by-block kernel should decode it.
#[inline(never)]
fn decode_mcu_row_fast_tile_420_dense<const N: usize>(
    components: FastTile420Components<'_, N>,
    backend: Backend,
    state: &mut FastRowState<'_, '_>,
    window: FastTile420Window,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
    profiler: &mut impl Fast420Profiler,
) -> Option<Result<(), JpegError>> {
    let columns = window.columns;
    let bytes_per_mcu = if columns.is_whole_row() {
        MCU_DECODE_MIN_BYTES_PER_MCU
    } else {
        PARTIAL_ROW_MIN_BYTES_PER_MCU
    };
    if !columns.codes_at_least(state.br.input().len(), bytes_per_mcu) {
        return None;
    }
    let tables = components.mcu_tables()?;
    let clip_padding = !(window.right_luma && window.bottom_luma);
    Some(match (clip_padding, state.restart.interval != 0) {
        (false, false) => decode_mcu_row_fast_tile_420_by_mcu::<N, false, false>(
            &tables, backend, state, window, mcu_y, stripe, profiler,
        ),
        (false, true) => decode_mcu_row_fast_tile_420_by_mcu::<N, false, true>(
            &tables, backend, state, window, mcu_y, stripe, profiler,
        ),
        (true, false) => decode_mcu_row_fast_tile_420_by_mcu::<N, true, false>(
            &tables, backend, state, window, mcu_y, stripe, profiler,
        ),
        (true, true) => decode_mcu_row_fast_tile_420_by_mcu::<N, true, true>(
            &tables, backend, state, window, mcu_y, stripe, profiler,
        ),
    })
}

/// Scan bytes per coded MCU from which this route decodes an MCU at a time:
/// five for each of its six blocks.
const MCU_DECODE_MIN_BYTES_PER_MCU: u64 = 30;

/// The same for a row that skips some of its MCU columns: three for each
/// block. Skipping gains the most from the loop the blocks of an MCU share.
const PARTIAL_ROW_MIN_BYTES_PER_MCU: u64 = 18;

/// Blocks in a 4:2:0 MCU and how many of them are luma.
const MCU_BLOCKS: usize = 6;
const LUMA_BLOCKS: usize = 4;

/// [`decode_mcu_row_fast_tile_420_local`] with each MCU entropy-decoded by one
/// [`decode_mcu`] call before its IDCTs. Blocks that decoded before an error
/// are still deposited, as the block-by-block kernel has done by then.
fn decode_mcu_row_fast_tile_420_by_mcu<
    const N: usize,
    const CLIP_PADDING: bool,
    const RESTART: bool,
>(
    tables: &[BlockTables<'_, N>; 3],
    backend: Backend,
    state: &mut FastRowState<'_, '_>,
    window: FastTile420Window,
    mcu_y: u32,
    stripe: &mut StripeBuffer,
    profiler: &mut impl Fast420Profiler,
) -> Result<(), JpegError> {
    let columns = window.columns;
    for (plane_idx, h, v) in [(0, 2, 2), (1, 1, 1), (2, 1, 1)] {
        assert_stripe_deposit_capacity(
            stripe,
            plane_idx,
            h,
            v,
            columns.stripe_mcus_per_row,
            8,
            HALO_ROWS,
        );
    }
    let mut pixels = [0u8; 64];
    let mut blocks: [CoefficientBlock; MCU_BLOCKS] =
        core::array::from_fn(|_| CoefficientBlock::default());
    let mut activities = [BlockActivity::DcOnly; MCU_BLOCKS];
    for mx in 0..columns.mcus_per_row {
        if RESTART
            && state
                .restart
                .begin_mcu(&mut *state.br, columns.mcu_position(mx, mcu_y))?
        {
            *state.dc = [0; 3];
        }
        if !columns.contains(mx) {
            decode_mcu::<N, MCU_BLOCKS, LUMA_BLOCKS, false, false>(
                &mut *state.br,
                tables,
                &mut *state.dc,
                &mut blocks,
                &mut activities,
            )
            .map_err(|failure| failure.error)?;
            if RESTART {
                state.restart.end_mcu();
            }
            continue;
        }

        let decoded = decode_mcu::<N, MCU_BLOCKS, LUMA_BLOCKS, true, true>(
            &mut *state.br,
            tables,
            &mut *state.dc,
            &mut blocks,
            &mut activities,
        );
        let decoded_blocks = match &decoded {
            Ok(()) => MCU_BLOCKS,
            Err(failure) => failure.decoded_blocks,
        };

        let local_mx = columns.local(mx);
        let y_x = local_mx * 16;
        let c_x = local_mx * 8;
        let emit_right = !CLIP_PADDING || window.right_luma || mx + 1 < columns.mcus_per_row;
        let emit_bottom = !CLIP_PADDING || window.bottom_luma;
        // The blocks in coding order, each with its plane, its position and
        // whether it is inside the image.
        let mut deposit = |index: usize, plane: usize, x, y, emit: bool| {
            if index < decoded_blocks {
                profiler.record_activity(activities[index]);
                if emit {
                    idct_deposit_fast_tile_block(
                        activities[index],
                        backend,
                        &blocks[index],
                        &mut pixels,
                        PlaneBlockTarget {
                            plane: &mut stripe.planes[plane],
                            stride: stripe.plane_strides[plane],
                            x,
                            y,
                        },
                    );
                }
            }
        };
        deposit(0, 0, y_x, HALO_ROWS, true);
        deposit(1, 0, y_x + 8, HALO_ROWS, emit_right);
        deposit(2, 0, y_x, HALO_ROWS + 8, emit_bottom);
        deposit(3, 0, y_x + 8, HALO_ROWS + 8, emit_right && emit_bottom);
        deposit(4, 1, c_x, HALO_ROWS, true);
        deposit(5, 2, c_x, HALO_ROWS, true);
        decoded.map_err(|failure| failure.error)?;

        if RESTART {
            state.restart.end_mcu();
        }
    }

    Ok(())
}
