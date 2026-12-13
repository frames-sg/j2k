// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared geometry, restart seek, and rolling-stripe scan orchestration.

use super::super::dct::sequential_mcu_grid;
use super::super::emit::StripeEmit;
use super::super::layout::{
    decode_mcu_row_end_for_rect, expanded_output_rect, fast420_decode_mcu_row_end,
    fast420_first_decode_mcu_row, first_decode_mcu_row_for_rect, last_mcu_row_for_rect,
    mcu_row_intersects_rect, scaled_dimensions, stripe_region_layout, uses_fancy_420_emit,
    McuColumns, StripeRegionLayout,
};
use super::super::restart::{enter_scan_at_mcu, finish_scan};
use super::super::{PreparedDecodePlan, StripeBuffer};
use super::luma::LumaRowKernel;
use super::row::{decode_mcu_row, McuRowContext, McuRowState};
use super::scaled::ScaledRowKernel;
use crate::backend::Backend;
use crate::color::scaled_sampling::ScaledSampling;
use crate::entropy::block::CoefficientBlock;
use crate::error::{JpegError, Warning};
use crate::info::{DownscaleFactor, Rect};
use crate::internal::scratch::ScratchPool;
use alloc::vec::Vec;

#[cfg(test)]
std::thread_local! {
    /// Set while [`with_generic_rows_only`] runs on this thread.
    static GENERIC_ROWS_ONLY: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Run `decode` with every scan on this thread decoded by the generic row
/// kernel, the reference the dedicated row kernels are tested against.
#[cfg(test)]
pub(super) fn with_generic_rows_only<R>(decode: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            GENERIC_ROWS_ONLY.set(false);
        }
    }
    GENERIC_ROWS_ONLY.set(true);
    let _reset = Reset;
    decode()
}

/// Whether [`with_generic_rows_only`] is running on this thread.
#[cfg(test)]
pub(super) fn generic_rows_only() -> bool {
    GENERIC_ROWS_ONLY.get()
}

#[derive(Clone, Copy)]
pub(super) enum ScanOutputMode {
    ComponentRows,
    /// The geometry of `ComponentRows`, for an emitter that reads only the
    /// first component's plane.
    LumaRows,
    InterleavedRgb,
}

#[derive(Clone, Copy)]
pub(super) struct ScanSetup {
    pub(super) scaled: ScaledSampling,
    block_size: u32,
    mcu_height_px: u32,
    /// The scan's MCU grid and the columns of `region`.
    columns: McuColumns,
    region: StripeRegionLayout,
    expanded_rect: Rect,
    emit_rect: Rect,
    full_output_rect: bool,
    first_decode_mcu_row: u32,
    decode_mcu_row_end: u32,
    last_output_mcu_row: u32,
    /// The dedicated row kernel of a reduced-size decode, when the scan has
    /// one; other scans decode with the generic kernel.
    scaled_kernel: Option<ScaledRowKernel>,
    /// The row kernel that decodes luma and skips chroma, for
    /// [`ScanOutputMode::LumaRows`] when the scan has one.
    luma_kernel: Option<LumaRowKernel>,
}

impl ScanSetup {
    pub(super) fn new(
        plan: &PreparedDecodePlan,
        downscale: DownscaleFactor,
        output_rect: Rect,
        mode: ScanOutputMode,
    ) -> Self {
        let (width, height) = scaled_dimensions(plan.dimensions, downscale);
        let scaled = ScaledSampling::new(plan.sampling, downscale, plan.dimensions);
        let block_size = downscale.output_block_size();
        let mcu_height_px = block_size * u32::from(plan.sampling.max_v);
        let grid = sequential_mcu_grid(plan);
        let (_, mcu_rows) = grid;
        let scaled_kernel = ScaledRowKernel::for_scan(plan, downscale, &scaled);
        let luma_kernel = matches!(mode, ScanOutputMode::LumaRows)
            .then(|| LumaRowKernel::for_scan(plan, &scaled))
            .flatten();
        #[cfg(test)]
        let (scaled_kernel, luma_kernel) = if GENERIC_ROWS_ONLY.get() {
            (None, None)
        } else {
            (scaled_kernel, luma_kernel)
        };
        let region = stripe_region_layout(plan, downscale, output_rect);
        let expanded_rect = expanded_output_rect(output_rect, width, height);
        let full_output_rect = expanded_rect == Rect::full((width, height));
        let use_420_context_window = matches!(mode, ScanOutputMode::InterleavedRgb)
            && !full_output_rect
            && uses_fancy_420_emit(plan, &scaled);
        let emit_rect = if use_420_context_window {
            output_rect
        } else {
            expanded_rect
        };
        let first_decode_mcu_row = if use_420_context_window {
            fast420_first_decode_mcu_row(output_rect, mcu_height_px)
        } else {
            first_decode_mcu_row_for_rect(full_output_rect, expanded_rect, mcu_height_px)
        };
        let decode_mcu_row_end = if use_420_context_window {
            fast420_decode_mcu_row_end(output_rect, mcu_height_px, mcu_rows, 1)
        } else {
            decode_mcu_row_end_for_rect(full_output_rect, expanded_rect, mcu_height_px, mcu_rows)
        };

        Self {
            scaled,
            block_size,
            mcu_height_px,
            columns: McuColumns::for_region(grid, region),
            region,
            expanded_rect,
            emit_rect,
            full_output_rect,
            first_decode_mcu_row,
            decode_mcu_row_end,
            last_output_mcu_row: last_mcu_row_for_rect(emit_rect, mcu_height_px, mcu_rows),
            scaled_kernel,
            luma_kernel,
        }
    }

    /// Whether the decode fills only the first component's stripe plane.
    pub(super) const fn decodes_luma_only(self) -> bool {
        self.luma_kernel.is_some()
    }

    pub(super) fn prepare_pool(
        self,
        plan: &PreparedDecodePlan,
        pool: &mut ScratchPool,
    ) -> Result<(), JpegError> {
        pool.prepare_for(
            plan,
            self.scaled.effective,
            self.columns.stripe_mcus_per_row,
            self.block_size,
            plan.scratch_bytes,
        )
    }

    /// The MCU rows the decode reads.
    pub(super) const fn decode_rows(self) -> core::ops::Range<u32> {
        self.first_decode_mcu_row..self.decode_mcu_row_end
    }

    fn should_emit(self, mcu_row: u32) -> bool {
        self.full_output_rect
            || mcu_row_intersects_rect(mcu_row, self.mcu_height_px, self.emit_rect)
    }
}

pub(super) trait StripeEmitter {
    fn emit(&mut self, stripe: StripeEmit<'_>) -> Result<(), JpegError>;
}

pub(super) fn decode_scan_rows<const N: usize, E: StripeEmitter>(
    plan: &PreparedDecodePlan,
    backend: Backend,
    scan_bytes: &[u8],
    downscale: DownscaleFactor,
    setup: ScanSetup,
    stripes: [&mut StripeBuffer; 3],
    emitter: &mut E,
) -> Result<Vec<Warning>, JpegError> {
    let [stripe_a, stripe_b, stripe_c] = stripes;
    let mut coeff = CoefficientBlock::default();
    let mut pixels = [0u8; 64];
    let columns = setup.columns;
    let wide_huffman = plan.prefers_wide_huffman(scan_bytes.len());
    let mut cursor = enter_scan_at_mcu::<N>(
        plan,
        scan_bytes,
        None,
        columns.mcu_position(0, setup.first_decode_mcu_row),
        wide_huffman,
    )?;
    let prev_dc = cursor
        .prev_dc
        .get_mut(..setup.scaled.effective.len())
        .ok_or(JpegError::InternalInvariant {
            reason: "sequential decode supports at most four components",
        })?;

    let row_context = McuRowContext {
        plan,
        backend,
        downscale,
        scaled: &setup.scaled,
        output_rect: setup.expanded_rect,
        full_output_rect: setup.full_output_rect,
        columns,
        wide_huffman,
        scaled_kernel: setup.scaled_kernel,
        luma_kernel: setup.luma_kernel,
    };
    let mut prev_stripe = stripe_a;
    let mut curr_stripe = stripe_b;
    let mut next_stripe = stripe_c;
    let mut has_prev = false;
    {
        let mut row_state = McuRowState {
            br: &mut cursor.br,
            prev_dc,
            coeff: &mut coeff,
            pixels: &mut pixels,
            restart: &mut cursor.restart,
        };
        decode_mcu_row::<N>(
            &row_context,
            &mut row_state,
            setup.first_decode_mcu_row,
            curr_stripe,
        )?;

        for mcu_row in setup.first_decode_mcu_row + 1..setup.decode_mcu_row_end {
            decode_mcu_row::<N>(&row_context, &mut row_state, mcu_row, next_stripe)?;
            if setup.should_emit(mcu_row - 1) {
                emitter.emit(StripeEmit {
                    prev: has_prev.then_some(&*prev_stripe),
                    curr: curr_stripe,
                    next: Some(&*next_stripe),
                    stripe_index: mcu_row - 1,
                    source_width: setup.region.source_width_usize(),
                    downscale,
                    scaled: &setup.scaled,
                })?;
            }
            (prev_stripe, curr_stripe, next_stripe) = (curr_stripe, next_stripe, prev_stripe);
            has_prev = true;
        }
    }

    let current_mcu_row = setup.decode_mcu_row_end - 1;
    if current_mcu_row <= setup.last_output_mcu_row && setup.should_emit(current_mcu_row) {
        emitter.emit(StripeEmit {
            prev: has_prev.then_some(&*prev_stripe),
            curr: curr_stripe,
            next: None,
            stripe_index: current_mcu_row,
            source_width: setup.region.source_width_usize(),
            downscale,
            scaled: &setup.scaled,
        })?;
    }
    finish_scan(
        &mut cursor.br,
        setup.decode_mcu_row_end == setup.columns.mcu_rows,
    )
}
