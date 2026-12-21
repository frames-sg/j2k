//! Classic JPEG 2000 Tier-1 bitplane decoding.

mod arithmetic;
mod bypass;
mod context;
mod facade;
mod flag_passes;
pub(super) mod flags;
mod observer;
mod reconstruction;
mod scan;
mod schedule;
mod state;

pub(super) use context::context_label_zero_coding_from_neighbors;
pub(crate) use facade::{
    decode, decode_code_block_segments_validated, decode_code_block_segments_validated_profiled,
};
pub(crate) use observer::J2kBlockDecodeStats;
#[cfg(test)]
pub(crate) use state::FORCE_PER_COEFFICIENT;
pub(crate) use state::{
    classic_decode_workspace_bytes, BitPlaneDecodeBuffers, BitPlaneDecodeContext, Coefficient,
    CoefficientState, BITPLANE_BIT_SIZE,
};

#[expect(
    clippy::inline_always,
    reason = "shared iterator for arithmetic and raw magnitude-refinement hot paths"
)]
#[inline(always)]
fn visit_magnitude_refinement_candidates(
    ctx: &mut BitPlaneDecodeContext,
    mut visit: impl FnMut(&mut BitPlaneDecodeContext, usize, usize, u8) -> Option<()>,
) -> Option<()> {
    let width = ctx.width as usize;
    let height = ctx.height as usize;
    let padded_width = ctx.padded_width as usize;
    for (stripe, base_y) in (0..height).step_by(4).enumerate() {
        let stripe_height = (base_y + 4).min(height) - base_y;
        let scan_unit_row = stripe * width;
        for x in 0..width {
            let mut mask = ctx.significant_scan_masks[scan_unit_row + x]
                & !ctx.zero_coding_scan_masks[scan_unit_row + x];
            let top_idx = (base_y + state::COEFFICIENTS_PADDING as usize) * padded_width
                + x
                + state::COEFFICIENTS_PADDING as usize;
            while mask != 0 {
                let bit_y = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if bit_y < stripe_height {
                    let y = base_y + bit_y;
                    let idx = top_idx + bit_y * padded_width;
                    let state = ctx.coefficient_states[idx].0;
                    debug_assert!(state & state::SIGNIFICANCE_MASK != 0);
                    visit(ctx, idx, y, state)?;
                }
            }
        }
    }
    Some(())
}

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod tests;
