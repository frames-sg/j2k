// SPDX-License-Identifier: MIT OR Apache-2.0

//! Packed per-stripe-column state for the normal-neighbor arithmetic path.
//!
//! One `u32` per stripe column (four rows) carries everything the three
//! passes consult, so a coefficient's zero-coding context is a shift and a
//! table load, and a newly significant coefficient updates three words (six
//! at a stripe edge) instead of eight neighbor bytes plus scan masks.
//!
//! Bit layout, for window rows `-1..=4` (the stripe's four rows plus the row
//! above and below) and columns `-1..=1`:
//! - `3 * (row + 1) + (col + 1)`: significance of that neighbor (bits 0-17);
//! - 18: sign of row -1; `19 + 3 * row` for rows 0-4: sign of the column's
//!   own coefficient in that row (bits 19, 22, 25, 28, 31);
//! - `20 + 3 * row`, rows 0-3: magnitude refinement has run (bits 20-29);
//! - `21 + 3 * row`, rows 0-3: coded in this bitplane's significance
//!   propagation pass (bits 21-30).
//!
//! Shifting a word right by `3 * row` aligns row `row`'s 3x3 neighborhood
//! with bits 0-8 and its own refinement and visit bits with bits 20 and 21.
//! Sign bits are only ever set together with the matching significance bit.

use super::super::build::SubBandType;
use j2k_codec_math::classic::{
    SIGN_CONTEXT_LOOKUP, ZERO_CTX_HH_LOOKUP, ZERO_CTX_HL_LOOKUP, ZERO_CTX_LL_LH_LOOKUP,
};

/// The coefficient's own significance within a row-aligned window.
pub(in crate::j2c) const SIGMA_THIS: u32 = 1 << 4;
/// The eight neighbors within a row-aligned window.
pub(in crate::j2c) const SIGMA_NEIGHBOURS: u32 = 0x1EF;
/// Magnitude refinement has run, row-aligned.
pub(in crate::j2c) const MU_THIS: u32 = 1 << 20;
/// Coded in this bitplane's significance propagation pass, row-aligned.
pub(in crate::j2c) const PI_THIS: u32 = 1 << 21;
/// All four rows' `PI_THIS` bits.
pub(in crate::j2c) const PI_ALL: u32 = PI_THIS | PI_THIS << 3 | PI_THIS << 6 | PI_THIS << 9;
/// Bit 0 of each of a stripe's four row windows.
pub(in crate::j2c) const ROW_BITS: u32 = 0x249;

/// Rows neither significant nor coded in this bitplane's significance pass.
#[expect(clippy::inline_always, reason = "Tier-1 coefficient-loop hot path")]
#[inline(always)]
pub(in crate::j2c) fn uncoded_rows(own: u32) -> u32 {
    !(own >> SIGMA_THIS.trailing_zeros() | own >> PI_THIS.trailing_zeros()) & ROW_BITS
}

/// Uncoded rows with a significant neighbour.
#[expect(clippy::inline_always, reason = "Tier-1 coefficient-loop hot path")]
#[inline(always)]
pub(in crate::j2c) fn propagation_rows(own: u32) -> u32 {
    let any_in_row = own | own >> 1 | own >> 2;
    let neighbors = any_in_row | any_in_row >> 6 | own >> 3 | own >> 5;
    neighbors & uncoded_rows(own)
}

/// Flag and top-row coefficient indices of column 0 in `stripe`, and the
/// [`ROW_BITS`] of the rows the stripe holds.
pub(in crate::j2c) fn stripe_start(
    height: usize,
    row_stride: usize,
    stripe_index: usize,
) -> (usize, usize, u32) {
    let rows = (height - 4 * stripe_index).min(4);
    (
        (stripe_index + 1) * row_stride + 1,
        (4 * stripe_index + 1) * row_stride + 1,
        ROW_BITS & ((1 << (3 * rows)) - 1),
    )
}

/// Zero-coding context label for a row-aligned 3x3 window (bits 0-8, the
/// centre ignored), derived from the byte-indexed Table D.1 lookups.
const fn zero_coding_window_table(byte_table: &[u8; 256]) -> [u8; 512] {
    const fn bit(window: usize, index: usize) -> usize {
        (window >> index) & 1
    }
    let mut table = [0_u8; 512];
    let mut window = 0;
    while window < 512 {
        // Neighbor byte, MSB to LSB: TL, T, TR, L, BL, R, BR, B.
        let byte = (bit(window, 0) << 7)
            | (bit(window, 1) << 6)
            | (bit(window, 2) << 5)
            | (bit(window, 3) << 4)
            | (bit(window, 6) << 3)
            | (bit(window, 5) << 2)
            | (bit(window, 8) << 1)
            | bit(window, 7);
        table[window] = byte_table[byte];
        window += 1;
    }
    table
}

static ZERO_CODING_LL_LH: [u8; 512] = zero_coding_window_table(&ZERO_CTX_LL_LH_LOOKUP);
static ZERO_CODING_HL: [u8; 512] = zero_coding_window_table(&ZERO_CTX_HL_LOOKUP);
static ZERO_CODING_HH: [u8; 512] = zero_coding_window_table(&ZERO_CTX_HH_LOOKUP);

pub(in crate::j2c) fn zero_coding_table(sub_band_type: SubBandType) -> &'static [u8; 512] {
    match sub_band_type {
        SubBandType::LowLow | SubBandType::LowHigh => &ZERO_CODING_LL_LH,
        SubBandType::HighLow => &ZERO_CODING_HL,
        SubBandType::HighHigh => &ZERO_CODING_HH,
    }
}

/// Zero-coding context label for the row of the column word `flags` whose
/// window starts at bit `shift` (three times the row).
#[expect(
    clippy::inline_always,
    reason = "Tier-1 context lookup is a measured coefficient-loop hot path"
)]
#[inline(always)]
pub(in crate::j2c) fn zero_coding_label(table: &[u8; 512], flags: u32, shift: u32) -> u8 {
    table[((flags >> shift) & SIGMA_NEIGHBOURS) as usize]
}

// The north, west, east and south significance bits already occupy bits
// 1, 3, 5 and 7 of the window. Put each sign in the bit below it and
// translate to Table D.3's pair order and encoding once at compile time.
static SIGN_WINDOW: [(u8, u8); 256] = {
    let mut table = [(0, 0); 256];
    let mut window = 0;
    while window < 256 {
        let mut index = 0;
        let mut shift = 0;
        while shift < 8 {
            // Table D.3 uses 0 for insignificant, 1 for positive, 2 for negative.
            let pair = (window >> shift) & 3;
            index = (index << 2) | if pair < 2 { 0 } else { pair - 1 };
            shift += 2;
        }
        table[window] = SIGN_CONTEXT_LOOKUP[index];
        window += 1;
    }
    table
};

/// Sign-coding context label and XOR bit (Table D.3) for the row whose window
/// starts at bit `shift`, from the column word and its left and right neighbors.
#[expect(
    clippy::inline_always,
    reason = "Tier-1 context lookup is a measured coefficient-loop hot path"
)]
#[inline(always)]
pub(in crate::j2c) fn sign_coding_label(flags: u32, left: u32, right: u32, shift: u32) -> (u8, u8) {
    let window = flags >> shift;
    // The stripe above supplies row zero's north sign in bit 18.
    let north = if shift == 0 {
        flags >> 18
    } else {
        window >> 16
    };
    let index = (window & 0xaa)
        | (north & 1)
        | ((window >> 16) & 64)
        | ((left >> shift >> 17) & 4)
        | ((right >> shift >> 15) & 16);
    SIGN_WINDOW[index as usize]
}

/// Record that the row at window shift `shift` (three times the row) of the
/// column word at `index` became significant
/// with sign `sign`. The column's own word is the caller's register copy
/// `own`; neighbor words are updated in `flags`, whose row stride is
/// `stride` (one padding column and one padding stripe on every side).
#[expect(clippy::inline_always, reason = "Tier-1 coefficient-loop hot path")]
#[inline(always)]
pub(in crate::j2c) fn set_significant(
    flags: &mut [u32],
    own: &mut u32,
    index: usize,
    stride: usize,
    shift: u32,
    sign: u32,
) {
    *own |= (SIGMA_THIS | sign << 19) << shift;
    flags[index - 1] |= (1 << 5) << shift;
    flags[index + 1] |= (1 << 3) << shift;
    if shift == 0 {
        // Row 4 of the stripe above: significance bits 15-17, sign bit 31.
        let north = index - stride;
        flags[north - 1] |= 1 << 17;
        flags[north] |= 1 << 16 | sign << 31;
        flags[north + 1] |= 1 << 15;
    } else if shift == 9 {
        // Row -1 of the stripe below: significance bits 0-2, sign bit 18.
        let south = index + stride;
        flags[south - 1] |= 1 << 2;
        flags[south] |= 1 << 1 | sign << 18;
        flags[south + 1] |= 1;
    }
}
