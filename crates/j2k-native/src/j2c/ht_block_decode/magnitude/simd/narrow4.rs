// SPDX-License-Identifier: MIT OR Apache-2.0

//! `MagSgn` decoding of two quad pairs (four quads) at a time in 16-bit
//! lanes, for blocks with at most [`MAX_NARROW_MISSING_MSBS`] missing MSBs,
//! with no variable shifts.
//!
//! Each 128-bit block of the 16-lane vector holds one pair, laid out as in
//! [`super::narrow`]: lane `k` of a block is sample `k % 4` of the pair's
//! quad `k / 4`, in bitstream order. Each block takes its pair's 16-byte
//! window, so the byte gathers stay within blocks. The variable shifts of
//! [`super::narrow`] become multiplies by powers of two looked up with byte
//! swizzles, which x86 has (`pshufb` and `pmullw`) where its 16-bit variable
//! shifts would be emulated one lane at a time. Every lane computes exactly
//! what [`super::narrow`] computes for it, and every swizzle index is either
//! in range or reads a zero table byte on every SIMD level.

use fearless_simd::{
    u16x16, u16x8, u32x4, u32x8, u64x2, u8x16, u8x32, Bytes, Select, Simd, SimdBase,
};

use super::super::super::readers::FlatBitReader;
use super::{DirectOutput, Lanes, MAX_NARROW_MISSING_MSBS};

/// The lane constants of [`decode_two_pairs`].
#[derive(Clone, Copy)]
pub(super) struct Narrow4Lanes<S: Simd> {
    /// Bytes of four words (`t | u_q << 16`, two per pair) that spread each
    /// quad's `t` and `u_q` over its four lanes in its pair's block.
    inf_bytes: u8x32<S>,
    u_q_bytes: u8x32<S>,
    sig_bits: u16x16<S>,
    emb_k_bits: u16x16<S>,
    emb_1_bits: u16x16<S>,
    /// `0x0101`: a lane's byte offset `k` times this, plus `0x0100`, indexes
    /// bytes `k` and `k + 1` of its window.
    pair_spread: u16x16<S>,
    pair_offsets: u16x16<S>,
    /// `0xFF, 0x7F, .., 0x01`: byte `s` of this, with byte 0 (`0xFF`) above
    /// it, plus `0x0101` is `2^(8 - s)`.
    bit_multipliers: u8x32<S>,
    /// `2^k` in byte `k < 8` and zeros in bytes 8-15.
    powers: u8x32<S>,
    /// `0xF800`: added to `m_n * 0x0101`, the high byte of a lane indexes
    /// byte `m_n - 8` of [`Self::powers`] for `m_n >= 8`, and below that
    /// `0xF8..=0xFF`, which reads zero both where such indices read zero and
    /// where they wrap to bytes 8-15.
    power_offsets: u16x16<S>,
}

/// A quad's four sample bits repeated over the four quads' lanes.
const fn lane_bits([a, b, c, d]: [u16; 4]) -> [u16; 16] {
    [a, b, c, d, a, b, c, d, a, b, c, d, a, b, c, d]
}

impl<S: Simd> Narrow4Lanes<S> {
    #[expect(
        clippy::inline_always,
        reason = "constant setup hoisted into row loops"
    )]
    #[inline(always)]
    pub(super) fn new(simd: S) -> Self {
        Self {
            inf_bytes: u8x32::from_slice(
                simd,
                &[
                    0, 1, 0, 1, 0, 1, 0, 1, 4, 5, 4, 5, 4, 5, 4, 5, //
                    8, 9, 8, 9, 8, 9, 8, 9, 12, 13, 12, 13, 12, 13, 12, 13,
                ],
            ),
            u_q_bytes: u8x32::from_slice(
                simd,
                &[
                    2, 3, 2, 3, 2, 3, 2, 3, 6, 7, 6, 7, 6, 7, 6, 7, //
                    10, 11, 10, 11, 10, 11, 10, 11, 14, 15, 14, 15, 14, 15, 14, 15,
                ],
            ),
            sig_bits: u16x16::from_slice(simd, &lane_bits([0x10, 0x20, 0x40, 0x80])),
            emb_k_bits: u16x16::from_slice(simd, &lane_bits([0x1000, 0x2000, 0x4000, 0x8000])),
            emb_1_bits: u16x16::from_slice(simd, &lane_bits([0x100, 0x200, 0x400, 0x800])),
            pair_spread: u16x16::splat(simd, 0x0101),
            pair_offsets: u16x16::splat(simd, 0x0100),
            bit_multipliers: u8x32::from_slice(
                simd,
                &[
                    0xFF, 0x7F, 0x3F, 0x1F, 0x0F, 0x07, 0x03, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, //
                    0xFF, 0x7F, 0x3F, 0x1F, 0x0F, 0x07, 0x03, 0x01, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
            ),
            powers: u8x32::from_slice(
                simd,
                &[
                    1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0, //
                    1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
            ),
            power_offsets: u16x16::splat(simd, 0xF800),
        }
    }
}

/// All ones in the lanes whose `bits` of `inf` are clear. A function, not a
/// closure: a closure the compiler leaves out of line loses the SIMD level's
/// target features, and every vector operation in it becomes a call.
#[expect(clippy::inline_always, reason = "two-pair hot path")]
#[inline(always)]
fn clear_lanes<S: Simd>(inf: u16x16<S>, bits: u16x16<S>) -> u16x16<S> {
    let zero = u16x16::splat(inf.simd, 0);
    (inf & bits)
        .simd_eq(zero)
        .select(u16x16::splat(inf.simd, u16::MAX), zero)
}

/// Two pairs' 16-bit samples and `v_n` values from their four words
/// (`t | u_q << 16`, every `u_q` at most `MAX_NARROW_MISSING_MSBS + 2`).
#[expect(clippy::inline_always, reason = "two-pair hot path")]
#[inline(always)]
fn decode_two_pairs<S: Simd>(
    lanes: &Lanes<S>,
    magsgn: &mut FlatBitReader<'_>,
    words: u32x4<S>,
    magnitude_shift: u32,
) -> (u16x16<S>, u16x16<S>) {
    let simd = lanes.simd;
    let narrow = &lanes.narrow4;
    let zero = u16x16::splat(simd, 0);
    let words = words.bitcast::<u8x16<S>>();
    let symbols = simd.combine_u8x16(words, words);
    let inf: u16x16<S> = symbols
        .swizzle_dyn_within_blocks(narrow.inf_bytes)
        .bitcast();
    let u_q: u16x16<S> = symbols
        .swizzle_dyn_within_blocks(narrow.u_q_bytes)
        .bitcast();
    // The masks are all ones where a flag is clear, and are taken inverted
    // (`and not`).
    let insignificant = clear_lanes(inf, narrow.sig_bits);
    let no_emb_k = clear_lanes(inf, narrow.emb_k_bits);
    let no_emb_1 = clear_lanes(inf, narrow.emb_1_bits);
    // `u_q - emb_k`: `u_q - 1` less -1 where `emb_k` is clear. `u_q` is at
    // least one.
    let m_n = ((u_q - 1) - no_emb_k) & !insignificant;

    // Inclusive prefix sums within each pair, then each lane's bit offset.
    let pairs = m_n + zero.slide_within_blocks::<7>(m_n);
    let quads = pairs + zero.slide_within_blocks::<6>(pairs);
    let inclusive = quads + zero.slide_within_blocks::<4>(quads);
    let totals = inclusive.to_array();
    let first = magsgn.position();
    let second = first + usize::from(totals[7]);
    let (window0, bit0) = magsgn.window16(first);
    let window0 = u8x16::load_array_ref(simd, window0);
    let (window1, bit1) = magsgn.window16(second);
    let window = simd.combine_u8x16(window0, u8x16::load_array_ref(simd, window1));
    magsgn.advance_to(second + usize::from(totals[15]));
    #[expect(clippy::cast_possible_truncation, reason = "bit offsets below 8")]
    let window_offsets = simd.combine_u16x8(
        u16x8::splat(simd, bit0 as u16),
        u16x8::splat(simd, bit1 as u16),
    );
    let positions = zero.slide_within_blocks::<7>(inclusive) + window_offsets;

    // Lane bits `positions..positions + 16` from bytes `k`, `k + 1` and
    // `k + 2` of the window, `k = positions / 8`: as in `narrow`, a byte past
    // the window lands only above the lane's `m_n` bits. `narrow` shifts
    // bytes `k, k + 1` (`low`) right by `s = positions % 8` and bytes
    // `k + 1, k + 2` (`high`) left by `8 - s`; here both are multiplied by
    // `2^(8 - s)`, and `low`'s product is shifted down by 8.
    let low_index = (positions >> 3) * narrow.pair_spread + narrow.pair_offsets;
    let high_index = low_index + narrow.pair_spread;
    let low: u16x16<S> = window
        .swizzle_dyn_within_blocks(low_index.bitcast::<u8x32<S>>())
        .bitcast();
    let high: u16x16<S> = window
        .swizzle_dyn_within_blocks(high_index.bitcast::<u8x32<S>>())
        .bitcast();
    let multiplier = narrow
        .bit_multipliers
        .swizzle_dyn_within_blocks((positions & 7).bitcast::<u8x32<S>>())
        .bitcast::<u16x16<S>>()
        + narrow.pair_spread;
    let ms_val = (high * multiplier) | ((low * multiplier) >> 8);

    // `2^m_n` (`m_n <= 15`) from its byte in the low or the high half.
    let power_index = m_n * narrow.pair_spread + narrow.power_offsets;
    let power: u16x16<S> = narrow
        .powers
        .swizzle_dyn_within_blocks(power_index.bitcast::<u8x32<S>>())
        .bitcast();
    let v_n = ((ms_val & (power - 1)) | (power & !no_emb_1) | 1) & !insignificant;
    let magnitude = (v_n + 2) << magnitude_shift;
    (((ms_val << 15) | magnitude) & !insignificant, v_n)
}

/// Decode two full-width pairs from their four words (`t | u_q << 16`) into
/// their two output rows of eight samples, and return the bottom-row `v_n`
/// of their eight columns. Every `u_q` is at most `missing_msbs + 2`, and
/// `missing_msbs <= MAX_NARROW_MISSING_MSBS`. Quads with no significant
/// sample decode to zeros; callers skip pairs with none.
#[expect(clippy::inline_always, reason = "two-pair direct-output hot step")]
#[inline(always)]
pub(super) fn decode_two_pairs_direct<O: DirectOutput<S>, S: Simd>(
    lanes: &Lanes<S>,
    magsgn: &mut FlatBitReader<'_>,
    words: u32x4<S>,
    missing_msbs: u32,
    output: O,
) -> (O::Row8, O::Row8, u32x8<S>) {
    // The reconstruction shift `29 - missing_msbs`, less the 16 bits below
    // the 16-bit samples.
    let magnitude_shift = MAX_NARROW_MISSING_MSBS - missing_msbs;
    let (samples, v_n) = decode_two_pairs(lanes, magsgn, words, magnitude_shift);
    let (row0, row1) = output.narrow_rows8(lanes, samples);
    // The bottom-row samples are the odd lanes, the high halves of words.
    (row0, row1, v_n.bitcast::<u32x8<S>>() >> 16)
}

/// The folded `v_n` words of two pairs from their bottom row and the
/// previous pair's (`carry`), which then becomes the second pair's: each
/// word is `v_n_scratch[2i] | v_n_scratch[2i + 1] << 32` of the stored-row
/// walkers.
#[expect(clippy::inline_always, reason = "two-pair hot step")]
#[inline(always)]
pub(super) fn fold_two_pairs<S: Simd>(simd: S, bottom: u32x8<S>, carry: &mut u32x4<S>) -> [u64; 2] {
    let (first, second) = simd.split_u32x8(bottom);
    // As for one pair: lanes 0 and 2 of each fold are its pair's words.
    let folded0 = carry.slide_within_blocks::<3>(first) | first;
    let folded1 = first.slide_within_blocks::<3>(second) | second;
    *carry = second;
    folded0.unzip_low(folded1).bitcast::<u64x2<S>>().to_array()
}
