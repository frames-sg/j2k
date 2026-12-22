// SPDX-License-Identifier: MIT OR Apache-2.0

//! `MagSgn` decoding of two quads at a time in 16-bit lanes, for blocks with
//! at most [`MAX_NARROW_MISSING_MSBS`] missing MSBs.
//!
//! The rows accept a quad only when `u_q <= missing_msbs + 2`, at most 15
//! here, so every sample takes at most 15 bits and its `v_n` fits 16 bits. A
//! pair's eight samples then take at most 120 bits, which with the first
//! sample's bit offset fit one 16-byte window, so the pair needs one window
//! and one bit count instead of one of each per quad. The reconstruction
//! shift `29 - missing_msbs` is at least 16, so each 32-bit sample is its
//! 16-bit counterpart in the high half. Every lane computes exactly what
//! [`super::decode_quad_pair`] computes for it.
//!
//! Lane `k` of the vector is sample `k % 4` of quad `k / 4`, in bitstream
//! order. Every shift count stays below 16, where all SIMD levels agree.

use fearless_simd::{u16x8, u32x4, u64x2, u8x16, Bytes, Select, Simd, SimdBase};

use super::super::super::readers::FlatBitReader;
use super::{DirectOutput, Lanes};

/// Largest `missing_msbs` the 16-bit rows decode.
pub(in super::super) const MAX_NARROW_MISSING_MSBS: u32 = 13;

/// The 16-bit lane constants of [`Lanes`].
#[derive(Clone, Copy)]
pub(super) struct NarrowLanes<S: Simd> {
    /// Bytes of a packed `inf0 | u_q0 << 16 | inf1 << 32 | u_q1 << 48` word
    /// that spread each quad's `inf` and `u_q` over its four lanes.
    inf_bytes: u8x16<S>,
    u_q_bytes: u8x16<S>,
    sig_bits: u16x8<S>,
    emb_k_bits: u16x8<S>,
    emb_1_bits: u16x8<S>,
    /// A lane's byte offset `k` times this, plus `pair_offsets`, indexes
    /// bytes `k` and `k + 1` of the window.
    pair_spread: u16x8<S>,
    pair_offsets: u16x8<S>,
}

impl<S: Simd> NarrowLanes<S> {
    #[expect(
        clippy::inline_always,
        reason = "constant setup hoisted into row loops"
    )]
    #[inline(always)]
    pub(super) fn new(simd: S) -> Self {
        Self {
            inf_bytes: u8x16::from_slice(simd, &[0, 1, 0, 1, 0, 1, 0, 1, 4, 5, 4, 5, 4, 5, 4, 5]),
            u_q_bytes: u8x16::from_slice(simd, &[2, 3, 2, 3, 2, 3, 2, 3, 6, 7, 6, 7, 6, 7, 6, 7]),
            sig_bits: u16x8::from_slice(simd, &[0x10, 0x20, 0x40, 0x80, 0x10, 0x20, 0x40, 0x80]),
            emb_k_bits: u16x8::from_slice(
                simd,
                &[
                    0x1000, 0x2000, 0x4000, 0x8000, 0x1000, 0x2000, 0x4000, 0x8000,
                ],
            ),
            emb_1_bits: u16x8::from_slice(
                simd,
                &[0x100, 0x200, 0x400, 0x800, 0x100, 0x200, 0x400, 0x800],
            ),
            pair_spread: u16x8::splat(simd, 0x0101),
            pair_offsets: u16x8::splat(simd, 0x0100),
        }
    }
}

/// Two quads' 16-bit samples and `v_n` values, from the packed
/// `inf0 | u_q0 << 16 | inf1 << 32 | u_q1 << 48` word.
#[expect(clippy::inline_always, reason = "per-pair hot path")]
#[inline(always)]
fn decode_quad_pair<S: Simd>(
    lanes: &Lanes<S>,
    magsgn: &mut FlatBitReader<'_>,
    packed: u64,
    magnitude_shift: u32,
) -> (u16x8<S>, u16x8<S>) {
    let simd = lanes.simd;
    let narrow = &lanes.narrow;
    let zero = u16x8::splat(simd, 0);
    let ones = u16x8::splat(simd, u16::MAX);
    let symbols = u64x2::splat(simd, packed).bitcast::<u8x16<S>>();
    let inf: u16x8<S> = symbols
        .swizzle_dyn_within_blocks(narrow.inf_bytes)
        .bitcast();
    let u_q: u16x8<S> = symbols
        .swizzle_dyn_within_blocks(narrow.u_q_bytes)
        .bitcast();
    // All ones in the lanes whose bit of `inf` is set.
    let flag = |bits: u16x8<S>| (inf & bits).simd_eq(zero).select(zero, ones);
    let significant = flag(narrow.sig_bits);
    let emb_k = flag(narrow.emb_k_bits);
    let emb_1 = flag(narrow.emb_1_bits);
    // `u_q - emb_k`; `u_q` is at least one.
    let m_n = (u_q + emb_k) & significant;

    // Inclusive prefix sum over both quads, then each lane's bit offset.
    let pairs = m_n + zero.slide::<7>(m_n);
    let quads = pairs + zero.slide::<6>(pairs);
    let inclusive = quads + zero.slide::<4>(quads);
    let first = magsgn.position();
    let (window, bit) = magsgn.window16(first);
    let window = u8x16::load_array_ref(simd, window);
    magsgn.advance_to(first + usize::from(inclusive.to_array()[7]));
    #[expect(clippy::cast_possible_truncation, reason = "bit offset below 8")]
    let positions = zero.slide::<7>(inclusive) + u16x8::splat(simd, bit as u16);

    // Lane bits `positions..positions + 16` from bytes `k`, `k + 1` and
    // `k + 2` of the window, `k = positions / 8`. A byte past the window
    // (index 16) lands only above the lane's `m_n` bits, which are masked
    // off below.
    let shift = positions & 7;
    let low_index = (positions >> 3) * narrow.pair_spread + narrow.pair_offsets;
    let high_index = low_index + narrow.pair_spread;
    let low: u16x8<S> = window
        .swizzle_dyn_within_blocks(low_index.bitcast::<u8x16<S>>())
        .bitcast();
    let high: u16x8<S> = window
        .swizzle_dyn_within_blocks(high_index.bitcast::<u8x16<S>>())
        .bitcast();
    let ms_val = (low >> shift) | (high << (u16x8::splat(simd, 8) - shift));

    let mask = !(ones << m_n);
    let e1 = (emb_1 & 1) << m_n;
    let v_n = ((ms_val & mask) | e1 | 1) & significant;
    let magnitude = (v_n + 2) << magnitude_shift;
    (((ms_val << 15) | magnitude) & significant, v_n)
}

/// [`super::decode_two_quads_direct`] in 16-bit lanes, for
/// `missing_msbs <= MAX_NARROW_MISSING_MSBS`. `packed` is
/// `inf0 | u_q0 << 16 | inf1 << 32 | u_q1 << 48` of `quads`.
#[expect(clippy::inline_always, reason = "two-quad direct-output hot step")]
#[inline(always)]
pub(super) fn decode_two_quads_direct<O: DirectOutput<S>, S: Simd>(
    lanes: &Lanes<S>,
    magsgn: &mut FlatBitReader<'_>,
    quads: [(u32, u32); 2],
    packed: u64,
    missing_msbs: u32,
    output: O,
) -> Option<(O::Row, O::Row, u32x4<S>)> {
    let [(inf0, uq0), (inf1, uq1)] = quads;
    if uq0 > missing_msbs + 2 || uq1 > missing_msbs + 2 {
        return None;
    }

    let simd = lanes.simd;
    if (inf0 | inf1) & 0xF0 == 0 {
        let zero = output.zero_row(lanes);
        return Some((zero, zero, u32x4::splat(simd, 0)));
    }

    // `inf` is a 16-bit table symbol and `u_q` was just bounded, so the
    // fields of `packed` do not overlap.
    // The reconstruction shift `29 - missing_msbs`, less the 16 bits below
    // the 16-bit samples.
    let magnitude_shift = MAX_NARROW_MISSING_MSBS - missing_msbs;
    let (samples, v_n) = decode_quad_pair(lanes, magsgn, packed, magnitude_shift);
    let (row0, row1) = output.narrow_rows(lanes, samples);
    // The bottom-row samples are the odd lanes, the high halves of words.
    Some((row0, row1, v_n.bitcast::<u32x4<S>>() >> 16))
}
