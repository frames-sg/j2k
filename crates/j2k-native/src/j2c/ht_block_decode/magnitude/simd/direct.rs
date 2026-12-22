// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cleanup-only rows that publish their samples directly: each quad pair's
//! cleanup symbols and `MagSgn` samples are decoded together and stored
//! straight to the output rows.
//!
//! The pair loop keeps as little state live as it can, so the decoder state
//! stays in registers: the row above's symbols and `v_n` values are one
//! [`PairState`] row that each pair reads and then overwrites, and a block's
//! last row of an odd height takes its own copy of the loop instead of a
//! per-pair check.

use fearless_simd::{u32x4, u64x2, Bytes, Simd, SimdBase};

use super::super::super::cleanup::{decode_initial_pair_symbols, decode_pair_symbols};
use super::super::super::readers::{FlatBitReader, FlatVlcReader, MelDecoder};
use super::{decode_two_quads_direct, narrow, DirectOutput, Lanes, MAX_NARROW_MISSING_MSBS};

/// One quad pair's running state, `[t0, t1, v_n0, v_n1]`: the `t` symbols of
/// its two quads in the latest quad row, and the folded bottom-row `v_n` of
/// its two column pairs (`v_n_scratch[2i]` and `[2i + 1]` of the stored-row
/// walkers), which the next quad row's contexts and `kappa` read.
type PairState = [u32; 4];

/// Words of [`PairState`] the direct rows of a `width`-wide block use: one
/// per quad pair and a sentinel after the row.
pub(in super::super) fn direct_state_words(width: u32) -> usize {
    (width as usize / 4).saturating_add(1).saturating_mul(4)
}

/// One quad row of direct output, sliced to the row's quad pairs, so the
/// pair loop needs no bounds checks.
struct Rows<'o, T> {
    first: &'o mut [[T; 4]],
    /// As long as `first` when the row has two sample rows, else unused.
    second: &'o mut [[T; 4]],
    /// The row above's state on entry, this row's on exit, and the sentinel.
    state: &'o mut [PairState],
    /// The symbol row, for outputs that keep one ([`DirectOutput::SYMBOL_ROWS`]).
    symbols: &'o mut [[u16; 4]],
}

/// `kappa` for a non-initial quad: `E_max` of the four bottom-row samples
/// above it when the quad has two or more significant samples, which the
/// non-initial VLC table flags in bit 0 of `t`, else 1.
#[expect(clippy::inline_always, reason = "per-quad hot path")]
#[inline(always)]
fn kappa(t: u32, above: u32) -> u32 {
    if t & 1 != 0 {
        (above | 2).ilog2()
    } else {
        1
    }
}

/// Decode a pair's two quads, store its samples, and fold its bottom-row
/// `v_n` into its state as the stored-row walkers do. `carry` holds the
/// previous pair's bottom row; its last lane is the `v_n` carried into this
/// pair's first column pair.
#[expect(
    clippy::cast_possible_truncation,
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "16-bit symbol fields and the 32-bit halves of the folded word; per-pair hot step"
)]
#[inline(always)]
fn decode_pair<O: DirectOutput<S>, S: Simd, const NARROW: bool, const TWO_ROWS: bool>(
    lanes: &Lanes<S>,
    magsgn: &mut FlatBitReader<'_>,
    rows: &mut Rows<'_, O::Sample>,
    index: usize,
    symbols: [u32; 4],
    u_q: [u32; 2],
    missing_msbs: u32,
    output: O,
    carry: &mut u32x4<S>,
) -> Option<()> {
    let [t0, u0, t1, u1] = symbols;
    let quads = [(t0, u_q[0]), (t1, u_q[1])];
    let (samples0, samples1, bottom) = if NARROW {
        // `inf` is a 16-bit symbol; a `u_q` past 16 bits fails the bound
        // check before the packed word is read.
        let packed = u64::from(t0 | (u_q[0] << 16)) | (u64::from(t1 | (u_q[1] << 16)) << 32);
        narrow::decode_two_quads_direct::<O, S>(lanes, magsgn, quads, packed, missing_msbs, output)?
    } else {
        decode_two_quads_direct::<O, S>(lanes, magsgn, quads, missing_msbs, output)?
    };
    O::store(samples0, rows.first.get_mut(index)?);
    if TWO_ROWS {
        O::store(samples1, rows.second.get_mut(index)?);
    }
    if O::SYMBOL_ROWS {
        *rows.symbols.get_mut(index)? = [t0 as u16, u0 as u16, t1 as u16, u1 as u16];
    }
    // `[carry, c0, c1, c2] | [c0, c1, c2, c3]`: lanes 0 and 2 are the pair's
    // `[carry | c0, c1 | c2]`, extracted as one 64-bit word.
    let folded = carry.slide_within_blocks::<3>(bottom) | bottom;
    let [v_n, _] = folded.unzip_low(folded).bitcast::<u64x2<S>>().to_array();
    *rows.state.get_mut(index)? = [t0, t1, v_n as u32, (v_n >> 32) as u32];
    *carry = bottom;
    Some(())
}

/// The symbols and `u_q` values of the initial row's next pair.
#[expect(clippy::inline_always, reason = "per-pair hot step")]
#[inline(always)]
fn first_row_symbols(
    mel: &mut MelDecoder<'_>,
    vlc: &mut FlatVlcReader<'_>,
    run: &mut i32,
    c_q: &mut u32,
) -> Option<([u32; 4], [u32; 2])> {
    // Two quads in zero context inside one MEL run of zeros code no VLC,
    // U-VLC or MagSgn bits: skip to the symbols they decode to (the initial
    // row's `u` values start at one).
    let symbols = if *c_q == 0 && *run >= 4 {
        *run -= 4;
        [0, 1, 0, 1]
    } else {
        decode_initial_pair_symbols::<true, _>(mel, vlc, run, c_q, true)?
    };
    Some((symbols, [symbols[1], symbols[3]]))
}

/// The symbols and `u_q` values of non-initial-row pair `index`, from the
/// row above's state at that pair and the next.
#[expect(clippy::inline_always, reason = "per-pair hot step")]
#[inline(always)]
fn row_symbols(
    mel: &mut MelDecoder<'_>,
    vlc: &mut FlatVlcReader<'_>,
    run: &mut i32,
    c_q: &mut u32,
    state: &[PairState],
    index: usize,
) -> Option<([u32; 4], [u32; 2])> {
    let [t0_above, t1_above, v_n0, v_n1] = *state.get(index)?;
    let [t0_next, _, v_n2, _] = *state.get(index + 1)?;
    let above = |k: usize| match k {
        0 => t0_above,
        2 => t1_above,
        _ => t0_next,
    };
    // As in the first row; zero context also needs the bits of the row above
    // that `decode_pair_symbols` reads.
    let symbols =
        if *c_q == 0 && *run >= 4 && (t0_above | t1_above) & 0xA0 == 0 && t0_next & 0x20 == 0 {
            *run -= 4;
            [0; 4]
        } else {
            decode_pair_symbols::<true, _>(mel, vlc, run, c_q, above, true)?
        };
    let [t0, u0, t1, u1] = symbols;
    Some((
        symbols,
        [u0 + kappa(t0, v_n0 | v_n1), u1 + kappa(t1, v_n1 | v_n2)],
    ))
}

/// Decode a quad row and return its last bottom row. `FIRST` selects the
/// initial row's symbols. Each pair's samples are decoded before the next
/// pair's symbols: on an Apple M5 Max, decoding the symbols one pair ahead
/// made single-threaded decodes on its Super cores 1 to 4% slower and gained
/// nothing on the others.
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "row walker inlined into the dispatched SIMD level"
)]
#[inline(always)]
fn decode_row<
    O: DirectOutput<S>,
    S: Simd,
    const NARROW: bool,
    const TWO_ROWS: bool,
    const FIRST: bool,
>(
    lanes: &Lanes<S>,
    mel: &mut MelDecoder<'_>,
    vlc: &mut FlatVlcReader<'_>,
    run: &mut i32,
    magsgn: &mut FlatBitReader<'_>,
    rows: &mut Rows<'_, O::Sample>,
    missing_msbs: u32,
    output: O,
) -> Option<u32x4<S>> {
    let mut c_q = 0;
    let mut carry = u32x4::splat(lanes.simd, 0);
    let pairs = rows.first.len();
    for index in 0..pairs {
        let (symbols, u_q) = if FIRST {
            first_row_symbols(mel, vlc, run, &mut c_q)?
        } else {
            row_symbols(mel, vlc, run, &mut c_q, rows.state, index)?
        };
        decode_pair::<O, S, NARROW, TWO_ROWS>(
            lanes,
            magsgn,
            rows,
            index,
            symbols,
            u_q,
            missing_msbs,
            output,
            &mut carry,
        )?;
    }
    Some(carry)
}

/// Cleanup-only SIMD rows that publish final dequantized coefficients (or
/// the sign-magnitude words refinement passes refine) directly. The readers
/// are opened here, inside the dispatched SIMD level, so their state stays in
/// registers across the pair loop. `state` holds at least
/// [`direct_state_words`] words. `NARROW` decodes in 16-bit lanes
/// ([`narrow`]) and needs `missing_msbs <= MAX_NARROW_MISSING_MSBS`; both
/// lane widths decode the same samples.
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "inlined into the dispatched SIMD level"
)]
#[inline(always)]
pub(in super::super) fn decode_cleanup_and_magnitude_sign_direct_rows<
    O: DirectOutput<S>,
    S: Simd,
    const NARROW: bool,
>(
    simd: S,
    coded_data: &[u8],
    lcup: usize,
    scup: usize,
    flat: &[u8],
    flat_vlc: &[u8],
    scratch: &mut [u16],
    decoded_data: &mut [O::Sample],
    state: &mut [u32],
    missing_msbs: u32,
    width: u32,
    height: u32,
    stride: u32,
    sstr: usize,
    output: O,
) -> Option<()> {
    if NARROW && (missing_msbs > MAX_NARROW_MISSING_MSBS || !output.narrow_supported()) {
        return None;
    }
    let mut mel = MelDecoder::new(coded_data, lcup, scup);
    let mut vlc = FlatVlcReader::new(flat_vlc)?;
    let mut magsgn = FlatBitReader::new(flat)?;
    let mut run = mel.get_run_with::<true>()?;
    let lanes = Lanes::new(simd);
    // `width` is a nonzero multiple of four, the columns of `pairs` pairs.
    let (width, stride) = (width as usize, stride as usize);
    let pairs = width / 4;
    let Some(last_row) = (height as usize).checked_sub(1) else {
        return Some(());
    };
    if stride < width {
        return None;
    }
    let extent = last_row.checked_mul(stride)?.checked_add(width)?;
    let state = state
        .get_mut(..pairs.checked_add(1)?.checked_mul(4)?)?
        .as_chunks_mut::<4>()
        .0;
    // Each chunk holds output rows `y` and `y + 1`, or only `y` for the
    // last row of an odd-height block.
    let output_rows = decoded_data
        .get_mut(..extent)?
        .chunks_mut(stride.checked_mul(2)?);
    for (y, (rows, symbols)) in output_rows.zip(scratch.chunks_exact_mut(sstr)).enumerate() {
        let (first, second) = match rows.split_at_mut_checked(stride) {
            Some((first, second)) => (first, second.get_mut(..width).unwrap_or_default()),
            None => (rows, Default::default()),
        };
        let (pair_symbols, sentinel) = symbols.split_at_mut_checked(4 * pairs)?;
        let two_rows = !second.is_empty();
        let mut rows = Rows {
            first: first.get_mut(..width)?.as_chunks_mut::<4>().0,
            second: second.as_chunks_mut::<4>().0,
            state: &mut *state,
            symbols: if O::SYMBOL_ROWS {
                pair_symbols.as_chunks_mut::<4>().0
            } else {
                Default::default()
            },
        };
        let (lanes, mel, vlc, run, magsgn) = (&lanes, &mut mel, &mut vlc, &mut run, &mut magsgn);
        let carry = match (y == 0, two_rows) {
            (true, true) => decode_row::<O, S, NARROW, true, true>(
                lanes,
                mel,
                vlc,
                run,
                magsgn,
                &mut rows,
                missing_msbs,
                output,
            )?,
            (true, false) => decode_row::<O, S, NARROW, false, true>(
                lanes,
                mel,
                vlc,
                run,
                magsgn,
                &mut rows,
                missing_msbs,
                output,
            )?,
            (false, true) => decode_row::<O, S, NARROW, true, false>(
                lanes,
                mel,
                vlc,
                run,
                magsgn,
                &mut rows,
                missing_msbs,
                output,
            )?,
            (false, false) => decode_row::<O, S, NARROW, false, false>(
                lanes,
                mel,
                vlc,
                run,
                magsgn,
                &mut rows,
                missing_msbs,
                output,
            )?,
        };
        if O::SYMBOL_ROWS {
            sentinel.get_mut(..2)?.fill(0);
        }
        // The sentinel after the row: zero symbols and the last carry.
        *state.get_mut(pairs)? = [0, 0, carry.to_array()[3], 0];
    }
    Some(())
}
