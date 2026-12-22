// SPDX-License-Identifier: MIT OR Apache-2.0

//! The direct rows in two passes over a block: every quad row's cleanup
//! symbols first, then every quad row's `MagSgn` samples.
//!
//! The pair loop of [`super::direct`] keeps the VLC, MEL and `MagSgn`
//! readers live at once. x86-64 has too few registers for that, so the loop
//! spills, and each pair's instructions fill the out-of-order window, which
//! leaves the serial VLC chain and the vector `MagSgn` work of different
//! pairs little room to overlap. Here the first pass runs the VLC chain
//! alone, with the decode tables staying in cache, and stores each pair's
//! `[t0, u0, t1, u1]` in the symbol rows the refinement passes read anyway.
//! The second pass adds `kappa` from the row above's `v_n` and decodes the
//! samples, two pairs at a time in 16-bit lanes when the block allows it
//! ([`super::narrow4`]). Both passes decode exactly what the pair loop
//! decodes, and fail on the same blocks.

use fearless_simd::{i32x4, u16x8, u32x4, Bytes, Select, Simd, SimdBase};

use super::super::super::cleanup::{decode_initial_pair_symbols, decode_pair_symbols};
use super::super::super::readers::{FlatBitReader, FlatVlcReader, MelDecoder};
use super::{decode_checked_pair_direct, narrow4, DirectOutput, Lanes, MAX_NARROW_MISSING_MSBS};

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

/// Decode every quad row's symbols into `rows` (`sstr` entries each, one per
/// quad row): `[t0, u0, t1, u1]` per pair, then a zero sentinel pair.
#[expect(
    clippy::cast_possible_truncation,
    clippy::inline_always,
    reason = "16-bit symbol fields; pass inlined into the dispatched SIMD level"
)]
#[inline(always)]
fn decode_block_symbols(
    mel: &mut MelDecoder<'_>,
    vlc: &mut FlatVlcReader<'_>,
    rows: &mut [u16],
    sstr: usize,
    pairs: usize,
) -> Option<()> {
    let mut run = mel.get_run_with::<true>()?;
    let width = pairs.checked_mul(4)?;
    let mut rows = rows.chunks_exact_mut(sstr);

    let first = rows.next()?;
    let (pair_row, sentinel) = first.split_at_mut_checked(width)?;
    let mut c_q = 0;
    for pair in pair_row.as_chunks_mut::<4>().0 {
        // Two quads in zero context inside one MEL run of zeros code no VLC,
        // U-VLC or MagSgn bits (the initial row's `u` values start at one).
        let symbols = if c_q == 0 && run >= 4 {
            run -= 4;
            [0, 1, 0, 1]
        } else {
            decode_initial_pair_symbols::<true, _>(mel, vlc, &mut run, &mut c_q, true)?
        };
        *pair = symbols.map(|symbol| symbol as u16);
    }
    sentinel.get_mut(..2)?.fill(0);

    let mut above_row: &[u16] = first;
    for row in rows {
        let (pair_row, sentinel) = row.split_at_mut_checked(width)?;
        // This row's pairs over the row above's, with its sentinel.
        let above_pairs = above_row.get(..width + 2)?;
        let mut c_q = 0;
        for (index, pair) in pair_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let above = above_pairs.get(4 * index..4 * index + 6)?;
            let above = |k: usize| u32::from(above[k]);
            // As in the initial row; zero context also needs the bits of the
            // row above that `decode_pair_symbols` reads.
            let symbols = if c_q == 0
                && run >= 4
                && (above(0) | above(2)) & 0xA0 == 0
                && above(4) & 0x20 == 0
            {
                run -= 4;
                [0; 4]
            } else {
                decode_pair_symbols::<true, _>(mel, vlc, &mut run, &mut c_q, above, true)?
            };
            *pair = symbols.map(|symbol| symbol as u16);
        }
        sentinel.get_mut(..2)?.fill(0);
        above_row = row;
    }
    Some(())
}

/// Two non-initial pairs' words `t | u << 16` with `u` replaced by
/// `u_q = u + kappa`, or `None` when a `u_q` exceeds `mmsbp2`. `above` is the
/// row above's folded `v_n` from the pairs' first column pair on: quad `k`
/// reads `above[k] | above[k + 1]`. Every `v_n` of a block the 16-bit lanes
/// decode is below `2^16`, so its `f32` exponent is exact.
#[expect(clippy::inline_always, reason = "two-pair hot path")]
#[inline(always)]
fn add_two_pairs_kappa<S: Simd>(
    simd: S,
    words: u32x4<S>,
    above: &[u32; 5],
    mmsbp2: u32,
) -> Option<u32x4<S>> {
    let [v_n0, v_n1, v_n2, v_n3, v_n4] = *above;
    let joined = u32x4::from_slice(simd, &[v_n0 | v_n1, v_n1 | v_n2, v_n2 | v_n3, v_n3 | v_n4]) | 2;
    let exponent = simd
        .cvt_f32_i32x4(joined.bitcast::<i32x4<S>>())
        .bitcast::<u32x4<S>>()
        >> 23;
    let one = u32x4::splat(simd, 1);
    let kappa = (words & 1)
        .simd_eq(u32x4::splat(simd, 0))
        .select(one, exponent - 127);
    let u_q = (words >> 16) + kappa;
    if simd.any_true_mask32x4(u_q.simd_gt(u32x4::splat(simd, mmsbp2))) {
        return None;
    }
    Some((words & 0xFFFF) | (u_q << 16))
}

/// Two initial-row pairs' words, whose `u` values are their `u_q`, or `None`
/// when one exceeds `mmsbp2`.
#[expect(clippy::inline_always, reason = "two-pair hot path")]
#[inline(always)]
fn check_two_pairs<S: Simd>(simd: S, words: u32x4<S>, mmsbp2: u32) -> Option<u32x4<S>> {
    if simd.any_true_mask32x4((words >> 16).simd_gt(u32x4::splat(simd, mmsbp2))) {
        return None;
    }
    Some(words)
}

/// `u_q` of a pair with no significant sample, which codes no `MagSgn` bits
/// and whose samples and `v_n` are zero: its `u`, plus `kappa` = 1 after the
/// initial row (the non-initial VLC table flags `gamma` only for two or more
/// significant samples). Every check of the samples' bit budget still
/// applies to it.
#[expect(clippy::inline_always, reason = "per-pair hot path")]
#[inline(always)]
fn zero_pair_u_q<const FIRST: bool>(u: [u32; 2]) -> [u32; 2] {
    if FIRST {
        u
    } else {
        u.map(|u| u + 1)
    }
}

/// One quad row of output: its first sample row and, unless it is the last
/// row of an odd-height block, its second, sliced to the row's quad pairs.
struct OutputRows<'o, T> {
    first: &'o mut [[T; 4]],
    second: &'o mut [[T; 4]],
}

impl<T> OutputRows<'_, T> {
    /// Store the samples of the two pairs from `index`.
    #[expect(clippy::inline_always, reason = "two-pair hot path")]
    #[inline(always)]
    fn store_two_pairs<S: Simd, O: DirectOutput<S, Sample = T>, const TWO_ROWS: bool>(
        &mut self,
        index: usize,
        samples: (O::Row8, O::Row8),
    ) -> Option<()> {
        let columns = index..index + 2;
        let first = self.first.get_mut(columns.clone())?.as_flattened_mut();
        O::store8(samples.0, first.first_chunk_mut::<8>()?);
        if TWO_ROWS {
            let second = self.second.get_mut(columns)?.as_flattened_mut();
            O::store8(samples.1, second.first_chunk_mut::<8>()?);
        }
        Some(())
    }

    /// Store the samples of pair `index`.
    #[expect(clippy::inline_always, reason = "per-pair hot path")]
    #[inline(always)]
    fn store_pair<S: Simd, O: DirectOutput<S, Sample = T>, const TWO_ROWS: bool>(
        &mut self,
        index: usize,
        samples: (O::Row, O::Row),
    ) -> Option<()> {
        O::store(samples.0, self.first.get_mut(index)?);
        if TWO_ROWS {
            O::store(samples.1, self.second.get_mut(index)?);
        }
        Some(())
    }
}

/// Decode, store and fold the two pairs from `index` in 16-bit lanes.
#[expect(
    clippy::cast_possible_truncation,
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "the 32-bit halves of the folded words; two-pair hot step"
)]
#[inline(always)]
fn decode_two_pairs<O: DirectOutput<S>, S: Simd, const TWO_ROWS: bool, const FIRST: bool>(
    lanes: &Lanes<S>,
    magsgn: &mut FlatBitReader<'_>,
    rows: &mut OutputRows<'_, O::Sample>,
    symbols: &[[u16; 4]],
    v_n: &mut [u32],
    index: usize,
    carry: &mut u32x4<S>,
    missing_msbs: u32,
    output: O,
) -> Option<()> {
    let simd = lanes.simd;
    let mmsbp2 = missing_msbs + 2;
    // `[t0, u0, t1, u1]` twice: little-endian words `t | u << 16`.
    let pair_symbols = symbols.get(index..index + 2)?.as_flattened();
    let words = u16x8::load_array_ref(simd, pair_symbols.first_chunk::<8>()?).bitcast::<u32x4<S>>();
    let columns = 2 * index;
    if simd.all_true_mask32x4((words & 0xF0).simd_eq(u32x4::splat(simd, 0))) {
        // No significant sample (see `zero_pair_u_q`).
        let u = words >> 16;
        let u_q = if FIRST { u } else { u + 1 };
        if simd.any_true_mask32x4(u_q.simd_gt(u32x4::splat(simd, mmsbp2))) {
            return None;
        }
        let zero = output.zero_row8(lanes);
        rows.store_two_pairs::<S, O, TWO_ROWS>(index, (zero, zero))?;
        *v_n.get_mut(columns..columns + 4)?.first_chunk_mut::<4>()? =
            [carry.to_array()[3], 0, 0, 0];
        *carry = u32x4::splat(simd, 0);
        return Some(());
    }
    let words = if FIRST {
        check_two_pairs(simd, words, mmsbp2)?
    } else {
        let above = v_n.get(columns..columns + 5)?.first_chunk::<5>()?;
        add_two_pairs_kappa(simd, words, above, mmsbp2)?
    };
    let (samples0, samples1, bottom) =
        narrow4::decode_two_pairs_direct::<O, S>(lanes, magsgn, words, missing_msbs, output);
    rows.store_two_pairs::<S, O, TWO_ROWS>(index, (samples0, samples1))?;
    let [v_n0, v_n1] = narrow4::fold_two_pairs(simd, bottom, carry);
    *v_n.get_mut(columns..columns + 4)?.first_chunk_mut::<4>()? = [
        v_n0 as u32,
        (v_n0 >> 32) as u32,
        v_n1 as u32,
        (v_n1 >> 32) as u32,
    ];
    Some(())
}

/// Decode, store and fold pair `index` in 32-bit lanes.
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "per-pair hot step"
)]
#[inline(always)]
fn decode_pair<O: DirectOutput<S>, S: Simd, const TWO_ROWS: bool, const FIRST: bool>(
    lanes: &Lanes<S>,
    magsgn: &mut FlatBitReader<'_>,
    rows: &mut OutputRows<'_, O::Sample>,
    symbols: &[[u16; 4]],
    v_n: &mut [u32],
    index: usize,
    carry: &mut u32x4<S>,
    missing_msbs: u32,
    output: O,
) -> Option<()> {
    let simd = lanes.simd;
    let mmsbp2 = missing_msbs + 2;
    let [t0, u0, t1, u1] = symbols.get(index)?.map(u32::from);
    let columns = 2 * index;
    if (t0 | t1) & 0xF0 == 0 {
        let u_q = zero_pair_u_q::<FIRST>([u0, u1]);
        if u_q[0] > mmsbp2 || u_q[1] > mmsbp2 {
            return None;
        }
        let zero = output.zero_row(lanes);
        rows.store_pair::<S, O, TWO_ROWS>(index, (zero, zero))?;
        *v_n.get_mut(columns..columns + 2)?.first_chunk_mut::<2>()? = [carry.to_array()[3], 0];
        *carry = u32x4::splat(simd, 0);
        return Some(());
    }
    let u_q = if FIRST {
        [u0, u1]
    } else {
        let [a, b, c] = *v_n.get(columns..columns + 3)?.first_chunk::<3>()?;
        [u0 + kappa(t0, a | b), u1 + kappa(t1, b | c)]
    };
    if u_q[0] > mmsbp2 || u_q[1] > mmsbp2 {
        return None;
    }
    let quads = [(t0, u_q[0]), (t1, u_q[1])];
    let (samples0, samples1, bottom) =
        decode_checked_pair_direct::<O, S>(lanes, magsgn, quads, missing_msbs, output);
    rows.store_pair::<S, O, TWO_ROWS>(index, (samples0, samples1))?;
    // `[carry, c0, c1, c2] | [c0, c1, c2, c3]`: lanes 0 and 2 are the pair's
    // `[carry | c0, c1 | c2]`.
    let folded = carry.slide_within_blocks::<3>(bottom) | bottom;
    let [first, _, second, _] = folded.to_array();
    *v_n.get_mut(columns..columns + 2)?.first_chunk_mut::<2>()? = [first, second];
    *carry = bottom;
    Some(())
}

/// Decode one quad row's samples from its symbol row and the row above's
/// folded `v_n` (`v_n[2i]` and `[2i + 1]` per pair, then the last column's
/// carry), replace those with this row's, and store the output rows.
#[expect(
    clippy::inline_always,
    reason = "row walker inlined into the dispatched SIMD level"
)]
#[inline(always)]
fn decode_row_samples<
    O: DirectOutput<S>,
    S: Simd,
    const NARROW: bool,
    const TWO_ROWS: bool,
    const FIRST: bool,
>(
    lanes: &Lanes<S>,
    magsgn: &mut FlatBitReader<'_>,
    rows: &mut OutputRows<'_, O::Sample>,
    symbols: &[[u16; 4]],
    v_n: &mut [u32],
    missing_msbs: u32,
    output: O,
) -> Option<()> {
    let pairs = rows.first.len();
    let mut carry = u32x4::splat(lanes.simd, 0);
    let mut index = 0;
    if NARROW {
        while index + 2 <= pairs {
            decode_two_pairs::<O, S, TWO_ROWS, FIRST>(
                lanes,
                magsgn,
                rows,
                symbols,
                v_n,
                index,
                &mut carry,
                missing_msbs,
                output,
            )?;
            index += 2;
        }
    }
    while index < pairs {
        decode_pair::<O, S, TWO_ROWS, FIRST>(
            lanes,
            magsgn,
            rows,
            symbols,
            v_n,
            index,
            &mut carry,
            missing_msbs,
            output,
        )?;
        index += 1;
    }
    // The last column's `v_n` follows the row, for the last pair below.
    *v_n.get_mut(2 * pairs)? = carry.to_array()[3];
    Some(())
}

/// [`super::decode_cleanup_and_magnitude_sign_direct_rows`] in two passes:
/// the same arguments and, on success, the same output, symbol rows (in
/// `scratch`) and failures. `v_n` holds at least `width / 2 + 1` words.
/// `NARROW` decodes two pairs at a time in 16-bit lanes and needs
/// `missing_msbs <= MAX_NARROW_MISSING_MSBS`.
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "inlined into the dispatched SIMD level"
)]
#[inline(always)]
pub(in super::super) fn decode_cleanup_and_magnitude_sign_two_pass<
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
    v_n: &mut [u32],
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
    // `width` is a nonzero multiple of four, the columns of `pairs` pairs.
    let (width, stride) = (width as usize, stride as usize);
    let pairs = width / 4;
    let quad_rows = (height as usize).div_ceil(2);
    let Some(last_row) = (height as usize).checked_sub(1) else {
        return Some(());
    };
    if stride < width || sstr < width + 2 {
        return None;
    }
    let symbol_rows = scratch.get_mut(..quad_rows.checked_mul(sstr)?)?;
    let v_n = v_n.get_mut(..pairs.checked_mul(2)?.checked_add(1)?)?;

    let mut mel = MelDecoder::new(coded_data, lcup, scup);
    let mut vlc = FlatVlcReader::new(flat_vlc)?;
    decode_block_symbols(&mut mel, &mut vlc, symbol_rows, sstr, pairs)?;

    let mut magsgn = FlatBitReader::new(flat)?;
    let lanes = Lanes::new(simd);
    let extent = last_row.checked_mul(stride)?.checked_add(width)?;
    // Each chunk holds output rows `y` and `y + 1`, or only `y` for the
    // last row of an odd-height block.
    let output_rows = decoded_data
        .get_mut(..extent)?
        .chunks_mut(stride.checked_mul(2)?);
    for (y, (rows, symbols)) in output_rows.zip(symbol_rows.chunks_exact(sstr)).enumerate() {
        let (first, second) = match rows.split_at_mut_checked(stride) {
            Some((first, second)) => (first, second.get_mut(..width).unwrap_or_default()),
            None => (rows, Default::default()),
        };
        let two_rows = !second.is_empty();
        let mut rows = OutputRows {
            first: first.get_mut(..width)?.as_chunks_mut::<4>().0,
            second: second.as_chunks_mut::<4>().0,
        };
        let symbols = symbols.get(..width)?.as_chunks::<4>().0;
        let (lanes, magsgn, rows, v_n) = (&lanes, &mut magsgn, &mut rows, &mut *v_n);
        match (y == 0, two_rows) {
            (true, true) => decode_row_samples::<O, S, NARROW, true, true>(
                lanes,
                magsgn,
                rows,
                symbols,
                v_n,
                missing_msbs,
                output,
            )?,
            (true, false) => decode_row_samples::<O, S, NARROW, false, true>(
                lanes,
                magsgn,
                rows,
                symbols,
                v_n,
                missing_msbs,
                output,
            )?,
            (false, true) => decode_row_samples::<O, S, NARROW, true, false>(
                lanes,
                magsgn,
                rows,
                symbols,
                v_n,
                missing_msbs,
                output,
            )?,
            (false, false) => decode_row_samples::<O, S, NARROW, false, false>(
                lanes,
                magsgn,
                rows,
                symbols,
                v_n,
                missing_msbs,
                output,
            )?,
        }
    }
    Some(())
}
