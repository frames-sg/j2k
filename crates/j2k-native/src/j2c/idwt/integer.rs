// SPDX-License-Identifier: MIT OR Apache-2.0

//! The reversible 5/3 synthesis (T.800 F.3.8.1) in `i32` lanes.
//!
//! A reversible component whose header bounds every value its inverse
//! transform computes within `i32` (see
//! `reversible_range::header_fits_i32`) lifts in integers: equations (F-5)
//! and (F-6) are an add, an add and an arithmetic shift, where the `f32`
//! lifting needs a multiply and a floor. The integers are exact, and so is
//! the `f32` lifting of those components wherever it runs, so both give the
//! same samples.
//!
//! The lifted samples live as `i32` bits in the `f32` level buffers, rings
//! and scratch the decoder already sizes and charges, so every route keeps
//! its buffers and their peaks. The decoded coefficients stay `f32`
//! integers, and convert as the first lifting step loads them ([`Values`]);
//! a level's LL input from the level below is already bits ([`Bits`]). The
//! last level's samples become `f32` values once, at the hand-over, where
//! the level shift is added in the same pass ([`values_from_bits`]).

use super::filter_common::{periodic_symmetric_extension_left, periodic_symmetric_extension_right};
use super::model::CoefficientSource;
use crate::j2c::rect::IntRect;
use crate::math::{dispatch, f32x8, i32x8, Level, Simd, SIMD_WIDTH};

/// Whether a level (or window) `rect` lifts in `i32` lanes to the samples
/// the `f32` lifting gives: a level of one column at an odd column, or of
/// one row at an odd row, is halved (F.3.6), which `f32` keeps as a
/// fraction. Those keep the `f32` lifting.
pub(crate) fn lifts_exactly(rect: IntRect) -> bool {
    (rect.width() != 1 || rect.x0.is_multiple_of(2))
        && (rect.height() != 1 || rect.y0.is_multiple_of(2))
}

/// How a buffer of `f32` slots holds the integers a lifting step reads.
pub(super) trait Load: Copy {
    /// Samples `0..SIMD_WIDTH` of `samples`.
    fn block<S: Simd>(simd: S, samples: &[f32]) -> i32x8<S>;

    /// One sample.
    fn sample(sample: f32) -> i32;
}

/// Decoded coefficients: `f32` integers of at most 2^24 in magnitude.
#[derive(Clone, Copy)]
pub(super) struct Values;

impl Load for Values {
    #[expect(
        clippy::inline_always,
        reason = "inlined into the dispatched lifting loops"
    )]
    #[inline(always)]
    fn block<S: Simd>(simd: S, samples: &[f32]) -> i32x8<S> {
        i32x8::from_values(simd, samples)
    }

    #[expect(
        clippy::inline_always,
        clippy::cast_possible_truncation,
        reason = "inlined into the dispatched lifting loops; the coefficients are integers of at most 2^24"
    )]
    #[inline(always)]
    fn sample(sample: f32) -> i32 {
        sample as i32
    }
}

/// Lifted samples, held as `i32` bits.
#[derive(Clone, Copy)]
pub(super) struct Bits;

impl Load for Bits {
    #[expect(
        clippy::inline_always,
        reason = "inlined into the dispatched lifting loops"
    )]
    #[inline(always)]
    fn block<S: Simd>(simd: S, samples: &[f32]) -> i32x8<S> {
        i32x8::from_bits(simd, samples)
    }

    #[expect(
        clippy::inline_always,
        reason = "inlined into the dispatched lifting loops"
    )]
    #[inline(always)]
    fn sample(sample: f32) -> i32 {
        bits(sample)
    }
}

/// The integer whose bits `slot` holds.
#[expect(
    clippy::inline_always,
    reason = "inlined into the dispatched lifting loops"
)]
#[inline(always)]
pub(super) fn bits(slot: f32) -> i32 {
    slot.to_bits().cast_signed()
}

/// The slot that holds `value` as bits.
#[expect(
    clippy::inline_always,
    reason = "inlined into the dispatched lifting loops"
)]
#[inline(always)]
pub(super) fn slot(value: i32) -> f32 {
    f32::from_bits(value.cast_unsigned())
}

/// Equation (F-5), `s - floor((left + right + 2) / 4)`.
#[expect(
    clippy::inline_always,
    reason = "inlined into the dispatched lifting loops"
)]
#[inline(always)]
pub(super) fn low_step(s: i32, left: i32, right: i32) -> i32 {
    s.wrapping_sub(left.wrapping_add(right).wrapping_add(2) >> 2)
}

/// Equation (F-6), `s + floor((left + right) / 2)`.
#[expect(
    clippy::inline_always,
    reason = "inlined into the dispatched lifting loops"
)]
#[inline(always)]
pub(super) fn high_step(s: i32, left: i32, right: i32) -> i32 {
    s.wrapping_add(left.wrapping_add(right) >> 1)
}

/// [`low_step`] on eight lanes.
#[expect(
    clippy::inline_always,
    reason = "inlined into the dispatched lifting loops"
)]
#[inline(always)]
fn low_lanes<S: Simd>(simd: S, s: i32x8<S>, left: i32x8<S>, right: i32x8<S>) -> i32x8<S> {
    s - (left + right + i32x8::splat(simd, 2)).shr::<2>()
}

/// [`high_step`] on eight lanes.
#[expect(
    clippy::inline_always,
    reason = "inlined into the dispatched lifting loops"
)]
#[inline(always)]
fn high_lanes<S: Simd>(s: i32x8<S>, left: i32x8<S>, right: i32x8<S>) -> i32x8<S> {
    s + (left + right).shr::<1>()
}

/// Rows narrower than this lift one sample at a time (see
/// `banded::MIN_SIMD_ROW_WIDTH`).
const MIN_SIMD_ROW_WIDTH: usize = 2 * SIMD_WIDTH;

/// Pairs before the row's remaining pairs that their multi-pass lifting
/// starts from, as in `banded`.
const WINDOW_HALO_PAIRS: usize = 2;

/// Pairs that [`lift_row_window`] lifts in a row with `high_len` high-pass
/// samples: whole blocks of `SIMD_WIDTH` pairs, each followed by the block
/// its window reads.
fn window_pairs(high_len: usize) -> usize {
    high_len.saturating_sub(2 * SIMD_WIDTH) / SIMD_WIDTH * SIMD_WIDTH
}

/// The horizontal 5/3 synthesis (F.3.6) of one row from its low-pass band
/// row `low_source`, held as `L` holds it, and its high-pass band row
/// `high_source`, decoded coefficients, written interleaved into `row` as
/// bits. `x0` is the row's first absolute column; column `x0` is low-pass
/// when it is even. `low` and `high` are scratch of two samples more than
/// their band rows.
#[expect(
    clippy::inline_always,
    reason = "specialized inside each SIMD dispatch target"
)]
#[inline(always)]
pub(super) fn synthesize_row<S: Simd, L: Load>(
    simd: S,
    x0: usize,
    low_source: &[f32],
    high_source: &[f32],
    row: &mut [f32],
    low: &mut [f32],
    high: &mut [f32],
) {
    let width = row.len();
    let low_first = x0.is_multiple_of(2);
    if width < MIN_SIMD_ROW_WIDTH {
        interleave_into::<L>(low_first, low_source, high_source, row);
        filter_row(row, x0);
        return;
    }
    // Ghost-relative neighbor offsets: a low sample's high neighbors sit at
    // (k - 1, k) when the row starts low and at (k, k + 1) otherwise; a high
    // sample's low neighbors are the other way around.
    let (low_reads, high_reads) = if low_first {
        ((0, 1), (1, 2))
    } else {
        ((1, 2), (0, 1))
    };
    // An even-origin row lifts its first `window` pairs in one pass; the
    // multi-pass steps cover the rest from `WINDOW_HALO_PAIRS` pairs earlier,
    // so their wrong left edge lands only on pairs that pass overwrites.
    let window = if low_first {
        window_pairs(high_source.len())
    } else {
        0
    };
    let start = window.saturating_sub(WINDOW_HALO_PAIRS);
    let low = &mut low[..low_source.len() - start + 2];
    let high = &mut high[..high_source.len() - start + 2];
    load_ghosted::<S, L>(simd, low, &low_source[start..]);
    load_ghosted::<S, Values>(simd, high, &high_source[start..]);
    lift_band(
        simd,
        low,
        high,
        low_reads,
        #[inline(always)]
        |s, a, b| low_lanes(simd, s, a, b),
        low_step,
    );
    lift_high_to_row(
        simd,
        high,
        low,
        high_reads,
        low_first,
        &mut row[2 * start..],
    );
    if window > 0 {
        lift_row_window::<S, L>(simd, low_source, high_source, &mut row[..2 * window]);
    }
}

/// Interleave a row's low and high band rows into `row` as bits, the low
/// samples at even offsets when `low_first`.
fn interleave_into<L: Load>(low_first: bool, low: &[f32], high: &[f32], row: &mut [f32]) {
    let (low_offset, high_offset) = if low_first { (0, 1) } else { (1, 0) };
    for (index, &sample) in low.iter().enumerate() {
        if let Some(target) = row.get_mut(2 * index + low_offset) {
            *target = slot(L::sample(sample));
        }
    }
    for (index, &sample) in high.iter().enumerate() {
        if let Some(target) = row.get_mut(2 * index + high_offset) {
            *target = slot(Values::sample(sample));
        }
    }
}

/// Interleave row `y` of a level window spanning columns `x0..x1` into
/// `row` as bits: even columns from `low`, which holds bits when
/// `low_bits` and decoded coefficients otherwise, odd ones from `high`,
/// decoded coefficients; samples outside a source's rectangle are zero.
pub(super) fn interleave_sources(
    (low, low_bits): (CoefficientSource<'_>, bool),
    high: CoefficientSource<'_>,
    (x0, x1): (u32, u32),
    y: u32,
    row: &mut [f32],
) {
    let band_y = y / 2;
    for (target, x) in row.iter_mut().zip(x0..x1) {
        let value = if x.is_multiple_of(2) {
            let sample = low.get(x / 2, band_y);
            if low_bits {
                Bits::sample(sample)
            } else {
                Values::sample(sample)
            }
        } else {
            Values::sample(high.get(x / 2, band_y))
        };
        *target = slot(value);
    }
}

/// Band rows at most this long lift a whole-window level's rows in lanes
/// from scratch on the stack ([`synthesize_level`]); a level whose band rows
/// are longer has fewer than 16 rows (see `banded::use_banded`) and lifts
/// them a sample at a time.
const STACK_BAND_ROW: usize = 128;

/// The `2D_SR` procedure (Figure F.6) of a level too small for the banded
/// synthesis into `target` as bits: the level `rect`, from its LL band,
/// which holds bits when `ll_bits` and decoded coefficients otherwise, and
/// its HL, LH and HH bands of decoded coefficients, each packed as wide as
/// its rectangle (see `banded::packed_band_rects`).
pub(super) fn synthesize_level(
    rect: IntRect,
    bands: [&[f32]; 4],
    ll_bits: bool,
    target: &mut [f32],
) {
    dispatch!(Level::new(), simd => {
        if ll_bits {
            synthesize_level_at::<_, Bits>(simd, rect, bands, target);
        } else {
            synthesize_level_at::<_, Values>(simd, rect, bands, target);
        }
    });
}

/// [`synthesize_level`] inside a SIMD dispatch, its LL band held as `L`
/// holds it: each row as the banded synthesis lifts it ([`synthesize_row`]),
/// then the columns.
#[expect(
    clippy::inline_always,
    reason = "inlined into each SIMD dispatch target"
)]
#[inline(always)]
fn synthesize_level_at<S: Simd, L: Load>(
    simd: S,
    rect: IntRect,
    [ll, hl, lh, hh]: [&[f32]; 4],
    target: &mut [f32],
) {
    let width = rect.width() as usize;
    let height = rect.height() as usize;
    if width == 0 || height == 0 {
        return;
    }
    let target = &mut target[..width * height];
    let x0 = rect.x0 as usize;
    // See Figure F.8.
    let low_width = (rect.x1.div_ceil(2) - rect.x0.div_ceil(2)) as usize;
    let high_width = width - low_width;
    let in_lanes = low_width.max(high_width) <= STACK_BAND_ROW;
    let mut low = [0.0; STACK_BAND_ROW + 2];
    let mut high = [0.0; STACK_BAND_ROW + 2];
    // Rows of even absolute index lift LL and HL, the others LH and HH.
    let even_start = usize::from(!rect.y0.is_multiple_of(2));
    for (row, target) in target.chunks_exact_mut(width).enumerate() {
        let (low_band, high_band, band_row, ll_row) = if row % 2 == even_start {
            (ll, hl, (row - even_start) / 2, true)
        } else {
            (lh, hh, (row - (1 - even_start)) / 2, false)
        };
        let low_row = &low_band[band_row * low_width..][..low_width];
        let high_row = &high_band[band_row * high_width..][..high_width];
        match (in_lanes, ll_row) {
            (true, true) => {
                synthesize_row::<S, L>(simd, x0, low_row, high_row, target, &mut low, &mut high);
            }
            (true, false) => synthesize_row::<S, Values>(
                simd, x0, low_row, high_row, target, &mut low, &mut high,
            ),
            (false, true) => {
                interleave_pairs::<S, L>(simd, x0.is_multiple_of(2), low_row, high_row, target);
                filter_row(target, x0);
            }
            (false, false) => {
                interleave_pairs::<S, Values>(
                    simd,
                    x0.is_multiple_of(2),
                    low_row,
                    high_row,
                    target,
                );
                filter_row(target, x0);
            }
        }
    }
    filter_columns(simd, target, width, rect.y0 as usize);
}

/// Interleave a row's low band row, held as `L` holds it, and its high band
/// row of decoded coefficients into `row` as bits, the low samples at even
/// offsets when `low_first`: whole blocks of `SIMD_WIDTH` pairs in lanes,
/// the rest a sample at a time.
#[expect(
    clippy::inline_always,
    reason = "inlined into each SIMD dispatch target"
)]
#[inline(always)]
fn interleave_pairs<S: Simd, L: Load>(
    simd: S,
    low_first: bool,
    low: &[f32],
    high: &[f32],
    row: &mut [f32],
) {
    let blocks = low.len().min(high.len()) / SIMD_WIDTH;
    for (block, pairs) in row
        .as_chunks_mut::<{ 2 * SIMD_WIDTH }>()
        .0
        .iter_mut()
        .take(blocks)
        .enumerate()
    {
        let low = L::block(simd, &low[block * SIMD_WIDTH..]);
        let high = Values::block(simd, &high[block * SIMD_WIDTH..]);
        let (even, odd) = if low_first { (low, high) } else { (high, low) };
        let (first, second) = pairs.split_at_mut(SIMD_WIDTH);
        even.zip_low(odd).store_bits(first);
        even.zip_high(odd).store_bits(second);
    }
    let done = blocks * SIMD_WIDTH;
    interleave_into::<L>(low_first, &low[done..], &high[done..], &mut row[2 * done..]);
}

/// The 1D FILTER 5-3R procedure (F.3.8.1) on one row of bits from absolute
/// column `x0`, a sample at a time. A row of one sample at an odd column is
/// halved (F.3.6) with a floor; the components this module lifts have
/// none (see `reversible_range::header_fits_i32`).
pub(super) fn filter_row(row: &mut [f32], x0: usize) {
    let width = row.len();
    if width == 1 {
        if !x0.is_multiple_of(2) {
            row[0] = slot(bits(row[0]) >> 1);
        }
        return;
    }
    let first_even = x0 % 2;
    filter_step_horizontal(row, first_even, low_step);
    filter_step_horizontal(row, 1 - first_even, high_step);
}

fn filter_step_horizontal(row: &mut [f32], first: usize, step: impl Fn(i32, i32, i32) -> i32) {
    let width = row.len();
    for index in (first..width).step_by(2) {
        let left = periodic_symmetric_extension_left(index, 1);
        let right = periodic_symmetric_extension_right(index, 1, width);
        row[index] = slot(step(bits(row[index]), bits(row[left]), bits(row[right])));
    }
}

/// Copy `source`, held as `L` holds it, into `buffer[1..]` as bits, leaving
/// room for a ghost at each end.
///
/// On x86, whole blocks load in lanes. Its scalar `f32` to `i32` conversion
/// saturates in several instructions, which the compiler leaves a sample at
/// a time, and that made 256x256 images decode slower than in `f32` on an
/// AMD Zen 3 CPU. Elsewhere the compiler vectorizes the plain loop, or makes
/// it a copy for bits, which measured faster on an Apple M5 Max.
#[expect(
    clippy::inline_always,
    reason = "inlined into the dispatched row synthesis"
)]
#[inline(always)]
fn load_ghosted<S: Simd, L: Load>(simd: S, buffer: &mut [f32], source: &[f32]) {
    buffer[0] = 0.0;
    let (blocks, rest) = if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
        source.as_chunks::<SIMD_WIDTH>()
    } else {
        (&[][..], source)
    };
    let (targets, target_rest) = buffer[1..=source.len()].split_at_mut(blocks.len() * SIMD_WIDTH);
    for (block, target) in blocks.iter().zip(targets.as_chunks_mut::<SIMD_WIDTH>().0) {
        L::block(simd, block).store_bits(target);
    }
    for (target, &sample) in target_rest.iter_mut().zip(rest) {
        *target = slot(L::sample(sample));
    }
    buffer[source.len() + 1] = 0.0;
}

/// One horizontal lifting step over band scratch of bits: `target[k] =
/// f(target[k], source[k + a], source[k + b])` with ghost-relative offsets,
/// after the source ghosts mirror its edge samples.
#[expect(
    clippy::inline_always,
    reason = "the lifting step is specialized with its scalar and SIMD operations"
)]
#[inline(always)]
fn lift_band<S: Simd>(
    simd: S,
    target: &mut [f32],
    source: &mut [f32],
    (first_offset, second_offset): (usize, usize),
    f_simd: impl Fn(i32x8<S>, i32x8<S>, i32x8<S>) -> i32x8<S>,
    f_scalar: impl Fn(i32, i32, i32) -> i32,
) {
    let source_len = source.len() - 2;
    source[0] = source[1];
    source[source_len + 1] = source[source_len];
    let len = target.len() - 2;
    let target = &mut target[1..=len];
    let first = &source[first_offset..first_offset + len];
    let second = &source[second_offset..second_offset + len];
    let simd_len = len / SIMD_WIDTH * SIMD_WIDTH;
    for index in (0..simd_len).step_by(SIMD_WIDTH) {
        let s = i32x8::from_bits(simd, &target[index..]);
        let x = i32x8::from_bits(simd, &first[index..]);
        let y = i32x8::from_bits(simd, &second[index..]);
        f_simd(s, x, y).store_bits(&mut target[index..]);
    }
    for index in simd_len..len {
        target[index] = slot(f_scalar(
            bits(target[index]),
            bits(first[index]),
            bits(second[index]),
        ));
    }
}

/// Equation (F-6) on the high band scratch from the lifted low band, each
/// result interleaved with its paired low sample straight into `row`.
#[expect(
    clippy::inline_always,
    reason = "the lifting step is specialized with its scalar and SIMD operations"
)]
#[inline(always)]
fn lift_high_to_row<S: Simd>(
    simd: S,
    high: &mut [f32],
    low: &mut [f32],
    (first_offset, second_offset): (usize, usize),
    low_first: bool,
    row: &mut [f32],
) {
    let low_len = low.len() - 2;
    let high_len = high.len() - 2;
    low[0] = low[1];
    low[low_len + 1] = low[low_len];
    let high = &high[1..=high_len];
    let first = &low[first_offset..first_offset + high_len];
    let second = &low[second_offset..second_offset + high_len];
    let pairs = low_len.min(high_len);
    let simd_pairs = pairs / SIMD_WIDTH * SIMD_WIDTH;
    for index in (0..simd_pairs).step_by(SIMD_WIDTH) {
        let s = i32x8::from_bits(simd, &high[index..]);
        let a = i32x8::from_bits(simd, &first[index..]);
        let b = i32x8::from_bits(simd, &second[index..]);
        let updated = high_lanes(s, a, b);
        let (even, odd) = if low_first {
            (a, updated)
        } else {
            (updated, b)
        };
        even.zip_low(odd).store_bits(&mut row[2 * index..]);
        even.zip_high(odd)
            .store_bits(&mut row[2 * index + SIMD_WIDTH..]);
    }
    for index in simd_pairs..high_len {
        let updated = slot(high_step(
            bits(high[index]),
            bits(first[index]),
            bits(second[index]),
        ));
        if index < pairs {
            if low_first {
                row[2 * index] = first[index];
                row[2 * index + 1] = updated;
            } else {
                row[2 * index] = updated;
                row[2 * index + 1] = second[index];
            }
        } else {
            row[2 * index] = updated;
        }
    }
    if low_len > high_len {
        row[row.len() - 1] = low[low_len];
    }
}

/// The horizontal 5/3 synthesis of the first `row.len() / 2` pairs of an
/// even-origin row from its band rows in one pass of `SIMD_WIDTH`-pair
/// blocks: equation (F-5) a block ahead of (F-6), neighbors taken across
/// blocks by `slide`, each block interleaved and stored. High sample -1
/// mirrors high sample 0 (F.3.7).
#[expect(
    clippy::inline_always,
    reason = "the lifting kernels are specialized inside each SIMD dispatch target"
)]
#[inline(always)]
fn lift_row_window<S: Simd, L: Load>(simd: S, low: &[f32], high: &[f32], row: &mut [f32]) {
    let two = i32x8::splat(simd, 2);
    // Low sample `k` lies between high samples `k - 1` and `k`; high sample
    // `k` between low samples `k` and `k + 1`.
    let low_block = |block: usize| L::block(simd, &low[block * SIMD_WIDTH..]);
    let high_block = |block: usize| Values::block(simd, &high[block * SIMD_WIDTH..]);
    let mut high0 = high_block(0);
    let mut low1 = {
        let previous = high0.slide::<1>(high0);
        low_block(0) - (previous.slide::<7>(high0) + high0 + two).shr::<2>()
    };
    for (index, out) in row
        .as_chunks_mut::<{ 2 * SIMD_WIDTH }>()
        .0
        .iter_mut()
        .enumerate()
    {
        let block = index + 1;
        let next_high0 = high_block(block);
        let next_low1 =
            low_block(block) - (high0.slide::<7>(next_high0) + next_high0 + two).shr::<2>();
        let high1 = high0 + (low1 + low1.slide::<1>(next_low1)).shr::<1>();
        let (first, second) = out.split_at_mut(SIMD_WIDTH);
        low1.zip_low(high1).store_bits(first);
        low1.zip_high(high1).store_bits(second);
        (high0, low1) = (next_high0, next_low1);
    }
}

/// Equation (F-5) on `current` from the rows above and below it, all bits,
/// or (F-6) when `high`.
#[expect(
    clippy::inline_always,
    reason = "the vertical lifting step is specialized inside each SIMD dispatch target"
)]
#[inline(always)]
pub(super) fn lift_rows<S: Simd>(
    simd: S,
    high: bool,
    current: &mut [f32],
    above: &[f32],
    below: &[f32],
) {
    let width = current.len();
    let simd_width = width / SIMD_WIDTH * SIMD_WIDTH;
    for column in (0..simd_width).step_by(SIMD_WIDTH) {
        let s = i32x8::from_bits(simd, &current[column..]);
        let a = i32x8::from_bits(simd, &above[column..]);
        let b = i32x8::from_bits(simd, &below[column..]);
        let lifted = if high {
            high_lanes(s, a, b)
        } else {
            low_lanes(simd, s, a, b)
        };
        lifted.store_bits(&mut current[column..]);
    }
    for column in simd_width..width {
        let (s, a, b) = (
            bits(current[column]),
            bits(above[column]),
            bits(below[column]),
        );
        current[column] = slot(if high {
            high_step(s, a, b)
        } else {
            low_step(s, a, b)
        });
    }
}

/// `(ROWS - 2) / 2` consecutive 5/3 wavefronts on the `ROWS` rows of
/// `rows`, all bits, as `banded::lift_window` runs them: wavefront `j` runs
/// (F-5) on row `2 + 2j` and then (F-6) on row `1 + 2j`, each from that
/// row's two neighbors, with every column's rows in registers.
#[expect(
    clippy::needless_range_loop,
    reason = "constant-index loops over the window unroll into registers; iterator adaptors keep it in memory"
)]
#[inline(always)]
pub(super) fn lift_window<S: Simd, const ROWS: usize>(simd: S, rows: &mut [&mut [f32]; ROWS]) {
    const STEPS: usize = 2;
    let wavefronts = (ROWS - STEPS) / 2;
    let width = rows[0].len();
    let blocks = width / SIMD_WIDTH;
    for column in blocks * SIMD_WIDTH..width {
        let mut window = [0_i32; ROWS];
        for row in 0..ROWS {
            window[row] = bits(rows[row][column]);
        }
        for wavefront in 0..wavefronts {
            for step in 0..STEPS {
                let row = 2 * wavefront + STEPS - step;
                window[row] = if step == 0 {
                    low_step(window[row], window[row - 1], window[row + 1])
                } else {
                    high_step(window[row], window[row - 1], window[row + 1])
                };
            }
        }
        for row in 1..ROWS - 1 {
            rows[row][column] = slot(window[row]);
        }
    }
    let blocks_of = rows
        .each_mut()
        .map(|row| &mut row.as_chunks_mut::<SIMD_WIDTH>().0[..blocks]);
    for block in 0..blocks {
        let mut window = [i32x8::splat(simd, 0); ROWS];
        for row in 0..ROWS {
            window[row] = i32x8::from_bits(simd, &blocks_of[row][block]);
        }
        for wavefront in 0..wavefronts {
            for step in 0..STEPS {
                let row = 2 * wavefront + STEPS - step;
                window[row] = if step == 0 {
                    low_lanes(simd, window[row], window[row - 1], window[row + 1])
                } else {
                    high_lanes(window[row], window[row - 1], window[row + 1])
                };
            }
        }
        for row in 1..ROWS - 1 {
            window[row].store_bits(&mut blocks_of[row][block]);
        }
    }
}

/// The `VER_SR` procedure (F.3.5) on a whole level of bits, `width` samples
/// wide, whose first row is absolute row `y0`. A level of one row at an odd
/// row is halved with a floor (see [`filter_row`]).
#[expect(
    clippy::inline_always,
    reason = "the vertical lifting is specialized inside each SIMD dispatch target"
)]
#[inline(always)]
pub(super) fn filter_columns<S: Simd>(simd: S, samples: &mut [f32], width: usize, y0: usize) {
    let height = samples.len().checked_div(width).unwrap_or(0);
    if height == 1 {
        if !y0.is_multiple_of(2) {
            for sample in samples.iter_mut() {
                *sample = slot(bits(*sample) >> 1);
            }
        }
        return;
    }
    let first_even = y0 % 2;
    for (high, first) in [(false, first_even), (true, 1 - first_even)] {
        for row in (first..height).step_by(2) {
            let above = periodic_symmetric_extension_left(row, 1);
            let below = periodic_symmetric_extension_right(row, 1, height);
            let (current, above, below) =
                super::vertical::split_rows(samples, width, row, above, below);
            lift_rows(simd, high, current, above, below);
        }
    }
}

/// Turn `samples`, integers held as bits, into `f32` values plus `addend`
/// in place, rounded once where an integer passes 2^24.
pub(crate) fn values_from_bits(samples: &mut [f32], addend: f32) {
    dispatch!(Level::new(), simd => values_from_bits_at(simd, samples, addend));
}

/// [`values_from_bits`] inside a SIMD dispatch.
#[expect(
    clippy::inline_always,
    reason = "inlined into each SIMD dispatch target"
)]
#[inline(always)]
fn values_from_bits_at<S: Simd>(simd: S, samples: &mut [f32], addend: f32) {
    let shift = f32x8::splat(simd, addend);
    let (blocks, rest) = samples.as_chunks_mut::<SIMD_WIDTH>();
    for block in blocks {
        (i32x8::from_bits(simd, block).to_f32() + shift).store(block);
    }
    for sample in rest {
        #[expect(
            clippy::cast_precision_loss,
            reason = "integers past 2^24 round once, as the integer paths round them"
        )]
        let value = bits(*sample) as f32;
        *sample = value + addend;
    }
}

/// Write `input`, integers held as bits, to `output` as `f32` values plus
/// `addend`, as [`values_from_bits`] would in place.
pub(crate) fn copy_values_from_bits(input: &[f32], output: &mut [f32], addend: f32) {
    dispatch!(Level::new(), simd => {
        let shift = f32x8::splat(simd, addend);
        let (blocks, rest) = input.as_chunks::<SIMD_WIDTH>();
        let (out_blocks, out_rest) = output.as_chunks_mut::<SIMD_WIDTH>();
        for (block, out) in blocks.iter().zip(out_blocks.iter_mut()) {
            (i32x8::from_bits(simd, block).to_f32() + shift).store(out);
        }
        for (&sample, out) in rest.iter().zip(out_rest.iter_mut()) {
            #[expect(
                clippy::cast_precision_loss,
                reason = "integers past 2^24 round once, as the integer paths round them"
            )]
            let value = bits(sample) as f32;
            *out = value + addend;
        }
    });
}

#[cfg(test)]
mod tests;
