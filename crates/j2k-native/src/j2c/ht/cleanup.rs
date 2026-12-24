// SPDX-License-Identifier: MIT OR Apache-2.0

//! The HT cleanup pass (7.3): from the two parts of a cleanup segment to samples.
//!
//! One pass over pairs of quads does everything for a pair: it parses the MEL and VLC
//! bit-streams, works out exponent bounds, takes the fields out of the `MagSgn` bit-stream and
//! writes the samples. The parsing is one long chain of dependent steps, while the rest of
//! the work for a pair depends on nothing that comes later. In one loop the processor can
//! do the second while it waits for the first.
//!
//! What happens with samples outside of the block and with bits after the ends of the segments
//! is up to the decoder: the standard says nothing about it.

use core::hint::black_box;

use crate::j2c::ht::lanes::Lanes;
use crate::j2c::ht::mel::Mel;
use crate::j2c::ht::memory::{quads, Bits};
use crate::j2c::ht::tables::{
    join, Pattern, ABOVE_SHIFT, CODE_BITS, FIRST_RESIDUALS, FIRST_ROW, GAMMA_SHIFT, JOINT,
    JOINT_BITS, JOINT_GAMMA_1_SHIFT, JOINT_GAMMA_2_SHIFT, JOINT_PATTERN_1_SHIFT,
    JOINT_PATTERN_2_SHIFT, JOINT_U_OFF_SHIFT, LEFT, LEFT_OTHER, LENGTH, LONG, OTHER_ROWS, PATTERNS,
    PATTERN_COUNT, PATTERN_SHIFT, PREFIXES_SHIFT, RESIDUALS, RESIDUAL_1_SHIFT, RESIDUAL_2_SHIFT,
    RESIDUAL_BITS, RESIDUAL_OFFSET, SUFFIX_1_SHIFT, SUFFIX_2_SHIFT, SYMBOL_SHIFT, TAKES_MEL_SHIFT,
    U_OFF,
};
use crate::j2c::ht::unstuff::{Backward, BackwardBuffer, Forward, BACKWARD_BYTES};
use crate::j2c::ht::Error;

/// For each column, `y[x] | y[x - 1]`, where `y` is `2 * magnitude - 1` on the last line of
/// the quads above, and 0 for insignificant samples.
///
/// That is all a quad needs from the row above it. Bit 0 says whether one of two neighbours
/// is significant, which gives the context, and the position of the highest bit of all four
/// neighbours gives the exponent predictor. A significant sample to the right of the block has a
/// 1 instead of its `y`: it counts for contexts, but not for the predictor.
pub(crate) type Adjacent = [u32; 1024 + 16];

/// In how many parts the four `MagSgn` fields of a quad are loaded.
///
/// A word loaded from the byte with a certain bit has at least 57 bits from that bit on. With
/// up to `ONE_LOAD` bit-planes all four fields fit into them, with up to `TWO_LOADS` two of
/// them do.
pub(crate) mod loads {
    pub(crate) const ONE: u8 = 1;
    pub(crate) const TWO: u8 = 2;
    pub(crate) const FOUR: u8 = 4;
    /// `U_q` is at most one more than the number of bit-planes: `4 * 14 < 57`.
    pub(crate) const ONE_LOAD: u32 = 13;
    pub(crate) const TWO_LOADS: u32 = 27;
}

/// The number of MEL symbols a pair can take: one for each quad, and one more in the first
/// row of quads.
const MOST_SYMBOLS: u32 = 3;

pub(crate) struct Workspace<'a, B: ?Sized> {
    pub(crate) vlc: &'a mut BackwardBuffer,
    pub(crate) mag_sgn: &'a mut B,
    pub(crate) adjacent: &'a mut Adjacent,
    /// Takes the significant samples to the right of a block with odd width, and is not used for
    /// others: for each row of quads, bit 0 for the top line and bit 1 for the bottom line.
    pub(crate) right: &'a mut [u8],
    /// Used if `Lanes::VECTORS` is false: the fields of all samples in a row of quads, and from
    /// entry `ROW_Y` on their `y`. Both have one word for each column, with the top line in the
    /// lower half. See `line_to_samples`.
    pub(crate) row: &'a mut [u64],
}

/// The length of `Workspace::right`: one entry for each row of quads in the highest block.
pub(crate) const RIGHT: usize = 512;

/// Room for the fields of the widest block. A distance that is the same for all widths makes the
/// decoder without vectors 1 to 2% faster than a shorter one.
pub(crate) const ROW_Y: usize = 1024;

/// What stays the same for a whole block.
struct Input<'a, B: ?Sized> {
    patterns: &'a [Pattern; PATTERN_COUNT],
    joint: &'a [u32; 1 << JOINT_BITS],
    residuals: &'a [u32; 4 << RESIDUAL_BITS],
    other_rows: &'a [u32; 2048],
    vlc: &'a BackwardBuffer,
    mag_sgn: &'a B,
    /// The largest `U_q` permitted.
    most: u32,
}

impl<B: ?Sized> Clone for Input<'_, B> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: ?Sized> Copy for Input<'_, B> {}

pub(crate) struct Area {
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// Magnitude bit-planes that the cleanup pass codes: `S_blk` + 1.
    pub(crate) planes: u32,
    /// Whether to be prepared for any number of bits after the ends of the bit-streams. See
    /// `decode`.
    pub(crate) fill: bool,
}

/// How samples are written.
pub(crate) trait Output<L: Lanes>: Copy {
    type Item: Copy;
    /// Whether magnitudes of `2^planes`, one bit-plane too large, are not written as they should
    /// be. `decode` fails for them then.
    const LIMITED: bool;
    /// Makes samples from fields with the sign in bit 0, from `y = 2 * magnitude - 1` (0 if
    /// insignificant), and from a mask of the significant samples. If `LIMITED`, the second
    /// result has bit `planes + 1` set if a magnitude is `2^planes`.
    fn finish(self, l: L, field: L::V, y: L::V, significant: L::V) -> (L::V, L::V);
    fn store(l: L, v: L::V, to: &mut [Self::Item; 4]);
    /// The same for a single sample.
    fn sample(self, field: u32, y: u32) -> (Self::Item, u32);
}

/// The words of `Decoder::decode`, if the cleanup pass is at bit-plane 1 or above:
/// `2 * magnitude + 1`, moved up. Its lowest bit is the half of the last bit-plane.
#[derive(Clone, Copy)]
pub(crate) struct Words<V, S> {
    pub(crate) two: V,
    /// The bit-plane, less 1.
    pub(crate) shift: S,
    pub(crate) plane: u32,
}

impl<L: Lanes> Output<L> for Words<L::V, L::S> {
    type Item = u32;
    const LIMITED: bool = false;

    #[inline(always)]
    fn finish(self, l: L, field: L::V, y: L::V, significant: L::V) -> (L::V, L::V) {
        // A magnitude that is too large reaches bit 31, which the sign has as well.
        let magnitude = l.shl_all(l.add_free(y, self.two), self.shift);
        (l.and(l.or(magnitude, l.shl::<31>(field)), significant), y)
    }

    #[inline(always)]
    fn store(l: L, v: L::V, to: &mut [u32; 4]) {
        l.store(v, to);
    }

    #[inline(always)]
    fn sample(self, field: u32, y: u32) -> (u32, u32) {
        let word = y.wrapping_add(2) << (self.plane.wrapping_sub(1) & 31) | field << 31;
        (if y != 0 { word } else { 0 }, y)
    }
}

/// The same for any bit-plane, with `half` as a word of its own: `2 * magnitude` can have 33
/// bits, and at bit-plane 0 there is no half.
#[derive(Clone, Copy)]
pub(crate) struct LowWords<V, S> {
    pub(crate) half: V,
    pub(crate) shift: S,
    pub(crate) plane: u32,
}

impl<L: Lanes> Output<L> for LowWords<L::V, L::S> {
    type Item = u32;
    const LIMITED: bool = false;

    #[inline(always)]
    fn finish(self, l: L, field: L::V, y: L::V, significant: L::V) -> (L::V, L::V) {
        let magnitude = l.shl_all(l.add_free(l.shr::<1>(y), l.splat(1)), self.shift);
        let sign = l.or(self.half, l.shl::<31>(field));
        (l.and(l.or(magnitude, sign), significant), y)
    }

    #[inline(always)]
    fn store(l: L, v: L::V, to: &mut [u32; 4]) {
        l.store(v, to);
    }

    #[inline(always)]
    fn sample(self, field: u32, y: u32) -> (u32, u32) {
        let plane = self.plane & 31;
        let word = ((y >> 1) + 1) << plane | (1 << plane) >> 1 | field << 31;
        (if y != 0 { word } else { 0 }, y)
    }
}

/// `(y + more) * factor` with the sign. The factor must be positive.
#[derive(Clone, Copy)]
pub(crate) struct Floats<V, F> {
    /// 1 for the magnitude alone, 2 with a half of the last bit-plane.
    pub(crate) more: V,
    pub(crate) factor: F,
    /// The same two numbers.
    pub(crate) each: (u32, f32),
}

impl<L: Lanes> Output<L> for Floats<L::V, L::F> {
    type Item = f32;
    const LIMITED: bool = true;

    #[inline(always)]
    fn finish(self, l: L, field: L::V, y: L::V, significant: L::V) -> (L::V, L::V) {
        let twice = l.add_free(y, self.more);
        let value = l.or(l.scale(twice, self.factor), l.shl::<31>(field));
        (l.and(value, significant), twice)
    }

    #[inline(always)]
    fn store(l: L, v: L::V, to: &mut [f32; 4]) {
        l.store_f32(v, to);
    }

    #[expect(clippy::cast_precision_loss, reason = "large magnitudes are rounded")]
    #[inline(always)]
    fn sample(self, field: u32, y: u32) -> (f32, u32) {
        let twice = y.wrapping_add(self.each.0);
        let bits = (twice.cast_signed() as f32 * self.each.1).to_bits() | field << 31;
        (f32::from_bits(if y != 0 { bits } else { 0 }), twice)
    }
}

#[derive(Clone, Copy)]
struct State<V> {
    /// The next bits of the VLC bit-stream, at least 48, and their position in it.
    bits: u64,
    at: usize,
    /// The next MEL symbols, see `Mel::fill`.
    symbols: u64,
    /// Bits under the mask `LEFT` tell the next quad what is to its left.
    left: u32,
    /// Position in the `MagSgn` bit-stream.
    mag_sgn: usize,
    /// Everything that must be less than `2^(planes + 1)`, combined with OR: `2^(U_q - 1)` for
    /// each quad, and twice the magnitude of each sample if the output is `LIMITED`.
    range: V,
    /// Something was found to be too large in another way.
    too_large: bool,
    /// `y` for the last four columns.
    before: V,
}

impl<V: Copy> State<V> {
    /// At the start of the block. A MEL symbol 1 on top means that there are no others.
    #[inline(always)]
    fn new(vlc: &BackwardBuffer, zero: V) -> Self {
        Self {
            bits: vlc
                .first_chunk()
                .map_or(0, |word| u64::from_le_bytes(*word)),
            at: 0,
            symbols: 1,
            left: 0,
            mag_sgn: 0,
            range: zero,
            too_large: false,
            before: zero,
        }
    }
}

/// The fields of two quads as they are in the bit-stream (only bit 0 is of use), `y`, and
/// masks of the significant samples.
#[derive(Clone, Copy)]
struct Quads<V> {
    field: [V; 2],
    y: [V; 2],
    significant: [V; 2],
}

struct Pair<V> {
    top: V,
    bottom: V,
    y_top: V,
    y_bottom: V,
}

#[inline(always)]
fn table_part<const N: usize>(table: &[u32], at: u32) -> &[u32; N] {
    let at = at as usize;
    match table[at..at + N].first_chunk() {
        Some(part) => part,
        None => &[0; N],
    }
}

/// 8 bytes of the VLC bit-stream, starting 4 bytes after the one with bit `at`.
#[inline(always)]
fn vlc_ahead(buffer: &BackwardBuffer, at: usize) -> u64 {
    let from = at / 8 % BACKWARD_BYTES;
    let mut word = [0; 8];
    word.copy_from_slice(&buffer[from + 4..from + 12]);
    u64::from_le_bytes(word)
}

/// At least 57 bits of the `MagSgn` bit-stream from bit `at` on.
#[inline(always)]
fn mag_sgn_bits<B: Bits + ?Sized>(buffer: &B, at: usize) -> u64 {
    buffer.load(at / 8) >> (at % 8)
}

/// max(1, `gamma_q` * (`E_max` - 1)), but counted down from 31, for the neighbours above
/// combined with OR.
///
/// The exponent of a neighbour is the number of bits of its y, so the largest one is that of
/// all of them combined, and `E_max` - 1 is the position of the highest bit. OR with 2 does the
/// rest.
#[inline(always)]
fn predictor_from_31(near: u32, gamma: u32) -> u32 {
    (near & gamma | 2).leading_zeros()
}

/// Adds the suffixes to the values in a long residual entry. `near_1` and `near_2` are the
/// neighbours above both quads, combined with OR, or 0 if `gamma_q` is 0.
///
/// `None` if a quad's `U_q` exceeds `most`. Only these residuals can exceed it by so much that
/// `2^(U_q - 1)` would not fit into 32 bits, where it is checked otherwise.
#[cold]
#[inline(never)]
fn long_residuals(bits: u32, entry: u32, near_1: u32, near_2: u32, most: u32) -> Option<[u32; 2]> {
    let bits = bits >> (entry >> PREFIXES_SHIFT & 7);
    let suffix_1 = entry >> SUFFIX_1_SHIFT & 7;
    let suffix_2 = entry >> SUFFIX_2_SHIFT & 7;
    let residuals = [
        (entry >> RESIDUAL_1_SHIFT & 63) + (bits & ((1 << suffix_1) - 1)),
        (entry >> RESIDUAL_2_SHIFT & 63) + (bits >> suffix_1 & ((1 << suffix_2) - 1)),
    ];
    let fits = |near: u32, residual: u32| {
        31 + residual <= most + RESIDUAL_OFFSET + predictor_from_31(near, u32::MAX)
    };
    (fits(near_1, residuals[0]) && fits(near_2, residuals[1])).then_some(residuals)
}

/// All ones if the bit is set.
#[inline(always)]
fn spread(word: u32, bit: u32) -> u32 {
    ((word << (31 - bit)).cast_signed() >> 31).cast_unsigned()
}

#[derive(Clone, Copy)]
struct Quad {
    pattern: u32,
    /// All ones if `gamma_q` is 1.
    gamma: u32,
    /// The neighbours above, combined with OR.
    near: u32,
}

/// Decodes the pair of quads after the last one. `above` has the entries of `Adjacent` for
/// the first, the third and the fifth column from the first of the pair. If `second` is
/// false there is no second quad. If `cut` is true, the right half of the last quad is outside of
/// the block.
///
/// `DENSE` is worth it if most quads have context 7, and only allowed if all of `above` have
/// bit 0 set.
#[expect(
    clippy::too_many_lines,
    reason = "one step of the loop over a row, whose parts share most of its state"
)]
#[inline(always)]
fn pair<L: Lanes, B: Bits + ?Sized, const FIRST: bool, const DENSE: bool, const LOADS: u8>(
    l: L,
    input: Input<'_, B>,
    s: &mut State<L::V>,
    above: [u32; 3],
    second: bool,
    cut: bool,
) -> Quads<L::V> {
    // The word has bits that are already in `s.bits`. They are the same bits at the same
    // place, so combining both with OR works without knowing where the new ones begin.
    let ahead = vlc_ahead(input.vlc, s.at);
    let gap = 32 - (s.at as u32 & 7);

    let (bits, taken, residuals, quads);
    if DENSE {
        let mut joint = input.joint[s.bits as usize % input.joint.len()];
        if s.left & LEFT_OTHER == 0 || joint == 0 {
            // Contexts 6 and 7, depending on what is to the left.
            let table = &input.other_rows[6 << CODE_BITS..][..2 << CODE_BITS];
            let codes = (1 << CODE_BITS) - 1;
            let e1 = table[(s.left & LEFT_OTHER | s.bits as u32 & codes) as usize];
            let bits = (s.bits >> (e1 & LENGTH)) as u32;
            joint = join(e1, table[(e1 & LEFT_OTHER | bits & codes) as usize]);
        }
        s.left = joint;
        bits = s.bits >> (joint & LENGTH);
        taken = joint;
        let index = joint & 3 << JOINT_U_OFF_SHIFT | bits as u32 & 255;
        residuals = input.residuals[index as usize];
        quads = [
            Quad {
                pattern: joint >> JOINT_PATTERN_1_SHIFT,
                gamma: spread(joint, JOINT_GAMMA_1_SHIFT),
                near: above[0] | above[1],
            },
            Quad {
                pattern: joint >> JOINT_PATTERN_2_SHIFT,
                gamma: spread(joint, JOINT_GAMMA_2_SHIFT),
                near: above[1] | above[2],
            },
        ];
    } else {
        // Everything in an index that does not depend on the entry before is put together
        // first, to have only a shift and a bit-field insertion from one lookup to the next.
        let table = if FIRST { &FIRST_ROW } else { input.other_rows };
        let mask = if FIRST { LEFT } else { LEFT_OTHER };
        let codes = (1 << CODE_BITS) - 1;
        let context = |near: u32, far: u32| {
            if FIRST {
                0
            } else {
                (near & 1) << ABOVE_SHIFT | (far & 1) << (ABOVE_SHIFT + 1)
            }
        };
        let lookup = |context: u32, symbols: u64, left: u32, bits: u64| {
            let base = context | (symbols as u32 & 1) << SYMBOL_SHIFT;
            let index = left & mask | bits as u32 & codes;
            if FIRST {
                table_part::<1024>(table, base)[index as usize]
            } else {
                table_part::<256>(table, base)[index as usize]
            }
        };

        let above_1 = context(above[0], above[1]);
        let e1 = lookup(above_1, s.symbols, s.left, s.bits);
        // This is TAKES_MEL of e1, but known earlier.
        let symbols = s.symbols >> u32::from(above_1 | s.left & mask == 0);
        let bits_1 = s.bits >> (e1 & LENGTH);
        let e2 = if second {
            lookup(context(above[1], above[2]), symbols, e1, bits_1)
        } else {
            0
        };
        s.symbols = symbols >> (e2 >> TAKES_MEL_SHIFT & 1);
        s.left = e2;
        bits = bits_1 >> (e2 & LENGTH);
        taken = e1.wrapping_add(e2);

        let index = (e2 & U_OFF) << 2 | bits as u32 & 255;
        let base = (e1 & U_OFF) << 3;
        residuals = if FIRST {
            let both = ((e1 & e2) / U_OFF) & 1;
            let symbol = s.symbols as u32 & both;
            s.symbols >>= both;
            FIRST_RESIDUALS[(symbol << 10 | base | index) as usize]
        } else {
            table_part::<512>(input.residuals, base)[index as usize]
        };
        quads = [
            Quad {
                pattern: e1 >> PATTERN_SHIFT,
                gamma: spread(e1, GAMMA_SHIFT),
                near: above[0] | above[1],
            },
            Quad {
                pattern: e2 >> PATTERN_SHIFT,
                gamma: spread(e2, GAMMA_SHIFT),
                near: above[1] | above[2],
            },
        ];
    }

    // The lengths of a pair add up to less than 64, so sums of entries can be used for them.
    let bits_after = bits | ahead << (gap.wrapping_sub(taken) & 63);
    s.bits = bits_after >> (residuals & LENGTH);
    s.at += (taken.wrapping_add(residuals) & LENGTH) as usize;

    let mut u = [
        residuals >> RESIDUAL_1_SHIFT & 63,
        residuals >> RESIDUAL_2_SHIFT & 63,
    ];
    if residuals & LONG != 0 {
        let [near_1, near_2] = [
            quads[0].near & quads[0].gamma,
            quads[1].near & quads[1].gamma,
        ];
        u = long_residuals(bits as u32, residuals, near_1, near_2, input.most).unwrap_or_else(
            || {
                s.too_large = true;
                [RESIDUAL_OFFSET, RESIDUAL_OFFSET]
            },
        );
    }

    let (f1, y1, p1) = fields::<L, B, LOADS>(l, input, s, quads[0], u[0], cut && !second);
    let (f2, y2, p2) = fields::<L, B, LOADS>(l, input, s, quads[1], u[1], cut && second);
    Quads {
        field: [f1, f2],
        y: [y1, y2],
        significant: [p1, p2],
    }
}

/// Makes samples from two quads.
#[inline(always)]
fn finish<L: Lanes, O: Output<L>>(
    l: L,
    o: O,
    s: &mut State<L::V>,
    quads: Quads<L::V>,
) -> Pair<L::V> {
    let Quads {
        field: [f1, f2],
        y: [y1, y2],
        significant: [p1, p2],
    } = quads;
    let (out_1, twice_1) = o.finish(l, f1, y1, p1);
    let (out_2, twice_2) = o.finish(l, f2, y2, p2);
    if O::LIMITED {
        s.range = l.or(s.range, l.or(twice_1, twice_2));
    }

    // Quads are in the order of Figure 2: top left, bottom left, top right, bottom right.
    let (y_top, y_bottom) = l.unzip(y1, y2);
    let (top, bottom) = l.unzip(out_1, out_2);
    Pair {
        top,
        bottom,
        y_top,
        y_bottom,
    }
}

/// 7.3.7 and 7.3.8 for one quad. Returns the fields as they are in the bit-stream (only
/// bit 0 is of use), `y`, and the mask of the significant samples.
///
/// With `cut`, the two samples on the right have no fields, and their `y` is 1 if they are
/// significant.
#[inline(always)]
fn fields<L: Lanes, B: Bits + ?Sized, const LOADS: u8>(
    l: L,
    input: Input<'_, B>,
    s: &mut State<L::V>,
    quad: Quad,
    residual: u32,
    cut: bool,
) -> (L::V, L::V, L::V) {
    let mut pattern = &input.patterns[quad.pattern as usize % PATTERN_COUNT];
    let left;
    let mut outside = 0;
    if cut {
        outside = pattern.significant[1] & 0x1_0000_0001;
        left = pattern.left_column();
        pattern = &left;
    }
    // U_q - 1. With one or two loads it is less than 32: `long_residuals` has seen to that,
    // other residuals are at most 4, or 6 in the first row where the predictor is 1, and the
    // predictor is less than 28 unless something was too large before.
    let bound = residual.wrapping_sub(predictor_from_31(quad.near, quad.gamma));
    if LOADS == loads::FOUR && bound > 31 {
        s.too_large = true;
    }

    let sums = u64::from(bound)
        .wrapping_mul(pattern.per_bit)
        .wrapping_add(pattern.rest);
    let first = s.mag_sgn;
    let third = first + (sums & 0xFFFF) as usize;
    s.mag_sgn = first + (sums >> 48) as usize;
    let (m0, m2) = (sums >> 16, sums >> 32);
    let buffer = input.mag_sgn;
    let field = if LOADS == loads::FOUR {
        let one = |at: usize| mag_sgn_bits(buffer, at) as u32;
        let (m0, m2) = ((m0 & 0xFFFF) as usize, (m2 & 0xFFFF) as usize);
        l.array([one(first), one(first + m0), one(third), one(third + m2)])
    } else {
        let two = |bits: u64, m: u64| bits & 0xFFFF_FFFF | (bits >> (m & 63)) << 32;
        let a = mag_sgn_bits(buffer, first);
        let b = if LOADS == loads::ONE {
            a >> (sums & 63)
        } else {
            mag_sgn_bits(buffer, third)
        };
        l.halves(two(a, m0), two(b, m2))
    };

    let top = l.power(bound);
    s.range = l.or(s.range, top);
    let lanes = |two: [u64; 2]| l.halves(two[0], two[1]);
    let significant = lanes(pattern.significant);
    // 2^m - 1, or 0
    let mask = l.low_bits(significant, lanes(pattern.width), bound, top);
    // v_n has its sign in bit 0, and y = v_n | 1.
    let y = l.and(l.or(field, l.splat(1)), mask);
    let mut y = l.add_raised(y, lanes(pattern.one), bound, top);
    if cut {
        y = l.or(y, l.halves(0, outside));
    }
    (field, y, significant)
}

/// Four columns of two quads, as `Workspace::row` has them.
#[inline(always)]
fn columns_of<L: Lanes>(l: L, first: L::V, second: L::V) -> [u64; 4] {
    let (first, second) = (l.to_halves(first), l.to_halves(second));
    [first[0], first[1], second[0], second[1]]
}

/// Makes samples from one line of a row of quads: `BITS` is 0 for the top line and 32 for the
/// bottom line. Returns what `Output::finish` has as its second result, combined with OR.
///
/// Without vectors, a loop that does everything for a pair needs more registers than there are.
/// This part of it is one that nothing in the same row waits for, and simple enough for the
/// compiler to make vector instructions of it.
#[inline(always)]
fn line_to_samples<L: Lanes, O: Output<L>, const BITS: u32>(
    o: O,
    fields: &[u64],
    y: &[u64],
    to: &mut [O::Item],
) -> u32 {
    let mut any = 0;
    for ((to, field), y) in to.iter_mut().zip(fields).zip(y) {
        let (sample, twice) = o.sample((field >> BITS) as u32, (y >> BITS) as u32);
        *to = sample;
        if O::LIMITED {
            any |= twice;
        }
    }
    any
}

/// Fills in `adjacent`, except for the last entry, from the bottom line of a row of quads.
/// Returns whether bit 0 is set in all of these entries.
#[inline(always)]
fn line_to_adjacent(y: &[u64], adjacent: &mut [u32]) -> bool {
    let (Some(&y0), Some(first)) = (y.first(), adjacent.first_mut()) else {
        return true;
    };
    *first = (y0 >> 32) as u32;
    let mut all = *first;
    for (to, y) in adjacent[1..].iter_mut().zip(y.windows(2)) {
        *to = ((y[0] | y[1]) >> 32) as u32;
        all &= *to;
    }
    all & 1 != 0
}

/// Finds `MagSgn`, MEL and VLC in a cleanup segment (7.1.1).
pub(crate) fn split(segment: &[u8]) -> Result<(&[u8], &[u8]), Error> {
    let length = segment.len();
    if length < 2 {
        return Err(Error::CleanupLength);
    }
    let suffix = 16 * usize::from(segment[length - 1]) + usize::from(segment[length - 2] & 0x0F);
    if suffix < 2 || suffix > length.min(4079) {
        return Err(Error::SuffixLength);
    }
    Ok(segment.split_at(length - suffix))
}

/// How many bits of the bit-streams are right. After them there can be anything.
struct Ends {
    vlc: usize,
    mag_sgn: usize,
}

/// Prepares the VLC and `MagSgn` bit-streams, and all that stays the same for a block.
#[inline(always)]
fn unstuff<'a, L: Lanes, B: Bits + ?Sized>(
    l: L,
    area: &Area,
    (prefix, suffix): (&[u8], &[u8]),
    vlc: &'a mut BackwardBuffer,
    mag_sgn: &'a mut B,
) -> (Input<'a, B>, Ends) {
    // initVLC: the last byte and the lower half of the one before hold the suffix length. If the
    // upper half is 15, the last of its bits should have been a stuffed 0. It does not count,
    // but it stays, and is combined with the bit after it.
    let last = suffix[suffix.len() - 2] | 0x0F;
    let start = if last >> 4 & 7 == 7 {
        (last >> 4, 3)
    } else {
        (last >> 4, 4)
    };
    let vlc_end = Backward::bits(start, last, &suffix[..suffix.len() - 2], area.fill, vlc);
    // Four fields of up to 32 bits for each quad, and a byte may have only seven bits.
    let most = quads(area.width, area.height) * 19 + 64;
    let forward = Forward::new(l, &prefix[..prefix.len().min(most)], mag_sgn.as_mut());
    let mag_sgn_end = forward.fill(0xFF, area.fill, mag_sgn.as_mut());
    let input = Input {
        // Without `black_box` the compiler works out these addresses in the loops again.
        patterns: black_box(&PATTERNS),
        joint: black_box(&JOINT),
        residuals: black_box(&RESIDUALS),
        other_rows: black_box(&OTHER_ROWS),
        vlc,
        mag_sgn,
        most: area.planes + 1,
    };
    (
        input,
        Ends {
            vlc: vlc_end,
            mag_sgn: mag_sgn_end,
        },
    )
}

/// `pair` and `finish` for the end of a row that has no whole pair there, `count` columns, as a
/// function of its own.
#[inline(always)]
fn last_pair<L: Lanes, O: Output<L>, B: Bits + ?Sized, const LOADS: u8>(
    l: L,
    o: O,
    input: Input<'_, B>,
    s: &mut State<L::V>,
    above: [u32; 3],
    count: usize,
    first_row: bool,
) -> Pair<L::V> {
    // A copy, so that the original can stay in registers in the loop.
    let mut state = *s;
    let p = l.call(
        #[inline(always)]
        || {
            let (s, two, cut) = (&mut state, count > 2, count % 2 == 1);
            let quads = if first_row {
                pair::<L, B, true, false, LOADS>(l, input, s, above, two, cut)
            } else {
                pair::<L, B, false, false, LOADS>(l, input, s, above, two, cut)
            };
            finish(l, o, s, quads)
        },
    );
    *s = state;
    p
}

/// Without vectors: makes the lines of samples and the entries of `Adjacent` from a row of quads.
/// Returns whether bit 0 is set in all of these entries.
#[inline(always)]
fn finish_row<L: Lanes, O: Output<L>>(
    l: L,
    o: O,
    s: &mut State<L::V>,
    (fields, y): (&[u64], &[u64]),
    (top, bottom): (&mut [O::Item], &mut [O::Item]),
    adjacent: &mut [u32],
) -> bool {
    let range = line_to_samples::<L, O, 0>(o, fields, y, top)
        | line_to_samples::<L, O, 32>(o, fields, y, bottom);
    s.range = l.or(s.range, l.splat(range));
    s.before = l.halves(0, y.last().map_or(0, |y| y & !0xFFFF_FFFF));
    line_to_adjacent(y, adjacent)
}

/// Whether the result is complete, see `decode`.
///
/// Everything that can go wrong in the loops leaves a trace that stays until here. In the meantime
/// samples can be wrong, but nothing goes out of bounds or takes longer.
#[inline(always)]
fn verdict<L: Lanes>(l: L, s: &State<L::V>, ends: &Ends, planes: u32) -> Result<bool, Error> {
    if s.at > ends.vlc || s.mag_sgn > ends.mag_sgn {
        return Ok(false);
    }
    let range = l
        .to_array(s.range)
        .iter()
        .fold(0, |any, &lane| any | u64::from(lane));
    if range >> (planes + 1) != 0 || s.too_large {
        return Err(Error::Exponent);
    }
    Ok(true)
}

/// Decodes a cleanup segment. `out` has lines of `area.width` items, `stride` apart. `spare`
/// takes the padding line of a block with odd height and needs `area.width` items then.
///
/// Returns whether that is the result. If not, the block needs more bits after the end of a
/// bit-stream than proper data ever do, and has to be decoded again with `area.fill`. That
/// always gives a result, if `Workspace::mag_sgn` has room for all fields.
#[expect(
    clippy::too_many_lines,
    reason = "the rows of a block share its three bit-streams"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "a struct for them would only be used here"
)]
#[inline(always)]
pub(crate) fn decode<L: Lanes, O: Output<L>, B: Bits + ?Sized, const LOADS: u8>(
    l: L,
    o: O,
    area: &Area,
    segment: &[u8],
    work: Workspace<'_, B>,
    out: &mut [O::Item],
    stride: usize,
    spare: &mut [O::Item],
) -> Result<bool, Error> {
    let parts = split(segment)?;
    let Workspace {
        vlc,
        mag_sgn,
        adjacent,
        right,
        row: buffer,
    } = work;
    let (input, ends) = unstuff(l, area, parts, vlc, mag_sgn);
    let mut mel = Mel::new(parts.1);
    let zero = l.splat(0);
    let mut s = State::new(input.vlc, zero);
    let columns = area.width.div_ceil(4) * 4;
    adjacent[..=columns].fill(0);
    let whole = area.width / 4 * 4;
    let mut dense = false;

    let mut lines = out.chunks_mut(stride);
    for row in 0..area.height.div_ceil(2) {
        let (Some(top), bottom) = (lines.next(), lines.next()) else {
            return Err(Error::Buffer);
        };
        let bottom = match bottom {
            Some(line) if 2 * row + 1 < area.height => line,
            _ => &mut *spare,
        };
        let (top, bottom) = (&mut top[..area.width], &mut bottom[..area.width]);
        s.left = 0;
        s.before = zero;
        let mut all = l.splat(1);
        let mut all_plain = true;

        macro_rules! run {
            ($first:literal, $dense:literal) => {{
                let mut near = adjacent[0];
                let mut column = 0;
                macro_rules! next {
                    () => {{
                        if !$dense && s.symbols < 1 << MOST_SYMBOLS {
                            s.symbols = mel.fill(s.symbols);
                        }
                        let here = column % 1024;
                        let far = adjacent[here + 4];
                        let above = [near, adjacent[here + 2], far];
                        near = far;
                        let (s, second, cut) = (&mut s, true, false);
                        pair::<L, B, $first, $dense, LOADS>(l, input, s, above, second, cut)
                    }};
                }
                if L::VECTORS {
                    let bottoms = bottom.as_chunks_mut::<4>().0;
                    for (to_top, to_bottom) in top.as_chunks_mut::<4>().0.iter_mut().zip(bottoms) {
                        let quads = next!();
                        let p = finish(l, o, &mut s, quads);
                        O::store(l, p.top, to_top);
                        O::store(l, p.bottom, to_bottom);
                        let both = l.or(p.y_bottom, l.after(s.before, p.y_bottom));
                        if let Some(to) = adjacent[column % 1024..].first_chunk_mut() {
                            l.store(both, to);
                        }
                        all = l.and(all, both);
                        s.before = p.y_bottom;
                        column += 4;
                    }
                } else {
                    let (fields, ys) = buffer.split_at_mut(ROW_Y);
                    let (fields, ys) = (&mut fields[..whole], &mut ys[..whole]);
                    let to = fields.as_chunks_mut::<4>().0.iter_mut();
                    for (fields, ys) in to.zip(ys.as_chunks_mut::<4>().0) {
                        let Quads {
                            field: [f1, f2],
                            y: [y1, y2],
                            ..
                        } = next!();
                        (*fields, *ys) = (columns_of(l, f1, f2), columns_of(l, y1, y2));
                        column += 4;
                    }
                    let lines = (&mut *top, &mut *bottom);
                    let to = &mut adjacent[..whole];
                    all_plain = finish_row(l, o, &mut s, (fields, ys), lines, to);
                }
            }};
        }
        if row == 0 {
            run!(true, false);
        } else if dense {
            run!(false, true);
        } else {
            run!(false, false);
        }

        if whole < area.width {
            if s.symbols < 1 << MOST_SYMBOLS {
                s.symbols = mel.fill(s.symbols);
            }
            let count = area.width - whole;
            let above = [adjacent[whole], adjacent[whole + 2], adjacent[whole + 4]];
            let p = last_pair::<L, O, B, LOADS>(l, o, input, &mut s, above, count, row == 0);
            store_part(l, o, p.top, &mut top[whole..]);
            store_part(l, o, p.bottom, &mut bottom[whole..]);
            if count % 2 == 1 {
                let outside = |y: L::V| (l.to_array(y)[count] & 1) as u8;
                right[row % RIGHT] = outside(p.y_top) | outside(p.y_bottom) << 1;
            }
            let both = l.to_array(l.or(p.y_bottom, l.after(s.before, p.y_bottom)));
            adjacent[whole..whole + 4].copy_from_slice(&both);
            s.before = p.y_bottom;
        }
        // Nothing is to the right of the last column.
        adjacent[columns] = l.to_array(s.before)[3];

        let all = l.to_array(all);
        dense = all_plain && all[0] & all[1] & all[2] & all[3] & adjacent[whole] & 1 != 0;
    }

    verdict(l, &s, &ends, area.planes)
}

#[inline(always)]
fn store_part<L: Lanes, O: Output<L>>(l: L, _: O, v: L::V, to: &mut [O::Item]) {
    let Some(&first) = to.first() else { return };
    let mut whole = [first; 4];
    O::store(l, v, &mut whole);
    to.copy_from_slice(&whole[..to.len()]);
}
