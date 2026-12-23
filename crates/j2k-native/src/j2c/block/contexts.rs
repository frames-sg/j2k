// SPDX-License-Identifier: MIT OR Apache-2.0

//! Context formation, Tables D.1 to D.4, for a whole word of coefficients at
//! once.
//!
//! A word holds one bit for each coefficient of 16 columns of a stripe, in scan
//! order (Figure D.1): bit `4 * column + row`. Neighbours are then found by
//! shifting, and the sums of Table D.1 are formed bit by bit with logic, for all
//! 64 coefficients in parallel.

use crate::j2c::mq::MqContext;

/// The first and the last row of every column.
pub(crate) const TOP_ROW: u64 = 0x1111_1111_1111_1111;
pub(crate) const BOTTOM_ROW: u64 = TOP_ROW << 3;
/// Shift from the first to the last column of a word.
const LAST_COLUMN: u32 = 60;

/// States of all contexts. Positions 0 to 15 are the significance codes that
/// [`Labels`] produces, of which nine occur.
pub(crate) type Contexts = [MqContext; 32];
/// Labels 14 to 16 of Table D.4: the first refinement without and with
/// significant neighbours, and later ones.
pub(crate) const REFINEMENT: usize = 16;
/// Labels 9 to 13 of Table D.3.
const SIGN: u8 = 20;
pub(crate) const RUN_LENGTH: usize = 25;
pub(crate) const UNIFORM: usize = 26;

/// Table D.7.
pub(crate) const INITIAL: Contexts = {
    let mut contexts = [MqContext::INITIAL; 32];
    contexts[0] = MqContext::ZERO_NEIGHBOURS;
    contexts[RUN_LENGTH] = MqContext::RUN_LENGTH;
    contexts[UNIFORM] = MqContext::UNIFORM;
    contexts
};

/// Significance and sign of the coefficients of one word.
#[derive(Clone, Copy, Default)]
pub(crate) struct Signs {
    pub(crate) significant: u64,
    /// Only set for significant coefficients.
    pub(crate) negative: u64,
}

impl Signs {
    fn positive(self) -> u64 {
        self.significant & !self.negative
    }
}

/// A word and the eight around it: rows from top to bottom, words from left to
/// right. The word in the middle is not used.
pub(crate) type Around = [[Signs; 3]; 3];

/// Bits of the upper neighbours, for a word and the one above it.
#[inline(always)]
fn upper(word: u64, above: u64) -> u64 {
    word << 1 & !TOP_ROW | above >> 3 & TOP_ROW
}

/// Bits of the lower neighbours, for a word and the one below it.
#[inline(always)]
fn lower(word: u64, below: u64) -> u64 {
    word >> 1 & !BOTTOM_ROW | below << 3 & BOTTOM_ROW
}

/// Significance of the eight neighbours of Figure D.2, one word for each.
#[derive(Clone, Copy)]
pub(crate) struct Neighbours {
    h: [u64; 2],
    v: [u64; 2],
    d: [u64; 4],
}

impl Neighbours {
    /// The part that comes from other words. It does not change while the
    /// middle word is coded.
    #[inline(always)]
    pub(crate) fn outside(around: &Around) -> Self {
        let [above, middle, below] = around;
        let up = |at: usize| upper(middle[at].significant, above[at].significant);
        let down = |at: usize| lower(middle[at].significant, below[at].significant);
        Self {
            h: [
                middle[0].significant >> LAST_COLUMN,
                middle[2].significant << LAST_COLUMN,
            ],
            v: [
                upper(0, above[1].significant),
                lower(0, below[1].significant),
            ],
            d: [
                up(0) >> LAST_COLUMN,
                up(2) << LAST_COLUMN,
                down(0) >> LAST_COLUMN,
                down(2) << LAST_COLUMN,
            ],
        }
    }

    /// Adds the neighbours inside the word.
    #[inline(always)]
    pub(crate) fn with(&self, significant: u64) -> Self {
        let up = upper(significant, 0) | self.v[0];
        let down = lower(significant, 0) | self.v[1];
        Self {
            h: [significant << 4 | self.h[0], significant >> 4 | self.h[1]],
            v: [up, down],
            d: [
                up << 4 | self.d[0],
                up >> 4 | self.d[1],
                down << 4 | self.d[2],
                down >> 4 | self.d[3],
            ],
        }
    }

    /// Coefficients with at least one significant neighbour, which are the ones
    /// whose label in Table D.1 is not 0.
    #[inline(always)]
    pub(crate) fn any(&self) -> u64 {
        let [h0, h1] = self.h;
        let [v0, v1] = self.v;
        let [d0, d1, d2, d3] = self.d;
        h0 | h1 | v0 | v1 | d0 | d1 | d2 | d3
    }
}

/// Bit by bit, whether at least two of four inputs are set.
#[inline(always)]
fn two_of([a, b, c, d]: [u64; 4]) -> u64 {
    a & b | c & d | (a | b) & (c | d)
}

/// The label of Table D.1 for every coefficient, as a 4-bit code spread over
/// four words. The codes are not the numbers printed in the table but chosen to
/// be cheap to compute. Code 0 is label 0.
#[derive(Clone, Copy)]
pub(crate) struct Labels([u64; 4]);

impl Labels {
    #[inline(always)]
    pub(crate) fn at(&self, at: u32) -> usize {
        let [a, b, c, d] = self.0.map(|word| (word >> at) as usize & 1);
        a | b << 1 | c << 2 | d << 3
    }
}

/// A column of Table D.1.
pub(crate) trait Band {
    fn labels(neighbours: &Neighbours) -> Labels;
}

/// LL and LH.
pub(crate) struct VerticalHighPass;
pub(crate) struct HorizontalHighPass;
pub(crate) struct DiagonalHighPass;

/// The first column of Table D.1. Labels 1 to 8 get the codes 1, 3, 4, 6, 8, 9,
/// 12, 14.
#[inline(always)]
fn straight_labels(h: [u64; 2], v: [u64; 2], d: [u64; 4]) -> Labels {
    let h_any = h[0] | h[1];
    let h_two = h[0] & h[1];
    let v_any = v[0] | v[1];
    let v_two = v[0] & v[1];
    let d_any = d[0] | d[1] | d[2] | d[3];
    let d_two = two_of(d);
    let bit2 = h_two | v_any;
    Labels([
        d_any & !bit2,
        h_two | !h_any & (v_two | d_two & !v_any),
        bit2,
        h_any,
    ])
}

impl Band for VerticalHighPass {
    #[inline(always)]
    fn labels(n: &Neighbours) -> Labels {
        straight_labels(n.h, n.v, n.d)
    }
}

impl Band for HorizontalHighPass {
    #[inline(always)]
    fn labels(n: &Neighbours) -> Labels {
        straight_labels(n.v, n.h, n.d)
    }
}

impl Band for DiagonalHighPass {
    /// Labels 1 to 8 get the codes 1, 3, 4, 5, 7, 8, 9, 12.
    #[inline(always)]
    fn labels(n: &Neighbours) -> Labels {
        let [h0, h1] = n.h;
        let [v0, v1] = n.v;
        let [d0, d1, d2, d3] = n.d;
        let hv_any = h0 | h1 | v0 | v1;
        let hv_two = two_of([h0, h1, v0, v1]);
        let d_any = d0 | d1 | d2 | d3;
        let d_two = two_of(n.d);
        let d_three = d0 & d1 & (d2 | d3) | d2 & d3 & (d0 | d1);
        Labels([
            hv_any & !d_three,
            hv_two & !d_two,
            d_three | d_any & !d_two,
            d_two,
        ])
    }
}

/// Tables D.2 and D.3 by which signs occur among the neighbours: bit 0 for a
/// positive horizontal neighbour, bit 1 for a negative one, bits 2 and 3 for
/// the vertical ones. Both signs cancel out, as does none. An entry holds the
/// position of the context and, in the top bit, the `XORbit`.
static SIGN_RULES: [u8; 16] = {
    let mut rules = [0; 16];
    let mut signs = 0;
    while signs < rules.len() {
        let horizontal = (signs & 1) as i32 - (signs >> 1 & 1) as i32;
        let vertical = (signs >> 2 & 1) as i32 - (signs >> 3 & 1) as i32;
        // Table D.3 is symmetric: flipping both contributions flips the XORbit.
        // Labels 9 to 13 in order are (0,0), (0,1), (1,-1), (1,0), (1,1).
        let order = 3 * horizontal + vertical;
        rules[signs] = (SIGN + order.unsigned_abs() as u8) | if order < 0 { 0x80 } else { 0 };
        signs += 1;
    }
    rules
};

/// Signs of the horizontal and vertical neighbours in other words.
#[derive(Clone, Copy)]
pub(crate) struct NeighbourSigns {
    /// Positive and negative horizontal ones, then vertical ones.
    outside: [u64; 4],
}

impl NeighbourSigns {
    #[inline(always)]
    pub(crate) fn outside(around: &Around) -> Self {
        let [above, middle, below] = around;
        let horizontal = |pick: fn(Signs) -> u64| {
            pick(middle[0]) >> LAST_COLUMN | pick(middle[2]) << LAST_COLUMN
        };
        let vertical = |pick: fn(Signs) -> u64| upper(0, pick(above[1])) | lower(0, pick(below[1]));
        Self {
            outside: [
                horizontal(Signs::positive),
                horizontal(|signs| signs.negative),
                vertical(Signs::positive),
                vertical(|signs| signs.negative),
            ],
        }
    }

    /// Context position and `XORbit` for the sign of the coefficient at `at`.
    #[inline(always)]
    pub(crate) fn rule(&self, word: Signs, at: u32) -> (usize, u32) {
        let [h_plus, h_minus, v_plus, v_minus] = self.outside;
        let (plus, minus) = (word.positive(), word.negative);
        let bit = |word: u64| (word >> at) as usize & 1;
        let signs = bit(plus << 4 | plus >> 4 | h_plus)
            | bit(minus << 4 | minus >> 4 | h_minus) << 1
            | bit(upper(plus, 0) | lower(plus, 0) | v_plus) << 2
            | bit(upper(minus, 0) | lower(minus, 0) | v_minus) << 3;
        let rule = SIGN_RULES[signs];
        (usize::from(rule & 0x7F), u32::from(rule >> 7))
    }
}
