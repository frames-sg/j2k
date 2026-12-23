// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decoding tables, computed at compile time from the rows of Annex C and from Tables 2 and 3.

use crate::j2c::ht::annex_c::{Row, TABLE_0, TABLE_1};

/// Number of bits a `CxtVLC` lookup looks at, which is the longest codeword.
pub(crate) const CODE_BITS: u32 = 7;
const CODES: usize = 1 << CODE_BITS;

// Entry for a quad. The codeword length is alone in the low six bits, so that the entry can
// serve as a shift amount and lengths can be added up without taking them out first.
/// Every entry in this file has its length here.
pub(crate) const LENGTH: u32 = 63;
/// `u_off`.
pub(crate) const U_OFF: u32 = 1 << 6;
/// What the quad contributes to the context of the next quad, at the place the context has
/// in an index: all of it in the first row of quads, one bit in the other rows.
pub(crate) const LEFT: u32 = 7 << CODE_BITS;
pub(crate) const LEFT_OTHER: u32 = 1 << CODE_BITS;
/// The quad takes a MEL symbol, because its context is 0.
pub(crate) const TAKES_MEL_SHIFT: u32 = 10;
/// `gamma_q` of Formula (6): more than one significant sample.
pub(crate) const GAMMA_SHIFT: u32 = 11;
/// Index of the quad's row in `PATTERNS`.
pub(crate) const PATTERN_SHIFT: u32 = 12;

/// The place of the MEL symbol in an index.
pub(crate) const SYMBOL_SHIFT: u32 = CODE_BITS + 3;
/// The place of the context bits that come from the row above.
pub(crate) const ABOVE_SHIFT: u32 = CODE_BITS + 1;

/// What `rho_q` and the two EMB patterns mean for the four samples of a quad.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct Pattern {
    /// All ones for significant samples. Here and in the next two fields each word has two
    /// samples, the first one in the lower half.
    pub(crate) significant: [u64; 2],
    /// `2^(m_n) = width * 2^(U_q - 1)`: 2 for a significant sample, 1 if `k_n` is set, and 0
    /// for an insignificant sample.
    pub(crate) width: [u64; 2],
    /// `i_n`.
    pub(crate) one: [u64; 2],
    /// Four sums of field lengths, 16 bits each, are `(U_q - 1) * per_bit + rest`:
    /// `m_0` + `m_1`, `m_0`, `m_2`, and all four. The first field comes from the lowest bits.
    pub(crate) per_bit: u64,
    pub(crate) rest: u64,
}

impl Pattern {
    /// Without the two samples on the right.
    pub(crate) fn left_column(&self) -> Self {
        let left = |four: [u64; 2]| [four[0], 0];
        // What m_0 + m_1 has is all there is.
        let sums = |sums: u64| sums & 0xFFFF_FFFF | sums << 48;
        Self {
            significant: left(self.significant),
            width: left(self.width),
            one: left(self.one),
            per_bit: sums(self.per_bit),
            rest: sums(self.rest),
        }
    }
}

pub(crate) const PATTERN_COUNT: usize = 256;

/// The combinations of `rho_q` and the two EMB patterns that occur in Annex C. The first
/// one is a quad without significant samples.
const KEYS: [(u8, u8, u8); PATTERN_COUNT] = {
    let mut keys = [(0, 0, 0); PATTERN_COUNT];
    let mut count = 1;
    let mut table = 0;
    while table < 2 {
        let rows: &[Row] = if table == 0 { &TABLE_1 } else { &TABLE_0 };
        let mut i = 0;
        while i < rows.len() {
            let key = (rows[i].1, rows[i].3, rows[i].4);
            if key_index(&keys, count, key) == count {
                keys[count] = key;
                count += 1;
            }
            i += 1;
        }
        table += 1;
    }
    keys
};

const fn key_index(keys: &[(u8, u8, u8); PATTERN_COUNT], count: usize, key: (u8, u8, u8)) -> usize {
    let mut i = 0;
    while i < count {
        if keys[i].0 == key.0 && keys[i].1 == key.1 && keys[i].2 == key.2 {
            return i;
        }
        i += 1;
    }
    count
}

const fn pattern(key: (u8, u8, u8)) -> Pattern {
    let (rho, known, one) = key;
    let mut p = Pattern {
        significant: [0; 2],
        width: [0; 2],
        one: [0; 2],
        per_bit: 0,
        rest: 0,
    };
    let mut j = 0;
    while j < 4 {
        if rho >> j & 1 == 1 {
            let k = known >> j & 1;
            p.significant[j / 2] |= 0xFFFF_FFFF << (32 * (j % 2));
            p.width[j / 2] |= (2 - k as u64) << (32 * (j % 2));
            p.one[j / 2] |= ((one >> j & 1) as u64) << (32 * (j % 2));
            // m = U - k = (U - 1) + (1 - k)
            let sums: u64 = match j {
                0 => 1 | 1 << 16 | 1 << 48,
                1 => 1 | 1 << 48,
                2 => 1 << 32 | 1 << 48,
                _ => 1 << 48,
            };
            p.per_bit += sums;
            p.rest += (1 - k as u64) * sums;
        }
        j += 1;
    }
    p
}

pub(crate) static PATTERNS: [Pattern; PATTERN_COUNT] = {
    let mut out = [pattern((0, 0, 0)); PATTERN_COUNT];
    let mut i = 0;
    while i < PATTERN_COUNT {
        out[i] = pattern(KEYS[i]);
        i += 1;
    }
    out
};

const fn quad_entry(row: Row, first_row: bool) -> u32 {
    let (c, rho, u_off, known, one, _, length) = row;
    // Formula (1), where the quad to the left is the only neighbour, or its part of (2).
    let left = if first_row {
        rho >> 1 | rho & 1
    } else {
        (rho & 0b1100 != 0) as u8
    };
    length as u32
        | (u_off as u32 * U_OFF)
        | (left as u32) << CODE_BITS
        | ((c == 0) as u32) << TAKES_MEL_SHIFT
        | ((rho.count_ones() > 1) as u32) << GAMMA_SHIFT
        | (key_index(&KEYS, PATTERN_COUNT, (rho, known, one)) as u32) << PATTERN_SHIFT
}

/// Index: seven bits of the bit-stream, three bits of context, and the next MEL symbol.
///
/// With context 0 and symbol 0 a quad has no codeword and nothing in it is significant.
/// Making this a part of the table removes the decision from the decoder.
///
/// In the first row of quads the context is `c_q` of Formula (1). In the other rows its bits
/// are in another order: the one from the quad to the left (weight 2 in Formula (2)), then
/// those from the row above (weights 1 and 4).
const fn quads(rows: &[Row], first_row: bool) -> [u32; 16 * CODES] {
    let mut out = [1 << TAKES_MEL_SHIFT; 16 * CODES];
    let mut context = 0;
    while context < 8 {
        let c = if first_row {
            context
        } else {
            (context & 1) << 1 | context >> 1 & 1 | context & 4
        };
        let mut i = 0;
        while i < rows.len() {
            if rows[i].0 as usize == c {
                let entry = quad_entry(rows[i], first_row);
                let mut bits = rows[i].5 as usize;
                while bits < CODES {
                    if context != 0 {
                        out[context * CODES + bits] = entry;
                    }
                    out[(8 + context) * CODES + bits] = entry;
                    bits += 1 << rows[i].6;
                }
            }
            i += 1;
        }
        context += 1;
    }
    out
}

const OTHER_ROWS_VALUE: [u32; 16 * CODES] = quads(&TABLE_1, false);
pub(crate) static OTHER_ROWS: [u32; 16 * CODES] = OTHER_ROWS_VALUE;
pub(crate) static FIRST_ROW: [u32; 16 * CODES] = quads(&TABLE_0, true);

// Entry for two quads in a row of quads other than the first. `LEFT_OTHER` is that of the
// second quad, so an entry tells the next pair what is to its left, as other entries do.
pub(crate) const JOINT_U_OFF_SHIFT: u32 = 8;
pub(crate) const JOINT_GAMMA_1_SHIFT: u32 = 10;
pub(crate) const JOINT_GAMMA_2_SHIFT: u32 = 11;
pub(crate) const JOINT_PATTERN_1_SHIFT: u32 = 12;
pub(crate) const JOINT_PATTERN_2_SHIFT: u32 = 20;

/// The entry for two quads from those for each of them.
pub(crate) const fn join(e1: u32, e2: u32) -> u32 {
    ((e1 & LENGTH) + (e2 & LENGTH))
        | e2 & LEFT_OTHER
        | ((e2 / U_OFF) & 1) << JOINT_U_OFF_SHIFT
        | ((e1 / U_OFF) & 1) << (JOINT_U_OFF_SHIFT + 1)
        | (e1 >> GAMMA_SHIFT & 1) << JOINT_GAMMA_1_SHIFT
        | (e2 >> GAMMA_SHIFT & 1) << JOINT_GAMMA_2_SHIFT
        | (e1 >> PATTERN_SHIFT & 255) << JOINT_PATTERN_1_SHIFT
        | (e2 >> PATTERN_SHIFT & 255) << JOINT_PATTERN_2_SHIFT
}

/// Number of bits a lookup for two quads looks at. Pairs with longer codewords are rare.
pub(crate) const JOINT_BITS: u32 = 12;

/// Entries for two quads that both have all neighbours significant (context 7). If both
/// codewords do not fit into the index, the entry is 0. If the first quad has no significant
/// sample on the right, the second has another context, and the entry is 0 as well.
pub(crate) static JOINT: [u32; 1 << JOINT_BITS] = {
    let mut out = [0; 1 << JOINT_BITS];
    let mut i = 0;
    while i < out.len() {
        let e1 = OTHER_ROWS_VALUE[7 * CODES + i % CODES];
        let e2 = OTHER_ROWS_VALUE[7 * CODES + (i >> (e1 & LENGTH)) % CODES];
        if (e1 & LENGTH) + (e2 & LENGTH) <= JOINT_BITS && e1 & LEFT_OTHER != 0 {
            out[i] = join(e1, e2);
        }
        i += 1;
    }
    out
};

// Entry for the unsigned residuals of a pair of quads (Table 3 and Figure 4): the total
// length, and both values with `RESIDUAL_OFFSET` added. If a suffix has five bits, the
// entry is marked as long, the values are those of the prefixes, and the lengths of the
// parts are there too.
//
// Extensions (7.3.6) are not included. A quad with an extension has U_q > 33, which is more
// than any block that is accepted can have, so the decoder fails anyway.
pub(crate) const RESIDUAL_BITS: u32 = 8;
pub(crate) const RESIDUAL_OFFSET: u32 = 30;
pub(crate) const RESIDUAL_1_SHIFT: u32 = 6;
pub(crate) const RESIDUAL_2_SHIFT: u32 = 12;
pub(crate) const PREFIXES_SHIFT: u32 = 18;
pub(crate) const SUFFIX_1_SHIFT: u32 = 21;
pub(crate) const SUFFIX_2_SHIFT: u32 = 24;
pub(crate) const LONG: u32 = 1 << 31;

/// Value, length and suffix length of the prefix at the start of `bits`.
const fn prefix(bits: usize) -> (u32, u32, u32) {
    if bits & 1 != 0 {
        (1, 1, 0)
    } else if bits & 2 != 0 {
        (2, 2, 0)
    } else if bits & 4 != 0 {
        (3, 3, 1)
    } else {
        (5, 3, 5)
    }
}

/// `both` is the MEL symbol of a pair with two non-zero residuals in the first row of quads
/// (7.3.6). In other rows, and for other pairs, there is none.
const fn residual_entry(bits: usize, first: bool, second: bool, both: Option<bool>) -> u32 {
    let extra = if matches!(both, Some(true)) { 2 } else { 0 };
    let (mut u1, mut length_1, mut suffix_1) = (0, 0, 0);
    if first {
        (u1, length_1, suffix_1) = prefix(bits);
        u1 += extra;
    }
    let (mut u2, mut length_2, mut suffix_2) = (0, 0, 0);
    if second {
        let rest = bits >> length_1;
        if matches!(both, Some(false)) && u1 > 2 {
            (u2, length_2) = ((rest & 1) as u32 + 1, 1);
        } else {
            (u2, length_2, suffix_2) = prefix(rest);
            u2 += extra;
        }
    }
    let prefixes = length_1 + length_2;
    let mut entry = (prefixes + suffix_1 + suffix_2)
        | prefixes << PREFIXES_SHIFT
        | suffix_1 << SUFFIX_1_SHIFT
        | suffix_2 << SUFFIX_2_SHIFT;
    if suffix_1 == 5 || suffix_2 == 5 {
        entry |= LONG;
    } else {
        u1 += (bits >> prefixes & ((1 << suffix_1) - 1)) as u32;
        u2 += (bits >> prefixes >> suffix_1 & ((1 << suffix_2) - 1)) as u32;
    }
    entry | (u1 + RESIDUAL_OFFSET) << RESIDUAL_1_SHIFT | (u2 + RESIDUAL_OFFSET) << RESIDUAL_2_SHIFT
}

/// Index: eight bits of the bit-stream, `u_off` of the second and of the first quad.
pub(crate) static RESIDUALS: [u32; 4 << RESIDUAL_BITS] = {
    let mut out = [0; 4 << RESIDUAL_BITS];
    let mut i = 0;
    while i < out.len() {
        out[i] = residual_entry(i & 255, i >> 9 & 1 != 0, i >> 8 & 1 != 0, None);
        i += 1;
    }
    out
};

/// For the first row of quads. The index has the MEL symbol in addition.
pub(crate) static FIRST_RESIDUALS: [u32; 8 << RESIDUAL_BITS] = {
    let mut out = [0; 8 << RESIDUAL_BITS];
    let mut i = 0;
    while i < out.len() {
        let (first, second) = (i >> 9 & 1 != 0, i >> 8 & 1 != 0);
        let both = if first && second {
            Some(i >> 10 != 0)
        } else {
            None
        };
        out[i] = residual_entry(i & 255, first, second, both);
        i += 1;
    }
    out
};

/// `MEL_E` of Table 2.
pub(crate) const MEL_E: [u8; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5];

/// Number of bits a MEL lookup looks at, which is the longest codeword.
pub(crate) const MEL_BITS: u32 = 6;
pub(crate) const MEL_COUNT_SHIFT: u32 = 32;
pub(crate) const MEL_USED_SHIFT: u32 = 40;
pub(crate) const MEL_NEXT_SHIFT: u32 = 48;

/// Index: `MEL_k`, then the next six bits with the first one on top.
///
/// An entry holds all codewords that are complete in the six bits, as long as they stand for
/// at most 32 symbols: the symbols with the first one lowest, their number, the number of
/// bits, and where the entries for the new `MEL_k` begin. There is no `MEL_k` above 12.
pub(crate) static MEL_STEPS: [u64; 16 << MEL_BITS] = {
    let mut out = [0; 16 << MEL_BITS];
    let mut i = 0;
    while i < 13 << MEL_BITS {
        let mut k = i >> MEL_BITS;
        let (mut symbols, mut count, mut used) = (0u64, 0u32, 0u32);
        while used < MEL_BITS {
            let e = MEL_E[k] as u32;
            let rest = (i as u32) << used & 63;
            if rest & 32 != 0 {
                if count + (1 << e) > 32 {
                    break;
                }
                count += 1 << e;
                used += 1;
                k = if k < 12 { k + 1 } else { 12 };
            } else {
                let run = (rest & 31) >> (5 - e);
                if used + 1 + e > MEL_BITS || count + run + 1 > 32 {
                    break;
                }
                symbols |= 1 << (count + run);
                count += run + 1;
                used += 1 + e;
                k = k.saturating_sub(1);
            }
        }
        out[i] = symbols
            | (count as u64) << MEL_COUNT_SHIFT
            | (used as u64) << MEL_USED_SHIFT
            | ((k as u64) << MEL_BITS) << MEL_NEXT_SHIFT;
        i += 1;
    }
    out
};

// Entry for encoding a quad: the length in the low six bits as usual, what the quad
// contributes to the context of the next one at the place it has in an index, the codeword,
// and the index of the row of `PATTERNS`.
pub(crate) const ENCODE_LEFT: u32 = 7 << 8;
pub(crate) const ENCODE_CODE_SHIFT: u32 = 16;
pub(crate) const ENCODE_PATTERN_SHIFT: u32 = 24;

/// Index: `rho_q`, the EMB pattern (Formula (F.4)), and `c_q` in the order of the standard.
///
/// The entry comes from the matching row of Annex C with the most known EMB bits (F.3, NOTE
/// 1). There is only one such row, and no other matching row leads to fewer bits in total.
/// A quad that has no codeword, because it is insignificant and has context 0, gets 0.
const fn encoding(rows: &[Row], first_row: bool) -> [u32; 1 << 11] {
    let mut out = [0; 1 << 11];
    let mut known = [0; 1 << 11];
    let mut i = 0;
    while i < rows.len() {
        let (c, rho, u_off, k, one, code, length) = rows[i];
        let left = if first_row {
            rho >> 1 | rho & 1
        } else {
            (rho & 0b1100 != 0) as u8 * 2
        };
        let mut max = 0;
        while max < 16 {
            let index = rho as usize | (max as usize) << 4 | (c as usize) << 8;
            let fits = max & !rho == 0 && (max != 0) == (u_off != 0) && max & k == one;
            if fits && (out[index] == 0 || k.count_ones() > known[index]) {
                known[index] = k.count_ones();
                out[index] = length as u32
                    | (left as u32) << 8
                    | (code as u32) << ENCODE_CODE_SHIFT
                    | (key_index(&KEYS, PATTERN_COUNT, (rho, k, one)) as u32)
                        << ENCODE_PATTERN_SHIFT;
            }
            max += 1;
        }
        i += 1;
    }
    out
}

pub(crate) static ENCODE_FIRST_ROW: [u32; 1 << 11] = encoding(&TABLE_0, true);
pub(crate) static ENCODE_OTHER_ROWS: [u32; 1 << 11] = encoding(&TABLE_1, false);

/// The pattern EMB^k in an entry of these tables.
pub(crate) fn known_bits(entry: u32) -> u8 {
    KEYS[(entry >> ENCODE_PATTERN_SHIFT) as usize % PATTERN_COUNT].1
}

/// Prefix and suffix for a residual of up to 32, each with its length.
pub(crate) const fn residual_code(u: u32) -> ((u32, u32), (u32, u32)) {
    match u {
        0 => ((0, 0), (0, 0)),
        1 => ((1, 1), (0, 0)),
        2 => ((2, 2), (0, 0)),
        3 | 4 => ((4, 3), (u - 3, 1)),
        _ => ((0, 3), (u - 5, 5)),
    }
}

/// Index: `u_q` of the first and of the second quad, five bits each. The entry has the length
/// in the low six bits and the bits above them (Figure 4).
pub(crate) static ENCODE_RESIDUALS: [u32; 1 << 10] = {
    let mut out = [0; 1 << 10];
    let mut i = 0;
    while i < out.len() {
        let (prefix_1, suffix_1) = residual_code(i as u32 % 32);
        let (prefix_2, suffix_2) = residual_code(i as u32 / 32);
        let mut bits = prefix_1.0;
        let mut length = prefix_1.1;
        bits |= prefix_2.0 << length;
        length += prefix_2.1;
        bits |= suffix_1.0 << length;
        length += suffix_1.1;
        bits |= suffix_2.0 << length;
        length += suffix_2.1;
        out[i] = length | bits << 6;
        i += 1;
    }
    out
};
