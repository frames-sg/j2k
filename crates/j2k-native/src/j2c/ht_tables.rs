// SPDX-License-Identifier: MIT OR Apache-2.0

//! The code tables of HTJ2K in the layout that the GPU kernels read, computed
//! from the rows of T.814 Annex C and from its Table 3.

use super::ht::annex_c::{Row, TABLE_0, TABLE_1};

/// The longest codeword of the tables in Annex C.
const CODE_BITS: usize = 7;

/// Decoder tables. Index: the context, then the next seven bits with the first
/// one lowest. Entry: length (3 bits), `u_off` (1), rho (4), EMB^1 (4) and
/// EMB^k (4). The first table is for the first row of quads.
pub(crate) static VLC_TABLE0: [u16; 1024] = decoding(&TABLE_0);
pub(crate) static VLC_TABLE1: [u16; 1024] = decoding(&TABLE_1);

const fn decoding(rows: &[Row]) -> [u16; 1024] {
    let mut table = [0; 1024];
    let mut i = 0;
    while i < rows.len() {
        let (context, rho, u_off, known, one, code, length) = rows[i];
        let entry = length as u16
            | (u_off as u16) << 3
            | (rho as u16) << 4
            | (one as u16) << 8
            | (known as u16) << 12;
        let mut bits = code as usize;
        while bits < 1 << CODE_BITS {
            table[(context as usize) << CODE_BITS | bits] = entry;
            bits += 1 << length;
        }
        i += 1;
    }
    table
}

/// Encoder tables. Index: the context (3 bits), rho (4) and the EMB pattern
/// (4). Entry: the codeword (8 bits), its length (4) and EMB^k (4). Of the
/// codewords that fit, the one with the most bits in EMB^k is there.
pub(crate) static HT_VLC_ENCODE_TABLE0: [u16; 2048] = encoding(&TABLE_0);
pub(crate) static HT_VLC_ENCODE_TABLE1: [u16; 2048] = encoding(&TABLE_1);

const fn encoding(rows: &[Row]) -> [u16; 2048] {
    let mut table = [0_u16; 2048];
    let mut i = 0;
    while i < rows.len() {
        let (context, rho, u_off, known, one, code, length) = rows[i];
        let mut pattern = 0;
        while pattern < 16 {
            // `u_off` says whether there is a pattern, which only has bits of
            // significant samples and agrees with EMB^1 where EMB^k knows it.
            let fits =
                pattern & !rho == 0 && (pattern != 0) == (u_off != 0) && pattern & known == one;
            let index = (context as usize) << 8 | (rho as usize) << 4 | pattern as usize;
            let present = table[index];
            if fits && (present == 0 || known.count_ones() > (present & 15).count_ones()) {
                table[index] = (code as u16) << 8 | (length as u16) << 4 | known as u16;
            }
            pattern += 1;
        }
        i += 1;
    }
    table
}

/// Tables for the pair of residuals `u_q` of two quads. Index: `u_off` of the
/// first quad (64) and of the second (128), then the next six bits with the
/// first one lowest. In the first row of quads, a pair with both has a second
/// part from 256, for MEL symbol 1. Entry: length of both prefixes (3 bits), of
/// both suffixes (4), of the first suffix (3), and the values of the prefixes
/// (3 and 3).
pub(crate) static UVLC_TABLE0: [u16; 320] = residuals(true);
pub(crate) static UVLC_TABLE1: [u16; 256] = residuals(false);

#[expect(
    clippy::cast_possible_truncation,
    reason = "a residual prefix has at most 5 and a bit fits"
)]
const fn residuals<const N: usize>(first_row: bool) -> [u16; N] {
    let mut table = [0; N];
    let mut index = 64;
    while index < N {
        let symbol = index >> 8 != 0;
        let (first, second) = (symbol || index & 64 != 0, symbol || index & 128 != 0);
        let mut bits = index & 63;
        let (mut u, mut length, mut suffix) = ([0; 2], 0, [0; 2]);
        if first {
            let prefix = residual_prefix(bits);
            (u[0], length, suffix[0]) = prefix;
            bits >>= prefix.1;
        }
        if second {
            // Without the MEL symbol only one of the two is above 2, and a
            // single bit tells the second one after a first one above 2.
            let prefix = if first_row && first && !symbol && u[0] > 2 {
                (1 + (bits & 1) as u16, 1, 0)
            } else {
                residual_prefix(bits)
            };
            u[1] = prefix.0;
            length += prefix.1;
            suffix[1] = prefix.2;
        }
        if symbol {
            u = [u[0] + 2, u[1] + 2];
        }
        table[index] =
            length | (suffix[0] + suffix[1]) << 3 | suffix[0] << 7 | u[0] << 10 | u[1] << 13;
        index += 1;
    }
    table
}

/// Table 3: the value of the prefix at the start of `bits`, its length and that
/// of the suffix after it.
const fn residual_prefix(bits: usize) -> (u16, u16, u16) {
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

/// How a residual is written: a row of `HT_UVLC_ENCODE_TABLE`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HtUvlcTableEntry {
    /// Prefix code bits.
    pub pre: u8,
    /// Prefix code bit length.
    pub pre_len: u8,
    /// Suffix code bits.
    pub suf: u8,
    /// Suffix code bit length.
    pub suf_len: u8,
    /// Extension code bits.
    pub ext: u8,
    /// Extension code bit length.
    pub ext_len: u8,
}

/// Table 3 by residual, with the extension of clause 7.3.6 from 33 up.
pub(crate) static HT_UVLC_ENCODE_TABLE: [HtUvlcTableEntry; 75] = ENCODE_RESIDUALS;

#[expect(
    clippy::cast_possible_truncation,
    reason = "every residual and suffix is below 75"
)]
const ENCODE_RESIDUALS: [HtUvlcTableEntry; 75] = {
    let none = HtUvlcTableEntry {
        pre: 0,
        pre_len: 0,
        suf: 0,
        suf_len: 0,
        ext: 0,
        ext_len: 0,
    };
    let mut table = [none; 75];
    let mut u = 1;
    while u < table.len() {
        let (pre, pre_len, suf, suf_len) = match u {
            1 => (1, 1, 0, 0),
            2 => (2, 2, 0, 0),
            3 | 4 => (4, 3, u - 3, 1),
            5..=32 => (0, 3, u - 5, 5),
            _ => (0, 3, 28 + (u - 33) % 4, 5),
        };
        table[u] = HtUvlcTableEntry {
            pre,
            pre_len,
            suf: suf as u8,
            suf_len,
            ext: if u > 32 { (u - 33) as u8 / 4 } else { 0 },
            ext_len: if u > 32 { 4 } else { 0 },
        };
        u += 1;
    }
    table
};

/// The same rows as bytes.
pub(crate) static HT_UVLC_ENCODE_TABLE_BYTES: [u8; 75 * 6] = {
    let mut bytes = [0; 75 * 6];
    let mut u = 0;
    while u < ENCODE_RESIDUALS.len() {
        let row = ENCODE_RESIDUALS[u];
        let fields = [
            row.pre,
            row.pre_len,
            row.suf,
            row.suf_len,
            row.ext,
            row.ext_len,
        ];
        let mut field = 0;
        while field < fields.len() {
            bytes[6 * u + field] = fields[field];
            field += 1;
        }
        u += 1;
    }
    bytes
};

#[cfg(test)]
mod tests;
