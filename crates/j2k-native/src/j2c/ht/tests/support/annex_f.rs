// SPDX-License-Identifier: MIT OR Apache-2.0

//! A literal encoder: the procedures of T.814 Annex F (informative), bit by bit.
//!
//! It makes test data that does not come from the crate. `pick` chooses among the rows of
//! Annex C that fit a quad (F.3, NOTE 1), so that every codeword can be exercised.

use super::annex_c::{Row, TABLE_0, TABLE_1};
use std::prelude::rust_2021::*;
use std::vec;

const MEL_E: [u32; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5];

/// One sample: magnitude and sign.
pub(crate) type Sample = (u64, bool);

#[derive(Default)]
struct MagSgn {
    buf: Vec<u8>,
    bits: u32,
    max: u32,
    tmp: u32,
}

impl MagSgn {
    fn emit(&mut self, mut val: u64, mut len: u32) {
        while len > 0 {
            let bit = (val & 1) as u32;
            val >>= 1;
            len -= 1;
            self.tmp |= bit << self.bits;
            self.bits += 1;
            if self.bits == self.max {
                self.buf.push(self.tmp as u8);
                self.max = if self.tmp == 0xFF { 7 } else { 8 };
                self.tmp = 0;
                self.bits = 0;
            }
        }
    }

    fn terminate(&mut self) {
        if self.bits > 0 {
            while self.bits < self.max {
                self.tmp |= 1 << self.bits;
                self.bits += 1;
            }
            if self.tmp != 0xFF {
                self.buf.push(self.tmp as u8);
            }
        } else if self.max == 7 {
            self.buf.pop();
        }
    }
}

struct Vlc {
    buf: Vec<u8>,
    bits: u32,
    tmp: u32,
    last: u32,
}

impl Vlc {
    fn emit(&mut self, mut cwd: u32, mut len: u32) {
        while len > 0 {
            let bit = cwd & 1;
            cwd >>= 1;
            len -= 1;
            self.tmp |= bit << self.bits;
            self.bits += 1;
            if self.last > 0x8F && self.tmp == 0x7F {
                self.bits += 1;
            }
            if self.bits == 8 {
                self.buf.push(self.tmp as u8);
                self.last = self.tmp;
                self.tmp = 0;
                self.bits = 0;
            }
        }
    }
}

struct Mel {
    buf: Vec<u8>,
    rem: u32,
    tmp: u32,
    k: usize,
    run: u32,
}

impl Mel {
    fn emit(&mut self, bit: u32) {
        self.tmp = 2 * self.tmp + bit;
        self.rem -= 1;
        if self.rem == 0 {
            self.buf.push(self.tmp as u8);
            self.rem = if self.tmp == 0xFF { 7 } else { 8 };
            self.tmp = 0;
        }
    }

    fn encode(&mut self, symbol: u32) {
        if symbol == 0 {
            self.run += 1;
            if self.run >= 1 << MEL_E[self.k] {
                self.emit(1);
                self.run = 0;
                self.k = (self.k + 1).min(12);
            }
        } else {
            self.emit(0);
            let mut eval = MEL_E[self.k];
            while eval > 0 {
                eval -= 1;
                self.emit((self.run >> eval) & 1);
            }
            self.run = 0;
            self.k = self.k.saturating_sub(1);
        }
    }
}

/// Table 3: prefix, suffix and extension as `(bits, length)`.
fn encode_uvlc(u: u32) -> [(u32, u32); 3] {
    match u {
        0 => [(0, 0); 3],
        1 => [(0b1, 1), (0, 0), (0, 0)],
        2 => [(0b10, 2), (0, 0), (0, 0)],
        3 | 4 => [(0b100, 3), (u - 3, 1), (0, 0)],
        5..=32 => [(0b000, 3), (u - 5, 5), (0, 0)],
        _ => [(0b000, 3), (28 + (u - 33) % 4, 5), ((u - 33) / 4, 4)],
    }
}

fn exponent(mu: u64) -> u32 {
    if mu == 0 {
        0
    } else {
        64 - (2 * mu - 1).leading_zeros()
    }
}

/// The cleanup segment for the magnitudes `mu`.
pub(crate) fn cleanup(
    w: usize,
    h: usize,
    samples: &[Sample],
    mut pick: impl FnMut(&[Row]) -> Row,
) -> Vec<u8> {
    let (qw, qh) = (w.div_ceil(2), h.div_ceil(2));
    let mut x_n = vec![(0u64, false); 4 * qw * qh];
    for y in 0..h {
        for x in 0..w {
            x_n[4 * ((y / 2) * qw + x / 2) + 2 * (x % 2) + y % 2] = samples[y * w + x];
        }
    }
    let sigma = |n: usize| u32::from(x_n[n].0 != 0);
    let e_n: Vec<u32> = x_n.iter().map(|s| exponent(s.0)).collect();

    let mut ms = MagSgn {
        max: 8,
        ..Default::default()
    };
    let mut vlc = Vlc {
        buf: vec![255],
        bits: 4,
        tmp: 15,
        last: 255,
    };
    let mut mel = Mel {
        buf: vec![],
        rem: 8,
        tmp: 0,
        k: 0,
        run: 0,
    };

    for first in (0..qw * qh).filter(|q| (q % qw) % 2 == 0) {
        let count = if first % qw + 1 < qw { 2 } else { 1 };
        let mut u = [0u32; 2];
        #[expect(clippy::needless_range_loop, reason = "i also numbers the quads")]
        for i in 0..count {
            let q = first + i;
            let left = q % qw != 0;
            let right = (q + 1) % qw != 0;
            let rho: u32 = (0..4).map(|j| sigma(4 * q + j) << j).sum();
            let c_q = if q < qw {
                if q == 0 {
                    0
                } else {
                    (sigma(4 * q - 4) | sigma(4 * q - 3))
                        + 2 * sigma(4 * q - 2)
                        + 4 * sigma(4 * q - 1)
                }
            } else {
                let up = 4 * (q - qw);
                let nw = if left { sigma(up - 1) } else { 0 };
                let nf = if right { sigma(up + 5) } else { 0 };
                let w = if left {
                    sigma(4 * q - 2) | sigma(4 * q - 1)
                } else {
                    0
                };
                (nw | sigma(up + 1)) + 2 * w + 4 * (sigma(up + 3) | nf)
            };
            let kappa = if q < qw || [0, 1, 2, 4, 8].contains(&rho) {
                1
            } else {
                let up = 4 * (q - qw);
                let nw = if left { e_n[up - 1] } else { 0 };
                let nf = if right { e_n[up + 5] } else { 0 };
                nw.max(e_n[up + 1])
                    .max(e_n[up + 3])
                    .max(nf)
                    .saturating_sub(1)
                    .max(1)
            };
            let e_max = (0..4).map(|j| e_n[4 * q + j]).max().unwrap();
            let big_u = e_max.max(kappa);
            u[i] = big_u - kappa;
            let eps: u32 = if u[i] > 0 {
                (0..4)
                    .map(|j| u32::from(e_n[4 * q + j] == e_max) << j)
                    .sum()
            } else {
                0
            };

            if c_q == 0 {
                mel.encode(u32::from(rho != 0));
            }
            if c_q != 0 || rho != 0 {
                let table: &[Row] = if q < qw { &TABLE_0 } else { &TABLE_1 };
                let rows: Vec<Row> = table
                    .iter()
                    .filter(|r| {
                        u32::from(r.0) == c_q
                            && u32::from(r.1) == rho
                            && (r.2 != 0) == (u[i] > 0)
                            && u32::from(r.4) == eps & u32::from(r.3)
                    })
                    .copied()
                    .collect();
                let row = pick(&rows);
                vlc.emit(u32::from(row.5), u32::from(row.6));
                for j in 0..4 {
                    let n = 4 * q + j;
                    if x_n[n].0 != 0 {
                        let m_n = big_u - (u32::from(row.3 >> j) & 1);
                        ms.emit(2 * (x_n[n].0 - 1) + u64::from(x_n[n].1), m_n);
                    }
                }
            }
        }
        let mut code = [encode_uvlc(u[0]), encode_uvlc(u[1])];
        if first < qw && u[0] > 0 && u[1] > 0 {
            let symbol = u32::from(u[0].min(u[1]) > 2);
            mel.encode(symbol);
            if symbol == 1 {
                code = [encode_uvlc(u[0] - 2), encode_uvlc(u[1] - 2)];
            } else if u[0] > 2 {
                code[1] = [(u[1] - 1, 1), (0, 0), (0, 0)];
            }
        }
        for part in 0..3 {
            for c in &code {
                vlc.emit(c[part].0, c[part].1);
            }
        }
    }

    // termMEL, termMSPacker and termMELandVLCPackers.
    if mel.run > 0 {
        mel.emit(1);
    }
    ms.terminate();
    let mel_tmp = mel.tmp << mel.rem;
    let mel_mask = (0xFF << mel.rem) & 0xFF;
    let vlc_mask = 0xFF >> (8 - vlc.bits);
    if mel_mask | vlc_mask != 0 {
        let fuse = mel_tmp | vlc.tmp;
        let fits = ((fuse ^ mel_tmp) & mel_mask) | ((fuse ^ vlc.tmp) & vlc_mask) == 0;
        // The last condition is not from the standard: the byte with Scup is not shared.
        if fits && fuse != 0xFF && vlc.buf.len() > 1 {
            mel.buf.push(fuse as u8);
        } else {
            mel.buf.push(mel_tmp as u8);
            vlc.buf.push(vlc.tmp as u8);
        }
    }
    let scup = mel.buf.len() + vlc.buf.len();
    let mut dcup = ms.buf;
    dcup.extend(&mel.buf);
    dcup.extend(vlc.buf.iter().rev());
    let lcup = dcup.len();
    dcup[lcup - 1] = (scup >> 4) as u8;
    dcup[lcup - 2] = (dcup[lcup - 2] & 0xF0) | (scup & 0x0F) as u8;
    dcup
}

/// The refinement segment for bit-plane `p - 1`, after a cleanup pass at bit-plane `p`, and how
/// many of its bytes are from `SigProp`.
pub(crate) fn refinement(
    w: usize,
    h: usize,
    samples: &[Sample],
    p: u32,
    causal: bool,
    passes: u8,
) -> (Vec<u8>, usize) {
    let sigma = |x: usize, y: usize| samples[y * w + x].0 >> p != 0;
    let next = |x: usize, y: usize| (samples[y * w + x].0 >> (p - 1)) & 1 == 1;
    let mut r = vec![false; w * h];

    let mut sp = MagSgn {
        max: 8,
        ..Default::default()
    };
    for y0 in (0..h).step_by(4) {
        for x0 in (0..w).step_by(4) {
            let mut signs = vec![];
            for x in x0..(x0 + 4).min(w) {
                for y in y0..(y0 + 4).min(h) {
                    if sigma(x, y) {
                        continue;
                    }
                    let mut mbr = false;
                    for (dx, dy) in [
                        (0, 0),
                        (1, 0),
                        (2, 0),
                        (0, 1),
                        (2, 1),
                        (0, 2),
                        (1, 2),
                        (2, 2),
                    ] {
                        if x + dx < 1 || y + dy < 1 || x + dx > w || y + dy > h {
                            continue;
                        }
                        let (nx, ny) = (x + dx - 1, y + dy - 1);
                        if causal && ny / 4 > y / 4 {
                            continue;
                        }
                        mbr |= sigma(nx, ny);
                        // Not coded yet: still false.
                        mbr |= r[ny * w + nx];
                    }
                    if mbr {
                        r[y * w + x] = next(x, y);
                        sp.emit(u64::from(next(x, y)), 1);
                        if next(x, y) {
                            signs.push(samples[y * w + x].1);
                        }
                    }
                }
            }
            for s in signs {
                sp.emit(u64::from(s), 1);
            }
        }
    }
    // termSPPacker could leave out a last byte of 0. Here each pass has at least one byte.
    if sp.bits > 0 || sp.buf.is_empty() {
        sp.buf.push(sp.tmp as u8);
    }
    if sp.buf.last() == Some(&0xFF) {
        sp.buf.push(0);
    }
    let sig_prop = sp.buf.len();
    if passes == 2 {
        return (sp.buf, sig_prop);
    }

    // emitMRBit is emitVLCBits with other initial values.
    let mut mr = Vlc {
        buf: vec![],
        bits: 0,
        tmp: 0,
        last: 255,
    };
    for y0 in (0..h).step_by(4) {
        for x in 0..w {
            for y in y0..(y0 + 4).min(h) {
                if sigma(x, y) {
                    mr.emit(u32::from(next(x, y)), 1);
                }
            }
        }
    }
    // Not termSPandMRPackers: SigProp and MagRef share no byte.
    if mr.bits > 0 || mr.buf.is_empty() {
        mr.buf.push(mr.tmp as u8);
    }
    sp.buf.extend(mr.buf.iter().rev());
    (sp.buf, sig_prop)
}
