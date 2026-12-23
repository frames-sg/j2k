// SPDX-License-Identifier: MIT OR Apache-2.0

//! A literal decoder: the procedures of T.814 clause 7, one bit and one sample at a time,
//! with the names the standard uses. Slow on purpose. The coder is tested against it.
//!
//! What it does with damaged data, and how it writes samples, is the choice of this codec.

use super::annex_c::{Row, TABLE_0, TABLE_1};
use std::prelude::rust_2021::*;
use std::vec;

/// Table 2.
const MEL_E: [u32; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fault {
    Parameters,
    Segment,
    Exponent,
}

pub(crate) struct Input<'a> {
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// `S_blk`.
    pub(crate) missing: u8,
    pub(crate) passes: u8,
    pub(crate) cleanup: &'a [u8],
    pub(crate) refinement: &'a [u8],
    pub(crate) vertically_causal: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Output {
    /// Raster order: the words W.
    pub(crate) words: Vec<u32>,
    /// Raster order: `z_n` of clause 7.4 and 7.5.
    pub(crate) refined: Vec<bool>,
    /// In coding order: `rho_q`, the largest exponent, `kappa_q`, `u_q`, and the EMB^k pattern.
    pub(crate) quads: Vec<[u32; 5]>,
}

struct Cleanup<'a> {
    dcup: &'a [u8],
    lcup: usize,
    pcup: usize,
    ms_pos: usize,
    ms_bits: u32,
    ms_tmp: u32,
    ms_last: u32,
    mel_pos: usize,
    mel_bits: u32,
    mel_tmp: u32,
    mel_k: usize,
    mel_run: u32,
    mel_one: u32,
    vlc_pos: isize,
    vlc_bits: u32,
    vlc_tmp: u32,
    vlc_last: u32,
    or_next: u32,
}

impl Cleanup<'_> {
    fn mod_dcup(&self, pos: usize) -> u32 {
        if pos == self.lcup - 1 {
            0xFF
        } else if pos == self.lcup - 2 {
            u32::from(self.dcup[pos]) | 0x0F
        } else {
            u32::from(self.dcup[pos])
        }
    }

    fn import_mag_sgn_bit(&mut self) -> u32 {
        if self.ms_bits == 0 {
            // The top bit of a byte after 0xFF is not looked at. After the end there are ones.
            self.ms_bits = if self.ms_last == 0xFF { 7 } else { 8 };
            self.ms_tmp = if self.ms_pos < self.pcup {
                u32::from(self.dcup[self.ms_pos])
            } else {
                0xFF
            };
            self.ms_last = self.ms_tmp;
            self.ms_pos += 1;
        }
        let bit = self.ms_tmp & 1;
        self.ms_tmp >>= 1;
        self.ms_bits -= 1;
        bit
    }

    fn import_mel_bit(&mut self) -> u32 {
        if self.mel_bits == 0 {
            self.mel_bits = if self.mel_tmp == 0xFF { 7 } else { 8 };
            if self.mel_pos < self.lcup {
                self.mel_tmp = self.mod_dcup(self.mel_pos);
                self.mel_pos += 1;
            } else {
                self.mel_tmp = 0xFF;
            }
        }
        self.mel_bits -= 1;
        (self.mel_tmp >> self.mel_bits) & 1
    }

    fn import_vlc_bit(&mut self) -> u32 {
        if self.vlc_bits == 0 {
            // After the end there are zeros.
            self.vlc_tmp = if self.vlc_pos >= self.pcup as isize {
                self.mod_dcup(self.vlc_pos as usize)
            } else {
                0
            };
            self.vlc_bits = 8;
            if self.vlc_last > 0x8F && (self.vlc_tmp & 0x7F) == 0x7F {
                self.vlc_bits = 7;
            }
            self.vlc_last = self.vlc_tmp;
            self.vlc_tmp |= std::mem::take(&mut self.or_next);
            self.vlc_pos -= 1;
        }
        let bit = self.vlc_tmp & 1;
        self.vlc_tmp >>= 1;
        self.vlc_bits -= 1;
        bit
    }

    fn decode_mel_sym(&mut self) -> u32 {
        if self.mel_run == 0 && self.mel_one == 0 {
            let mut eval = MEL_E[self.mel_k];
            let bit = self.import_mel_bit();
            if bit == 1 {
                self.mel_run = 1 << eval;
                self.mel_k = (self.mel_k + 1).min(12);
            } else {
                self.mel_run = 0;
                while eval > 0 {
                    let bit = self.import_mel_bit();
                    self.mel_run = 2 * self.mel_run + bit;
                    eval -= 1;
                }
                self.mel_k = self.mel_k.saturating_sub(1);
                self.mel_one = 1;
            }
        }
        if self.mel_run > 0 {
            self.mel_run -= 1;
            0
        } else {
            self.mel_one = 0;
            1
        }
    }

    /// Returns the matching row of Annex C.
    fn decode_cxt_vlc(&mut self, table: &[Row], c_q: u32) -> Row {
        let mut len = 1;
        let mut cwd = self.import_vlc_bit();
        loop {
            if let Some(row) = table
                .iter()
                .find(|r| u32::from(r.0) == c_q && u32::from(r.5) == cwd && r.6 == len)
            {
                return *row;
            }
            let bit = self.import_vlc_bit();
            cwd |= bit << len;
            len += 1;
        }
    }

    fn decode_sig_emb(&mut self, table: &[Row], c_q: u32) -> Row {
        if c_q == 0 && self.decode_mel_sym() == 0 {
            return (0, 0, 0, 0, 0, 0, 0);
        }
        self.decode_cxt_vlc(table, c_q)
    }

    fn decode_u_prefix(&mut self) -> u32 {
        if self.import_vlc_bit() == 1 {
            return 1;
        }
        if self.import_vlc_bit() == 1 {
            return 2;
        }
        if self.import_vlc_bit() == 1 {
            3
        } else {
            5
        }
    }

    fn decode_u_suffix(&mut self, u_pfx: u32) -> u32 {
        if u_pfx < 3 {
            return 0;
        }
        let mut val = self.import_vlc_bit();
        if u_pfx == 3 {
            return val;
        }
        for i in 1..5 {
            val += self.import_vlc_bit() << i;
        }
        val
    }

    fn decode_u_extension(&mut self, u_sfx: u32) -> u32 {
        if u_sfx < 28 {
            return 0;
        }
        let mut val = self.import_vlc_bit();
        for i in 1..4 {
            val += self.import_vlc_bit() << i;
        }
        val
    }

    fn decode_mag_sgn_value(&mut self, m_n: u32, i_n: u32) -> u64 {
        let mut val = 0u64;
        for i in 0..m_n {
            val += u64::from(self.import_mag_sgn_bit()) << i;
        }
        val + (u64::from(i_n) << m_n)
    }
}

/// Magnitude exponent, Table 1.
fn exponent(mu: u64) -> u32 {
    (0..64)
        .find(|&e| 2 * mu as i64 - 1 < 1i64 << e && (mu > 0 || e == 0))
        .unwrap()
}

/// Forward reader for the `SigProp` bit-stream, 7.1.5.
struct SigProp<'a> {
    dref: &'a [u8],
    pos: usize,
    bits: u32,
    tmp: u32,
    last: u32,
}

impl SigProp<'_> {
    fn bit(&mut self) -> u32 {
        if self.bits == 0 {
            // The top bit of a byte after 0xFF is not looked at. After the end there are zeros.
            self.bits = if self.last == 0xFF { 7 } else { 8 };
            self.tmp = self.dref.get(self.pos).map_or(0, |&byte| u32::from(byte));
            self.pos += 1;
            self.last = self.tmp;
        }
        let bit = self.tmp & 1;
        self.tmp >>= 1;
        self.bits -= 1;
        bit
    }
}

/// Backward reader for the `MagRef` bit-stream, 7.1.6.
struct MagRef<'a> {
    dref: &'a [u8],
    pos: isize,
    bits: u32,
    tmp: u32,
    last: u32,
}

impl MagRef<'_> {
    fn bit(&mut self) -> u32 {
        if self.bits == 0 {
            if self.pos >= 0 {
                self.tmp = u32::from(self.dref[self.pos as usize]);
                self.pos -= 1;
            } else {
                self.tmp = 0;
            }
            self.bits = 8;
            if self.last > 0x8F && (self.tmp & 0x7F) == 0x7F {
                self.bits = 7;
            }
            self.last = self.tmp;
        }
        let bit = self.tmp & 1;
        self.tmp >>= 1;
        self.bits -= 1;
        bit
    }
}

/// Samples outside of the block, which fill up quads, can be significant:
/// - those to the right have no `MagSgn` bits, and do not count for the exponent predictor;
/// - those below have `MagSgn` bits;
/// - all of them count for contexts and `gamma_q`, and as neighbours in `SigProp`, which does not
///   code them, and all of them have bits in `MagRef`.
pub(crate) fn decode(input: &Input) -> Result<Output, Fault> {
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 || w > 1024 || h > 1024 || w * h > 4096 {
        return Err(Fault::Parameters);
    }
    if input.missing > 30 || input.passes > 3 {
        return Err(Fault::Parameters);
    }
    if input.passes == 0 {
        return Ok(Output {
            words: vec![0; w * h],
            refined: vec![false; w * h],
            quads: vec![],
        });
    }
    let (dcup, dref) = (input.cleanup, input.refinement);
    // The bit-plane of the cleanup pass, if the first one of the block is number 30.
    let p = 30 - u32::from(input.missing);
    let z_blk = if dref.is_empty() || p < 2 {
        1
    } else {
        input.passes
    };

    // 7.1.1
    let lcup = dcup.len();
    if lcup < 2 {
        return Err(Fault::Segment);
    }
    let scup = 16 * usize::from(dcup[lcup - 1]) + usize::from(dcup[lcup - 2] & 0x0F);
    if scup < 2 || scup > lcup.min(4079) {
        return Err(Fault::Segment);
    }
    let pcup = lcup - scup;

    let mut s = Cleanup {
        dcup,
        lcup,
        pcup,
        ms_pos: 0,
        ms_bits: 0,
        ms_tmp: 0,
        ms_last: 0,
        mel_pos: pcup,
        mel_bits: 0,
        mel_tmp: 0,
        mel_k: 0,
        mel_run: 0,
        mel_one: 0,
        vlc_pos: lcup as isize - 3,
        vlc_bits: 0,
        vlc_tmp: 0,
        vlc_last: 0,
        or_next: 0,
    };
    s.vlc_last = s.mod_dcup(lcup - 2);
    s.vlc_tmp = s.vlc_last >> 4;
    s.vlc_bits = if (s.vlc_tmp & 7) < 7 { 4 } else { 3 };
    if s.vlc_tmp == 15 {
        // The fourth bit is a stuffed bit that should be 0. It is combined with the next one.
        s.vlc_tmp = 7;
        s.or_next = 1;
    }

    // 7.2
    let (qw, qh) = (w.div_ceil(2), h.div_ceil(2));
    let mut mu = vec![0u64; 4 * qw * qh];
    let mut sign = vec![0u32; 4 * qw * qh];
    let mut sigma = vec![0u32; 4 * qw * qh];
    // Exponents, as far as the predictor sees them.
    let mut e_seen = vec![0u32; 4 * qw * qh];

    let mut quads = vec![];
    // 7.3, in the order of Figure 4.
    for first in (0..qw * qh).filter(|q| (q % qw) % 2 == 0) {
        let pair: Vec<usize> = if first % qw + 1 < qw {
            vec![first, first + 1]
        } else {
            vec![first]
        };
        let table: &[Row] = if first < qw { &TABLE_0 } else { &TABLE_1 };
        let mut rows = vec![];
        for &q in &pair {
            let c_q = if q < qw {
                let at = |back: usize| if q > 0 { sigma[4 * q - back] } else { 0 };
                let (sw, w, sf, f) = (at(1), at(2), at(3), at(4));
                (f | sf) + 2 * w + 4 * sw
            } else {
                let up = 4 * (q - qw);
                let n = sigma[up + 1];
                let ne = sigma[up + 3];
                let nw = if q % qw != 0 { sigma[up - 1] } else { 0 };
                let nf = if (q + 1) % qw != 0 { sigma[up + 5] } else { 0 };
                let sw = if q % qw != 0 { sigma[4 * q - 1] } else { 0 };
                let w = if q % qw != 0 { sigma[4 * q - 2] } else { 0 };
                (nw | n) + 2 * (w | sw) + 4 * (ne | nf)
            };
            let row = s.decode_sig_emb(table, c_q);
            for j in 0..4 {
                sigma[4 * q + j] = u32::from(row.1 >> j) & 1;
            }
            rows.push(row);
        }

        // 7.3.6
        let both = rows.len() == 2 && rows[0].2 == 1 && rows[1].2 == 1;
        let mel = first < qw && both && s.decode_mel_sym() == 1;
        let mut pfx = [0u32; 2];
        let mut direct = false;
        for (i, row) in rows.iter().enumerate() {
            if row.2 == 1 {
                if i == 1 && first < qw && both && !mel && pfx[0] > 2 {
                    pfx[1] = s.import_vlc_bit() + 1;
                    direct = true;
                } else {
                    pfx[i] = s.decode_u_prefix();
                }
            }
        }
        let mut sfx = [0u32; 2];
        for i in 0..rows.len() {
            if pfx[i] != 0 && !(i == 1 && direct) {
                sfx[i] = s.decode_u_suffix(pfx[i]);
            }
        }
        let mut ext = [0u32; 2];
        for i in 0..rows.len() {
            ext[i] = s.decode_u_extension(sfx[i]);
        }

        for (i, &q) in pair.iter().enumerate() {
            let (_, rho, _, ek, e1, _, _) = rows[i];
            let u_q = pfx[i] + sfx[i] + 4 * ext[i] + if mel { 2 } else { 0 };
            // 7.3.7
            let kappa = if q < qw {
                1
            } else {
                let up = 4 * (q - qw);
                let e_n = e_seen[up + 1];
                let e_ne = e_seen[up + 3];
                let e_nw = if q % qw != 0 { e_seen[up - 1] } else { 0 };
                let e_nf = if (q + 1) % qw != 0 { e_seen[up + 5] } else { 0 };
                let gamma = u32::from(![0, 1, 2, 4, 8].contains(&rho));
                let max = e_nw.max(e_n).max(e_ne).max(e_nf) as i32;
                (gamma as i32 * (max - 1)).max(1) as u32
            };
            let big_u = kappa + u_q;
            // Not in clause 7. It still permits a magnitude of 2^(S_blk + 1).
            if big_u > u32::from(input.missing) + 2 {
                return Err(Fault::Exponent);
            }
            // 7.3.8
            for j in 0..4 {
                let n = 4 * q + j;
                let k_n = u32::from(ek >> j) & 1;
                let i_n = u32::from(e1 >> j) & 1;
                let m_n = sigma[n] * big_u - k_n;
                if 2 * (q % qw) + j / 2 >= w {
                    continue;
                }
                let v_n = s.decode_mag_sgn_value(m_n, i_n);
                if m_n != 0 {
                    mu[n] = v_n / 2 + 1;
                    sign[n] = (v_n % 2) as u32;
                }
                e_seen[n] = exponent(mu[n]);
            }
            let largest = (0..4).map(|j| e_seen[4 * q + j]).max().unwrap();
            quads.push([rho.into(), largest, kappa, u_q, ek.into()]);
        }
    }

    // Everything after this uses columns and lines.
    let at = |x: usize, y: usize| 4 * ((y / 2) * qw + x / 2) + 2 * (x % 2) + y % 2;
    let mut r = vec![0u32; 4 * qw * qh];
    let mut z = vec![false; 4 * qw * qh];

    // 7.4
    if z_blk > 1 {
        let mut sp = SigProp {
            dref,
            pos: 0,
            bits: 0,
            tmp: 0,
            last: 0,
        };
        for y0 in (0..h).step_by(4) {
            let y1 = (y0 + 4).min(h);
            for x0 in (0..w).step_by(4) {
                let scan: Vec<(usize, usize)> = (x0..(x0 + 4).min(w))
                    .flat_map(|x| (y0..y1).map(move |y| (x, y)))
                    .collect();
                for &(x, y) in &scan {
                    let n = at(x, y);
                    if sigma[n] != 0 {
                        continue;
                    }
                    let mut mbr = 0;
                    for ny in y.saturating_sub(1)..(y + 2).min(2 * qh) {
                        for nx in x.saturating_sub(1)..(x + 2).min(2 * qw) {
                            if (nx, ny) == (x, y) || (input.vertically_causal && ny >= y0 + 4) {
                                continue;
                            }
                            let m = at(nx, ny);
                            mbr |= sigma[m];
                            // Scan-causal: an earlier stripe, or an earlier place in this one.
                            if ny < y0 || (nx, ny) < (x, y) && ny < y0 + 4 {
                                mbr |= r[m];
                            }
                        }
                    }
                    if mbr != 0 {
                        z[n] = true;
                        r[n] = sp.bit();
                    }
                }
                for &(x, y) in &scan {
                    let n = at(x, y);
                    if r[n] != 0 {
                        sign[n] = sp.bit();
                    }
                }
            }
        }
    }

    // 7.5
    if z_blk == 3 {
        let (w, h) = (2 * qw, 2 * qh);
        let mut mr = MagRef {
            dref,
            pos: dref.len() as isize - 1,
            bits: 0,
            tmp: 0,
            last: 0xFF,
        };
        for y0 in (0..h).step_by(4) {
            for x in 0..w {
                for y in y0..(y0 + 4).min(h) {
                    let n = at(x, y);
                    if sigma[n] != 0 {
                        z[n] = true;
                        r[n] = mr.bit();
                    }
                }
            }
        }
    }

    // 7.6, but the first bit-plane of the block is always number 30, and the bit below the last
    // one decoded is set as well.
    let mut out = Output {
        words: vec![],
        refined: vec![],
        quads,
    };
    for y in 0..h {
        for x in 0..w {
            let n = at(x, y);
            out.refined.push(z[n]);
            if mu[n] == 0 && r[n] == 0 {
                out.words.push(0);
                continue;
            }
            // One more bit below, for a half at bit-plane -1, which is dropped again.
            let mut twice = mu[n] << (p + 1);
            let mut last = p;
            if z[n] {
                last = p - 1;
                twice |= u64::from(r[n]) << p;
            }
            twice |= 1 << last;
            out.words.push((twice >> 1) as u32 | sign[n] << 31);
        }
    }
    Ok(out)
}
