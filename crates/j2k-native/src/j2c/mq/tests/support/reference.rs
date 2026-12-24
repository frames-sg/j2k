// SPDX-License-Identifier: MIT OR Apache-2.0

//! Literal transcriptions of the Annex C flowcharts of T.800 (06/2019), one
//! step at a time and with no attempt at speed. The coder is checked against
//! these.

/// Table C.2: Qe, NMPS, NLPS, SWITCH.
#[rustfmt::skip]
pub(crate) const TABLE_C2: [(u32, u8, u8, u8); 47] = [
    (0x5601, 1, 1, 1), (0x3401, 2, 6, 0), (0x1801, 3, 9, 0), (0x0AC1, 4, 12, 0),
    (0x0521, 5, 29, 0), (0x0221, 38, 33, 0), (0x5601, 7, 6, 1), (0x5401, 8, 14, 0),
    (0x4801, 9, 14, 0), (0x3801, 10, 14, 0), (0x3001, 11, 17, 0), (0x2401, 12, 18, 0),
    (0x1C01, 13, 20, 0), (0x1601, 29, 21, 0), (0x5601, 15, 14, 1), (0x5401, 16, 14, 0),
    (0x5101, 17, 15, 0), (0x4801, 18, 16, 0), (0x3801, 19, 17, 0), (0x3401, 20, 18, 0),
    (0x3001, 21, 19, 0), (0x2801, 22, 19, 0), (0x2401, 23, 20, 0), (0x2201, 24, 21, 0),
    (0x1C01, 25, 22, 0), (0x1801, 26, 23, 0), (0x1601, 27, 24, 0), (0x1401, 28, 25, 0),
    (0x1201, 29, 26, 0), (0x1101, 30, 27, 0), (0x0AC1, 31, 28, 0), (0x09C1, 32, 29, 0),
    (0x08A1, 33, 30, 0), (0x0521, 34, 31, 0), (0x0441, 35, 32, 0), (0x02A1, 36, 33, 0),
    (0x0221, 37, 34, 0), (0x0141, 38, 35, 0), (0x0111, 39, 36, 0), (0x0085, 40, 37, 0),
    (0x0049, 41, 38, 0), (0x0025, 42, 39, 0), (0x0015, 43, 40, 0), (0x0009, 44, 41, 0),
    (0x0005, 45, 42, 0), (0x0001, 45, 43, 0), (0x5601, 46, 46, 0),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cx {
    pub(crate) i: u8,
    pub(crate) mps: u8,
}

fn qe(cx: Cx) -> u32 {
    TABLE_C2[cx.i as usize].0
}

fn to_nmps(cx: &mut Cx) {
    cx.i = TABLE_C2[cx.i as usize].1;
}

fn to_nlps(cx: &mut Cx) {
    let (_, _, nlps, switch) = TABLE_C2[cx.i as usize];
    if switch == 1 {
        cx.mps = 1 - cx.mps;
    }
    cx.i = nlps;
}

#[derive(Clone)]
pub(crate) struct Decoder<'a> {
    data: &'a [u8],
    bp: usize,
    a: u32,
    /// Chigh and Clow as one 32-bit register.
    c: u32,
    ct: u32,
}

impl<'a> Decoder<'a> {
    /// Figure C.20.
    pub(crate) fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            data,
            bp: 0,
            a: 0,
            c: 0,
            ct: 0,
        };
        d.c = d.byte(d.bp) << 16;
        d.bytein();
        d.c <<= 7;
        d.ct -= 7;
        d.a = 0x8000;
        d
    }

    /// D.4.1: the data is extended with 0xFF bytes.
    fn byte(&self, at: usize) -> u32 {
        self.data.get(at).map_or(0xFF, |&b| u32::from(b))
    }

    /// Figure C.15.
    pub(crate) fn decode(&mut self, cx: &mut Cx) -> u32 {
        let d;
        self.a -= qe(*cx);
        if (self.c >> 16) < qe(*cx) {
            d = self.lps_exchange(cx);
            self.renormd();
        } else {
            self.c -= qe(*cx) << 16;
            if self.a & 0x8000 == 0 {
                d = self.mps_exchange(cx);
                self.renormd();
            } else {
                d = cx.mps;
            }
        }
        u32::from(d)
    }

    /// Figure C.16.
    fn mps_exchange(&mut self, cx: &mut Cx) -> u8 {
        if self.a < qe(*cx) {
            let d = 1 - cx.mps;
            to_nlps(cx);
            d
        } else {
            let d = cx.mps;
            to_nmps(cx);
            d
        }
    }

    /// Figure C.17.
    fn lps_exchange(&mut self, cx: &mut Cx) -> u8 {
        if self.a < qe(*cx) {
            self.a = qe(*cx);
            let d = cx.mps;
            to_nmps(cx);
            d
        } else {
            self.a = qe(*cx);
            let d = 1 - cx.mps;
            to_nlps(cx);
            d
        }
    }

    /// Figure C.18.
    fn renormd(&mut self) {
        loop {
            if self.ct == 0 {
                self.bytein();
            }
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.a & 0x8000 != 0 {
                break;
            }
        }
    }

    /// Figure C.19.
    fn bytein(&mut self) {
        if self.byte(self.bp) == 0xFF {
            if self.byte(self.bp + 1) > 0x8F {
                self.c = self.c.wrapping_add(0xFF00);
                self.ct = 8;
            } else {
                self.bp += 1;
                self.c = self.c.wrapping_add(self.byte(self.bp) << 9);
                self.ct = 7;
            }
        } else {
            self.bp += 1;
            self.c = self.c.wrapping_add(self.byte(self.bp) << 8);
            self.ct = 8;
        }
    }
}

/// The software-conventions decoder: Annex C with Figures C.20, C.15 and C.19
/// replaced by Figures J.1, J.2 and J.3. C is a 32-bit register that wraps, and
/// Chigh is compared as an unsigned number.
#[derive(Clone)]
pub(crate) struct SoftwareDecoder<'a> {
    /// Supplies the data and the unchanged procedures.
    base: Decoder<'a>,
}

impl<'a> SoftwareDecoder<'a> {
    /// Figure J.1.
    pub(crate) fn new(data: &'a [u8]) -> Self {
        let base = Decoder {
            data,
            bp: 0,
            a: 0,
            c: 0,
            ct: 0,
        };
        let mut d = Self { base };
        d.base.c = (d.base.byte(d.base.bp) ^ 0xFF) << 16;
        d.bytein();
        d.base.c <<= 7;
        d.base.ct -= 7;
        d.base.a = 0x8000;
        d
    }

    /// Figure J.2.
    pub(crate) fn decode(&mut self, cx: &mut Cx) -> u32 {
        let d;
        self.base.a -= qe(*cx);
        if (self.base.c >> 16) < self.base.a {
            if self.base.a & 0x8000 == 0 {
                d = self.base.mps_exchange(cx);
                self.renormd();
            } else {
                d = cx.mps;
            }
        } else {
            self.base.c -= self.base.a << 16;
            d = self.base.lps_exchange(cx);
            self.renormd();
        }
        u32::from(d)
    }

    /// Figure C.18, calling the BYTEIN of Figure J.3.
    fn renormd(&mut self) {
        loop {
            if self.base.ct == 0 {
                self.bytein();
            }
            self.base.a <<= 1;
            self.base.c <<= 1;
            self.base.ct -= 1;
            if self.base.a & 0x8000 != 0 {
                break;
            }
        }
    }

    /// Figure J.3.
    fn bytein(&mut self) {
        let d = &mut self.base;
        if d.byte(d.bp) == 0xFF {
            if d.byte(d.bp + 1) > 0x8F {
                d.ct = 8;
            } else {
                d.bp += 1;
                d.c = d.c.wrapping_add(0xFE00).wrapping_sub(d.byte(d.bp) << 9);
                d.ct = 7;
            }
        } else {
            d.bp += 1;
            d.c = d.c.wrapping_add(0xFF00).wrapping_sub(d.byte(d.bp) << 8);
            d.ct = 8;
        }
    }

    /// A, C and CT.
    pub(crate) fn registers(&self) -> (u32, u32, u32) {
        (self.base.a, self.base.c, self.base.ct)
    }
}

pub(crate) struct Encoder {
    /// `buffer[0]` is the byte before BPST.
    buffer: Vec<u8>,
    a: u32,
    c: u32,
    ct: u32,
}

impl Encoder {
    /// Figure C.10, with 0x00 in front of the first byte.
    pub(crate) fn new() -> Self {
        Self {
            buffer: vec![0],
            a: 0x8000,
            c: 0,
            ct: 12,
        }
    }

    /// Figures C.3 to C.5.
    pub(crate) fn encode(&mut self, cx: &mut Cx, d: u32) {
        if d == u32::from(cx.mps) {
            self.codemps(cx);
        } else {
            self.codelps(cx);
        }
    }

    /// Figure C.6.
    fn codelps(&mut self, cx: &mut Cx) {
        self.a -= qe(*cx);
        if self.a < qe(*cx) {
            self.c += qe(*cx);
        } else {
            self.a = qe(*cx);
        }
        to_nlps(cx);
        self.renorme();
    }

    /// Figure C.7.
    fn codemps(&mut self, cx: &mut Cx) {
        self.a -= qe(*cx);
        if self.a & 0x8000 == 0 {
            if self.a < qe(*cx) {
                self.a = qe(*cx);
            } else {
                self.c += qe(*cx);
            }
            to_nmps(cx);
            self.renorme();
        } else {
            self.c += qe(*cx);
        }
    }

    /// Figure C.8.
    fn renorme(&mut self) {
        loop {
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.ct == 0 {
                self.byteout();
            }
            if self.a & 0x8000 != 0 {
                break;
            }
        }
    }

    /// Figure C.9.
    fn byteout(&mut self) {
        let b = self.buffer.last_mut().unwrap();
        if *b != 0xFF {
            if self.c < 0x800_0000 {
                return self.byteout_plain();
            }
            *b += 1;
            if *b != 0xFF {
                return self.byteout_plain();
            }
            self.c &= 0x7FF_FFFF;
        }
        self.buffer.push((self.c >> 20) as u8);
        self.c &= 0xF_FFFF;
        self.ct = 7;
    }

    fn byteout_plain(&mut self) {
        self.buffer.push((self.c >> 19) as u8);
        self.c &= 0x7_FFFF;
        self.ct = 8;
    }

    /// Figures C.11 and C.12.
    pub(crate) fn flush(mut self) -> Vec<u8> {
        let tempc = self.c + self.a;
        self.c |= 0xFFFF;
        if self.c >= tempc {
            self.c -= 0x8000;
        }
        self.c <<= self.ct;
        self.byteout();
        self.c <<= self.ct;
        self.byteout();
        if self.buffer.last() == Some(&0xFF) {
            self.buffer.pop();
        }
        self.buffer.remove(0);
        self.buffer
    }
    /// The steps of D.4.2.
    pub(crate) fn flush_predictable(mut self) -> Vec<u8> {
        let mut k = 11 - self.ct as i32 + 1;
        while k > 0 {
            self.c <<= self.ct;
            self.byteout();
            k -= self.ct as i32;
        }
        // "Execute the BYTEOUT procedure to push the contents of the byte buffer
        // register out", which only matters for the byte in the buffer here.
        if self.buffer.last() == Some(&0xFF) {
            self.buffer.pop();
        }
        self.buffer.remove(0);
        self.buffer
    }
}
