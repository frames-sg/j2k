// SPDX-License-Identifier: MIT OR Apache-2.0

//! A plain code-block coder that follows Annex D step by step, one coefficient
//! at a time, with no attempt at speed. The coder is tested against it.
//!
//! One procedure serves both directions, as in Figure D.3: it asks a `Coder` for
//! each symbol of Table D.11. A decoder reads the symbol; an encoder looks up
//! the true value and writes it.

use crate::j2c::block::{Orientation, Style};
use crate::j2c::mq::{MqContext, MqDecoder, MqEncoder};

const RUN_LENGTH: usize = 17;
const UNIFORM: usize = 18;

/// Table D.7, indexed by the context labels of Annex D.
fn initial_contexts() -> [MqContext; 19] {
    let mut contexts = [MqContext::INITIAL; 19];
    contexts[0] = MqContext::ZERO_NEIGHBOURS;
    contexts[RUN_LENGTH] = MqContext::RUN_LENGTH;
    contexts[UNIFORM] = MqContext::UNIFORM;
    contexts
}

/// Table D.1.
fn significance_label(orientation: Orientation, h: u32, v: u32, d: u32) -> usize {
    match orientation {
        Orientation::LL | Orientation::LH => match (h, v, d) {
            (2, _, _) => 8,
            (1, 1.., _) => 7,
            (1, 0, 1..) => 6,
            (1, 0, 0) => 5,
            (0, 2, _) => 4,
            (0, 1, _) => 3,
            (0, 0, 2..) => 2,
            (0, 0, 1) => 1,
            _ => 0,
        },
        Orientation::HL => match (h, v, d) {
            (_, 2, _) => 8,
            (1.., 1, _) => 7,
            (0, 1, 1..) => 6,
            (0, 1, 0) => 5,
            (2, 0, _) => 4,
            (1, 0, _) => 3,
            (0, 0, 2..) => 2,
            (0, 0, 1) => 1,
            _ => 0,
        },
        Orientation::HH => match (h + v, d) {
            (_, 3..) => 8,
            (1.., 2) => 7,
            (0, 2) => 6,
            (2.., 1) => 5,
            (1, 1) => 4,
            (0, 1) => 3,
            (2.., 0) => 2,
            (1, 0) => 1,
            _ => 0,
        },
    }
}

#[expect(
    clippy::match_same_arms,
    reason = "one arm for each row of the table, in its order"
)]
/// Table D.2. A neighbour is 0 if insignificant, else 1 or -1 by its sign.
fn contribution(first: i32, second: i32) -> i32 {
    match (first, second) {
        (1, 1) => 1,
        (-1, 1) => 0,
        (0, 1) => 1,
        (1, -1) => 0,
        (-1, -1) => -1,
        (0, -1) => -1,
        (1, 0) => 1,
        (-1, 0) => -1,
        _ => 0,
    }
}

/// Table D.3: context label and `XORbit`.
fn sign_label(horizontal: i32, vertical: i32) -> (usize, u32) {
    match (horizontal, vertical) {
        (1, 1) => (13, 0),
        (1, 0) => (12, 0),
        (1, -1) => (11, 0),
        (0, 1) => (10, 0),
        (0, 0) => (9, 0),
        (0, -1) => (10, 1),
        (-1, 1) => (11, 1),
        (-1, 0) => (12, 1),
        _ => (13, 1),
    }
}

/// Table D.4.
fn refinement_label(neighbours: u32, first: bool) -> usize {
    match (neighbours, first) {
        (_, false) => 16,
        (1.., true) => 15,
        (0, true) => 14,
    }
}

/// Codes one symbol. `truth` is the value to encode; a decoder ignores it.
pub(crate) trait Coder {
    fn arithmetic(&mut self, cx: &mut MqContext, truth: u32) -> u32;
    fn raw(&mut self, truth: u32) -> u32;
}

/// Everything known about the block while it is coded.
pub(crate) struct Model {
    width: usize,
    height: usize,
    orientation: Orientation,
    style: Style,
    significant: Vec<bool>,
    negative: Vec<bool>,
    refined: Vec<bool>,
    /// Coded in the significance propagation pass of the current bit-plane.
    visited: Vec<bool>,
    pub(crate) magnitude: Vec<u64>,
    /// Lowest bit-plane in which each coefficient was coded.
    pub(crate) lowest: Vec<u32>,
    contexts: [MqContext; 19],
    /// Sign and magnitude to encode; zeros for a decoder.
    truth: Vec<(bool, u64)>,
    /// Coding passes after which the segmentation symbol was wrong.
    pub(crate) bad_symbols: Vec<u32>,
    /// First passes of the raw segments in which bad stuffing was read.
    pub(crate) bad_stuffing: Vec<u32>,
    /// How many decisions of each kind were coded, for statistics.
    pub(crate) decisions: u64,
    /// The same by pass: cleanup, significance propagation, refinement.
    pub(crate) decisions_by_pass: [u64; 3],
}

impl Model {
    fn new(
        width: usize,
        height: usize,
        orientation: Orientation,
        style: Style,
        bitplanes: u32,
        truth: Vec<(bool, u64)>,
    ) -> Self {
        let area = width * height;
        Self {
            width,
            height,
            orientation,
            style,
            significant: vec![false; area],
            negative: vec![false; area],
            refined: vec![false; area],
            visited: vec![false; area],
            magnitude: vec![0; area],
            lowest: vec![bitplanes; area],
            contexts: initial_contexts(),
            truth,
            bad_symbols: Vec::new(),
            bad_stuffing: Vec::new(),
            decisions: 0,
            decisions_by_pass: [0; 3],
        }
    }

    pub(crate) fn negative(&self) -> &[bool] {
        &self.negative
    }

    /// State of the neighbour at offset (dx, dy) of (x, y), Figure D.2: 0, 1 or
    /// -1. Neighbours outside the block count as insignificant, and with
    /// vertically causal contexts so do those in the next stripe (D.7).
    fn neighbour(&self, x: usize, y: usize, dx: isize, dy: isize) -> i32 {
        let (nx, ny) = (x as isize + dx, y as isize + dy);
        if nx < 0 || ny < 0 || nx >= self.width as isize || ny >= self.height as isize {
            return 0;
        }
        let (nx, ny) = (nx as usize, ny as usize);
        if self.style.vertically_causal && ny / 4 > y / 4 {
            return 0;
        }
        let at = ny * self.width + nx;
        match (self.significant[at], self.negative[at]) {
            (false, _) => 0,
            (true, false) => 1,
            (true, true) => -1,
        }
    }

    /// Sums of the significance states: horizontal, vertical, diagonal.
    fn sums(&self, x: usize, y: usize) -> (u32, u32, u32) {
        let count = |offsets: &[(isize, isize)]| {
            offsets
                .iter()
                .filter(|&&(dx, dy)| self.neighbour(x, y, dx, dy) != 0)
                .count() as u32
        };
        (
            count(&[(-1, 0), (1, 0)]),
            count(&[(0, -1), (0, 1)]),
            count(&[(-1, -1), (1, -1), (-1, 1), (1, 1)]),
        )
    }

    fn label(&self, x: usize, y: usize) -> usize {
        let (h, v, d) = self.sums(x, y);
        significance_label(self.orientation, h, v, d)
    }

    fn code(&mut self, coder: &mut impl Coder, raw: bool, label: usize, truth: u32) -> u32 {
        self.decisions += 1;
        if raw {
            coder.raw(truth)
        } else {
            coder.arithmetic(&mut self.contexts[label], truth)
        }
    }

    fn true_bit(&self, at: usize, plane: u32) -> u32 {
        (self.truth[at].1 >> plane) as u32 & 1
    }

    /// The coefficient has its first 1 bit in this plane; code the sign (D.3.2).
    fn becomes_significant(
        &mut self,
        coder: &mut impl Coder,
        raw: bool,
        x: usize,
        y: usize,
        plane: u32,
    ) {
        let at = y * self.width + x;
        let truth = u32::from(self.truth[at].0);
        let sign = if raw {
            self.code(coder, true, 0, truth)
        } else {
            let horizontal = contribution(self.neighbour(x, y, -1, 0), self.neighbour(x, y, 1, 0));
            let vertical = contribution(self.neighbour(x, y, 0, -1), self.neighbour(x, y, 0, 1));
            let (label, xor_bit) = sign_label(horizontal, vertical);
            self.code(coder, false, label, truth ^ xor_bit) ^ xor_bit
        };
        self.significant[at] = true;
        self.negative[at] = sign == 1;
        self.magnitude[at] |= 1 << plane;
    }

    /// Calls `visit` for every coefficient in the order of Figure D.1.
    fn scan(&mut self, mut visit: impl FnMut(&mut Self, usize, usize)) {
        for top in (0..self.height).step_by(4) {
            for x in 0..self.width {
                for y in top..(top + 4).min(self.height) {
                    visit(self, x, y);
                }
            }
        }
    }

    /// D.3.1
    fn significance_propagation(&mut self, coder: &mut impl Coder, raw: bool, plane: u32) {
        self.visited.fill(false);
        self.scan(|model, x, y| {
            let at = y * model.width + x;
            let label = model.label(x, y);
            if model.significant[at] || label == 0 {
                return;
            }
            let truth = model.true_bit(at, plane);
            if model.code(coder, raw, label, truth) == 1 {
                model.becomes_significant(coder, raw, x, y, plane);
            }
            model.visited[at] = true;
            model.lowest[at] = plane;
        });
    }

    /// D.3.3
    fn magnitude_refinement(&mut self, coder: &mut impl Coder, raw: bool, plane: u32) {
        self.scan(|model, x, y| {
            let at = y * model.width + x;
            if !model.significant[at] || model.visited[at] {
                return;
            }
            let (h, v, d) = model.sums(x, y);
            let label = refinement_label(h + v + d, !model.refined[at]);
            let truth = model.true_bit(at, plane);
            let bit = model.code(coder, raw, label, truth);
            model.magnitude[at] |= u64::from(bit) << plane;
            model.refined[at] = true;
            model.lowest[at] = plane;
        });
    }

    /// D.3.4 and Table D.5
    fn cleanup(&mut self, coder: &mut impl Coder, plane: u32) {
        for top in (0..self.height).step_by(4) {
            for x in 0..self.width {
                self.cleanup_column(coder, x, top, plane);
            }
        }
        self.visited.fill(false);
    }

    fn cleanup_column(&mut self, coder: &mut impl Coder, x: usize, top: usize, plane: u32) {
        let bottom = (top + 4).min(self.height);
        let mut next = top;
        let run = bottom - top == 4
            && (top..bottom).all(|y| {
                let at = y * self.width + x;
                !self.significant[at] && !self.visited[at] && self.label(x, y) == 0
            });
        if run {
            let first = (top..bottom).position(|y| self.true_bit(y * self.width + x, plane) == 1);
            for y in top..bottom {
                self.lowest[y * self.width + x] = plane;
            }
            if self.code(coder, false, RUN_LENGTH, u32::from(first.is_some())) == 0 {
                return;
            }
            let first = first.unwrap_or(0) as u32;
            let high = self.code(coder, false, UNIFORM, first >> 1);
            let low = self.code(coder, false, UNIFORM, first & 1);
            next = top + (high << 1 | low) as usize;
            self.becomes_significant(coder, false, x, next, plane);
            next += 1;
        }
        for y in next..bottom {
            let at = y * self.width + x;
            if self.significant[at] || self.visited[at] {
                continue;
            }
            let label = self.label(x, y);
            let truth = self.true_bit(at, plane);
            if self.code(coder, false, label, truth) == 1 {
                self.becomes_significant(coder, false, x, y, plane);
            }
            self.lowest[at] = plane;
        }
    }

    /// Codes pass number `pass`, counted from 0, in a block with `bitplanes`.
    fn pass(&mut self, coder: &mut impl Coder, pass: u32, bitplanes: u32) {
        if self.style.reset_contexts {
            self.contexts = initial_contexts();
        }
        let before = self.decisions;
        let plane = bitplanes - 1 - pass.div_ceil(3);
        // Table D.9: raw from the fourth significance propagation pass on.
        let raw = self.style.bypass && pass >= 10;
        match pass % 3 {
            1 => self.significance_propagation(coder, raw, plane),
            2 => self.magnitude_refinement(coder, raw, plane),
            _ => {
                self.cleanup(coder, plane);
                if self.style.segmentation_symbols {
                    let mut symbol = 0;
                    for truth in [1, 0, 1, 0] {
                        symbol = symbol << 1 | self.code(coder, false, UNIFORM, truth);
                    }
                    if symbol != 0b1010 {
                        self.bad_symbols.push(pass);
                    }
                }
            }
        }
        self.decisions_by_pass[pass as usize % 3] += self.decisions - before;
    }
}

/// The routine of D.6 that undoes bit stuffing. The segment is extended with
/// 0xFF bytes (D.4.1).
struct RawBits<'a> {
    data: &'a [u8],
    next: usize,
    byte: u8,
    left: u32,
    /// The last bit of a 0xFF byte was read, and the segment goes on with a set
    /// bit in place of the stuffed zero, or not at all.
    bad_stuffing: bool,
}

impl RawBits<'_> {
    fn bit(&mut self) -> u32 {
        if self.left == 0 {
            let after_ff = self.byte == 0xFF;
            self.byte = self.data.get(self.next).copied().unwrap_or(0xFF);
            self.next += 1;
            self.left = if after_ff { 7 } else { 8 };
        }
        self.left -= 1;
        // `next` is past the end for bytes that are not from the segment.
        if self.left == 0 && self.byte == 0xFF && self.next <= self.data.len() {
            let stuffed = self.data.get(self.next).map(|&byte| byte >> 7);
            self.bad_stuffing |= stuffed != Some(0);
        }
        u32::from(self.byte >> self.left) & 1
    }
}

enum Source<'a> {
    Arithmetic(MqDecoder<'a>),
    Raw(RawBits<'a>),
}

impl Coder for Source<'_> {
    fn arithmetic(&mut self, cx: &mut MqContext, _truth: u32) -> u32 {
        match self {
            Self::Arithmetic(decoder) => decoder.decode(cx),
            Self::Raw(_) => panic!("arithmetic pass in a raw segment"),
        }
    }

    fn raw(&mut self, _truth: u32) -> u32 {
        match self {
            Self::Arithmetic(_) => panic!("raw pass in an arithmetic segment"),
            Self::Raw(bits) => bits.bit(),
        }
    }
}

/// Whether a segment ends after `pass`, from Tables D.8 and D.9.
pub(crate) fn segment_ends(style: Style, pass: u32) -> bool {
    style.terminate_each_pass || (style.bypass && pass >= 9 && pass % 3 != 1)
}

/// Decodes `passes` passes from segments given as bytes and pass count.
pub(crate) fn decode(
    width: usize,
    height: usize,
    orientation: Orientation,
    style: Style,
    bitplanes: u32,
    passes: u32,
    segments: &[(&[u8], u32)],
) -> Model {
    let truth = vec![(false, 0); width * height];
    let mut model = Model::new(width, height, orientation, style, bitplanes, truth);
    let mut pass = 0;
    for &(data, count) in segments {
        let raw = style.bypass && pass >= 10 && pass % 3 != 0;
        let mut source = if raw {
            Source::Raw(RawBits {
                data,
                next: 0,
                byte: 0,
                left: 0,
                bad_stuffing: false,
            })
        } else {
            Source::Arithmetic(MqDecoder::new(data))
        };
        let first = pass;
        for _ in 0..count {
            if pass < passes {
                model.pass(&mut source, pass, bitplanes);
            }
            pass += 1;
        }
        if matches!(source, Source::Raw(bits) if bits.bad_stuffing) {
            model.bad_stuffing.push(first);
        }
    }
    assert!(pass >= passes);
    model
}

/// Packs raw bits as D.6 describes.
#[derive(Default)]
struct RawPacker {
    bytes: Vec<u8>,
    byte: u8,
    filled: u32,
}

impl RawPacker {
    fn push(&mut self, bit: u32) {
        self.byte = self.byte << 1 | bit as u8;
        self.filled += 1;
        if self.filled == 8 {
            self.bytes.push(self.byte);
            // A zero bit is stuffed after 0xFF.
            self.filled = u32::from(self.byte == 0xFF);
            self.byte = 0;
        }
    }

    /// After a final 0xFF, the byte with the stuffed bit is completed too.
    fn finish(mut self, predictable: bool) -> Vec<u8> {
        let mut fill = 0;
        while self.filled != 0 {
            self.push(fill);
            if predictable {
                fill ^= 1;
            }
        }
        self.bytes
    }
}

enum Sink {
    Arithmetic(Terminator),
    Raw(RawPacker),
}

impl Coder for Sink {
    fn arithmetic(&mut self, cx: &mut MqContext, truth: u32) -> u32 {
        match self {
            Self::Arithmetic(encoder) => encoder.encode(cx, truth),
            Self::Raw(_) => panic!("arithmetic pass in a raw segment"),
        }
        truth
    }

    fn raw(&mut self, truth: u32) -> u32 {
        match self {
            Self::Arithmetic(_) => panic!("raw pass in an arithmetic segment"),
            Self::Raw(bits) => bits.push(truth),
        }
        truth
    }
}

/// The arithmetic encoder of Annex C with the two terminations: FLUSH, and for
/// predictable termination the steps of D.4.2. Registers are named as there.
struct Terminator {
    fast: MqEncoder,
    a: u32,
    c: u32,
    ct: u32,
    /// The byte buffer; the first entry stands for the byte before the segment.
    b: Vec<u8>,
}

impl Terminator {
    fn new() -> Self {
        Self {
            fast: MqEncoder::new(),
            a: 0x8000,
            c: 0,
            ct: 12,
            b: vec![0],
        }
    }

    /// Figures C.3 to C.8, with Qe taken from Table C.2 by index.
    fn encode(&mut self, cx: &mut MqContext, bit: u32) {
        let qe = QE[usize::from(cx.index())];
        let lps = bit != u32::from(cx.mps());
        self.fast.encode(cx, bit).unwrap();
        self.a -= qe;
        let renormalize = lps || self.a & 0x8000 == 0;
        if (self.a < qe) == lps || !renormalize {
            self.c += qe;
        } else {
            self.a = qe;
        }
        if renormalize {
            while {
                self.a <<= 1;
                self.c <<= 1;
                self.ct -= 1;
                if self.ct == 0 {
                    self.byte_out();
                }
                self.a & 0x8000 == 0
            } {}
        }
    }

    /// Figure C.9
    fn byte_out(&mut self) {
        let last = self.b.last_mut().unwrap();
        if *last != 0xFF && self.c >= 0x800_0000 {
            *last += 1;
            self.c &= 0x7FF_FFFF;
        }
        if *last == 0xFF {
            self.b.push((self.c >> 20) as u8);
            self.c &= 0xF_FFFF;
            self.ct = 7;
        } else {
            self.b.push((self.c >> 19) as u8);
            self.c &= 0x7_FFFF;
            self.ct = 8;
        }
    }

    fn finish(mut self, predictable: bool) -> Vec<u8> {
        if !predictable {
            self.fast.flush().unwrap();
            return self.fast.into_bytes();
        }
        // D.4.2, steps 1 to 3
        let mut k = 11 - self.ct as i32 + 1;
        while k > 0 {
            self.c <<= self.ct;
            self.byte_out();
            k -= self.ct as i32;
        }
        if *self.b.last().unwrap() == 0xFF {
            self.b.pop();
        }
        self.b.drain(..1);
        self.b
    }
}

/// Table C.2, column Qe.
const QE: [u32; 47] = [
    0x5601, 0x3401, 0x1801, 0x0AC1, 0x0521, 0x0221, 0x5601, 0x5401, 0x4801, 0x3801, 0x3001, 0x2401,
    0x1C01, 0x1601, 0x5601, 0x5401, 0x5101, 0x4801, 0x3801, 0x3401, 0x3001, 0x2801, 0x2401, 0x2201,
    0x1C01, 0x1801, 0x1601, 0x1401, 0x1201, 0x1101, 0x0AC1, 0x09C1, 0x08A1, 0x0521, 0x0441, 0x02A1,
    0x0221, 0x0141, 0x0111, 0x0085, 0x0049, 0x0025, 0x0015, 0x0009, 0x0005, 0x0001, 0x5601,
];

/// Encodes the first `passes` passes of a block. `samples` holds sign and
/// magnitude. Returns the segments with their pass counts, and the model.
pub(crate) fn encode(
    width: usize,
    height: usize,
    orientation: Orientation,
    style: Style,
    bitplanes: u32,
    passes: u32,
    samples: &[(bool, u64)],
) -> (Vec<(Vec<u8>, u32)>, Model) {
    let mut model = Model::new(
        width,
        height,
        orientation,
        style,
        bitplanes,
        samples.to_vec(),
    );
    let mut segments = Vec::new();
    let mut open: Option<(Sink, u32)> = None;
    for pass in 0..passes {
        let raw = style.bypass && pass >= 10 && pass % 3 != 0;
        let (sink, count) = open.get_or_insert_with(|| {
            let sink = if raw {
                Sink::Raw(RawPacker::default())
            } else {
                Sink::Arithmetic(Terminator::new())
            };
            (sink, 0)
        });
        model.pass(sink, pass, bitplanes);
        *count += 1;
        if segment_ends(style, pass) || pass + 1 == passes {
            let (sink, count) = open.take().unwrap();
            let bytes = match sink {
                Sink::Arithmetic(encoder) => encoder.finish(style.predictable_termination),
                Sink::Raw(bits) => bits.finish(style.predictable_termination),
            };
            segments.push((bytes, count));
        }
    }
    (segments, model)
}

/// Bit-planes needed for the largest magnitude.
pub(crate) fn bitplanes_of(samples: &[(bool, u64)]) -> u32 {
    let all = samples
        .iter()
        .fold(0, |all, &(_, magnitude)| all | magnitude);
    64 - all.leading_zeros()
}
