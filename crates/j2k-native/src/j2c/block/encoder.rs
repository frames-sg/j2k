// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;
use core::hint::select_unpredictable as select;

use crate::j2c::mq::MqEncoder;

use crate::j2c::block::contexts::{Contexts, INITIAL, REFINEMENT, RUN_LENGTH, UNIFORM};
use crate::j2c::block::grid::{Grid, Shape, COLUMNS, ROWS};
use crate::j2c::block::passes::{arithmetic_pass, raw_pass, RunSymbols, Symbols};
use crate::j2c::block::planes::{disassemble, Bits, Coefficient};
use crate::j2c::block::raw_bits::RawWriter;
use crate::j2c::block::style::{max_passes, plane_of, PassKind};
use crate::j2c::block::{Block, Error, Segment};

/// Bit-planes of the largest magnitude, that of `i64::MIN`.
const MAX_BITPLANES: u8 = 64;

/// Encodes code-blocks. Its buffers are kept between blocks.
#[derive(Default)]
pub(crate) struct BlockEncoder {
    grid: Grid,
    /// The magnitude bits, all words of the highest bit-plane first.
    planes: Vec<u64>,
    /// The signs of all words.
    negative: Vec<u64>,
    mq: MqEncoder,
    /// All segments, one after the other.
    data: Vec<u8>,
    /// Length and number of passes of each segment.
    segments: Vec<(usize, u8)>,
}

/// An encoded code-block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Encoded<'a> {
    bitplanes: u8,
    passes: u8,
    data: &'a [u8],
    segments: &'a [(usize, u8)],
}

impl<'a> Encoded<'a> {
    /// Magnitude bit-planes from the highest one that is not zero down, 0 for a
    /// block of zeros. The packet header signals Mb minus this number (B.10.5).
    #[must_use]
    pub(crate) fn bitplanes(&self) -> u8 {
        self.bitplanes
    }

    /// The number of coding passes.
    #[must_use]
    pub(crate) fn passes(&self) -> u8 {
        self.passes
    }

    /// The bytes of all segments in order.
    #[must_use]
    pub(crate) fn data(&self) -> &'a [u8] {
        self.data
    }

    /// The codeword segments. Their lengths and pass counts are the ones to
    /// signal in packet headers (B.10.7.2).
    pub(crate) fn segments(&self) -> impl ExactSizeIterator<Item = Segment<'a>> + use<'a> {
        let mut rest = self.data;
        self.segments.iter().map(move |&(len, passes)| {
            let (data, after) = rest.split_at_checked(len).unwrap_or((rest, &[]));
            rest = after;
            Segment { data, passes }
        })
    }
}

/// The word being coded, as the encoder knows it.
struct Truth<'a> {
    /// The words of the current bit-plane and of the signs.
    plane: &'a [u64],
    negative: &'a [u64],
    ones: u64,
    signs: u64,
}

impl<'a> Truth<'a> {
    fn new(plane: &'a [u64], negative: &'a [u64]) -> Self {
        Self {
            plane,
            negative,
            ones: 0,
            signs: 0,
        }
    }

    #[inline(always)]
    fn begin_word(&mut self, index: usize) {
        self.ones = self.plane.get(index).copied().unwrap_or(0);
        self.signs = self.negative.get(index).copied().unwrap_or(0);
    }
}

/// Symbols for the arithmetic encoder. The encoder and the contexts are held by
/// value, so that they can stay in CPU registers during a pass.
struct Arithmetic<'a> {
    encoder: MqEncoder,
    contexts: Contexts,
    truth: Truth<'a>,
}

/// The most decisions that one pass makes in a word: one for each coefficient
/// and its sign, two more for each column that takes a run-length symbol, and the
/// segmentation symbol after the last word.
const WORD_DECISIONS: usize = 2 * COLUMNS * ROWS + 2 * COLUMNS + 4;

impl Arithmetic<'_> {
    /// Encodes a symbol, for which `begin_word` has made room.
    #[inline(always)]
    fn encode(&mut self, context: usize, bit: u32) {
        self.encoder
            .encode_reserved(&mut self.contexts[context % 32], bit);
    }
}

impl Symbols for Arithmetic<'_> {
    const USES_CONTEXTS: bool = true;

    #[inline(always)]
    fn begin_word(&mut self, index: usize) {
        self.truth.begin_word(index);
        // If this fails, bytes are lost and the flush at the end reports it.
        let _ = self.encoder.reserve_decisions(WORD_DECISIONS);
    }

    #[inline(always)]
    fn significance(&mut self, context: usize, at: u32) -> bool {
        let bit = (self.truth.ones >> at) as u32 & 1;
        self.encode(context, bit);
        bit != 0
    }

    #[inline(always)]
    fn sign(&mut self, rule: impl FnOnce() -> (usize, u32), at: u32) -> u64 {
        let (context, xor_bit) = rule();
        let sign = self.truth.signs >> at & 1;
        self.encode(context, sign as u32 ^ xor_bit);
        sign
    }

    #[inline(always)]
    fn refinement(&mut self, mut todo: u64, near: u64, later: u64) -> u64 {
        let coded = self.truth.ones & todo;
        // With only three contexts, all can stay in registers.
        let [mut alone, mut some, mut again] = [0, 1, 2].map(|at| self.contexts[REFINEMENT + at]);
        while todo != 0 {
            let bit = todo.isolate_lowest_one();
            todo &= todo - 1;
            let (is_later, is_near) = (later & bit != 0, near & bit != 0);
            let mut cx = select(is_later, again, select(is_near, some, alone));
            self.encoder
                .encode_reserved(&mut cx, u32::from(coded & bit != 0));
            again = select(is_later, cx, again);
            some = select(is_near, cx, some);
            alone = select(is_later | is_near, alone, cx);
        }
        for (at, cx) in [alone, some, again].into_iter().enumerate() {
            self.contexts[REFINEMENT + at] = cx;
        }
        coded
    }
}

impl RunSymbols for Arithmetic<'_> {
    #[inline(always)]
    fn zero_columns(&mut self, columns: u32, at: u32) -> (u32, Option<u32>) {
        let ones = self.truth.ones >> at;
        let zero = (ones.trailing_zeros() / 4).min(columns);
        let mut left = zero;
        while left > 0 {
            // As long as 0 is the MPS, many columns can be encoded at once.
            let context = self.contexts[RUN_LENGTH];
            if context.mps() == 0 {
                left -= self.encoder.put_mps_run(context, left);
                if left == 0 {
                    break;
                }
            }
            self.encode(RUN_LENGTH, 0);
            left -= 1;
        }
        if zero == columns {
            return (zero, None);
        }
        let row = ones.trailing_zeros() % 4;
        self.encode(RUN_LENGTH, 1);
        self.encode(UNIFORM, row >> 1);
        self.encode(UNIFORM, row & 1);
        (zero, Some(row))
    }
}

/// Symbols that bypass the arithmetic coder.
struct Raw<'a> {
    writer: RawWriter,
    out: &'a mut Vec<u8>,
    truth: Truth<'a>,
    result: Result<(), Error>,
}

impl Raw<'_> {
    #[inline(always)]
    fn push(&mut self, bit: u64) {
        if let Err(error) = self.writer.push(bit, self.out) {
            self.result = Err(error);
        }
    }
}

impl Symbols for Raw<'_> {
    const USES_CONTEXTS: bool = false;

    #[inline(always)]
    fn begin_word(&mut self, index: usize) {
        self.truth.begin_word(index);
    }

    #[inline(always)]
    fn significance(&mut self, _context: usize, at: u32) -> bool {
        let bit = self.truth.ones >> at & 1;
        self.push(bit);
        bit != 0
    }

    #[inline(always)]
    fn sign(&mut self, _rule: impl FnOnce() -> (usize, u32), at: u32) -> u64 {
        let sign = self.truth.signs >> at & 1;
        self.push(sign);
        sign
    }

    #[inline(always)]
    fn refinement(&mut self, mut todo: u64, _near: u64, _later: u64) -> u64 {
        let coded = self.truth.ones & todo;
        while todo != 0 {
            self.push(coded >> todo.trailing_zeros() & 1);
            todo &= todo - 1;
        }
        coded
    }
}

/// The most bytes that a block can take in any style.
///
/// In each bit-plane, a coefficient takes one decision, and a segmentation symbol
/// takes four. Once per block, a coefficient takes another one for its sign, and
/// a column can turn out not to be zero in a run-length symbol. That costs three
/// decisions in place of one at least. A column has a significant coefficient
/// from then on and takes no more run-length symbols.
fn max_data(shape: Shape, bitplanes: u8) -> Option<usize> {
    const LABELS: usize = 19;
    let bitplanes = usize::from(bitplanes);
    let passes = max_passes(bitplanes as u32) as usize;
    let area = shape.width * shape.height;
    let columns = shape.width * shape.stripes();
    let decisions = (area + 4) * bitplanes + area + 2 * columns;
    // Contexts may start again in each pass, and each pass may be a segment. Raw
    // segments take one bit for a decision, which is less than allowed for here.
    MqEncoder::max_len(decisions, LABELS * passes, passes)
}

/// Room that is asked for in front of the last symbols.
const MQ_MARGIN: usize = 2 * WORD_DECISIONS;

impl BlockEncoder {
    /// Creates an encoder without allocating.
    #[must_use]
    #[cfg(test)]
    pub(crate) const fn new() -> Self {
        Self {
            grid: Grid::EMPTY,
            planes: Vec::new(),
            negative: Vec::new(),
            mq: MqEncoder::new(),
            data: Vec::new(),
            segments: Vec::new(),
        }
    }

    /// The most memory that the encoder needs for blocks of at most this size and
    /// this many bit-planes, in bytes. Returns `None` for an invalid size or more than 64 bit-planes.
    ///
    /// This allows for the longest possible output in any style, which is far more
    /// than real blocks take.
    #[must_use]
    pub(crate) fn workspace_bytes(width: usize, height: usize, max_bitplanes: u8) -> Option<usize> {
        let shape = Shape::new(width, height).ok()?;
        let planes = shape.plane_words(max_bitplanes, MAX_BITPLANES).ok()?;
        let words = planes + shape.words();
        let data = max_data(shape, max_bitplanes)?;
        let segments = max_passes(max_bitplanes.into()) as usize;
        Some(
            Grid::bytes(shape)
                + words * size_of::<u64>()
                + 2 * data
                + MQ_MARGIN
                + MqEncoder::MARGIN
                + segments * size_of::<(usize, u8)>(),
        )
    }

    /// The memory that the encoder holds, in bytes.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.grid.allocated_bytes()
            + (self.planes.capacity() + self.negative.capacity()) * size_of::<u64>()
            + self.data.capacity()
            + self.mq.capacity()
            + self.segments.capacity() * size_of::<(usize, u8)>()
    }

    /// Encodes a block whose rows are `stride` samples apart, down to the lowest
    /// bit-plane or until `pass_limit` passes are coded.
    ///
    /// Of 64-bit numbers, only `i64::MIN` has a magnitude with 64 bit-planes.
    /// [`BlockDecoder`](crate::j2c::block::BlockDecoder) cannot decode such a block, because
    /// its samples have no room for the sign.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSize`], [`Error::BufferTooSmall`] or
    /// [`Error::OutOfMemory`].
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub(crate) fn encode<T: Coefficient>(
        &mut self,
        block: &Block,
        samples: &[T],
        stride: usize,
        pass_limit: Option<u8>,
    ) -> Result<Encoded<'_>, Error> {
        let shape = Shape::new(block.width, block.height)?;
        shape.check_buffer(samples.len(), stride)?;
        self.data.clear();
        self.segments.clear();
        self.grid.reset(shape)?;

        let all = (0..shape.height)
            .filter_map(|y| samples.get(y * stride..y * stride + shape.width))
            .flatten()
            .fold(T::Magnitude::default(), |all, value| {
                all.union(value.split().0)
            });
        let bitplanes = all.into().bit_width();
        let passes = max_passes(bitplanes).min(pass_limit.map_or(u32::MAX, u32::from));
        disassemble(
            shape,
            samples,
            stride,
            bitplanes,
            &mut self.planes,
            &mut self.negative,
        )?;

        self.encode_passes(block, passes)?;
        Ok(Encoded {
            bitplanes: bitplanes as u8,
            passes: passes as u8,
            data: &self.data,
            segments: &self.segments,
        })
    }

    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn encode_passes(&mut self, block: &Block, passes: u32) -> Result<(), Error> {
        let style = block.style;
        let causal = style.vertically_causal;
        let words = self.grid.shape.words();
        let mut contexts = INITIAL;
        let mut pass = 0;
        while pass < passes {
            let start = self.data.len();
            let first = pass;
            let end = (first..passes)
                .find(|&pass| style.terminates_after(pass))
                .map_or(passes, |last| last + 1);
            let grid = &mut self.grid;
            let truth = |pass| {
                let from = plane_of(pass) as usize * words;
                let plane = self.planes.get(from..from + words);
                Truth::new(plane.unwrap_or_default(), &self.negative)
            };
            if style.is_raw(first) {
                let mut raw = Raw {
                    writer: RawWriter::default(),
                    out: &mut self.data,
                    truth: truth(first),
                    result: Ok(()),
                };
                for pass in first..end {
                    raw.truth = truth(pass);
                    raw = raw_pass(PassKind::of(pass), grid, causal, &mut [], raw);
                    raw.result?;
                }
                raw.writer.finish(style.predictable_termination, raw.out)?;
            } else {
                self.mq.clear();
                for pass in first..end {
                    if style.reset_contexts {
                        contexts = INITIAL;
                    }
                    let kind = PassKind::of(pass);
                    let mut symbols = arithmetic_pass(
                        kind,
                        block.orientation,
                        grid,
                        causal,
                        &mut [],
                        Arithmetic {
                            encoder: core::mem::take(&mut self.mq),
                            contexts,
                            truth: truth(pass),
                        },
                    );
                    if style.segmentation_symbols && kind == PassKind::Cleanup {
                        for bit in [1, 0, 1, 0] {
                            symbols.encode(UNIFORM, bit);
                        }
                    }
                    self.mq = symbols.encoder;
                    contexts = symbols.contexts;
                }
                let len = if style.predictable_termination {
                    self.mq.flush_predictable()?
                } else {
                    self.mq.flush()?
                };
                self.data.try_reserve(len)?;
                self.data.extend_from_slice(self.mq.bytes());
            }
            self.segments.try_reserve(1)?;
            self.segments
                .push((self.data.len() - start, (end - first) as u8));
            pass = end;
        }
        Ok(())
    }
}
