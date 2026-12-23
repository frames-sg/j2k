// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;
use core::hint::select_unpredictable as select;

use crate::j2c::mq::{MqContext, MqDecoder};

use crate::j2c::block::contexts::{Contexts, INITIAL, REFINEMENT, RUN_LENGTH, UNIFORM};
use crate::j2c::block::grid::{Grid, Shape, COLUMNS, ROWS};
use crate::j2c::block::passes::{arithmetic_pass, raw_pass, RunSymbols, Symbols};
use crate::j2c::block::planes::{assemble, Sample};
use crate::j2c::block::raw_bits::RawReader;
use crate::j2c::block::style::{max_passes, plane_of, planes_of, PassKind};
use crate::j2c::block::{Error, Orientation, Style};

/// What to do about data that no encoder produces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Return an error for a wrong segmentation symbol and for invalid bit
    /// stuffing in raw segments. Stuffing is invalid if the byte after 0xFF has
    /// its top bit set or is missing. It only counts once the passes that are
    /// decoded have taken the last bit of the 0xFF byte.
    #[default]
    Strict,
    /// Carry on. Wrong segmentation symbols are counted, and the bit after a
    /// 0xFF byte in a raw segment is skipped whatever its value.
    Lenient,
}

/// What the coding of a code-block depends on, other than its data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    /// Columns, 1 to 1024.
    pub(crate) width: usize,
    /// Rows, 1 to 1024. The area is at most 4096.
    pub(crate) height: usize,
    /// The sub-band.
    pub(crate) orientation: Orientation,
    /// The code-block style.
    pub(crate) style: Style,
}

/// The coded data of a code-block.
///
/// `S` gives the codeword segments in order: anything that can be turned into an
/// iterator of [`Segment`]. For a slice, use `slice.iter().copied()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Coded<S> {
    /// Coded magnitude bit-planes: Mb minus the missing ones that the packet
    /// header signals (B.10.5). The first pass codes bit `bitplanes - 1`.
    pub(crate) bitplanes: u8,
    /// Coding passes to decode. The segments may hold more.
    pub(crate) passes: u8,
    /// The codeword segments, which must end where
    /// [`Style::terminates_after`] says. Only the last one may end earlier. No
    /// more are taken than the passes need.
    pub(crate) segments: S,
}

/// A codeword segment: the data between two terminations of the coder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Segment<'a> {
    /// The bytes, joined over all packets that contribute to the segment.
    pub(crate) data: &'a [u8],
    /// The number of coding passes in it, at least 1.
    pub(crate) passes: u8,
}

/// Is told when each coding pass begins and ends, for example to measure the time
/// it takes. `()` does nothing.
pub(crate) trait PassObserver {
    /// A coding pass is about to be decoded.
    #[inline(always)]
    fn begin(&mut self) {}

    /// The pass has been decoded, including the segmentation symbol. `raw` tells
    /// whether it bypassed the arithmetic coder.
    #[inline(always)]
    fn end(&mut self, kind: PassKind, raw: bool) {
        let _ = (kind, raw);
    }
}

impl PassObserver for () {}

/// Decodes code-blocks. Its buffers are kept between blocks.
#[derive(Default)]
pub(crate) struct BlockDecoder {
    grid: Grid,
    /// The 1 bits of each decoded bit-plane, from the highest down.
    planes: Vec<u64>,
    /// Number of the lowest of them.
    lowest: u32,
}

/// Which bit-planes a decoded block has, and what was wrong with its data.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the codec works out the lowest bit-plane from the pass count; tests check it here"
    )
)]
pub(crate) struct Decoded<'a> {
    grid: &'a Grid,
    lowest: u8,
    /// The last pass, unless it was a cleanup pass.
    unfinished: Option<PassKind>,
    wrong_symbols: u8,
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "only tests ask, as explained at the struct")
)]
impl Decoded<'_> {
    /// The lowest decoded bit-plane if it is the same for all coefficients,
    /// which is so after a cleanup pass. Without any passes it is the number of
    /// bit-planes.
    #[must_use]
    pub(crate) fn uniform_lowest_plane(&self) -> Option<u8> {
        self.unfinished.is_none().then_some(self.lowest)
    }

    /// The lowest bit-plane in which the coefficient was decoded. That is
    /// Mb - Nb(u, v) in Equations (E-6) and (E-8). Returns `None` outside the
    /// block.
    #[must_use]
    pub(crate) fn lowest_plane(&self, x: usize, y: usize) -> Option<u8> {
        let shape = self.grid.shape;
        if x >= shape.width || y >= shape.height {
            return None;
        }
        let cell = self.grid.cell(y / ROWS * shape.columns() + x / COLUMNS)?;
        let coded_last = match self.unfinished {
            None => u64::MAX,
            Some(PassKind::Significance) => cell.visited,
            Some(_) => cell.visited | cell.signs.significant,
        };
        let at = ROWS * (x % COLUMNS) + y % ROWS;
        Some(self.lowest + u8::from(coded_last >> at & 1 == 0))
    }

    /// The number of wrong segmentation symbols, always 0 in strict mode.
    #[must_use]
    pub(crate) fn wrong_segmentation_symbols(&self) -> u8 {
        self.wrong_symbols
    }
}

/// Symbols from the arithmetic decoder.
struct Arithmetic<'a> {
    decoder: MqDecoder<'a>,
    contexts: Contexts,
}

impl Arithmetic<'_> {
    #[inline(always)]
    fn decode(&mut self, context: usize) -> u32 {
        let cx: &mut MqContext = &mut self.contexts[context % 32];
        self.decoder.decode(cx)
    }
}

impl Symbols for Arithmetic<'_> {
    const USES_CONTEXTS: bool = true;

    #[inline(always)]
    fn begin_word(&mut self, _index: usize) {}

    #[inline(always)]
    fn significance(&mut self, context: usize, _at: u32) -> bool {
        self.decode(context) != 0
    }

    #[inline(always)]
    fn sign(&mut self, rule: impl FnOnce() -> (usize, u32), _at: u32) -> u64 {
        let (context, xor_bit) = rule();
        u64::from(self.decode(context) ^ xor_bit)
    }

    #[inline(always)]
    fn refinement(&mut self, mut todo: u64, near: u64, later: u64) -> u64 {
        // With only three contexts, all can stay in registers.
        let [mut alone, mut some, mut again] = [0, 1, 2].map(|at| self.contexts[REFINEMENT + at]);
        let mut ones = 0;
        while todo != 0 {
            let bit = todo.isolate_lowest_one();
            todo &= todo - 1;
            let (is_later, is_near) = (later & bit != 0, near & bit != 0);
            let mut cx = select(is_later, again, select(is_near, some, alone));
            let one = self.decoder.decode(&mut cx);
            again = select(is_later, cx, again);
            some = select(is_near, cx, some);
            alone = select(is_later | is_near, alone, cx);
            ones |= bit & u64::from(one).wrapping_neg();
        }
        for (at, cx) in [alone, some, again].into_iter().enumerate() {
            self.contexts[REFINEMENT + at] = cx;
        }
        ones
    }
}

impl RunSymbols for Arithmetic<'_> {
    #[inline(always)]
    fn zero_columns(&mut self, columns: u32, _at: u32) -> (u32, Option<u32>) {
        let context = self.contexts[RUN_LENGTH];
        let mut zero = 0;
        // As long as 0 is the MPS, many columns can be decoded at once.
        if context.mps() == 0 {
            // Usually all of them. Asking first lets the CPU carry on with that
            // assumption.
            if self.decoder.mps_run(context) >= columns {
                self.decoder.take_mps_run(context, columns);
                return (columns, None);
            }
            zero = self.decoder.take_mps_run(context, columns);
        }
        if self.decode(RUN_LENGTH) == 0 {
            return (zero + 1, None);
        }
        let high = self.decode(UNIFORM);
        (zero, Some(high << 1 | self.decode(UNIFORM)))
    }
}

/// Symbols that bypass the arithmetic coder.
struct Raw<'a>(RawReader<'a>);

impl Symbols for Raw<'_> {
    const USES_CONTEXTS: bool = false;

    #[inline(always)]
    fn begin_word(&mut self, _index: usize) {}

    #[inline(always)]
    fn significance(&mut self, _context: usize, _at: u32) -> bool {
        self.0.bit() != 0
    }

    #[inline(always)]
    fn sign(&mut self, _rule: impl FnOnce() -> (usize, u32), _at: u32) -> u64 {
        self.0.bit()
    }

    #[inline(always)]
    fn refinement(&mut self, mut todo: u64, _near: u64, _later: u64) -> u64 {
        let mut ones = 0;
        while todo != 0 {
            ones |= self.0.bit() << todo.trailing_zeros();
            todo &= todo - 1;
        }
        ones
    }
}

impl BlockDecoder {
    /// Creates a decoder without allocating.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            grid: Grid::EMPTY,
            planes: Vec::new(),
            lowest: 0,
        }
    }

    /// The most that [`prepare`](Self::prepare) makes the decoder hold in total,
    /// in bytes. Returns `None` for an invalid size or more than 63 bit-planes.
    #[must_use]
    pub(crate) fn workspace_bytes(width: usize, height: usize, max_bitplanes: u8) -> Option<usize> {
        let shape = Shape::new(width, height).ok()?;
        let planes = shape.plane_words(max_bitplanes, u64::MAX_BITPLANES).ok()?;
        Some(Grid::bytes(shape) + planes * size_of::<u64>())
    }

    /// Reserves all memory for blocks that are at most `width` wide, at most
    /// `height` high and have at most `max_bitplanes` coded bit-planes. Decoding
    /// any of them does not allocate afterwards. That does not hold for a block
    /// that is larger in one direction, even if its area is smaller.
    ///
    /// The size must be valid for a block. Memory that is already reserved is
    /// kept.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSize`], [`Error::TooManyBitplanes`] if there are more than
    /// 63, or [`Error::OutOfMemory`].
    pub(crate) fn prepare(
        &mut self,
        width: usize,
        height: usize,
        max_bitplanes: u8,
    ) -> Result<(), Error> {
        let shape = Shape::new(width, height)?;
        let planes = shape.plane_words(max_bitplanes, u64::MAX_BITPLANES)?;
        self.grid.reserve(shape)?;
        self.planes.clear();
        self.planes.try_reserve_exact(planes)?;
        Ok(())
    }

    /// The memory that the decoder holds, in bytes.
    #[must_use]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.grid.allocated_bytes() + self.planes.capacity() * size_of::<u64>()
    }

    /// Decodes a block into `out`, whose rows are `stride` samples apart.
    ///
    /// The samples hold the decoded bits at their true positions with zeros
    /// below them, so reconstruction (E.1.1.2) is left to the caller. See
    /// [`Decoded::lowest_plane`].
    ///
    /// A segment that ends early is continued with 1 bits (D.4.1), in both modes.
    ///
    /// # Errors
    ///
    /// See [`Error`]. If one is returned, `out` is unchanged.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    #[cfg(test)]
    pub(crate) fn decode<'a, T: Sample>(
        &mut self,
        block: &Block,
        coded: Coded<impl IntoIterator<Item = Segment<'a>>>,
        mode: Mode,
        out: &mut [T],
        stride: usize,
    ) -> Result<Decoded<'_>, Error> {
        self.decode_observed(block, coded, mode, out, stride, &mut ())
    }

    /// Like `decode`, and tells `observer` about each pass.
    ///
    /// # Errors
    ///
    /// The same as for `decode`. The observer is not told about the end of a pass
    /// that fails.
    #[cfg(test)]
    pub(crate) fn decode_observed<'a, T: Sample>(
        &mut self,
        block: &Block,
        coded: Coded<impl IntoIterator<Item = Segment<'a>>>,
        mode: Mode,
        out: &mut [T],
        stride: usize,
        observer: &mut impl PassObserver,
    ) -> Result<Decoded<'_>, Error> {
        let shape = Shape::new(block.width, block.height)?;
        if coded.bitplanes > T::MAX_BITPLANES {
            return Err(Error::TooManyBitplanes);
        }
        if u32::from(coded.passes) > max_passes(coded.bitplanes.into()) {
            return Err(Error::TooManyPasses);
        }
        shape.check_buffer(out.len(), stride)?;
        let last = u32::from(coded.passes).checked_sub(1).map(PassKind::of);
        let wrong_symbols = self.decode_planes(block, coded, mode, observer)?;
        for (stripe, rows) in out
            .chunks_mut(stride * ROWS)
            .enumerate()
            .take(shape.stripes())
        {
            self.write_stripe(stripe, rows, stride);
        }
        Ok(Decoded {
            grid: &self.grid,
            lowest: self.lowest as u8,
            unfinished: last.filter(|&kind| kind != PassKind::Cleanup),
            wrong_symbols,
        })
    }

    /// Writes the samples of rows `4 * number` to `4 * number + 3`, as far as the
    /// block that was decoded last has them, to the start of `out`.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub(crate) fn write_stripe<T: Sample>(&self, number: usize, out: &mut [T], stride: usize) {
        assemble(&self.grid, &self.planes, self.lowest, number, out, stride);
    }

    /// The part of `decode` that needs the data. The samples stay
    /// in the decoder until the next block, for
    /// [`write_stripe`](Self::write_stripe). Returns the number of wrong
    /// segmentation symbols.
    ///
    /// # Errors
    ///
    /// The same as for `decode`, after which there is no block to write.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub(crate) fn decode_planes<'a>(
        &mut self,
        block: &Block,
        coded: Coded<impl IntoIterator<Item = Segment<'a>>>,
        mode: Mode,
        observer: &mut impl PassObserver,
    ) -> Result<u8, Error> {
        let shape = Shape::new(block.width, block.height)?;
        if coded.bitplanes > u64::MAX_BITPLANES {
            return Err(Error::TooManyBitplanes);
        }
        let passes = u32::from(coded.passes);
        if passes > max_passes(coded.bitplanes.into()) {
            return Err(Error::TooManyPasses);
        }

        let planes = planes_of(passes);
        self.lowest = u32::from(coded.bitplanes) - planes;
        let len = shape.words() * planes as usize;
        self.grid.reset(shape)?;
        self.planes.clear();
        self.planes.try_reserve_exact(len)?;
        self.planes.resize(len, 0);

        let segments = coded.segments.into_iter();
        self.decode_passes(block, passes, segments, mode, observer)
    }

    /// Decodes all passes and returns the number of wrong segmentation symbols.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn decode_passes<'a>(
        &mut self,
        block: &Block,
        passes: u32,
        mut segments: impl Iterator<Item = Segment<'a>>,
        mode: Mode,
        observer: &mut impl PassObserver,
    ) -> Result<u8, Error> {
        let style = block.style;
        let causal = style.vertically_causal;
        let mut contexts = INITIAL;
        let mut wrong_symbols = 0;
        let mut pass = 0;
        while pass < passes {
            let segment = segments.next().ok_or(Error::SegmentMismatch)?;
            let end = pass + u32::from(segment.passes);
            // A segment ends at the first termination, or anywhere before it if
            // it is the last one.
            let terminated = end > pass && style.terminates_after(end - 1);
            if end == pass || style.terminates_within(pass, end - 1) || !terminated && end < passes
            {
                return Err(Error::SegmentMismatch);
            }
            let end = end.min(passes);

            if style.is_raw(pass) {
                let mut symbols = Raw(RawReader::new(segment.data));
                for pass in pass..end {
                    let kind = PassKind::of(pass);
                    let (grid, plane) = self.pass_state(pass);
                    observer.begin();
                    symbols = raw_pass(kind, grid, causal, plane, symbols);
                    observer.end(kind, true);
                }
                if mode == Mode::Strict && symbols.0.passed_invalid_stuffing() {
                    return Err(Error::RawStuffing { pass: pass as u8 });
                }
            } else {
                let mut symbols = Arithmetic {
                    decoder: MqDecoder::new(segment.data),
                    contexts,
                };
                for pass in pass..end {
                    if style.reset_contexts {
                        symbols.contexts = INITIAL;
                    }
                    let kind = PassKind::of(pass);
                    let (grid, plane) = self.pass_state(pass);
                    observer.begin();
                    symbols =
                        arithmetic_pass(kind, block.orientation, grid, causal, plane, symbols);
                    if style.segmentation_symbols && kind == PassKind::Cleanup {
                        let symbol =
                            (0..4).fold(0, |symbol, _| symbol << 1 | symbols.decode(UNIFORM));
                        if symbol != 0b1010 {
                            if mode == Mode::Strict {
                                return Err(Error::SegmentationSymbol { pass: pass as u8 });
                            }
                            wrong_symbols += 1;
                        }
                    }
                    observer.end(kind, false);
                }
                contexts = symbols.contexts;
            }
            pass = end;
        }
        Ok(wrong_symbols)
    }

    /// The state and the words of the bit-plane that a pass works on.
    #[inline]
    fn pass_state(&mut self, pass: u32) -> (&mut Grid, &mut [u64]) {
        let words = self.grid.shape.words();
        let start = plane_of(pass) as usize * words;
        let plane = self.planes.get_mut(start..start + words);
        (&mut self.grid, plane.unwrap_or_default())
    }
}
