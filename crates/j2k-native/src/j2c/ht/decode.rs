// SPDX-License-Identifier: MIT OR Apache-2.0

//! The public decoder.

use alloc::vec::Vec;

use crate::j2c::ht::cleanup::{
    self, loads, Adjacent, Area, Floats, LowWords, Words, Workspace, RIGHT, ROW_Y,
};
use crate::j2c::ht::lanes::Lanes;
use crate::j2c::ht::memory::{
    buffer_length, extend, field_bytes, line_length, quads, Bits, Large, Small, LARGE, SMALL,
};
use crate::j2c::ht::refine::{self, Outside};
use crate::j2c::ht::unstuff::BackwardBuffer;
use crate::j2c::ht::Error;

/// A coded block: the passes of one HT set (B.1), and what is needed to interpret them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Block<'a> {
    /// 1 to 1024.
    pub(crate) width: usize,
    /// 1 to 1024. The block has at most 4096 samples.
    pub(crate) height: usize,
    /// Magnitude bit-planes of the sub-band, Mb of T.800 Formula (E-2): 1 to 31. Only the
    /// scale of `f32` samples depends on it.
    pub(crate) bitplanes: u8,
    /// Bit-planes above the one that the cleanup pass codes, `S_blk` of B.3: 0 to 30. It may be
    /// more than there are in the sub-band.
    pub(crate) missing: u8,
    /// Coding passes in the set: 1 is the cleanup pass, 2 adds `SigProp`, 3 adds `MagRef`. A block
    /// with 0 passes is zero.
    pub(crate) passes: u8,
    /// The HT cleanup segment.
    pub(crate) cleanup: &'a [u8],
    /// The HT refinement segment. If it is empty, or 29 or more bit-planes are missing, only the
    /// cleanup pass is decoded.
    pub(crate) refinement: &'a [u8],
    /// Bit 3 of the code-block style (Table A.3).
    pub(crate) vertically_causal: bool,
}

/// Decodes blocks, and keeps its memory from one to the next.
///
/// Memory is allocated when a block needs it for the first time. For a block of 64 by 64 samples
/// that is 16 KiB, or 24 KiB if its cleanup segment is longer than 8 KiB. Without vectors it is
/// 9 KiB more.
#[derive(Default)]
pub(crate) struct Decoder {
    /// VLC bits, and those of `MagRef`.
    vlc: Vec<u8>,
    /// `MagSgn` bits, and those of `SigProp`.
    mag_sgn: Vec<u8>,
    adjacent: Vec<u32>,
    /// Only for odd widths.
    right: Vec<u8>,
    /// Only without vectors.
    row: Vec<u64>,
    /// Only for odd heights.
    spare: Vec<u32>,
    spare_f32: Vec<f32>,
    /// Only for `f32` samples that can not be written in one step.
    words: Vec<u32>,
}

impl Decoder {
    /// Allocates nothing.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            vlc: Vec::new(),
            mag_sgn: Vec::new(),
            adjacent: Vec::new(),
            right: Vec::new(),
            row: Vec::new(),
            spare: Vec::new(),
            spare_f32: Vec::new(),
            words: Vec::new(),
        }
    }

    /// Allocates all memory for any blocks of up to this width and height, with any number of
    /// bit-planes, and of up to `passes` coding passes. No such block allocates more afterwards,
    /// whatever its segments contain.
    ///
    /// There is no need to call this. Most blocks use only a part of this memory.
    ///
    /// # Errors
    ///
    /// [`Error::Size`] if no block can have this size, [`Error::Passes`] for more than three
    /// passes, and [`Error::OutOfMemory`].
    #[cfg(test)]
    pub(crate) fn prepare(&mut self, width: usize, height: usize, passes: u8) -> Result<(), Error> {
        let lengths = Lengths::new(width, height, passes)?;
        extend(&mut self.vlc, lengths.vlc, 0)?;
        extend(&mut self.mag_sgn, lengths.mag_sgn, 0)?;
        extend(&mut self.adjacent, lengths.adjacent, 0)?;
        extend(&mut self.right, lengths.right, 0)?;
        extend(&mut self.row, ROW_Y + lengths.line, 0)?;
        extend(&mut self.spare, lengths.line, 0)?;
        extend(&mut self.spare_f32, lengths.line, 0.0)?;
        extend(&mut self.words, lengths.words, 0)
    }

    /// What [`Decoder::allocated_bytes`] gives after `Decoder::prepare` with these arguments on a
    /// new decoder. It is an upper bound for a decoder that has only decoded blocks within these
    /// limits. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`Error::Size`] if no block can have this size, and [`Error::Passes`] for more than three
    /// passes.
    pub(crate) fn needed_bytes(width: usize, height: usize, passes: u8) -> Result<usize, Error> {
        let lengths = Lengths::new(width, height, passes)?;
        let bytes = lengths.vlc + lengths.mag_sgn + lengths.right;
        let words = lengths.adjacent + 2 * lengths.line + lengths.words;
        Ok(bytes + 4 * words + 8 * (ROW_Y + lengths.line))
    }

    /// The memory allocated at present.
    #[must_use]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.vlc.capacity()
            + self.mag_sgn.capacity()
            + 4 * self.adjacent.capacity()
            + self.right.capacity()
            + 8 * self.row.capacity()
            + 4 * self.spare.capacity()
            + 4 * self.spare_f32.capacity()
            + 4 * self.words.capacity()
    }

    /// Decodes a block to words with sign and magnitude.
    ///
    /// Line `y` of the block goes to `out[y * stride..][..width]`. A word has the sign in bit 31
    /// and the magnitude below, with the first bit-plane of the block in bit 30 for every number
    /// of bit-planes. The bit below the lowest bit-plane decoded for a sample is 1, which adds
    /// half of that bit-plane: T.800 Formula (E-6) with r = 1/2. Samples that are zero are 0.
    ///
    /// After an error, what these places contain is not specified.
    ///
    /// # Errors
    ///
    /// There is a variant of [`Error`] for each reason. Damaged segments mostly give samples, and
    /// not errors.
    #[cfg(any(test, not(feature = "simd")))]
    pub(crate) fn decode(
        &mut self,
        block: &Block<'_>,
        out: &mut [u32],
        stride: usize,
    ) -> Result<(), Error> {
        crate::j2c::ht::with_lanes!(
            l => self.decode_on(l, block, out, stride),
            self.decode_on(crate::j2c::ht::lanes::Halves, block, out, stride)
        )
    }

    /// Applies the refinement passes of `block` to the words in `out`.
    ///
    /// They must be the ones that `Decoder::decode` has written for the same block with only
    /// one pass, and this must be the last block that this decoder has decoded. The result is
    /// the same as from `decode` with all passes. This can be repeated: with the words from the
    /// first pass in `out` again, the result is the same again.
    ///
    /// Otherwise the words are not specified. Without refinement passes nothing happens.
    ///
    /// # Errors
    ///
    /// Those of `Decoder::decode` that do not depend on the cleanup segment.
    #[cfg(any(test, not(feature = "simd")))]
    pub(crate) fn refine(
        &mut self,
        block: &Block<'_>,
        out: &mut [u32],
        stride: usize,
    ) -> Result<(), Error> {
        crate::j2c::ht::with_lanes!(
            l => self.refine_on(l, block, out, stride),
            self.refine_on(crate::j2c::ht::lanes::Halves, block, out, stride)
        )
    }

    /// Decodes a block to numbers.
    ///
    /// A sample is the magnitude in the word that `Decoder::decode` gives, moved down by
    /// `31 - bitplanes` bits, with the sign, times `step`. With `midpoint`, no bits are lost: the
    /// half below the lowest bit-plane counts as well. Otherwise the magnitude is the whole
    /// number that is left, and 0 has no sign.
    ///
    /// # Errors
    ///
    /// The same as for `Decoder::decode`.
    #[cfg(any(test, not(feature = "simd")))]
    pub(crate) fn decode_f32(
        &mut self,
        block: &Block<'_>,
        step: f32,
        midpoint: bool,
        out: &mut [f32],
        stride: usize,
    ) -> Result<(), Error> {
        crate::j2c::ht::with_lanes!(
            l => self.decode_f32_on(l, block, step, midpoint, out, stride),
            self.decode_f32_on(crate::j2c::ht::lanes::Halves, block, step, midpoint, out, stride)
        )
    }

    /// `Decoder::decode` with the instructions `simd` stands for. For use in a function
    /// that `fearless_simd` dispatches to, into which it is inlined.
    ///
    /// # Errors
    ///
    /// The same as for `Decoder::decode`.
    #[cfg(feature = "simd")]
    #[inline(always)]
    pub(crate) fn decode_with<S: fearless_simd::Simd>(
        &mut self,
        simd: S,
        block: &Block<'_>,
        out: &mut [u32],
        stride: usize,
    ) -> Result<(), Error> {
        self.decode_on(crate::j2c::ht::lanes::Vector(simd), block, out, stride)
    }

    /// `Decoder::refine` with the instructions `simd` stands for.
    ///
    /// # Errors
    ///
    /// The same as for `Decoder::refine`.
    #[cfg(feature = "simd")]
    #[inline(always)]
    pub(crate) fn refine_with<S: fearless_simd::Simd>(
        &mut self,
        simd: S,
        block: &Block<'_>,
        out: &mut [u32],
        stride: usize,
    ) -> Result<(), Error> {
        self.refine_on(crate::j2c::ht::lanes::Vector(simd), block, out, stride)
    }

    /// `Decoder::decode_f32` with the instructions `simd` stands for.
    ///
    /// # Errors
    ///
    /// The same as for `Decoder::decode`.
    #[cfg(feature = "simd")]
    #[inline(always)]
    pub(crate) fn decode_f32_with<S: fearless_simd::Simd>(
        &mut self,
        simd: S,
        block: &Block<'_>,
        step: f32,
        midpoint: bool,
        out: &mut [f32],
        stride: usize,
    ) -> Result<(), Error> {
        self.decode_f32_on(
            crate::j2c::ht::lanes::Vector(simd),
            block,
            step,
            midpoint,
            out,
            stride,
        )
    }

    #[inline(always)]
    fn decode_on<L: Lanes>(
        &mut self,
        l: L,
        block: &Block<'_>,
        out: &mut [u32],
        stride: usize,
    ) -> Result<(), Error> {
        check(block, out.len(), stride)?;
        if block.passes == 0 {
            fill(block, 0, out, stride);
            return Ok(());
        }
        if L::VECTORS {
            self.words(l, block, out, stride)
        } else {
            self.words_plain(block, out, stride)
        }
    }

    /// The only copy of the decoder without vectors.
    #[inline(never)]
    fn words_plain(
        &mut self,
        block: &Block<'_>,
        out: &mut [u32],
        stride: usize,
    ) -> Result<(), Error> {
        self.words(crate::j2c::ht::lanes::Halves, block, out, stride)
    }

    /// All passes. Everything has been checked.
    #[inline(always)]
    fn words<L: Lanes>(
        &mut self,
        l: L,
        block: &Block<'_>,
        out: &mut [u32],
        stride: usize,
    ) -> Result<(), Error> {
        if !self.cleanup_words(l, block, false, out, stride)? {
            self.cleanup_words(l, block, true, out, stride)?;
        }
        self.refine_words(l, block, out, stride)
    }

    #[inline(always)]
    fn refine_on<L: Lanes>(
        &mut self,
        l: L,
        block: &Block<'_>,
        out: &mut [u32],
        stride: usize,
    ) -> Result<(), Error> {
        check(block, out.len(), stride)?;
        // The cleanup pass has allocated all of this, if there was one.
        self.extend::<L>(block, 0)?;
        self.extend_spare(block)?;
        self.refine_words(l, block, out, stride)
    }

    /// The refinement passes, if there are any.
    ///
    /// Besides the words, they need the significant samples outside of the block, which the
    /// cleanup pass has left in `right` and `spare`. Those are not changed here.
    #[inline(always)]
    fn refine_words<L: Lanes>(
        &mut self,
        l: L,
        block: &Block<'_>,
        out: &mut [u32],
        stride: usize,
    ) -> Result<(), Error> {
        if passes(block) < 2 {
            return Ok(());
        }
        let Work {
            vlc,
            mag_sgn,
            right,
            spare,
            ..
        } = workspace(self)?;
        let mag_sgn = Small::of(mag_sgn).ok_or(Error::OutOfMemory)?;
        let outside = Outside {
            right: (block.width % 2 == 1).then_some(&*right),
            bottom: (block.height % 2 == 1).then_some(&*spare),
        };
        l.call(
            #[inline(always)]
            || {
                refine::decode(
                    l,
                    (block.width, block.height),
                    block.refinement,
                    block.passes == 3,
                    block.vertically_causal,
                    plane(block),
                    vlc,
                    mag_sgn,
                    outside,
                    out,
                    stride,
                );
            },
        );
        Ok(())
    }

    /// Allocates what every block of this size needs, and room for so many bytes of `MagSgn` bits.
    /// Nothing changes if that has been done before.
    #[inline(always)]
    fn extend<L: Lanes>(&mut self, block: &Block<'_>, mag_sgn: usize) -> Result<(), Error> {
        extend(&mut self.vlc, size_of::<BackwardBuffer>(), 0)?;
        extend(&mut self.mag_sgn, buffer_length(mag_sgn), 0)?;
        extend(&mut self.adjacent, size_of::<Adjacent>() / 4, 0)?;
        if block.width % 2 == 1 {
            extend(&mut self.right, RIGHT, 0)?;
        }
        if !L::VECTORS {
            extend(&mut self.row, ROW_Y + line_length(block.width), 0)?;
        }
        Ok(())
    }

    #[inline(always)]
    fn extend_spare(&mut self, block: &Block<'_>) -> Result<(), Error> {
        if block.height % 2 == 1 {
            extend(&mut self.spare, line_length(block.width), 0)?;
        }
        Ok(())
    }

    /// The cleanup pass. With `fill` the result is always `Ok(true)` or an error, see
    /// `cleanup::decode`.
    #[inline(always)]
    fn cleanup_words<L: Lanes>(
        &mut self,
        l: L,
        block: &Block<'_>,
        fill: bool,
        out: &mut [u32],
        stride: usize,
    ) -> Result<bool, Error> {
        let area = area(block, fill);
        let plane = plane(block);
        let (all, some) = mag_sgn_bytes(block, fill);
        self.extend::<L>(block, some)?;
        self.extend_spare(block)?;
        let work = workspace(self)?;
        // Each version is a function of its own. In a single large one the compiler does not
        // find good places for all variables.
        macro_rules! run {
            ($o:expr, $loads:ident, $bits:ty) => {
                l.call(
                    #[inline(always)]
                    || {
                        let (o, segment) = ($o, block.cleanup);
                        let Work {
                            vlc,
                            mag_sgn,
                            adjacent,
                            right,
                            row,
                            spare,
                            ..
                        } = work;
                        let mag_sgn = <$bits>::of(mag_sgn).ok_or(Error::OutOfMemory)?;
                        let work = Workspace {
                            vlc,
                            mag_sgn,
                            adjacent,
                            right,
                            row,
                        };
                        cleanup::decode::<L, _, $bits, { loads::$loads }>(
                            l, o, &area, segment, work, out, stride, spare,
                        )
                    },
                )
            };
        }
        // At least 3, except with four loads.
        let words = || Words {
            two: l.splat(2),
            shift: l.distance(plane.wrapping_sub(1)),
            plane,
        };
        if area.planes <= loads::ONE_LOAD && all <= SMALL {
            run!(words(), ONE, Small)
        } else if area.planes <= loads::TWO_LOADS && some <= SMALL {
            run!(words(), TWO, Small)
        } else if area.planes <= loads::TWO_LOADS && some <= LARGE {
            run!(words(), TWO, Large)
        } else {
            let (half, shift) = (l.splat((1 << plane) >> 1), l.distance(plane));
            run!(LowWords { half, shift, plane }, FOUR, [u8])
        }
    }

    #[inline(always)]
    fn decode_f32_on<L: Lanes>(
        &mut self,
        l: L,
        block: &Block<'_>,
        step: f32,
        midpoint: bool,
        out: &mut [f32],
        stride: usize,
    ) -> Result<(), Error> {
        check(block, out.len(), stride)?;
        if block.passes == 0 {
            fill(block, 0.0 * step, out, stride);
            return Ok(());
        }
        if passes(block) == 1 {
            if let Some((more, factor)) = scale(block, step, midpoint) {
                // Anything unusual is left to the second way.
                match self.cleanup_f32(l, block, more, factor, out, stride) {
                    Ok(true) => return Ok(()),
                    Ok(false) | Err(Error::Exponent) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        // First to words, then to numbers.
        extend(
            &mut self.words,
            (block.width * block.height).next_power_of_two(),
            0,
        )?;
        let mut words = core::mem::take(&mut self.words);
        let result = if L::VECTORS {
            self.words(l, block, &mut words, block.width)
        } else {
            self.words_plain(block, &mut words, block.width)
        };
        if result.is_ok() {
            let lines = words.chunks(block.width).zip(out.chunks_mut(stride));
            for (from, to) in lines.take(block.height) {
                to_f32(
                    block.bitplanes,
                    from,
                    step,
                    midpoint,
                    &mut to[..block.width],
                );
            }
        }
        self.words = words;
        result
    }

    /// The cleanup pass for `more` and `factor` from `scale`. If the result is not `Ok(true)`,
    /// there may still be nothing wrong with the block.
    #[inline(always)]
    fn cleanup_f32<L: Lanes>(
        &mut self,
        l: L,
        block: &Block<'_>,
        more: u32,
        factor: f32,
        out: &mut [f32],
        stride: usize,
    ) -> Result<bool, Error> {
        let area = area(block, false);
        let (all, some) = mag_sgn_bytes(block, false);
        if some > LARGE {
            return Ok(false);
        }
        self.extend::<L>(block, some)?;
        if block.height % 2 == 1 {
            extend(&mut self.spare_f32, line_length(block.width), 0.0)?;
        }
        let work = workspace(self)?;
        macro_rules! run {
            ($loads:ident, $bits:ty) => {
                l.call(
                    #[inline(always)]
                    || {
                        let each = (more, factor);
                        let o = Floats {
                            more: l.splat(more),
                            factor: l.factor(factor),
                            each,
                        };
                        let Work {
                            vlc,
                            mag_sgn,
                            adjacent,
                            right,
                            row,
                            spare_f32,
                            ..
                        } = work;
                        let mag_sgn = <$bits>::of(mag_sgn).ok_or(Error::OutOfMemory)?;
                        let work = Workspace {
                            vlc,
                            mag_sgn,
                            adjacent,
                            right,
                            row,
                        };
                        let segment = block.cleanup;
                        cleanup::decode::<L, _, $bits, { loads::$loads }>(
                            l, o, &area, segment, work, out, stride, spare_f32,
                        )
                    },
                )
            };
        }
        if area.planes <= loads::ONE_LOAD && all <= SMALL {
            run!(ONE, Small)
        } else if some <= SMALL {
            run!(TWO, Small)
        } else {
            run!(TWO, Large)
        }
    }
}

/// The most entries that each part of the memory of a decoder can have for blocks up to a size.
struct Lengths {
    vlc: usize,
    mag_sgn: usize,
    adjacent: usize,
    right: usize,
    /// Of `spare` and `spare_f32`, and of `row` after `ROW_Y`.
    line: usize,
    words: usize,
}

impl Lengths {
    fn new(width: usize, height: usize, passes: u8) -> Result<Self, Error> {
        check_size(width, height)?;
        if passes > 3 {
            return Err(Error::Passes);
        }
        // Refinement passes use the same buffers as the cleanup pass, and also a damaged block
        // with one pass can need `words`. So the number of passes makes no difference.
        Ok(Self {
            vlc: size_of::<BackwardBuffer>(),
            mag_sgn: buffer_length(field_bytes(quads(width, height), 31)),
            adjacent: size_of::<Adjacent>() / 4,
            right: RIGHT,
            line: line_length(width),
            words: (width * height).next_power_of_two(),
        })
    }
}

/// How many bytes of `MagSgn` bits a block can use, and how many there have to be room for. That
/// can be less, because the segment has no more. With `fill` it is not, because bits after the
/// end count as well.
fn mag_sgn_bytes(block: &Block<'_>, fill: bool) -> (usize, usize) {
    let all = field_bytes(
        quads(block.width, block.height),
        u32::from(block.missing) + 1,
    );
    // `Forward::fill` adds some bytes.
    (
        all,
        if fill {
            all
        } else {
            all.min(block.cleanup.len() + 32)
        },
    )
}

/// The memory of a decoder. All parts can be used that have been allocated.
struct Work<'a> {
    vlc: &'a mut BackwardBuffer,
    mag_sgn: &'a mut [u8],
    adjacent: &'a mut Adjacent,
    right: &'a mut [u8],
    row: &'a mut [u64],
    spare: &'a mut [u32],
    spare_f32: &'a mut [f32],
}

#[inline(always)]
fn workspace(decoder: &mut Decoder) -> Result<Work<'_>, Error> {
    let Decoder {
        vlc,
        mag_sgn,
        adjacent,
        right,
        row,
        spare,
        spare_f32,
        ..
    } = decoder;
    match (vlc.first_chunk_mut(), adjacent.first_chunk_mut()) {
        (Some(vlc), Some(adjacent)) => Ok(Work {
            vlc,
            mag_sgn,
            adjacent,
            right,
            row,
            spare,
            spare_f32,
        }),
        _ => Err(Error::OutOfMemory),
    }
}

fn area(block: &Block<'_>, fill: bool) -> Area {
    let planes = u32::from(block.missing) + 1;
    Area {
        width: block.width,
        height: block.height,
        planes,
        fill,
    }
}

/// With this many missing bit-planes, refinement passes are left out.
pub(crate) const NOT_REFINED: u8 = 29;

/// The bit-plane of the cleanup pass, if the first one of the block is number 30.
fn plane(block: &Block<'_>) -> u32 {
    30 - u32::from(block.missing)
}

/// The number of passes to decode, `Z_blk` of B.3, with at least one.
fn passes(block: &Block<'_>) -> u8 {
    if block.refinement.is_empty() || block.missing >= NOT_REFINED {
        1
    } else {
        block.passes
    }
}

/// Checks everything that is known without looking into the segments.
fn check(block: &Block<'_>, out: usize, stride: usize) -> Result<(), Error> {
    check_size(block.width, block.height)?;
    check_buffer(block.width, block.height, out, stride)?;
    if !(1..=31).contains(&block.bitplanes) || block.missing > 30 {
        return Err(Error::Bitplanes);
    }
    if block.passes > 3 {
        return Err(Error::Passes);
    }
    Ok(())
}

pub(crate) fn check_size(width: usize, height: usize) -> Result<(), Error> {
    if !(1..=1024).contains(&width) || !(1..=1024).contains(&height) || width * height > 4096 {
        return Err(Error::Size);
    }
    Ok(())
}

pub(crate) fn check_buffer(
    width: usize,
    height: usize,
    length: usize,
    stride: usize,
) -> Result<(), Error> {
    if stride < width || length < width || (length - width) / stride < height - 1 {
        return Err(Error::Buffer);
    }
    Ok(())
}

fn fill<T: Copy>(block: &Block<'_>, value: T, out: &mut [T], stride: usize) {
    for line in out.chunks_mut(stride).take(block.height) {
        line[..block.width].fill(value);
    }
}

/// A way to have the result of `to_f32` for a block with one pass in one step: with `more` and
/// `factor`, a sample is `(2 * magnitude - 1 + more) * factor`, where the magnitude is a whole
/// number, 1 in the bit-plane of the cleanup pass. `None` if there is no such way.
fn scale(block: &Block<'_>, step: f32, midpoint: bool) -> Option<(u32, f32)> {
    // Samples count in units of this bit-plane.
    let lowest = 31 - i32::from(block.bitplanes);
    let plane = plane(block).cast_signed();
    if area(block, false).planes > loads::TWO_LOADS || !(step > 0.0 && step.is_finite()) {
        return None;
    }
    // Without `midpoint` the half counts only if it is not below the unit.
    let more = match (midpoint, plane - lowest) {
        (true, _) | (false, 1..) => 2,
        (false, 0) => 1,
        (false, _) => return None,
    };
    // 2^(plane - 1 - lowest), which is from 2^-28 to 2^29.
    let unit = f32::from_bits((127 + plane - 1 - lowest).cast_unsigned() << 23);
    let factor = step * unit;
    // The product has to be exact, or it would not be the same as the one in `to_f32`.
    let exact = factor.is_normal() && (factor / unit).to_bits() == step.to_bits();
    exact.then_some((more, factor))
}

/// Turns words into numbers, as `Decoder::decode_f32` says.
#[expect(clippy::cast_precision_loss, reason = "large magnitudes are rounded")]
#[inline(always)]
fn to_f32(bitplanes: u8, from: &[u32], step: f32, midpoint: bool, to: &mut [f32]) {
    const SIGN: u32 = 1 << 31;
    let shift = 31 - u32::from(bitplanes);
    if midpoint {
        // 2^-shift
        let unit = f32::from_bits((127 - shift) << 23);
        for (&word, to) in from.iter().zip(to) {
            let value = (word & !SIGN).cast_signed() as f32 * unit;
            *to = f32::from_bits(value.to_bits() | word & SIGN) * step;
        }
    } else {
        for (&word, to) in from.iter().zip(to) {
            let magnitude = (word & !SIGN) >> shift;
            let sign = if magnitude != 0 { word & SIGN } else { 0 };
            *to = f32::from_bits((magnitude.cast_signed() as f32).to_bits() | sign) * step;
        }
    }
}
