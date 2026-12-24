// SPDX-License-Identifier: MIT OR Apache-2.0

//! The encoder (Annex F).

use alloc::vec::Vec;
use core::hint::black_box;

use crate::j2c::ht::cleanup::{loads, Adjacent};
use crate::j2c::ht::decode::{check_buffer, check_size, NOT_REFINED};
use crate::j2c::ht::lanes::Lanes;
use crate::j2c::ht::memory::{
    buffer_length, extend, field_bytes, quads, Bits, Large, Small, LARGE, MARGIN, SMALL,
};
use crate::j2c::ht::pack::{stuff_backward, stuff_forward, MelWriter, Writer, MEL_BYTES};
use crate::j2c::ht::refine::{self, Planes};
use crate::j2c::ht::tables::{
    residual_code, Pattern, ENCODE_CODE_SHIFT, ENCODE_FIRST_ROW, ENCODE_LEFT, ENCODE_OTHER_ROWS,
    ENCODE_PATTERN_SHIFT, ENCODE_RESIDUALS, LENGTH, PATTERNS, PATTERN_COUNT,
};
use crate::j2c::ht::Error;

/// What to encode, and how.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Parameters {
    /// 1 to 1024.
    pub(crate) width: usize,
    /// 1 to 1024. The block has at most 4096 samples.
    pub(crate) height: usize,
    /// Magnitude bit-planes of the sub-band, Mb of T.800 Formula (E-2): 1 to 31. All
    /// magnitudes must be less than `2^bitplanes`.
    pub(crate) bitplanes: u8,
    /// The bit-plane that the cleanup pass codes: 0 is the lowest one. Bits of planes below it
    /// are dropped, except that the next one can be coded by the refinement passes.
    pub(crate) plane: u8,
    /// 1 for the cleanup pass, 2 to add `SigProp`, 3 to add `MagRef`. More than 1 needs a `plane`
    /// of at least 1.
    pub(crate) passes: u8,
    /// Bit 3 of the code-block style (Table A.3). Only `SigProp` depends on it.
    pub(crate) vertically_causal: bool,
}

/// An encoded block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Encoded<'a> {
    /// The bit-planes above the one that the cleanup pass codes, `S_blk` of B.3. For a block with
    /// this set of passes only, it is the number of zero bit-planes in the packet header.
    pub(crate) missing: u8,
    /// Coding passes. These are the ones asked for, but only one if the refinement segment
    /// would be empty or if `missing` is 29 or more, because the decoder leaves out refinement
    /// passes then.
    pub(crate) passes: u8,
    /// The HT cleanup segment.
    pub(crate) cleanup: &'a [u8],
    /// The HT refinement segment.
    pub(crate) refinement: &'a [u8],
    /// How many bytes of the refinement segment are from `SigProp`. Alone they are a segment for
    /// two passes. The others are from `MagRef`.
    pub(crate) sig_prop: usize,
    /// Whether all samples are 0 in the bit-planes that were coded. Then the block can be left
    /// out of the codestream.
    pub(crate) is_zero: bool,
}

mod sealed {
    pub(crate) trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for u32 {}
}

/// Samples the encoder takes: `i32`, or `u32` with the sign in the top bit and the magnitude
/// below it, as the decoder writes them.
pub(crate) trait Sample: Copy + sealed::Sealed + 'static {
    #[doc(hidden)]
    const ZEROS: &'static [Self; 1024];
    #[doc(hidden)]
    fn bits(self) -> u32;
    /// Magnitudes, for lanes that are `bits` of samples.
    #[doc(hidden)]
    fn magnitudes<L: Lanes>(l: L, bits: L::V) -> L::V;
    #[doc(hidden)]
    fn magnitude(self) -> u32;
}

impl Sample for i32 {
    const ZEROS: &'static [Self; 1024] = &[0; 1024];
    #[inline(always)]
    fn bits(self) -> u32 {
        self.cast_unsigned()
    }
    #[inline(always)]
    fn magnitudes<L: Lanes>(l: L, bits: L::V) -> L::V {
        // Two's complement, for those that are negative.
        let sign = l.sub(l.splat(0), l.shr::<31>(bits));
        l.sub(l.xor(bits, sign), sign)
    }
    #[inline(always)]
    fn magnitude(self) -> u32 {
        self.unsigned_abs()
    }
}

impl Sample for u32 {
    const ZEROS: &'static [Self; 1024] = &[0; 1024];
    #[inline(always)]
    fn bits(self) -> u32 {
        self
    }
    #[inline(always)]
    fn magnitudes<L: Lanes>(l: L, bits: L::V) -> L::V {
        l.shr::<1>(l.shl::<1>(bits))
    }
    #[inline(always)]
    fn magnitude(self) -> u32 {
        self & 0x7FFF_FFFF
    }
}

/// Encodes blocks, and keeps its memory from one to the next.
///
/// Memory is allocated when a block needs it for the first time. For a block of 64 by 64 samples
/// with one pass that is 24 or 30 KiB, depending on the length of its segment, and up to 47 KiB if
/// it has more than 15 bit-planes and magnitudes of more than 13 bits.
#[derive(Default)]
pub(crate) struct Encoder {
    /// `MagSgn` bits without stuffing, and those of `SigProp`.
    first: Vec<u8>,
    /// VLC bits without stuffing, and those of `MagRef`.
    second: Vec<u8>,
    adjacent: Vec<u32>,
    mel: Vec<u8>,
    /// The VLC and `MagRef` byte-streams, in the order in which they are read.
    backward: Vec<u8>,
    cleanup: Vec<u8>,
    /// Only for refinement passes.
    refinement: Vec<u8>,
}

/// Room for VLC bits. A quad has 15 at most, which makes 2307 bytes for the 1230 quads that a block
/// can have.
type Vlc = [u8; (1 << 12) + MARGIN];

/// The most memory that each part of an encoder can have for blocks of up to so many quads.
struct Lengths {
    backward: usize,
    cleanup: usize,
    refinement: usize,
}

impl Lengths {
    /// `mag_sgn` is the number of bytes with `MagSgn` bits.
    ///
    /// Stuffing makes two bytes of 15 bits at worst. So VLC has no more than two bytes for each
    /// quad. `SigProp` has up to eight bits for each and `MagRef` four, which takes less.
    fn new(quads: usize, mag_sgn: usize) -> Self {
        // Blocks at the edge of an image should not make the memory grow in small steps.
        let quads = quads.next_power_of_two();
        Self {
            backward: 2 * quads + 64,
            cleanup: mag_sgn.div_ceil(15) * 16 + 2 * quads + MEL_BYTES + 64,
            refinement: quads.div_ceil(15) * 16 + quads + 64,
        }
    }
}

#[derive(Clone, Copy)]
struct State<V> {
    mag_sgn: Writer,
    vlc: Writer,
    /// MEL symbols that have not been encoded yet, the first one lowest.
    symbols: u64,
    count: u32,
    /// Bits under the mask `ENCODE_LEFT` tell the next quad what is to its left.
    left: u32,
    /// `y` for the last four columns, see `cleanup::Adjacent`.
    before: V,
    /// All magnitudes combined with OR, and all `y`.
    any: V,
    any_coded: V,
}

impl<V: Copy> State<V> {
    #[inline(always)]
    fn new(zero: V) -> Self {
        Self {
            mag_sgn: Writer::default(),
            vlc: Writer::default(),
            symbols: 0,
            count: 0,
            left: 0,
            before: zero,
            any: zero,
            any_coded: zero,
        }
    }
}

struct Buffers<'a, B: ?Sized> {
    table: &'a [u32; 1 << 11],
    patterns: &'a [Pattern; PATTERN_COUNT],
    residuals: &'a [u32; 1 << 10],
    mag_sgn: &'a mut B,
    vlc: &'a mut Vlc,
}

/// Four samples of a line.
struct Line<V> {
    /// Magnitudes, before the shift to the bit-plane that is coded.
    all: V,
    /// `2 * magnitude - 1` for significant samples, 0 for others.
    y: V,
    /// The `MagSgn` value `v_n` of 7.3.2 for significant samples, 0 for others.
    v: V,
    /// All ones for significant samples.
    significant: V,
}

// Not a closure: the compiler might not inline that, and then the state of the encoder would
// have to stay in memory.
#[inline(always)]
fn line<L: Lanes, T: Sample>(l: L, bits: L::V, plane: L::V) -> Line<L::V> {
    let all = T::magnitudes(l, bits);
    let magnitude = l.shr_by(all, plane);
    let significant = l.not_zero(magnitude);
    let y = l.add(l.add(magnitude, magnitude), significant);
    // y - 1 + sign
    let v = l.add(l.add(y, significant), l.and(l.shr::<31>(bits), significant));
    Line {
        all,
        y,
        v,
        significant,
    }
}

/// Codes a pair of quads and returns `y` of the bottom line.
#[inline(always)]
fn pair<L: Lanes, T: Sample, B: Bits + ?Sized, const FIRST: bool, const LOADS: u8>(
    l: L,
    s: &mut State<L::V>,
    b: &mut Buffers<'_, B>,
    (top, bottom): (L::V, L::V),
    plane: L::V,
    above: [u32; 3],
    second: bool,
) -> L::V {
    let top = line::<L, T>(l, top, plane);
    let bottom = line::<L, T>(l, bottom, plane);
    s.any = l.or(s.any, l.or(top.all, bottom.all));
    s.any_coded = l.or(s.any_coded, l.or(top.y, bottom.y));
    // Into the order of Figure 2.
    let (y1, y2) = l.zip(top.y, bottom.y);
    let (v1, v2) = l.zip(top.v, bottom.v);
    let (s1, s2) = l.zip(top.significant, bottom.significant);

    // The samples with the largest exponent of a quad (F.3): the exponent is the number of
    // bits of y.
    let (largest_1, largest_2) = (l.largest(y1), l.largest(y2));
    let flags = l.flags([s1, l.same_top(y1, largest_1), s2, l.same_top(y2, largest_2)]);

    let context = |near: u32, far: u32| {
        if FIRST {
            0
        } else {
            (near & 1) << 8 | (far & 1) << 10
        }
    };
    let quad_1 = Quad {
        v: l.to_halves(v1),
        largest: largest_1,
        flags: flags & 255,
        near: above[0] | above[1],
        context: context(above[0], above[1]) | s.left & ENCODE_LEFT,
    };
    let (e1, u1) = quad::<LOADS, _, B>(s, b, quad_1);
    let (e2, u2) = if second {
        let quad_2 = Quad {
            v: l.to_halves(v2),
            largest: largest_2,
            flags: flags >> 8,
            near: above[1] | above[2],
            context: context(above[1], above[2]) | e1 & ENCODE_LEFT,
        };
        quad::<LOADS, _, B>(s, b, quad_2)
    } else {
        (0, 0)
    };
    s.left = e2;

    // Figure 4: both codewords, then the residuals.
    let code = |e: u32| u64::from(e >> ENCODE_CODE_SHIFT & 0x7F);
    let mut residuals = b.residuals[(u1 | u2 << 5) as usize % b.residuals.len()];
    if FIRST && u1 != 0 && u2 != 0 {
        // Another MEL symbol tells which of two codes is used (7.3.6).
        let large = u1.min(u2) > 2;
        s.symbols |= u64::from(large) << s.count;
        s.count += 1;
        if large {
            residuals = b.residuals[((u1 - 2) | ((u2 - 2) << 5)) as usize % b.residuals.len()];
        } else if u1 > 2 {
            let (prefix, suffix) = residual_code(u1);
            let bits = prefix.0 | (u2 - 1) << 3 | suffix.0 << 4;
            residuals = (4 + suffix.1) | (bits << 6);
        }
    }
    let length_1 = e1 & LENGTH;
    let length_12 = length_1 + (e2 & LENGTH);
    let bits = code(e1) | code(e2) << length_1 | u64::from(residuals >> 6) << length_12;
    s.vlc.append(b.vlc, bits, length_12 + (residuals & LENGTH));
    bottom.y
}

#[derive(Clone, Copy)]
struct Quad {
    /// `v_n` for the four samples, 32 bits each.
    v: [u64; 2],
    /// The largest y.
    largest: u32,
    /// `rho_q`, and in the next four bits the samples with the largest exponent.
    flags: u32,
    /// The neighbours above, combined with OR.
    near: u32,
    /// `c_q`, at the place it has in an index.
    context: u32,
}

/// Codes the `MagSgn` fields of a quad and its MEL symbol. Returns the entry with the codeword,
/// and `u_q`.
#[inline(always)]
fn quad<const LOADS: u8, V, B: Bits + ?Sized>(
    s: &mut State<V>,
    b: &mut Buffers<'_, B>,
    q: Quad,
) -> (u32, u32) {
    // Formula (5): the position of the highest bit of the neighbours' y is their largest
    // exponent less 1.
    let rho = q.flags & 15;
    let several = rho & rho.wrapping_sub(1) != 0;
    let predictor = if several { (q.near | 2).ilog2() } else { 1 };
    let bound = (32 - q.largest.leading_zeros()).max(predictor);
    let residual = bound - predictor;
    // Formula (F.5): the EMB pattern is 0 if the residual is.
    let index = q.context | if residual != 0 { q.flags } else { rho };
    let entry = b.table[index as usize % b.table.len()];

    let is_free = q.context == 0;
    s.symbols |= u64::from(is_free && rho != 0) << s.count;
    s.count += u32::from(is_free);

    let pattern = &b.patterns[(entry >> ENCODE_PATTERN_SHIFT) as usize % PATTERN_COUNT];
    let below = bound - 1;
    let sums = u64::from(below)
        .wrapping_mul(pattern.per_bit)
        .wrapping_add(pattern.rest);
    // The top bits that the decoder knows from the pattern are not sent.
    let left = q.v[0].wrapping_sub(pattern.one[0] << below);
    let right = q.v[1].wrapping_sub(pattern.one[1] << below);
    let (m01, m0) = (sums as u32 & 0xFFFF, (sums >> 16) as u32 & 63);
    let (m2, all) = ((sums >> 32) as u32 & 63, (sums >> 48) as u32);
    let (a0, a1) = (left & 0xFFFF_FFFF, left >> 32);
    let (c0, c1) = (right & 0xFFFF_FFFF, right >> 32);
    match LOADS {
        loads::ONE => {
            let bits = (a0 | a1 << m0) | (c0 | c1 << m2) << (m01 & 63);
            s.mag_sgn.append(b.mag_sgn, bits, all);
        }
        loads::TWO => {
            s.mag_sgn.append(b.mag_sgn, a0 | a1 << m0, m01);
            s.mag_sgn.append(b.mag_sgn, c0 | c1 << m2, all - m01);
        }
        _ => {
            s.mag_sgn.append(b.mag_sgn, a0, m0);
            s.mag_sgn.append(b.mag_sgn, a1, m01 - m0);
            s.mag_sgn.append(b.mag_sgn, c0, m2);
            s.mag_sgn.append(b.mag_sgn, c1, all - m01 - m2);
        }
    }
    (entry, residual)
}

/// The samples of a line after the last whole group of four.
#[inline(always)]
fn some_lanes<L: Lanes, T: Sample>(l: L, line: &[T]) -> L::V {
    let mut four = [0; 4];
    for (four, sample) in four.iter_mut().zip(line) {
        *four = sample.bits();
    }
    l.array(four)
}

/// `pair` for the end of a row that has no whole pair there, as a function of its own.
#[inline(always)]
fn last_pair<L: Lanes, T: Sample, B: Bits + ?Sized, const LOADS: u8>(
    l: L,
    s: &mut State<L::V>,
    b: &mut Buffers<'_, B>,
    lanes: (L::V, L::V),
    shift: L::V,
    above: [u32; 3],
    (first_row, second): (bool, bool),
) -> L::V {
    // Copies, so that the originals can stay in registers in the loop.
    let mut state = *s;
    let mut b = Buffers {
        mag_sgn: &mut *b.mag_sgn,
        vlc: &mut *b.vlc,
        ..*b
    };
    let y = l.call(
        #[inline(always)]
        || {
            let (s, b) = (&mut state, &mut b);
            if first_row {
                pair::<L, T, B, true, LOADS>(l, s, b, lanes, shift, above, second)
            } else {
                pair::<L, T, B, false, LOADS>(l, s, b, lanes, shift, above, second)
            }
        },
    );
    *s = state;
    y
}

/// Makes a cleanup segment of the three bit-streams (F.4). `bits` are the numbers of bits for
/// `MagSgn` and VLC. Returns the length.
#[inline(always)]
fn join<L: Lanes, B: Bits + ?Sized>(
    l: L,
    b: &Buffers<'_, B>,
    bits: (usize, usize),
    (mel_bytes, mut mel): (&mut [u8; MEL_BYTES], MelWriter),
    backward: &mut [u8],
    out: &mut [u8],
) -> usize {
    let mel_rest = mel.finish(mel_bytes);
    let mut mel_length = mel.length;
    let (mut length, rest) = stuff_forward(l, b.mag_sgn.as_ref(), bits.0, out);
    // termMSPacker: ones to the end, but no 0xFF at the end.
    if rest.count > 0 {
        let byte = rest.bits | (0xFFu32 << rest.count & ((1 << rest.most) - 1)) as u8;
        if byte != 0xFF {
            out[length] = byte;
            length += 1;
        }
    } else if rest.most == 7 {
        length -= 1;
    }

    backward[0] = 0xFF;
    let (vlc_length, rest) = stuff_backward(b.vlc, bits.1, &mut backward[1..]);
    let mut vlc_length = vlc_length + 1;
    // termMELandVLCPackers: both ends share a byte if they do not contradict each other. Not
    // the byte with the low bits of Scup, which the GPU encoders leave to VLC as well.
    let mel_mask = (0xFFu32 << (mel_rest.most - mel_rest.count)) as u8;
    let vlc_mask = ((1u32 << rest.count) - 1) as u8;
    if mel_mask | vlc_mask != 0 {
        let both = mel_rest.bits | rest.bits;
        let fits = (both ^ mel_rest.bits) & mel_mask | (both ^ rest.bits) & vlc_mask == 0;
        if fits && both != 0xFF && vlc_length > 1 {
            mel_bytes[mel_length] = both;
        } else {
            mel_bytes[mel_length] = mel_rest.bits;
            backward[vlc_length] = rest.bits;
            vlc_length += 1;
        }
        mel_length += 1;
    }
    let suffix = mel_length + vlc_length;
    out[length..length + mel_length].copy_from_slice(&mel_bytes[..mel_length]);
    length += mel_length;
    for (to, &byte) in out[length..length + vlc_length]
        .iter_mut()
        .rev()
        .zip(&backward[..])
    {
        *to = byte;
    }
    length += vlc_length;
    // Scup, in the last twelve bits.
    out[length - 1] = (suffix >> 4) as u8;
    out[length - 2] = out[length - 2] & 0xF0 | (suffix & 15) as u8;
    length
}

/// Whether all magnitudes fit into `loads::ONE_LOAD` bit-planes from `plane` on. Large ones are
/// usually found in the first lines.
#[inline(always)]
fn are_small<T: Sample>(parameters: &Parameters, samples: &[T], stride: usize) -> bool {
    let Parameters {
        width,
        height,
        plane,
        ..
    } = *parameters;
    samples.chunks(stride).take(height).all(|line| {
        let any = line[..width]
            .iter()
            .fold(0, |any, sample| any | sample.magnitude());
        any >> plane >> loads::ONE_LOAD == 0
    })
}

/// Checks everything but the samples.
pub(crate) fn check(parameters: &Parameters, samples: usize, stride: usize) -> Result<(), Error> {
    let Parameters {
        width,
        height,
        bitplanes,
        plane,
        passes,
        ..
    } = *parameters;
    check_size(width, height)?;
    check_buffer(width, height, samples, stride)?;
    if !(1..=31).contains(&bitplanes) || plane >= bitplanes || (passes > 1 && plane == 0) {
        return Err(Error::Bitplanes);
    }
    if !(1..=3).contains(&passes) {
        return Err(Error::Passes);
    }
    Ok(())
}

impl Encoder {
    /// Allocates nothing.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            first: Vec::new(),
            second: Vec::new(),
            adjacent: Vec::new(),
            mel: Vec::new(),
            backward: Vec::new(),
            cleanup: Vec::new(),
            refinement: Vec::new(),
        }
    }

    /// What `Encoder::allocated_bytes` gives after `Encoder::prepare` with these arguments on a
    /// new encoder. It is an upper bound for an encoder that has only encoded blocks within these
    /// limits. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`Error::Size`] if no block can have this size, and [`Error::Passes`] for more than three
    /// passes.
    pub(crate) fn needed_bytes(width: usize, height: usize, passes: u8) -> Result<usize, Error> {
        let (first, lengths) = Self::lengths(width, height, passes)?;
        let Lengths {
            backward,
            cleanup,
            refinement,
        } = lengths;
        let fixed = size_of::<Vlc>() + size_of::<Adjacent>() + MEL_BYTES;
        Ok(first + fixed + backward + cleanup + refinement)
    }

    /// Allocates all that blocks up to this size and number of passes can need.
    ///
    /// # Errors
    ///
    /// Those of [`Self::needed_bytes`], and [`Error::OutOfMemory`].
    pub(crate) fn prepare(&mut self, width: usize, height: usize, passes: u8) -> Result<(), Error> {
        let (first, lengths) = Self::lengths(width, height, passes)?;
        self.extend(first, &lengths)?;
        extend(&mut self.cleanup, lengths.cleanup, 0)?;
        extend(&mut self.refinement, lengths.refinement, 0)
    }

    /// The most that each part of the memory can have for blocks up to a size: `first`, and the
    /// parts that depend on the number of quads.
    fn lengths(width: usize, height: usize, passes: u8) -> Result<(usize, Lengths), Error> {
        check_size(width, height)?;
        if passes > 3 {
            return Err(Error::Passes);
        }
        let quads = quads(width, height);
        let mut lengths = Lengths::new(quads, field_bytes(quads.next_power_of_two(), 31));
        if passes < 2 {
            lengths.refinement = 0;
        }
        Ok((buffer_length(field_bytes(quads, 31)), lengths))
    }

    /// Allocates what every block needs before its cleanup segment can be put together. Nothing
    /// changes if that has been done before.
    #[inline(always)]
    fn extend(&mut self, first: usize, lengths: &Lengths) -> Result<(), Error> {
        extend(&mut self.first, first, 0)?;
        extend(&mut self.second, size_of::<Vlc>(), 0)?;
        extend(&mut self.adjacent, size_of::<Adjacent>() / 4, 0)?;
        extend(&mut self.mel, MEL_BYTES, 0)?;
        extend(&mut self.backward, lengths.backward, 0)
    }

    /// Encodes a block. Line `y` of it is `samples[y * stride..][..width]`.
    ///
    /// # Errors
    ///
    /// [`Error::Size`], [`Error::Buffer`], [`Error::Bitplanes`] and [`Error::Passes`] if the
    /// arguments do not go together, [`Error::Exponent`] if a magnitude does not fit into the
    /// bit-planes, and [`Error::OutOfMemory`].
    #[cfg(any(test, not(feature = "simd")))]
    pub(crate) fn encode<T: Sample>(
        &mut self,
        parameters: &Parameters,
        samples: &[T],
        stride: usize,
    ) -> Result<Encoded<'_>, Error> {
        crate::j2c::ht::with_lanes!(
            l => self.encode_on(l, parameters, samples, stride),
            self.encode_on(crate::j2c::ht::lanes::Plain, parameters, samples, stride)
        )
    }

    /// `Encoder::encode` with the instructions `simd` stands for. For use in a function that
    /// `fearless_simd` dispatches to, into which it is inlined.
    ///
    /// # Errors
    ///
    /// The same as for `Encoder::encode`.
    #[cfg(feature = "simd")]
    #[inline(always)]
    pub(crate) fn encode_with<S: fearless_simd::Simd, T: Sample>(
        &mut self,
        simd: S,
        parameters: &Parameters,
        samples: &[T],
        stride: usize,
    ) -> Result<Encoded<'_>, Error> {
        self.encode_on(
            crate::j2c::ht::lanes::Vector(simd),
            parameters,
            samples,
            stride,
        )
    }

    #[inline(always)]
    fn encode_on<L: Lanes, T: Sample>(
        &mut self,
        l: L,
        parameters: &Parameters,
        samples: &[T],
        stride: usize,
    ) -> Result<Encoded<'_>, Error> {
        check(parameters, samples.len(), stride)?;
        let Parameters {
            width,
            height,
            bitplanes,
            plane,
            passes,
            ..
        } = *parameters;
        let mut planes = u32::from(bitplanes - plane);
        if planes > loads::ONE_LOAD && are_small(parameters, samples, stride) {
            // Less memory, and a faster version.
            planes = loads::ONE_LOAD;
        }
        let quads = quads(width, height);
        let bytes = field_bytes(quads, planes);
        let first = buffer_length(bytes);
        let lengths = Lengths::new(quads, (first - MARGIN).min(16 * quads.next_power_of_two()));
        self.extend(first, &lengths)?;

        // Each version is a function of its own, see `Decoder::cleanup_words`.
        macro_rules! run {
            ($loads:ident, $bits:ty) => {
                l.call(
                    #[inline(always)]
                    || {
                        let most = lengths.cleanup;
                        self.cleanup::<L, T, $bits, { loads::$loads }>(
                            l, parameters, samples, stride, most,
                        )
                    },
                )?
            };
        }
        let (length, is_zero) = if planes <= loads::ONE_LOAD && bytes <= SMALL {
            run!(ONE, Small)
        } else if planes <= loads::TWO_LOADS && bytes <= SMALL {
            run!(TWO, Small)
        } else if planes <= loads::TWO_LOADS && bytes <= LARGE {
            run!(TWO, Large)
        } else {
            run!(FOUR, [u8])
        };
        let missing = bitplanes - plane - 1;
        let (mut sig_prop, mut refinement) = (0, 0);
        if passes > 1 && missing < NOT_REFINED {
            extend(&mut self.refinement, lengths.refinement, 0)?;
            (sig_prop, refinement) = l.call(
                #[inline(always)]
                || self.refine(l, parameters, samples, stride),
            );
        }
        Ok(Encoded {
            missing,
            passes: if refinement == 0 { 1 } else { passes },
            cleanup: &self.cleanup[..length],
            refinement: &self.refinement[..refinement],
            sig_prop,
            is_zero: is_zero && refinement == 0,
        })
    }

    /// Fills `self.cleanup` and returns its length, and whether there was nothing to code. `most` is
    /// the length that a segment of such a block can have.
    #[expect(
        clippy::too_many_lines,
        reason = "the rows of a block share its three bit-streams"
    )]
    #[inline(always)]
    fn cleanup<L: Lanes, T: Sample, B: Bits + ?Sized, const LOADS: u8>(
        &mut self,
        l: L,
        parameters: &Parameters,
        samples: &[T],
        stride: usize,
        most: usize,
    ) -> Result<(usize, bool), Error> {
        let Parameters {
            width,
            height,
            bitplanes,
            plane,
            ..
        } = *parameters;
        let (Some(first), Some(second), Some(adjacent), Some(mel_bytes)) = (
            B::of(&mut self.first),
            self.second.first_chunk_mut(),
            self.adjacent
                .first_chunk_mut::<{ size_of::<Adjacent>() / 4 }>(),
            self.mel.first_chunk_mut::<MEL_BYTES>(),
        ) else {
            return Err(Error::OutOfMemory);
        };
        let mut b = Buffers {
            table: &ENCODE_OTHER_ROWS,
            patterns: black_box(&PATTERNS),
            residuals: black_box(&ENCODE_RESIDUALS),
            mag_sgn: first,
            vlc: second,
        };
        let zero = l.splat(0);
        let mut s = State::new(zero);
        // initVLCPacker. The suffix length replaces these bits later, and the byte before them.
        s.vlc.append(b.vlc, 15, 4);
        let mut mel = MelWriter::new();
        let shift = l.splat(u32::from(plane));
        let columns = width.div_ceil(4) * 4;
        let whole = width / 4 * 4;
        adjacent[..=columns].fill(0);

        let mut lines = samples.chunks(stride);
        for row in 0..height.div_ceil(2) {
            let top = lines.next().unwrap_or(&[]);
            let bottom = if 2 * row + 1 < height {
                lines.next().unwrap_or(&[])
            } else {
                T::ZEROS
            };
            let (top, bottom) = (&top[..width], &bottom[..width]);
            s.left = 0;
            s.before = zero;
            b.table = if row == 0 {
                &ENCODE_FIRST_ROW
            } else {
                black_box(&ENCODE_OTHER_ROWS)
            };

            macro_rules! run {
                ($first:literal) => {{
                    let mut near = adjacent[0];
                    let mut column = 0;
                    for (top, bottom) in
                        top.as_chunks::<4>().0.iter().zip(bottom.as_chunks::<4>().0)
                    {
                        let here = column % 1024;
                        let far = adjacent[here + 4];
                        let above = [near, adjacent[here + 2], far];
                        near = far;
                        let lanes = (l.array(top.map(T::bits)), l.array(bottom.map(T::bits)));
                        let y = pair::<L, T, B, $first, LOADS>(
                            l, &mut s, &mut b, lanes, shift, above, true,
                        );
                        if let Some(to) = adjacent[here..].first_chunk_mut() {
                            l.store(l.or(y, l.after(s.before, y)), to);
                        }
                        s.before = y;
                        column += 4;
                        // A pair has up to three symbols.
                        if s.count > 64 - 3 {
                            mel.encode(mel_bytes, s.symbols, s.count);
                            (s.symbols, s.count) = (0, 0);
                        }
                    }
                }};
            }
            if row == 0 {
                run!(true);
            } else {
                run!(false);
            }
            if whole < width {
                let count = width - whole;
                let end = (
                    some_lanes(l, &top[whole..]),
                    some_lanes(l, &bottom[whole..]),
                );
                let above = [adjacent[whole], adjacent[whole + 2], adjacent[whole + 4]];
                let y = last_pair::<L, T, B, LOADS>(
                    l,
                    &mut s,
                    &mut b,
                    end,
                    shift,
                    above,
                    (row == 0, count > 2),
                );
                if let Some(to) = adjacent[whole..].first_chunk_mut() {
                    l.store(l.or(y, l.after(s.before, y)), to);
                }
                s.before = y;
            }
            // Nothing is to the right of the last column.
            adjacent[columns] = l.to_array(s.before)[3];
            if s.count > 64 - 3 {
                mel.encode(mel_bytes, s.symbols, s.count);
                (s.symbols, s.count) = (0, 0);
            }
        }
        let any = |v: L::V| l.to_array(v).iter().fold(0, |any, &lane| any | lane);
        if u64::from(any(s.any)) >> bitplanes != 0 {
            return Err(Error::Exponent);
        }

        mel.encode(mel_bytes, s.symbols, s.count);
        let bits = (s.mag_sgn.finish(b.mag_sgn), s.vlc.finish(b.vlc));
        // Now it is known how long the segment is, but for what stuffing adds. Half of the longest
        // one is enough for most blocks. Growing twice at most is better than growing often.
        let needed = Lengths::new(quads(width, height), bits.0.div_ceil(8)).cleanup;
        extend(
            &mut self.cleanup,
            if needed <= most / 2 { most / 2 } else { most },
            0,
        )?;
        let length = join(
            l,
            &b,
            bits,
            (mel_bytes, mel),
            &mut self.backward,
            &mut self.cleanup,
        );
        Ok((length, any(s.any_coded) == 0))
    }

    /// Fills `self.refinement` and returns the length of the `SigProp` part and of all.
    #[inline(always)]
    fn refine<L: Lanes, T: Sample>(
        &mut self,
        l: L,
        parameters: &Parameters,
        samples: &[T],
        stride: usize,
    ) -> (usize, usize) {
        let (Some(first), Some(second)) = (Small::of(&mut self.first), Vlc::of(&mut self.second))
        else {
            return (0, 0);
        };
        let Parameters {
            width,
            height,
            plane,
            passes,
            vertically_causal,
            ..
        } = *parameters;
        let (sig_prop, mag_ref) = refine::encode(
            (width, height),
            passes == 3,
            vertically_causal,
            #[inline(always)]
            |top: usize, to: &mut Planes| {
                let lines = samples[top * stride..]
                    .chunks(stride)
                    .take(4.min(height - top));
                for (y, line) in lines.enumerate() {
                    let line = line[..width]
                        .iter()
                        .map(|s| (s.magnitude(), s.bits() >> 31 != 0));
                    to.add(y, u32::from(plane), line);
                }
            },
            first,
            second,
        );

        let out = &mut self.refinement[..];
        let sig_prop = sig_prop.finish(first);
        let (mut length, rest) = stuff_forward(l, first, sig_prop, out);
        // Each pass has at least one byte, like those of the GPU encoders.
        if rest.count > 0 || length == 0 {
            out[length] = rest.bits;
            length += 1;
        }
        // The segment must not end with 0xFF (7.1.1). This is the only case in which it is longer
        // than the bits need.
        if out[length - 1] == 0xFF {
            out[length] = 0;
            length += 1;
        }
        if passes == 2 {
            return (length, length);
        }

        // MagRef has bytes of its own, unlike in termSPandMRPackers.
        let mag_ref = mag_ref.finish(second);
        let (mut mag_ref_length, rest) = stuff_backward(second, mag_ref, &mut self.backward);
        if rest.count > 0 || mag_ref_length == 0 {
            self.backward[mag_ref_length] = rest.bits;
            mag_ref_length += 1;
        }
        let end = length + mag_ref_length;
        for (to, &byte) in out[length..end].iter_mut().rev().zip(&self.backward) {
            *to = byte;
        }
        (length, end)
    }
}
