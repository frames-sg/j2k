// SPDX-License-Identifier: MIT OR Apache-2.0

//! The HT `SigProp` and `MagRef` passes (7.4 and 7.5).
//!
//! The scan goes down the four lines of a stripe, one column after the other. Sets of
//! samples are therefore kept as four bits for each column of a stripe, bit 0 for the top
//! line. Everything that is known before a stripe starts is worked out for all of its
//! columns with simple loops over bytes. What is left is one table lookup for each column.
//!
//! What happens with samples outside of the block and with bits after the ends of the segment
//! is up to the decoder: the standard says nothing about it.

use crate::j2c::ht::lanes::Lanes;
use crate::j2c::ht::memory::{Bits, Small};
use crate::j2c::ht::pack::Writer;
use crate::j2c::ht::unstuff::{Backward, BackwardBuffer, Forward};

/// One entry for each column, with an empty one at both ends.
type Columns = [u8; 1024 + 2];
const EMPTY: Columns = [0; 1024 + 2];

/// One column of the magnitude step of `SigProp`. Index: four bits of the bit-stream, the
/// samples that are to be coded in any case, and all insignificant samples. The entry has
/// the samples that become significant, and in the upper half how many bits that took.
///
/// A sample that becomes significant adds the one below it to those to be coded.
static COLUMN: [u8; 1 << 12] = {
    let mut out = [0; 1 << 12];
    let mut i = 0;
    while i < out.len() {
        let (bits, coded, insignificant) = (i & 15, i >> 4 & 15, i >> 8);
        let (mut new, mut count) = (0, 0);
        let mut line = 0;
        while line < 4 {
            if insignificant >> line & 1 == 1 && (coded | new << 1) >> line & 1 == 1 {
                new |= (bits >> count & 1) << line;
                count += 1;
            }
            line += 1;
        }
        out[i] = (new | count << 4) as u8;
        i += 1;
    }
    out
};

/// Index: a set of samples and four bits of a bit-stream. The entry has the bits at the
/// places of the samples.
static SPREAD: [u8; 256] = {
    let mut out = [0; 256];
    let mut i = 0;
    while i < 256 {
        let (mut bits, set) = (i >> 4, i & 15);
        let mut line = 0;
        while line < 4 {
            if set >> line & 1 == 1 {
                out[i] |= ((bits & 1) << line) as u8;
                bits >>= 1;
            }
            line += 1;
        }
        i += 1;
    }
    out
};

/// The number of samples in a set.
static COUNT: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

/// At least 57 bits from `at` on.
#[inline(always)]
fn bits_at(buffer: &[u8], at: usize) -> u64 {
    let mut word = [0; 8];
    word.copy_from_slice(&buffer[at / 8..at / 8 + 8]);
    u64::from_le_bytes(word) >> (at % 8)
}
/// No pass takes more than two bits for each of 4096 samples, or more than one for each of 1230
/// quads with four samples.
const MOST_BYTES: usize = 2 * 4096 / 8 + 8;

/// The significant samples that fill up quads, but are outside of the block.
#[derive(Clone, Copy)]
pub(crate) struct Outside<'a> {
    /// For a block with odd width: `cleanup::Workspace::right`.
    pub(crate) right: Option<&'a [u8]>,
    /// For a block with odd height: samples of the line below, not 0 if they are significant.
    pub(crate) bottom: Option<&'a [u32]>,
}

/// Adds the passes in `segment` to words from a cleanup pass at bit-plane `plane`, which must be
/// at least 2.
///
/// Samples outside of the block count as neighbours in `SigProp`, but are not coded there. In
/// `MagRef` they have bits.
#[expect(
    clippy::too_many_lines,
    reason = "the stripes of a block share both bit-streams"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "a struct for them would only be used here"
)]
#[inline(always)]
pub(crate) fn decode<L: Lanes>(
    l: L,
    size: (usize, usize),
    segment: &[u8],
    mag_ref: bool,
    vertically_causal: bool,
    plane: u32,
    vlc: &mut BackwardBuffer,
    mag_sgn: &mut Small,
    outside: Outside<'_>,
    out: &mut [u32],
    stride: usize,
) {
    // A byte has at least seven bits. Beyond the ends there are zeros.
    const MOST: usize = MOST_BYTES * 8 / 7 + 8;
    let (width, height) = size;
    let forward = Forward::new(l, &segment[..segment.len().min(MOST)], mag_sgn);
    forward.fill(0, false, mag_sgn);
    if let Some(rest) = mag_sgn[..MOST_BYTES].get_mut(forward.bits / 8 + 1..) {
        rest.fill(0);
    }
    let sig_prop = &mag_sgn[..MOST_BYTES];
    let mut sig_prop_at = 0;
    if mag_ref {
        let segment = &segment[segment.len().saturating_sub(MOST)..];
        let zeros = Backward::bits((0, 0), 0xFF, segment, false, vlc) / 8;
        if let Some(rest) = vlc[..MOST_BYTES].get_mut(zeros..) {
            rest.fill(0);
        }
    }
    let mag_ref_bits = &vlc[..MOST_BYTES];
    let mut mag_ref_at = 0;

    // Significant after the cleanup pass, in this stripe and in the next one. Only the entries
    // of columns in the block are ever written, and of one more if the width is odd.
    let columns = width + usize::from(outside.right.is_some());
    let (mut one, mut other) = (EMPTY, EMPTY);
    let (mut here, mut below) = (&mut one, &mut other);
    // Significant after SigProp in the stripe above.
    let mut above = EMPTY;
    let (mut coded, mut new, mut signs, mut space) = (EMPTY, EMPTY, EMPTY, EMPTY);
    collect(below, out, 0, size, stride, outside);

    for top in (0..height).step_by(4) {
        let lines = (height - top).min(4);
        let inside = (1u8 << lines) - 1;
        (here, below) = (below, here);
        collect(below, out, top + 4, size, stride, outside);

        let next = if vertically_causal { &EMPTY } else { &*below };
        neighbours(
            width, columns, &above, here, next, inside, &mut space, &mut coded,
        );

        let mut left = 0;
        for first in (1..=width).step_by(4) {
            // Where everything is significant, or nothing, there is nothing to do.
            if left == 0 && first + 3 <= width && coded[first..first + 4] == [0; 4] {
                new[first..first + 4].fill(0);
                signs[first..first + 4].fill(0);
                continue;
            }
            let group = first..(first + 4).min(width + 1);
            let mut bits = bits_at(sig_prop, sig_prop_at);
            for x in group.clone() {
                let insignificant = !here[x] & inside;
                let coded = coded[x] | (left << 1 | left | left >> 1) & insignificant;
                let index =
                    u32::from(insignificant) << 8 | u32::from(coded) << 4 | bits as u32 & 15;
                let entry = COLUMN[index as usize % COLUMN.len()];
                left = entry & 15;
                new[x] = left;
                bits >>= entry >> 4;
                sig_prop_at += usize::from(entry >> 4);
            }
            for x in group {
                signs[x] = SPREAD[usize::from(new[x] | (bits as u8 & 15) << 4)];
                let count = COUNT[usize::from(new[x] & 15)];
                bits >>= count;
                sig_prop_at += usize::from(count);
            }
        }
        // Only samples in the block were coded.
        if columns > width {
            new[columns] = 0;
        }
        let sets = above[1..=columns].iter_mut().zip(&here[1..]).zip(&new[1..]);
        for ((above, here), new) in sets {
            *above = here | new;
        }

        // The words have a 1 in bit `plane - 1`, for the half of the bit-plane above, where a
        // sample was significant before, and a 0 elsewhere. `changed` has the samples where that
        // is not the bit just decoded, and `half` those that need a new half below it.
        let (changed, half) = (&mut new, &mut coded);
        half[1..=width].copy_from_slice(&changed[1..=width]);
        if mag_ref {
            for (half, here) in half[1..=width].iter_mut().zip(&here[1..]) {
                *half |= here;
            }
            let sets = changed[1..=columns]
                .chunks_mut(4)
                .zip(here[1..=columns].chunks(4));
            for (changed, here) in sets {
                let mut bits = bits_at(mag_ref_bits, mag_ref_at);
                for (changed, here) in changed.iter_mut().zip(here) {
                    *changed |= here ^ SPREAD[usize::from(here & 15 | (bits as u8 & 15) << 4)];
                    let count = COUNT[usize::from(here & 15)];
                    bits >>= count;
                    mag_ref_at += usize::from(count);
                }
            }
        }

        for (y, line) in out[top * stride..]
            .chunks_mut(stride)
            .take(lines)
            .enumerate()
        {
            let sets = changed[1..=width]
                .iter()
                .zip(&half[1..=width])
                .zip(&signs[1..=width]);
            for (word, ((&changed, &half), &signs)) in line.iter_mut().zip(sets) {
                *word ^= u32::from(changed >> y & 1) << (plane - 1);
                *word |= u32::from(half >> y & 1) << (plane - 2) | u32::from(signs >> y) << 31;
            }
        }
    }
}

/// The significant samples of the stripe that begins at line `top`, with those outside of the
/// block. There are none if the block ends above it.
#[inline(always)]
fn collect(
    to: &mut Columns,
    out: &[u32],
    top: usize,
    (width, height): (usize, usize),
    stride: usize,
    outside: Outside<'_>,
) {
    let columns = width + usize::from(outside.right.is_some());
    to[1..=columns].fill(0);
    if top >= height {
        return;
    }
    let bottom = outside.bottom.map(|line| &line[..width]);
    let lines = out[top * stride..]
        .chunks(stride)
        .take(height - top)
        .map(|l| &l[..width]);
    for (y, line) in lines.chain(bottom).take(4).enumerate() {
        for (to, &sample) in to[1..=width].iter_mut().zip(line) {
            *to |= u8::from(sample != 0) << y;
        }
    }
    if let Some(right) = outside.right {
        let row = |row: usize| if 2 * row < height { right[row] & 3 } else { 0 };
        to[columns] = row(top / 2) | row(top / 2 + 1) << 2;
    }
}

/// The insignificant samples of a stripe that have a significant neighbour, where `above` has
/// those of the stripe above after `SigProp`, and the others have them after the cleanup pass.
/// `inside` has the lines of the stripe that belong to the block. The result goes to `coded`, and
/// `space` is used on the way. `columns` is `width`, or one more if the column to the right of
/// the block can have significant samples.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "a struct for them would only be used here"
)]
fn neighbours(
    width: usize,
    columns: usize,
    above: &Columns,
    here: &Columns,
    below: &Columns,
    inside: u8,
    space: &mut Columns,
    coded: &mut Columns,
) {
    // Above and below each sample, then to the left and right as well.
    let vertical = &mut space[1..=columns];
    for (((v, here), above), below) in vertical
        .iter_mut()
        .zip(&here[1..])
        .zip(&above[1..])
        .zip(&below[1..])
    {
        *v = here << 1 | here | here >> 1 | above >> 3 | (below & 1) << 3;
    }
    for ((coded, v), here) in coded[1..=width]
        .iter_mut()
        .zip(space.windows(3))
        .zip(&here[1..])
    {
        *coded = (v[0] | v[1] | v[2]) & !here & inside;
    }
}

/// What an encoder needs to know about a stripe.
#[derive(Clone)]
pub(crate) struct Planes {
    /// Samples that are significant after the cleanup pass.
    significant: Columns,
    /// The bit-plane below that of the cleanup pass.
    next: Columns,
    negative: Columns,
}

impl Planes {
    fn clear(&mut self, width: usize) {
        for set in [&mut self.significant, &mut self.next, &mut self.negative] {
            set[1..=width].fill(0);
        }
    }

    /// Adds line `y` of the stripe, given magnitudes and signs. `plane` is that of the cleanup
    /// pass.
    #[inline(always)]
    pub(crate) fn add(
        &mut self,
        y: usize,
        plane: u32,
        line: impl ExactSizeIterator<Item = (u32, bool)>,
    ) {
        let width = line.len();
        let sets = self.significant[1..=width]
            .iter_mut()
            .zip(&mut self.next[1..=width])
            .zip(&mut self.negative[1..=width]);
        for (((significant, next), negative), (magnitude, sign)) in sets.zip(line) {
            *significant |= u8::from(magnitude >> plane != 0) << y;
            *next |= ((magnitude >> (plane - 1)) as u8 & 1) << y;
            *negative |= u8::from(sign) << y;
        }
    }
}

/// One column of the magnitude step of `SigProp` for an encoder. Index: the bits of the
/// bit-plane, the samples that are to be coded in any case, and all insignificant samples. The
/// entry has the samples that are coded.
static CODED: [u8; 1 << 12] = {
    let mut out = [0; 1 << 12];
    let mut i = 0;
    while i < out.len() {
        let (bits, mut coded, insignificant) = (i & 15, i >> 4 & 15, i >> 8);
        let mut line = 0;
        while line < 4 {
            coded |= (coded & bits & 1 << line) << 1 & insignificant;
            line += 1;
        }
        out[i] = coded as u8;
        i += 1;
    }
    out
};

/// Index: a set of samples and a bit for each sample. The entry has the bits of the samples in
/// the set next to each other. The reverse of `SPREAD`.
static GATHER: [u8; 256] = {
    let mut out = [0; 256];
    let mut i = 0;
    while i < 256 {
        let (bits, set) = (i >> 4, i & 15);
        let mut count = 0;
        let mut line = 0;
        while line < 4 {
            if set >> line & 1 == 1 {
                out[i] |= ((bits >> line & 1) << count) as u8;
                count += 1;
            }
            line += 1;
        }
        i += 1;
    }
    out
};

/// Writes the `SigProp` bit-stream to `first` and the `MagRef` bit-stream to `second`. `planes`
/// fills in the stripe that begins at a line.
#[inline(always)]
pub(crate) fn encode<B: Bits>(
    (width, height): (usize, usize),
    mag_ref: bool,
    vertically_causal: bool,
    planes: impl Fn(usize, &mut Planes),
    first: &mut Small,
    second: &mut B,
) -> (Writer, Writer) {
    let (mut sig_prop_bits, mut mag_ref_bits) = (Writer::default(), Writer::default());
    let mut one = Planes {
        significant: EMPTY,
        next: EMPTY,
        negative: EMPTY,
    };
    let mut other = one.clone();
    let (mut here, mut below) = (&mut one, &mut other);
    let (mut above, mut coded, mut new, mut space) = (EMPTY, EMPTY, EMPTY, EMPTY);
    planes(0, below);
    let gather = |set: u8, bits: u8| u64::from(GATHER[usize::from(set & 15 | bits << 4)]);
    let count = |set: u8| u32::from(COUNT[usize::from(set & 15)]);

    for top in (0..height).step_by(4) {
        let inside = (1u8 << (height - top).min(4)) - 1;
        (here, below) = (below, here);
        below.clear(width);
        if top + 4 < height {
            planes(top + 4, below);
        }
        let next = if vertically_causal {
            &EMPTY
        } else {
            &below.significant
        };
        neighbours(
            width,
            width,
            &above,
            &here.significant,
            next,
            inside,
            &mut space,
            &mut coded,
        );

        let mut left = 0;
        for first_column in (1..=width).step_by(4) {
            let last = (first_column + 3).min(width);
            if left == 0 && coded[first_column..=last].iter().all(|&set| set == 0) {
                new[first_column..=last].fill(0);
                continue;
            }
            // The bits of up to 16 samples, then their signs.
            let (mut bits, mut length) = (0, 0);
            let (mut signs, mut sign_count) = (0, 0);
            for x in first_column..=last {
                let insignificant = !here.significant[x] & inside;
                let coded = coded[x] | (left << 1 | left | left >> 1) & insignificant;
                let index =
                    u32::from(insignificant) << 8 | u32::from(coded) << 4 | u32::from(here.next[x]);
                let coded = CODED[index as usize % CODED.len()];
                bits |= gather(coded, here.next[x]) << length;
                length += count(coded);
                left = coded & here.next[x];
                signs |= gather(left, here.negative[x]) << sign_count;
                sign_count += count(left);
                new[x] = left;
            }
            sig_prop_bits.append(first, bits | signs << length, length + sign_count);
        }
        let sets = above[1..=width]
            .iter_mut()
            .zip(&here.significant[1..])
            .zip(&new[1..]);
        for ((above, here), new) in sets {
            *above = here | new;
        }
        if mag_ref {
            let columns = here.significant[1..=width]
                .chunks(4)
                .zip(here.next[1..=width].chunks(4));
            for (sets, next) in columns {
                let (mut bits, mut length) = (0, 0);
                for (&set, &next) in sets.iter().zip(next) {
                    bits |= gather(set, next) << length;
                    length += count(set);
                }
                mag_ref_bits.append(second, bits, length);
            }
        }
    }
    (sig_prop_bits, mag_ref_bits)
}
