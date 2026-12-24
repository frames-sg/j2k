// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generators of samples and coded blocks, and the comparison with the reference.

use super::annex_c::Row;
use super::annex_f::{self, Sample};
use super::{reference, Rng};
use crate::j2c::ht::{Block, Decoder};
use std::prelude::rust_2021::*;
use std::{format, vec};

/// An owned `crate::j2c::ht::Block`.
#[derive(Clone, Debug)]
pub(crate) struct Coded {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) bitplanes: u8,
    pub(crate) missing: u8,
    pub(crate) passes: u8,
    pub(crate) cleanup: Vec<u8>,
    pub(crate) refinement: Vec<u8>,
    pub(crate) causal: bool,
}

impl Coded {
    pub(crate) fn block(&self) -> Block<'_> {
        Block {
            width: self.width,
            height: self.height,
            bitplanes: self.bitplanes,
            missing: self.missing,
            passes: self.passes,
            cleanup: &self.cleanup,
            refinement: &self.refinement,
            vertically_causal: self.causal,
        }
    }

    pub(crate) fn reference(&self) -> Result<reference::Output, reference::Fault> {
        reference::decode(&reference::Input {
            width: self.width,
            height: self.height,
            missing: self.missing,
            passes: self.passes,
            cleanup: &self.cleanup,
            refinement: &self.refinement,
            vertically_causal: self.causal,
        })
    }
}

/// Kinds of content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Zero,
    Sparse,
    Dense,
    /// Sizes change slowly from sample to sample.
    Smooth,
    Noisy,
    /// Only the largest magnitude.
    Extreme,
    /// Zero or the largest magnitude.
    Mixed,
    /// Magnitudes of 1.
    Ones,
    /// Magnitudes that give long runs of 1 bits in the `MagSgn` bit-stream.
    Ff,
}

pub(crate) const KINDS: [Kind; 9] = [
    Kind::Zero,
    Kind::Sparse,
    Kind::Dense,
    Kind::Smooth,
    Kind::Noisy,
    Kind::Extreme,
    Kind::Mixed,
    Kind::Ones,
    Kind::Ff,
];

/// Samples with magnitudes below `2^planes`.
pub(crate) fn samples(
    rng: &mut Rng,
    kind: Kind,
    width: usize,
    height: usize,
    planes: u32,
) -> Vec<Sample> {
    let largest = (1u64 << planes) - 1;
    let rate = 1 + rng.below(12);
    let mut size = f64::from(planes) / 2.0;
    (0..width * height)
        .map(|_| {
            let random = rng.next();
            let m = match kind {
                Kind::Zero => 0,
                Kind::Sparse if rng.below(rate * 4) != 0 => 0,
                Kind::Sparse => random & (largest >> rng.below(u64::from(planes))),
                Kind::Dense => 1 + random % largest,
                Kind::Smooth => {
                    size += (rng.below(1000) as f64 / 1000.0 - 0.5) * 0.7;
                    size = size.clamp(0.0, f64::from(planes));
                    ((size.exp2() * (0.5 + rng.below(1000) as f64 / 2000.0)) as u64).min(largest)
                }
                Kind::Noisy => random & (largest >> rng.below(u64::from(planes) + 1).min(63)),
                Kind::Extreme => largest,
                Kind::Mixed => largest * rng.below(2),
                Kind::Ones => rng.below(4).min(1),
                Kind::Ff => (largest >> rng.below(2)).max(1),
            };
            let negative = if kind == Kind::Ff {
                rng.below(20) != 0
            } else {
                rng.below(2) == 1
            };
            (m, m != 0 && negative)
        })
        .collect()
}

/// Codes samples with the literal encoder. The cleanup pass is at bit-plane `plane` of
/// `planes`; `above` more bit-planes are said to be missing.
#[expect(
    clippy::too_many_arguments,
    reason = "every test varies other ones of them"
)]
pub(crate) fn code(
    rng: &mut Rng,
    (width, height): (usize, usize),
    samples: &[Sample],
    planes: u32,
    plane: u32,
    above: u32,
    passes: u8,
    causal: bool,
    any_code: bool,
) -> Coded {
    let mu: Vec<Sample> = samples
        .iter()
        .map(|s| (s.0 >> plane, s.0 >> plane != 0 && s.1))
        .collect();
    let pick = |rows: &[Row]| {
        if any_code {
            rows[rng.below(rows.len() as u64) as usize]
        } else {
            // F.3, NOTE 1
            *rows.iter().max_by_key(|r| r.3.count_ones()).unwrap()
        }
    };
    Coded {
        width,
        height,
        bitplanes: (planes + above) as u8,
        missing: (planes + above - plane - 1) as u8,
        passes,
        cleanup: annex_f::cleanup(width, height, &mu, pick),
        refinement: if passes > 1 {
            annex_f::refinement(width, height, samples, plane, causal, passes).0
        } else {
            vec![]
        },
        causal,
    }
}

/// A random block of the given size.
pub(crate) fn random_coded(rng: &mut Rng, size: (usize, usize)) -> Coded {
    let kind = KINDS[rng.below(KINDS.len() as u64) as usize];
    let planes = 1 + rng.below(31) as u32;
    let above = rng.below(4).min(u64::from(31 - planes)) as u32;
    let passes = 1 + rng.below(3) as u8;
    let plane = if passes == 1 {
        rng.below(3)
    } else {
        1 + rng.below(3)
    } as u32;
    let (plane, passes) = if plane >= planes {
        (0, 1)
    } else {
        (plane, passes)
    };
    let s = samples(rng, kind, size.0, size.1, planes);
    let causal = rng.below(2) == 1;
    let any_code = rng.below(3) == 0;
    code(
        rng, size, &s, planes, plane, above, passes, causal, any_code,
    )
}

/// The two kinds of `f32` output, from the words W and the number of bit-planes Mb, with every
/// product in the order that the decoder has to use.
pub(crate) fn to_f32(word: u32, bitplanes: u8, step: f32, midpoint: bool) -> f32 {
    let shift = 31 - u32::from(bitplanes);
    let magnitude = word & 0x7FFF_FFFF;
    if midpoint {
        let value = magnitude as f32 * (-(shift as f32)).exp2();
        f32::from_bits(value.to_bits() | word & 1 << 31) * step
    } else {
        let value = (magnitude >> shift) as f32;
        if value != 0.0 && word >> 31 == 1 {
            -value * step
        } else {
            value * step
        }
    }
}

/// Words turned into samples for the encoder, where bit p of a magnitude belongs to bit-plane p.
pub(crate) fn at_true_places(words: &[u32], bitplanes: u8) -> Vec<u32> {
    words
        .iter()
        .map(|w| (w & 0x7FFF_FFFF) >> (31 - bitplanes) | w & 1 << 31)
        .collect()
}

/// Step sizes, some of which leave the range where all products are exact or normal numbers.
pub(crate) const STEPS: [f32; 10] = [
    0.37, 1.0, 0.75, 7.3e-5, 1.1e-44, 3.0e-39, 1.7e-38, 9.0e33, 3.3e38, -0.37,
];

/// What is written between lines before the decoder runs.
const OUTSIDE: u32 = 0xDEAD_BEEF;

/// Checks all three outputs of the decoder against `want`, words or a rejection.
pub(crate) fn compare_with(
    decoder: &mut Decoder,
    coded: &Coded,
    want: Option<&[u32]>,
    step: f32,
    gap: usize,
) {
    let (w, h) = (coded.width, coded.height);
    let block = coded.block();
    let stride = w + gap;
    let size = stride * (h - 1) + w;

    let mut out = vec![OUTSIDE; size];
    let got = decoder.decode(&block, &mut out, stride);
    assert_eq!(got.is_ok(), want.is_some(), "{got:?} {w}x{h}");
    // The cleanup pass and the refinement passes in two steps, and the second one twice.
    let mut first = vec![OUTSIDE; size];
    let cleanup_only = Block {
        passes: block.passes.min(1),
        ..block
    };
    if block.passes > 3 {
        assert_eq!(decoder.refine(&block, &mut first, stride), got);
    } else {
        assert_eq!(decoder.decode(&cleanup_only, &mut first, stride), got);
    }
    if got.is_ok() {
        for _ in 0..2 {
            let mut again = first.clone();
            decoder.refine(&block, &mut again, stride).unwrap();
            assert!(again == out, "{w}x{h}: refined in a second step");
        }
    }
    let mut floats = [
        vec![f32::from_bits(OUTSIDE); size],
        vec![f32::from_bits(OUTSIDE); size],
    ];
    for (i, out) in floats.iter_mut().enumerate() {
        assert_eq!(decoder.decode_f32(&block, step, i == 1, out, stride), got);
    }
    for y in 0..h - 1 {
        assert!(out[y * stride + w..(y + 1) * stride]
            .iter()
            .all(|&s| s == OUTSIDE));
        for f in &floats {
            assert!(f[y * stride + w..(y + 1) * stride]
                .iter()
                .all(|s| s.to_bits() == OUTSIDE));
        }
    }
    let Some(want) = want else { return };
    for y in 0..h {
        for x in 0..w {
            let word = want[y * w + x];
            let place = || format!("{w}x{h} at {x},{y}");
            assert!(
                out[y * stride + x] == word,
                "{} {:x} {word:x}",
                place(),
                out[y * stride + x]
            );
            for (i, out) in floats.iter().enumerate() {
                let value = to_f32(word, coded.bitplanes, step, i == 1);
                let out = out[y * stride + x];
                assert!(
                    out.to_bits() == value.to_bits(),
                    "{} {i} {out} {value} {step}",
                    place()
                );
            }
        }
    }
}

/// Compares the crate with the reference in every respect. Returns whether the block was
/// decoded.
pub(crate) fn compare(decoder: &mut Decoder, coded: &Coded, gap: usize) -> bool {
    let want = coded.reference().ok().map(|out| out.words);
    let step = STEPS[(coded.cleanup.iter().map(|&b| usize::from(b)).sum::<usize>()) % STEPS.len()];
    compare_with(decoder, coded, want.as_deref(), step, gap);
    want.is_some()
}
