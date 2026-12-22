// SPDX-License-Identifier: MIT OR Apache-2.0

//! The three arithmetic-coded passes over the packed column words that the
//! decoder scans, described in `bitplane::flags`, for code blocks without
//! vertically causal context. Decisions, contexts and their order match the
//! per-coefficient passes in `passes.rs` exactly; only the bookkeeping
//! differs.

use alloc::vec::Vec;

use super::super::arithmetic_encoder::{ArithmeticEncoder, ArithmeticEncoderContext};
use super::super::bitplane::flags::{
    propagation_rows, set_significant, uncoded_rows, zero_coding_label, zero_coding_table, MU_THIS,
    PI_ALL, PI_THIS, ROW_BITS, SIGMA_NEIGHBOURS, SIGMA_THIS,
};
use super::super::build::SubBandType;
use super::super::codestream::CodeBlockStyle;
use super::super::coefficient_view::{CoefficientBlockView, SignedCoefficient};
use super::super::encode::allocation::try_reserve_untracked;
use super::{code_passes, CodedBlock, CodingPass};
use crate::EncodeResult;
use j2k_codec_math::classic::SIGN_CONTEXT_LOOKUP;

/// Sign-coding context label and XOR bit (Table D.3), as
/// `bitplane::flags::sign_coding_label` returns them for the decoder.
///
/// The two index differently on purpose. The decoder's precomputed window
/// table decodes about 1% faster, but it made classic encoding 1 to 3% slower
/// on an Apple M5 Max, so the encoder builds Table D.3's index directly.
#[expect(clippy::inline_always, reason = "Tier-1 coefficient-loop hot path")]
#[inline(always)]
fn encode_sign_label(flags: u32, left: u32, right: u32, shift: u32) -> (u8, u8) {
    let window = flags >> shift;
    let significances = (((window >> 1) & 1) << 6)
        | (((window >> 3) & 1) << 4)
        | (((window >> 5) & 1) << 2)
        | ((window >> 7) & 1);
    // The sign of row - 1 is bit 18 for row 0 and 19 + 3 * (row - 1) after.
    let north_sign_bit = if shift == 0 { 18 } else { 16 + shift };
    let signs = (((flags >> north_sign_bit) & 1) << 6)
        | (((left >> (19 + shift)) & 1) << 4)
        | (((right >> (19 + shift)) & 1) << 2)
        | ((flags >> (22 + shift)) & 1);
    let merged = ((significances & signs) << 1) | (significances & !signs);
    SIGN_CONTEXT_LOOKUP[merged as usize]
}

/// Sample words keep the magnitude below the sign in bit 31.
pub(super) const MAX_BITPLANES: u8 = 31;

/// The column samples and flags of one classic worker, kept from block to
/// block so that a worker allocates them once per wave instead of per block.
/// Both grow to exactly the largest block the worker codes.
#[derive(Debug, Default)]
pub(crate) struct ClassicEncodeWorkspace {
    samples: Vec<u32>,
    flags: Vec<u32>,
}

/// Zero `buffer` at `len` words, growing it to exactly `len` only when it is
/// too short.
fn try_zeroed(buffer: &mut Vec<u32>, len: usize, what: &'static str) -> EncodeResult<()> {
    buffer.clear();
    try_reserve_untracked(buffer, len, what)?;
    buffer.resize(len, 0);
    Ok(())
}

/// Fill `samples` with one word per sample, the four rows of a stripe column
/// consecutive and rows past the block's end zero: magnitude in bits 0-30,
/// sign in bit 31. The caller checks that every magnitude fits before
/// building these words.
fn try_column_samples<T: SignedCoefficient>(
    coefficients: CoefficientBlockView<'_, T>,
    samples: &mut Vec<u32>,
) -> EncodeResult<()> {
    let width = coefficients.width();
    try_zeroed(
        samples,
        coefficients.height().div_ceil(4) * width * 4,
        "classic Tier-1 column samples",
    )?;
    for (y, row) in coefficients.rows().enumerate() {
        let first = (y / 4) * width * 4 + y % 4;
        for (word, &coefficient) in samples[first..].iter_mut().step_by(4).zip(row) {
            let magnitude = coefficient.unsigned_magnitude();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "blocks with more than 31 coded bitplanes are rejected before coding"
            )]
            let low = magnitude as u32 & !(1 << 31);
            *word = low | u32::from(coefficient.is_negative()) << 31;
        }
    }
    Ok(())
}

/// Everything one pass touches.
struct Scan<'a> {
    encoder: &'a mut ArithmeticEncoder,
    contexts: &'a mut [ArithmeticEncoderContext; 19],
    flags: &'a mut [u32],
    samples: &'a [u32],
    zero_coding: &'static [u8; 512],
    width: usize,
    height: usize,
    /// Row stride of `flags`: one padding column on each side.
    stride: usize,
    bitplane: u32,
}

impl Scan<'_> {
    #[expect(clippy::inline_always, reason = "per-symbol MQ encode")]
    #[inline(always)]
    fn code(&mut self, bit: u32, label: u8) {
        self.encoder
            .encode(bit, &mut self.contexts[usize::from(label)]);
    }

    /// Flag index of column 0 in `stripe`, index of its first sample word,
    /// and the `ROW_BITS` of the rows the stripe holds.
    fn stripe_start(&self, stripe: usize) -> (usize, usize, u32) {
        let rows = (self.height - 4 * stripe).min(4);
        (
            (stripe + 1) * self.stride + 1,
            stripe * self.width * 4,
            ROW_BITS & ((1 << (3 * rows)) - 1),
        )
    }

    /// The sample word in the row at window shift `shift` of the column whose
    /// first word is `column`.
    #[expect(clippy::inline_always, reason = "Tier-1 coefficient-loop hot path")]
    #[inline(always)]
    fn sample(&self, column: usize, shift: u32) -> u32 {
        self.samples[column + (shift / 3) as usize]
    }

    /// Code the sign of the coefficient that just became significant and
    /// record its significance.
    #[expect(clippy::inline_always, reason = "Tier-1 coefficient-loop hot path")]
    #[inline(always)]
    fn become_significant(&mut self, own: &mut u32, flag_index: usize, sample: u32, shift: u32) {
        let sign = sample >> 31;
        let (label, xor) = encode_sign_label(
            *own,
            self.flags[flag_index - 1],
            self.flags[flag_index + 1],
            shift,
        );
        self.code(sign ^ u32::from(xor), label);
        set_significant(self.flags, own, flag_index, self.stride, shift, sign);
    }

    /// Zero-code the insignificant coefficient in the row at window shift
    /// `shift`; returns whether it became significant.
    #[expect(clippy::inline_always, reason = "Tier-1 coefficient-loop hot path")]
    #[inline(always)]
    fn zero_code(&mut self, own: &mut u32, flag_index: usize, column: usize, shift: u32) -> bool {
        let sample = self.sample(column, shift);
        let bit = (sample >> self.bitplane) & 1;
        self.code(bit, zero_coding_label(self.zero_coding, *own, shift));
        if bit != 0 {
            self.become_significant(own, flag_index, sample, shift);
        }
        bit != 0
    }

    fn significance_propagation(&mut self) {
        for stripe in 0..self.height.div_ceil(4) {
            let (flag_row, sample_row, rows) = self.stripe_start(stripe);
            for x in 0..self.width {
                let flag_index = flag_row + x;
                let mut own = self.flags[flag_index];
                let mut candidates = propagation_rows(own) & rows;
                if candidates == 0 {
                    continue;
                }
                let column = sample_row + 4 * x;
                while candidates != 0 {
                    let shift = candidates.trailing_zeros();
                    own |= PI_THIS << shift;
                    if self.zero_code(&mut own, flag_index, column, shift) {
                        // The new significant row neighbors the rows below it.
                        candidates = propagation_rows(own) & rows & (u32::MAX << (shift + 1));
                    } else {
                        candidates &= candidates - 1;
                    }
                }
                self.flags[flag_index] = own;
            }
        }
    }

    fn magnitude_refinement(&mut self) {
        for stripe in 0..self.height.div_ceil(4) {
            let (flag_row, sample_row, rows) = self.stripe_start(stripe);
            for x in 0..self.width {
                let flag_index = flag_row + x;
                let mut own = self.flags[flag_index];
                // Significant before this bitplane's significance pass.
                let mut candidates = (own >> SIGMA_THIS.trailing_zeros())
                    & !(own >> PI_THIS.trailing_zeros())
                    & rows;
                if candidates == 0 {
                    continue;
                }
                let column = sample_row + 4 * x;
                while candidates != 0 {
                    let shift = candidates.trailing_zeros();
                    let window = own >> shift;
                    let label = if window & MU_THIS != 0 {
                        16
                    } else if window & SIGMA_NEIGHBOURS != 0 {
                        15
                    } else {
                        14
                    };
                    self.code((self.sample(column, shift) >> self.bitplane) & 1, label);
                    own |= MU_THIS << shift;
                    candidates &= candidates - 1;
                }
                self.flags[flag_index] = own;
            }
        }
    }

    fn cleanup(&mut self) {
        for stripe in 0..self.height.div_ceil(4) {
            let (flag_row, sample_row, rows) = self.stripe_start(stripe);
            for x in 0..self.width {
                let flag_index = flag_row + x;
                let column = sample_row + 4 * x;
                let mut own = self.flags[flag_index];
                // A zero word is a full column of insignificant, unvisited
                // coefficients with zero contexts: Annex D's run-length case.
                if rows == ROW_BITS && own == 0 {
                    let bits = (0..4).fold(0_u32, |bits, row| {
                        bits | ((self.samples[column + row] >> self.bitplane) & 1) << row
                    });
                    if bits == 0 {
                        self.code(0, 17);
                        continue;
                    }
                    let first = bits.trailing_zeros();
                    self.code(1, 17);
                    self.code(first >> 1, 18);
                    self.code(first & 1, 18);
                    let sample = self.sample(column, 3 * first);
                    self.become_significant(&mut own, flag_index, sample, 3 * first);
                    for row in first + 1..4 {
                        self.zero_code(&mut own, flag_index, column, 3 * row);
                    }
                } else {
                    let mut candidates = uncoded_rows(own) & rows;
                    while candidates != 0 {
                        self.zero_code(&mut own, flag_index, column, candidates.trailing_zeros());
                        candidates &= candidates - 1;
                    }
                }
                // Visit marks last one bitplane.
                self.flags[flag_index] = own & !PI_ALL;
            }
        }
    }
}

/// Code every pass of a block's `num_bitplanes`, at most `MAX_BITPLANES`.
#[expect(clippy::trivially_copy_pass_by_ref, reason = "shared style borrow")]
pub(super) fn try_encode_column_passes<T: SignedCoefficient>(
    coefficients: CoefficientBlockView<'_, T>,
    sub_band_type: SubBandType,
    num_bitplanes: u8,
    style: &CodeBlockStyle,
    payload_bytes: usize,
    workspace: &mut ClassicEncodeWorkspace,
) -> EncodeResult<CodedBlock> {
    debug_assert!(num_bitplanes <= MAX_BITPLANES);
    let ClassicEncodeWorkspace { samples, flags } = workspace;
    try_column_samples(coefficients, samples)?;
    let (width, height) = (coefficients.width(), coefficients.height());
    let stride = width + 2;
    try_zeroed(
        flags,
        (height.div_ceil(4) + 2) * stride,
        "classic Tier-1 column flags",
    )?;
    let zero_coding = zero_coding_table(sub_band_type);
    code_passes(
        num_bitplanes,
        style,
        payload_bytes,
        |pass, bitplane, encoder, contexts| {
            let mut scan = Scan {
                encoder,
                contexts,
                flags: flags.as_mut_slice(),
                samples: samples.as_slice(),
                zero_coding,
                width,
                height,
                stride,
                bitplane,
            };
            match pass {
                CodingPass::SignificancePropagation => scan.significance_propagation(),
                CodingPass::MagnitudeRefinement => scan.magnitude_refinement(),
                CodingPass::Cleanup => scan.cleanup(),
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::encode_sign_label;
    use crate::j2c::bitplane::flags::sign_coding_label;

    #[test]
    fn encoder_and_decoder_sign_labels_agree_for_every_neighbour_pattern() {
        for shift in [0, 3, 6, 9] {
            let north_sign = if shift == 0 { 18 } else { 16 + shift };
            for pattern in 0..256_u32 {
                let bit = |index: u32, position: u32| ((pattern >> index) & 1) << position;
                let relevant = bit(0, shift + 1)
                    | bit(1, shift + 3)
                    | bit(2, shift + 5)
                    | bit(3, shift + 7)
                    | bit(4, north_sign)
                    | bit(5, shift + 22);
                let used = (0xaa << shift) | (1 << north_sign) | (1 << (shift + 22));
                let side = 1 << (19 + shift);
                // The other bits must not matter, set or clear.
                for noise in [0, u32::MAX] {
                    let flags = relevant | (noise & !used);
                    let left = bit(6, 19 + shift) | (noise & !side);
                    let right = bit(7, 19 + shift) | (noise & !side);
                    assert_eq!(
                        encode_sign_label(flags, left, right, shift),
                        sign_coding_label(flags, left, right, shift),
                        "shift {shift}, pattern {pattern:#04x}, noise {noise:#x}"
                    );
                }
            }
        }
    }
}
