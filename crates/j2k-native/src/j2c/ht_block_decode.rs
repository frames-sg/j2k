// SPDX-License-Identifier: MIT OR Apache-2.0

//! HTJ2K code-blocks for the decoder: which segments and passes count, the
//! memory, and the statistics. [`ht`] decodes the passes.

use alloc::vec::Vec;

use crate::error::{DecodeError, DecodingError, Result, ValidationError};
use crate::j2c::build::CodeBlockRecord;
use crate::j2c::decode::TileRecords;
use crate::j2c::ht;
#[cfg(feature = "simd")]
use crate::math::{dispatch, Level};
use crate::measures::Dimensions;
use crate::{
    checked_decode_sample_count, profile, try_reserve_decode_elements, try_resize_decode_elements,
};
use j2k_types::MAX_HTJ2K_CODED_BITPLANES;

mod coefficients;
mod segments;
#[cfg(test)]
mod tests;

pub(crate) use coefficients::{coefficient_to_i32, store_coefficient_row};
pub(crate) use segments::{
    collect_code_block_data, selected_code_block_segment_lengths, visit_code_block_segments,
    HtCodeBlockSegmentKind, HtCodeBlockSegments, JoinedHtSegments,
};

/// What the HT block decoder is told about a code-block.
#[derive(Clone, Copy, Default)]
pub(crate) struct HtBlockToDecode<'a> {
    pub(crate) segments: HtCodeBlockSegments<'a>,
    pub(crate) size: Dimensions,
    pub(crate) zero_bit_planes: u8,
    /// Bit-planes of the sub-band, with those of an ROI shift.
    pub(crate) magnitude_bit_planes: u8,
    pub(crate) pass_count: u8,
    /// Whether the context is vertically causal.
    pub(crate) vertically_causal: bool,
    pub(crate) damage_is_error: bool,
}

impl<'a> HtBlockToDecode<'a> {
    /// The block for [`ht`]. One that has nothing to decode gets no passes and
    /// decodes to zeros.
    fn checked(&self) -> Result<ht::Block<'a>> {
        let decodable = has_decodable_passes(
            self.zero_bit_planes,
            self.magnitude_bit_planes,
            self.pass_count,
            self.damage_is_error,
        )?;
        let (missing, passes) = if !decodable {
            (0, 0)
        } else if self.segments.refinement.is_empty() {
            (self.zero_bit_planes, 1)
        } else if self.pass_count <= 3 {
            (self.zero_bit_planes, self.pass_count)
        } else {
            // An HT set has no more than three passes.
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        };
        Ok(ht::Block {
            width: self.size.width as usize,
            height: self.size.height as usize,
            bitplanes: self.magnitude_bit_planes.max(1),
            missing,
            passes,
            cleanup: self.segments.cleanup,
            refinement: self.segments.refinement,
            vertically_causal: self.vertically_causal,
        })
    }
}

/// Whether a code-block has passes to decode. In a sub-band without bit-planes
/// none has. With `strict`, more missing bit-planes than the sub-band has, or
/// more passes than the remaining ones hold, are errors.
pub(crate) fn has_decodable_passes(
    zero_bit_planes: u8,
    total_bitplanes: u8,
    number_of_coding_passes: u8,
    strict: bool,
) -> Result<bool> {
    if total_bitplanes > MAX_HTJ2K_CODED_BITPLANES {
        return Err(DecodingError::TooManyBitplanes.into());
    }
    let bitplanes = total_bitplanes.saturating_sub(zero_bit_planes);
    if strict {
        if zero_bit_planes > total_bitplanes {
            return Err(DecodingError::InvalidBitplaneCount.into());
        }
        // Three passes for each bit-plane, but only a cleanup pass for the
        // first one.
        let most_passes = (3 * bitplanes).saturating_sub(2);
        if number_of_coding_passes > most_passes {
            return Err(DecodingError::TooManyCodingPasses.into());
        }
    }
    Ok(bitplanes != 0 && number_of_coding_passes != 0)
}

/// The decoder with its memory, which blocks can share.
#[derive(Default)]
pub(crate) struct HtBlockDecoder {
    inner: ht::Decoder,
    /// The most memory that the planned blocks can take.
    planned_bytes: usize,
}

impl HtBlockDecoder {
    pub(crate) const fn new() -> Self {
        Self {
            inner: ht::Decoder::new(),
            planned_bytes: 0,
        }
    }

    /// Count the memory for blocks of up to `width` by `height`, but leave it
    /// to the blocks to allocate it. Most need a third of it, and the thread
    /// that decodes them can do that while others decode.
    pub(crate) fn plan(&mut self, width: u32, height: u32) -> Result<()> {
        self.planned_bytes = self.planned_bytes.max(decoder_bytes(width, height)?);
        Ok(())
    }

    /// Allocate all that blocks of up to `width` by `height` can need.
    #[cfg(test)]
    pub(crate) fn allocate(&mut self, width: u32, height: u32) -> Result<()> {
        let (width, height) = largest_block(width, height);
        Ok(self.inner.prepare(width, height, 3)?)
    }

    /// The memory that is allocated, or planned if that is more.
    pub(crate) fn charged_bytes(&self) -> usize {
        self.inner.allocated_bytes().max(self.planned_bytes)
    }

    /// Decode `block` to words with the sign in bit 31 and the first bit-plane
    /// in bit 30, in rows that are `stride` apart.
    pub(crate) fn decode(
        &mut self,
        block: &HtBlockToDecode<'_>,
        output: &mut [u32],
        stride: usize,
    ) -> Result<()> {
        self.run(&block.checked()?, output, stride)
    }

    /// Like [`Self::decode`], but leave out the passes after the first
    /// `most_passes`.
    pub(crate) fn decode_some_passes(
        &mut self,
        block: &HtBlockToDecode<'_>,
        most_passes: u8,
        output: &mut [u32],
        stride: usize,
    ) -> Result<()> {
        let mut block = block.checked()?;
        block.passes = block.passes.min(most_passes);
        self.run(&block, output, stride)
    }

    /// Like [`Self::decode`], and add the block to `stats`. With `timed`, run
    /// the passes one after the other instead of together, to time them.
    pub(crate) fn decode_with_stats(
        &mut self,
        block: &HtBlockToDecode<'_>,
        output: &mut [u32],
        stride: usize,
        stats: &mut HtBlockDecodeStats,
        timed: bool,
    ) -> Result<()> {
        let block = block.checked()?;
        if block.passes != 0 {
            stats.record_block(block.cleanup.len(), block.refinement.len());
        }
        if !timed {
            return self.run(&block, output, stride);
        }
        let start = profile::profile_now(true);
        let cleanup = ht::Block {
            passes: block.passes.min(1),
            ..block
        };
        self.run(&cleanup, output, stride)?;
        stats.ht_cleanup_us += profile::elapsed_us(start);
        if block.passes > 1 {
            let start = profile::profile_now(true);
            let sigprop = ht::Block { passes: 2, ..block };
            self.refine(&sigprop, output, stride)?;
            let sigprop_us = profile::elapsed_us(start);
            stats.ht_sigprop_us += sigprop_us;
            if block.passes > 2 {
                // MagRef has no function of its own: go back to the cleanup
                // pass, and time both.
                self.run(&cleanup, output, stride)?;
                let start = profile::profile_now(true);
                self.refine(&block, output, stride)?;
                stats.ht_magref_us += profile::elapsed_us(start).saturating_sub(sigprop_us);
            }
        }
        Ok(())
    }

    /// Decode `block` to dequantized samples: what [`store_coefficient_row`]
    /// makes of the words of [`Self::decode`] without an ROI shift.
    pub(crate) fn decode_to_f32(
        &mut self,
        block: &HtBlockToDecode<'_>,
        dequantization_step: f32,
        irreversible_midpoint: bool,
        output: &mut [f32],
        stride: usize,
    ) -> Result<()> {
        let (block, step, midpoint) =
            (block.checked()?, dequantization_step, irreversible_midpoint);
        let inner = &mut self.inner;
        #[cfg(feature = "simd")]
        dispatch!(Level::new(), simd => {
            inner.decode_f32_with(simd, &block, step, midpoint, output, stride)
        })?;
        #[cfg(not(feature = "simd"))]
        inner.decode_f32(&block, step, midpoint, output, stride)?;
        Ok(())
    }

    fn run(&mut self, block: &ht::Block<'_>, output: &mut [u32], stride: usize) -> Result<()> {
        let inner = &mut self.inner;
        #[cfg(feature = "simd")]
        dispatch!(Level::new(), simd => inner.decode_with(simd, block, output, stride))?;
        #[cfg(not(feature = "simd"))]
        inner.decode(block, output, stride)?;
        Ok(())
    }

    /// Apply the refinement passes of `block` to the words that its cleanup
    /// pass has just left in `output`.
    fn refine(&mut self, block: &ht::Block<'_>, output: &mut [u32], stride: usize) -> Result<()> {
        let inner = &mut self.inner;
        #[cfg(feature = "simd")]
        dispatch!(Level::new(), simd => inner.refine_with(simd, block, output, stride))?;
        #[cfg(not(feature = "simd"))]
        inner.refine(block, output, stride)?;
        Ok(())
    }
}

impl core::fmt::Debug for HtBlockDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HtBlockDecoder")
            .field("charged_bytes", &self.charged_bytes())
            .finish_non_exhaustive()
    }
}

/// The largest code-block (T.800 Table A.18) within `width` by `height`. These
/// can come from different blocks, so no block may have both.
fn largest_block(width: u32, height: u32) -> (usize, usize) {
    const MOST_SAMPLES: u32 = 4096;
    let width = width.clamp(1, 1024);
    let height = height.clamp(1, MOST_SAMPLES / width);
    (width as usize, height as usize)
}

/// The most memory that the decoder takes for blocks of up to `width` by
/// `height`.
fn decoder_bytes(width: u32, height: u32) -> Result<usize> {
    const MOST_PASSES: u8 = 3;
    let (width, height) = largest_block(width, height);
    Ok(ht::Decoder::needed_bytes(width, height, MOST_PASSES)?)
}

/// The memory for decoding blocks of up to `width` by `height`: the decoder's
/// and a word for each sample.
pub(crate) fn ht_decode_workspace_bytes(width: u32, height: u32) -> Result<usize> {
    let samples = checked_decode_sample_count(width, height)?;
    let decoder = decoder_bytes(width, height)?;
    samples
        .checked_mul(size_of::<u32>())
        .and_then(|words| words.checked_add(decoder))
        .ok_or(ValidationError::ImageTooLarge.into())
}

/// What a serial decode keeps from one code-block to the next.
#[derive(Default)]
pub(crate) struct HtBlockDecodeContext {
    decoder: HtBlockDecoder,
    /// The block loaded last, but for its segments.
    block: HtBlockToDecode<'static>,
    /// Its segments, the cleanup segment first.
    segment_data: Vec<u8>,
    cleanup_length: usize,
    coefficients: Vec<u32>,
}

impl HtBlockDecodeContext {
    /// Reserve the memory for blocks of up to `width` by `height` with up to
    /// `segment_data_bytes` in their segments.
    pub(crate) fn prepare(
        &mut self,
        width: u32,
        height: u32,
        segment_data_bytes: usize,
    ) -> Result<()> {
        let samples = checked_decode_sample_count(width, height)?;
        self.coefficients.clear();
        try_reserve_decode_elements(&mut self.coefficients, samples)?;
        self.segment_data.clear();
        try_reserve_decode_elements(&mut self.segment_data, segment_data_bytes)?;
        self.decoder.plan(width, height)
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize> {
        let coefficients = self.coefficients.capacity().checked_mul(size_of::<u32>());
        coefficients
            .and_then(|bytes| bytes.checked_add(self.segment_data.capacity()))
            .and_then(|bytes| bytes.checked_add(self.decoder.charged_bytes()))
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    /// Gather the segments of `code_block`, the block to decode next. One
    /// without passes to decode needs none.
    pub(crate) fn load(
        &mut self,
        code_block: &CodeBlockRecord,
        band: HtBandParameters,
        records: &TileRecords<'_>,
    ) -> Result<()> {
        self.segment_data.clear();
        self.cleanup_length = 0;
        self.block = HtBlockToDecode {
            segments: HtCodeBlockSegments::default(),
            size: Dimensions {
                width: code_block.area.width(),
                height: code_block.area.height(),
            },
            zero_bit_planes: code_block.zero_bit_planes,
            magnitude_bit_planes: band.coded_bitplanes,
            pass_count: 0,
            vertically_causal: band.stripe_causal,
            damage_is_error: band.strict,
        };
        if has_decodable_passes(
            code_block.zero_bit_planes,
            band.coded_bitplanes,
            code_block.passes_to_decode,
            band.strict,
        )? {
            self.block.pass_count = code_block.passes_to_decode;
            self.cleanup_length = segments::gather(code_block, records, &mut self.segment_data)?;
        }
        Ok(())
    }

    /// Decode the loaded block to the words that [`Self::coefficient_rows`]
    /// gives.
    pub(crate) fn decode(&mut self, stats: &mut HtBlockDecodeStats, timed: bool) -> Result<()> {
        let block = with_segments(self.block, &self.segment_data, self.cleanup_length);
        let samples = checked_decode_sample_count(block.size.width, block.size.height)?;
        self.coefficients.truncate(samples);
        try_resize_decode_elements(&mut self.coefficients, samples, 0)?;
        self.decoder.decode_with_stats(
            &block,
            &mut self.coefficients,
            block.size.width as usize,
            stats,
            timed,
        )
    }

    /// Decode the loaded block straight to dequantized samples.
    pub(crate) fn decode_to_f32(
        &mut self,
        dequantization_step: f32,
        irreversible_midpoint: bool,
        output: &mut [f32],
        stride: usize,
        stats: &mut HtBlockDecodeStats,
    ) -> Result<()> {
        let block = with_segments(self.block, &self.segment_data, self.cleanup_length);
        if block.pass_count != 0 {
            stats.record_block(
                block.segments.cleanup.len(),
                block.segments.refinement.len(),
            );
        }
        self.decoder.decode_to_f32(
            &block,
            dequantization_step,
            irreversible_midpoint,
            output,
            stride,
        )
    }

    /// The rows of the block that [`Self::decode`] decoded last.
    pub(crate) fn coefficient_rows(&self) -> impl Iterator<Item = &[u32]> {
        self.coefficients
            .chunks_exact(self.block.size.width.max(1) as usize)
    }

    #[cfg(test)]
    pub(crate) fn coefficient_owner_for_test(&self) -> (*const u32, usize) {
        (self.coefficients.as_ptr(), self.coefficients.capacity())
    }
}

fn with_segments<'a>(
    block: HtBlockToDecode<'a>,
    data: &'a [u8],
    cleanup_length: usize,
) -> HtBlockToDecode<'a> {
    let (cleanup, refinement) = data.split_at(cleanup_length);
    HtBlockToDecode {
        segments: HtCodeBlockSegments {
            cleanup,
            refinement,
        },
        ..block
    }
}

/// What the code-blocks of a sub-band have in common.
#[derive(Clone, Copy)]
pub(crate) struct HtBandParameters {
    /// Bit-planes of the sub-band, with those of an ROI shift.
    pub(crate) coded_bitplanes: u8,
    pub(crate) stripe_causal: bool,
    pub(crate) strict: bool,
}

/// Counts and times of decoded code-blocks.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HtBlockDecodeStats {
    pub(crate) blocks: u128,
    pub(crate) refinement_blocks: u128,
    pub(crate) cleanup_bytes: u128,
    pub(crate) refinement_bytes: u128,
    pub(crate) ht_cleanup_us: u128,
    pub(crate) ht_sigprop_us: u128,
    pub(crate) ht_magref_us: u128,
}

impl HtBlockDecodeStats {
    fn record_block(&mut self, cleanup_bytes: usize, refinement_bytes: usize) {
        self.blocks += 1;
        self.cleanup_bytes += cleanup_bytes as u128;
        self.refinement_blocks += u128::from(refinement_bytes != 0);
        self.refinement_bytes += refinement_bytes as u128;
    }
}

/// A block whose cleanup pass is done, to run `SigProp` alone again and again.
pub(crate) struct HtSigPropBenchmarkState {
    decoder: HtBlockDecoder,
    refinement: Vec<u8>,
    cleaned: Vec<u32>,
    width: usize,
    height: usize,
    zero_bit_planes: u8,
    total_bitplanes: u8,
    stripe_causal: bool,
}

impl HtSigPropBenchmarkState {
    pub(crate) fn new(block: &HtBlockToDecode<'_>) -> Result<Self> {
        let checked = block.checked()?;
        if checked.passes < 2 || checked.refinement.is_empty() {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let mut refinement = Vec::new();
        try_reserve_decode_elements(&mut refinement, checked.refinement.len())?;
        refinement.extend_from_slice(checked.refinement);
        let mut cleaned = Vec::new();
        let samples = checked_decode_sample_count(block.size.width, block.size.height)?;
        try_resize_decode_elements(&mut cleaned, samples, 0)?;
        let mut decoder = HtBlockDecoder::new();
        decoder.decode_some_passes(block, 1, &mut cleaned, checked.width)?;
        Ok(Self {
            decoder,
            refinement,
            cleaned,
            width: checked.width,
            height: checked.height,
            zero_bit_planes: checked.missing,
            total_bitplanes: checked.bitplanes,
            stripe_causal: checked.vertically_causal,
        })
    }

    pub(crate) fn output_len(&self) -> usize {
        self.cleaned.len()
    }

    /// Write the samples that the `SigProp` pass adds to `output`, and zeros
    /// for all others.
    pub(crate) fn decode(&mut self, output: &mut [u32]) -> Result<()> {
        let Some(output) = output.get_mut(..self.cleaned.len()) else {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        };
        output.copy_from_slice(&self.cleaned);
        let block = ht::Block {
            width: self.width,
            height: self.height,
            bitplanes: self.total_bitplanes,
            missing: self.zero_bit_planes,
            passes: 2,
            cleanup: &[],
            refinement: &self.refinement,
            vertically_causal: self.stripe_causal,
        };
        self.decoder.refine(&block, output, self.width)?;
        // The pass leaves samples of the cleanup pass as they are.
        for (word, cleaned) in output.iter_mut().zip(&self.cleaned) {
            *word ^= cleaned;
        }
        Ok(())
    }
}

impl From<ht::Error> for DecodeError {
    fn from(error: ht::Error) -> Self {
        match error {
            ht::Error::OutOfMemory => DecodingError::HostAllocationFailed,
            _ => DecodingError::CodeBlockDecodeFailure,
        }
        .into()
    }
}
