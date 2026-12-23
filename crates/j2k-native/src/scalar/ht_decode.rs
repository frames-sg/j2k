// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    add_roi_shift_to_bitplanes, checked_code_block_output_layout, HtCodeBlockDecodeJob,
    HtCodeBlockDecodePhaseLimit, Result, Vec,
};
use crate::j2c::ht_block_decode::{
    store_coefficient_row, HtBlockDecodeStats, HtBlockDecoder, HtBlockToDecode, HtCodeBlockSegments,
};
use crate::measures::Dimensions;
use crate::{checked_decode_sample_count, try_reserve_decode_elements};

/// Adapter scalar HTJ2K decoder helper for backend experimentation.
#[doc(hidden)]
pub fn decode_ht_code_block_scalar(
    job: HtCodeBlockDecodeJob<'_>,
    output: &mut [f32],
) -> Result<()> {
    let mut workspace = HtCodeBlockDecodeWorkspace::empty();
    decode_ht_code_block_scalar_with_workspace(job, output, &mut workspace)
}

/// Adapter scalar HTJ2K decoder helper that stops after the selected phase.
#[doc(hidden)]
pub fn decode_ht_code_block_scalar_until_phase(
    job: HtCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    phase_limit: HtCodeBlockDecodePhaseLimit,
) -> Result<()> {
    let most_passes = match phase_limit {
        HtCodeBlockDecodePhaseLimit::Cleanup => 1,
        HtCodeBlockDecodePhaseLimit::SignificancePropagation => 2,
        HtCodeBlockDecodePhaseLimit::MagnitudeRefinement => 3,
    };
    let mut workspace = HtCodeBlockDecodeWorkspace::empty();
    decode_through_words(
        &job,
        output,
        &mut workspace,
        false,
        |decoder, block, words, stride| {
            decoder.decode_some_passes(block, most_passes, words, stride)
        },
    )
}

/// Adapter reusable scalar HTJ2K decode workspace for backend experimentation.
#[derive(Debug, Default)]
#[doc(hidden)]
pub struct HtCodeBlockDecodeWorkspace {
    /// The decoded words of blocks that don't decode straight to samples.
    coefficients: Vec<u32>,
    decoder: HtBlockDecoder,
}

impl HtCodeBlockDecodeWorkspace {
    pub(crate) const fn empty() -> Self {
        Self {
            coefficients: Vec::new(),
            decoder: HtBlockDecoder::new(),
        }
    }

    /// Current coefficient buffer capacity retained by this workspace.
    #[must_use]
    pub fn coefficient_capacity(&self) -> usize {
        self.coefficients.capacity()
    }

    /// Reserve the memory for the words of blocks of up to `width` by
    /// `height`, and count what the decoder can allocate for them.
    pub(crate) fn prepare(&mut self, width: u32, height: u32) -> Result<()> {
        let samples = checked_decode_sample_count(width, height)?;
        try_reserve_decode_elements(&mut self.coefficients, samples)?;
        self.decoder.plan(width, height)
    }

    /// Allocate now what the decoder can need for blocks of up to `width` by
    /// `height`.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn allocate_decoder(&mut self, width: u32, height: u32) -> Result<()> {
        self.decoder.allocate(width, height)
    }

    /// The memory of this workspace, and what is planned for its decoder.
    pub(crate) fn allocated_bytes(&self) -> Result<usize> {
        let words = self.coefficients.capacity().checked_mul(size_of::<u32>());
        words
            .and_then(|bytes| bytes.checked_add(self.decoder.charged_bytes()))
            .ok_or(crate::ValidationError::ImageTooLarge.into())
    }
}

/// Adapter scalar HTJ2K timings for backend experimentation.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
#[doc(hidden)]
pub struct HtCodeBlockDecodeProfile {
    /// Number of decoded HT code blocks.
    pub blocks: u128,
    /// Number of decoded HT code blocks with refinement data.
    pub refinement_blocks: u128,
    /// Total cleanup segment bytes consumed by decoded HT code blocks.
    pub cleanup_bytes: u128,
    /// Total refinement segment bytes consumed by decoded HT code blocks.
    pub refinement_bytes: u128,
    /// Cleanup pass elapsed time in microseconds.
    pub cleanup_us: u128,
    /// Always 0: the decoder reads magnitudes and signs during the cleanup
    /// pass, so `cleanup_us` has their time.
    pub mag_sgn_us: u128,
    /// Always 0: the refinement passes collect the significant samples
    /// themselves, so `sigprop_us` and `magref_us` have that time.
    pub sigma_us: u128,
    /// Significance propagation phase elapsed time in microseconds.
    pub sigprop_us: u128,
    /// Magnitude refinement phase elapsed time in microseconds.
    pub magref_us: u128,
}

impl HtCodeBlockDecodeProfile {
    /// Create an empty profile accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn add_native_stats(&mut self, stats: HtBlockDecodeStats) {
        self.blocks += stats.blocks;
        self.refinement_blocks += stats.refinement_blocks;
        self.cleanup_bytes += stats.cleanup_bytes;
        self.refinement_bytes += stats.refinement_bytes;
        self.cleanup_us += stats.ht_cleanup_us;
        self.sigprop_us += stats.ht_sigprop_us;
        self.magref_us += stats.ht_magref_us;
    }
}

/// Adapter scalar HTJ2K decoder helper that reuses caller-owned scratch buffers.
#[doc(hidden)]
pub fn decode_ht_code_block_scalar_with_workspace(
    job: HtCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut HtCodeBlockDecodeWorkspace,
) -> Result<()> {
    decode_job(&job, output, workspace, false)
}

/// Adapter scalar HTJ2K decoder helper using irreversible midpoint reconstruction.
#[doc(hidden)]
pub fn decode_ht_code_block_scalar_with_workspace_midpoint(
    job: HtCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut HtCodeBlockDecodeWorkspace,
) -> Result<()> {
    decode_job(&job, output, workspace, true)
}

/// Adapter scalar HTJ2K decoder helper that reuses scratch and records phase timings.
#[doc(hidden)]
pub fn decode_ht_code_block_scalar_with_workspace_profiled(
    job: HtCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut HtCodeBlockDecodeWorkspace,
    profile: &mut HtCodeBlockDecodeProfile,
) -> Result<()> {
    decode_job_profiled(&job, output, workspace, profile, false)
}

/// Adapter scalar HTJ2K decoder helper using irreversible midpoint
/// reconstruction while recording phase timings.
#[doc(hidden)]
pub fn decode_ht_code_block_scalar_with_workspace_midpoint_profiled(
    job: HtCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut HtCodeBlockDecodeWorkspace,
    profile: &mut HtCodeBlockDecodeProfile,
) -> Result<()> {
    decode_job_profiled(&job, output, workspace, profile, true)
}

/// Decode a block. After an error `output` is as it was.
fn decode_job(
    job: &HtCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut HtCodeBlockDecodeWorkspace,
    irreversible_midpoint: bool,
) -> Result<()> {
    decode_through_words(
        job,
        output,
        workspace,
        irreversible_midpoint,
        HtBlockDecoder::decode,
    )
}

/// Decode a block straight to samples, unless an ROI shift has to be undone
/// first. After an error `output` can have parts of the block.
#[cfg(any(feature = "parallel", test))]
pub(crate) fn decode_ht_code_block_to_f32(
    job: &HtCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut HtCodeBlockDecodeWorkspace,
    irreversible_midpoint: bool,
) -> Result<()> {
    if job.roi_shift != 0 {
        return decode_job(job, output, workspace, irreversible_midpoint);
    }
    checked_code_block_output_layout(job.width, job.height, job.output_stride, output.len())?;
    workspace.decoder.decode_to_f32(
        &block(job)?,
        job.dequantization_step,
        irreversible_midpoint,
        output,
        job.output_stride,
    )
}

fn decode_job_profiled(
    job: &HtCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut HtCodeBlockDecodeWorkspace,
    profile: &mut HtCodeBlockDecodeProfile,
    irreversible_midpoint: bool,
) -> Result<()> {
    let mut stats = HtBlockDecodeStats::default();
    decode_through_words(
        job,
        output,
        workspace,
        irreversible_midpoint,
        |decoder, block, words, stride| {
            decoder.decode_with_stats(block, words, stride, &mut stats, true)
        },
    )?;
    profile.add_native_stats(stats);
    Ok(())
}

/// Decode a block to words with `decode`, and turn these into samples.
fn decode_through_words(
    job: &HtCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut HtCodeBlockDecodeWorkspace,
    irreversible_midpoint: bool,
    decode: impl FnOnce(&mut HtBlockDecoder, &HtBlockToDecode<'_>, &mut [u32], usize) -> Result<()>,
) -> Result<()> {
    checked_code_block_output_layout(job.width, job.height, job.output_stride, output.len())?;
    let block = block(job)?;
    let samples = checked_decode_sample_count(job.width, job.height)?;
    let HtCodeBlockDecodeWorkspace {
        coefficients,
        decoder,
    } = workspace;
    coefficients.clear();
    try_reserve_decode_elements(coefficients, samples)?;
    coefficients.resize(samples, 0);
    let width = job.width as usize;
    decode(decoder, &block, coefficients, width)?;
    for (index, words) in coefficients.chunks_exact(width.max(1)).enumerate() {
        store_coefficient_row(
            words,
            &mut output[index * job.output_stride..][..width],
            block.magnitude_bit_planes,
            job.roi_shift,
            irreversible_midpoint,
            job.dequantization_step,
        );
    }
    Ok(())
}

fn block<'a>(job: &HtCodeBlockDecodeJob<'a>) -> Result<HtBlockToDecode<'a>> {
    Ok(HtBlockToDecode {
        segments: HtCodeBlockSegments::from_combined_payload(
            job.data,
            job.cleanup_length,
            job.refinement_length,
        )?,
        size: Dimensions {
            width: job.width,
            height: job.height,
        },
        zero_bit_planes: job.missing_bit_planes,
        magnitude_bit_planes: add_roi_shift_to_bitplanes(job.num_bitplanes, job.roi_shift, 31)?,
        pass_count: job.number_of_coding_passes,
        vertically_causal: job.stripe_causal,
        damage_is_error: job.strict,
    })
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::{
        decode_ht_code_block_scalar_with_workspace,
        decode_ht_code_block_scalar_with_workspace_midpoint, decode_ht_code_block_to_f32,
        HtCodeBlockDecodeJob, HtCodeBlockDecodeWorkspace,
    };
    use crate::{encode_ht_code_block_scalar_with_passes, EncodedHtJ2kCodeBlock};

    #[test]
    fn a_prepared_workspace_does_not_grow() {
        let mut workspace = HtCodeBlockDecodeWorkspace::default();
        workspace.prepare(64, 64).expect("workspace reservation");
        let reserved = workspace.allocated_bytes().expect("workspace bytes");
        assert_eq!(
            reserved,
            crate::j2c::ht_block_decode::ht_decode_workspace_bytes(64, 64).expect("planned bytes")
        );

        let samples: Vec<i32> = (0..64 * 64).map(|index| index % 201 - 100).collect();
        let encoded =
            encode_ht_code_block_scalar_with_passes(&samples, 64, 64, 8, 3).expect("encode");
        let mut output = vec![0.0; 64 * 64];
        for roi_shift in [0, 3] {
            let job = HtCodeBlockDecodeJob {
                roi_shift,
                num_bitplanes: 8 - roi_shift,
                ..job(&encoded, 64, 64, 64)
            };
            decode_ht_code_block_to_f32(&job, &mut output, &mut workspace, true).expect("decode");
            assert_eq!(
                workspace.allocated_bytes().expect("workspace bytes"),
                reserved
            );
        }
    }

    fn job(
        encoded: &EncodedHtJ2kCodeBlock,
        width: u32,
        height: u32,
        output_stride: usize,
    ) -> HtCodeBlockDecodeJob<'_> {
        HtCodeBlockDecodeJob {
            data: &encoded.data,
            cleanup_length: encoded.cleanup_length,
            refinement_length: encoded.refinement_length,
            width,
            height,
            output_stride,
            missing_bit_planes: encoded.num_zero_bitplanes,
            number_of_coding_passes: encoded.num_coding_passes,
            num_bitplanes: 8,
            roi_shift: 0,
            stripe_causal: false,
            strict: true,
            dequantization_step: 0.375,
        }
    }

    fn bits(samples: &[f32]) -> Vec<u32> {
        samples.iter().map(|sample| sample.to_bits()).collect()
    }

    /// Decoding straight to samples gives the samples that decoding to words
    /// first gives, and leaves everything between the rows alone.
    #[test]
    fn direct_output_matches_the_output_through_words() {
        let (width, height) = (8_u32, 5_u32);
        let stride = 11;
        let output_len = stride * (height as usize - 1) + width as usize + 7;
        let sentinel = f32::from_bits(0x7FC0_1234);
        for bitplanes in 1_u8..=31 {
            let limit = 1_i64 << bitplanes;
            let samples: Vec<i32> = (0..i64::from(width * height))
                .map(|index| {
                    let magnitude = if index == 0 {
                        limit - 1
                    } else {
                        (index * 104_729 + 17) % limit
                    };
                    let sample = if index % 2 == 0 {
                        magnitude
                    } else {
                        -magnitude
                    };
                    i32::try_from(sample).expect("sample fits i32")
                })
                .collect();
            for passes in 1..=if bitplanes > 1 { 3 } else { 1 } {
                let encoded = encode_ht_code_block_scalar_with_passes(
                    &samples, width, height, bitplanes, passes,
                )
                .expect("encode");
                let job = HtCodeBlockDecodeJob {
                    num_bitplanes: bitplanes,
                    ..job(&encoded, width, height, stride)
                };
                for midpoint in [false, true] {
                    let mut workspace = HtCodeBlockDecodeWorkspace::default();
                    let mut expected = vec![sentinel; output_len];
                    let mut actual = expected.clone();
                    let through_words = if midpoint {
                        decode_ht_code_block_scalar_with_workspace_midpoint
                    } else {
                        decode_ht_code_block_scalar_with_workspace
                    };
                    through_words(job, &mut expected, &mut workspace).expect("through words");
                    decode_ht_code_block_to_f32(&job, &mut actual, &mut workspace, midpoint)
                        .expect("direct");
                    assert_eq!(
                        bits(&actual),
                        bits(&expected),
                        "{bitplanes} bit-planes, {passes} passes, midpoint {midpoint}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_damaged_block_leaves_the_output_alone() {
        let samples: Vec<i32> = (0..8 * 4).map(|index| index % 31 - 15).collect();
        let mut encoded =
            encode_ht_code_block_scalar_with_passes(&samples, 8, 4, 8, 1).expect("encode");
        // A suffix length that is longer than the segment.
        let [.., before_last, last] = &mut encoded.data[..] else {
            panic!("a cleanup segment has at least two bytes");
        };
        (*before_last, *last) = (*before_last | 0x0F, 0xFF);
        let job = job(&encoded, 8, 4, 8);
        let failure = crate::DecodeError::Decoding(crate::DecodingError::CodeBlockDecodeFailure);
        let mut workspace = HtCodeBlockDecodeWorkspace::default();
        let mut output = [7.0; 32];
        let error = decode_ht_code_block_scalar_with_workspace(job, &mut output, &mut workspace)
            .expect_err("the suffix length is invalid");
        assert_eq!(error, failure);
        assert_eq!(bits(&output), bits(&[7.0; 32]));

        // Decoding directly may write to the block, but not around it.
        let mut guarded = [7.0; 32 + 10];
        decode_ht_code_block_to_f32(&job, &mut guarded[5..37], &mut workspace, false)
            .expect_err("the suffix length is invalid");
        assert_eq!(bits(&guarded[..5]), bits(&[7.0; 5]));
        assert_eq!(bits(&guarded[37..]), bits(&[7.0; 5]));
    }
}
