// SPDX-License-Identifier: MIT OR Apache-2.0

//! Classic JPEG 2000 sub-band payload packing.

use super::super::{
    classic_style_flags, ClassicTier1Inputs, DirectTier1Mode, Error, J2kClassicCleanupBatchJob,
    J2kClassicSegment, PreparedClassicSubBand,
};

#[cfg(target_os = "macos")]
struct ClassicSubBandOwners {
    jobs: Vec<J2kClassicCleanupBatchJob>,
    coded_data: Vec<u8>,
    segments: Vec<J2kClassicSegment>,
}

#[cfg(target_os = "macos")]
pub(in crate::engine) fn prepare_classic_sub_band(
    job: &j2k_native::J2kOwnedSubBandPlan,
    tier1_prepare_mode: DirectTier1Mode,
) -> Result<PreparedClassicSubBand, Error> {
    let coded_len = crate::batch_allocation::checked_count_sum(
        job.jobs.iter().map(|block| block.data.len()),
        "classic J2K MetalDirect coded payload",
    )?;
    prepare_classic_sub_band_with_payloads(
        job,
        tier1_prepare_mode,
        coded_len,
        |block_index, coded_data| {
            let before = coded_data.len();
            coded_data.extend_from_slice(&job.jobs[block_index].data);
            Ok(coded_data.len() - before)
        },
    )
}

#[cfg(target_os = "macos")]
pub(super) fn prepare_classic_sub_band_with_payloads(
    job: &j2k_native::J2kOwnedSubBandPlan,
    tier1_prepare_mode: DirectTier1Mode,
    coded_len: usize,
    mut append_payload: impl FnMut(usize, &mut Vec<u8>) -> Result<usize, Error>,
) -> Result<PreparedClassicSubBand, Error> {
    let mut owners = allocate_classic_sub_band_owners(job, coded_len)?;
    for (block_index, block) in job.jobs.iter().enumerate() {
        append_classic_sub_band_job(
            &mut owners,
            block_index,
            block,
            job.width,
            job.irreversible_midpoint,
            &mut append_payload,
        )?;
    }
    if owners.coded_data.len() != coded_len {
        return Err(Error::MetalStateInvariant {
            state: "classic J2K MetalDirect prepared sub-band",
            reason: "appended payload bytes do not match the preflight allocation",
        });
    }
    let decoded_coefficients = crate::batch_allocation::checked_count_sum(
        owners
            .jobs
            .iter()
            .map(|job| job.width as usize * job.height as usize),
        "classic J2K MetalDirect decoded coefficient coverage",
    )?;
    let sub_band_coefficients = crate::batch_allocation::checked_count_product(
        job.width as usize,
        job.height as usize,
        "classic J2K MetalDirect sub-band coefficient coverage",
    )?;
    let zero_fill = decoded_coefficients != sub_band_coefficients
        || owners
            .jobs
            .iter()
            .any(|job| job.coded_len == 0 || job.number_of_coding_passes == 0);
    Ok(finish_classic_sub_band(
        job,
        tier1_prepare_mode,
        zero_fill,
        owners,
    ))
}

#[cfg(target_os = "macos")]
fn allocate_classic_sub_band_owners(
    job: &j2k_native::J2kOwnedSubBandPlan,
    coded_len: usize,
) -> Result<ClassicSubBandOwners, Error> {
    let segment_count = crate::batch_allocation::checked_count_sum(
        job.jobs.iter().map(|block| block.segments.len()),
        "classic J2K MetalDirect segment table",
    )?;
    let mut budget = crate::batch_allocation::BatchMetadataBudget::new(
        "classic J2K MetalDirect prepared sub-band",
    );
    Ok(ClassicSubBandOwners {
        jobs: budget.try_vec(job.jobs.len(), "classic J2K MetalDirect jobs")?,
        coded_data: budget.try_vec(coded_len, "classic J2K MetalDirect coded payload")?,
        segments: budget.try_vec(segment_count, "classic J2K MetalDirect segment table")?,
    })
}

#[cfg(target_os = "macos")]
fn append_classic_sub_band_job(
    owners: &mut ClassicSubBandOwners,
    block_index: usize,
    block: &j2k_native::J2kOwnedCodeBlockBatchJob,
    output_stride: u32,
    irreversible_midpoint: bool,
    append_payload: &mut impl FnMut(usize, &mut Vec<u8>) -> Result<usize, Error>,
) -> Result<(), Error> {
    let coded_offset = u32::try_from(owners.coded_data.len()).map_err(|_| Error::MetalKernel {
        message: "classic J2K MetalDirect coded payload exceeds u32".to_string(),
    })?;
    let block_coded_len = append_payload(block_index, &mut owners.coded_data)?;
    if block_coded_len == 0 {
        check_code_block_without_data(block)?;
    }
    let segment_offset = append_classic_segments(&mut owners.segments, block, coded_offset)?;
    owners.jobs.push(classic_cleanup_job(
        block,
        coded_offset,
        block_coded_len,
        segment_offset,
        output_stride,
        irreversible_midpoint,
    )?);
    Ok(())
}

#[cfg(target_os = "macos")]
fn append_classic_segments(
    segments: &mut Vec<J2kClassicSegment>,
    block: &j2k_native::J2kOwnedCodeBlockBatchJob,
    coded_offset: u32,
) -> Result<u32, Error> {
    let segment_offset = u32::try_from(segments.len()).map_err(|_| Error::MetalKernel {
        message: "classic J2K MetalDirect segment table exceeds u32".to_string(),
    })?;
    for segment in &block.segments {
        let data_offset = coded_offset
            .checked_add(segment.data_offset)
            .ok_or_else(|| Error::MetalKernel {
                message: "classic J2K MetalDirect segment offset overflow".to_string(),
            })?;
        segments.push(J2kClassicSegment {
            data_offset,
            data_length: segment.data_length,
            start_coding_pass: u32::from(segment.start_coding_pass),
            end_coding_pass: u32::from(segment.end_coding_pass),
            use_arithmetic: u32::from(segment.use_arithmetic),
        });
    }
    Ok(segment_offset)
}

/// Reject, as the CPU decode does, a code-block whose packet headers claim
/// more missing bit-planes than its sub-band codes, or more coding passes
/// than its remaining bit-planes hold. The CPU checks this before it reads
/// the block's data, so it rejects such a block even when the packet holds
/// no data for it; the kernels read a block without data as empty.
#[cfg(target_os = "macos")]
fn check_strict_code_block(block: &j2k_native::J2kOwnedCodeBlockBatchJob) -> Result<(), Error> {
    use j2k_native::{DecodeError, DecodingError};

    if !block.strict {
        return Ok(());
    }
    let rejected = |error| {
        Err(crate::error::native_decode_error(DecodeError::Decoding(
            error,
        )))
    };
    let coded_bitplanes = u32::from(block.total_bitplanes) + u32::from(block.roi_shift);
    let Some(bitplanes) = coded_bitplanes.checked_sub(u32::from(block.missing_bit_planes)) else {
        return rejected(DecodingError::InvalidBitplaneCount);
    };
    let max_coding_passes = if bitplanes == 0 {
        0
    } else {
        1 + 3 * (bitplanes - 1)
    };
    if u32::from(block.number_of_coding_passes) > max_coding_passes {
        return rejected(DecodingError::TooManyCodingPasses);
    }
    Ok(())
}

/// Check a code-block that claims coding passes but holds no data. The
/// kernels read such a block as empty. The CPU decodes its passes from an
/// empty segment, which fails where the block's style checks a termination
/// or a segmentation symbol. So decode the block here as the CPU does: its
/// error is the image's error, and coefficients other than zero, which the
/// kernels would not produce, leave the plan to another route.
#[cfg(target_os = "macos")]
fn check_code_block_without_data(
    block: &j2k_native::J2kOwnedCodeBlockBatchJob,
) -> Result<(), Error> {
    const MAX_SIDE: u32 = 64;
    if block.number_of_coding_passes == 0
        || block.width == 0
        || block.height == 0
        || block.width > MAX_SIDE
        || block.height > MAX_SIDE
    {
        return Ok(());
    }
    let mut coefficients = [0.0_f32; (MAX_SIDE * MAX_SIDE) as usize];
    let samples = &mut coefficients[..(block.width * block.height) as usize];
    j2k_native::decode_j2k_code_block_scalar(
        j2k_native::J2kCodeBlockDecodeJob {
            data: &[],
            segments: &block.segments,
            width: block.width,
            height: block.height,
            output_stride: block.width as usize,
            missing_bit_planes: block.missing_bit_planes,
            number_of_coding_passes: block.number_of_coding_passes,
            total_bitplanes: block.total_bitplanes,
            roi_shift: block.roi_shift,
            sub_band_type: block.sub_band_type,
            style: block.style,
            strict: block.strict,
            dequantization_step: block.dequantization_step,
        },
        samples,
    )
    .map_err(crate::error::native_decode_error)?;
    if samples.iter().any(|&coefficient| coefficient != 0.0) {
        return Err(Error::MetalDirectFallback {
            message: "a classic code-block without data decodes to coefficients".to_string(),
            reason: crate::MetalDirectFallbackReason::UnsupportedPlan,
        });
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn classic_cleanup_job(
    block: &j2k_native::J2kOwnedCodeBlockBatchJob,
    coded_offset: u32,
    block_coded_len: usize,
    segment_offset: u32,
    output_stride: u32,
    irreversible_midpoint: bool,
) -> Result<J2kClassicCleanupBatchJob, Error> {
    check_strict_code_block(block)?;
    Ok(J2kClassicCleanupBatchJob {
        coded_offset,
        coded_len: u32::try_from(block_coded_len).map_err(|_| Error::MetalKernel {
            message: "classic J2K MetalDirect coded payload exceeds u32".to_string(),
        })?,
        segment_offset,
        segment_count: u32::try_from(block.segments.len()).map_err(|_| Error::MetalKernel {
            message: "classic J2K MetalDirect segment count exceeds u32".to_string(),
        })?,
        width: block.width,
        height: block.height,
        output_stride,
        output_offset: block
            .output_y
            .checked_mul(output_stride)
            .and_then(|row| row.checked_add(block.output_x))
            .ok_or_else(|| Error::MetalKernel {
                message: "classic J2K MetalDirect output offset overflow".to_string(),
            })?,
        missing_msbs: u32::from(block.missing_bit_planes),
        total_bitplanes: u32::from(block.total_bitplanes),
        roi_shift: u32::from(block.roi_shift),
        number_of_coding_passes: u32::from(block.number_of_coding_passes),
        sub_band_type: match block.sub_band_type {
            j2k_native::J2kSubBandType::LowLow => 0,
            j2k_native::J2kSubBandType::HighLow => 1,
            j2k_native::J2kSubBandType::LowHigh => 2,
            j2k_native::J2kSubBandType::HighHigh => 3,
        },
        style_flags: classic_style_flags(block.style),
        strict: u32::from(block.strict),
        irreversible_midpoint: u32::from(irreversible_midpoint),
        dequantization_step: block.dequantization_step,
    })
}

#[cfg(target_os = "macos")]
fn finish_classic_sub_band(
    job: &j2k_native::J2kOwnedSubBandPlan,
    tier1_prepare_mode: DirectTier1Mode,
    zero_fill: bool,
    owners: ClassicSubBandOwners,
) -> PreparedClassicSubBand {
    PreparedClassicSubBand {
        band_id: job.band_id,
        origin: (0, 0),
        width: job.width,
        height: job.height,
        zero_fill,
        coded_data: owners.coded_data,
        jobs: owners.jobs,
        segments: owners.segments,
        tier1_inputs: ClassicTier1Inputs::new(tier1_prepare_mode),
    }
}

#[cfg(all(test, target_os = "macos"))]
mod strict_block_tests {
    use j2k_native::{
        DecodeError, DecodingError, J2kCodeBlockSegment, J2kCodeBlockStyle,
        J2kOwnedCodeBlockBatchJob, J2kSubBandType,
    };

    use super::{check_code_block_without_data, check_strict_code_block};
    use crate::Error;

    /// A 4x4 code-block of a 12-bit-plane sub-band that holds no data.
    fn block(
        missing_bit_planes: u8,
        number_of_coding_passes: u8,
        strict: bool,
        all_modes: bool,
    ) -> J2kOwnedCodeBlockBatchJob {
        J2kOwnedCodeBlockBatchJob {
            output_x: 0,
            output_y: 0,
            data: Vec::new(),
            segments: vec![J2kCodeBlockSegment {
                data_offset: 0,
                data_length: 0,
                start_coding_pass: 0,
                end_coding_pass: number_of_coding_passes,
                use_arithmetic: true,
            }],
            width: 4,
            height: 4,
            output_stride: 4,
            missing_bit_planes,
            number_of_coding_passes,
            total_bitplanes: 12,
            roi_shift: 0,
            sub_band_type: J2kSubBandType::LowLow,
            style: J2kCodeBlockStyle {
                selective_arithmetic_coding_bypass: all_modes,
                reset_context_probabilities: all_modes,
                termination_on_each_pass: all_modes,
                vertically_causal_context: all_modes,
                segmentation_symbols: all_modes,
            },
            strict,
            dequantization_step: 1.0,
        }
    }

    /// Whether `result` is the native decoder's `expected` error.
    fn is_native(result: &Result<(), Error>, expected: DecodingError) -> bool {
        matches!(
            result,
            Err(error @ Error::NativeDecode { .. })
                if error.to_string().ends_with(&DecodeError::Decoding(expected).to_string())
        )
    }

    /// A block may claim one cleanup pass and three passes for each further
    /// bit-plane it codes, and no more missing bit-planes than its sub-band
    /// has, as the CPU decode checks before it reads the block's data.
    #[test]
    fn strict_blocks_are_checked_as_the_cpu_checks_them() {
        // Ten bit-planes remain: 1 + 3 * 9 passes.
        assert!(check_strict_code_block(&block(2, 28, true, false)).is_ok());
        assert!(is_native(
            &check_strict_code_block(&block(2, 29, true, false)),
            DecodingError::TooManyCodingPasses
        ));
        // No bit-plane remains, so no pass does.
        assert!(check_strict_code_block(&block(12, 0, true, false)).is_ok());
        assert!(is_native(
            &check_strict_code_block(&block(12, 1, true, false)),
            DecodingError::TooManyCodingPasses
        ));
        assert!(is_native(
            &check_strict_code_block(&block(13, 0, true, false)),
            DecodingError::InvalidBitplaneCount
        ));
        // A lenient decode keeps what the kernels make of such a block.
        assert!(check_strict_code_block(&block(2, 29, false, false)).is_ok());
        assert!(check_strict_code_block(&block(13, 0, false, false)).is_ok());
    }

    /// A block that claims a pass but holds no data fails on the CPU where
    /// its style checks the pass's termination and segmentation symbol, so
    /// it fails here; a block that claims no pass is empty.
    #[test]
    fn a_block_with_passes_and_no_data_fails_as_it_does_on_the_cpu() {
        assert!(check_code_block_without_data(&block(6, 0, true, true)).is_ok());
        assert!(is_native(
            &check_code_block_without_data(&block(6, 1, true, true)),
            DecodingError::CodeBlockDecodeFailure
        ));
    }
}
