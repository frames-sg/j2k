// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(target_os = "macos")]
use crate::engine as compute;
#[cfg(target_os = "macos")]
use j2k_native::DecodingError;
use j2k_native::{
    decode_ht_code_block_scalar, HtCodeBlockDecodeJob, HtCodeBlockDecoder, HtSubBandDecodeJob,
    Result,
};

#[derive(Default)]
pub(crate) struct MetalHtBlockDecoder {
    blocks_decoded: usize,
    #[cfg(target_os = "macos")]
    kernel_dispatches: usize,
    #[cfg(target_os = "macos")]
    sub_band_batches: usize,
    #[cfg(target_os = "macos")]
    batched_kernel_dispatches: usize,
}

impl MetalHtBlockDecoder {
    #[cfg(test)]
    pub(crate) fn blocks_decoded(&self) -> usize {
        self.blocks_decoded
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn kernel_dispatches(&self) -> usize {
        self.kernel_dispatches
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn sub_band_batches(&self) -> usize {
        self.sub_band_batches
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn batched_kernel_dispatches(&self) -> usize {
        self.batched_kernel_dispatches
    }
}

impl HtCodeBlockDecoder for MetalHtBlockDecoder {
    fn decode_sub_band(&mut self, job: HtSubBandDecodeJob<'_>, output: &mut [f32]) -> Result<bool> {
        self.decode_sub_band_with_midpoint(job, output, false)
    }

    fn decode_sub_band_with_midpoint(
        &mut self,
        job: HtSubBandDecodeJob<'_>,
        output: &mut [f32],
        irreversible_midpoint: bool,
    ) -> Result<bool> {
        #[cfg(target_os = "macos")]
        if job.jobs.len() > 1
            && job
                .jobs
                .iter()
                .all(|job| supports_metal_ht_kernel(&job.code_block))
        {
            compute::decode_ht_cleanup_sub_band(job, output, irreversible_midpoint)
                .map_err(metal_ht_sub_band_decode_error)?;
            self.sub_band_batches = self.sub_band_batches.saturating_add(1);
            self.batched_kernel_dispatches = self.batched_kernel_dispatches.saturating_add(1);
            return Ok(true);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (job, output, irreversible_midpoint);

        Ok(false)
    }

    fn decode_code_block(
        &mut self,
        job: HtCodeBlockDecodeJob<'_>,
        output: &mut [f32],
    ) -> Result<()> {
        self.decode_code_block_with_midpoint(job, output, false)
    }

    fn decode_code_block_with_midpoint(
        &mut self,
        job: HtCodeBlockDecodeJob<'_>,
        output: &mut [f32],
        irreversible_midpoint: bool,
    ) -> Result<()> {
        self.blocks_decoded = self.blocks_decoded.saturating_add(1);
        #[cfg(target_os = "macos")]
        if supports_metal_ht_kernel(&job) {
            compute::decode_ht_cleanup_code_block(job, output, irreversible_midpoint)
                .map_err(metal_ht_code_block_decode_error)?;
            self.kernel_dispatches = self.kernel_dispatches.saturating_add(1);
            return Ok(());
        }
        if irreversible_midpoint {
            j2k_native::decode_ht_code_block_scalar_with_workspace_midpoint(
                job,
                output,
                &mut j2k_native::HtCodeBlockDecodeWorkspace::default(),
            )
        } else {
            decode_ht_code_block_scalar(job, output)
        }
    }
}

#[cfg(target_os = "macos")]
fn metal_ht_sub_band_decode_error(_error: crate::Error) -> j2k_native::DecodeError {
    DecodingError::CodeBlockDecodeFailureWithContext("Metal HT sub-band decode kernel failed")
        .into()
}

#[cfg(target_os = "macos")]
fn metal_ht_code_block_decode_error(_error: crate::Error) -> j2k_native::DecodeError {
    DecodingError::CodeBlockDecodeFailureWithContext("Metal HT code-block decode kernel failed")
        .into()
}

#[cfg(target_os = "macos")]
fn supports_metal_ht_kernel(job: &HtCodeBlockDecodeJob<'_>) -> bool {
    if job.width == 0 || job.height == 0 {
        return false;
    }
    if !supports_metal_ht_geometry(job.width, job.height) {
        return false;
    }
    if job.num_bitplanes == 0
        || job
            .num_bitplanes
            .checked_add(job.roi_shift)
            .is_none_or(|coded_bitplanes| coded_bitplanes > 31)
        || job.missing_bit_planes > 30
    {
        return false;
    }
    if job.number_of_coding_passes == 0 || job.number_of_coding_passes > 3 {
        return false;
    }
    let Ok(cleanup_len) = usize::try_from(job.cleanup_length) else {
        return false;
    };
    let Ok(refinement_len) = usize::try_from(job.refinement_length) else {
        return false;
    };
    if cleanup_len
        .checked_add(refinement_len)
        .is_none_or(|len| len != job.data.len())
    {
        return false;
    }
    if job.output_stride < job.width as usize {
        return false;
    }

    true
}

#[cfg(target_os = "macos")]
pub(crate) fn supports_metal_ht_geometry(width: u32, height: u32) -> bool {
    const MAX_WIDTH: u32 = 256;
    const MAX_HEIGHT: u32 = 256;
    const MAX_COEFFICIENTS: u32 = 4096;
    const MAX_SSTR: u32 = 264;
    // The decode kernels size their symbol scratch from the same owner.
    const HT_MAX_SCRATCH_U64: u64 = j2k_codec_math::htj2k::HT_MAX_SCRATCH as u64;
    const MAX_VN: u32 = 130;
    const MAX_MSTR: u32 = 72;
    const MAX_SIGMA: u32 = 528;
    const MAX_PREV_ROW_SIG: u32 = 72;

    if width > MAX_WIDTH || height > MAX_HEIGHT {
        return false;
    }
    if width
        .checked_mul(height)
        .is_none_or(|area| area > MAX_COEFFICIENTS)
    {
        return false;
    }

    let quad_rows = height.div_ceil(2);
    let sstr = (width + 9) & !7;
    if sstr > MAX_SSTR
        || sstr
            .checked_mul(quad_rows + 1)
            .is_none_or(|scratch| u64::from(scratch) > HT_MAX_SCRATCH_U64)
    {
        return false;
    }

    let vn_width = width.div_ceil(2) + 2;
    if vn_width > MAX_VN {
        return false;
    }

    let sigma_rows = height.div_ceil(4) + 1;
    let mstr = (width.div_ceil(4) + 9) & !7;
    if mstr > MAX_MSTR
        || sigma_rows
            .checked_mul(mstr)
            .is_none_or(|sigma| sigma > MAX_SIGMA)
    {
        return false;
    }

    let prev_row_len = width.div_ceil(4) + 8;
    prev_row_len <= MAX_PREV_ROW_SIG
}

#[cfg(test)]
mod tests {
    use super::MetalHtBlockDecoder;
    #[cfg(target_os = "macos")]
    use crate::engine as compute;
    #[cfg(target_os = "macos")]
    use j2k_native::{
        decode_ht_code_block_scalar, HtCodeBlockBatchJob, HtCodeBlockDecodeJob, HtCodeBlockDecoder,
        HtSubBandDecodeJob,
    };
    use j2k_native::{
        encode_htj2k, ColorSpace, DecodeSettings, DecoderContext, EncodeOptions, Image,
    };

    #[cfg(target_os = "macos")]
    fn should_run_metal_runtime() -> bool {
        j2k_test_support::metal_runtime_gate(module_path!())
    }

    #[cfg(target_os = "macos")]
    #[derive(Clone)]
    struct OwnedHtJob {
        data: Vec<u8>,
        cleanup_length: u32,
        refinement_length: u32,
        width: u32,
        height: u32,
        output_stride: usize,
        missing_bit_planes: u8,
        number_of_coding_passes: u8,
        num_bitplanes: u8,
        roi_shift: u8,
        stripe_causal: bool,
        strict: bool,
        dequantization_step: f32,
    }

    #[cfg(target_os = "macos")]
    impl OwnedHtJob {
        fn as_job(&self) -> HtCodeBlockDecodeJob<'_> {
            HtCodeBlockDecodeJob {
                data: &self.data,
                cleanup_length: self.cleanup_length,
                refinement_length: self.refinement_length,
                width: self.width,
                height: self.height,
                output_stride: self.output_stride,
                missing_bit_planes: self.missing_bit_planes,
                number_of_coding_passes: self.number_of_coding_passes,
                num_bitplanes: self.num_bitplanes,
                roi_shift: self.roi_shift,
                stripe_causal: self.stripe_causal,
                strict: self.strict,
                dequantization_step: self.dequantization_step,
            }
        }

        fn output_len(&self) -> usize {
            self.output_stride * self.height as usize
        }
    }

    #[cfg(target_os = "macos")]
    #[derive(Default)]
    struct CaptureFirstHtJob {
        first: Option<OwnedHtJob>,
    }

    #[cfg(target_os = "macos")]
    impl HtCodeBlockDecoder for CaptureFirstHtJob {
        fn decode_code_block(
            &mut self,
            job: HtCodeBlockDecodeJob<'_>,
            output: &mut [f32],
        ) -> j2k_native::Result<()> {
            if self.first.is_none() {
                self.first = Some(OwnedHtJob {
                    data: job.data.to_vec(),
                    cleanup_length: job.cleanup_length,
                    refinement_length: job.refinement_length,
                    width: job.width,
                    height: job.height,
                    output_stride: job.output_stride,
                    missing_bit_planes: job.missing_bit_planes,
                    number_of_coding_passes: job.number_of_coding_passes,
                    num_bitplanes: job.num_bitplanes,
                    roi_shift: job.roi_shift,
                    stripe_causal: job.stripe_causal,
                    strict: job.strict,
                    dequantization_step: job.dequantization_step,
                });
            }

            decode_ht_code_block_scalar(job, output)
        }
    }

    fn fixture_ht_gray8() -> Vec<u8> {
        let pixels: Vec<u8> = (0..16).collect();
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 1,
            ..EncodeOptions::default()
        };
        encode_htj2k(&pixels, 4, 4, 1, 8, false, &options).expect("encode ht gray8")
    }

    fn fixture_ht_gray8_multi_block() -> Vec<u8> {
        let pixels: Vec<u8> = (0..64).collect();
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 0,
            code_block_width_exp: 0,
            code_block_height_exp: 0,
            ..EncodeOptions::default()
        };
        encode_htj2k(&pixels, 8, 8, 1, 8, false, &options).expect("encode multi-block ht gray8")
    }

    fn fixture_ht_gray8_wide_code_block() -> Vec<u8> {
        let width = 128u32;
        let height = 32u32;
        let pixels: Vec<u8> = (0..(width * height))
            .map(|idx| ((idx * 17 + idx / 7) & 0xFF) as u8)
            .collect();
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 0,
            code_block_width_exp: 5,
            code_block_height_exp: 3,
            ..EncodeOptions::default()
        };
        encode_htj2k(&pixels, width, height, 1, 8, false, &options)
            .expect("encode wide-code-block ht gray8")
    }

    fn fixture_ht_gray8_very_wide_code_block() -> Vec<u8> {
        let width = 256u32;
        let height = 16u32;
        let pixels: Vec<u8> = (0..(width * height))
            .map(|idx| ((idx * 13 + idx / 5) & 0xFF) as u8)
            .collect();
        let options = EncodeOptions {
            reversible: true,
            num_decomposition_levels: 0,
            code_block_width_exp: 6,
            code_block_height_exp: 2,
            ..EncodeOptions::default()
        };
        encode_htj2k(&pixels, width, height, 1, 8, false, &options)
            .expect("encode very-wide-code-block ht gray8")
    }

    #[cfg(target_os = "macos")]
    fn synthetic_refinement_job(number_of_coding_passes: u8) -> OwnedHtJob {
        let bytes = fixture_ht_gray8();
        let image = Image::new(&bytes, &DecodeSettings::default()).expect("image");
        let mut context = DecoderContext::default();
        let mut capture = CaptureFirstHtJob::default();
        image
            .decode_components_with_ht_decoder(&mut context, &mut capture)
            .expect("capture cleanup job");

        let mut job = capture.first.expect("captured cleanup job");
        job.missing_bit_planes = job
            .missing_bit_planes
            .checked_sub(1)
            .expect("synthetic refinement job needs a second actual bitplane");
        job.data.push(0);
        job.refinement_length = 1;
        job.number_of_coding_passes = number_of_coding_passes;
        job
    }

    #[test]
    fn metal_ht_decoder_matches_native_decode() {
        #[cfg(target_os = "macos")]
        if !should_run_metal_runtime() {
            return;
        }

        let bytes = fixture_ht_gray8();
        let image = Image::new(&bytes, &DecodeSettings::default()).expect("image");

        let mut baseline_context = DecoderContext::default();
        let baseline = image
            .decode_components_with_context(&mut baseline_context)
            .expect("baseline decode");

        let mut hooked_context = DecoderContext::default();
        let mut decoder = MetalHtBlockDecoder::default();
        let hooked = image
            .decode_components_with_ht_decoder(&mut hooked_context, &mut decoder)
            .expect("hooked decode");

        assert!(
            decoder.blocks_decoded() > 0,
            "HT codeblock hook must be used"
        );
        #[cfg(target_os = "macos")]
        assert!(
            decoder.kernel_dispatches() > 0,
            "cleanup-only HTJ2K fixture must execute the Metal kernel"
        );
        assert_eq!(hooked.dimensions(), baseline.dimensions());
        assert!(matches!(hooked.color_space(), ColorSpace::Gray));
        assert_eq!(
            core::mem::discriminant(hooked.color_space()),
            core::mem::discriminant(baseline.color_space())
        );
        assert_eq!(hooked.has_alpha(), baseline.has_alpha());
        assert_eq!(hooked.planes().len(), baseline.planes().len());

        for (hooked_plane, baseline_plane) in hooked.planes().iter().zip(baseline.planes()) {
            assert_eq!(hooked_plane.bit_depth(), baseline_plane.bit_depth());
            assert_eq!(hooked_plane.samples(), baseline_plane.samples());
        }
    }

    #[test]
    fn metal_ht_decoder_batches_multi_block_subbands() {
        #[cfg(target_os = "macos")]
        if !should_run_metal_runtime() {
            return;
        }

        let bytes = fixture_ht_gray8_multi_block();
        let image = Image::new(&bytes, &DecodeSettings::default()).expect("image");

        let mut baseline_context = DecoderContext::default();
        let baseline = image
            .decode_components_with_context(&mut baseline_context)
            .expect("baseline decode");

        let mut hooked_context = DecoderContext::default();
        let mut decoder = MetalHtBlockDecoder::default();
        let hooked = image
            .decode_components_with_ht_decoder(&mut hooked_context, &mut decoder)
            .expect("hooked decode");

        #[cfg(target_os = "macos")]
        assert!(
            decoder.sub_band_batches() > 0,
            "multi-block HTJ2K fixture must exercise the batched Metal path"
        );
        #[cfg(target_os = "macos")]
        assert_eq!(
            decoder.batched_kernel_dispatches(),
            1,
            "multi-block HTJ2K fixture must complete in one batched Metal dispatch"
        );
        assert_eq!(hooked.dimensions(), baseline.dimensions());
        assert_eq!(hooked.planes().len(), baseline.planes().len());
        for (hooked_plane, baseline_plane) in hooked.planes().iter().zip(baseline.planes()) {
            assert_eq!(hooked_plane.samples(), baseline_plane.samples());
        }
    }

    #[test]
    fn metal_ht_decoder_handles_wide_code_blocks() {
        #[cfg(target_os = "macos")]
        if !should_run_metal_runtime() {
            return;
        }

        let bytes = fixture_ht_gray8_wide_code_block();
        let image = Image::new(&bytes, &DecodeSettings::default()).expect("image");

        let mut baseline_context = DecoderContext::default();
        let baseline = image
            .decode_components_with_context(&mut baseline_context)
            .expect("baseline decode");

        let mut hooked_context = DecoderContext::default();
        let mut decoder = MetalHtBlockDecoder::default();
        let hooked = image
            .decode_components_with_ht_decoder(&mut hooked_context, &mut decoder)
            .expect("hooked decode");

        assert_eq!(hooked.dimensions(), baseline.dimensions());
        assert_eq!(hooked.planes().len(), baseline.planes().len());
        for (hooked_plane, baseline_plane) in hooked.planes().iter().zip(baseline.planes()) {
            assert_eq!(hooked_plane.samples(), baseline_plane.samples());
        }
        #[cfg(target_os = "macos")]
        assert!(
            decoder.kernel_dispatches() > 0 || decoder.sub_band_batches() > 0,
            "valid wide HTJ2K code-blocks should stay on the Metal decode path"
        );
    }

    #[test]
    fn metal_ht_decoder_handles_very_wide_code_blocks() {
        #[cfg(target_os = "macos")]
        if !should_run_metal_runtime() {
            return;
        }

        let bytes = fixture_ht_gray8_very_wide_code_block();
        let image = Image::new(&bytes, &DecodeSettings::default()).expect("image");

        let mut baseline_context = DecoderContext::default();
        let baseline = image
            .decode_components_with_context(&mut baseline_context)
            .expect("baseline decode");

        let mut hooked_context = DecoderContext::default();
        let mut decoder = MetalHtBlockDecoder::default();
        let hooked = image
            .decode_components_with_ht_decoder(&mut hooked_context, &mut decoder)
            .expect("hooked decode");

        assert_eq!(hooked.dimensions(), baseline.dimensions());
        assert_eq!(hooked.planes().len(), baseline.planes().len());
        for (hooked_plane, baseline_plane) in hooked.planes().iter().zip(baseline.planes()) {
            assert_eq!(hooked_plane.samples(), baseline_plane.samples());
        }
        #[cfg(target_os = "macos")]
        assert!(
            decoder.kernel_dispatches() > 0 || decoder.sub_band_batches() > 0,
            "valid 256x16 HTJ2K code-blocks should stay on the Metal decode path"
        );
    }

    /// A 1x3 block from a damaged codestream whose cleanup pass marks a
    /// sample of the column past the block edge significant. The magnitude
    /// refinement pass takes that sample's bit, as the CPU does, but must not
    /// write it: in a one-wide block it lands on the next row's sample.
    #[cfg(target_os = "macos")]
    #[test]
    fn metal_ht_refinement_leaves_samples_past_the_block_edge_unwritten() {
        if !should_run_metal_runtime() {
            return;
        }

        let job = OwnedHtJob {
            data: vec![0x42, 0x02, 0xf8, 0x07, 0xf1, 0x9a, 0x35, 0x00, 0x03],
            cleanup_length: 8,
            refinement_length: 1,
            width: 1,
            height: 3,
            output_stride: 1,
            missing_bit_planes: 13,
            number_of_coding_passes: 3,
            num_bitplanes: 15,
            roi_shift: 0,
            stripe_causal: false,
            strict: true,
            dequantization_step: 1.0,
        };
        for irreversible_midpoint in [false, true] {
            let mut expected = vec![0.0f32; job.output_len()];
            if irreversible_midpoint {
                j2k_native::decode_ht_code_block_scalar_with_workspace_midpoint(
                    job.as_job(),
                    &mut expected,
                    &mut j2k_native::HtCodeBlockDecodeWorkspace::default(),
                )
            } else {
                decode_ht_code_block_scalar(job.as_job(), &mut expected)
            }
            .expect("scalar decode");
            let mut actual = vec![13_579.0f32; job.output_len()];
            compute::decode_ht_cleanup_code_block(job.as_job(), &mut actual, irreversible_midpoint)
                .expect("Metal decode");
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "irreversible midpoint {irreversible_midpoint}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_ht_kernel_matches_scalar_for_synthetic_refinement_job() {
        if !should_run_metal_runtime() {
            return;
        }

        let job = synthetic_refinement_job(3);
        assert!(
            super::supports_metal_ht_kernel(&job.as_job()),
            "synthetic refinement job must stay on the Metal kernel path"
        );

        let mut expected = vec![0.0f32; job.output_len()];
        decode_ht_code_block_scalar(job.as_job(), &mut expected).expect("scalar decode");

        let mut actual = vec![13_579.0f32; job.output_len()];
        compute::decode_ht_cleanup_code_block(job.as_job(), &mut actual, false)
            .expect("metal decode");

        assert_eq!(actual, expected);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_ht_subband_mixed_cleanup_and_refinement_matches_scalar() {
        if !should_run_metal_runtime() {
            return;
        }

        let refinement = synthetic_refinement_job(3);
        let mut cleanup = refinement.clone();
        cleanup.data.truncate(cleanup.cleanup_length as usize);
        cleanup.refinement_length = 0;
        cleanup.missing_bit_planes = cleanup
            .missing_bit_planes
            .checked_add(1)
            .expect("cleanup missing-bitplane count fits u8");
        cleanup.number_of_coding_passes = 1;

        let width = cleanup.width + refinement.width;
        let height = cleanup.height.max(refinement.height);
        let output_len = width as usize * height as usize;
        let cleanup_job = HtCodeBlockDecodeJob {
            output_stride: width as usize,
            ..cleanup.as_job()
        };
        let refinement_job = HtCodeBlockDecodeJob {
            output_stride: width as usize,
            ..refinement.as_job()
        };
        let jobs = [
            HtCodeBlockBatchJob {
                output_x: 0,
                output_y: 0,
                code_block: cleanup_job,
            },
            HtCodeBlockBatchJob {
                output_x: cleanup.width,
                output_y: 0,
                code_block: refinement_job,
            },
        ];

        let mut expected = vec![0.0f32; output_len];
        decode_ht_code_block_scalar(cleanup_job, &mut expected).expect("scalar cleanup decode");
        decode_ht_code_block_scalar(refinement_job, &mut expected[cleanup.width as usize..])
            .expect("scalar refinement decode");

        let mut actual = vec![13_579.0f32; output_len];
        compute::decode_ht_cleanup_sub_band(
            HtSubBandDecodeJob {
                width,
                height,
                jobs: &jobs,
            },
            &mut actual,
            false,
        )
        .expect("mixed Metal sub-band decode");

        assert_eq!(actual, expected);
    }
}
