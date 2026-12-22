// SPDX-License-Identifier: MIT OR Apache-2.0

//! A CPU stand-in for a GPU 9/7 transform accelerator.

use j2k_native::encode_ht_code_block_scalar;
use j2k_transcode::{
    validate_htj2k97_codeblock_options, DctGridToDwt97Job, DctGridToHtj2k97CodeBlockJob,
    DctToWaveletStageAccelerator, Dwt97TwoDimensional, Htj2k97CodeBlockOptions,
    TranscodeStageError,
};
use j2k_types::{
    PreencodedHtj2k97CodeBlock, PreencodedHtj2k97CompactCodeBlock,
    PreencodedHtj2k97CompactComponent, PreencodedHtj2k97CompactResolution,
    PreencodedHtj2k97CompactSubband, PreencodedHtj2k97Component, PreencodedHtj2k97Resolution,
    PreencodedHtj2k97Subband, PrequantizedHtj2k97Component,
};

use crate::{canonical_dwt97_from_blocks, canonical_prequantized_component_from_dwt97};

/// Serves the 9/7 hooks the Metal backend serves, float bands and
/// prequantized code blocks, with the canonical reference, so tests can take
/// the accelerated batch routes without a GPU.
///
/// Like the GPU backends it checks code-block options with
/// [`validate_htj2k97_codeblock_options`] before any work, and it counts the
/// jobs it takes, so a test can tell whether a request reached it.
#[derive(Debug, Default)]
pub struct CanonicalStageAccelerator {
    /// Float-band jobs taken, single and batched.
    pub dwt97_jobs: usize,
    /// Prequantized code-block jobs taken.
    pub codeblock_jobs: usize,
}

impl CanonicalStageAccelerator {
    /// Jobs of any kind this accelerator took.
    #[must_use]
    pub const fn jobs(&self) -> usize {
        self.dwt97_jobs + self.codeblock_jobs
    }
}

fn bands(job: &DctGridToDwt97Job<'_>) -> Dwt97TwoDimensional<f64> {
    canonical_dwt97_from_blocks(
        job.blocks,
        job.block_cols,
        job.block_rows,
        job.width,
        job.height,
    )
}

/// The canonical prequantized component of one code-block job, after the
/// shared option check every backend makes.
///
/// # Errors
/// Returns [`TranscodeStageError::Unsupported`] when the shared validator
/// rejects `options`.
pub fn canonical_codeblock_component(
    job: &DctGridToHtj2k97CodeBlockJob<'_>,
    options: Htj2k97CodeBlockOptions,
) -> Result<PrequantizedHtj2k97Component, TranscodeStageError> {
    validate_htj2k97_codeblock_options(options)
        .map_err(|error| TranscodeStageError::Unsupported(error.reason()))?;
    let dwt = canonical_dwt97_from_blocks(
        job.blocks,
        job.block_cols,
        job.block_rows,
        job.width,
        job.height,
    );
    Ok(canonical_prequantized_component_from_dwt97(
        &dwt, options, job.x_rsiz, job.y_rsiz,
    ))
}

impl DctToWaveletStageAccelerator for CanonicalStageAccelerator {
    fn supports_dwt97_batch(&self) -> bool {
        true
    }

    fn supports_htj2k97_codeblock_batch(&self) -> bool {
        true
    }

    fn dct_grid_to_dwt97(
        &mut self,
        job: DctGridToDwt97Job<'_>,
    ) -> Result<Option<Dwt97TwoDimensional<f64>>, TranscodeStageError> {
        self.dwt97_jobs += 1;
        Ok(Some(bands(&job)))
    }

    fn dct_grid_to_dwt97_batch(
        &mut self,
        jobs: &[DctGridToDwt97Job<'_>],
    ) -> Result<Option<Vec<Dwt97TwoDimensional<f64>>>, TranscodeStageError> {
        self.dwt97_jobs += jobs.len();
        Ok(Some(jobs.iter().map(bands).collect()))
    }

    fn dct_grid_to_htj2k97_codeblock_batch(
        &mut self,
        jobs: &[DctGridToHtj2k97CodeBlockJob<'_>],
        options: Htj2k97CodeBlockOptions,
    ) -> Result<Option<Vec<PrequantizedHtj2k97Component>>, TranscodeStageError> {
        let components = jobs
            .iter()
            .map(|job| canonical_codeblock_component(job, options))
            .collect::<Result<Vec<_>, _>>()?;
        self.codeblock_jobs += jobs.len();
        Ok(Some(components))
    }
}

/// Encode each quantized block with the native scalar HT encoder.
///
/// # Panics
///
/// Panics if the encoder rejects a block.
#[must_use]
pub fn encode_component(prequantized: PrequantizedHtj2k97Component) -> PreencodedHtj2k97Component {
    PreencodedHtj2k97Component {
        x_rsiz: prequantized.x_rsiz,
        y_rsiz: prequantized.y_rsiz,
        resolutions: prequantized
            .resolutions
            .into_iter()
            .map(|resolution| PreencodedHtj2k97Resolution {
                subbands: resolution
                    .subbands
                    .into_iter()
                    .map(|subband| PreencodedHtj2k97Subband {
                        sub_band_type: subband.sub_band_type,
                        num_cbs_x: subband.num_cbs_x,
                        num_cbs_y: subband.num_cbs_y,
                        total_bitplanes: subband.total_bitplanes,
                        code_blocks: subband
                            .code_blocks
                            .iter()
                            .map(|block| PreencodedHtj2k97CodeBlock {
                                width: block.width,
                                height: block.height,
                                encoded: encode_ht_code_block_scalar(
                                    &block.coefficients,
                                    block.width,
                                    block.height,
                                    subband.total_bitplanes,
                                )
                                .expect("HT code-block encode"),
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect(),
    }
}

/// Append a component's coded blocks to the compact image payload and retain their ranges.
pub fn compact_component(
    component: PreencodedHtj2k97Component,
    payload: &mut Vec<u8>,
) -> PreencodedHtj2k97CompactComponent {
    PreencodedHtj2k97CompactComponent {
        x_rsiz: component.x_rsiz,
        y_rsiz: component.y_rsiz,
        resolutions: component
            .resolutions
            .into_iter()
            .map(|resolution| PreencodedHtj2k97CompactResolution {
                subbands: resolution
                    .subbands
                    .into_iter()
                    .map(|subband| PreencodedHtj2k97CompactSubband {
                        sub_band_type: subband.sub_band_type,
                        num_cbs_x: subband.num_cbs_x,
                        num_cbs_y: subband.num_cbs_y,
                        total_bitplanes: subband.total_bitplanes,
                        code_blocks: subband
                            .code_blocks
                            .into_iter()
                            .map(|block| {
                                let start = payload.len();
                                payload.extend_from_slice(&block.encoded.data);
                                PreencodedHtj2k97CompactCodeBlock {
                                    width: block.width,
                                    height: block.height,
                                    payload_range: start..payload.len(),
                                    cleanup_length: block.encoded.cleanup_length,
                                    refinement_length: block.encoded.refinement_length,
                                    num_coding_passes: block.encoded.num_coding_passes,
                                    num_zero_bitplanes: block.encoded.num_zero_bitplanes,
                                }
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect(),
    }
}
