// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_transcode::{
    DctGridToDwt53Job, DctGridToDwt97Job, DctGridToHtj2k97CodeBlockJob,
    DctGridToReversibleDwt53Job, DctToWaveletStageAccelerator, Dwt53TwoDimensional,
    Dwt97BatchStageTimings, Dwt97TwoDimensional, Htj2k97CodeBlockOptions,
    PrequantizedHtj2k97Component, ReversibleDwt53FirstLevel, TranscodePrecision,
    TranscodeStageError,
};

use super::{CounterEvent, MetalDctToWaveletStageAccelerator, MAX_AUTO_DWT97_STAGED_BATCH_AXIS};
#[cfg(target_os = "macos")]
use crate::metal;

/// Why an explicit Metal accelerator refuses `TranscodePrecision::F64`.
const METAL_DWT97_F64_UNSUPPORTED: &str =
    "Metal computes the 9/7 transcode in binary32 only; TranscodePrecision::F64 is CPU-only";

#[doc(hidden)]
impl DctToWaveletStageAccelerator for MetalDctToWaveletStageAccelerator {
    fn supports_dwt97_batch(&self) -> bool {
        true
    }

    /// Explicit Metal refuses binary64 9/7 work instead of falling back to
    /// the CPU; Auto leaves it to the CPU path, which handles it.
    fn check_dwt97_precision(
        &self,
        precision: TranscodePrecision,
    ) -> Result<(), TranscodeStageError> {
        if precision == TranscodePrecision::F64 && !self.mode.is_auto() {
            return Err(TranscodeStageError::Unsupported(
                METAL_DWT97_F64_UNSUPPORTED,
            ));
        }
        Ok(())
    }

    fn supports_htj2k97_codeblock_batch(&self) -> bool {
        true
    }

    fn dct_grid_to_reversible_dwt53(
        &mut self,
        job: DctGridToReversibleDwt53Job<'_>,
    ) -> Result<Option<ReversibleDwt53FirstLevel>, TranscodeStageError> {
        self.counters
            .record(CounterEvent::ReversibleDwt53Attempt, 1);
        if self.mode.is_auto()
            && job.width.saturating_mul(job.height) < self.min_auto_reversible_samples
        {
            return Ok(None);
        }

        #[cfg(not(target_os = "macos"))]
        {
            self.mode.unavailable()
        }
        #[cfg(target_os = "macos")]
        {
            let result = metal::dispatch_dct_grid_to_reversible_dwt53(self.metal_session(), job);
            self.finish_dispatch(CounterEvent::ReversibleDwt53Dispatch, result)
        }
    }

    fn dct_grid_to_reversible_dwt53_batch(
        &mut self,
        jobs: &[DctGridToReversibleDwt53Job<'_>],
    ) -> Result<Option<Vec<ReversibleDwt53FirstLevel>>, TranscodeStageError> {
        self.dispatch_reversible_dwt53_batch(jobs)
    }

    fn dct_grid_to_dwt53(
        &mut self,
        job: DctGridToDwt53Job<'_>,
    ) -> Result<Option<Dwt53TwoDimensional<f64>>, TranscodeStageError> {
        self.counters.record(CounterEvent::Dwt53Attempt, 1);
        if self.mode.is_auto() && job.width.saturating_mul(job.height) < self.min_auto_samples {
            return Ok(None);
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = job;
            self.mode.unavailable()
        }
        #[cfg(target_os = "macos")]
        {
            let result = metal::dispatch_dct_grid_to_dwt53(self.metal_session(), job);
            self.finish_dispatch(CounterEvent::Dwt53Dispatch, result)
        }
    }

    fn dct_grid_to_dwt97(
        &mut self,
        job: DctGridToDwt97Job<'_>,
    ) -> Result<Option<Dwt97TwoDimensional<f64>>, TranscodeStageError> {
        self.counters.record(CounterEvent::Dwt97Attempt, 1);
        if self.mode.is_auto() && job.width.saturating_mul(job.height) < self.min_auto_dwt97_samples
        {
            return Ok(None);
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = job;
            self.mode.unavailable()
        }
        #[cfg(target_os = "macos")]
        {
            let result = metal::dispatch_dct_grid_to_dwt97(self.metal_session(), job);
            self.finish_dispatch(CounterEvent::Dwt97Dispatch, result)
        }
    }

    fn dct_grid_to_dwt97_batch(
        &mut self,
        jobs: &[DctGridToDwt97Job<'_>],
    ) -> Result<Option<Vec<Dwt97TwoDimensional<f64>>>, TranscodeStageError> {
        self.counters.record(CounterEvent::Dwt97BatchAttempt, 1);
        self.last_dwt97_batch_stage_timings = None;
        if jobs.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if self
            .auto_declines_dwt97_batch(jobs.iter().map(|job| (job.width, job.height)), jobs.len())
        {
            return Ok(None);
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = jobs;
            self.mode.unavailable()
        }
        #[cfg(target_os = "macos")]
        {
            match metal::dispatch_dct_grid_to_dwt97_batch(self.metal_session(), jobs) {
                Ok((output, timings)) => {
                    self.counters.record(CounterEvent::Dwt97BatchDispatch, 1);
                    self.last_dwt97_batch_stage_timings = Some(timings);
                    Ok(Some(output))
                }
                Err(error) => self
                    .mode
                    .recover(error, crate::MetalTranscodeError::is_recoverable),
            }
        }
    }

    fn dct_grid_to_htj2k97_codeblock_batch(
        &mut self,
        jobs: &[DctGridToHtj2k97CodeBlockJob<'_>],
        options: Htj2k97CodeBlockOptions,
    ) -> Result<Option<Vec<PrequantizedHtj2k97Component>>, TranscodeStageError> {
        self.counters.record(CounterEvent::Dwt97BatchAttempt, 1);
        self.counters
            .record(CounterEvent::Htj2k97CodeblockBatchAttempt, 1);
        self.last_dwt97_batch_stage_timings = None;
        if jobs.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if self
            .auto_declines_dwt97_batch(jobs.iter().map(|job| (job.width, job.height)), jobs.len())
        {
            return Ok(None);
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = (jobs, options);
            self.mode.unavailable()
        }
        #[cfg(target_os = "macos")]
        {
            match metal::dispatch_dct_grid_to_htj2k97_codeblock_batch(
                self.metal_session(),
                jobs,
                options,
            ) {
                Ok((output, timings)) => {
                    self.counters.record(CounterEvent::Dwt97BatchDispatch, 1);
                    self.counters
                        .record(CounterEvent::Htj2k97CodeblockBatchDispatch, 1);
                    self.last_dwt97_batch_stage_timings = Some(timings);
                    Ok(Some(output))
                }
                Err(error) => self
                    .mode
                    .recover(error, crate::MetalTranscodeError::is_recoverable),
            }
        }
    }

    fn last_dwt97_batch_stage_timings(&self) -> Option<Dwt97BatchStageTimings> {
        self.last_dwt97_batch_stage_timings
    }
}

impl MetalDctToWaveletStageAccelerator {
    fn auto_declines_dwt97_batch(
        &self,
        mut geometry: impl Iterator<Item = (usize, usize)> + Clone,
        job_count: usize,
    ) -> bool {
        self.mode.declines_batch(
            job_count,
            geometry.clone(),
            self.min_auto_dwt97_batch_jobs,
            self.min_auto_dwt97_batch_samples,
        ) || self.mode.is_auto()
            && geometry.any(|(width, height)| {
                width > MAX_AUTO_DWT97_STAGED_BATCH_AXIS
                    || height > MAX_AUTO_DWT97_STAGED_BATCH_AXIS
            })
    }
}
