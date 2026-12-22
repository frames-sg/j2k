// SPDX-License-Identifier: MIT OR Apache-2.0

//! CUDA acceleration for coefficient-domain JPEG to HTJ2K transcode stages.
//!
//! Mirrors `j2k-transcode-metal`: it implements
//! [`DctToWaveletStageAccelerator`] for direct DCT-grid to one-level 5/3 and 9/7
//! wavelet projections (and the fused 9/7 HTJ2K code-block path), so JPEG can be
//! transcoded to HTJ2K without an IDCT->pixels->DWT spatial round-trip. The CPU
//! scalar code in `j2k-transcode` remains the oracle and fallback; this
//! crate never reimplements it.
//!
//! The GPU kernels live in `j2k-cuda-transcode-engine` CUDA Oxide projects
//! and are loaded through the `j2k-cuda-runtime` CUDA Driver API host layer. The GPU path is
//! gated behind the `cuda-runtime` feature; without it this accelerator behaves
//! like Metal's non-macOS path (Explicit -> typed `Err`, Auto -> `Ok(None)`
//! scalar fallback).

#[cfg(feature = "cuda-runtime")]
mod cuda;
mod error;

pub use error::{CudaRuntimeFailure, CudaTranscodeError, CUDA_UNAVAILABLE};

use j2k_transcode::{
    htj2k97_subband_total_bitplanes, DctGridI16ToHtj2k97CodeBlockBatch,
    DctGridI16ToHtj2k97CodeBlockJob, DctGridToDwt53Job, DctGridToDwt97Job,
    DctGridToHtj2k97CodeBlockJob, DctGridToReversibleDwt53Job, DctToWaveletStageAccelerator,
    DctToWaveletStageCounterEvent as CounterEvent, DctToWaveletStageCounters, Dwt53TwoDimensional,
    Dwt97BatchStageTimings, Dwt97TwoDimensional, Htj2k97CodeBlockOptions, J2kSubBandType,
    PreencodedHtj2k97CompactBatch, PreencodedHtj2k97CompactBatchGroups, PreencodedHtj2k97Component,
    PrequantizedHtj2k97Component, ReversibleDwt53FirstLevel, TranscodePrecision,
    TranscodeStageDispatchMode, TranscodeStageError,
};

/// Default minimum component sample count before Auto mode offers a single
/// transform job to CUDA. Batch thresholds below intentionally match Metal's
/// same-geometry batch gates so WSI tile-component queues are offered
/// consistently across GPU adapters.
const DEFAULT_AUTO_MIN_SAMPLES: usize = 224 * 224;
const DISABLE_COMPACT_PREENCODED_ENV: &str = "J2K_CUDA_DISABLE_COMPACT_PREENCODED";

/// The most coded bitplanes the CUDA HT block encoder takes, one fewer than
/// HTJ2K allows and the native encoder takes.
///
/// The resident 9/7 hooks HT-encode with the `cuda_oxide_htj2k_encode` kernel
/// in `j2k-cuda-j2k-engine` (`HT_MAX_BITPLANES`). It packs magnitude-sign values in
/// 32 bits, so at 31 bitplanes a magnitude above 2^30 would need the mask
/// `(1 << 32) - 1`, and the kernel refuses such jobs. The resident hooks
/// decline options past this limit before any device work; the transcoder
/// then quantizes on the device and HT-encodes on the CPU.
const RESIDENT_HT_MAX_CODED_BITPLANES: u8 = 30;

/// Whether the resident HT encoder takes every subband these one-level
/// code-block options produce.
fn resident_ht_encode_accepts(options: Htj2k97CodeBlockOptions) -> bool {
    [
        J2kSubBandType::LowLow,
        J2kSubBandType::HighLow,
        J2kSubBandType::LowHigh,
        J2kSubBandType::HighHigh,
    ]
    .into_iter()
    .all(|subband| {
        htj2k97_subband_total_bitplanes(options, subband) <= RESIDENT_HT_MAX_CODED_BITPLANES
    })
}

/// Optional CUDA accelerator for `j2k-transcode` transform stages.
#[derive(Debug, Clone)]
pub struct CudaDctToWaveletStageAccelerator {
    mode: TranscodeStageDispatchMode,
    min_auto_samples: usize,
    min_auto_reversible_batch_jobs: usize,
    min_auto_reversible_batch_samples: usize,
    min_auto_dwt97_batch_jobs: usize,
    min_auto_dwt97_batch_samples: usize,
    counters: DctToWaveletStageCounters,
    last_dwt97_batch_stage_timings: Option<Dwt97BatchStageTimings>,
    last_htj2k97_required_magnitude_bounds: Vec<u8>,
    resident_ht_encode: bool,
    #[cfg(feature = "cuda-runtime")]
    session: Option<cuda::CudaTranscodeSession>,
}

impl CudaDctToWaveletStageAccelerator {
    /// Create an accelerator that treats unavailable/unsupported CUDA dispatch
    /// as an error (no silent scalar fallback).
    #[must_use]
    pub const fn new_explicit() -> Self {
        Self::with_mode(TranscodeStageDispatchMode::Explicit, 0)
    }

    /// Create an explicit accelerator that keeps 9/7 code-block coefficients
    /// resident and HT-encodes them on the same CUDA context before CPU
    /// packetization. For one-level packet input requiring 31 coded bitplanes, CUDA
    /// quantizes the coefficients and the CPU HT-encodes the blocks.
    #[must_use]
    pub const fn new_explicit_resident_ht_encode() -> Self {
        let mut accelerator = Self::with_mode(TranscodeStageDispatchMode::Explicit, 0);
        accelerator.resident_ht_encode = true;
        accelerator
    }

    /// Create an accelerator that falls back to the scalar oracle for small or
    /// unsupported jobs.
    #[must_use]
    pub const fn for_auto() -> Self {
        let mut accelerator =
            Self::with_mode(TranscodeStageDispatchMode::Auto, DEFAULT_AUTO_MIN_SAMPLES);
        accelerator.min_auto_reversible_batch_jobs =
            TranscodeStageDispatchMode::DEFAULT_GPU_AUTO_BATCH_MIN_JOBS;
        accelerator.min_auto_reversible_batch_samples =
            TranscodeStageDispatchMode::DEFAULT_GPU_AUTO_BATCH_MIN_SAMPLES;
        accelerator.min_auto_dwt97_batch_jobs =
            TranscodeStageDispatchMode::DEFAULT_GPU_AUTO_BATCH_MIN_JOBS;
        accelerator.min_auto_dwt97_batch_samples =
            TranscodeStageDispatchMode::DEFAULT_GPU_AUTO_BATCH_MIN_SAMPLES;
        accelerator
    }

    const fn with_mode(mode: TranscodeStageDispatchMode, min_auto_samples: usize) -> Self {
        Self {
            mode,
            min_auto_samples,
            min_auto_reversible_batch_jobs: 0,
            min_auto_reversible_batch_samples: 0,
            min_auto_dwt97_batch_jobs: 0,
            min_auto_dwt97_batch_samples: 0,
            counters: DctToWaveletStageCounters::new(),
            last_dwt97_batch_stage_timings: None,
            last_htj2k97_required_magnitude_bounds: Vec::new(),
            resident_ht_encode: false,
            #[cfg(feature = "cuda-runtime")]
            session: None,
        }
    }

    #[cfg(feature = "cuda-runtime")]
    fn cuda_session(&mut self) -> &mut cuda::CudaTranscodeSession {
        self.session
            .get_or_insert_with(cuda::CudaTranscodeSession::default)
    }

    /// Override the reversible 5/3 batch thresholds used before Auto mode
    /// dispatches a batch to CUDA.
    #[must_use]
    pub const fn with_auto_reversible_batch_thresholds(
        mut self,
        min_jobs: usize,
        min_samples: usize,
    ) -> Self {
        self.min_auto_reversible_batch_jobs = min_jobs;
        self.min_auto_reversible_batch_samples = min_samples;
        self
    }

    /// Override the 9/7 batch thresholds used before Auto mode dispatches a
    /// same-geometry batch to CUDA.
    #[must_use]
    pub const fn with_auto_dwt97_batch_thresholds(
        mut self,
        min_jobs: usize,
        min_samples: usize,
    ) -> Self {
        self.min_auto_dwt97_batch_jobs = min_jobs;
        self.min_auto_dwt97_batch_samples = min_samples;
        self
    }

    /// Number of reversible 5/3 jobs offered to this accelerator.
    #[must_use]
    pub const fn reversible_dwt53_attempts(&self) -> usize {
        self.counters.reversible_dwt53_attempts()
    }

    /// Number of reversible 5/3 jobs handled on the GPU.
    #[must_use]
    pub const fn reversible_dwt53_dispatches(&self) -> usize {
        self.counters.reversible_dwt53_dispatches()
    }

    /// Number of reversible 5/3 batches offered to this accelerator.
    #[must_use]
    pub const fn reversible_dwt53_batch_attempts(&self) -> usize {
        self.counters.reversible_dwt53_batch_attempts()
    }

    /// Number of reversible 5/3 batches handled on the GPU.
    #[must_use]
    pub const fn reversible_dwt53_batch_dispatches(&self) -> usize {
        self.counters.reversible_dwt53_batch_dispatches()
    }

    /// Number of float 5/3 jobs offered to this accelerator.
    #[must_use]
    pub const fn dwt53_attempts(&self) -> usize {
        self.counters.dwt53_attempts()
    }

    /// Number of float 5/3 jobs handled on the GPU.
    #[must_use]
    pub const fn dwt53_dispatches(&self) -> usize {
        self.counters.dwt53_dispatches()
    }

    /// Number of 9/7 jobs offered to this accelerator.
    #[must_use]
    pub const fn dwt97_attempts(&self) -> usize {
        self.counters.dwt97_attempts()
    }

    /// Number of 9/7 jobs handled on the GPU.
    #[must_use]
    pub const fn dwt97_dispatches(&self) -> usize {
        self.counters.dwt97_dispatches()
    }

    /// Number of 9/7 batches offered to this accelerator.
    #[must_use]
    pub const fn dwt97_batch_attempts(&self) -> usize {
        self.counters.dwt97_batch_attempts()
    }

    /// Number of 9/7 batches handled on the GPU.
    #[must_use]
    pub const fn dwt97_batch_dispatches(&self) -> usize {
        self.counters.dwt97_batch_dispatches()
    }

    /// Number of prequantized 9/7 HTJ2K code-block batches offered.
    #[must_use]
    pub const fn htj2k97_codeblock_batch_attempts(&self) -> usize {
        self.counters.htj2k97_codeblock_batch_attempts()
    }

    /// Number of prequantized 9/7 HTJ2K code-block batches handled on the GPU.
    #[must_use]
    pub const fn htj2k97_codeblock_batch_dispatches(&self) -> usize {
        self.counters.htj2k97_codeblock_batch_dispatches()
    }

    fn begin_resident_ht_batch(
        &mut self,
        options: Htj2k97CodeBlockOptions,
        batches: usize,
    ) -> bool {
        self.last_htj2k97_required_magnitude_bounds.clear();
        self.last_dwt97_batch_stage_timings = None;
        if !self.resident_ht_encode || !resident_ht_encode_accepts(options) {
            return false;
        }
        self.counters
            .record(CounterEvent::Dwt97BatchAttempt, batches);
        self.counters
            .record(CounterEvent::Htj2k97CodeblockBatchAttempt, batches);
        true
    }

    fn auto_declines_dwt97_batch<I>(&self, job_count: usize, dimensions: impl FnOnce() -> I) -> bool
    where
        I: IntoIterator<Item = (usize, usize)>,
    {
        self.mode.declines_batch(
            job_count,
            dimensions(),
            self.min_auto_dwt97_batch_jobs,
            self.min_auto_dwt97_batch_samples,
        )
    }

    #[cfg(feature = "cuda-runtime")]
    fn record_resident_ht_dispatch(
        &mut self,
        batches: usize,
        ht_dispatches: usize,
        magnitude_bounds: Vec<u8>,
        timings: Dwt97BatchStageTimings,
    ) {
        self.counters
            .record(CounterEvent::Dwt97BatchDispatch, batches);
        self.counters
            .record(CounterEvent::Htj2k97CodeblockBatchDispatch, ht_dispatches);
        self.last_htj2k97_required_magnitude_bounds = magnitude_bounds;
        self.last_dwt97_batch_stage_timings = Some(timings);
    }

    #[cfg(feature = "cuda-runtime")]
    fn finish_dispatch<T>(
        &mut self,
        event: CounterEvent,
        result: Result<T, CudaTranscodeError>,
    ) -> Result<Option<T>, TranscodeStageError> {
        self.mode.finish_dispatch(
            &mut self.counters,
            event,
            result,
            CudaTranscodeError::is_recoverable,
        )
    }

    fn resident_route<I>(
        &mut self,
        options: Htj2k97CodeBlockOptions,
        group_count: usize,
        job_count: usize,
        dimensions: impl FnOnce() -> I,
    ) -> ResidentRoute
    where
        I: IntoIterator<Item = (usize, usize)>,
    {
        if !self.begin_resident_ht_batch(options, group_count) {
            return ResidentRoute::Decline;
        }
        if job_count == 0 {
            return ResidentRoute::Empty;
        }
        if self.auto_declines_dwt97_batch(job_count, dimensions) {
            return ResidentRoute::Decline;
        }
        ResidentRoute::Dispatch
    }

    #[cfg(feature = "cuda-runtime")]
    fn finish_resident_dispatch<T>(
        &mut self,
        group_count: usize,
        dispatch_count: Option<usize>,
        result: Result<(T, Vec<u8>, Dwt97BatchStageTimings), CudaTranscodeError>,
    ) -> Result<Option<T>, TranscodeStageError> {
        match result {
            Ok((output, required_magnitude_bounds, timings)) => {
                self.record_resident_ht_dispatch(
                    group_count,
                    dispatch_count.unwrap_or(timings.ht_codeblock_dispatches),
                    required_magnitude_bounds,
                    timings,
                );
                Ok(Some(output))
            }
            Err(error) => self.mode.recover(error, CudaTranscodeError::is_recoverable),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResidentRoute {
    Empty,
    Decline,
    Dispatch,
}

impl Default for CudaDctToWaveletStageAccelerator {
    fn default() -> Self {
        Self::for_auto()
    }
}

/// Why an explicit CUDA accelerator refuses `TranscodePrecision::F64`.
const CUDA_DWT97_F64_UNSUPPORTED: &str =
    "CUDA computes the 9/7 transcode in binary32 only; TranscodePrecision::F64 is CPU-only";

#[doc(hidden)]
impl DctToWaveletStageAccelerator for CudaDctToWaveletStageAccelerator {
    fn supports_dwt97_batch(&self) -> bool {
        true
    }

    /// Explicit CUDA refuses binary64 9/7 work instead of falling back to the
    /// CPU; Auto leaves it to the CPU path, which handles it.
    fn check_dwt97_precision(
        &self,
        precision: TranscodePrecision,
    ) -> Result<(), TranscodeStageError> {
        if precision == TranscodePrecision::F64 && !self.mode.is_auto() {
            return Err(TranscodeStageError::Unsupported(CUDA_DWT97_F64_UNSUPPORTED));
        }
        Ok(())
    }

    // The fused DCT->9/7->prequantized-codeblock path runs the staged 9/7
    // kernels followed by per-subband deadzone quantization into code-block-major
    // layout, mirroring the local Metal backend.
    fn supports_htj2k97_codeblock_batch(&self) -> bool {
        true
    }

    fn supports_htj2k97_i16_preencoded_batch(&self) -> bool {
        self.resident_ht_encode
    }

    fn supports_htj2k97_compact_preencoded_batch(&self) -> bool {
        self.resident_ht_encode && std::env::var_os(DISABLE_COMPACT_PREENCODED_ENV).is_none()
    }

    fn dct_grid_to_reversible_dwt53(
        &mut self,
        job: DctGridToReversibleDwt53Job<'_>,
    ) -> Result<Option<ReversibleDwt53FirstLevel>, TranscodeStageError> {
        self.counters
            .record(CounterEvent::ReversibleDwt53Attempt, 1);

        if self.mode.is_auto() && job.width.saturating_mul(job.height) < self.min_auto_samples {
            return Ok(None);
        }

        #[cfg(not(feature = "cuda-runtime"))]
        {
            let _ = job;
            self.mode.unavailable()
        }

        #[cfg(feature = "cuda-runtime")]
        {
            let result = cuda::dispatch_reversible_dwt53(self.cuda_session(), job);
            self.finish_dispatch(CounterEvent::ReversibleDwt53Dispatch, result)
        }
    }

    fn dct_grid_to_reversible_dwt53_batch(
        &mut self,
        jobs: &[DctGridToReversibleDwt53Job<'_>],
    ) -> Result<Option<Vec<ReversibleDwt53FirstLevel>>, TranscodeStageError> {
        self.counters
            .record(CounterEvent::ReversibleDwt53BatchAttempt, 1);

        if jobs.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if self.mode.declines_batch(
            jobs.len(),
            jobs.iter().map(|job| (job.width, job.height)),
            self.min_auto_reversible_batch_jobs,
            self.min_auto_reversible_batch_samples,
        ) {
            return Ok(None);
        }

        #[cfg(not(feature = "cuda-runtime"))]
        {
            let _ = jobs;
            self.mode.unavailable()
        }

        #[cfg(feature = "cuda-runtime")]
        {
            let result = cuda::dispatch_reversible_dwt53_batch(self.cuda_session(), jobs);
            self.finish_dispatch(CounterEvent::ReversibleDwt53BatchDispatch, result)
        }
    }

    fn dct_grid_to_dwt53(
        &mut self,
        job: DctGridToDwt53Job<'_>,
    ) -> Result<Option<Dwt53TwoDimensional<f64>>, TranscodeStageError> {
        self.counters.record(CounterEvent::Dwt53Attempt, 1);

        if self.mode.is_auto() && job.width.saturating_mul(job.height) < self.min_auto_samples {
            return Ok(None);
        }

        #[cfg(not(feature = "cuda-runtime"))]
        {
            let _ = job;
            self.mode.unavailable()
        }

        #[cfg(feature = "cuda-runtime")]
        {
            self.finish_dispatch(CounterEvent::Dwt53Dispatch, cuda::dispatch_dwt53(job))
        }
    }

    fn dct_grid_to_dwt97(
        &mut self,
        job: DctGridToDwt97Job<'_>,
    ) -> Result<Option<Dwt97TwoDimensional<f64>>, TranscodeStageError> {
        self.counters.record(CounterEvent::Dwt97Attempt, 1);

        if self.mode.is_auto() && job.width.saturating_mul(job.height) < self.min_auto_samples {
            return Ok(None);
        }

        #[cfg(not(feature = "cuda-runtime"))]
        {
            let _ = job;
            self.mode.unavailable()
        }

        #[cfg(feature = "cuda-runtime")]
        {
            let result = cuda::dispatch_dwt97(self.cuda_session(), job);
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
        if self.auto_declines_dwt97_batch(jobs.len(), || {
            jobs.iter().map(|job| (job.width, job.height))
        }) {
            return Ok(None);
        }

        #[cfg(not(feature = "cuda-runtime"))]
        {
            let _ = jobs;
            self.mode.unavailable()
        }

        #[cfg(feature = "cuda-runtime")]
        {
            match cuda::dispatch_dwt97_batch(self.cuda_session(), jobs) {
                Ok((output, timings)) => {
                    self.counters.record(CounterEvent::Dwt97BatchDispatch, 1);
                    self.last_dwt97_batch_stage_timings = Some(timings);
                    Ok(Some(output))
                }
                Err(error) => self.mode.recover(error, CudaTranscodeError::is_recoverable),
            }
        }
    }

    fn dct_grid_to_htj2k97_codeblock_batch(
        &mut self,
        jobs: &[DctGridToHtj2k97CodeBlockJob<'_>],
        options: Htj2k97CodeBlockOptions,
    ) -> Result<Option<Vec<PrequantizedHtj2k97Component>>, TranscodeStageError> {
        // The code-block path is a staged 9/7 batch plus quantization, so it
        // counts as both a 9/7 batch and a code-block batch (matching Metal).
        self.counters.record(CounterEvent::Dwt97BatchAttempt, 1);
        self.counters
            .record(CounterEvent::Htj2k97CodeblockBatchAttempt, 1);
        self.last_dwt97_batch_stage_timings = None;

        if jobs.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if self.auto_declines_dwt97_batch(jobs.len(), || {
            jobs.iter().map(|job| (job.width, job.height))
        }) {
            return Ok(None);
        }

        #[cfg(not(feature = "cuda-runtime"))]
        {
            let _ = (jobs, options);
            self.mode.unavailable()
        }

        #[cfg(feature = "cuda-runtime")]
        {
            match cuda::dispatch_htj2k97_codeblock_batch(self.cuda_session(), jobs, options) {
                Ok((output, timings)) => {
                    self.counters.record(CounterEvent::Dwt97BatchDispatch, 1);
                    self.counters
                        .record(CounterEvent::Htj2k97CodeblockBatchDispatch, 1);
                    self.last_dwt97_batch_stage_timings = Some(timings);
                    Ok(Some(output))
                }
                Err(error) => self.mode.recover(error, CudaTranscodeError::is_recoverable),
            }
        }
    }

    fn dct_grid_to_htj2k97_preencoded_batch(
        &mut self,
        jobs: &[DctGridToHtj2k97CodeBlockJob<'_>],
        options: Htj2k97CodeBlockOptions,
    ) -> Result<Option<Vec<PreencodedHtj2k97Component>>, TranscodeStageError> {
        match self.resident_route(options, 1, jobs.len(), || {
            jobs.iter().map(|job| (job.width, job.height))
        }) {
            ResidentRoute::Empty => return Ok(Some(Vec::new())),
            ResidentRoute::Decline => return Ok(None),
            ResidentRoute::Dispatch => {}
        }

        #[cfg(not(feature = "cuda-runtime"))]
        {
            let _ = (jobs, options);
            self.mode.unavailable()
        }

        #[cfg(feature = "cuda-runtime")]
        {
            let result =
                cuda::dispatch_htj2k97_preencoded_batch(self.cuda_session(), jobs, options);
            self.finish_resident_dispatch(1, Some(1), result)
        }
    }

    fn dct_grid_i16_to_htj2k97_preencoded_batch(
        &mut self,
        jobs: &[DctGridI16ToHtj2k97CodeBlockJob<'_>],
        options: Htj2k97CodeBlockOptions,
    ) -> Result<Option<Vec<PreencodedHtj2k97Component>>, TranscodeStageError> {
        match self.resident_route(options, 1, jobs.len(), || {
            jobs.iter().map(|job| (job.width, job.height))
        }) {
            ResidentRoute::Empty => return Ok(Some(Vec::new())),
            ResidentRoute::Decline => return Ok(None),
            ResidentRoute::Dispatch => {}
        }

        #[cfg(not(feature = "cuda-runtime"))]
        {
            let _ = (jobs, options);
            self.mode.unavailable()
        }

        #[cfg(feature = "cuda-runtime")]
        {
            let result =
                cuda::dispatch_htj2k97_preencoded_i16_batch(self.cuda_session(), jobs, options);
            self.finish_resident_dispatch(1, Some(1), result)
        }
    }

    fn dct_grid_i16_to_htj2k97_compact_preencoded_batch(
        &mut self,
        jobs: &[DctGridI16ToHtj2k97CodeBlockJob<'_>],
        options: Htj2k97CodeBlockOptions,
    ) -> Result<Option<PreencodedHtj2k97CompactBatch>, TranscodeStageError> {
        match self.resident_route(options, 1, jobs.len(), || {
            jobs.iter().map(|job| (job.width, job.height))
        }) {
            ResidentRoute::Empty => {
                return Ok(Some(PreencodedHtj2k97CompactBatch {
                    payload: Vec::new(),
                    components: Vec::new(),
                }))
            }
            ResidentRoute::Decline => return Ok(None),
            ResidentRoute::Dispatch => {}
        }

        #[cfg(not(feature = "cuda-runtime"))]
        {
            let _ = (jobs, options);
            self.mode.unavailable()
        }

        #[cfg(feature = "cuda-runtime")]
        {
            let result = cuda::dispatch_htj2k97_compact_preencoded_i16_batch(
                self.cuda_session(),
                jobs,
                options,
            );
            self.finish_resident_dispatch(1, Some(1), result)
        }
    }

    fn dct_grid_i16_to_htj2k97_preencoded_batch_groups(
        &mut self,
        groups: &[DctGridI16ToHtj2k97CodeBlockBatch<'_, '_>],
        options: Htj2k97CodeBlockOptions,
    ) -> Result<Option<Vec<Vec<PreencodedHtj2k97Component>>>, TranscodeStageError> {
        let total_jobs = groups.iter().map(|group| group.jobs.len()).sum::<usize>();
        match self.resident_route(options, groups.len(), total_jobs, || {
            groups
                .iter()
                .flat_map(|group| group.jobs.iter().map(|job| (job.width, job.height)))
        }) {
            ResidentRoute::Empty => return Ok(Some(Vec::new())),
            ResidentRoute::Decline => return Ok(None),
            ResidentRoute::Dispatch => {}
        }

        #[cfg(not(feature = "cuda-runtime"))]
        {
            let _ = (groups, options);
            self.mode.unavailable()
        }

        #[cfg(feature = "cuda-runtime")]
        {
            let result = cuda::dispatch_htj2k97_preencoded_i16_batch_groups(
                self.cuda_session(),
                groups,
                options,
            );
            self.finish_resident_dispatch(groups.len(), None, result)
        }
    }

    fn dct_grid_i16_to_htj2k97_compact_preencoded_batch_groups(
        &mut self,
        groups: &[DctGridI16ToHtj2k97CodeBlockBatch<'_, '_>],
        options: Htj2k97CodeBlockOptions,
    ) -> Result<Option<PreencodedHtj2k97CompactBatchGroups>, TranscodeStageError> {
        let total_jobs = groups.iter().map(|group| group.jobs.len()).sum::<usize>();
        match self.resident_route(options, groups.len(), total_jobs, || {
            groups
                .iter()
                .flat_map(|group| group.jobs.iter().map(|job| (job.width, job.height)))
        }) {
            ResidentRoute::Empty => {
                return Ok(Some(PreencodedHtj2k97CompactBatchGroups {
                    payload: Vec::new(),
                    groups: Vec::new(),
                }))
            }
            ResidentRoute::Decline => return Ok(None),
            ResidentRoute::Dispatch => {}
        }

        #[cfg(not(feature = "cuda-runtime"))]
        {
            let _ = (groups, options);
            self.mode.unavailable()
        }

        #[cfg(feature = "cuda-runtime")]
        {
            let result = cuda::dispatch_htj2k97_compact_preencoded_i16_batch_groups(
                self.cuda_session(),
                groups,
                options,
            );
            self.finish_resident_dispatch(groups.len(), None, result)
        }
    }

    fn last_dwt97_batch_stage_timings(&self) -> Option<Dwt97BatchStageTimings> {
        self.last_dwt97_batch_stage_timings
    }

    fn last_htj2k97_required_magnitude_bounds(&self) -> &[u8] {
        &self.last_htj2k97_required_magnitude_bounds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn test_htj2k97_codeblock_options() -> Htj2k97CodeBlockOptions {
        Htj2k97CodeBlockOptions {
            bit_depth: 8,
            guard_bits: 2,
            code_block_width_exp: 4,
            code_block_height_exp: 4,
            irreversible_quantization_scale: 1.0,
            irreversible_quantization_subband_scales:
                j2k_transcode::IrreversibleQuantizationSubbandScales::default(),
        }
    }

    #[test]
    fn explicit_mode_without_cuda_runtime_errors_on_reversible_job() {
        // Without the cuda-runtime feature, Explicit mode must surface a typed
        // error rather than silently using the scalar fallback.
        let mut accelerator = CudaDctToWaveletStageAccelerator::new_explicit();
        let blocks: Vec<[i16; 64]> = vec![[0i16; 64]];
        let job = DctGridToReversibleDwt53Job {
            dequantized_blocks: &blocks,
            block_cols: 1,
            block_rows: 1,
            width: 8,
            height: 8,
        };
        let result = accelerator.dct_grid_to_reversible_dwt53(job);
        #[cfg(not(feature = "cuda-runtime"))]
        assert!(matches!(
            result,
            Err(TranscodeStageError::DeviceUnavailable)
        ));
        let _ = result;
        assert_eq!(accelerator.reversible_dwt53_attempts(), 1);
    }

    #[test]
    fn auto_mode_falls_back_to_scalar_for_small_jobs() {
        // Auto mode returns Ok(None) for sub-threshold jobs so the transcode
        // pipeline uses its scalar oracle.
        let mut accelerator = CudaDctToWaveletStageAccelerator::for_auto();
        let blocks: Vec<[i16; 64]> = vec![[0i16; 64]];
        let job = DctGridToReversibleDwt53Job {
            dequantized_blocks: &blocks,
            block_cols: 1,
            block_rows: 1,
            width: 8,
            height: 8,
        };
        assert!(matches!(
            accelerator.dct_grid_to_reversible_dwt53(job),
            Ok(None)
        ));
    }

    #[test]
    fn empty_batches_return_empty_without_dispatch() {
        let mut accelerator = CudaDctToWaveletStageAccelerator::new_explicit();
        assert!(matches!(
            accelerator.dct_grid_to_reversible_dwt53_batch(&[]),
            Ok(Some(values)) if values.is_empty()
        ));
        assert!(matches!(
            accelerator.dct_grid_to_dwt97_batch(&[]),
            Ok(Some(values)) if values.is_empty()
        ));
    }

    #[test]
    fn compact_preencoded_support_obeys_cuda_env_gate() {
        let _guard = ENV_LOCK.lock().expect("env lock");
        let previous = std::env::var_os(DISABLE_COMPACT_PREENCODED_ENV);
        std::env::remove_var(DISABLE_COMPACT_PREENCODED_ENV);
        let accelerator = CudaDctToWaveletStageAccelerator::new_explicit_resident_ht_encode();
        assert!(accelerator.supports_htj2k97_i16_preencoded_batch());
        assert!(accelerator.supports_htj2k97_compact_preencoded_batch());

        std::env::set_var(DISABLE_COMPACT_PREENCODED_ENV, "1");
        let accelerator = CudaDctToWaveletStageAccelerator::new_explicit_resident_ht_encode();
        assert!(accelerator.supports_htj2k97_i16_preencoded_batch());
        assert!(!accelerator.supports_htj2k97_compact_preencoded_batch());

        if let Some(previous) = previous {
            std::env::set_var(DISABLE_COMPACT_PREENCODED_ENV, previous);
        } else {
            std::env::remove_var(DISABLE_COMPACT_PREENCODED_ENV);
        }
    }

    #[test]
    fn auto_mode_declines_under_amortized_reversible_batches() {
        let mut accelerator = CudaDctToWaveletStageAccelerator::for_auto()
            .with_auto_reversible_batch_thresholds(2, 224 * 224 * 2);
        let blocks = vec![[0i16; 64]; 256 * 256 / 64];
        let job = DctGridToReversibleDwt53Job {
            dequantized_blocks: &blocks,
            block_cols: 32,
            block_rows: 32,
            width: 256,
            height: 256,
        };

        assert!(matches!(
            accelerator.dct_grid_to_reversible_dwt53_batch(&[job]),
            Ok(None)
        ));
        assert_eq!(accelerator.reversible_dwt53_batch_attempts(), 1);
        assert_eq!(accelerator.reversible_dwt53_batch_dispatches(), 0);
    }

    #[test]
    fn auto_mode_declines_under_amortized_dwt97_batches() {
        let mut accelerator = CudaDctToWaveletStageAccelerator::for_auto()
            .with_auto_dwt97_batch_thresholds(2, 224 * 224 * 2);
        let blocks = vec![[[0.0f64; 8]; 8]; 256 * 256 / 64];
        let job = DctGridToDwt97Job {
            blocks: &blocks,
            block_cols: 32,
            block_rows: 32,
            width: 256,
            height: 256,
        };

        assert!(matches!(
            accelerator.dct_grid_to_dwt97_batch(&[job]),
            Ok(None)
        ));
        assert_eq!(accelerator.dwt97_batch_attempts(), 1);
        assert_eq!(accelerator.dwt97_batch_dispatches(), 0);
    }

    #[test]
    fn auto_mode_declines_under_amortized_htj2k97_codeblock_batches() {
        let mut accelerator = CudaDctToWaveletStageAccelerator::for_auto()
            .with_auto_dwt97_batch_thresholds(2, 224 * 224 * 2);
        let blocks = vec![[[0.0f64; 8]; 8]; 256 * 256 / 64];
        let job = DctGridToHtj2k97CodeBlockJob {
            blocks: &blocks,
            block_cols: 32,
            block_rows: 32,
            width: 256,
            height: 256,
            x_rsiz: 1,
            y_rsiz: 1,
        };

        let result = accelerator
            .dct_grid_to_htj2k97_codeblock_batch(&[job], test_htj2k97_codeblock_options());
        assert!(matches!(result, Ok(None)));
        assert_eq!(accelerator.dwt97_batch_attempts(), 1);
        assert_eq!(accelerator.dwt97_batch_dispatches(), 0);
        assert_eq!(accelerator.htj2k97_codeblock_batch_attempts(), 1);
        assert_eq!(accelerator.htj2k97_codeblock_batch_dispatches(), 0);
    }

    /// The scale at which one-level options first need `bitplanes`.
    fn options_needing(bitplanes: u8) -> Htj2k97CodeBlockOptions {
        let mut options = test_htj2k97_codeblock_options();
        while !resident_ht_encode_needs(options, bitplanes) {
            options.irreversible_quantization_scale *= 0.5;
        }
        options
    }

    fn resident_ht_encode_needs(options: Htj2k97CodeBlockOptions, bitplanes: u8) -> bool {
        [
            J2kSubBandType::LowLow,
            J2kSubBandType::HighLow,
            J2kSubBandType::LowHigh,
            J2kSubBandType::HighHigh,
        ]
        .into_iter()
        .map(|subband| htj2k97_subband_total_bitplanes(options, subband))
        .max()
        .is_some_and(|most| most >= bitplanes)
    }

    /// Options the shared validator accepts but the CUDA HT kernel cannot
    /// encode (31 bitplanes) are declined by every resident hook before any
    /// device work, even on an explicit accelerator, so the transcoder
    /// offers the device quantize hook instead. Options within the kernel's
    /// limit are not declined.
    #[test]
    fn resident_hooks_decline_options_past_the_kernel_bitplane_limit() {
        let beyond = options_needing(RESIDENT_HT_MAX_CODED_BITPLANES + 1);
        let within = options_needing(RESIDENT_HT_MAX_CODED_BITPLANES);
        assert!(j2k_transcode::validate_htj2k97_codeblock_options(beyond).is_ok());
        assert!(!resident_ht_encode_accepts(beyond));
        assert!(resident_ht_encode_accepts(within));

        let i16_blocks = vec![[0i16; 64]];
        let i16_job = DctGridI16ToHtj2k97CodeBlockJob {
            dequantized_blocks: &i16_blocks,
            block_cols: 1,
            block_rows: 1,
            width: 8,
            height: 8,
            x_rsiz: 1,
            y_rsiz: 1,
        };
        let f64_blocks = vec![[[0.0f64; 8]; 8]];
        let f64_job = DctGridToHtj2k97CodeBlockJob {
            blocks: &f64_blocks,
            block_cols: 1,
            block_rows: 1,
            width: 8,
            height: 8,
            x_rsiz: 1,
            y_rsiz: 1,
        };
        let jobs = [i16_job];
        let groups = [DctGridI16ToHtj2k97CodeBlockBatch { jobs: &jobs }];

        let mut accelerator = CudaDctToWaveletStageAccelerator::new_explicit_resident_ht_encode();
        accelerator.last_dwt97_batch_stage_timings = Some(Dwt97BatchStageTimings::default());
        assert!(matches!(
            accelerator.dct_grid_to_htj2k97_preencoded_batch(&[f64_job], beyond),
            Ok(None)
        ));
        assert!(accelerator.last_dwt97_batch_stage_timings().is_none());
        assert!(matches!(
            accelerator.dct_grid_i16_to_htj2k97_preencoded_batch(&jobs, beyond),
            Ok(None)
        ));
        assert!(matches!(
            accelerator.dct_grid_i16_to_htj2k97_compact_preencoded_batch(&jobs, beyond),
            Ok(None)
        ));
        assert!(matches!(
            accelerator.dct_grid_i16_to_htj2k97_preencoded_batch_groups(&groups, beyond),
            Ok(None)
        ));
        assert!(matches!(
            accelerator.dct_grid_i16_to_htj2k97_compact_preencoded_batch_groups(&groups, beyond),
            Ok(None)
        ));
        assert_eq!(accelerator.htj2k97_codeblock_batch_attempts(), 0);

        // Within the limit the hooks are not declined: without the runtime
        // the explicit accelerator reports the missing device instead.
        let within_result = accelerator.dct_grid_i16_to_htj2k97_preencoded_batch(&jobs, within);
        #[cfg(not(feature = "cuda-runtime"))]
        assert!(matches!(
            within_result,
            Err(TranscodeStageError::DeviceUnavailable)
        ));
        #[cfg(feature = "cuda-runtime")]
        assert!(!matches!(within_result, Ok(None)));
        assert_eq!(accelerator.htj2k97_codeblock_batch_attempts(), 1);
    }
}
