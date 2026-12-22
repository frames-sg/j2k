// SPDX-License-Identifier: MIT OR Apache-2.0

//! Malformed-input robustness harness for explicit CUDA JPEG 2000 / HTJ2K
//! decodes.
//!
//! Each case is a deterministic mutation of a valid seed (see
//! `j2k_test_support::malformed`). Every call must return `Ok` with a
//! CUDA-resident surface or a typed error within the time limits, must not
//! panic, must keep the session's device memory bounded, and must leave the
//! session able to decode known-good images exactly as the CPU does. Every
//! result is compared with the CPU decode of the same request: CUDA must
//! decode exactly what the CPU decodes, to the same bytes, except inputs it
//! rejects as unsupported. The batch test also decodes a valid image beside
//! each malformed one and compares it with the CPU.
//!
//! ```text
//! cargo test --profile gpu-quick -p j2k-cuda --features cuda-runtime \
//!   --test malformed_input -- --ignored --nocapture
//! ```
//!
//! Without a CUDA device, or without the `cuda-runtime` feature and real
//! kernels, the tests fail rather than skip.

use j2k_test_support::malformed::j2k_reference::{
    batch_item_label, batch_item_unsupported, batch_options, cpu_batch_decode, cpu_request,
    seed_set, select, short_label, BatchExpected, SeedSet,
};
use j2k_test_support::malformed::reference::{cpu_output, op_for, region_of, Op};
use std::sync::Arc;

use j2k::{DeviceDecodeRequest, EncodedImage};
use j2k_core::{BackendKind, CodecError, DeviceSurface, Downscale};
use j2k_cuda::{
    CudaBatchDecodeResult, CudaBatchDecoder, CudaBatchError, CudaSession, Error, J2kDecoder,
    Surface, SurfaceResidency,
};
use j2k_test_support::malformed::{
    first_difference, run_malformed_cases, CaseReport, CpuOutput, CpuReference, DeviceMemory,
    ErrorStage, FindingKind, GpuOutput, MalformedCase, MalformedConfig, MalformedTarget,
    TargetFactory,
};

const DEFAULT_SINGLE_CASES: usize = 2_000;
const DEFAULT_BATCH_CASES: usize = 800;
/// Seeds the session check decodes after errors and periodically.
const HEALTH_SEEDS: &[&str] = &[
    "gen-ht-rgb8-53",
    "gen-classic-rgb8-97",
    "gen-ht-gray16-53",
    "gen-classic-gray8-53",
];

/// Host-side rejections run before any kernel sees the malformed bytes; the
/// rest come from, or after, device work.
fn error_stage(error: &Error) -> ErrorStage {
    match error {
        Error::Decode(_)
        | Error::NativeDecode { .. }
        | Error::Buffer(_)
        | Error::HostAllocationFailed { .. }
        | Error::HostAllocationTooLarge { .. }
        | Error::HtJobChunkPlan(_)
        | Error::UnsupportedBackend { .. }
        | Error::UnsupportedCudaRequest { .. }
        | Error::CudaUnavailable => ErrorStage::BeforeDevice,
        _ => ErrorStage::Device,
    }
}

/// The variant plus the innermost source message, which names the failing
/// kernel or driver status for runtime errors.
fn error_kind(error: &Error) -> String {
    let mut detail = error.to_string();
    let mut source = std::error::Error::source(error);
    while let Some(next) = source {
        detail = next.to_string();
        source = next.source();
    }
    short_label(&format!("{error:?}"), &detail)
}

/// `reached_device` comes from the session's kernel-launch counter, so it
/// is exact for every outcome.
fn error_report(error: &Error, launched: bool) -> CaseReport {
    let report = CaseReport::error(
        error_kind(error),
        error_stage(error),
        error.session_is_unusable(),
        launched,
    );
    match unsupported_reason(error) {
        Some(reason) => report.unsupported(reason),
        None => report,
    }
}

/// The reason, when `error` is one CUDA documents as unsupported input.
fn unsupported_reason(error: &Error) -> Option<String> {
    error.is_unsupported().then(|| error_kind(error))
}

/// What the GPU returned for one batch input that failed.
fn failed_output(error: &Error, failed_as_group: bool) -> GpuOutput {
    let unsupported = if failed_as_group {
        Some(format!(
            "a batch group fails as a unit (CudaBatchGroupError), here with {}",
            error_kind(error)
        ))
    } else {
        unsupported_reason(error)
    };
    GpuOutput::Failed {
        kind: error_kind(error),
        unsupported,
    }
}

fn batch_error_label(error: &CudaBatchError) -> String {
    match error {
        CudaBatchError::GroupExecution { source, .. } => error_kind(source),
        other => short_label(&format!("{other:?}"), &other.to_string()),
    }
}

fn batch_error_report(error: &CudaBatchError, launched: bool) -> CaseReport {
    match error {
        CudaBatchError::GroupExecution { source, .. } => error_report(source, launched),
        other => CaseReport::error(
            batch_error_label(other),
            ErrorStage::BeforeDevice,
            other.session_is_unusable(),
            launched,
        ),
    }
}

#[cfg(feature = "cuda-runtime")]
fn kernel_launches(diagnostics: Result<j2k_cuda::CudaSessionDiagnostics, Error>) -> u64 {
    diagnostics
        .ok()
        .and_then(|diagnostics| diagnostics.runtime)
        .map_or(0, |runtime| runtime.kernel_launches)
}

#[cfg(feature = "cuda-runtime")]
fn memory(diagnostics: Result<j2k_cuda::CudaSessionDiagnostics, Error>) -> Option<DeviceMemory> {
    let runtime = diagnostics.ok()?.runtime?;
    Some(DeviceMemory {
        live_bytes: runtime.live_device_bytes,
        peak_bytes: runtime.peak_live_device_bytes,
    })
}

#[cfg(feature = "cuda-runtime")]
fn session_launches(session: &CudaSession) -> u64 {
    kernel_launches(session.diagnostics())
}

#[cfg(not(feature = "cuda-runtime"))]
fn session_launches(_session: &CudaSession) -> u64 {
    0
}

#[cfg(feature = "cuda-runtime")]
fn session_memory(session: &CudaSession) -> Option<DeviceMemory> {
    memory(session.diagnostics())
}

#[cfg(not(feature = "cuda-runtime"))]
fn session_memory(_session: &CudaSession) -> Option<DeviceMemory> {
    None
}

#[cfg(feature = "cuda-runtime")]
fn batch_launches(decoder: &CudaBatchDecoder) -> u64 {
    kernel_launches(decoder.diagnostics())
}

#[cfg(not(feature = "cuda-runtime"))]
fn batch_launches(_decoder: &CudaBatchDecoder) -> u64 {
    0
}

#[cfg(feature = "cuda-runtime")]
fn batch_memory(decoder: &CudaBatchDecoder) -> Option<DeviceMemory> {
    memory(decoder.diagnostics())
}

#[cfg(not(feature = "cuda-runtime"))]
fn batch_memory(_decoder: &CudaBatchDecoder) -> Option<DeviceMemory> {
    None
}

fn request_for(op: Op, dims: (u32, u32)) -> DeviceDecodeRequest {
    match op {
        Op::Full => DeviceDecodeRequest::Full,
        Op::Region => DeviceDecodeRequest::Region {
            roi: region_of(dims),
        },
        Op::Scaled => DeviceDecodeRequest::Scaled {
            scale: Downscale::Half,
        },
    }
}

fn surface_bytes(surface: &Surface) -> Result<Vec<u8>, String> {
    Surface::download_batch_tight(std::slice::from_ref(surface))
        .map_err(|error| format!("download CUDA surface: {error}"))
}

/// A finding when an explicit CUDA request produced a surface that did not
/// come from CUDA decode.
fn fallback_finding(surface: &Surface) -> Option<String> {
    (surface.backend_kind() != BackendKind::Cuda
        || surface.residency() != SurfaceResidency::CudaResidentDecode
        || surface.cuda_surface().is_none())
    .then(|| {
        format!(
            "explicit CUDA returned {:?} / {:?}",
            surface.backend_kind(),
            surface.residency()
        )
    })
}

fn dimensions(bytes: &[u8]) -> (u32, u32) {
    j2k::J2kDecoder::new(bytes).map_or((1, 1), |decoder| decoder.info().dimensions)
}

struct SingleImage {
    seeds: Arc<SeedSet>,
    session: CudaSession,
}

impl MalformedTarget for SingleImage {
    fn decode(&mut self, case: &MalformedCase) -> CaseReport {
        let fmt = self.seeds.get(&case.seed).fmt;
        let before = session_launches(&self.session);
        let mut decoder = match J2kDecoder::new(&case.bytes) {
            Ok(decoder) => decoder,
            Err(error) => {
                let report = CaseReport::error(
                    format!("parse:{}", error_kind(&error)),
                    ErrorStage::BeforeDevice,
                    error.session_is_unusable(),
                    false,
                );
                return match unsupported_reason(&error) {
                    Some(reason) => report.unsupported(reason),
                    None => report,
                };
            }
        };
        let op = op_for(case);
        let request = request_for(op, dimensions(&case.bytes));
        let result = decoder.decode_request_to_device_with_session(fmt, request, &mut self.session);
        let launched = session_launches(&self.session) > before;
        match result {
            Ok(surface) => {
                let report = CaseReport::decoded(surface_bytes(&surface), launched);
                match fallback_finding(&surface) {
                    Some(detail) => report.with_finding(FindingKind::CpuFallback, detail),
                    None => report,
                }
            }
            Err(error) => error_report(&error, launched),
        }
    }

    fn cpu_reference(&mut self, case: &MalformedCase) -> CpuReference {
        let fmt = self.seeds.get(&case.seed).fmt;
        CpuReference::single(cpu_output(cpu_request(&case.bytes, op_for(case), fmt)))
    }

    fn health_check(&mut self) -> Result<(), String> {
        for name in HEALTH_SEEDS {
            let seed = self.seeds.get(name);
            let expected = seed.expected.as_ref().expect("health seed decodes on CPU");
            let mut decoder =
                J2kDecoder::new(&seed.bytes).map_err(|error| format!("{name}: parse: {error}"))?;
            let surface = decoder
                .decode_to_device_with_session(seed.fmt, &mut self.session)
                .map_err(|error| format!("{name}: known-good CUDA decode failed: {error:?}"))?;
            if let Some(detail) = fallback_finding(&surface) {
                return Err(format!("{name}: known-good decode: {detail}"));
            }
            if let Some(difference) = first_difference(&surface_bytes(&surface)?, expected) {
                return Err(format!("{name}: known-good CUDA decode {difference}"));
            }
        }
        Ok(())
    }

    fn device_memory(&mut self) -> Option<DeviceMemory> {
        session_memory(&self.session)
    }
}

struct Batch {
    data: Arc<BatchExpected>,
    decoder: CudaBatchDecoder,
}

impl Batch {
    /// What the batch returned for input `index`. `None` when the input is
    /// in no group, error, or group error.
    fn output_of(result: &CudaBatchDecodeResult, index: usize) -> Option<GpuOutput> {
        if let Some(error) = result.errors().iter().find(|error| error.index == index) {
            let unsupported =
                batch_item_unsupported(&error.source).then(|| batch_item_label(&error.source));
            return Some(GpuOutput::Failed {
                kind: batch_item_label(&error.source),
                unsupported,
            });
        }
        if let Some(group_error) = result
            .group_errors()
            .iter()
            .find(|group| group.source_indices().contains(&index))
        {
            let shared = group_error.source_indices().len() > 1;
            return Some(failed_output(group_error.source(), shared));
        }
        let group = result
            .groups()
            .iter()
            .find(|group| group.source_indices().contains(&index))?;
        let position = group.source_indices().iter().position(|i| *i == index)?;
        Some(GpuOutput::Decoded(
            group
                .surfaces()
                .get(position)
                .ok_or_else(|| "the group has no surface for this input".to_string())
                .and_then(surface_bytes),
        ))
    }

    /// What happened to input 0, the malformed one.
    fn malformed_report(result: &CudaBatchDecodeResult, launched: bool) -> CaseReport {
        let mut report = match Self::output_of(result, 0) {
            None => {
                return CaseReport::error(
                    "missing-from-result",
                    ErrorStage::BeforeDevice,
                    false,
                    launched,
                )
                .with_finding(
                    FindingKind::BatchContamination,
                    "malformed input is in no group, error, or group error",
                );
            }
            Some(GpuOutput::Decoded(bytes)) => CaseReport::decoded(bytes, launched),
            Some(GpuOutput::Failed { kind, unsupported }) => {
                if let Some(group_error) = result
                    .group_errors()
                    .iter()
                    .find(|group| group.source_indices().contains(&0))
                {
                    error_report(group_error.source(), launched)
                } else {
                    let report = CaseReport::error(kind, ErrorStage::BeforeDevice, false, launched);
                    match unsupported {
                        Some(reason) => report.unsupported(reason),
                        None => report,
                    }
                }
            }
        };
        for surface in result
            .groups()
            .iter()
            .flat_map(j2k_cuda::CudaBatchGroup::surfaces)
        {
            if let Some(detail) = fallback_finding(surface) {
                report = report.with_finding(FindingKind::CpuFallback, detail);
            }
        }
        report
    }
}

impl MalformedTarget for Batch {
    fn decode(&mut self, case: &MalformedCase) -> CaseReport {
        let seed = self.data.seeds.get(&case.seed);
        let inputs = vec![
            EncodedImage::full(Arc::<[u8]>::from(case.bytes.clone())),
            EncodedImage::full(Arc::clone(&seed.bytes)),
        ];
        let checks_neighbour = self.data.for_seed(&case.seed).is_some();
        let before = batch_launches(&self.decoder);
        let result = self.decoder.decode_batch(inputs);
        let launched = batch_launches(&self.decoder) > before;
        match result {
            Ok(result) => {
                let report = Self::malformed_report(&result, launched);
                if !checks_neighbour {
                    return report;
                }
                let neighbour = Self::output_of(&result, 1).unwrap_or_else(|| GpuOutput::Failed {
                    kind: "missing-from-result".to_string(),
                    unsupported: None,
                });
                report.with_neighbour(neighbour)
            }
            Err(error) => {
                let report = batch_error_report(&error, launched);
                if !checks_neighbour {
                    return report;
                }
                let unsupported = match &error {
                    CudaBatchError::GroupExecution { source, .. } => unsupported_reason(source),
                    _ => None,
                };
                report.with_neighbour(GpuOutput::Failed {
                    kind: batch_error_label(&error),
                    unsupported,
                })
            }
        }
    }

    fn cpu_reference(&mut self, case: &MalformedCase) -> CpuReference {
        let bytes = Arc::<[u8]>::from(case.bytes.clone());
        CpuReference {
            case: cpu_output(cpu_batch_decode(&bytes)),
            neighbour: self
                .data
                .for_seed(&case.seed)
                .map(|expected| CpuOutput::Decoded(expected.clone())),
        }
    }

    fn health_check(&mut self) -> Result<(), String> {
        for name in HEALTH_SEEDS {
            let seed = self.data.seeds.get(name);
            let expected = self
                .data
                .for_seed(name)
                .expect("health seed decodes on CPU");
            let result = self
                .decoder
                .decode_batch(vec![EncodedImage::full(Arc::clone(&seed.bytes))])
                .map_err(|error| format!("{name}: known-good batch failed: {error:?}"))?;
            let surface = result
                .groups()
                .first()
                .and_then(|group| group.surfaces().first())
                .ok_or_else(|| {
                    format!(
                        "{name}: known-good batch returned no surface: errors {:?}, group errors {:?}",
                        result.errors(),
                        result.group_errors()
                    )
                })?;
            if let Some(difference) = first_difference(&surface_bytes(surface)?, expected) {
                return Err(format!("{name}: known-good batch decode {difference}"));
            }
        }
        Ok(())
    }

    fn device_memory(&mut self) -> Option<DeviceMemory> {
        batch_memory(&self.decoder)
    }
}

#[test]
#[ignore = "malformed-input GPU harness; needs a CUDA device and fails without one; run with --ignored --nocapture"]
fn explicit_cuda_single_image_decode_survives_malformed_inputs() {
    let config = MalformedConfig::from_env(DEFAULT_SINGLE_CASES);
    let seeds = seed_set();
    let cases = select(&config, &seeds);
    let factory: TargetFactory = Arc::new(move || {
        Ok(Box::new(SingleImage {
            seeds: Arc::clone(&seeds),
            session: CudaSession::default(),
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases("j2k-cuda single-image", &factory, &cases, &[], &config);
    tally.assert_no_findings();
}

#[test]
#[ignore = "malformed-input GPU harness; needs a CUDA device and fails without one; run with --ignored --nocapture"]
fn explicit_cuda_batch_decode_survives_malformed_inputs() {
    let config = MalformedConfig::from_env(DEFAULT_BATCH_CASES);
    let seeds = seed_set();
    let cases = select(&config, &seeds);
    let data = Arc::new(BatchExpected::new(seeds));
    let factory: TargetFactory = Arc::new(move || {
        Ok(Box::new(Batch {
            data: Arc::clone(&data),
            decoder: CudaBatchDecoder::with_session_and_options(
                CudaSession::default(),
                batch_options(),
            ),
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases("j2k-cuda batch", &factory, &cases, &[], &config);
    tally.assert_no_findings();
}
