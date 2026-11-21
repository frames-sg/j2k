// SPDX-License-Identifier: MIT OR Apache-2.0

//! Malformed-input robustness harness for explicit CUDA JPEG 2000 / HTJ2K
//! decodes.
//!
//! Each case is a deterministic mutation of a valid seed (see
//! `j2k_test_support::malformed`). Every call must return `Ok` with a
//! CUDA-resident surface or a typed error within the time limits, must not
//! panic, must keep the session's device memory bounded, and must leave the
//! session able to decode known-good images exactly as the CPU does. The
//! batch test also decodes a valid image beside each malformed one and
//! compares it with the CPU.
//!
//! ```text
//! cargo test --profile gpu-quick -p j2k-cuda --features cuda-runtime \
//!   --test malformed_input -- --ignored --nocapture
//! ```
//!
//! Without a CUDA device, or without the `cuda-runtime` feature and real
//! kernels, the tests fail rather than skip.

use std::sync::Arc;

use j2k::{
    BatchDecodeOptions, BatchLayout, CpuBatchDecoder, CpuBatchSamples, DeviceDecodeRequest,
    EncodedImage,
};
use j2k_core::{BackendKind, DeviceSurface, Downscale, PixelFormat, Rect};
use j2k_cuda::{
    CudaBatchDecodeResult, CudaBatchDecoder, CudaBatchError, CudaSession, Error, J2kDecoder,
    Surface, SurfaceResidency,
};
use j2k_test_support::malformed::{
    generated_j2k_seed_bytes, j2k_case_by_id, j2k_cases, j2k_fixture_seed_bytes,
    j2k_fuzz_corpus_seeds, run_malformed_cases, select_cases, CaseReport, DecodeOutcome,
    DeviceMemory, ErrorStage, FindingKind, J2kSeed, J2kTargets, MalformedCase, MalformedConfig,
    MalformedTarget, SplitMix64, TargetFactory,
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

struct Seed {
    name: String,
    bytes: Arc<[u8]>,
    fmt: PixelFormat,
    /// CPU full decode in `fmt`, when the CPU accepts the seed.
    expected: Option<Vec<u8>>,
}

/// Seeds shared by every target the factory builds.
struct SeedSet {
    seeds: Vec<Seed>,
    mutation_seeds: Vec<J2kSeed>,
}

impl SeedSet {
    fn get(&self, name: &str) -> &Seed {
        self.seeds
            .iter()
            .find(|seed| seed.name == name)
            .unwrap_or_else(|| panic!("no seed named {name}"))
    }
}

fn output_format(bytes: &[u8]) -> PixelFormat {
    let Ok(decoder) = j2k::J2kDecoder::new(bytes) else {
        return PixelFormat::Gray8;
    };
    let info = decoder.info();
    match (info.components, info.bit_depth > 8) {
        (1, false) => PixelFormat::Gray8,
        (1, true) => PixelFormat::Gray16,
        (_, false) => PixelFormat::Rgb8,
        (_, true) => PixelFormat::Rgb16,
    }
}

fn cpu_decode(bytes: &[u8], fmt: PixelFormat) -> Option<Vec<u8>> {
    let mut decoder = j2k::J2kDecoder::new(bytes).ok()?;
    let (width, height) = decoder.info().dimensions;
    let stride = width as usize * fmt.bytes_per_pixel();
    let mut out = vec![0u8; stride * height as usize];
    decoder.decode_into(&mut out, stride, fmt).ok()?;
    Some(out)
}

/// Payload ranges from the CPU's prepared plan of a valid seed.
fn plan_targets(bytes: &Arc<[u8]>) -> J2kTargets {
    let mut targets = J2kTargets::default();
    let Ok(prepared) = j2k::prepare_batch(
        vec![EncodedImage::full(Arc::clone(bytes))],
        BatchDecodeOptions::default(),
    ) else {
        return targets;
    };
    for image in prepared
        .groups()
        .iter()
        .flat_map(j2k::PreparedBatchGroup::images)
    {
        if let Some(plan) = image.htj2k_plan() {
            for payload in plan.payloads() {
                if payload.cleanup.length > 0 {
                    let range =
                        payload.cleanup.offset..payload.cleanup.offset + payload.cleanup.length;
                    targets.payloads.push(range.clone());
                    targets.ht_cleanup.push(range);
                }
                if let Some(refinement) = payload.refinement {
                    let range = refinement.offset..refinement.offset + refinement.length;
                    targets.payloads.push(range.clone());
                    targets.ht_refinement.push(range);
                }
            }
        }
        if let Some(plan) = image.classic_plan() {
            targets.payloads.extend(
                plan.ranges()
                    .map(|range| range.offset..range.offset + range.length),
            );
        }
    }
    targets
}

fn seed_set() -> Arc<SeedSet> {
    let mut named = generated_j2k_seed_bytes();
    named.extend(j2k_fixture_seed_bytes());
    let mut mutation_seeds = Vec::new();
    let mut seeds = Vec::new();
    for (name, bytes) in named {
        let bytes = Arc::<[u8]>::from(bytes);
        let fmt = output_format(&bytes);
        let expected = cpu_decode(&bytes, fmt);
        assert!(expected.is_some(), "seed {name} must decode on the CPU");
        mutation_seeds.push(J2kSeed::new(
            name.clone(),
            bytes.to_vec(),
            plan_targets(&bytes),
        ));
        seeds.push(Seed {
            name,
            bytes,
            fmt,
            expected,
        });
    }
    for seed in j2k_fuzz_corpus_seeds() {
        let bytes = Arc::<[u8]>::from(seed.bytes.clone());
        let fmt = output_format(&bytes);
        let expected = cpu_decode(&bytes, fmt);
        seeds.push(Seed {
            name: seed.name.clone(),
            bytes,
            fmt,
            expected,
        });
        mutation_seeds.push(seed);
    }
    eprintln!("malformed-input seeds: {}", seeds.len());
    Arc::new(SeedSet {
        seeds,
        mutation_seeds,
    })
}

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

/// A short error label without offsets or sizes, so counts aggregate: the
/// variant name and the message up to its first `:`, `(`, or `` ` ``, with
/// numbers replaced by `N`.
fn short_label(variant_debug: &str, detail: &str) -> String {
    let variant = variant_debug
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .next()
        .unwrap_or("Unknown");
    let detail = detail
        .split([':', '(', '`'])
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .map(|word| {
            if word.chars().any(|c| c.is_ascii_digit()) && !matches!(word, "J2K" | "2000") {
                "N"
            } else {
                word
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    format!("{variant}({detail})")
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
    CaseReport::error(
        error_kind(error),
        error_stage(error),
        error.session_is_unusable(),
        launched,
    )
}

fn batch_error_report(error: &CudaBatchError, launched: bool) -> CaseReport {
    match error {
        CudaBatchError::GroupExecution { source, .. } => error_report(source, launched),
        other => CaseReport::error(
            short_label(&format!("{other:?}"), &other.to_string()),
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

#[derive(Clone, Copy)]
enum Op {
    Full,
    Region,
    Scaled,
}

fn op_for(case: &MalformedCase) -> Op {
    let mut rng = SplitMix64::from_id(&format!("{}#op", case.id));
    match rng.below(8) {
        0 | 1 => Op::Region,
        2 => Op::Scaled,
        _ => Op::Full,
    }
}

fn request_for(op: Op, dims: (u32, u32)) -> DeviceDecodeRequest {
    match op {
        Op::Full => DeviceDecodeRequest::Full,
        Op::Region => DeviceDecodeRequest::Region {
            roi: Rect {
                x: dims.0 / 4,
                y: dims.1 / 4,
                w: (dims.0 / 2).max(1),
                h: (dims.1 / 2).max(1),
            },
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

fn first_difference(actual: &[u8], expected: &[u8]) -> Option<String> {
    let first = actual.iter().zip(expected).position(|(a, b)| a != b);
    (actual.len() != expected.len() || first.is_some()).then(|| {
        format!(
            "differs from CPU at byte {} (len {} vs {})",
            first.unwrap_or(actual.len().min(expected.len())),
            actual.len(),
            expected.len()
        )
    })
}

fn dimensions(bytes: &[u8]) -> (u32, u32) {
    j2k::J2kDecoder::new(bytes).map_or((1, 1), |decoder| decoder.info().dimensions)
}

struct SingleImage {
    seeds: Arc<SeedSet>,
    session: CudaSession,
    /// Bytes of the last successful full decode, for the CPU comparison.
    last_full: Option<Result<Vec<u8>, String>>,
}

impl MalformedTarget for SingleImage {
    fn decode(&mut self, case: &MalformedCase) -> CaseReport {
        let fmt = self.seeds.get(&case.seed).fmt;
        self.last_full = None;
        let before = session_launches(&self.session);
        let mut decoder = match J2kDecoder::new(&case.bytes) {
            Ok(decoder) => decoder,
            Err(error) => {
                return CaseReport::error(
                    format!("parse:{}", error_kind(&error)),
                    ErrorStage::BeforeDevice,
                    error.session_is_unusable(),
                    false,
                );
            }
        };
        let op = op_for(case);
        let request = request_for(op, dimensions(&case.bytes));
        let result = decoder.decode_request_to_device_with_session(fmt, request, &mut self.session);
        let launched = session_launches(&self.session) > before;
        match result {
            Ok(surface) => {
                let mut report = CaseReport::new(DecodeOutcome::Ok, launched);
                if let Some(detail) = fallback_finding(&surface) {
                    report = report.with_finding(FindingKind::CpuFallback, detail);
                }
                if matches!(op, Op::Full) {
                    self.last_full = Some(surface_bytes(&surface));
                }
                report
            }
            Err(error) => error_report(&error, launched),
        }
    }

    fn compare_with_cpu(&mut self, case: &MalformedCase, report: CaseReport) -> CaseReport {
        if !matches!(op_for(case), Op::Full) {
            return report;
        }
        let fmt = self.seeds.get(&case.seed).fmt;
        let gpu = self.last_full.take();
        match (&report.outcome, gpu, cpu_decode(&case.bytes, fmt)) {
            (DecodeOutcome::Ok, _, None) => report.with_note("cuda-ok-cpu-rejects"),
            (DecodeOutcome::Ok, Some(Ok(gpu)), Some(cpu)) if gpu != cpu => {
                report.with_note("cuda-ok-differs-from-cpu")
            }
            (DecodeOutcome::Error { .. }, _, Some(_)) => report.with_note("cuda-error-cpu-accepts"),
            _ => report,
        }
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

fn batch_options() -> BatchDecodeOptions {
    let mut options = BatchDecodeOptions::default();
    options.layout = BatchLayout::Nhwc;
    options
}

fn cpu_batch_bytes(bytes: &Arc<[u8]>) -> Option<Vec<u8>> {
    let mut cpu = CpuBatchDecoder::new(batch_options());
    let result = cpu
        .decode(vec![EncodedImage::full(Arc::clone(bytes))])
        .ok()?;
    let group = result.groups().first()?;
    Some(match group.samples() {
        CpuBatchSamples::U8(samples) => samples.clone(),
        CpuBatchSamples::U16(samples) => samples.iter().flat_map(|s| s.to_ne_bytes()).collect(),
        CpuBatchSamples::I16(samples) => samples.iter().flat_map(|s| s.to_ne_bytes()).collect(),
        _ => return None,
    })
}

/// CPU batch decodes of every seed, indexed like `SeedSet::seeds`.
struct BatchExpected {
    seeds: Arc<SeedSet>,
    expected: Vec<Option<Vec<u8>>>,
}

impl BatchExpected {
    fn new(seeds: Arc<SeedSet>) -> Self {
        let expected = seeds
            .seeds
            .iter()
            .map(|seed| cpu_batch_bytes(&seed.bytes))
            .collect();
        Self { seeds, expected }
    }

    fn for_seed(&self, name: &str) -> Option<&Vec<u8>> {
        let index = self.seeds.seeds.iter().position(|seed| seed.name == name)?;
        self.expected[index].as_ref()
    }
}

struct Batch {
    data: Arc<BatchExpected>,
    decoder: CudaBatchDecoder,
}

impl Batch {
    /// What happened to input 0, the malformed one.
    fn malformed_report(result: &CudaBatchDecodeResult, launched: bool) -> CaseReport {
        if let Some(error) = result.errors().iter().find(|error| error.index == 0) {
            let label = short_label(&format!("{:?}", error.source), "");
            return CaseReport::error(
                format!("prepare:{label}"),
                ErrorStage::BeforeDevice,
                false,
                launched,
            );
        }
        if let Some(group_error) = result
            .group_errors()
            .iter()
            .find(|group| group.source_indices().contains(&0))
        {
            let report = error_report(group_error.source(), launched);
            if group_error.source_indices().contains(&1) {
                return report.with_note("valid-neighbour-failed-with-group");
            }
            return report;
        }
        let Some(group) = result
            .groups()
            .iter()
            .find(|group| group.source_indices().contains(&0))
        else {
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
        };
        let mut report = CaseReport::new(DecodeOutcome::Ok, launched);
        let position = group.source_indices().iter().position(|index| *index == 0);
        if let Some(detail) = position
            .and_then(|position| group.surfaces().get(position))
            .and_then(fallback_finding)
        {
            report = report.with_finding(FindingKind::CpuFallback, detail);
        }
        report
    }

    /// Check that input 1, the valid neighbour, decoded exactly as on the CPU.
    fn check_neighbour(
        &self,
        seed: &str,
        result: &CudaBatchDecodeResult,
        mut report: CaseReport,
    ) -> CaseReport {
        let Some(group) = result
            .groups()
            .iter()
            .find(|group| group.source_indices().contains(&1))
        else {
            return report;
        };
        let position = group
            .source_indices()
            .iter()
            .position(|index| *index == 1)
            .expect("index present");
        let Some(surface) = group.surfaces().get(position) else {
            return report.with_finding(
                FindingKind::BatchContamination,
                "valid neighbour has no surface",
            );
        };
        if let Some(detail) = fallback_finding(surface) {
            report = report.with_finding(FindingKind::CpuFallback, detail);
        }
        match (surface_bytes(surface), self.data.for_seed(seed)) {
            (Ok(actual), Some(expected)) => {
                if let Some(difference) = first_difference(&actual, expected) {
                    report = report.with_finding(
                        FindingKind::BatchContamination,
                        format!("valid neighbour {seed} {difference}"),
                    );
                }
            }
            (Err(detail), _) => {
                report = report.with_finding(FindingKind::BatchContamination, detail);
            }
            (Ok(_), None) => {}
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
        let before = batch_launches(&self.decoder);
        let result = self.decoder.decode_batch(inputs);
        let launched = batch_launches(&self.decoder) > before;
        match result {
            Ok(result) => {
                let report = Self::malformed_report(&result, launched);
                self.check_neighbour(&case.seed, &result, report)
            }
            Err(error) => batch_error_report(&error, launched),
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

fn select(config: &MalformedConfig, seeds: &SeedSet) -> Vec<MalformedCase> {
    select_cases(
        config,
        "j2k",
        |count| j2k_cases(&seeds.mutation_seeds, count),
        |id| j2k_case_by_id(&seeds.mutation_seeds, id),
    )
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
            last_full: None,
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases("j2k-cuda single-image", &factory, &cases, &config);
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
    let tally = run_malformed_cases("j2k-cuda batch", &factory, &cases, &config);
    tally.assert_no_findings();
}
