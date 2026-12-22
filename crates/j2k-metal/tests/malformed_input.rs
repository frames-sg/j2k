// SPDX-License-Identifier: MIT OR Apache-2.0

//! Malformed-input robustness harness for explicit Metal JPEG 2000 / HTJ2K
//! decodes.
//!
//! Each case is a deterministic mutation of a valid seed (see
//! `j2k_test_support::malformed`). Every call must return `Ok` with a
//! Metal-resident surface or a typed error within the time limits, must not
//! panic, and must leave the session able to decode known-good images
//! exactly as the CPU does. Every result is compared with the CPU decode of
//! the same request: Metal must decode exactly what the CPU decodes, to the
//! same bytes, except inputs it rejects as unsupported. The batch test also
//! decodes a valid image beside each malformed one and compares it with the
//! CPU.
//!
//! ```text
//! cargo test --profile gpu-quick -p j2k-metal --test malformed_input -- --ignored --nocapture
//! J2K_MALFORMED_CASES=20000 cargo test ...        # longer run
//! J2K_MALFORMED_CASE=j2k/gen-ht-rgb8-53/ht-scup/41 cargo test ...  # one case
//! ```
//!
//! Without a Metal device the tests fail rather than skip.

#![cfg(target_os = "macos")]

use j2k_test_support::malformed::j2k_reference::{
    batch_item_label, batch_item_unsupported, batch_options, cpu_batch_decode, cpu_request,
    seed_set, select, short_label, BatchExpected, SeedSet,
};
use j2k_test_support::malformed::reference::{cpu_output, op_for, region_of, Op};
use std::sync::Arc;

use j2k::EncodedImage;
use j2k_core::{BackendKind, BackendRequest, CodecError, DeviceSurface, Downscale, PixelFormat};
use j2k_metal::{
    Error, J2kDecoder, MetalBackendSession, MetalBatchDecoder, MetalDecodeRequest,
    MetalDirectFallbackReason, SurfaceResidency,
};
use j2k_test_support::malformed::{
    first_difference, run_malformed_cases, CaseReport, CpuOutput, CpuReference, ErrorStage,
    FindingKind, GpuOutput, MalformedCase, MalformedConfig, MalformedTarget, TargetFactory,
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
        | Error::UnsupportedBackend { .. }
        | Error::UnsupportedMetalRequest { .. }
        | Error::MetalUnavailable
        | Error::PreparedPlanCacheAllocation { .. }
        | Error::PreparedPlanCacheInvariant { .. }
        | Error::MetalDirectFallback {
            reason: MetalDirectFallbackReason::UnsupportedPlan,
            ..
        } => ErrorStage::BeforeDevice,
        _ => ErrorStage::Device,
    }
}

fn error_kind(error: &Error) -> String {
    let detail = match error {
        Error::MetalKernel { message }
        | Error::MetalKernelRetryable { message, .. }
        | Error::MetalDirectFallback { message, .. } => message.clone(),
        Error::NativeDecode { source, .. } => source.to_string(),
        other => other.to_string(),
    };
    short_label(&format!("{error:?}"), &detail)
}

fn error_report(error: &Error) -> CaseReport {
    let stage = error_stage(error);
    let report = CaseReport::error(
        error_kind(error),
        stage,
        error.session_is_unusable(),
        stage == ErrorStage::Device,
    );
    match unsupported_reason(error) {
        Some(reason) => report.unsupported(reason),
        None => report,
    }
}

/// The reason, when `error` is one Metal documents as unsupported input.
fn unsupported_reason(error: &Error) -> Option<String> {
    error.is_unsupported().then(|| error_kind(error))
}

/// What the GPU returned for one batch input that failed.
fn failed_output(error: &Error, failed_as_group: bool) -> GpuOutput {
    let unsupported = if failed_as_group {
        Some(format!(
            "a batch group fails as a unit (MetalBatchGroupError), here with {}",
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

fn new_session() -> Result<MetalBackendSession, String> {
    MetalBackendSession::system_default()
        .map_err(|error| format!("a Metal device is required for this harness: {error}"))
}

fn request_for(op: Op, fmt: PixelFormat, dims: (u32, u32)) -> MetalDecodeRequest {
    match op {
        Op::Full => MetalDecodeRequest::full(fmt, BackendRequest::Metal),
        Op::Region => MetalDecodeRequest::region(fmt, region_of(dims), BackendRequest::Metal),
        Op::Scaled => MetalDecodeRequest::scaled(fmt, Downscale::Half, BackendRequest::Metal),
    }
}

fn surface_bytes(surface: &j2k_metal::Surface) -> Result<Vec<u8>, String> {
    surface
        .as_bytes()
        .map(std::borrow::Cow::into_owned)
        .map_err(|error| format!("read Metal surface: {error}"))
}

/// A finding when an explicit Metal request produced a surface that did not
/// come from Metal decode.
fn fallback_finding(surface: &j2k_metal::Surface) -> Option<String> {
    (surface.backend_kind() != BackendKind::Metal
        || surface.residency() != SurfaceResidency::MetalResidentDecode)
        .then(|| {
            format!(
                "explicit Metal returned {:?} / {:?}",
                surface.backend_kind(),
                surface.residency()
            )
        })
}

fn check_known_good(session: &MetalBackendSession, seeds: &SeedSet) -> Result<(), String> {
    for name in HEALTH_SEEDS {
        let seed = seeds.get(name);
        let expected = seed.expected.as_ref().expect("health seed decodes on CPU");
        let mut decoder =
            J2kDecoder::new(&seed.bytes).map_err(|error| format!("{name}: parse: {error}"))?;
        let surface = decoder
            .decode_request_to_device_with_session(
                MetalDecodeRequest::full(seed.fmt, BackendRequest::Metal),
                session,
            )
            .map_err(|error| format!("{name}: known-good Metal decode failed: {error:?}"))?;
        if let Some(difference) = first_difference(&surface_bytes(&surface)?, expected) {
            return Err(format!("{name}: known-good Metal decode {difference}"));
        }
    }
    Ok(())
}

struct SingleImage {
    seeds: Arc<SeedSet>,
    session: MetalBackendSession,
}

impl MalformedTarget for SingleImage {
    fn decode(&mut self, case: &MalformedCase) -> CaseReport {
        let fmt = self.seeds.get(&case.seed).fmt;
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
        let dims = decoder.inner().info().dimensions;
        let op = op_for(case);
        let result = decoder
            .decode_request_to_device_with_session(request_for(op, fmt, dims), &self.session);
        match result {
            Ok(surface) => {
                let report = CaseReport::decoded(surface_bytes(&surface), true);
                match fallback_finding(&surface) {
                    Some(detail) => report.with_finding(FindingKind::CpuFallback, detail),
                    None => report,
                }
            }
            Err(error) => error_report(&error),
        }
    }

    fn cpu_reference(&mut self, case: &MalformedCase) -> CpuReference {
        let fmt = self.seeds.get(&case.seed).fmt;
        CpuReference::single(cpu_output(cpu_request(&case.bytes, op_for(case), fmt)))
    }

    fn health_check(&mut self) -> Result<(), String> {
        check_known_good(&self.session, &self.seeds)
    }
}

struct Batch {
    data: Arc<BatchExpected>,
    decoder: MetalBatchDecoder,
}

impl Batch {
    /// What the batch returned for input `index`, and whether it failed in
    /// a group with the other input. `None` when the input is in no group,
    /// error, or group error.
    fn output_of(
        result: &j2k_metal::MetalBatchDecodeResult,
        index: usize,
    ) -> Option<(GpuOutput, bool)> {
        if let Some(error) = result.errors().iter().find(|error| error.index == index) {
            let unsupported =
                batch_item_unsupported(&error.source).then(|| batch_item_label(&error.source));
            return Some((
                GpuOutput::Failed {
                    kind: batch_item_label(&error.source),
                    unsupported,
                },
                false,
            ));
        }
        if let Some(group_error) = result
            .group_errors()
            .iter()
            .find(|group| group.source_indices().contains(&index))
        {
            let shared = group_error.source_indices().len() > 1;
            return Some((failed_output(group_error.source(), shared), shared));
        }
        let group = result
            .groups()
            .iter()
            .find(|group| group.source_indices().contains(&index))?;
        let position = group.source_indices().iter().position(|i| *i == index)?;
        Some((
            GpuOutput::Decoded(
                group
                    .surfaces()
                    .get(position)
                    .ok_or_else(|| "the group has no surface for this input".to_string())
                    .and_then(surface_bytes),
            ),
            false,
        ))
    }

    /// What happened to input 0, the malformed one.
    fn malformed_report(result: &j2k_metal::MetalBatchDecodeResult) -> CaseReport {
        let Some((output, _)) = Self::output_of(result, 0) else {
            return CaseReport::error(
                "missing-from-result",
                ErrorStage::BeforeDevice,
                false,
                false,
            )
            .with_finding(
                FindingKind::BatchContamination,
                "malformed input is in no group, error, or group error",
            );
        };
        let mut report = match output {
            GpuOutput::Decoded(bytes) => {
                let group = result
                    .groups()
                    .iter()
                    .find(|group| group.source_indices().contains(&0));
                let dispatches = group.map(j2k_metal::MetalBatchGroup::dispatch_report);
                let reached = dispatches.is_some_and(|dispatches| {
                    dispatches.tier1 + dispatches.ht_tier1 + dispatches.classic_tier1 > 0
                });
                let report = CaseReport::decoded(bytes, reached);
                if reached {
                    report
                } else {
                    report.with_note("ok-without-tier1-dispatch")
                }
            }
            GpuOutput::Failed { .. } => {
                if let Some(group_error) = result
                    .group_errors()
                    .iter()
                    .find(|group| group.source_indices().contains(&0))
                {
                    error_report(group_error.source())
                } else {
                    let error = result
                        .errors()
                        .iter()
                        .find(|error| error.index == 0)
                        .map(|error| &error.source);
                    let label =
                        error.map_or_else(|| "prepare:unknown".to_string(), batch_item_label);
                    let report =
                        CaseReport::error(label.clone(), ErrorStage::BeforeDevice, false, false);
                    if error.is_some_and(batch_item_unsupported) {
                        report.unsupported(label)
                    } else {
                        report
                    }
                }
            }
        };
        for surface in result
            .groups()
            .iter()
            .flat_map(j2k_metal::MetalBatchGroup::surfaces)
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
        match self.decoder.decode_batch(inputs) {
            Ok(result) => {
                let report = Self::malformed_report(&result);
                if !checks_neighbour {
                    return report;
                }
                let neighbour = Self::output_of(&result, 1).map_or_else(
                    || GpuOutput::Failed {
                        kind: "missing-from-result".to_string(),
                        unsupported: None,
                    },
                    |(output, _)| output,
                );
                report.with_neighbour(neighbour)
            }
            Err(error) => {
                let report = error_report(&error);
                if checks_neighbour {
                    report.with_neighbour(failed_output(&error, false))
                } else {
                    report
                }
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
                        result
                            .group_errors()
                            .iter()
                            .map(|group| format!("{:?}", group.source()))
                            .collect::<Vec<_>>()
                    )
                })?;
            if let Some(difference) = first_difference(&surface_bytes(surface)?, expected) {
                return Err(format!("{name}: known-good batch decode {difference}"));
            }
        }
        Ok(())
    }
}

#[test]
#[ignore = "malformed-input GPU harness; needs a Metal device and fails without one; run with --ignored --nocapture"]
fn explicit_metal_single_image_decode_survives_malformed_inputs() {
    let config = MalformedConfig::from_env(DEFAULT_SINGLE_CASES);
    let seeds = seed_set();
    let cases = select(&config, &seeds);
    let factory: TargetFactory = Arc::new(move || {
        Ok(Box::new(SingleImage {
            seeds: Arc::clone(&seeds),
            session: new_session()?,
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases("j2k-metal single-image", &factory, &cases, &[], &config);
    tally.assert_no_findings();
}

#[test]
#[ignore = "malformed-input GPU harness; needs a Metal device and fails without one; run with --ignored --nocapture"]
fn explicit_metal_batch_decode_survives_malformed_inputs() {
    let config = MalformedConfig::from_env(DEFAULT_BATCH_CASES);
    let seeds = seed_set();
    let cases = select(&config, &seeds);
    let data = Arc::new(BatchExpected::new(seeds));
    let factory: TargetFactory = Arc::new(move || {
        Ok(Box::new(Batch {
            data: Arc::clone(&data),
            decoder: MetalBatchDecoder::with_backend_session_and_options(
                new_session()?,
                batch_options(),
            ),
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases("j2k-metal batch", &factory, &cases, &[], &config);
    tally.assert_no_findings();
}
