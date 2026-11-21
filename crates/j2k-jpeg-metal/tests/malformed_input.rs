// SPDX-License-Identifier: MIT OR Apache-2.0

//! Malformed-input robustness harness for explicit Metal JPEG decodes.
//!
//! Each case is a deterministic mutation of a valid JPEG seed (see
//! `j2k_test_support::malformed`). Every call must return `Ok` with a
//! Metal-resident surface or a typed error within the time limits, must not
//! panic, and must leave the session able to decode known-good images
//! exactly as the CPU does. The batch test decodes a valid image beside each
//! malformed one in one RGB8 batch and compares it with the CPU.
//!
//! ```text
//! cargo test --profile gpu-quick -p j2k-jpeg-metal --test malformed_input -- --ignored --nocapture
//! J2K_MALFORMED_CASE=jpeg/baseline-420-16x16/scan-bitflip/30 cargo test ...  # one case
//! ```
//!
//! Without a Metal device the tests fail rather than skip.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use j2k_core::{
    BackendKind, BackendRequest, DeviceSurface, Downscale, PixelFormat, Rect, SurfaceResidency,
};
use j2k_jpeg::DecodeRequest;
use j2k_jpeg_metal::{
    decode_rgb8_batch_to_device_with_session, Decoder, Error, MetalBackendSession,
    MetalDecodeRequest, Surface,
};
use j2k_test_support::malformed::{
    jpeg_case_by_id, jpeg_cases, jpeg_fixture_seed_bytes, run_malformed_cases, select_cases,
    CaseReport, DecodeOutcome, ErrorStage, FindingKind, JpegSeed, MalformedCase, MalformedConfig,
    MalformedTarget, SplitMix64, TargetFactory,
};

const DEFAULT_SINGLE_CASES: usize = 2_000;
const DEFAULT_BATCH_CASES: usize = 800;
/// Seeds the session check decodes after errors and periodically: the fast
/// 4:2:0 and restart paths and the hybrid grayscale and progressive paths.
const HEALTH_SEEDS: &[&str] = &[
    "baseline-420-16x16",
    "baseline-444-restart-67x45",
    "gray-8x8",
    "progressive-8x8",
];

#[derive(Clone)]
struct Seed {
    name: String,
    bytes: Vec<u8>,
    fmt: PixelFormat,
    /// CPU full decode in `fmt`.
    expected: Option<Vec<u8>>,
    /// CPU full decode as RGB8, the batch output format.
    expected_rgb8: Option<Vec<u8>>,
}

struct SeedSet {
    seeds: Vec<Seed>,
    mutation_seeds: Vec<JpegSeed>,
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
    let Ok(decoder) = j2k_jpeg::Decoder::new(bytes) else {
        return PixelFormat::Rgb8;
    };
    let info = decoder.info().to_core_info();
    match (info.components, info.bit_depth > 8) {
        (1, false) => PixelFormat::Gray8,
        (1, true) => PixelFormat::Gray16,
        (_, false) => PixelFormat::Rgb8,
        (_, true) => PixelFormat::Rgb16,
    }
}

fn cpu_decode(bytes: &[u8], fmt: PixelFormat) -> Option<Vec<u8>> {
    let decoder = j2k_jpeg::Decoder::new(bytes).ok()?;
    decoder
        .decode_request(DecodeRequest::full(fmt))
        .ok()
        .map(|(pixels, _)| pixels)
}

/// Baseline JPEGs with more MCUs than the fixtures, with and without restart
/// intervals, in each chroma layout the fast kernels handle.
fn generated_seed_bytes() -> Vec<(String, Vec<u8>)> {
    use j2k_jpeg::JpegSubsampling::{Ybr420, Ybr422, Ybr444};
    let specs = [
        ("gen-420-64x48", Ybr420, (64, 48), None),
        ("gen-422-64x48", Ybr422, (64, 48), None),
        ("gen-444-48x40", Ybr444, (48, 40), None),
        ("gen-420-64x48-restart2", Ybr420, (64, 48), Some(2)),
        ("gen-422-48x32-restart1", Ybr422, (48, 32), Some(1)),
        ("gen-444-40x24-restart3", Ybr444, (40, 24), Some(3)),
    ];
    specs
        .into_iter()
        .map(|(name, subsampling, (width, height), restart_interval)| {
            let rgb = j2k_test_support::gpu_bench_rgb8(width, height);
            let encoded = j2k_jpeg::encode_jpeg_baseline(
                j2k_jpeg::JpegSamples::Rgb8 {
                    data: &rgb,
                    width,
                    height,
                },
                j2k_jpeg::JpegEncodeOptions {
                    quality: 85,
                    subsampling,
                    restart_interval,
                    backend: j2k_jpeg::JpegBackend::Cpu,
                },
            )
            .unwrap_or_else(|error| panic!("encode seed {name}: {error}"));
            (name.to_string(), encoded.data)
        })
        .collect()
}

fn seed_set() -> Arc<SeedSet> {
    let mut seeds = Vec::new();
    let mut mutation_seeds = Vec::new();
    for (name, bytes) in jpeg_fixture_seed_bytes()
        .into_iter()
        .chain(generated_seed_bytes())
    {
        let fmt = output_format(&bytes);
        let expected = cpu_decode(&bytes, fmt);
        assert!(expected.is_some(), "seed {name} must decode on the CPU");
        mutation_seeds.push(JpegSeed::new(name.clone(), bytes.clone()));
        seeds.push(Seed {
            expected_rgb8: cpu_decode(&bytes, PixelFormat::Rgb8),
            name,
            bytes,
            fmt,
            expected,
        });
    }
    eprintln!("malformed-input JPEG seeds: {}", seeds.len());
    Arc::new(SeedSet {
        seeds,
        mutation_seeds,
    })
}

/// Host-side rejections run before any kernel sees the malformed bytes; the
/// rest come from, or after, device work. CPU entropy decode in the hybrid
/// route reports `Decode` before its Metal stages run.
const fn error_stage(error: &Error) -> ErrorStage {
    match error {
        Error::Decode(_)
        | Error::Encode(_)
        | Error::FastPacket { .. }
        | Error::JpegPlanCache(_)
        | Error::Buffer(_)
        | Error::BatchInfrastructure(_)
        | Error::UnsupportedBackend { .. }
        | Error::UnsupportedMetalRequest { .. }
        | Error::MetalUnavailable => ErrorStage::BeforeDevice,
        _ => ErrorStage::Device,
    }
}

/// A short error label without offsets or sizes, so counts aggregate: the
/// variant name and the message up to its first `:`, `(`, or `` ` ``, with
/// numbers replaced by `N`.
fn short_label(error: &Error) -> String {
    let debug = format!("{error:?}");
    let variant = debug
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .next()
        .unwrap_or("Unknown");
    let message = error.to_string();
    let detail = message
        .split([':', '(', '`'])
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .map(|word| {
            if word.chars().any(|c| c.is_ascii_digit()) {
                "N"
            } else {
                word
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    format!("{variant}({detail})")
}

fn error_report(error: &Error) -> CaseReport {
    let stage = error_stage(error);
    // A poisoned session lock means a panic happened inside the session.
    let unusable = matches!(error, Error::MetalStatePoisoned { .. });
    CaseReport::error(
        short_label(error),
        stage,
        unusable,
        stage == ErrorStage::Device,
    )
}

fn new_session() -> Result<MetalBackendSession, String> {
    MetalBackendSession::system_default()
        .map_err(|error| format!("a Metal device is required for this harness: {error}"))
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

fn surface_bytes(surface: &Surface) -> Result<Vec<u8>, String> {
    surface
        .as_bytes()
        .map(std::borrow::Cow::into_owned)
        .map_err(|error| format!("read Metal surface: {error}"))
}

fn fallback_finding(surface: &Surface) -> Option<String> {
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

fn surface_report(surface: &Surface) -> CaseReport {
    let report = CaseReport::new(DecodeOutcome::Ok, true);
    match fallback_finding(surface) {
        Some(detail) => report.with_finding(FindingKind::CpuFallback, detail),
        None => report,
    }
}

struct SingleImage {
    seeds: Arc<SeedSet>,
    session: MetalBackendSession,
    last_full: Option<Result<Vec<u8>, String>>,
}

impl SingleImage {
    /// Full decodes use the retained session; region and scaled decodes use
    /// the crate's default session.
    fn run(&self, decoder: &mut Decoder<'_>, op: Op, fmt: PixelFormat) -> Result<Surface, Error> {
        let (width, height) = decoder.inner().info().dimensions;
        match op {
            Op::Full => decoder.decode_to_device_with_session(fmt, &self.session),
            Op::Region => decoder.decode_request_to_device(MetalDecodeRequest::region(
                fmt,
                Rect {
                    x: width / 4,
                    y: height / 4,
                    w: (width / 2).max(1),
                    h: (height / 2).max(1),
                },
                BackendRequest::Metal,
            )),
            Op::Scaled => decoder.decode_request_to_device(MetalDecodeRequest::scaled(
                fmt,
                Downscale::Half,
                BackendRequest::Metal,
            )),
        }
    }
}

impl MalformedTarget for SingleImage {
    fn decode(&mut self, case: &MalformedCase) -> CaseReport {
        let fmt = self.seeds.get(&case.seed).fmt;
        self.last_full = None;
        let mut decoder = match Decoder::new(&case.bytes) {
            Ok(decoder) => decoder,
            Err(error) => {
                let label = format!("parse:{}", short_label(&error));
                return CaseReport::error(label, ErrorStage::BeforeDevice, false, false);
            }
        };
        let op = op_for(case);
        match self.run(&mut decoder, op, fmt) {
            Ok(surface) => {
                if matches!(op, Op::Full) {
                    self.last_full = Some(surface_bytes(&surface));
                }
                surface_report(&surface)
            }
            Err(error) => error_report(&error),
        }
    }

    fn compare_with_cpu(&mut self, case: &MalformedCase, report: CaseReport) -> CaseReport {
        if !matches!(op_for(case), Op::Full) {
            return report;
        }
        let fmt = self.seeds.get(&case.seed).fmt;
        let gpu = self.last_full.take();
        match (&report.outcome, gpu, cpu_decode(&case.bytes, fmt)) {
            (DecodeOutcome::Ok, _, None) => report.with_note("metal-ok-cpu-rejects"),
            (DecodeOutcome::Ok, Some(Ok(gpu)), Some(cpu)) if gpu != cpu => {
                report.with_note("metal-ok-differs-from-cpu")
            }
            (DecodeOutcome::Error { .. }, _, Some(_)) => {
                report.with_note("metal-error-cpu-accepts")
            }
            _ => report,
        }
    }

    fn health_check(&mut self) -> Result<(), String> {
        for name in HEALTH_SEEDS {
            let seed = self.seeds.get(name);
            let expected = seed.expected.as_ref().expect("health seed decodes on CPU");
            let mut decoder =
                Decoder::new(&seed.bytes).map_err(|error| format!("{name}: parse: {error}"))?;
            let surface = decoder
                .decode_to_device_with_session(seed.fmt, &self.session)
                .map_err(|error| format!("{name}: known-good Metal decode failed: {error:?}"))?;
            if let Some(detail) = fallback_finding(&surface) {
                return Err(format!("{name}: known-good decode: {detail}"));
            }
            if let Some(difference) = first_difference(&surface_bytes(&surface)?, expected) {
                return Err(format!("{name}: known-good Metal decode {difference}"));
            }
        }
        Ok(())
    }
}

struct Batch {
    seeds: Arc<SeedSet>,
    session: MetalBackendSession,
}

impl Batch {
    fn neighbour(seed: &Seed, result: Option<&Result<Surface, Error>>) -> CaseReport {
        let report = CaseReport::new(DecodeOutcome::Ok, true);
        match (result, &seed.expected_rgb8) {
            (Some(Ok(surface)), Some(expected)) => {
                let mut report = report;
                if let Some(detail) = fallback_finding(surface) {
                    report = report.with_finding(FindingKind::CpuFallback, detail);
                }
                match surface_bytes(surface) {
                    Ok(actual) => match first_difference(&actual, expected) {
                        Some(difference) => report.with_finding(
                            FindingKind::BatchContamination,
                            format!("valid neighbour {} {difference}", seed.name),
                        ),
                        None => report,
                    },
                    Err(detail) => report.with_finding(FindingKind::BatchContamination, detail),
                }
            }
            (Some(Err(_)), Some(_)) => report.with_note("valid-neighbour-failed"),
            (None, _) => report.with_finding(
                FindingKind::BatchContamination,
                "batch returned no result for the valid neighbour",
            ),
            (Some(_), None) => report,
        }
    }
}

impl MalformedTarget for Batch {
    fn decode(&mut self, case: &MalformedCase) -> CaseReport {
        let seed = self.seeds.get(&case.seed);
        let inputs: [&[u8]; 2] = [&case.bytes, &seed.bytes];
        let results = match decode_rgb8_batch_to_device_with_session(&inputs, &self.session) {
            Ok(Some(results)) => results,
            Ok(None) => {
                return CaseReport::error("batch-declined", ErrorStage::BeforeDevice, false, false)
            }
            Err(error) => return error_report(&error),
        };
        let mut report = match results.first() {
            Some(Ok(surface)) => surface_report(surface),
            Some(Err(error)) => error_report(error),
            None => CaseReport::error("missing-result", ErrorStage::BeforeDevice, false, false)
                .with_finding(
                    FindingKind::BatchContamination,
                    "batch returned no result for the malformed input",
                ),
        };
        let neighbour = Self::neighbour(seed, results.get(1));
        report.findings.extend(neighbour.findings);
        report.notes.extend(neighbour.notes);
        report
    }

    fn health_check(&mut self) -> Result<(), String> {
        // The batch seed set holds only seeds the RGB8 batch path accepts.
        for seed in self
            .seeds
            .seeds
            .iter()
            .filter(|seed| HEALTH_SEEDS.contains(&seed.name.as_str()))
        {
            let name = &seed.name;
            let Some(expected) = &seed.expected_rgb8 else {
                continue;
            };
            let inputs: [&[u8]; 2] = [&seed.bytes, &seed.bytes];
            let results = decode_rgb8_batch_to_device_with_session(&inputs, &self.session)
                .map_err(|error| format!("{name}: known-good batch failed: {error:?}"))?
                .ok_or_else(|| format!("{name}: known-good batch was declined"))?;
            for result in &results {
                let surface = result
                    .as_ref()
                    .map_err(|error| format!("{name}: known-good batch item failed: {error:?}"))?;
                if let Some(difference) = first_difference(&surface_bytes(surface)?, expected) {
                    return Err(format!("{name}: known-good batch decode {difference}"));
                }
            }
        }
        Ok(())
    }
}

/// The seeds whose unmodified pair the RGB8 batch path decodes, so batch
/// cases exercise that path instead of being declined.
fn batch_seed_set(seeds: &SeedSet) -> Arc<SeedSet> {
    let session = new_session().unwrap_or_else(|error| panic!("{error}"));
    let accepted = |seed: &Seed| {
        let inputs: [&[u8]; 2] = [&seed.bytes, &seed.bytes];
        seed.expected_rgb8.is_some()
            && matches!(
                decode_rgb8_batch_to_device_with_session(&inputs, &session),
                Ok(Some(results)) if results.iter().all(Result::is_ok)
            )
    };
    let (kept, mutation_seeds): (Vec<_>, Vec<_>) = seeds
        .seeds
        .iter()
        .zip(&seeds.mutation_seeds)
        .filter(|(seed, _)| accepted(seed))
        .map(|(seed, mutation)| (seed.clone(), mutation.clone()))
        .unzip();
    assert!(
        kept.iter()
            .any(|seed| HEALTH_SEEDS.contains(&seed.name.as_str())),
        "no health seed decodes through the RGB8 batch path"
    );
    eprintln!("RGB8 batch seeds: {}", kept.len());
    Arc::new(SeedSet {
        seeds: kept,
        mutation_seeds,
    })
}

fn select(config: &MalformedConfig, seeds: &SeedSet) -> Vec<MalformedCase> {
    select_cases(
        config,
        "jpeg",
        |count| jpeg_cases(&seeds.mutation_seeds, count),
        |id| jpeg_case_by_id(&seeds.mutation_seeds, id),
    )
}

#[test]
#[ignore = "malformed-input GPU harness; needs a Metal device and fails without one; run with --ignored --nocapture"]
fn explicit_metal_jpeg_decode_survives_malformed_inputs() {
    let config = MalformedConfig::from_env(DEFAULT_SINGLE_CASES);
    let seeds = seed_set();
    let cases = select(&config, &seeds);
    let factory: TargetFactory = Arc::new(move || {
        Ok(Box::new(SingleImage {
            seeds: Arc::clone(&seeds),
            session: new_session()?,
            last_full: None,
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases("j2k-jpeg-metal single-image", &factory, &cases, &config);
    tally.assert_no_findings();
}

#[test]
#[ignore = "malformed-input GPU harness; needs a Metal device and fails without one; run with --ignored --nocapture"]
fn explicit_metal_jpeg_batch_decode_survives_malformed_inputs() {
    let config = MalformedConfig::from_env(DEFAULT_BATCH_CASES);
    let seeds = batch_seed_set(&seed_set());
    let cases = select(&config, &seeds);
    let factory: TargetFactory = Arc::new(move || {
        Ok(Box::new(Batch {
            seeds: Arc::clone(&seeds),
            session: new_session()?,
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases("j2k-jpeg-metal batch", &factory, &cases, &config);
    tally.assert_no_findings();
}
