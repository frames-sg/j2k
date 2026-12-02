// SPDX-License-Identifier: MIT OR Apache-2.0

//! Malformed-input robustness harness for explicit Metal JPEG decodes.
//!
//! Each case is a deterministic mutation of a valid JPEG seed (see
//! `j2k_test_support::malformed`). Every call must return `Ok` with a
//! Metal-resident surface or a typed error within the time limits, must not
//! panic, and must leave the session able to decode known-good images
//! exactly as the CPU does. Every result is compared with the CPU decode of
//! the same request: Metal must decode exactly what the CPU decodes, to the
//! same bytes, except inputs it rejects as unsupported. The batch test
//! decodes a valid image beside each malformed one in one RGB8 batch and
//! compares both with the CPU.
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
    BackendKind, BackendRequest, CodecError, DeviceSurface, Downscale, PixelFormat, Rect,
    SurfaceResidency,
};
use j2k_jpeg::DecodeRequest;
use j2k_jpeg_metal::{
    decode_rgb8_batch_to_device_with_session, Decoder, Error, MetalBackendSession,
    MetalDecodeRequest, Surface,
};
use j2k_test_support::malformed::{
    first_difference, jpeg_case_by_id, jpeg_cases, jpeg_fixture_seed_bytes, run_malformed_cases,
    select_cases, CaseReport, CpuOutput, CpuReference, ErrorStage, FindingKind, GpuOutput,
    JpegSeed, MalformedCase, MalformedConfig, MalformedTarget, SeedExclusion, SplitMix64,
    TargetFactory,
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
    cpu_request(bytes, Op::Full, fmt).ok()
}

/// The CPU decode of `op` on `bytes`, or the CPU's error label.
fn cpu_request(bytes: &[u8], op: Op, fmt: PixelFormat) -> Result<Vec<u8>, String> {
    let label =
        |error: &j2k_jpeg::JpegError| numbers_replaced(&format!("{error:?}"), &error.to_string());
    let decoder =
        j2k_jpeg::Decoder::new(bytes).map_err(|error| format!("parse:{}", label(&error)))?;
    let request = match op {
        Op::Full => DecodeRequest::full(fmt),
        Op::Region => {
            let roi = region_of(decoder.info().dimensions);
            DecodeRequest::region(
                fmt,
                j2k_jpeg::Rect {
                    x: roi.x,
                    y: roi.y,
                    w: roi.w,
                    h: roi.h,
                },
            )
        }
        Op::Scaled => DecodeRequest::scaled(fmt, Downscale::Half),
    };
    decoder
        .decode_request(request)
        .map(|(pixels, _)| pixels)
        .map_err(|error| label(&error))
}

fn cpu_output(result: Result<Vec<u8>, String>) -> CpuOutput {
    match result {
        Ok(bytes) => CpuOutput::Decoded(bytes),
        Err(label) => CpuOutput::Rejected(label),
    }
}

/// The region a region case decodes: the middle half of each axis.
const fn region_of(dims: (u32, u32)) -> Rect {
    Rect {
        x: dims.0 / 4,
        y: dims.1 / 4,
        w: if dims.0 / 2 > 0 { dims.0 / 2 } else { 1 },
        h: if dims.1 / 2 > 0 { dims.1 / 2 } else { 1 },
    }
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
/// variant name and the message up to its first `(` or `` ` ``, with numbers
/// replaced by `N`.
fn short_label(error: &Error) -> String {
    numbers_replaced(&format!("{error:?}"), &error.to_string())
}

/// `Variant(message prefix)` from an error's `Debug` and `Display` forms.
fn numbers_replaced(debug: &str, message: &str) -> String {
    let variant = debug
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .next()
        .unwrap_or("Unknown");
    let detail = message
        .split(['(', '`'])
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
    let report = CaseReport::error(
        short_label(error),
        stage,
        unusable,
        stage == ErrorStage::Device,
    );
    match unsupported_reason(error) {
        Some(reason) => report.unsupported(reason),
        None => report,
    }
}

/// The reason, when `error` is one Metal documents as unsupported input.
fn unsupported_reason(error: &Error) -> Option<String> {
    error.is_unsupported().then(|| short_label(error))
}

fn failed_output(error: &Error) -> GpuOutput {
    GpuOutput::Failed {
        kind: short_label(error),
        unsupported: unsupported_reason(error),
    }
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

fn surface_report(surface: &Surface) -> CaseReport {
    let report = CaseReport::decoded(surface_bytes(surface), true);
    match fallback_finding(surface) {
        Some(detail) => report.with_finding(FindingKind::CpuFallback, detail),
        None => report,
    }
}

struct SingleImage {
    seeds: Arc<SeedSet>,
    session: MetalBackendSession,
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
                region_of((width, height)),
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
        let mut decoder = match Decoder::new(&case.bytes) {
            Ok(decoder) => decoder,
            Err(error) => {
                let label = format!("parse:{}", short_label(&error));
                let report = CaseReport::error(label, ErrorStage::BeforeDevice, false, false);
                return match unsupported_reason(&error) {
                    Some(reason) => report.unsupported(reason),
                    None => report,
                };
            }
        };
        match self.run(&mut decoder, op_for(case), fmt) {
            Ok(surface) => surface_report(&surface),
            Err(error) => error_report(&error),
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

impl MalformedTarget for Batch {
    fn decode(&mut self, case: &MalformedCase) -> CaseReport {
        let seed = self.seeds.get(&case.seed);
        let inputs: [&[u8]; 2] = [&case.bytes, &seed.bytes];
        let results = match decode_rgb8_batch_to_device_with_session(&inputs, &self.session) {
            Ok(Some(results)) => results,
            Ok(None) => {
                return CaseReport::error("batch-declined", ErrorStage::BeforeDevice, false, false)
                    .unsupported("the RGB8 batch path declined the request")
            }
            Err(error) => return error_report(&error),
        };
        let report = match results.first() {
            Some(Ok(surface)) => surface_report(surface),
            Some(Err(error)) => error_report(error),
            None => CaseReport::error("missing-result", ErrorStage::BeforeDevice, false, false)
                .with_finding(
                    FindingKind::BatchContamination,
                    "batch returned no result for the malformed input",
                ),
        };
        if seed.expected_rgb8.is_none() {
            return report;
        }
        let neighbour = match results.get(1) {
            Some(Ok(surface)) => match fallback_finding(surface) {
                Some(detail) => {
                    return report
                        .with_finding(FindingKind::CpuFallback, detail)
                        .with_neighbour(GpuOutput::Decoded(surface_bytes(surface)));
                }
                None => GpuOutput::Decoded(surface_bytes(surface)),
            },
            Some(Err(error)) => failed_output(error),
            None => GpuOutput::Failed {
                kind: "missing-result".to_string(),
                unsupported: None,
            },
        };
        report.with_neighbour(neighbour)
    }

    fn cpu_reference(&mut self, case: &MalformedCase) -> CpuReference {
        let seed = self.seeds.get(&case.seed);
        CpuReference {
            case: cpu_output(cpu_request(&case.bytes, Op::Full, PixelFormat::Rgb8)),
            neighbour: seed.expected_rgb8.clone().map(CpuOutput::Decoded),
        }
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

/// The seeds batch cases use: every seed except those whose unmodified pair
/// the RGB8 batch path rejects as unsupported, which are returned with the
/// reason so the run reports them. A seed the batch path fails on for any
/// other reason stays, so its identity case reports the failure.
fn batch_seed_set(seeds: &SeedSet) -> (Arc<SeedSet>, Vec<SeedExclusion>) {
    let session = new_session().unwrap_or_else(|error| panic!("{error}"));
    let unsupported = |seed: &Seed| {
        let inputs: [&[u8]; 2] = [&seed.bytes, &seed.bytes];
        match decode_rgb8_batch_to_device_with_session(&inputs, &session) {
            Ok(Some(results)) => results
                .iter()
                .find_map(|result| result.as_ref().err().and_then(unsupported_reason)),
            Ok(None) => Some("the RGB8 batch path declined the request".to_string()),
            Err(error) => unsupported_reason(&error),
        }
    };
    let mut excluded = Vec::new();
    let (kept, mutation_seeds): (Vec<_>, Vec<_>) = seeds
        .seeds
        .iter()
        .zip(&seeds.mutation_seeds)
        .filter(|(seed, _)| match unsupported(seed) {
            Some(reason) => {
                excluded.push(SeedExclusion {
                    seed: seed.name.clone(),
                    reason: format!("the RGB8 batch path rejects it as unsupported: {reason}"),
                });
                false
            }
            None => true,
        })
        .map(|(seed, mutation)| (seed.clone(), mutation.clone()))
        .unzip();
    assert!(
        kept.iter()
            .any(|seed| HEALTH_SEEDS.contains(&seed.name.as_str()) && seed.expected_rgb8.is_some()),
        "no health seed decodes through the RGB8 batch path"
    );
    eprintln!(
        "RGB8 batch seeds: {} ({} excluded)",
        kept.len(),
        excluded.len()
    );
    (
        Arc::new(SeedSet {
            seeds: kept,
            mutation_seeds,
        }),
        excluded,
    )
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
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases(
        "j2k-jpeg-metal single-image",
        &factory,
        &cases,
        &[],
        &config,
    );
    tally.assert_no_findings();
}

#[test]
#[ignore = "malformed-input GPU harness; needs a Metal device and fails without one; run with --ignored --nocapture"]
fn explicit_metal_jpeg_batch_decode_survives_malformed_inputs() {
    let config = MalformedConfig::from_env(DEFAULT_BATCH_CASES);
    let (seeds, excluded) = batch_seed_set(&seed_set());
    let cases = select(&config, &seeds);
    let factory: TargetFactory = Arc::new(move || {
        Ok(Box::new(Batch {
            seeds: Arc::clone(&seeds),
            session: new_session()?,
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases("j2k-jpeg-metal batch", &factory, &cases, &excluded, &config);
    tally.assert_no_findings();
}
