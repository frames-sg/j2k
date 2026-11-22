// SPDX-License-Identifier: MIT OR Apache-2.0

//! Malformed-input robustness harness for explicit CUDA JPEG decodes.
//!
//! Each case is a deterministic mutation of a valid JPEG seed (see
//! `j2k_test_support::malformed`). Every call must return `Ok` with a
//! CUDA-resident surface or a typed error within the time limits, must not
//! panic, must keep the session's device memory bounded, and must leave the
//! session able to decode known-good images exactly as the CPU does. Every
//! result is compared with the CPU decode of the same request: CUDA must
//! decode exactly what the CPU decodes, to the same bytes, except inputs it
//! rejects as unsupported. The batch test decodes a malformed tile and a
//! valid one through one session call and compares both with the CPU.
//!
//! ```text
//! cargo test --profile gpu-quick -p j2k-jpeg-cuda --features cuda-runtime \
//!   --test malformed_input -- --ignored --nocapture
//! ```
//!
//! Without a CUDA device, or without the `cuda-runtime` feature and real
//! kernels, the tests fail rather than skip.

use std::sync::Arc;

use j2k_core::{
    BackendKind, BackendRequest, CodecError, DeviceSubmission, DeviceSurface, Downscale,
    ImageDecodeSubmit, PixelFormat, Rect, SurfaceResidency,
};
use j2k_jpeg::DecodeRequest;
use j2k_jpeg_cuda::{Codec, CudaSession, Decoder, Error, Surface};
use j2k_test_support::malformed::{
    first_difference, jpeg_case_by_id, jpeg_cases, jpeg_fixture_seed_bytes, run_malformed_cases,
    select_cases, CaseReport, CpuOutput, CpuReference, DeviceMemory, ErrorStage, FindingKind,
    GpuOutput, JpegSeed, MalformedCase, MalformedConfig, MalformedTarget, SeedExclusion,
    SplitMix64, TargetFactory,
};

const DEFAULT_SINGLE_CASES: usize = 2_000;
const DEFAULT_BATCH_CASES: usize = 800;
/// Seeds the session check decodes after errors and periodically: the
/// J2K-owned 4:2:0, 4:2:2, and restart-interval 4:4:4 kernels.
const HEALTH_SEEDS: &[&str] = &[
    "baseline-420-16x16",
    "baseline-422-16x8",
    "baseline-444-restart-67x45",
];

#[derive(Clone)]
struct Seed {
    name: String,
    bytes: Vec<u8>,
    fmt: PixelFormat,
    /// CPU full decode in `fmt`.
    expected: Option<Vec<u8>>,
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

/// Variant name and message prefix with numbers replaced by `N`, so counts
/// aggregate.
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

/// `launched` comes from the session's kernel-launch counter, so the stage
/// is exact: an error after a launch is a device-stage error.
fn error_report(error: &Error, launched: bool) -> CaseReport {
    let stage = if launched {
        ErrorStage::Device
    } else {
        ErrorStage::BeforeDevice
    };
    let label = short_label(error);
    // A poisoned session lock means a panic happened inside the session.
    let unusable = label.contains("Poisoned");
    let report = CaseReport::error(label, stage, unusable, launched);
    match unsupported_reason(error) {
        Some(reason) => report.unsupported(reason),
        None => report,
    }
}

/// The reason, when `error` is one CUDA documents as unsupported input.
fn unsupported_reason(error: &Error) -> Option<String> {
    error.is_unsupported().then(|| short_label(error))
}

#[cfg(feature = "cuda-runtime")]
fn launches(session: &CudaSession) -> u64 {
    session
        .cuda_context_diagnostics()
        .map_or(0, |diagnostics| diagnostics.kernel_launches)
}

#[cfg(not(feature = "cuda-runtime"))]
fn launches(_session: &CudaSession) -> u64 {
    0
}

#[cfg(feature = "cuda-runtime")]
fn memory(session: &CudaSession) -> Option<DeviceMemory> {
    let diagnostics = session.cuda_context_diagnostics().ok()?;
    Some(DeviceMemory {
        live_bytes: diagnostics.live_device_bytes,
        peak_bytes: diagnostics.peak_live_device_bytes,
    })
}

#[cfg(not(feature = "cuda-runtime"))]
fn memory(_session: &CudaSession) -> Option<DeviceMemory> {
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

fn surface_bytes(surface: &Surface) -> Result<Vec<u8>, String> {
    let (width, _) = surface.dimensions();
    let stride = width as usize * surface.pixel_format().bytes_per_pixel();
    let mut out = vec![0u8; surface.byte_len()];
    surface
        .download_into(&mut out, stride)
        .map_err(|error| format!("download CUDA surface: {error}"))?;
    Ok(out)
}

fn fallback_finding(surface: &Surface) -> Option<String> {
    let dispatched = surface
        .cuda_surface()
        .is_some_and(|cuda| cuda.stats().kernel_dispatches() > 0);
    (surface.backend_kind() != BackendKind::Cuda
        || surface.residency() != SurfaceResidency::CudaResidentDecode
        || !dispatched)
        .then(|| {
            format!(
                "explicit CUDA returned {:?} / {:?}, kernels dispatched: {dispatched}",
                surface.backend_kind(),
                surface.residency()
            )
        })
}

fn surface_report(surface: &Surface, launched: bool) -> CaseReport {
    let report = CaseReport::decoded(surface_bytes(surface), launched);
    match fallback_finding(surface) {
        Some(detail) => report.with_finding(FindingKind::CpuFallback, detail),
        None => report,
    }
}

fn submit(
    bytes: &[u8],
    session: &mut CudaSession,
    op: Op,
    fmt: PixelFormat,
) -> Result<Surface, Error> {
    let mut decoder = Decoder::new(bytes)?;
    let (width, height) = j2k_jpeg::Decoder::new(bytes)?.info().dimensions;
    let cuda = BackendRequest::Cuda;
    let submitted = match op {
        Op::Full => decoder.submit_to_device(session, fmt, cuda)?,
        Op::Region => {
            decoder.submit_region_to_device(session, fmt, region_of((width, height)), cuda)?
        }
        Op::Scaled => decoder.submit_scaled_to_device(session, fmt, Downscale::Half, cuda)?,
    };
    submitted.wait()
}

struct SingleImage {
    seeds: Arc<SeedSet>,
    session: CudaSession,
}

impl MalformedTarget for SingleImage {
    fn decode(&mut self, case: &MalformedCase) -> CaseReport {
        let fmt = self.seeds.get(&case.seed).fmt;
        if let Err(error) = Decoder::new(&case.bytes) {
            let label = format!("parse:{}", short_label(&error));
            let report = CaseReport::error(label, ErrorStage::BeforeDevice, false, false);
            return match unsupported_reason(&error) {
                Some(reason) => report.unsupported(reason),
                None => report,
            };
        }
        let before = launches(&self.session);
        let result = submit(&case.bytes, &mut self.session, op_for(case), fmt);
        let launched = launches(&self.session) > before;
        match result {
            Ok(surface) => surface_report(&surface, launched),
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
            let surface = submit(&seed.bytes, &mut self.session, Op::Full, seed.fmt)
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
        memory(&self.session)
    }
}

struct Batch {
    seeds: Arc<SeedSet>,
    session: CudaSession,
}

impl Batch {
    /// The valid neighbour decoded in a batch of its own.
    fn neighbour_alone(&mut self, seed: &Seed) -> GpuOutput {
        let inputs: [&[u8]; 1] = [&seed.bytes];
        match Codec::decode_tiles_to_device_with_session(
            &inputs,
            seed.fmt,
            BackendRequest::Cuda,
            &mut self.session,
        ) {
            Ok(batch) => batch.as_slice().first().map_or_else(
                || GpuOutput::Failed {
                    kind: "missing-result".to_string(),
                    unsupported: None,
                },
                |surface| GpuOutput::Decoded(surface_bytes(surface)),
            ),
            Err(error) => GpuOutput::Failed {
                kind: short_label(&error),
                unsupported: unsupported_reason(&error),
            },
        }
    }
}

impl MalformedTarget for Batch {
    fn decode(&mut self, case: &MalformedCase) -> CaseReport {
        let seeds = Arc::clone(&self.seeds);
        let seed = seeds.get(&case.seed);
        let inputs: [&[u8]; 2] = [&case.bytes, &seed.bytes];
        let before = launches(&self.session);
        let result = Codec::decode_tiles_to_device_with_session(
            &inputs,
            seed.fmt,
            BackendRequest::Cuda,
            &mut self.session,
        );
        let launched = launches(&self.session) > before;
        let batch = match result {
            // The call returns the first failing tile's error and no
            // surfaces (see `decode_tiles_to_device_with_session`), so the
            // neighbour is decoded again alone and that result is checked.
            Err(error) => {
                let neighbour = self.neighbour_alone(seed);
                return error_report(&error, launched)
                    .with_note("tile-batch-failed-as-a-whole")
                    .with_neighbour(neighbour);
            }
            Ok(batch) => batch,
        };
        let surfaces = batch.as_slice();
        let Some(malformed) = surfaces.first() else {
            return CaseReport::error("missing-result", ErrorStage::BeforeDevice, false, launched)
                .with_finding(
                    FindingKind::BatchContamination,
                    "batch returned no surface for the malformed input",
                );
        };
        let mut report = surface_report(malformed, launched);
        let neighbour = match surfaces.get(1) {
            Some(neighbour) => {
                if let Some(detail) = fallback_finding(neighbour) {
                    report = report.with_finding(FindingKind::CpuFallback, detail);
                }
                GpuOutput::Decoded(surface_bytes(neighbour))
            }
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
            case: cpu_output(cpu_request(&case.bytes, Op::Full, seed.fmt)),
            neighbour: seed.expected.clone().map(CpuOutput::Decoded),
        }
    }

    fn health_check(&mut self) -> Result<(), String> {
        for name in HEALTH_SEEDS {
            let seed = self.seeds.get(name);
            let expected = seed.expected.as_ref().expect("health seed decodes on CPU");
            let inputs: [&[u8]; 2] = [&seed.bytes, &seed.bytes];
            let batch = Codec::decode_tiles_to_device_with_session(
                &inputs,
                seed.fmt,
                BackendRequest::Cuda,
                &mut self.session,
            )
            .map_err(|error| format!("{name}: known-good batch failed: {error:?}"))?;
            for surface in batch.as_slice() {
                if let Some(difference) = first_difference(&surface_bytes(surface)?, expected) {
                    return Err(format!("{name}: known-good batch decode {difference}"));
                }
            }
        }
        Ok(())
    }

    fn device_memory(&mut self) -> Option<DeviceMemory> {
        memory(&self.session)
    }
}

/// The seeds cases use: every seed except those CUDA rejects unmodified as
/// unsupported, which are returned with the reason so the run reports them.
/// A seed CUDA fails on for any other reason, or decodes without its own
/// kernels, stays, so its identity case reports the failure.
fn cuda_seed_set(seeds: &SeedSet) -> (Arc<SeedSet>, Vec<SeedExclusion>) {
    let mut session = CudaSession::default();
    let mut unsupported = |seed: &Seed| {
        submit(&seed.bytes, &mut session, Op::Full, seed.fmt)
            .err()
            .and_then(|error| unsupported_reason(&error))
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
                    reason: format!("CUDA rejects it as unsupported: {reason}"),
                });
                false
            }
            None => true,
        })
        .map(|(seed, mutation)| (seed.clone(), mutation.clone()))
        .unzip();
    assert!(
        HEALTH_SEEDS
            .iter()
            .all(|name| kept.iter().any(|seed| seed.name == *name)),
        "every health seed must decode on CUDA; kept {:?}",
        kept.iter().map(|seed| &seed.name).collect::<Vec<_>>()
    );
    eprintln!(
        "CUDA JPEG seeds: {} ({} excluded as unsupported)",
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
#[ignore = "malformed-input GPU harness; needs a CUDA device and fails without one; run with --ignored --nocapture"]
fn explicit_cuda_jpeg_decode_survives_malformed_inputs() {
    let config = MalformedConfig::from_env(DEFAULT_SINGLE_CASES);
    let (seeds, excluded) = cuda_seed_set(&seed_set());
    let cases = select(&config, &seeds);
    let factory: TargetFactory = Arc::new(move || {
        Ok(Box::new(SingleImage {
            seeds: Arc::clone(&seeds),
            session: CudaSession::default(),
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases(
        "j2k-jpeg-cuda single-image",
        &factory,
        &cases,
        &excluded,
        &config,
    );
    tally.assert_no_findings();
}

#[test]
#[ignore = "malformed-input GPU harness; needs a CUDA device and fails without one; run with --ignored --nocapture"]
fn explicit_cuda_jpeg_batch_decode_survives_malformed_inputs() {
    let config = MalformedConfig::from_env(DEFAULT_BATCH_CASES);
    let (seeds, excluded) = cuda_seed_set(&seed_set());
    let cases = select(&config, &seeds);
    let factory: TargetFactory = Arc::new(move || {
        Ok(Box::new(Batch {
            seeds: Arc::clone(&seeds),
            session: CudaSession::default(),
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases("j2k-jpeg-cuda batch", &factory, &cases, &excluded, &config);
    tally.assert_no_findings();
}
