// SPDX-License-Identifier: MIT OR Apache-2.0

//! Full decodes of tiled images whose output is larger than one Metal
//! allocation (512 MiB), which Metal keeps in row bands.
//!
//! The two seeds, classic and HTJ2K, are 9472 x 9472 12-bit RGB in
//! 1024 x 1024 tiles: 538 MB of RGB16, two bands, the second starting
//! inside a tile row. Each case is a full RGB16 decode read back with
//! `Surface::download_into`, compared with the CPU's. Where the CPU refuses
//! the full decode for its working-memory limit, the reference is the CPU's
//! region decodes of the image's rows, a band at a time. The cases are large,
//! so the count comes from `J2K_MALFORMED_BANDED_CASES` (default
//! [`DEFAULT_CASES`]) instead of `J2K_MALFORMED_CASES`, and the host memory
//! limit defaults to 4 GiB:
//!
//! ```text
//! cargo test --profile gpu-quick -p j2k-metal --test malformed_input -- --ignored --nocapture --test-threads=1 --exact explicit_metal_banded_output_survives_malformed_inputs
//! J2K_MALFORMED_BANDED_CASES=64 cargo test ...   # longer run
//! ```

use std::sync::Arc;

use j2k::J2kScratchPool;
use j2k_core::Rect;
use j2k_test_support::malformed::j2k_reference::select_where;
use j2k_test_support::malformed::{
    run_malformed_cases, CaseReport, CpuReference, ErrorStage, FindingKind, J2kSeed, J2kTargets,
    MalformedCase, MalformedConfig, MalformedTarget, TargetFactory,
};

use super::{
    check_known_good, cpu_output, cpu_request, error_kind, error_report, fallback_finding,
    new_session, request_for, seed_set, short_label, unsupported_reason, DeviceSurface, J2kDecoder,
    MetalBackendSession, Op, PixelFormat, SeedSet,
};

/// Every banded seed's name starts with this.
const SEED_PREFIX: &str = "gen-banded-";
const SIZE: (u32, u32) = (9472, 9472);
const TILE: (u32, u32) = (1024, 1024);
const BIT_DEPTH: u8 = 12;
const FMT: PixelFormat = PixelFormat::Rgb16;
const DEFAULT_CASES: usize = 32;
const CASES_ENV: &str = "J2K_MALFORMED_BANDED_CASES";
/// Host memory growth allowed unless `J2K_MALFORMED_MEMORY_LIMIT_MB` is
/// set: a case holds the Metal output, its download, and the CPU's output
/// and working memory, over 2 GiB together.
const DEFAULT_MEMORY_LIMIT_BYTES: u64 = 4 << 30;
/// Rows of each region decode of a CPU reference built in bands (see
/// [`cpu_full`]).
const CPU_BAND_ROWS: u32 = 1024;
/// A case whose mutated size makes its full output larger than this decodes
/// at half size instead, so the harness never reads back gigabytes.
const MAX_FULL_OUTPUT_BYTES: usize = 1 << 30;

/// Whether case id `id` names a banded seed.
pub(super) fn names_banded_seed(id: &str) -> bool {
    id.split('/')
        .nth(1)
        .is_some_and(|seed| seed.starts_with(SEED_PREFIX))
}

/// 12-bit samples, little-endian: a gradient with a little texture, so each
/// tile codes several bit planes but the codestream stays small.
fn samples() -> Vec<u8> {
    let (width, height) = SIZE;
    let mut out = Vec::with_capacity(width as usize * height as usize * 3 * 2);
    for y in 0..height {
        for x in 0..width {
            for component in 0..3u32 {
                let gradient = (x * 3 + y * 2 + component * 700) % 4096;
                let texture = (x ^ y).wrapping_mul(2_654_435_761) >> 29;
                let value = u16::try_from((gradient + texture).min(4095)).unwrap_or(4095);
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    out
}

fn banded_seeds() -> Vec<J2kSeed> {
    let started = std::time::Instant::now();
    let pixels = samples();
    let options = j2k_native::EncodeOptions {
        reversible: true,
        num_decomposition_levels: 3,
        tile_size: Some(TILE),
        // Checking the HTJ2K codestream decodes the whole image at once,
        // past the native decoder's working-memory cap.
        validate_high_throughput_codestream: false,
        ..j2k_native::EncodeOptions::default()
    };
    let (width, height) = SIZE;
    let seeds = [
        ("gen-banded-classic-rgb12-53-tiles", false),
        ("gen-banded-ht-rgb12-53-tiles", true),
    ]
    .into_iter()
    .map(|(name, ht)| {
        let encode = if ht {
            j2k_native::encode_htj2k
        } else {
            j2k_native::encode
        };
        let bytes = encode(&pixels, width, height, 3, BIT_DEPTH, false, &options)
            .unwrap_or_else(|error| panic!("encode seed {name}: {error}"));
        J2kSeed::new(name.to_string(), bytes, J2kTargets::default())
    })
    .collect::<Vec<_>>();
    eprintln!(
        "banded seeds: {} encoded in {:.1}s ({} bytes)",
        seeds.len(),
        started.elapsed().as_secs_f64(),
        seeds.iter().map(|seed| seed.bytes.len()).sum::<usize>()
    );
    seeds
}

/// The operation of a banded case on an image of `dims`: the full image, or
/// half size when the full output would pass [`MAX_FULL_OUTPUT_BYTES`].
fn op_for_dims(dims: (u32, u32)) -> Op {
    let bytes = (dims.0 as usize)
        .checked_mul(dims.1 as usize)
        .and_then(|pixels| pixels.checked_mul(FMT.bytes_per_pixel()));
    if bytes.is_some_and(|bytes| bytes <= MAX_FULL_OUTPUT_BYTES) {
        Op::Full
    } else {
        Op::Scaled
    }
}

/// The CPU's full RGB16 decode of `bytes`, tightly packed, or its error
/// label. Where it refuses the decode for its working-memory limit (an image
/// whose rows it can't stream, one with a grid offset for example, holds
/// every component of the whole image, past 512 MiB here), the reference is
/// its region decodes of [`CPU_BAND_ROWS`] rows at a time, as Metal decodes
/// such an image a group of tiles at a time. A band the CPU rejects rejects
/// the image.
fn cpu_full(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let label = |error: &j2k::J2kError| short_label(&format!("{error:?}"), &error.to_string());
    let mut cpu =
        j2k::J2kDecoder::new(bytes).map_err(|error| format!("parse:{}", label(&error)))?;
    let (width, height) = cpu.info().dimensions;
    let stride = width as usize * FMT.bytes_per_pixel();
    let mut out = vec![0u8; stride * height as usize];
    match cpu.decode_into(&mut out, stride, FMT) {
        Ok(_) => return Ok(out),
        Err(j2k::J2kError::ResourceLimit { .. }) => {}
        Err(error) => return Err(label(&error)),
    }
    let mut pool = J2kScratchPool::default();
    for y in (0..height).step_by(CPU_BAND_ROWS as usize) {
        let rows = CPU_BAND_ROWS.min(height - y);
        let band = &mut out[y as usize * stride..(y + rows) as usize * stride];
        let roi = Rect {
            x: 0,
            y,
            w: width,
            h: rows,
        };
        cpu.decode_region_into(&mut pool, band, stride, FMT, roi)
            .map_err(|error| label(&error))?;
    }
    Ok(out)
}

/// The surface's pixels through `download_into`, which reads a banded
/// surface as well as a single buffer.
fn downloaded(surface: &j2k_metal::Surface) -> Result<Vec<u8>, String> {
    let (width, height) = surface.dimensions();
    let stride = width as usize * surface.pixel_format().bytes_per_pixel();
    let mut out = vec![0u8; stride * height as usize];
    surface
        .download_into(&mut out, stride)
        .map(|()| out)
        .map_err(|error| format!("download the Metal surface: {error}"))
}

struct Banded {
    health: Arc<SeedSet>,
    session: MetalBackendSession,
}

impl MalformedTarget for Banded {
    fn decode(&mut self, case: &MalformedCase) -> CaseReport {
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
        let result = decoder.decode_request_to_device_with_session(
            request_for(op_for_dims(dims), FMT, dims),
            &self.session,
        );
        match result {
            Ok(surface) => {
                let mut report = CaseReport::decoded(downloaded(&surface), true);
                if surface.resident_metal_image().is_none() {
                    report = report.with_note("banded-output");
                }
                match fallback_finding(&surface) {
                    Some(detail) => report.with_finding(FindingKind::CpuFallback, detail),
                    None => report,
                }
            }
            Err(error) => error_report(&error),
        }
    }

    fn cpu_reference(&mut self, case: &MalformedCase) -> CpuReference {
        let op = j2k::J2kDecoder::new(&case.bytes)
            .map_or(Op::Full, |cpu| op_for_dims(cpu.info().dimensions));
        let result = match op {
            Op::Full => cpu_full(&case.bytes),
            op => cpu_request(&case.bytes, op, FMT),
        };
        CpuReference::single(cpu_output(result))
    }

    fn health_check(&mut self) -> Result<(), String> {
        check_known_good(&self.session, &self.health)
    }
}

#[test]
#[ignore = "malformed-input GPU harness over 512 MiB outputs; needs a Metal device and fails without one; run with --ignored --nocapture"]
fn explicit_metal_banded_output_survives_malformed_inputs() {
    let mut config = MalformedConfig::from_env(DEFAULT_CASES);
    config.cases = std::env::var(CASES_ENV).map_or(DEFAULT_CASES, |value| {
        value
            .trim()
            .parse()
            .unwrap_or_else(|error| panic!("{CASES_ENV}={value:?} is not a count: {error}"))
    });
    if std::env::var_os("J2K_MALFORMED_MEMORY_LIMIT_MB").is_none() {
        config.memory_limit_bytes = DEFAULT_MEMORY_LIMIT_BYTES;
    }
    if !config.only.is_empty() && !config.only.iter().any(|id| names_banded_seed(id)) {
        eprintln!("J2K_MALFORMED_CASE names no banded case; nothing to run");
        return;
    }
    let seeds = banded_seeds();
    let cases = select_where(&config, &seeds, names_banded_seed);
    let health = seed_set();
    let factory: TargetFactory = Arc::new(move || {
        Ok(Box::new(Banded {
            health: Arc::clone(&health),
            session: new_session()?,
        }) as Box<dyn MalformedTarget>)
    });
    let tally = run_malformed_cases("j2k-metal banded", &factory, &cases, &[], &config);
    tally.assert_no_findings();
    // The identity cases decode the seeds as they are.
    assert!(
        !config.only.is_empty() || tally.notes.contains_key("banded-output"),
        "no case produced a banded output, so the run did not test one"
    );
}
