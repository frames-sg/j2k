// SPDX-License-Identifier: MIT OR Apache-2.0

//! CPU reference decodes and seed selection for j2k adapter tests.

use super::reference::{error_label, region_of, Op};
use super::{
    generated_j2k_seed_bytes, j2k_case_by_id, j2k_cases, j2k_fixture_seed_bytes,
    j2k_fuzz_corpus_seeds, j2k_regression_cases, select_cases, J2kSeed, J2kTargets, MalformedCase,
    MalformedConfig, J2K_REGRESSION_CASE_IDS,
};
use ::j2k::{
    BatchDecodeOptions, BatchItemError, BatchLayout, CpuBatchDecoder, CpuBatchSamples,
    EncodedImage, J2kScratchPool,
};
use j2k_core::{CodecError, Downscale, PixelFormat, Rect};
use std::sync::Arc;

pub struct Seed {
    pub name: String,
    pub bytes: Arc<[u8]>,
    pub fmt: PixelFormat,
    /// CPU full decode in `fmt`, when the CPU accepts the seed.
    pub expected: Option<Vec<u8>>,
}

/// Seeds shared by every target the factory builds.
pub struct SeedSet {
    pub seeds: Vec<Seed>,
    pub mutation_seeds: Vec<J2kSeed>,
}

impl SeedSet {
    ///
    /// # Panics
    ///
    /// Panics if the named seed is absent.
    pub fn get(&self, name: &str) -> &Seed {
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
    cpu_request(bytes, Op::Full, fmt).ok()
}

/// The CPU decode of `op` on `bytes` as tightly packed rows, or the CPU's
/// error label.
///
/// # Errors
///
/// Returns the CPU decoder’s error label if parsing or decoding fails.
pub fn cpu_request(bytes: &[u8], op: Op, fmt: PixelFormat) -> Result<Vec<u8>, String> {
    let label = |error: &j2k::J2kError| short_label(&format!("{error:?}"), &error.to_string());
    let mut cpu =
        j2k::J2kDecoder::new(bytes).map_err(|error| format!("parse:{}", label(&error)))?;
    let dims = cpu.info().dimensions;
    let bpp = fmt.bytes_per_pixel();
    let mut pool = J2kScratchPool::default();
    match op {
        Op::Full => {
            let stride = dims.0 as usize * bpp;
            let mut out = vec![0u8; stride * dims.1 as usize];
            // The outcome says what the decode wrote: the image area, or the
            // smaller grid of components that all share one subsampling.
            cpu.decode_into(&mut out, stride, fmt)
                .map(|outcome| packed_rows(&out, stride, outcome.decoded, bpp))
                .map_err(|error| label(&error))
        }
        Op::Region => {
            let roi = region_of(dims);
            let stride = roi.w as usize * bpp;
            let mut out = vec![0u8; stride * roi.h as usize];
            // The outcome says what the decode wrote: the region, or the
            // component samples it holds when the components all share one
            // subsampling.
            cpu.decode_region_into(&mut pool, &mut out, stride, fmt, roi)
                .map(|outcome| packed_rows(&out, stride, outcome.decoded, bpp))
                .map_err(|error| label(&error))
        }
        Op::Scaled => {
            // The full-size buffer holds the reduced image at the full stride;
            // the outcome says how much of it the decode wrote.
            let stride = dims.0 as usize * bpp;
            let mut out = vec![0u8; stride * dims.1 as usize];
            cpu.decode_scaled_into(&mut pool, &mut out, stride, fmt, Downscale::Half)
                .map(|outcome| packed_rows(&out, stride, outcome.decoded, bpp))
                .map_err(|error| label(&error))
        }
    }
}

///
/// # Panics
///
/// Panics if a required reference fixture cannot be generated or decoded.
pub fn seed_set() -> Arc<SeedSet> {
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
    let with_targets = mutation_seeds
        .iter()
        .filter(|seed| !seed.targets.payloads.is_empty())
        .count();
    eprintln!(
        "malformed-input seeds: {} ({with_targets} with prepared payload targets)",
        seeds.len()
    );
    Arc::new(SeedSet {
        seeds,
        mutation_seeds,
    })
}

/// The cases of a run over `seeds`: the ids of `J2K_MALFORMED_CASE` that
/// `keep` accepts, or `config.cases` generated cases when none are set.
pub fn select_where(
    config: &MalformedConfig,
    seeds: &[J2kSeed],
    keep: impl Fn(&str) -> bool,
) -> Vec<MalformedCase> {
    let mut config = config.clone();
    if !config.only.is_empty() {
        config.only.retain(|id| keep(id));
        if config.only.is_empty() {
            return Vec::new();
        }
    }
    select_cases(
        &config,
        "j2k",
        |count| j2k_cases(seeds, count),
        |id| j2k_case_by_id(seeds, id),
    )
}

/// [`select_where`] over a seed set. A generated schedule also holds the
/// regression cases, whose indices lie past the default counts.
///
/// # Panics
///
/// Panics if a regression case names a seed that isn't in `seeds`.
pub fn select_from(
    config: &MalformedConfig,
    seeds: &SeedSet,
    keep: impl Fn(&str) -> bool,
) -> Vec<MalformedCase> {
    let mut cases = select_where(config, &seeds.mutation_seeds, keep);
    if config.only.is_empty() {
        let regressions = j2k_regression_cases(&seeds.mutation_seeds);
        assert_eq!(
            regressions.len(),
            J2K_REGRESSION_CASE_IDS.len(),
            "every regression case names a seed of this run"
        );
        for case in regressions {
            if !cases.iter().any(|scheduled| scheduled.id == case.id) {
                cases.push(case);
            }
        }
    }
    cases
}

/// Every case of a run over a seed set (see [`select_from`]).
///
/// # Panics
///
/// Panics if a regression case names a seed that isn't in `seeds`.
pub fn select(config: &MalformedConfig, seeds: &SeedSet) -> Vec<MalformedCase> {
    select_from(config, seeds, |_| true)
}

/// The `rect.w` x `rect.h` pixels at the start of `out`, whose rows are
/// `stride` bytes apart, tightly packed.
fn packed_rows(out: &[u8], stride: usize, rect: Rect, bpp: usize) -> Vec<u8> {
    let row = rect.w as usize * bpp;
    (0..rect.h as usize)
        .flat_map(|y| out[y * stride..y * stride + row].iter().copied())
        .collect()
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

pub fn batch_options() -> BatchDecodeOptions {
    let mut options = BatchDecodeOptions::default();
    options.layout = BatchLayout::Nhwc;
    options
}

fn cpu_batch_bytes(bytes: &Arc<[u8]>) -> Option<Vec<u8>> {
    cpu_batch_decode(bytes).ok()
}

/// The CPU batch decode of `bytes` alone, or the CPU's error label.
///
/// # Errors
///
/// Returns the CPU batch decoder’s error label or an unexpected output-layout error.
pub fn cpu_batch_decode(bytes: &Arc<[u8]>) -> Result<Vec<u8>, String> {
    let mut cpu = CpuBatchDecoder::new(batch_options());
    let result = cpu
        .decode(vec![EncodedImage::full(Arc::clone(bytes))])
        .map_err(|error| {
            format!(
                "batch:{}",
                short_label(&format!("{error:?}"), &error.to_string())
            )
        })?;
    if let Some(error) = result.errors().first() {
        return Err(batch_item_label(&error.source));
    }
    let group = result
        .groups()
        .first()
        .ok_or_else(|| "CPU batch returned no group".to_string())?;
    match group.samples() {
        CpuBatchSamples::U8(samples) => Ok(samples.clone()),
        CpuBatchSamples::U16(samples) => Ok(samples.iter().flat_map(|s| s.to_ne_bytes()).collect()),
        CpuBatchSamples::I16(samples) => Ok(samples.iter().flat_map(|s| s.to_ne_bytes()).collect()),
        other => Err(format!("unexpected CPU batch samples {other:?}")),
    }
}

/// A short label for a batch preparation error, with the codec error's
/// message when there is one.
pub fn batch_item_label(error: &BatchItemError) -> String {
    let detail = match error {
        BatchItemError::Codec { source, .. } => source.to_string(),
        other => other.to_string(),
    };
    format!("prepare:{}", short_label(&format!("{error:?}"), &detail))
}

/// Whether a batch preparation error is one the codec documents as
/// unsupported input.
pub fn batch_item_unsupported(error: &BatchItemError) -> bool {
    matches!(error, BatchItemError::Codec { source, .. } if source.is_unsupported())
}

/// CPU batch decodes of every seed, indexed like `SeedSet::seeds`.
pub struct BatchExpected {
    pub seeds: Arc<SeedSet>,
    pub expected: Vec<Option<Vec<u8>>>,
}

impl BatchExpected {
    pub fn new(seeds: Arc<SeedSet>) -> Self {
        let expected = seeds
            .seeds
            .iter()
            .map(|seed| cpu_batch_bytes(&seed.bytes))
            .collect();
        Self { seeds, expected }
    }

    pub fn for_seed(&self, name: &str) -> Option<&Vec<u8>> {
        let index = self.seeds.seeds.iter().position(|seed| seed.name == name)?;
        self.expected[index].as_ref()
    }
}

pub fn short_label(debug: &str, detail: &str) -> String {
    error_label(debug, detail, &["J2K", "2000"])
}
