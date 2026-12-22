// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic malformed-input generation and a hang-safe runner for GPU
//! decode robustness tests.
//!
//! Every GPU result is compared with the CPU decoder's for the same request
//! (see [`Parity::classify`]): output that differs, output for an input the
//! CPU rejects, and an error for an input the CPU decodes are findings,
//! except errors the backend documents as unsupported, which are counted
//! with their reasons.
//!
//! Every case has a stable id such as `j2k/gen-ht-rgb8-53/ht-scup/41`. The
//! mutation is derived only from the seed bytes, the mutation family, and a
//! [`SplitMix64`] stream seeded from the id, so setting
//! `J2K_MALFORMED_CASE=<id>` regenerates exactly the same bytes.
//!
//! Environment:
//!
//! - `J2K_MALFORMED_CASES`: number of generated cases per entry point.
//! - `J2K_MALFORMED_CASE`: comma-separated case ids to run instead.
//! - `J2K_MALFORMED_TIMEOUT_SECS`: per-call watchdog limit (default 30). A
//!   call still running after this is a `Timeout` finding; the run abandons
//!   that call, builds a fresh target, and continues.
//! - `J2K_MALFORMED_SLOW_SECS`: a GPU call that returns but took longer than
//!   this is a `SlowCall` finding (default 5).
//! - `J2K_MALFORMED_MEMORY_LIMIT_MB`: device bytes a session may hold, and
//!   host resident-set growth the run may show, before it is a finding
//!   (default 2048). One decode may use 512 MiB of working memory plus its
//!   output, and the allocator keeps freed pages, so the default catches
//!   leaks and over-limit allocations, not one large legitimate decode.
//! - `J2K_MALFORMED_HEALTH_EVERY`: run the known-good session check after
//!   this many cases even without an error (default 16).
//! - `J2K_MALFORMED_DUMP_DIR`: write the bytes of every case with a finding
//!   to this directory.
//! - `J2K_MALFORMED_TRACE=1`: print each case id before its call, and the
//!   host memory growth after the GPU call and after the CPU comparison, so
//!   a process crash or a large allocation names its case.

#[cfg(feature = "j2k-reference")]
pub mod j2k_reference;
#[cfg(feature = "jpeg-reference")]
pub mod jpeg_reference;
pub mod reference;

mod harness;
mod j2k;
mod jpeg;
mod report;
mod seeds;
mod worker;

use std::time::Duration;

pub use harness::{run_malformed_cases, MalformedTarget, TargetFactory};
pub use j2k::{
    j2k_case_by_id, j2k_cases, j2k_fuzz_corpus_seeds, j2k_regression_cases, J2kLayout, J2kMutation,
    J2kSeed, J2kTargets, MarkerSegment, TilePart, J2K_REGRESSION_CASE_IDS,
};
pub use jpeg::{jpeg_case_by_id, jpeg_cases, JpegLayout, JpegMutation, JpegSeed, JpegSegment};
pub use report::{
    first_difference, CanaryWindow, CaseReport, CpuOutput, CpuReference, DecodeOutcome,
    DeviceMemory, ErrorStage, Finding, FindingKind, GpuOutput, MalformedTally, Parity,
    SeedExclusion, SeedReach,
};
#[cfg(feature = "j2k-native-fixtures")]
pub use seeds::generated_j2k_seed_bytes;
pub use seeds::{j2k_fixture_seed_bytes, jpeg_fixture_seed_bytes};

const CASES_ENV: &str = "J2K_MALFORMED_CASES";
const CASE_ENV: &str = "J2K_MALFORMED_CASE";
const TIMEOUT_ENV: &str = "J2K_MALFORMED_TIMEOUT_SECS";
const SLOW_ENV: &str = "J2K_MALFORMED_SLOW_SECS";
const MEMORY_LIMIT_ENV: &str = "J2K_MALFORMED_MEMORY_LIMIT_MB";
const TRACE_ENV: &str = "J2K_MALFORMED_TRACE";
const HEALTH_EVERY_ENV: &str = "J2K_MALFORMED_HEALTH_EVERY";
const DUMP_DIR_ENV: &str = "J2K_MALFORMED_DUMP_DIR";

/// `SplitMix64` pseudo-random generator: small, fast, and stable across
/// platforms, so case ids reproduce everywhere.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A generator starting at `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// A generator seeded from the FNV-1a hash of `id`.
    #[must_use]
    pub fn from_id(id: &str) -> Self {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in id.bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Self::new(hash)
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value in `0..bound`, or 0 when `bound` is 0.
    pub fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        // The modulo bias is irrelevant for test-case generation, and a value
        // below a `usize` bound always converts back.
        let value = self.next_u64() % u64::try_from(bound).unwrap_or(u64::MAX);
        usize::try_from(value).unwrap_or(bound - 1)
    }

    /// A value in `low..=high`.
    pub fn range_inclusive(&mut self, low: usize, high: usize) -> usize {
        if high <= low {
            return low;
        }
        low + self.below(high - low + 1)
    }

    /// One random byte.
    pub fn byte(&mut self) -> u8 {
        self.next_u64().to_le_bytes()[0]
    }

    /// True with probability `numerator / denominator`.
    pub fn chance(&mut self, numerator: usize, denominator: usize) -> bool {
        self.below(denominator) < numerator
    }

    /// A uniformly chosen element, or `None` for an empty slice.
    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> Option<&'a T> {
        if items.is_empty() {
            None
        } else {
            items.get(self.below(items.len()))
        }
    }
}

/// One malformed input and the id that regenerates it.
#[derive(Clone, Debug)]
pub struct MalformedCase {
    /// Stable id: `<codec>/<seed>/<mutation>/<index>`.
    pub id: String,
    /// Seed fixture name the case was derived from.
    pub seed: String,
    /// Mutation family name.
    pub mutation: &'static str,
    /// Bytes handed to the decoder.
    pub bytes: Vec<u8>,
}

/// Run settings read from the environment.
#[derive(Clone, Debug)]
pub struct MalformedConfig {
    /// Number of generated cases per entry point.
    pub cases: usize,
    /// Explicit case ids to run instead of the generated schedule.
    pub only: Vec<String>,
    /// Per-call watchdog limit.
    pub timeout: Duration,
    /// GPU calls that return but take longer than this are findings.
    pub slow: Duration,
    /// Device bytes a session may hold, and host resident-set growth the run
    /// may show, before either is a finding.
    pub memory_limit_bytes: u64,
    /// Known-good session check interval when no error occurs.
    pub health_every: usize,
    /// Directory receiving the bytes of cases with findings.
    pub dump_dir: Option<std::path::PathBuf>,
    /// Print each case id before its call.
    pub trace: bool,
}

impl MalformedConfig {
    /// Read the configuration, defaulting to `default_cases` cases.
    ///
    /// # Panics
    ///
    /// Panics with the variable name when a variable is set but malformed, so
    /// a typo never silently runs a different suite.
    #[must_use]
    pub fn from_env(default_cases: usize) -> Self {
        let only = std::env::var(CASE_ENV)
            .ok()
            .map(|ids| {
                ids.split(',')
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        Self {
            cases: env_usize(CASES_ENV).unwrap_or(default_cases),
            only,
            timeout: Duration::from_secs(env_u64(TIMEOUT_ENV).unwrap_or(30).max(1)),
            slow: Duration::from_secs(env_u64(SLOW_ENV).unwrap_or(5).max(1)),
            memory_limit_bytes: env_u64(MEMORY_LIMIT_ENV)
                .unwrap_or(2048)
                .saturating_mul(1 << 20),
            health_every: env_usize(HEALTH_EVERY_ENV).unwrap_or(16).max(1),
            dump_dir: std::env::var_os(DUMP_DIR_ENV).map(std::path::PathBuf::from),
            trace: std::env::var(TRACE_ENV).is_ok_and(|value| value.trim() == "1"),
        }
    }

    /// Scale the generated case count by `numerator / denominator`, keeping
    /// at least one case, for entry points that cost more per case.
    #[must_use]
    pub fn scaled(&self, numerator: usize, denominator: usize) -> Self {
        let mut scaled = self.clone();
        scaled.cases = (self.cases * numerator / denominator.max(1)).max(1);
        scaled
    }
}

fn env_usize(name: &str) -> Option<usize> {
    let value = std::env::var(name).ok()?;
    Some(
        value
            .trim()
            .parse::<usize>()
            .unwrap_or_else(|error| panic!("{name}={value:?} is not a count: {error}")),
    )
}

fn env_u64(name: &str) -> Option<u64> {
    let value = std::env::var(name).ok()?;
    Some(
        value
            .trim()
            .parse::<u64>()
            .unwrap_or_else(|error| panic!("{name}={value:?} is not a number: {error}")),
    )
}

/// Pick cases for a run: the explicit ids when `J2K_MALFORMED_CASE` is set,
/// otherwise `config.cases` generated cases.
///
/// # Panics
///
/// Panics when an explicit id does not name a case `generate_one` can
/// regenerate, so a stale id fails loudly.
pub fn select_cases(
    config: &MalformedConfig,
    codec: &str,
    generate: impl Fn(usize) -> Vec<MalformedCase>,
    generate_one: impl Fn(&str) -> Option<MalformedCase>,
) -> Vec<MalformedCase> {
    if config.only.is_empty() {
        return generate(config.cases);
    }
    config
        .only
        .iter()
        .filter(|id| id.starts_with(&format!("{codec}/")))
        .map(|id| generate_one(id).unwrap_or_else(|| panic!("case id {id} cannot be regenerated")))
        .collect()
}

/// `count` cases: one `identity` case per seed, then round-robin over seeds,
/// with round `r` of a seed taking entry `r` of that seed's applicable
/// schedule (cyclically). `build(seed, mutation, index)` makes each case.
pub(crate) fn schedule_cases<M: Copy>(
    seed_count: usize,
    count: usize,
    applicable: impl Fn(usize) -> Vec<M>,
    identity: M,
    build: impl Fn(usize, M, usize) -> MalformedCase,
) -> Vec<MalformedCase> {
    let mut cases = Vec::with_capacity(count);
    for seed in 0..seed_count.min(count) {
        cases.push(build(seed, identity, 0));
    }
    let schedules = (0..seed_count).map(applicable).collect::<Vec<_>>();
    if schedules.iter().all(Vec::is_empty) {
        return cases;
    }
    let mut index = 0usize;
    while cases.len() < count {
        let seed = index % seed_count;
        let round = index / seed_count;
        index += 1;
        let schedule = &schedules[seed];
        if let Some(&mutation) = schedule.get(round % schedule.len().max(1)) {
            cases.push(build(seed, mutation, index));
        }
    }
    cases
}

/// Split `id` into `(codec, seed, mutation, index)`.
pub(crate) fn parse_case_id(id: &str) -> Option<(&str, &str, &str, usize)> {
    let mut parts = id.split('/');
    let codec = parts.next()?;
    let seed = parts.next()?;
    let mutation = parts.next()?;
    let index = parts.next()?.parse().ok()?;
    parts
        .next()
        .is_none()
        .then_some((codec, seed, mutation, index))
}

/// Flip `count` random bits, each inside a randomly picked one of `ranges`.
pub(crate) fn flip_bits_in(
    bytes: &mut [u8],
    ranges: &[std::ops::Range<usize>],
    count: usize,
    rng: &mut SplitMix64,
) {
    for _ in 0..count {
        let Some(range) = rng.pick(ranges).cloned() else {
            return;
        };
        flip_bits_in_range(bytes, range, 1, rng);
    }
}

/// Flip `count` random bits inside `range` of `bytes`.
pub(crate) fn flip_bits_in_range(
    bytes: &mut [u8],
    range: std::ops::Range<usize>,
    count: usize,
    rng: &mut SplitMix64,
) {
    if range.is_empty() || range.end > bytes.len() {
        return;
    }
    for _ in 0..count {
        let at = range.start + rng.below(range.len());
        bytes[at] ^= 1 << rng.below(8);
    }
}

/// A byte value biased toward the values decoders treat specially.
pub(crate) fn interesting_byte(rng: &mut SplitMix64) -> u8 {
    match rng.below(6) {
        0 => 0x00,
        1 => 0xff,
        2 => 0x80,
        3 => 0x7f,
        _ => rng.byte(),
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_case_id, SplitMix64};

    #[test]
    fn splitmix_matches_reference_sequence() {
        // Reference values for seed 0 from the published SplitMix64 algorithm.
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(rng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
    }

    #[test]
    fn case_ids_round_trip() {
        assert_eq!(
            parse_case_id("j2k/gray8/payload-bitflip/12"),
            Some(("j2k", "gray8", "payload-bitflip", 12))
        );
        assert_eq!(parse_case_id("j2k/gray8/payload-bitflip"), None);
        assert_eq!(parse_case_id("j2k/gray8/payload-bitflip/x"), None);
    }
}
