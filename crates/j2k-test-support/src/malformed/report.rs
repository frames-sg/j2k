// SPDX-License-Identifier: MIT OR Apache-2.0

//! What one malformed case did, and the counts and findings of a run.

use std::{collections::BTreeMap, fmt::Write as _, time::Duration};

/// Where a decode error came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorStage {
    /// Rejected by host-side parsing, planning, or capability checks before
    /// any kernel saw the malformed bytes.
    BeforeDevice,
    /// Reported by, or after, device work on the malformed bytes.
    Device,
}

impl ErrorStage {
    const fn label(self) -> &'static str {
        match self {
            Self::BeforeDevice => "before-device",
            Self::Device => "device",
        }
    }
}

/// Result of one call on a malformed input.
#[derive(Clone, Debug)]
pub enum DecodeOutcome {
    /// The call succeeded and the output came from the requested device.
    Ok,
    /// The call returned a typed error.
    Error {
        /// Stable short error label, for example the enum variant.
        kind: String,
        /// Whether device work ran on the malformed bytes.
        stage: ErrorStage,
        /// Whether the crate reported the session unusable through its API.
        session_unusable: bool,
    },
}

/// What a target observed for one case.
#[derive(Clone, Debug)]
pub struct CaseReport {
    /// The call's outcome.
    pub outcome: DecodeOutcome,
    /// Whether kernels ran on the malformed bytes, as far as the public API
    /// shows: an `Ok` device result, a device-stage error, or a nonzero
    /// dispatch count.
    pub reached_device: bool,
    /// Problems found during the call itself, such as a CPU-resident result
    /// for an explicit GPU request or a damaged neighbour in a batch.
    pub findings: Vec<(FindingKind, String)>,
    /// Observations worth counting that are not failures, such as a GPU
    /// decode that succeeded where CPU decode rejects the input.
    pub notes: Vec<&'static str>,
}

impl CaseReport {
    /// A report with no findings.
    #[must_use]
    pub const fn new(outcome: DecodeOutcome, reached_device: bool) -> Self {
        Self {
            outcome,
            reached_device,
            findings: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// A typed error report.
    #[must_use]
    pub fn error(
        kind: impl Into<String>,
        stage: ErrorStage,
        session_unusable: bool,
        reached_device: bool,
    ) -> Self {
        Self::new(
            DecodeOutcome::Error {
                kind: kind.into(),
                stage,
                session_unusable,
            },
            reached_device,
        )
    }

    /// Add a note.
    #[must_use]
    pub fn with_note(mut self, note: &'static str) -> Self {
        self.notes.push(note);
        self
    }

    /// Add a finding.
    #[must_use]
    pub fn with_finding(mut self, kind: FindingKind, detail: impl Into<String>) -> Self {
        self.findings.push((kind, detail.into()));
        self
    }
}

/// Device memory a target's session reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceMemory {
    /// Device bytes currently allocated by the session.
    pub live_bytes: u64,
    /// Highest number of device bytes the session has held at once.
    pub peak_bytes: u64,
}

/// Kinds of robustness failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FindingKind {
    /// The decode panicked.
    Panic,
    /// A call was still running at the watchdog limit. The harness cannot
    /// tell a hang from a very slow call; `SlowCall` findings and the
    /// slowest-call list show which it was when the limit is raised.
    Timeout,
    /// A GPU call returned but took longer than the slow-call limit.
    SlowCall,
    /// The CPU reference decode was still running at the watchdog limit.
    CpuReferenceTimeout,
    /// A known-good decode on the same session no longer matched the CPU.
    SessionCorrupted,
    /// An explicit GPU request returned output that did not come from the GPU.
    CpuFallback,
    /// A valid image decoded in the same batch as a malformed one was wrong.
    BatchContamination,
    /// The session held more device memory than the limit.
    DeviceMemory,
    /// The process resident set grew by more than the limit.
    HostMemory,
    /// The session could not be recreated after a reported failure.
    ResetFailed,
}

/// One robustness failure tied to the case that exposed it.
#[derive(Clone, Debug)]
pub struct Finding {
    /// Case id.
    pub case_id: String,
    /// Failure kind.
    pub kind: FindingKind,
    /// What happened.
    pub detail: String,
}

/// Number of example case ids kept per note and slowest-call list.
const EXAMPLES: usize = 5;

/// Counts and findings for one entry point.
#[derive(Clone, Debug, Default)]
pub struct MalformedTally {
    /// Entry point label.
    pub label: String,
    /// Cases run.
    pub cases: usize,
    /// Cases whose malformed bytes reached device work.
    pub reached_device: usize,
    /// Successful calls.
    pub ok: usize,
    /// Error counts by `(stage, kind)`.
    pub errors: BTreeMap<(&'static str, String), usize>,
    /// The first case id that produced each `(stage, kind)`.
    pub error_examples: BTreeMap<(&'static str, String), String>,
    /// Errors the crate reported as leaving the session unusable.
    pub session_unusable: usize,
    /// Known-good session checks run.
    pub health_checks: usize,
    /// Targets rebuilt after a panic, an unusable report, a failed check, or
    /// a timeout.
    pub resets: usize,
    /// Robustness failures.
    pub findings: Vec<Finding>,
    /// Cases per mutation family, and how many of them reached the device.
    pub per_mutation: BTreeMap<&'static str, (usize, usize)>,
    /// Counts of non-failure observations.
    pub notes: BTreeMap<&'static str, usize>,
    /// Up to five case ids per note, for follow-up.
    pub note_examples: BTreeMap<&'static str, Vec<String>>,
    /// The slowest GPU calls, slowest first.
    pub slowest: Vec<(Duration, String)>,
    /// Highest device memory any session reported, when the backend reports
    /// it.
    pub peak_device_bytes: Option<u64>,
    /// Largest host resident-set growth seen, when the platform reports it.
    pub host_growth_bytes: Option<u64>,
    /// Set when the run stopped before its last case.
    pub stopped_early: Option<String>,
}

impl MalformedTally {
    /// Human-readable summary.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "J2K_MALFORMED_SUMMARY {}: cases={} reached_device={} ok={} errors={} session_unusable={} health_checks={} resets={} findings={}",
            self.label,
            self.cases,
            self.reached_device,
            self.ok,
            self.errors.values().sum::<usize>(),
            self.session_unusable,
            self.health_checks,
            self.resets,
            self.findings.len()
        );
        if let Some(reason) = &self.stopped_early {
            let _ = writeln!(out, "  stopped early: {reason}");
        }
        let known =
            |bytes: Option<u64>| bytes.map_or_else(|| "unknown".to_string(), |b| b.to_string());
        let _ = writeln!(
            out,
            "  memory: peak device bytes {}, host resident growth bytes {}",
            known(self.peak_device_bytes),
            known(self.host_growth_bytes)
        );
        for (key, count) in &self.errors {
            let (stage, kind) = key;
            let example = self.error_examples.get(key).map_or("", String::as_str);
            let _ = writeln!(
                out,
                "  error stage={stage} kind={kind}: {count} (e.g. {example})"
            );
        }
        for (note, count) in &self.notes {
            let examples = self
                .note_examples
                .get(note)
                .map(|ids| ids.join(","))
                .unwrap_or_default();
            let _ = writeln!(out, "  note {note}: {count} (e.g. {examples})");
        }
        for (mutation, (cases, device)) in &self.per_mutation {
            let _ = writeln!(
                out,
                "  mutation {mutation}: cases={cases} reached_device={device}"
            );
        }
        for (elapsed, case_id) in &self.slowest {
            let _ = writeln!(
                out,
                "  slow call {:.3}s case={case_id}",
                elapsed.as_secs_f64()
            );
        }
        for finding in &self.findings {
            let _ = writeln!(
                out,
                "  J2K_MALFORMED_FINDING {} kind={:?} case={} detail={}",
                self.label, finding.kind, finding.case_id, finding.detail
            );
        }
        out
    }

    /// Fail with every finding listed when any were recorded.
    ///
    /// # Panics
    ///
    /// Panics when the run recorded a finding.
    pub fn assert_no_findings(&self) {
        assert!(
            self.findings.is_empty(),
            "{} malformed-input findings in {}:\n{}",
            self.findings.len(),
            self.label,
            self.summary()
        );
    }

    pub(crate) fn record_error(&mut self, stage: ErrorStage, kind: &str, case_id: &str) {
        let key = (stage.label(), kind.to_string());
        self.error_examples
            .entry(key.clone())
            .or_insert_with(|| case_id.to_string());
        *self.errors.entry(key).or_default() += 1;
    }

    pub(crate) fn add_note(&mut self, note: &'static str, case_id: &str) {
        *self.notes.entry(note).or_default() += 1;
        let examples = self.note_examples.entry(note).or_default();
        if examples.len() < EXAMPLES {
            examples.push(case_id.to_string());
        }
    }

    pub(crate) fn record_call_time(&mut self, elapsed: Duration, case_id: &str) {
        let slower_than_kept = self
            .slowest
            .last()
            .is_none_or(|(slowest, _)| elapsed > *slowest);
        if self.slowest.len() < EXAMPLES || slower_than_kept {
            self.slowest.push((elapsed, case_id.to_string()));
            self.slowest
                .sort_by_key(|(elapsed, _)| std::cmp::Reverse(*elapsed));
            self.slowest.truncate(EXAMPLES);
        }
    }
}
