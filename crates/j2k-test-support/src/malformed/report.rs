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

/// What the GPU returned for one input, for the comparison with the CPU.
#[derive(Clone, Debug)]
pub enum GpuOutput {
    /// The GPU decoded the input: its output bytes, tightly packed, or why
    /// they could not be read back.
    Decoded(Result<Vec<u8>, String>),
    /// The GPU returned an error.
    Failed {
        /// Short error label.
        kind: String,
        /// Set when the error is the backend's documented unsupported kind
        /// (its `is_unsupported()` classification or a documented
        /// limitation): the reason, which the run counts.
        unsupported: Option<String>,
    },
}

/// What the CPU decoder returned for the same request on the same input.
#[derive(Clone, Debug)]
pub enum CpuOutput {
    /// The CPU decoded the input to these bytes, laid out as the GPU's.
    Decoded(Vec<u8>),
    /// The CPU rejected the input with this short error label.
    Rejected(String),
}

/// The CPU results a target computes after its GPU call.
#[derive(Clone, Debug)]
pub struct CpuReference {
    /// The CPU result for the malformed input.
    pub case: CpuOutput,
    /// The CPU result for the valid neighbour of a batch case.
    pub neighbour: Option<CpuOutput>,
}

impl CpuReference {
    /// A reference for a single-image case.
    #[must_use]
    pub const fn single(case: CpuOutput) -> Self {
        Self {
            case,
            neighbour: None,
        }
    }
}

/// What comparing one GPU result with the CPU's concluded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Parity {
    /// Both decoded the input to the same bytes.
    Identical,
    /// Both rejected the input, with these labels.
    BothRejected {
        /// The GPU's error label.
        gpu: String,
        /// The CPU's error label.
        cpu: String,
    },
    /// The GPU rejected an input the CPU decodes, with an error the backend
    /// documents as unsupported: a coverage gap, counted with its reason.
    Unsupported(String),
    /// The GPU broke the rule that it decodes exactly what the CPU decodes.
    Finding(FindingKind, String),
}

impl Parity {
    /// Compare what the GPU and the CPU returned for one input.
    ///
    /// - GPU output whose bytes differ from the CPU's, or that could not be
    ///   read, is a [`FindingKind::CpuMismatch`].
    /// - GPU output for an input the CPU rejects is a
    ///   [`FindingKind::AcceptsCpuRejects`].
    /// - A GPU error for an input the CPU decodes is a
    ///   [`FindingKind::RejectsCpuDecodes`], unless the error is the
    ///   backend's documented unsupported kind.
    /// - Two errors are [`Parity::BothRejected`], whatever their kinds.
    #[must_use]
    pub fn classify(gpu: &GpuOutput, cpu: &CpuOutput) -> Self {
        match (gpu, cpu) {
            (GpuOutput::Decoded(Ok(actual)), CpuOutput::Decoded(expected)) => {
                match first_difference(actual, expected) {
                    None => Self::Identical,
                    Some(difference) => {
                        Self::Finding(FindingKind::CpuMismatch, format!("GPU output {difference}"))
                    }
                }
            }
            (GpuOutput::Decoded(Err(detail)), CpuOutput::Decoded(_)) => Self::Finding(
                FindingKind::CpuMismatch,
                format!("GPU output could not be read: {detail}"),
            ),
            (GpuOutput::Decoded(_), CpuOutput::Rejected(cpu)) => Self::Finding(
                FindingKind::AcceptsCpuRejects,
                format!("GPU decoded an input the CPU rejects with {cpu}"),
            ),
            (
                GpuOutput::Failed {
                    unsupported: Some(reason),
                    ..
                },
                CpuOutput::Decoded(_),
            ) => Self::Unsupported(reason.clone()),
            (
                GpuOutput::Failed {
                    kind,
                    unsupported: None,
                },
                CpuOutput::Decoded(_),
            ) => Self::Finding(
                FindingKind::RejectsCpuDecodes,
                format!("GPU failed with {kind} on an input the CPU decodes"),
            ),
            (GpuOutput::Failed { kind, .. }, CpuOutput::Rejected(cpu)) => Self::BothRejected {
                gpu: kind.clone(),
                cpu: cpu.clone(),
            },
        }
    }
}

/// Where `actual` first differs from `expected`, with both values there, or
/// `None` when they are equal.
#[must_use]
pub fn first_difference(actual: &[u8], expected: &[u8]) -> Option<String> {
    let first = actual.iter().zip(expected).position(|(a, b)| a != b);
    if actual.len() == expected.len() && first.is_none() {
        return None;
    }
    Some(match first {
        Some(at) => format!(
            "differs from CPU at byte {at}: {} vs {} (len {} vs {})",
            actual[at],
            expected[at],
            actual.len(),
            expected.len()
        ),
        None => format!(
            "differs from CPU in length: {} vs {}",
            actual.len(),
            expected.len()
        ),
    })
}

/// An image window of pitched rows inside a larger caller buffer whose other
/// bytes hold a canary pattern, for checking that a decode into caller
/// memory writes only the window.
///
/// The window is `rows` rows of `row_bytes` bytes, the first at `offset` and
/// each `pitch` bytes after the last. Every other byte of the buffer, the
/// padding past each row included, must keep its canary value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanaryWindow {
    buffer_len: usize,
    offset: usize,
    pitch: usize,
    row_bytes: usize,
    rows: usize,
}

impl CanaryWindow {
    /// A window of `rows` rows of `row_bytes` bytes, `pitch` bytes apart from
    /// `offset`, in a buffer of `buffer_len` bytes.
    ///
    /// # Errors
    ///
    /// Returns why the window does not fit: a pitch shorter than a row, or
    /// rows past the end of the buffer.
    pub fn new(
        buffer_len: usize,
        offset: usize,
        pitch: usize,
        row_bytes: usize,
        rows: usize,
    ) -> Result<Self, String> {
        if pitch < row_bytes {
            return Err(format!(
                "pitch {pitch} is shorter than a row of {row_bytes}"
            ));
        }
        let end = rows
            .checked_sub(1)
            .map_or(Some(offset), |last| {
                last.checked_mul(pitch)
                    .and_then(|start| start.checked_add(offset))
                    .and_then(|start| start.checked_add(row_bytes))
            })
            .ok_or_else(|| "window end overflows usize".to_string())?;
        if end > buffer_len {
            return Err(format!(
                "window ends at byte {end}, past the buffer of {buffer_len}"
            ));
        }
        Ok(Self {
            buffer_len,
            offset,
            pitch,
            row_bytes,
            rows,
        })
    }

    /// Bytes in the whole buffer.
    #[must_use]
    pub const fn buffer_len(&self) -> usize {
        self.buffer_len
    }

    /// The canary value of buffer byte `at`: a pattern that varies with the
    /// position, so a stray write of a constant rarely leaves it intact.
    #[must_use]
    pub const fn canary(at: usize) -> u8 {
        let low = at.to_le_bytes()[0];
        let high = (at >> 8).to_le_bytes()[0];
        (low.wrapping_mul(0x9d) ^ high.wrapping_mul(0x3b)) ^ 0x5a
    }

    /// The whole buffer filled with the canary pattern.
    #[must_use]
    pub fn filled(&self) -> Vec<u8> {
        (0..self.buffer_len).map(Self::canary).collect()
    }

    /// Where byte `at` lies relative to the window, or `None` inside it.
    fn outside(&self, at: usize) -> Option<String> {
        if at < self.offset {
            return Some("before the image".to_string());
        }
        let relative = at - self.offset;
        let row = relative / self.pitch.max(1);
        if row >= self.rows {
            return Some("after the image".to_string());
        }
        (relative % self.pitch.max(1) >= self.row_bytes)
            .then(|| format!("in the padding of row {row}"))
    }

    /// The window's rows of `buffer`, tightly packed.
    ///
    /// # Panics
    ///
    /// Panics when `buffer` is shorter than the window's buffer.
    #[must_use]
    pub fn window_bytes(&self, buffer: &[u8]) -> Vec<u8> {
        (0..self.rows)
            .flat_map(|row| {
                let start = self.offset + row * self.pitch;
                buffer[start..start + self.row_bytes].iter().copied()
            })
            .collect()
    }

    /// What changed outside the window of `buffer`, which was
    /// [`Self::filled`] before the decode: the number of changed bytes and
    /// the first one, or `None` when every byte outside kept its canary.
    #[must_use]
    pub fn writes_outside(&self, buffer: &[u8]) -> Option<String> {
        if buffer.len() != self.buffer_len {
            return Some(format!(
                "the buffer read back holds {} bytes, not {}",
                buffer.len(),
                self.buffer_len
            ));
        }
        let mut changed = buffer
            .iter()
            .enumerate()
            .filter(|&(at, &byte)| byte != Self::canary(at))
            .filter_map(|(at, &byte)| self.outside(at).map(|place| (at, byte, place)));
        let (at, byte, place) = changed.next()?;
        Some(format!(
            "changed bytes outside the destination window: {}, the first at buffer byte {at} ({place}): {byte} instead of canary {}",
            1 + changed.count(),
            Self::canary(at)
        ))
    }
}

/// The message part of an error label `[stage:]Variant(message)`, for
/// telling whether two rejections have the same cause.
fn label_message(label: &str) -> &str {
    let label = ["parse:", "prepare:", "batch:"]
        .iter()
        .find_map(|prefix| label.strip_prefix(prefix))
        .unwrap_or(label);
    label
        .split_once('(')
        .and_then(|(_, rest)| rest.strip_suffix(')'))
        .unwrap_or(label)
        .trim()
}

/// Whether two error labels name different causes.
pub(crate) fn labels_differ(gpu: &str, cpu: &str) -> bool {
    !label_message(gpu).eq_ignore_ascii_case(label_message(cpu))
}

/// A seed a target leaves out before generating cases, and why.
#[derive(Clone, Debug)]
pub struct SeedExclusion {
    /// Seed name.
    pub seed: String,
    /// Why the target never sends cases derived from it.
    pub reason: String,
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
    /// The bytes of an `Ok` decode, tightly packed, or why they could not be
    /// read. An `Ok` report without them fails the comparison with the CPU.
    pub output: Option<Result<Vec<u8>, String>>,
    /// For an error outcome, why the error is the backend's documented
    /// unsupported kind, when it is.
    pub unsupported: Option<String>,
    /// What the GPU returned for the valid neighbour of a batch case.
    pub neighbour: Option<GpuOutput>,
    /// Problems found during the call itself, such as a CPU-resident result
    /// for an explicit GPU request.
    pub findings: Vec<(FindingKind, String)>,
    /// Observations worth counting that are not failures.
    pub notes: Vec<&'static str>,
}

impl CaseReport {
    /// A report with no findings.
    #[must_use]
    pub const fn new(outcome: DecodeOutcome, reached_device: bool) -> Self {
        Self {
            outcome,
            reached_device,
            output: None,
            unsupported: None,
            neighbour: None,
            findings: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// An `Ok` report carrying the decoded bytes, or why they could not be
    /// read.
    #[must_use]
    pub const fn decoded(output: Result<Vec<u8>, String>, reached_device: bool) -> Self {
        Self {
            outcome: DecodeOutcome::Ok,
            reached_device,
            output: Some(output),
            unsupported: None,
            neighbour: None,
            findings: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// Mark an error report as the backend's documented unsupported kind.
    #[must_use]
    pub fn unsupported(mut self, reason: impl Into<String>) -> Self {
        self.unsupported = Some(reason.into());
        self
    }

    /// Record what the GPU returned for a batch case's valid neighbour.
    #[must_use]
    pub fn with_neighbour(mut self, neighbour: GpuOutput) -> Self {
        self.neighbour = Some(neighbour);
        self
    }

    /// This report's result for the malformed input, for the comparison.
    #[must_use]
    pub fn gpu_output(&self) -> GpuOutput {
        match &self.outcome {
            DecodeOutcome::Ok => GpuOutput::Decoded(self.output.clone().unwrap_or_else(|| {
                Err("the target kept no output bytes for this decode".to_string())
            })),
            DecodeOutcome::Error { kind, .. } => GpuOutput::Failed {
                kind: kind.clone(),
                unsupported: self.unsupported.clone(),
            },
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
    /// The GPU decoded an input to bytes that differ from the CPU's for the
    /// same request, or its output could not be read.
    CpuMismatch,
    /// The GPU decoded an input the CPU rejects.
    AcceptsCpuRejects,
    /// The GPU failed, with an error not documented as unsupported, on an
    /// input the CPU decodes.
    RejectsCpuDecodes,
    /// A valid image decoded in the same batch as a malformed one was wrong,
    /// missing, or failed where the CPU decodes it.
    BatchContamination,
    /// A decode into caller-owned memory changed bytes outside the image
    /// window it was given: before or after the image, or in the padding
    /// past a row (see [`CanaryWindow`]).
    OutOfBoundsWrite,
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

/// How far the cases derived from one seed got.
#[derive(Clone, Debug, Default)]
pub struct SeedReach {
    /// Cases derived from the seed.
    pub cases: usize,
    /// Of those, the cases whose bytes reached device work.
    pub reached_device: usize,
    /// Of those, the cases the GPU rejected as unsupported where the CPU
    /// decodes them.
    pub unsupported: usize,
    /// GPU error labels and unsupported reasons of the cases that did not
    /// reach the device, with counts: why the seed's cases stop early.
    pub stopped_by: BTreeMap<String, usize>,
}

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
    /// Cases the GPU decoded to exactly the CPU's bytes.
    pub identical: usize,
    /// Cases both the GPU and the CPU rejected.
    pub both_rejected: usize,
    /// GPU rejections, documented as unsupported, of inputs the CPU decodes,
    /// by reason, with up to five case ids each. Batch neighbours count
    /// under reasons that start with `valid neighbour:`.
    pub unsupported: BTreeMap<String, (usize, Vec<String>)>,
    /// Reach per seed name.
    pub per_seed: BTreeMap<String, SeedReach>,
    /// Seeds the target left out before generating cases, and why.
    pub excluded_seeds: Vec<SeedExclusion>,
    /// Known-good session checks run.
    pub health_checks: usize,
    /// Targets rebuilt after a panic, an unusable report, a failed check, or
    /// a timeout.
    pub resets: usize,
    /// Robustness and parity failures.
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
            "J2K_MALFORMED_SUMMARY {}: cases={} reached_device={} ok={} errors={} identical={} both_rejected={} unsupported={} session_unusable={} health_checks={} resets={} findings={}",
            self.label,
            self.cases,
            self.reached_device,
            self.ok,
            self.errors.values().sum::<usize>(),
            self.identical,
            self.both_rejected,
            self.unsupported.values().map(|(count, _)| count).sum::<usize>(),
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
        for (reason, (count, examples)) in &self.unsupported {
            let _ = writeln!(
                out,
                "  unsupported {reason}: {count} (e.g. {})",
                examples.join(",")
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
        self.write_seed_reach(&mut out);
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

    /// Per-seed reach, then the seeds whose cases never reach the device
    /// with the three most common reasons, then the excluded seeds.
    fn write_seed_reach(&self, out: &mut String) {
        for (seed, reach) in &self.per_seed {
            let _ = writeln!(
                out,
                "  seed {seed}: cases={} reached_device={} unsupported={}",
                reach.cases, reach.reached_device, reach.unsupported
            );
        }
        for (seed, reach) in self.per_seed.iter().filter(|(_, r)| r.reached_device == 0) {
            let mut reasons = reach.stopped_by.iter().collect::<Vec<_>>();
            reasons.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
            let reasons = reasons
                .iter()
                .take(3)
                .map(|(reason, count)| format!("{reason} x{count}"))
                .collect::<Vec<_>>()
                .join("; ");
            let _ = writeln!(
                out,
                "  never reaches the device: seed {seed} ({} cases): {reasons}",
                reach.cases
            );
        }
        for exclusion in &self.excluded_seeds {
            let _ = writeln!(
                out,
                "  excluded seed {}: {}",
                exclusion.seed, exclusion.reason
            );
        }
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

    pub(crate) fn record_unsupported(&mut self, reason: String, case_id: &str) {
        let (count, examples) = self.unsupported.entry(reason).or_default();
        *count += 1;
        if examples.len() < EXAMPLES {
            examples.push(case_id.to_string());
        }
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

#[cfg(test)]
mod tests {
    use super::CanaryWindow;

    /// Two rows of 3 bytes, 5 bytes apart, from byte 4 of a 16-byte buffer:
    /// bytes 4..7 and 9..12 are the window.
    fn window() -> CanaryWindow {
        CanaryWindow::new(16, 4, 5, 3, 2).expect("the window fits")
    }

    #[test]
    fn a_window_that_does_not_fit_its_buffer_is_refused() {
        assert!(CanaryWindow::new(16, 4, 2, 3, 2).is_err());
        assert!(CanaryWindow::new(11, 4, 5, 3, 2).is_err());
        assert!(CanaryWindow::new(usize::MAX, 4, usize::MAX, 3, 3).is_err());
        assert!(CanaryWindow::new(12, 4, 5, 3, 2).is_ok());
    }

    #[test]
    fn writes_inside_the_window_are_not_findings_and_read_back_packed() {
        let window = window();
        let mut buffer = window.filled();
        assert_eq!(window.writes_outside(&buffer), None);
        for (at, value) in [(4, 1), (5, 2), (6, 3), (9, 4), (10, 5), (11, 6)] {
            buffer[at] = value;
        }
        assert_eq!(window.writes_outside(&buffer), None);
        assert_eq!(window.window_bytes(&buffer), [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn a_write_before_after_or_between_rows_is_reported_with_its_place() {
        let window = window();
        for (at, place) in [
            (3, "before the image"),
            (7, "in the padding of row 0"),
            (8, "in the padding of row 0"),
            (12, "in the padding of row 1"),
            (15, "after the image"),
        ] {
            let mut buffer = window.filled();
            buffer[at] = !CanaryWindow::canary(at);
            let detail = window
                .writes_outside(&buffer)
                .unwrap_or_else(|| panic!("byte {at} is outside the window"));
            assert!(
                detail.starts_with("changed bytes outside the destination window: 1,")
                    && detail.contains(place),
                "byte {at}: {detail}"
            );
        }
        let mut buffer = window.filled();
        buffer[0] ^= 1;
        buffer[13] ^= 1;
        let detail = window.writes_outside(&buffer).expect("two stray writes");
        assert!(detail.contains("window: 2,"), "{detail}");
        assert!(detail.contains("buffer byte 0"), "{detail}");
        assert!(window.writes_outside(&buffer[..15]).is_some());
    }

    #[test]
    fn the_canary_pattern_varies_with_the_position() {
        let values = (0..256)
            .map(CanaryWindow::canary)
            .collect::<std::collections::BTreeSet<_>>();
        assert!(values.len() > 200, "{} distinct canary bytes", values.len());
        assert_ne!(CanaryWindow::canary(0), CanaryWindow::canary(256));
    }
}
