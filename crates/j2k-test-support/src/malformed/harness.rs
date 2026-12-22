// SPDX-License-Identifier: MIT OR Apache-2.0

//! Runs malformed cases against one GPU decode entry point with a deadline
//! per call, panic capture, memory checks, a comparison of every result with
//! the CPU's, and periodic known-good session checks.

use std::{io::Write as _, sync::Arc, time::Instant};

use super::{
    report::labels_differ,
    worker::{Reply, Request, Stall, Worker},
    CaseReport, CpuReference, DecodeOutcome, DeviceMemory, Finding, FindingKind, GpuOutput,
    MalformedCase, MalformedConfig, MalformedTally, Parity, SeedExclusion,
};

/// The run stops after this many timeouts: past that the device is likely
/// wedged and later cases would only repeat the finding.
const MAX_TIMEOUTS: usize = 3;
/// Progress is printed every this many cases.
const PROGRESS_EVERY: usize = 250;

/// One decode entry point under test, with its retained session.
///
/// A target is built by a [`TargetFactory`] on the thread that calls it, so
/// it need not be `Send`.
pub trait MalformedTarget {
    /// Decode one malformed case through an explicit GPU request. Only this
    /// call is timed as GPU work. An `Ok` report carries the output bytes; a
    /// batch report also carries the valid neighbour's result.
    fn decode(&mut self, case: &MalformedCase) -> CaseReport;
    /// Decode the same request on the CPU: the malformed input and, for a
    /// batch case, its valid neighbour. The harness compares these with the
    /// GPU results (see [`Parity::classify`]). Timed separately so a slow
    /// CPU decode is never reported as a GPU problem.
    fn cpu_reference(&mut self, case: &MalformedCase) -> CpuReference;
    /// Decode known-good inputs on the retained session and compare them with
    /// CPU decode.
    ///
    /// # Errors
    ///
    /// Returns what differed or failed.
    fn health_check(&mut self) -> Result<(), String>;
    /// Device memory held by the retained session, when the backend reports
    /// it.
    fn device_memory(&mut self) -> Option<DeviceMemory> {
        None
    }
}

/// Builds a fresh target with a new session. Called once at the start and
/// again after every panic, reported-unusable session, failed health check,
/// or timeout.
pub type TargetFactory = Arc<dyn Fn() -> Result<Box<dyn MalformedTarget>, String> + Send + Sync>;

/// Write a line straight to stderr; libtest does not capture it, so progress
/// and findings stay visible without `--nocapture`.
pub(crate) fn emit(line: &str) {
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

/// Run `cases` against targets built by `factory` and return the tally.
///
/// Every call has a deadline. A call that misses it is a `Timeout` finding:
/// the stuck thread is abandoned and a fresh target is built for the next
/// case. Every result is compared with the CPU's for the same request, and
/// a difference is a finding (see [`Parity::classify`]). Panics, failed
/// session checks, memory over the limit, and per-call findings are recorded
/// the same way, so one run reports every problem it meets. `excluded` lists
/// the seeds the target left out, which the summary prints with their
/// reasons.
///
/// # Panics
///
/// Panics when the first target cannot be built or its known-good decode
/// fails before any malformed case, because nothing after that would mean
/// anything (for example, no GPU is present).
pub fn run_malformed_cases(
    label: &str,
    factory: &TargetFactory,
    cases: &[MalformedCase],
    excluded: &[SeedExclusion],
    config: &MalformedConfig,
) -> MalformedTally {
    let mut run = Run::start(label, factory, config, cases.len());
    run.tally.excluded_seeds = excluded.to_vec();
    for (index, case) in cases.iter().enumerate() {
        if !run.case(index, case) {
            break;
        }
        if (index + 1).is_multiple_of(PROGRESS_EVERY) {
            run.progress(index + 1, cases.len());
        }
    }
    run.finish()
}

/// What to do after a case.
enum After {
    Next,
    Check,
    Rebuild,
}

/// Which request a stalled or panicking call was.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Decode,
    CpuReference,
    HealthCheck,
}

impl Step {
    const fn label(self) -> &'static str {
        match self {
            Self::Decode => "GPU decode",
            Self::CpuReference => "CPU reference",
            Self::HealthCheck => "health check",
        }
    }
}

struct Run<'a> {
    factory: &'a TargetFactory,
    config: &'a MalformedConfig,
    worker: Option<Worker>,
    tally: MalformedTally,
    started: Instant,
    since_check: Vec<String>,
    timeouts: usize,
    device_memory_reported: bool,
    host_baseline: Option<u64>,
    host_memory_reported: bool,
}

impl<'a> Run<'a> {
    fn start(
        label: &str,
        factory: &'a TargetFactory,
        config: &'a MalformedConfig,
        count: usize,
    ) -> Self {
        emit(&format!(
            "J2K_MALFORMED_START {label}: {count} cases, timeout {}s, slow call {}s, health check every {} cases",
            config.timeout.as_secs(),
            config.slow.as_secs(),
            config.health_every
        ));
        let worker = Worker::spawn(factory, config.timeout)
            .unwrap_or_else(|detail| panic!("{label}: could not build the first target: {detail}"));
        match worker.call(Request::Health, config.timeout) {
            Ok(Ok(Reply::Checked(Ok(()), _))) => {}
            Ok(Ok(Reply::Checked(Err(detail), _))) => {
                panic!("{label}: known-good decode failed before any malformed case: {detail}")
            }
            Ok(Ok(Reply::Report(..) | Reply::Cpu(_))) => {
                unreachable!("a health check answers with Checked")
            }
            Ok(Err(detail)) => {
                panic!("{label}: known-good decode panicked before any malformed case: {detail}")
            }
            Err(Stall::Timeout(_) | Stall::Gone) => {
                // Dropping a stuck worker would wait for it forever.
                worker.abandon();
                panic!(
                    "{label}: known-good decode did not finish within {}s",
                    config.timeout.as_secs()
                )
            }
        }
        Self {
            factory,
            config,
            worker: Some(worker),
            tally: MalformedTally {
                label: label.to_string(),
                ..MalformedTally::default()
            },
            started: Instant::now(),
            since_check: Vec::new(),
            timeouts: 0,
            device_memory_reported: false,
            host_baseline: host_resident_bytes(),
            host_memory_reported: false,
        }
    }

    /// Run one case. Returns `false` when the run must stop.
    fn case(&mut self, index: usize, case: &MalformedCase) -> bool {
        self.tally.cases += 1;
        self.tally.per_mutation.entry(case.mutation).or_default().0 += 1;
        self.tally
            .per_seed
            .entry(case.seed.clone())
            .or_default()
            .cases += 1;
        self.since_check.push(case.id.clone());
        if self.config.trace {
            emit(&format!(
                "J2K_MALFORMED_CASE {} {}",
                self.tally.label, case.id
            ));
        }
        let Some(report) = self.decode(case) else {
            return self.recover(case);
        };
        if self.config.trace {
            emit(&format!(
                "J2K_MALFORMED_CASE_GPU_DONE {} {} host growth {} MiB",
                self.tally.label,
                case.id,
                self.host_growth_mib()
            ));
        }
        let Some(cpu) = self.cpu_reference(case) else {
            return self.recover(case);
        };
        if self.config.trace {
            emit(&format!(
                "J2K_MALFORMED_CASE_DONE {} {} host growth {} MiB",
                self.tally.label,
                case.id,
                self.host_growth_mib()
            ));
        }
        let periodic = (index + 1).is_multiple_of(self.config.health_every);
        match self.tally_report(case, report, &cpu, periodic) {
            After::Next => true,
            After::Check => self.health_check(case),
            After::Rebuild => self.rebuild(case),
        }
    }

    fn host_growth_mib(&self) -> String {
        self.host_baseline.zip(host_resident_bytes()).map_or_else(
            || "unknown".to_string(),
            |(baseline, now)| (now.saturating_sub(baseline) >> 20).to_string(),
        )
    }

    /// The timed GPU call. `None` when it panicked or stalled; the finding
    /// is already recorded.
    fn decode(&mut self, case: &MalformedCase) -> Option<CaseReport> {
        let started = Instant::now();
        let reply = self.call(Request::Decode(case.clone()), case, Step::Decode);
        let elapsed = started.elapsed();
        let (report, memory) = match reply? {
            Reply::Report(report, memory) => (report, memory),
            Reply::Checked(..) | Reply::Cpu(_) => unreachable!("a decode answers with Report"),
        };
        self.tally.record_call_time(elapsed, &case.id);
        if elapsed > self.config.slow {
            let detail = format!(
                "GPU call took {:.1}s (slow-call limit {:.1}s)",
                elapsed.as_secs_f64(),
                self.config.slow.as_secs_f64()
            );
            self.record_finding(case, FindingKind::SlowCall, detail);
        }
        self.check_device_memory(case, memory);
        Some(report)
    }

    /// The CPU decode of the same case, timed separately from the GPU call.
    fn cpu_reference(&mut self, case: &MalformedCase) -> Option<CpuReference> {
        let started = Instant::now();
        let request = Request::CpuReference(case.clone());
        let reply = self.call(request, case, Step::CpuReference)?;
        if started.elapsed() > self.config.slow {
            self.tally.add_note("slow-cpu-reference", &case.id);
        }
        match reply {
            Reply::Cpu(cpu) => Some(cpu),
            Reply::Report(..) | Reply::Checked(..) => {
                unreachable!("a CPU reference answers with Cpu")
            }
        }
    }

    /// Send one request. Records a panic, timeout, or lost thread as a
    /// finding against `case` and returns `None`; the worker is dropped on a
    /// stall so `recover` builds a fresh one.
    fn call(&mut self, request: Request, case: &MalformedCase, step: Step) -> Option<Reply> {
        let worker = self.worker.as_ref()?;
        let what = step.label();
        match worker.call(request, self.config.timeout) {
            Ok(Ok(reply)) => Some(reply),
            Ok(Err(detail)) => {
                let detail = format!("{what} panicked: {detail}");
                self.record_finding(case, FindingKind::Panic, detail);
                None
            }
            Err(Stall::Timeout(elapsed)) => {
                self.timeouts += 1;
                if let Some(worker) = self.worker.take() {
                    worker.abandon();
                }
                let kind = if step == Step::CpuReference {
                    FindingKind::CpuReferenceTimeout
                } else {
                    FindingKind::Timeout
                };
                let detail = format!(
                    "{what} still running after {:.1}s (limit {:.1}s); abandoned it",
                    elapsed.as_secs_f64(),
                    self.config.timeout.as_secs_f64()
                );
                self.record_finding(case, kind, detail);
                None
            }
            Err(Stall::Gone) => {
                self.worker = None;
                let detail = format!("target thread exited during {what}");
                self.record_finding(case, FindingKind::Panic, detail);
                None
            }
        }
    }

    fn tally_report(
        &mut self,
        case: &MalformedCase,
        report: CaseReport,
        cpu: &CpuReference,
        periodic: bool,
    ) -> After {
        if report.reached_device {
            self.tally.reached_device += 1;
            self.tally.per_mutation.entry(case.mutation).or_default().1 += 1;
        }
        self.check_parity(case, &report, cpu);
        let mut after = if periodic { After::Check } else { After::Next };
        match &report.outcome {
            DecodeOutcome::Ok => self.tally.ok += 1,
            DecodeOutcome::Error {
                kind,
                stage,
                session_unusable,
            } => {
                self.tally.record_error(*stage, kind, &case.id);
                after = After::Check;
                if *session_unusable {
                    self.tally.session_unusable += 1;
                    after = After::Rebuild;
                }
            }
        }
        for note in report.notes {
            self.tally.add_note(note, &case.id);
        }
        for (kind, detail) in report.findings {
            self.record_finding(case, kind, detail);
        }
        after
    }

    /// Compare the GPU results of `case` with the CPU's and record what that
    /// shows, with the seed's reach.
    fn check_parity(&mut self, case: &MalformedCase, report: &CaseReport, cpu: &CpuReference) {
        let parity = Parity::classify(&report.gpu_output(), &cpu.case);
        let seed = self.tally.per_seed.entry(case.seed.clone()).or_default();
        if report.reached_device {
            seed.reached_device += 1;
        } else {
            let why = match (&parity, &report.outcome) {
                (Parity::Unsupported(reason), _) => format!("unsupported: {reason}"),
                (_, DecodeOutcome::Error { kind, .. }) => kind.clone(),
                (_, DecodeOutcome::Ok) => "ok without device work".to_string(),
            };
            *seed.stopped_by.entry(why).or_default() += 1;
        }
        match parity {
            Parity::Identical => self.tally.identical += 1,
            Parity::BothRejected { gpu, cpu } => {
                self.tally.both_rejected += 1;
                if labels_differ(&gpu, &cpu) {
                    self.tally
                        .add_note("both-rejected-different-kinds", &case.id);
                }
            }
            Parity::Unsupported(reason) => {
                seed.unsupported += 1;
                self.tally.record_unsupported(reason, &case.id);
            }
            Parity::Finding(kind, detail) => self.record_finding(case, kind, detail),
        }
        match (&report.neighbour, &cpu.neighbour) {
            (Some(gpu), Some(expected)) => self.check_neighbour(case, gpu, expected),
            (None, None) => {}
            (Some(_), None) | (None, Some(_)) => self.record_finding(
                case,
                FindingKind::BatchContamination,
                "the valid neighbour has a GPU or a CPU result but not both".to_string(),
            ),
        }
    }

    /// Compare a batch case's valid neighbour with the CPU: any difference,
    /// or a failure not documented as unsupported, is contamination.
    fn check_neighbour(
        &mut self,
        case: &MalformedCase,
        gpu: &GpuOutput,
        cpu: &crate::malformed::CpuOutput,
    ) {
        match Parity::classify(gpu, cpu) {
            Parity::Identical => {}
            Parity::Unsupported(reason) => self
                .tally
                .record_unsupported(format!("valid neighbour: {reason}"), &case.id),
            Parity::BothRejected { gpu, cpu } => self.record_finding(
                case,
                FindingKind::BatchContamination,
                format!("valid neighbour rejected by the GPU ({gpu}) and the CPU ({cpu})"),
            ),
            Parity::Finding(_, detail) => self.record_finding(
                case,
                FindingKind::BatchContamination,
                format!("valid neighbour: {detail}"),
            ),
        }
    }

    /// Check the retained session with known-good decodes.
    fn health_check(&mut self, case: &MalformedCase) -> bool {
        self.tally.health_checks += 1;
        let Some(reply) = self.call(Request::Health, case, Step::HealthCheck) else {
            return self.recover(case);
        };
        let (health, memory) = match reply {
            Reply::Checked(health, memory) => (health, memory),
            Reply::Report(..) | Reply::Cpu(_) => {
                unreachable!("a health check answers with Checked")
            }
        };
        self.check_device_memory(case, memory);
        self.check_host_memory(case);
        if let Err(detail) = health {
            let detail = format!(
                "{detail}; cases since the last good check: {}",
                self.since_check.join(",")
            );
            self.record_finding(case, FindingKind::SessionCorrupted, detail);
            return self.rebuild(case);
        }
        self.since_check.clear();
        true
    }

    /// Replace the target after a stall or panic.
    fn recover(&mut self, case: &MalformedCase) -> bool {
        if self.timeouts >= MAX_TIMEOUTS {
            self.tally.stopped_early = Some(format!(
                "{} timeouts; the device is likely stuck",
                self.timeouts
            ));
            return false;
        }
        self.rebuild(case)
    }

    /// Build a fresh target: on the same thread when it is healthy, on a new
    /// one after a stall.
    fn rebuild(&mut self, case: &MalformedCase) -> bool {
        self.tally.resets += 1;
        self.since_check.clear();
        self.device_memory_reported = false;
        let result = match &self.worker {
            Some(worker) => match worker.call(Request::Rebuild, self.config.timeout) {
                Ok(Ok(_)) => Ok(()),
                Ok(Err(detail)) => Err(detail),
                Err(_) => Err("rebuilding the target did not finish".to_string()),
            },
            None => Worker::spawn(self.factory, self.config.timeout).map(|worker| {
                self.worker = Some(worker);
            }),
        };
        match result {
            Ok(()) => true,
            Err(detail) => {
                if let Some(worker) = self.worker.take() {
                    worker.abandon();
                }
                self.record_finding(case, FindingKind::ResetFailed, detail);
                self.tally.stopped_early = Some("no target could be built".to_string());
                false
            }
        }
    }

    fn check_device_memory(&mut self, case: &MalformedCase, memory: Option<DeviceMemory>) {
        let Some(memory) = memory else {
            return;
        };
        let peak = self
            .tally
            .peak_device_bytes
            .unwrap_or(0)
            .max(memory.peak_bytes);
        self.tally.peak_device_bytes = Some(peak);
        let limit = self.config.memory_limit_bytes;
        let over = memory.peak_bytes > limit || memory.live_bytes > limit;
        if self.device_memory_reported || !over {
            return;
        }
        self.device_memory_reported = true;
        let detail = format!(
            "session holds {} device bytes (peak {}), limit {limit}",
            memory.live_bytes, memory.peak_bytes
        );
        self.record_finding(case, FindingKind::DeviceMemory, detail);
    }

    fn check_host_memory(&mut self, case: &MalformedCase) {
        let (Some(baseline), Some(now)) = (self.host_baseline, host_resident_bytes()) else {
            return;
        };
        let growth = now.saturating_sub(baseline);
        let largest = self.tally.host_growth_bytes.unwrap_or(0).max(growth);
        self.tally.host_growth_bytes = Some(largest);
        if self.host_memory_reported || growth <= self.config.memory_limit_bytes {
            return;
        }
        self.host_memory_reported = true;
        let detail = format!(
            "resident set grew by {growth} bytes, limit {}; cases since the last check: {}",
            self.config.memory_limit_bytes,
            self.since_check.join(",")
        );
        self.record_finding(case, FindingKind::HostMemory, detail);
    }

    fn record_finding(&mut self, case: &MalformedCase, kind: FindingKind, detail: String) {
        emit(&format!(
            "J2K_MALFORMED_FINDING {} kind={kind:?} case={} detail={detail}",
            self.tally.label, case.id
        ));
        dump_case(self.config, case);
        self.tally.findings.push(Finding {
            case_id: case.id.clone(),
            kind,
            detail,
        });
    }

    fn progress(&self, done: usize, total: usize) {
        emit(&format!(
            "J2K_MALFORMED_PROGRESS {}: {done}/{total} cases, {} reached device, {} findings, host growth {} MiB, {:.1}s",
            self.tally.label,
            self.tally.reached_device,
            self.tally.findings.len(),
            self.host_growth_mib(),
            self.started.elapsed().as_secs_f64()
        ));
    }

    fn finish(mut self) -> MalformedTally {
        // Join a healthy worker so its session is released before returning.
        drop(self.worker.take());
        emit(&format!(
            "{}  elapsed: {:.1}s",
            self.tally.summary(),
            self.started.elapsed().as_secs_f64()
        ));
        self.tally
    }
}

fn dump_case(config: &MalformedConfig, case: &MalformedCase) {
    let Some(dir) = &config.dump_dir else {
        return;
    };
    let path = dir.join(case.id.replace('/', "__"));
    if let Err(error) =
        std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&path, &case.bytes))
    {
        emit(&format!(
            "warning: could not write malformed case {} to {}: {error}",
            case.id,
            path.display()
        ));
    }
}

/// The process's resident set in bytes, on Linux and macOS.
fn host_resident_bytes() -> Option<u64> {
    if cfg!(target_os = "linux") {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let line = status.lines().find(|line| line.starts_with("VmRSS:"))?;
        let kib = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
        return kib.checked_mul(1024);
    }
    if cfg!(target_os = "macos") {
        let output = std::process::Command::new("/bin/ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .ok()?;
        let kib = String::from_utf8(output.stdout)
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()?;
        return kib.checked_mul(1024);
    }
    None
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        time::Duration,
    };

    use super::{
        run_malformed_cases, CaseReport, CpuReference, FindingKind, MalformedCase, MalformedConfig,
        MalformedTarget, SeedExclusion, TargetFactory,
    };
    use crate::malformed::{CanaryWindow, CpuOutput, ErrorStage, GpuOutput};

    /// Sleeps for 100 ms per unit of the first byte, panics on 0xff, and
    /// returns an unusable-session error on 0xfe, which the CPU rejects too.
    struct Scripted;

    impl MalformedTarget for Scripted {
        fn decode(&mut self, case: &MalformedCase) -> CaseReport {
            match case.bytes.first().copied().unwrap_or(0) {
                0xff => panic!("scripted panic"),
                0xfe => CaseReport::error("Lost", ErrorStage::Device, true, true),
                units => {
                    std::thread::sleep(Duration::from_millis(100 * u64::from(units)));
                    CaseReport::decoded(Ok(vec![units]), true)
                }
            }
        }

        fn cpu_reference(&mut self, case: &MalformedCase) -> CpuReference {
            CpuReference::single(match case.bytes.first().copied().unwrap_or(0) {
                0xfe => CpuOutput::Rejected("Lost".to_string()),
                units => CpuOutput::Decoded(vec![units]),
            })
        }

        fn health_check(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    fn scripted_factory(builds: &Arc<AtomicUsize>) -> TargetFactory {
        let builds = Arc::clone(builds);
        Arc::new(move || {
            builds.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(Scripted) as Box<dyn MalformedTarget>)
        })
    }

    fn case(index: usize, first: u8) -> MalformedCase {
        MalformedCase {
            id: format!("t/s/test/{index}"),
            seed: "s".to_string(),
            mutation: "test",
            bytes: vec![first],
        }
    }

    fn config(timeout_ms: u64, slow_ms: u64) -> MalformedConfig {
        MalformedConfig {
            cases: 0,
            only: Vec::new(),
            timeout: Duration::from_millis(timeout_ms),
            slow: Duration::from_millis(slow_ms),
            memory_limit_bytes: u64::MAX,
            health_every: 16,
            dump_dir: None,
            trace: false,
        }
    }

    #[test]
    fn stalls_panics_and_unusable_sessions_are_handled_and_the_run_continues() {
        let builds = Arc::new(AtomicUsize::new(0));
        let cases = [
            case(0, 0),
            case(1, 30),
            case(2, 0),
            case(3, 0xff),
            case(4, 0xfe),
            case(5, 0),
        ];
        let factory = scripted_factory(&builds);
        let tally = run_malformed_cases("scripted", &factory, &cases, &[], &config(1_000, 60_000));
        let kinds = tally
            .findings
            .iter()
            .map(|finding| (finding.case_id.as_str(), finding.kind))
            .collect::<Vec<_>>();
        assert_eq!(
            kinds,
            [
                ("t/s/test/1", FindingKind::Timeout),
                ("t/s/test/3", FindingKind::Panic)
            ]
        );
        assert_eq!(tally.cases, 6);
        assert_eq!(tally.ok, 3);
        assert_eq!(tally.identical, 3);
        assert_eq!(tally.both_rejected, 1);
        assert_eq!(tally.session_unusable, 1);
        // The first build, then one each after the timeout, the panic, and
        // the unusable session.
        assert_eq!(builds.load(Ordering::SeqCst), 4);
        assert_eq!(tally.resets, 3);
        assert!(tally.stopped_early.is_none());
    }

    #[test]
    fn slow_calls_that_finish_are_findings() {
        let builds = Arc::new(AtomicUsize::new(0));
        let factory = scripted_factory(&builds);
        let tally = run_malformed_cases(
            "scripted",
            &factory,
            &[case(0, 5)],
            &[],
            &config(60_000, 200),
        );
        let kinds = tally
            .findings
            .iter()
            .map(|finding| finding.kind)
            .collect::<Vec<_>>();
        assert_eq!(kinds, [FindingKind::SlowCall]);
        assert_eq!(tally.ok, 1);
    }

    #[test]
    fn the_run_stops_after_repeated_timeouts() {
        let builds = Arc::new(AtomicUsize::new(0));
        let factory = scripted_factory(&builds);
        let cases = (0..5).map(|index| case(index, 20)).collect::<Vec<_>>();
        let tally = run_malformed_cases("scripted", &factory, &cases, &[], &config(500, 60_000));
        assert_eq!(tally.findings.len(), 3);
        assert!(tally
            .findings
            .iter()
            .all(|finding| finding.kind == FindingKind::Timeout));
        assert_eq!(tally.cases, 3);
        assert!(tally.stopped_early.is_some());
    }

    /// One GPU-versus-CPU scenario per case, named by the case's only byte.
    #[derive(Clone, Copy)]
    enum Scenario {
        Identical,
        Differs,
        AcceptsCpuRejects,
        FailsCpuDecodes,
        UnsupportedCpuDecodes,
        BothRejectSameCause,
        BothRejectDifferentCauses,
        OkWithoutBytes,
        UnreadableOutput,
        NeighbourDiffers,
        NeighbourFailsWithGroup,
        NeighbourFails,
        NeighbourMissingReference,
        NotReached,
        WritesOutsideWindow,
    }

    const SCENARIOS: [Scenario; 15] = [
        Scenario::Identical,
        Scenario::Differs,
        Scenario::AcceptsCpuRejects,
        Scenario::FailsCpuDecodes,
        Scenario::UnsupportedCpuDecodes,
        Scenario::BothRejectSameCause,
        Scenario::BothRejectDifferentCauses,
        Scenario::OkWithoutBytes,
        Scenario::UnreadableOutput,
        Scenario::NeighbourDiffers,
        Scenario::NeighbourFailsWithGroup,
        Scenario::NeighbourFails,
        Scenario::NeighbourMissingReference,
        Scenario::NotReached,
        Scenario::WritesOutsideWindow,
    ];

    struct ParityScripted;

    fn scenario(case: &MalformedCase) -> Scenario {
        SCENARIOS[usize::from(case.bytes[0])]
    }

    fn pixels() -> Vec<u8> {
        vec![10, 20, 30]
    }

    impl MalformedTarget for ParityScripted {
        fn decode(&mut self, case: &MalformedCase) -> CaseReport {
            let ok = CaseReport::decoded(Ok(pixels()), true);
            let neighbour_ok = GpuOutput::Decoded(Ok(pixels()));
            match scenario(case) {
                Scenario::Identical | Scenario::AcceptsCpuRejects => ok,
                Scenario::Differs => CaseReport::decoded(Ok(vec![10, 21, 30]), true),
                Scenario::FailsCpuDecodes => {
                    CaseReport::error("Kernel(status 3)", ErrorStage::Device, false, true)
                }
                Scenario::UnsupportedCpuDecodes | Scenario::NotReached => {
                    CaseReport::error("Unsupported(tiles)", ErrorStage::BeforeDevice, false, false)
                        .unsupported("multi-tile codestreams")
                }
                Scenario::BothRejectSameCause | Scenario::BothRejectDifferentCauses => {
                    CaseReport::error(
                        "NativeDecode(invalid marker)",
                        ErrorStage::BeforeDevice,
                        false,
                        false,
                    )
                }
                Scenario::OkWithoutBytes => {
                    CaseReport::new(crate::malformed::DecodeOutcome::Ok, true)
                }
                Scenario::UnreadableOutput => {
                    CaseReport::decoded(Err("map failed".to_string()), true)
                }
                Scenario::NeighbourDiffers => {
                    ok.with_neighbour(GpuOutput::Decoded(Ok(vec![0, 0, 0])))
                }
                Scenario::NeighbourFailsWithGroup => {
                    CaseReport::error("Kernel(status 3)", ErrorStage::Device, false, true)
                        .with_neighbour(GpuOutput::Failed {
                            kind: "Kernel(status 3)".to_string(),
                            unsupported: Some("a batch group fails as a unit".to_string()),
                        })
                }
                Scenario::NeighbourFails => ok.with_neighbour(GpuOutput::Failed {
                    kind: "Kernel(status 3)".to_string(),
                    unsupported: None,
                }),
                Scenario::NeighbourMissingReference => ok.with_neighbour(neighbour_ok),
                Scenario::WritesOutsideWindow => decode_into_window_with_a_stray_write(),
            }
        }

        fn cpu_reference(&mut self, case: &MalformedCase) -> CpuReference {
            let decoded = CpuOutput::Decoded(pixels());
            let cpu = |case| CpuReference {
                case,
                neighbour: Some(CpuOutput::Decoded(pixels())),
            };
            match scenario(case) {
                Scenario::AcceptsCpuRejects | Scenario::BothRejectSameCause => {
                    CpuReference::single(CpuOutput::Rejected("Native(invalid marker)".to_string()))
                }
                Scenario::BothRejectDifferentCauses => {
                    CpuReference::single(CpuOutput::Rejected("Native(truncated)".to_string()))
                }
                Scenario::NeighbourDiffers
                | Scenario::NeighbourFails
                | Scenario::NeighbourFailsWithGroup => cpu(decoded),
                _ => CpuReference::single(decoded),
            }
        }

        fn health_check(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    /// A target's report for a decode into a caller buffer that wrote the
    /// CPU's pixels into the window, and one byte into the padding of its
    /// first row.
    fn decode_into_window_with_a_stray_write() -> CaseReport {
        // One row of the three pixel bytes, with two bytes of padding, at
        // byte 2 of an 8-byte buffer.
        let window = CanaryWindow::new(8, 2, 5, 3, 1).expect("the window fits");
        let mut buffer = window.filled();
        buffer[2..5].copy_from_slice(&pixels());
        buffer[6] = !CanaryWindow::canary(6);
        let report = CaseReport::decoded(Ok(window.window_bytes(&buffer)), true);
        match window.writes_outside(&buffer) {
            Some(detail) => report.with_finding(FindingKind::OutOfBoundsWrite, detail),
            None => report,
        }
    }

    fn parity_case(scenario: usize, seed: &str) -> MalformedCase {
        MalformedCase {
            id: format!("t/{seed}/parity/{scenario}"),
            seed: seed.to_string(),
            mutation: "parity",
            bytes: vec![u8::try_from(scenario).expect("few scenarios")],
        }
    }

    fn parity_run(scenarios: &[usize]) -> crate::malformed::MalformedTally {
        let factory: TargetFactory =
            Arc::new(|| Ok(Box::new(ParityScripted) as Box<dyn MalformedTarget>));
        let cases = scenarios
            .iter()
            .map(|&index| {
                let seed = if matches!(SCENARIOS[index], Scenario::NotReached) {
                    "tiled"
                } else {
                    "s"
                };
                parity_case(index, seed)
            })
            .collect::<Vec<_>>();
        let excluded = [SeedExclusion {
            seed: "cmyk".to_string(),
            reason: "the batch path decodes only RGB".to_string(),
        }];
        run_malformed_cases(
            "parity",
            &factory,
            &cases,
            &excluded,
            &config(60_000, 60_000),
        )
    }

    fn findings_of(scenario: usize) -> Vec<FindingKind> {
        parity_run(&[scenario])
            .findings
            .iter()
            .map(|finding| finding.kind)
            .collect()
    }

    #[test]
    fn identical_output_is_counted_and_not_a_finding() {
        let tally = parity_run(&[0]);
        assert!(tally.findings.is_empty());
        assert_eq!(tally.identical, 1);
    }

    #[test]
    fn output_that_differs_from_the_cpu_is_a_cpu_mismatch() {
        let tally = parity_run(&[1]);
        assert_eq!(tally.findings.len(), 1);
        let finding = &tally.findings[0];
        assert_eq!(finding.kind, FindingKind::CpuMismatch);
        assert_eq!(finding.case_id, "t/s/parity/1");
        assert!(
            finding.detail.contains("byte 1: 21 vs 20"),
            "{}",
            finding.detail
        );
    }

    #[test]
    fn output_for_an_input_the_cpu_rejects_is_a_finding() {
        assert_eq!(findings_of(2), [FindingKind::AcceptsCpuRejects]);
    }

    #[test]
    fn an_error_for_an_input_the_cpu_decodes_is_a_finding() {
        assert_eq!(findings_of(3), [FindingKind::RejectsCpuDecodes]);
    }

    #[test]
    fn a_documented_unsupported_error_is_counted_with_its_reason() {
        let tally = parity_run(&[4, 4]);
        assert!(tally.findings.is_empty());
        let (count, examples) = &tally.unsupported["multi-tile codestreams"];
        assert_eq!(*count, 2);
        assert_eq!(examples.len(), 2);
        assert_eq!(tally.per_seed["s"].unsupported, 2);
        assert!(tally
            .summary()
            .contains("unsupported multi-tile codestreams: 2"));
    }

    #[test]
    fn two_rejections_are_fine_and_different_causes_are_a_note() {
        let tally = parity_run(&[5, 6]);
        assert!(tally.findings.is_empty());
        assert_eq!(tally.both_rejected, 2);
        assert_eq!(tally.notes["both-rejected-different-kinds"], 1);
        assert_eq!(
            tally.note_examples["both-rejected-different-kinds"],
            ["t/s/parity/6"]
        );
    }

    #[test]
    fn output_missing_or_unreadable_is_a_cpu_mismatch() {
        assert_eq!(findings_of(7), [FindingKind::CpuMismatch]);
        assert_eq!(findings_of(8), [FindingKind::CpuMismatch]);
    }

    #[test]
    fn a_neighbour_that_differs_or_fails_is_contamination() {
        assert_eq!(findings_of(9), [FindingKind::BatchContamination]);
        assert_eq!(findings_of(11), [FindingKind::BatchContamination]);
        assert_eq!(findings_of(12), [FindingKind::BatchContamination]);
    }

    #[test]
    fn an_atomic_group_failure_keeps_the_primary_finding_and_exempts_only_the_neighbour() {
        let tally = parity_run(&[10]);
        assert_eq!(
            tally
                .findings
                .iter()
                .map(|finding| finding.kind)
                .collect::<Vec<_>>(),
            [FindingKind::RejectsCpuDecodes]
        );
        assert_eq!(
            tally.unsupported["valid neighbour: a batch group fails as a unit"].0,
            1
        );
    }

    #[test]
    fn seed_reach_names_the_seeds_that_never_reach_the_device_and_why() {
        let tally = parity_run(&[0, 13, 13]);
        assert_eq!(tally.per_seed["s"].reached_device, 1);
        let tiled = &tally.per_seed["tiled"];
        assert_eq!((tiled.cases, tiled.reached_device), (2, 0));
        assert_eq!(tiled.stopped_by["unsupported: multi-tile codestreams"], 2);
        let summary = tally.summary();
        assert!(
            summary.contains(
                "never reaches the device: seed tiled (2 cases): unsupported: multi-tile codestreams x2"
            ),
            "{summary}"
        );
        assert!(!summary.contains("never reaches the device: seed s "));
        assert!(summary.contains("excluded seed cmyk: the batch path decodes only RGB"));
    }

    #[test]
    fn a_write_outside_a_destination_window_is_a_finding_beside_parity() {
        let tally = parity_run(&[14]);
        let findings = tally
            .findings
            .iter()
            .map(|finding| (finding.kind, finding.detail.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(findings.len(), 1, "{findings:?}");
        assert_eq!(findings[0].0, FindingKind::OutOfBoundsWrite);
        assert!(
            findings[0]
                .1
                .contains("buffer byte 6 (in the padding of row 0)"),
            "{}",
            findings[0].1
        );
        // The window itself holds the CPU's pixels.
        assert_eq!(tally.identical, 1);
        assert!(tally
            .summary()
            .contains("kind=OutOfBoundsWrite case=t/s/parity/14"));
    }
}
