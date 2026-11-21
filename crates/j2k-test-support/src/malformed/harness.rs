// SPDX-License-Identifier: MIT OR Apache-2.0

//! Runs malformed cases against one GPU decode entry point with a deadline
//! per call, panic capture, memory checks, and periodic known-good session
//! checks.

use std::{io::Write as _, sync::Arc, time::Instant};

use super::{
    worker::{Reply, Request, Stall, Worker},
    CaseReport, DecodeOutcome, DeviceMemory, Finding, FindingKind, MalformedCase, MalformedConfig,
    MalformedTally,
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
    /// call is timed as GPU work.
    fn decode(&mut self, case: &MalformedCase) -> CaseReport;
    /// Compare the last successful decode with the CPU, adding notes. Timed
    /// separately so a slow CPU decode is never reported as a GPU problem.
    fn compare_with_cpu(&mut self, _case: &MalformedCase, report: CaseReport) -> CaseReport {
        report
    }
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
/// case. Panics, failed session checks, memory over the limit, and per-call
/// findings are recorded the same way, so one run reports every problem it
/// meets.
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
    config: &MalformedConfig,
) -> MalformedTally {
    let mut run = Run::start(label, factory, config, cases.len());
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
            Ok(Ok(Reply::Report(..))) => unreachable!("a health check answers with Checked"),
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
        let Some(report) = self.compare(case, report) else {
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
        match self.tally_report(case, report, periodic) {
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
            Reply::Checked(..) => unreachable!("a decode answers with Report"),
        };
        self.tally.record_call_time(elapsed, &case.id);
        if elapsed > self.config.slow {
            let detail = format!(
                "GPU call took {:.1}s (slow-call limit {}s)",
                elapsed.as_secs_f64(),
                self.config.slow.as_secs()
            );
            self.record_finding(case, FindingKind::SlowCall, detail);
        }
        self.check_device_memory(case, memory);
        Some(report)
    }

    /// The CPU comparison, timed separately from the GPU call.
    fn compare(&mut self, case: &MalformedCase, report: CaseReport) -> Option<CaseReport> {
        let started = Instant::now();
        let request = Request::Compare(case.clone(), report);
        let reply = self.call(request, case, Step::CpuReference)?;
        if started.elapsed() > self.config.slow {
            self.tally.add_note("slow-cpu-reference", &case.id);
        }
        match reply {
            Reply::Report(report, _) => Some(report),
            Reply::Checked(..) => unreachable!("a comparison answers with Report"),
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
                    "{what} still running after {:.1}s (limit {}s); abandoned it",
                    elapsed.as_secs_f64(),
                    self.config.timeout.as_secs()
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

    fn tally_report(&mut self, case: &MalformedCase, report: CaseReport, periodic: bool) -> After {
        if report.reached_device {
            self.tally.reached_device += 1;
            self.tally.per_mutation.entry(case.mutation).or_default().1 += 1;
        }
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

    /// Check the retained session with known-good decodes.
    fn health_check(&mut self, case: &MalformedCase) -> bool {
        self.tally.health_checks += 1;
        let Some(reply) = self.call(Request::Health, case, Step::HealthCheck) else {
            return self.recover(case);
        };
        let (health, memory) = match reply {
            Reply::Checked(health, memory) => (health, memory),
            Reply::Report(..) => unreachable!("a health check answers with Checked"),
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
        run_malformed_cases, CaseReport, DecodeOutcome, FindingKind, MalformedCase,
        MalformedConfig, MalformedTarget, TargetFactory,
    };
    use crate::malformed::ErrorStage;

    /// Sleeps for 100 ms per unit of the first byte, panics on 0xff, and
    /// returns an unusable-session error on 0xfe.
    struct Scripted;

    impl MalformedTarget for Scripted {
        fn decode(&mut self, case: &MalformedCase) -> CaseReport {
            match case.bytes.first().copied().unwrap_or(0) {
                0xff => panic!("scripted panic"),
                0xfe => CaseReport::error("Lost", ErrorStage::Device, true, true),
                units => {
                    std::thread::sleep(Duration::from_millis(100 * u64::from(units)));
                    CaseReport::new(DecodeOutcome::Ok, true)
                }
            }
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
        let tally = run_malformed_cases("scripted", &factory, &cases, &config(1_000, 60_000));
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
        let tally = run_malformed_cases("scripted", &factory, &[case(0, 5)], &config(60_000, 200));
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
        let tally = run_malformed_cases("scripted", &factory, &cases, &config(500, 60_000));
        assert_eq!(tally.findings.len(), 3);
        assert!(tally
            .findings
            .iter()
            .all(|finding| finding.kind == FindingKind::Timeout));
        assert_eq!(tally.cases, 3);
        assert!(tally.stopped_early.is_some());
    }
}
