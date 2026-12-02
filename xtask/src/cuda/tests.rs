// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    clippy_non_library_suite_args, clippy_suite_args, exact_suite_args, listed_rust_tests,
    passed_rust_tests, reject_cuda_skip_markers, require_cuda_host, runtime_suite_args,
    successful_test_summaries, validate_complete_test_run, validate_cuda_device_probe,
    validate_exact_named_run, CUDA_CLIPPY_SUITES, CUDA_OPTIONAL_IGNORED_TESTS, CUDA_RUNTIME_SUITES,
    EXACT_CUDA_SUITES, HTJ2K_ENCODE_PARITY_TESTS, ML_CUDA_TESTS, TRANSCODE_PARITY_TESTS,
};
use crate::gpu_validation::ValidationMode;

mod command_plan;

#[cfg(unix)]
use super::{
    release_cuda, require_cuda_device, run_cargo_captured, run_release_cuda,
    test_support::use_test_nvidia_smi_program, validate_exact_inventory, CUDA_RELEASE_ENV,
};
#[cfg(unix)]
use crate::{process::use_test_cargo_program, test_command::RecordingProgram};

#[test]
fn exact_cuda_inventories_are_unique_and_have_audited_sizes() {
    let ht = HTJ2K_ENCODE_PARITY_TESTS
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let transcode = TRANSCODE_PARITY_TESTS
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let ml = ML_CUDA_TESTS
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(ht.len(), 8);
    assert_eq!(ht.len(), HTJ2K_ENCODE_PARITY_TESTS.len());
    assert_eq!(transcode.len(), 8);
    assert_eq!(transcode.len(), TRANSCODE_PARITY_TESTS.len());
    assert_eq!(ml.len(), 13);
    assert_eq!(ml.len(), ML_CUDA_TESTS.len());
    assert!(ml.contains("cuda_burn_decoder_construction_is_infallible_and_lazy"));
}

#[test]
fn release_commands_name_packages_features_and_non_benchmark_test_targets() {
    for suite in CUDA_RUNTIME_SUITES {
        let args = runtime_suite_args(suite, ValidationMode::Full);
        assert!(args.windows(2).any(|pair| pair == ["-p", suite.package]));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["--features", suite.features]));
        assert!(args.contains(&"--release"));
        assert!(args.contains(&"--lib"));
        assert!(args.contains(&"--bins"));
        assert!(args.contains(&"--tests"));
        assert!(args.contains(&"--examples"));
        assert!(!args.contains(&"--all-targets"));
        assert!(!args.contains(&"--benches"));
    }

    for suite in EXACT_CUDA_SUITES {
        let list_args = exact_suite_args(suite, true, ValidationMode::Full);
        let run_args = exact_suite_args(suite, false, ValidationMode::Full);
        for target in suite.test_targets {
            assert!(list_args.windows(2).any(|pair| pair == ["--test", target]));
        }
        assert!(list_args.contains(&"--list"));
        assert!(run_args.contains(&"--show-output"));
    }

    for suite in CUDA_CLIPPY_SUITES {
        let library_args = clippy_suite_args(suite);
        assert!(library_args
            .windows(2)
            .any(|pair| pair == ["-p", suite.package]));
        assert!(library_args
            .windows(2)
            .any(|pair| pair == ["--features", suite.features]));
        assert!(library_args.contains(&"--lib"));
        assert!(!library_args.contains(&"--all-targets"));
        assert!(library_args.ends_with(&["--", "-D", "warnings"]));

        let non_library_args = clippy_non_library_suite_args(suite);
        for target in ["--bins", "--examples", "--tests", "--benches"] {
            assert!(non_library_args.contains(&target));
        }
        assert!(!non_library_args.contains(&"--all-targets"));
        assert!(non_library_args.ends_with(&[
            "--",
            "-D",
            "warnings",
            "-A",
            "clippy::disallowed_methods",
            "-A",
            "clippy::disallowed_macros",
        ]));
    }
}

#[test]
fn cuda_host_and_device_probes_fail_closed() {
    assert!(require_cuda_host("linux", "x86_64").is_ok());
    assert!(require_cuda_host("macos", "aarch64").is_err());
    assert!(validate_cuda_device_probe("0, GPU-012345\n").is_ok());
    assert!(validate_cuda_device_probe("").is_err());
    assert!(validate_cuda_device_probe("No devices were found\n").is_err());
}

#[test]
fn cuda_skip_markers_and_equivalents_are_release_failures() {
    for output in [
        "J2K_GPU_TEST_SKIPPED gate=J2K_REQUIRE_CUDA_RUNTIME",
        "warning: skipping CUDA Oxide build",
        "CUDA runtime is unavailable",
        "reason=device-unavailable",
    ] {
        let error =
            reject_cuda_skip_markers(output, "CUDA").expect_err("every CUDA skip form must fail");
        assert!(error.contains("must fail rather than skip"));
    }
}

#[test]
fn complete_test_validation_rejects_missing_zero_and_partial_runs() {
    assert!(validate_complete_test_run("", "CUDA").is_err());
    assert!(validate_complete_test_run(
        "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        "CUDA",
    )
    .is_err());
    assert!(validate_complete_test_run(
        "test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out",
        "CUDA",
    )
    .is_err());
    assert!(validate_complete_test_run(
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out",
        "CUDA",
    )
    .is_err());
    assert!(validate_complete_test_run("test result: CANCELLED.", "CUDA").is_err());
}

#[test]
fn complete_test_validation_accepts_only_inventoried_ignored_tests() {
    let inventoried = "\
test alpha ... ok
test explicit_cuda_batch_decode_survives_malformed_inputs ... ignored, malformed-input GPU harness
test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out
";
    validate_complete_test_run(inventoried, "CUDA").unwrap();

    let other = "\
test alpha ... ok
test slow_soak ... ignored, long
test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out
";
    let error = validate_complete_test_run(other, "CUDA").unwrap_err();
    assert!(error.contains("slow_soak"), "{error}");

    let unaccounted = "\
test alpha ... ok
test explicit_cuda_batch_decode_survives_malformed_inputs ... ignored
test result: ok. 1 passed; 0 failed; 2 ignored; 0 measured; 0 filtered out
";
    assert!(validate_complete_test_run(unaccounted, "CUDA").is_err());
}

#[test]
fn optional_ignored_inventory_names_ignored_tests_that_exist() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let sources = [
        "crates/j2k-cuda/tests/malformed_input.rs",
        "crates/j2k-jpeg-cuda/tests/malformed_input.rs",
    ]
    .map(|path| std::fs::read_to_string(root.join(path)).expect("read harness test"))
    .join("\n");
    for name in CUDA_OPTIONAL_IGNORED_TESTS {
        let declaration = format!("#[ignore = \"malformed-input GPU harness; needs a CUDA device and fails without one; run with --ignored --nocapture\"]\nfn {name}()");
        assert!(
            sources.contains(&declaration),
            "{name} is not an ignored harness test"
        );
    }
}

#[test]
fn exact_named_validation_rejects_partial_or_substituted_success() {
    let expected = ["alpha", "beta"];
    let complete = "\
test alpha ... ok
test beta ... ok
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
";
    validate_exact_named_run(complete, "CUDA", &expected).unwrap();

    let partial = "\
test alpha ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
";
    assert!(validate_exact_named_run(partial, "CUDA", &expected).is_err());

    let substituted = "\
test alpha ... ok
test gamma ... ok
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
";
    assert!(validate_exact_named_run(substituted, "CUDA", &expected).is_err());
}

#[test]
fn rust_test_output_parsers_are_name_and_summary_exact() {
    let listed = listed_rust_tests("alpha: test\nbeta: test\n2 tests, 0 benchmarks\n");
    assert_eq!(listed.into_iter().collect::<Vec<_>>(), ["alpha", "beta"]);
    let passed = passed_rust_tests("test alpha ... ok\ntest beta ... ok\n");
    assert_eq!(passed.into_iter().collect::<Vec<_>>(), ["alpha", "beta"]);
    assert_eq!(
        successful_test_summaries(
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s"
        )
        .len(),
        1
    );
    assert_eq!(
        successful_test_summaries("Doc-tests j2k_cuda\nrunning 2 tests"),
        [] as [crate::cuda::test_output::TestSummary; 0]
    );
}

#[cfg(unix)]
fn shell_lines(lines: &[&str], prefix: &str, suffix: &str) -> String {
    lines
        .iter()
        .map(|line| format!("printf '%s\\n' '{prefix}{line}{suffix}'"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(unix)]
fn recording_cuda_cargo() -> RecordingProgram {
    let ml_count = ML_CUDA_TESTS.len();
    let ht_count = HTJ2K_ENCODE_PARITY_TESTS.len();
    let transcode_count = TRANSCODE_PARITY_TESTS.len();
    let ml_listed = shell_lines(ML_CUDA_TESTS, "", ": test");
    let ht_listed = shell_lines(HTJ2K_ENCODE_PARITY_TESTS, "", ": test");
    let transcode_listed = shell_lines(TRANSCODE_PARITY_TESTS, "", ": test");
    let ht_passed = shell_lines(HTJ2K_ENCODE_PARITY_TESTS, "test ", " ... ok");
    let transcode_passed = shell_lines(TRANSCODE_PARITY_TESTS, "test ", " ... ok");
    let ml_passed = shell_lines(ML_CUDA_TESTS, "test ", " ... ok");
    let script = format!(
        r#"case "$*" in
*"--list"*)
  case " $* " in
  *" -p j2k-ml "*) {ml_listed} ;;
  *" -p j2k-cuda "*) {ht_listed} ;;
  *" -p j2k-transcode-cuda "*) {transcode_listed} ;;
  esac
  exit 0
  ;;
*" --test "*)
  case " $* " in
  *" -p j2k-ml "*)
    {ml_passed}
    printf '%s\n' 'test result: ok. {ml_count} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out'
    ;;
  *" -p j2k-cuda "*)
    {ht_passed}
    printf '%s\n' 'test result: ok. {ht_count} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out'
    ;;
  *" -p j2k-transcode-cuda "*)
    {transcode_passed}
    printf '%s\n' 'test result: ok. {transcode_count} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out'
    ;;
  esac
  exit 0
  ;;
*"test --profile gpu-quick"*)
  {ml_passed}
  {ht_passed}
  {transcode_passed}
  printf '%s\n' 'test smoke ... ok'
  printf '%s\n' 'test result: ok. 21 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out'
  ;;
*"test --release"*)
  printf '%s\n' 'test smoke ... ok'
  printf '%s\n' 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out'
  ;;
esac"#
    );
    RecordingProgram::new("cuda-release-command-test", &script)
}

#[cfg(unix)]
#[test]
fn cuda_release_executes_the_complete_hermetic_command_plan() {
    let device = RecordingProgram::new("cuda-device-test", "printf '%s\\n' '0, GPU-HERMETIC'");
    let _device = use_test_nvidia_smi_program(device.program().as_os_str().to_owned());
    let cargo = recording_cuda_cargo();
    let _cargo = use_test_cargo_program(cargo.program().as_os_str().to_owned());

    let mut expected_runs = 1;
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        release_cuda(std::iter::empty())
            .expect("platform wrapper should execute the hermetic CUDA release plan");
        expected_runs += 1;
    } else {
        assert!(release_cuda(std::iter::empty()).is_err());
    }
    run_release_cuda("linux", "x86_64", ValidationMode::Full)
        .expect("platform-independent CUDA release plan");

    let log = cargo.log();
    let commands_per_run =
        1 + CUDA_CLIPPY_SUITES.len() * 2 + CUDA_RUNTIME_SUITES.len() + EXACT_CUDA_SUITES.len() * 2;
    assert_eq!(commands_per_run, 27);
    assert_eq!(
        log.lines()
            .filter(|line| line.starts_with("xtask cuda-ptx|"))
            .count(),
        expected_runs
    );
    assert_eq!(log.lines().count(), expected_runs * commands_per_run);
    assert!(log.lines().all(|line| line.contains("RUST_TEST_THREADS=1")));
    assert_eq!(device.log().lines().count(), expected_runs);
}

#[cfg(unix)]
#[test]
fn cuda_quick_executes_one_shared_runtime_graph() {
    let device = RecordingProgram::new("cuda-quick-device-test", "printf '%s\n' '0, GPU-QUICK'");
    let _device = use_test_nvidia_smi_program(device.program().as_os_str().to_owned());
    let cargo = recording_cuda_cargo();
    let _cargo = use_test_cargo_program(cargo.program().as_os_str().to_owned());

    run_release_cuda("linux", "x86_64", ValidationMode::Quick).expect("quick CUDA command plan");

    let log = cargo.log();
    assert_eq!(log.lines().count(), 2);
    assert!(log
        .lines()
        .next()
        .is_some_and(|line| line.starts_with("xtask cuda-ptx|")));
    assert!(!log.contains("clippy --profile gpu-quick"));
    assert_eq!(log.matches("test --profile gpu-quick").count(), 1);
    assert!(!log.contains("--list"));
    assert!(!log.contains(" --test "));
    assert!(!log.contains("test --release"));
}

#[cfg(unix)]
#[test]
fn cuda_device_override_is_nested_transactional_and_fail_closed() {
    let success = RecordingProgram::new("cuda-device-outer", "printf '%s\\n' '0, GPU-OUTER'");
    let _outer = use_test_nvidia_smi_program(success.program().as_os_str().to_owned());
    require_cuda_device().unwrap();

    {
        let failure = RecordingProgram::new("cuda-device-inner", "exit 9");
        let _inner = use_test_nvidia_smi_program(failure.program().as_os_str().to_owned());
        let error = require_cuda_device().unwrap_err();
        assert!(error.contains("exited with"));
    }

    require_cuda_device().unwrap();
    assert_eq!(success.log().lines().count(), 2);
}

#[cfg(unix)]
#[test]
fn exact_inventory_and_captured_cargo_report_subprocess_failures() {
    let mismatch = RecordingProgram::new(
        "cuda-inventory-mismatch",
        "printf '%s\\n' 'unexpected_test: test'",
    );
    {
        let _cargo = use_test_cargo_program(mismatch.program().as_os_str().to_owned());
        let error =
            validate_exact_inventory(&EXACT_CUDA_SUITES[0], ValidationMode::Full).unwrap_err();
        assert!(error.contains("inventory mismatch"));
        assert!(error.contains("unexpected_test"));
    }

    let success = RecordingProgram::new(
        "cuda-captured-success",
        "printf '%s\\n' 'captured stdout'; printf '%s\\n' 'captured stderr' >&2",
    );
    {
        let _cargo = use_test_cargo_program(success.program().as_os_str().to_owned());
        let output = run_cargo_captured(&["check"], CUDA_RELEASE_ENV, "captured CUDA").unwrap();
        assert!(output.contains("captured stdout"));
        assert!(output.contains("captured stderr"));
    }

    let failure = RecordingProgram::new("cuda-captured-failure", "exit 7");
    let _cargo = use_test_cargo_program(failure.program().as_os_str().to_owned());
    let error = run_cargo_captured(&["check"], CUDA_RELEASE_ENV, "captured CUDA").unwrap_err();
    assert!(error.contains("exited with"));
    assert!(error.contains("captured CUDA"));
}
