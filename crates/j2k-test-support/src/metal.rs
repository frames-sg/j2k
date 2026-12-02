// SPDX-License-Identifier: MIT OR Apache-2.0

//! Environment gates used by Metal tests and validation.

use crate::{gpu_device_unavailable_is_skip, gpu_test_gate};

const METAL_RUNTIME_GATE: &str = "J2K_REQUIRE_METAL_RUNTIME";

/// Returns true when tests should require a working Metal runtime.
pub fn metal_runtime_required() -> bool {
    std::env::var_os(METAL_RUNTIME_GATE).is_some()
}

/// Returns true when a Metal-gated test should run.
pub fn metal_runtime_gate(context: &str) -> bool {
    gpu_test_gate(metal_runtime_required(), METAL_RUNTIME_GATE, context)
}

/// Returns true when a Metal test should skip after observing device/runtime absence.
pub fn metal_device_unavailable_is_skip(context: &str) -> bool {
    gpu_device_unavailable_is_skip(metal_runtime_required(), METAL_RUNTIME_GATE, context)
}

/// Set in the child process [`run_under_metal_api_validation`] starts.
const API_VALIDATION_CHILD: &str = "J2K_METAL_API_VALIDATION_CHILD";

/// Runs the calling test again in a child process with Metal API validation
/// on, and returns whether this process is that child.
///
/// API validation (`MTL_DEBUG_LAYER=1` with `METAL_DEVICE_WRAPPER_TYPE=1`,
/// which Xcode enables for debug runs) aborts the process at an invalid
/// command, such as a dispatch of an empty grid or a buffer too small for
/// its kernel argument, so it can only be checked in a process of its own.
/// Call this after [`metal_runtime_gate`] with `module_path!()` and the
/// test function's name, and return when it returns `false`: the parent
/// runs only the child, and the test body runs in the child.
///
/// # Panics
///
/// Panics in the parent when the child can't start, fails, aborts, or
/// doesn't run exactly that one test, with the child's output.
#[must_use]
pub fn run_under_metal_api_validation(module_path: &str, test: &str) -> bool {
    if std::env::var_os(API_VALIDATION_CHILD).is_some() {
        return true;
    }
    // libtest names a test by its module path without the crate name.
    let name = module_path
        .split_once("::")
        .map_or_else(|| test.to_string(), |(_, path)| format!("{path}::{test}"));
    let executable = std::env::current_exe().expect("path of the running test binary");
    let output = std::process::Command::new(executable)
        .args([
            name.as_str(),
            "--exact",
            "--include-ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env(API_VALIDATION_CHILD, "1")
        .env("MTL_DEBUG_LAYER", "1")
        .env("MTL_DEBUG_LAYER_ERROR_MODE", "assert")
        .env("METAL_DEVICE_WRAPPER_TYPE", "1")
        .output()
        .expect("start the Metal API validation child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("test result: ok. 1 passed"),
        "{name} under Metal API validation: {}\n--- stdout\n{stdout}\n--- stderr\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    false
}
