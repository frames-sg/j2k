use std::collections::BTreeSet;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::Path;

use proc_macro2::{TokenStream, TokenTree};
use syn::visit::{self, Visit};

use crate::codegen_commands::codec_math_codegen;
use crate::command_support::{
    command_output_os, run_cargo, run_cargo_with_env, run_nightly_cargo,
    run_nightly_cargo_in_dir_owned, run_program, rust_sources,
};
use crate::gpu_validation::{GpuSkipLog, GPU_TEST_SKIP_LOG_ENV};
use crate::panic_surface::panic_surface;
use crate::release_commands::published_library_packages;

const NO_STD_TARGET: &str = "aarch64-unknown-none";
const NO_STD_CORE_PORTABLE_TARGET: &str = "wasm32-unknown-unknown";

pub(super) fn ci() -> Result<(), String> {
    fmt()?;
    codec_math_codegen(std::iter::empty::<String>())?;
    // Checks digests only. The release-cuda lane rebuilds the PTX.
    run_cargo(&["xtask", "cuda-ptx", "--sources-only"])?;
    clippy()?;
    panic_surface()?;
    test()?;
    doc()?;
    verify_jpeg_simd_unsafe_boundary()
}

pub(super) fn repo_lint(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    if let Some(argument) = args.next() {
        return Err(format!("unknown repo-lint argument `{argument}`"));
    }

    run_cargo(&[
        "test",
        "-p",
        "xtask",
        "--test",
        "repo_lint",
        "--",
        "--nocapture",
    ])
}

pub(super) fn fmt() -> Result<(), String> {
    run_cargo(&["fmt", "--all", "--", "--check"])
}

pub(super) fn clippy() -> Result<(), String> {
    run_cargo(&[
        "clippy",
        "--workspace",
        "--lib",
        "--all-features",
        "--",
        "-D",
        "warnings",
    ])?;
    run_cargo(&[
        "clippy",
        "--workspace",
        "--bins",
        "--examples",
        "--tests",
        "--benches",
        "--all-features",
        "--",
        "-D",
        "warnings",
        "-A",
        "clippy::disallowed_methods",
        "-A",
        "clippy::disallowed_macros",
    ])?;
    run_cargo(&[
        "clippy",
        "-p",
        "xtask",
        "--test",
        "repo_lint",
        "--all-features",
        "--",
        "-D",
        "warnings",
    ])
}

/// Packages held to the strict pedantic + nursery gate. The gate is a ratchet:
/// add a package once it is clean, and never drop one to make the gate pass.
const STRICT_CLIPPY_PACKAGES: &[&str] = &[
    "j2k-native",
    "j2k",
    "j2k-alloc-probe",
    "j2k-cli",
    "j2k-codec-math",
    "j2k-compare",
    "j2k-core",
    "j2k-cuda",
    "j2k-cuda-build-support",
    "j2k-cuda-j2k-engine",
    "j2k-cuda-jpeg-engine",
    "j2k-cuda-runtime",
    "j2k-cuda-transcode-engine",
    "j2k-jpeg",
    "j2k-jpeg-cuda",
    "j2k-jpeg-metal",
    "j2k-jpegls",
    "j2k-metal",
    "j2k-metal-support",
    "j2k-ml",
    "j2k-mpsgraph",
    "j2k-mpsgraph-support",
    "j2k-profile",
    "j2k-python",
    "j2k-t803",
    "j2k-test-support",
    "j2k-tilecodec",
    "j2k-transcode",
    "j2k-transcode-cuda",
    "j2k-transcode-metal",
    "j2k-transcode-test-support",
    "j2k-types",
    "xtask",
];

pub(super) fn clippy_strict() -> Result<(), String> {
    let mut library_args = vec!["clippy"];
    append_strict_clippy_packages(&mut library_args);
    library_args.extend(["--lib", "--all-features", "--no-deps"]);
    append_strict_clippy_lints(&mut library_args);
    run_cargo(&library_args)?;

    let mut non_library_args = vec!["clippy"];
    append_strict_clippy_packages(&mut non_library_args);
    non_library_args.extend([
        "--bins",
        "--examples",
        "--tests",
        "--benches",
        "--all-features",
        "--no-deps",
    ]);
    append_strict_clippy_lints(&mut non_library_args);
    non_library_args.extend([
        "-A",
        "clippy::disallowed_methods",
        "-A",
        "clippy::disallowed_macros",
        "-A",
        "clippy::significant_drop_tightening",
    ]);

    run_cargo(&non_library_args)
}

fn append_strict_clippy_packages(args: &mut Vec<&'static str>) {
    for &package in STRICT_CLIPPY_PACKAGES {
        args.extend(["-p", package]);
    }
}

fn append_strict_clippy_lints(args: &mut Vec<&'static str>) {
    args.extend([
        "--",
        "-W",
        "clippy::pedantic",
        "-W",
        "clippy::nursery",
        "-D",
        "warnings",
    ]);

    // Keep the strict gate useful as a ratchet: enable pedantic/nursery, but
    // baseline high-noise codec-math lints so new lint classes still fail.
    for lint in STRICT_CLIPPY_BASELINE_ALLOWED_LINTS {
        args.extend(["-A", lint]);
    }
}

const STRICT_CLIPPY_BASELINE_ALLOWED_LINTS: &[&str] = &[
    "clippy::bool_to_int_with_if",
    "clippy::branches_sharing_code",
    "clippy::cast_lossless",
    "clippy::cast_possible_truncation",
    "clippy::cast_possible_wrap",
    "clippy::cast_precision_loss",
    "clippy::cast_sign_loss",
    "clippy::checked_conversions",
    "clippy::cognitive_complexity",
    "clippy::doc_markdown",
    "clippy::elidable_lifetime_names",
    "clippy::explicit_deref_methods",
    "clippy::explicit_iter_loop",
    "clippy::float_cmp",
    "clippy::if_not_else",
    "clippy::inconsistent_struct_constructor",
    "clippy::inline_always",
    "clippy::items_after_statements",
    "clippy::manual_let_else",
    "clippy::map_unwrap_or",
    "clippy::match_same_arms",
    "clippy::missing_const_for_fn",
    "clippy::missing_errors_doc",
    "clippy::must_use_candidate",
    "clippy::needless_collect",
    "clippy::needless_pass_by_ref_mut",
    "clippy::needless_pass_by_value",
    "clippy::no_effect_underscore_binding",
    "clippy::option_if_let_else",
    "clippy::or_fun_call",
    "clippy::redundant_clone",
    "clippy::redundant_closure_for_method_calls",
    "clippy::redundant_else",
    "clippy::redundant_pub_crate",
    "clippy::similar_names",
    "clippy::struct_excessive_bools",
    "clippy::struct_field_names",
    "clippy::suboptimal_flops",
    "clippy::suspicious_operation_groupings",
    "clippy::too_many_lines",
    "clippy::trivially_copy_pass_by_ref",
    "clippy::unnecessary_wraps",
    "clippy::unreadable_literal",
    "clippy::used_underscore_binding",
    "clippy::useless_let_if_seq",
];

pub(super) fn test() -> Result<(), String> {
    let skips = GpuSkipLog::new("xtask-test")?;
    let skip_env = [(GPU_TEST_SKIP_LOG_ENV, skips.path())];
    if env::consts::OS != "macos" {
        test_workspace_without_benches(&[], &skip_env)?;
        test_alloc_probe()?;
        test_downstream_examples()?;
        return skips.report("cargo xtask test");
    }

    test_workspace_without_benches(&["--exclude", "j2k-metal"], &skip_env)?;
    test_alloc_probe()?;
    test_j2k_metal_without_benches(&skip_env)?;
    test_downstream_examples()?;
    skips.report("cargo xtask test")
}

fn test_workspace_without_benches(
    extra_args: &[&str],
    skip_env: &[(&str, &str)],
) -> Result<(), String> {
    let mut test_args = vec![
        "test",
        "--workspace",
        "--all-features",
        "--lib",
        "--bins",
        "--tests",
        "--exclude",
        "j2k-alloc-probe",
        "--exclude",
        "j2k-jpeg",
    ];
    test_args.extend_from_slice(extra_args);
    run_cargo_with_env(&test_args, skip_env)?;

    // JPEG's scalar-only feature changes runtime dispatch. Keep it out of
    // the all-feature workspace graph so normal callers and SIMD parity tests
    // exercise the accelerated backend. Verify fallback bytes separately.
    run_cargo(&[
        "test",
        "-p",
        "j2k-jpeg",
        "--features",
        "bench-internals,bench-libjpeg-turbo",
        "--lib",
        "--tests",
    ])?;
    run_cargo(&[
        "test",
        "-p",
        "j2k-jpeg",
        "--features",
        "scalar-only",
        "--test",
        "decode_into",
        "--test",
        "encode_baseline",
        "--test",
        "dct_reemit_parity",
    ])?;
    run_cargo(&[
        "test",
        "-p",
        "j2k-jpeg",
        "--features",
        "scalar-only",
        "--lib",
        "backend::tests::detected_backend_respects_scalar_only_and_runtime_capabilities",
        "--",
        "--exact",
    ])?;
    test_serial_codec()?;
    test_facade_cuda_stub()?;

    let mut doc_args = vec!["test", "--workspace", "--all-features", "--doc"];
    doc_args.extend_from_slice(extra_args);
    run_cargo(&doc_args)
}

fn test_alloc_probe() -> Result<(), String> {
    run_cargo(&["test", "-p", "j2k-alloc-probe"])
}

fn test_serial_codec() -> Result<(), String> {
    let dependencies = command_output_os(
        crate::process::cargo(),
        &[
            "tree",
            "-p",
            "j2k",
            "--no-default-features",
            "--edges",
            "normal,build",
            "--prefix",
            "none",
        ],
    )?;
    if dependencies.lines().any(|line| line.starts_with("rayon ")) {
        return Err("j2k without default features pulls in Rayon".into());
    }
    run_cargo(&[
        "check",
        "-p",
        "j2k",
        "--no-default-features",
        "--all-targets",
    ])?;
    run_cargo(&[
        "test",
        "-p",
        "j2k",
        "--no-default-features",
        "--lib",
        "--test",
        "serial_decode_no_pool",
    ])?;
    // WHY: A second dependency can enable native parallelism independently of j2k.
    run_cargo(&[
        "test",
        "-p",
        "j2k",
        "--no-default-features",
        "--features",
        "simd,j2k-native/parallel",
        "--test",
        "serial_decode_threads",
        "--test",
        "serial_encode_threads",
    ])
}

fn test_facade_cuda_stub() -> Result<(), String> {
    run_cargo(&[
        "test",
        "-p",
        "j2k",
        "--test",
        "encode_lossless",
        "accelerator_facade_auto_falls_back_when_no_stage_dispatches",
    ])
}

fn test_j2k_metal_without_benches(skip_env: &[(&str, &str)]) -> Result<(), String> {
    let mut envs = vec![("RUST_TEST_THREADS", "1")];
    envs.extend_from_slice(skip_env);
    run_cargo_with_env(
        &[
            "test",
            "-p",
            "j2k-metal",
            "--all-features",
            "--lib",
            "--bins",
            "--tests",
        ],
        &envs,
    )?;
    run_cargo(&["test", "-p", "j2k-metal", "--all-features", "--doc"])
}

pub(super) fn doc() -> Result<(), String> {
    run_cargo_with_env(
        &["doc", "--workspace", "--all-features", "--no-deps"],
        &[("RUSTDOCFLAGS", "-D warnings")],
    )?;

    for package in published_library_packages()? {
        run_cargo_with_env(
            &["doc", "-p", package.as_str(), "--lib", "--no-deps"],
            &[("RUSTDOCFLAGS", "-D warnings -D missing_docs")],
        )?;
    }

    run_cargo_with_env(
        &["doc", "-p", "j2k-cli", "--no-deps"],
        &[("RUSTDOCFLAGS", "-D warnings -D missing_docs")],
    )
}

pub(super) fn fuzz_build() -> Result<(), String> {
    run_cargo(&["check", "--manifest-path", "crates/j2k/fuzz/Cargo.toml"])?;
    run_cargo(&[
        "check",
        "--manifest-path",
        "crates/j2k-native/fuzz/Cargo.toml",
    ])?;
    run_cargo(&[
        "check",
        "--manifest-path",
        "crates/j2k-jpeg/fuzz/Cargo.toml",
    ])?;
    run_cargo(&[
        "check",
        "--manifest-path",
        "crates/j2k-jpegls/fuzz/Cargo.toml",
    ])?;
    run_cargo(&[
        "check",
        "--manifest-path",
        "crates/j2k-tilecodec/fuzz/Cargo.toml",
    ])?;
    run_cargo(&[
        "check",
        "--manifest-path",
        "crates/j2k-transcode/fuzz/Cargo.toml",
    ])?;
    run_cargo(&[
        "check",
        "--manifest-path",
        "crates/j2k-t803/fuzz/Cargo.toml",
    ])?;
    run_cargo(&["check", "--manifest-path", "crates/j2k-c/fuzz/Cargo.toml"])
}

const FUZZ_TARGETS: &[(&str, &str)] = &[
    ("crates/j2k", "decode_fuzz"),
    ("crates/j2k", "jp2_box_fuzz"),
    ("crates/j2k", "jp2_metadata_fuzz"),
    ("crates/j2k", "srgb8_fuzz"),
    ("crates/j2k", "parse_fuzz"),
    ("crates/j2k", "region_scaled_fuzz"),
    ("crates/j2k", "partial_decode_fuzz"),
    ("crates/j2k-native", "native_decode_fuzz"),
    ("crates/j2k-native", "lossless_roundtrip_fuzz"),
    ("crates/j2k-jpeg", "decode_fuzz"),
    ("crates/j2k-jpeg", "parse_fuzz"),
    ("crates/j2k-jpeg", "region_scaled_fuzz"),
    ("crates/j2k-jpeg", "row_stream_fuzz"),
    ("crates/j2k-jpegls", "parse_fuzz"),
    ("crates/j2k-jpegls", "decode_fuzz"),
    ("crates/j2k-jpegls", "roundtrip_fuzz"),
    ("crates/j2k-tilecodec", "decompress_fuzz"),
    ("crates/j2k-tilecodec", "rle_fuzz"),
    ("crates/j2k-transcode", "jpeg_to_htj2k_fuzz"),
    ("crates/j2k-t803", "pgx_fuzz"),
    ("crates/j2k-t803", "archive_fuzz"),
    ("crates/j2k-c", "c_full_route_differential_fuzz"),
    ("crates/j2k-c", "c_decoder_lifecycle_fuzz"),
];

pub(super) fn fuzz_run() -> Result<(), String> {
    let runs = env::var("J2K_FUZZ_RUNS").unwrap_or_else(|_| "1000".to_string());
    let max_total_time = env::var("J2K_FUZZ_MAX_TOTAL_TIME_SECONDS").ok();
    let fuzz_target = fuzz_target_triple()?;

    for (crate_dir, target) in FUZZ_TARGETS {
        let artifact_dir = format!("{crate_dir}/fuzz/artifacts/{target}");
        fs::create_dir_all(&artifact_dir)
            .map_err(|err| format!("failed to create artifact directory {artifact_dir}: {err}"))?;

        let mut args = vec![
            "fuzz".to_string(),
            "run".to_string(),
            "--target".to_string(),
            fuzz_target.clone(),
            (*target).to_string(),
            "--".to_string(),
            format!("-runs={runs}"),
        ];
        if let Some(seconds) = &max_total_time {
            args.push(format!("-max_total_time={seconds}"));
        }
        args.push("-print_final_stats=1".to_string());
        args.push(format!("-artifact_prefix=fuzz/artifacts/{target}/"));
        run_nightly_cargo_in_dir_owned(crate_dir, &args)?;
    }
    Ok(())
}

fn fuzz_target_triple() -> Result<String, String> {
    if let Ok(target) = env::var("J2K_FUZZ_TARGET") {
        if !target.trim().is_empty() {
            return Ok(target);
        }
    }

    let version = command_output_os(
        OsString::from("rustup"),
        &["run", "nightly", "rustc", "-vV"],
    )
    .map_err(|err| format!("failed to detect nightly host target for fuzz-run: {err}"))?;
    version
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .map(str::to_string)
        .ok_or_else(|| "failed to parse nightly host target from `rustc -vV`".to_string())
}

pub(super) fn miri() -> Result<(), String> {
    run_nightly_cargo(&["miri", "test", "-p", "j2k-core"])?;
    run_nightly_cargo(&["miri", "test", "-p", "j2k-tilecodec"])?;
    run_nightly_cargo(&[
        "miri",
        "test",
        "-p",
        "j2k-native",
        "--no-default-features",
        "inspect::",
    ])
}

pub(super) fn machete() -> Result<(), String> {
    run_program(OsString::from("cargo-machete"), &["--with-metadata"], &[])
}

pub(super) fn no_std() -> Result<(), String> {
    run_program(
        OsString::from("rustup"),
        &["target", "add", NO_STD_TARGET],
        &[],
    )?;
    run_cargo(&["check", "-p", "j2k-core", "--target", NO_STD_TARGET])?;
    run_cargo(&["check", "-p", "j2k-codec-math", "--target", NO_STD_TARGET])?;
    run_cargo(&[
        "check",
        "-p",
        "j2k-profile",
        "--no-default-features",
        "--target",
        NO_STD_TARGET,
    ])?;
    run_cargo(&[
        "check",
        "-p",
        "j2k-native",
        "--no-default-features",
        "--target",
        NO_STD_TARGET,
    ])?;
    run_program(
        OsString::from("rustup"),
        &["target", "add", NO_STD_CORE_PORTABLE_TARGET],
        &[],
    )?;
    run_cargo(&[
        "check",
        "-p",
        "j2k-core",
        "--target",
        NO_STD_CORE_PORTABLE_TARGET,
    ])?;
    run_cargo(&[
        "check",
        "-p",
        "j2k-codec-math",
        "--target",
        NO_STD_CORE_PORTABLE_TARGET,
    ])?;
    // Single-threaded wasm32 builds, such as browser decoders, keep std and
    // SIMD but drop rayon.
    run_cargo(&[
        "check",
        "-p",
        "j2k-native",
        "--no-default-features",
        "--features",
        "std,simd",
        "--target",
        NO_STD_CORE_PORTABLE_TARGET,
    ])
}

const JPEG_SIMD_UNSAFE_BLOCK_CAP: usize = 24;
const JPEG_SIMD_UNSAFE_BOUNDARIES: &[&str] = &[
    "crates/j2k-jpeg/src/simd/neon_memory.rs",
    "crates/j2k-jpeg/src/simd/x86.rs",
    "crates/j2k-jpeg/src/simd/x86_memory.rs",
];

pub(super) fn verify_jpeg_simd_unsafe_boundary() -> Result<(), String> {
    let mut paths = BTreeSet::new();
    for root in [
        "crates/j2k-jpeg/src/backend",
        "crates/j2k-jpeg/src/idct",
        "crates/j2k-jpeg/src/simd",
    ] {
        paths.extend(rust_sources(Path::new(root))?);
    }

    let mut unsafe_blocks = 0usize;
    for path in paths {
        let relative = path.to_string_lossy().replace('\\', "/");
        let source = fs::read_to_string(&path)
            .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
        let stats = audit_jpeg_simd_source(&relative, &source)?;
        unsafe_blocks += stats.unsafe_blocks;
    }

    if unsafe_blocks > JPEG_SIMD_UNSAFE_BLOCK_CAP {
        return Err(format!(
            "j2k-jpeg SIMD contains {unsafe_blocks} unsafe blocks; cap is {JPEG_SIMD_UNSAFE_BLOCK_CAP}"
        ));
    }

    Ok(())
}

#[derive(Debug, Default, PartialEq, Eq)]
struct JpegSimdUnsafeStats {
    unsafe_blocks: usize,
}

fn audit_jpeg_simd_source(relative: &str, source: &str) -> Result<JpegSimdUnsafeStats, String> {
    let file = syn::parse_file(source)
        .map_err(|err| format!("failed to parse {relative} for the SIMD unsafe ratchet: {err}"))?;
    let mut visitor = JpegSimdUnsafeVisitor::default();
    visitor.visit_file(&file);

    if !visitor.unsafe_functions.is_empty() {
        return Err(format!(
            "{relative} contains SIMD unsafe fn declarations at lines {:?}; use safe token-backed entry points",
            visitor.unsafe_functions
        ));
    }

    if !visitor.unsafe_blocks.is_empty() && !JPEG_SIMD_UNSAFE_BOUNDARIES.contains(&relative) {
        return Err(format!(
            "{relative} contains SIMD unsafe at lines {:?} outside private boundary modules",
            visitor.unsafe_blocks
        ));
    }

    for line in &visitor.unsafe_blocks {
        verify_simd_safety_proof(relative, source, *line)?;
    }

    Ok(JpegSimdUnsafeStats {
        unsafe_blocks: visitor.unsafe_blocks.len(),
    })
}

fn verify_simd_safety_proof(
    relative: &str,
    source: &str,
    unsafe_line: usize,
) -> Result<(), String> {
    let lines = source.lines().collect::<Vec<_>>();
    let start = unsafe_line.saturating_sub(20);
    let end = unsafe_line.min(lines.len());
    let proof = lines[start..end].join("\n").to_ascii_lowercase();
    let required = [
        "safety:",
        "feature availability",
        "bounds",
        "alignment",
        "aliasing",
        "initialization",
    ];
    let missing = required
        .into_iter()
        .filter(|term| !proof.contains(term))
        .collect::<Vec<_>>();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{relative}:{unsafe_line} SIMD unsafe block is missing proof terms: {missing:?}"
        ))
    }
}

#[derive(Default)]
struct JpegSimdUnsafeVisitor {
    unsafe_blocks: Vec<usize>,
    unsafe_functions: Vec<usize>,
}

impl<'ast> Visit<'ast> for JpegSimdUnsafeVisitor {
    fn visit_expr_unsafe(&mut self, expression: &'ast syn::ExprUnsafe) {
        self.unsafe_blocks
            .push(expression.unsafe_token.span.start().line);
        visit::visit_expr_unsafe(self, expression);
    }

    fn visit_item_macro(&mut self, item_macro: &'ast syn::ItemMacro) {
        scan_simd_macro_tokens(
            &item_macro.mac.tokens,
            &mut self.unsafe_blocks,
            &mut self.unsafe_functions,
        );
    }

    fn visit_signature(&mut self, signature: &'ast syn::Signature) {
        if let Some(unsafety) = signature.unsafety {
            self.unsafe_functions.push(unsafety.span.start().line);
        }
        visit::visit_signature(self, signature);
    }
}

fn scan_simd_macro_tokens(
    tokens: &TokenStream,
    unsafe_blocks: &mut Vec<usize>,
    unsafe_functions: &mut Vec<usize>,
) {
    let trees = tokens.clone().into_iter().collect::<Vec<_>>();
    for (index, tree) in trees.iter().enumerate() {
        match tree {
            TokenTree::Group(group) => {
                scan_simd_macro_tokens(&group.stream(), unsafe_blocks, unsafe_functions);
            }
            TokenTree::Ident(ident) if ident == "unsafe" => {
                let is_function = trees
                    .get(index + 1)
                    .is_some_and(|next| matches!(next, TokenTree::Ident(next) if next == "fn"));
                if is_function {
                    unsafe_functions.push(ident.span().start().line);
                } else {
                    unsafe_blocks.push(ident.span().start().line);
                }
            }
            TokenTree::Ident(_) | TokenTree::Literal(_) | TokenTree::Punct(_) => {}
        }
    }
}

fn test_downstream_examples() -> Result<(), String> {
    run_cargo(&["test", "-p", "j2k", "--examples"])?;
    run_cargo(&["test", "-p", "j2k-transcode", "--examples"])
}

#[cfg(test)]
mod jpeg_simd_boundary_tests {
    use super::audit_jpeg_simd_source;

    #[test]
    fn jpeg_simd_boundary_rejects_unsafe_functions() {
        let error = audit_jpeg_simd_source(
            "crates/j2k-jpeg/src/simd/x86_memory.rs",
            "pub(crate) unsafe fn load() {}",
        )
        .expect_err("SIMD unsafe functions must be rejected");
        assert!(error.contains("unsafe fn"));
    }

    #[test]
    fn jpeg_simd_boundary_rejects_unsafe_outside_boundary_modules() {
        let error = audit_jpeg_simd_source(
            "crates/j2k-jpeg/src/backend/x86.rs",
            "fn kernel() { unsafe { core::hint::unreachable_unchecked() } }",
        )
        .expect_err("ordinary SIMD modules must not contain unsafe blocks");
        assert!(error.contains("outside private boundary modules"));
    }

    #[test]
    fn jpeg_simd_boundary_requires_the_complete_safety_proof() {
        let error = audit_jpeg_simd_source(
            "crates/j2k-jpeg/src/simd/x86_memory.rs",
            "fn load() { /* SAFETY: bounds only */ unsafe { core::hint::unreachable_unchecked() } }",
        )
        .expect_err("incomplete SIMD safety proofs must be rejected");
        assert!(error.contains("feature availability"));
        assert!(error.contains("alignment"));
        assert!(error.contains("aliasing"));
        assert!(error.contains("initialization"));
    }
}

#[cfg(all(test, unix))]
mod command_tests;
