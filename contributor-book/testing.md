# Testing

Use `cargo test -p <crate>` during development and
[`cargo xtask test`](getting-started.md#everyday-commands) for the CI suite.
Check samples, bytes and errors visible to callers. Preserve regression
tests and add one that fails before each fix. Never hide unsupported inputs
or backend failures behind a fallback.

## Where tests live

| Test or input | Location |
| --- | --- |
| Unit | `#[cfg(test)]` next to the code, including `src/tests.rs` and `src/tests/` |
| Integration | Each crate's `tests/` |
| Crate fixtures | Each crate's `fixtures/` |
| Shared JPEG and JPEG 2000 builders and fixtures | `crates/j2k-test-support/{src,fixtures}/` |
| Transcode oracles | `j2k-transcode-test-support` |
| Allocation counts | `j2k-alloc-probe`, run separately by `cargo xtask test` |
| libjpeg-turbo reference outputs | `corpus/conformance/`. Regenerate with `generate.sh` and `*_matrix.py`. CI checks hashes in `manifest.json`. |

Keep fixtures small. Record third-party sources and licenses in an adjacent
README and [NOTICES.md](../NOTICES.md). Repo-lint checks OpenHTJ2K fixtures.

Keep large inputs external. Set `J2K_WSI_ROOT`, `J2K_TRANSCODE_WSI_ROOT` or
`J2K_ISO_CONFORMANCE_DIR`. Missing inputs skip unless the corresponding
`J2K_REQUIRE_*` gate is set. `scripts/parity-corpus-fetch.sh` fetches and
verifies a corpus from your JSON manifest. Never commit protected health
information or restricted datasets.

## GPU tests

An unset gate prints a skip marker. With the gate enabled, missing hardware
fails the test. See `j2k_test_support::gpu_gate`.

| Variable | Gates |
| --- | --- |
| `J2K_REQUIRE_METAL_RUNTIME` | Metal runtime tests |
| `J2K_REQUIRE_CUDA_RUNTIME` | CUDA runtime tests |
| `J2K_REQUIRE_CUDA_OXIDE_BUILD` | Building every CUDA kernel; CUDA tests fail instead of skip when a kernel is missing |
| `J2K_REQUIRE_METAL`, `J2K_REQUIRE_CUDA` | Python GPU tests |

On hardware, run the same validation the GPU runners do:

```bash
cargo xtask release-metal --mode quick   # macOS, Apple Silicon
cargo xtask release-cuda --mode quick    # Linux x86-64, NVIDIA
```

These commands require every named test and reject skips. Use `--mode full`
for [release validation](ci.md#gpu-validation).

Metal API validation aborts on invalid commands, including empty grids
and undersized buffers. Xcode enables it for debug runs. Set
`MTL_DEBUG_LAYER=1` and `METAL_DEVICE_WRAPPER_TYPE=1` for a suite. For a
single test, call `j2k_test_support::run_under_metal_api_validation` after
its gate. The child process runs with validation enabled so an abort fails
that test.

## Framework adapter tests

`j2k-ml` and `j2k-mpsgraph` have portable tests that run anywhere and GPU
tests behind the usual gates:

```bash
cargo test -p j2k-ml --features cpu
cargo test -p j2k-mpsgraph
```

Their hardware tests run as part of `cargo xtask release-cuda` and
`cargo xtask release-metal`. The full Metal run also runs the ignored
`one_thousand_direct_submissions_reuse_one_session` test in
`crates/j2k-mpsgraph/tests/metal.rs`, which pushes 1,000 submissions through
one MPSGraph session.

On Linux AArch64 the `j2k-ml` tests and benches use Burn's NdArray backend
instead of Flex, because Flex pulls in `gemm-f16`, whose debug AArch64
assembly needs FP16 target features some runners lack
([gemm#31](https://github.com/sarah-quinones/gemm/issues/31)). Benchmark
results from different Burn backends aren't comparable.

## Python tests

The Python tests in `crates/j2k-python/tests/` run against an installed wheel
and need NumPy and PyTorch. Build and install the wheel as in
[Getting started](getting-started.md#python-bindings), then:

```bash
cargo test -p j2k --test wavelets
python -m unittest discover -s crates/j2k-python/tests -v
```

The first command covers the Rust side of the wavelet band API that the Python
`decode_wavelets` exposes. The CUDA and MPS tests skip when the wheel lacks
that backend or there is no device. Set `J2K_REQUIRE_CUDA=1` or
`J2K_REQUIRE_METAL=1` to make that a failure. The PyO3 sources only run inside
Python, so these tests, not the Rust coverage gate, cover them.

## JavaScript tests

The browser tests in `crates/j2k-js/tests/` compare decodes in Chromium,
Firefox and WebKit with the native decoder. The
[crate README](../crates/j2k-js/README.md#development) has the commands.

## Comparator parity

Parity tests compare J2K's output with OpenJPEG, Grok, and libjpeg-turbo.
Install the tools from
[Getting started](getting-started.md#comparator-libraries), then:

```bash
J2K_REQUIRE_OPENJPEG=1 J2K_REQUIRE_GROK=1 J2K_REQUIRE_LIBJPEG_TURBO=1 \
  cargo xtask j2k-bench-signoff
```

It fails unless each comparator runs at least its expected number of parity
tests, so a missing tool can't pass by skipping. Full validation runs it on
Ubuntu.

## Fuzzing

Fuzz targets are in separate `fuzz/` workspaces under `j2k`, `j2k-native`,
`j2k-jpeg`, `j2k-jpegls`, `j2k-tilecodec`, `j2k-transcode`, and `j2k-t803`. They need nightly
and [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz).

```bash
cargo xtask fuzz-build                    # check every fuzz workspace builds
cargo xtask fuzz-run                      # run each target in FUZZ_TARGETS
cd crates/j2k-native && cargo +nightly fuzz run native_decode_fuzz
```

`fuzz-run` runs every target listed in `FUZZ_TARGETS` in
`xtask/src/quality_commands.rs` for `J2K_FUZZ_RUNS` iterations (1000 by
default). CI runs 512 iterations or 60 seconds per target on every full
validation, and 20,000 iterations or 15 minutes in the weekly scheduled run.

Seed corpora are in `crates/j2k/fuzz/corpus/` and
`crates/j2k-native/fuzz/corpus/`. The `j2k-native` seeds are explained in
[its fuzz README](../crates/j2k-native/fuzz/README.md). Add a target to
`FUZZ_TARGETS` so CI runs it.

## GPU malformed input

Fuzzing covers only the CPU crates. The GPU decoders have ignored
`malformed_input` tests in `j2k-metal`, `j2k-jpeg-metal`, `j2k-cuda`, and
`j2k-jpeg-cuda`, which send deterministic mutations of valid seeds through
explicit Metal or CUDA single-image and batch decodes:

```bash
cargo test --profile gpu-quick -p j2k-metal --test malformed_input -- --ignored --nocapture --test-threads=1
cargo test --profile gpu-quick -p j2k-cuda --features cuda-runtime --test malformed_input -- --ignored --nocapture --test-threads=1
```

Use the same commands for the JPEG crates. Missing hardware fails the
test. Each request must produce device output or a typed error. The test
reports case IDs for panics, CPU output, corrupted batch neighbors,
mismatches on known-good images, memory overruns, slow calls and hangs.

A case ID such as `j2k/gen-ht-rgb8-53/ht-scup/41` reproduces both input and
request. On Metal, JPEG 2000 cases vary the region, scale and output
format, including RGBA8 for color. Full decodes also exercise
`decode_into_metal`. Misaligned or undersized destinations must fail.
Canaries detect writes outside the destination rows.

`banded::explicit_metal_banded_output_survives_malformed_inputs` uses two
tiled images with outputs above 512 MiB to force multiple buffers. Allow
about 4 GiB of host memory.

| Variable | Default | Effect |
| --- | --- | --- |
| `J2K_MALFORMED_CASE` | | Run only these comma-separated case ids |
| `J2K_MALFORMED_CASES` | 2,000 single-image, 800 batch | Cases per test |
| `J2K_MALFORMED_BANDED_CASES` | 32 | Cases of the Metal test of outputs over 512 MiB |
| `J2K_MALFORMED_DUMP_DIR` | | Write the bytes of each case with a finding here |
| `J2K_MALFORMED_TIMEOUT_SECS` | 30 | Longer calls are timeouts; the run abandons the call, starts a new session, and stops after three |
| `J2K_MALFORMED_SLOW_SECS` | 5 | Longer GPU calls that still return are findings |
| `J2K_MALFORMED_MEMORY_LIMIT_MB` | 2048 | Limit on CUDA session device memory and host resident memory growth |
| `J2K_MALFORMED_HEALTH_EVERY` | 16 | Check a known-good image every N cases, even without errors |
| `J2K_MALFORMED_TRACE` | | `1` prints the case ID before each call and host memory growth after GPU and CPU decoding |

The default memory limit allows for a decode's 512 MiB of working memory,
its output and pages retained by the allocator.

For a deeper check, set `J2K_MALFORMED_CASES=20000`. A case's index counts
through the whole schedule, so a run of `n` cases reaches only indices below
`n`. Every run also includes the cases listed in `J2K_REGRESSION_CASE_IDS` in
`j2k-test-support`; add the id of a new finding there once it is fixed.

Use an optimized profile; a debug build is about three times slower. Under
`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` or `compute-sanitizer`, raise
both time limits.

## T.803 conformance

`j2k-t803` runs the ISO/IEC 15444-4 / ITU-T T.803 conformance tests. The
results we publish, and what they cover, are in
[Conformance](../book/conformance.md).

The official corpus is copyrighted. `fetch` downloads it only from the URL and
archive hash pinned in `corpus/j2k-conformance/t803-v3.toml`, and keeps it
under `target/t803/`. Never commit or upload it; only the JSON and Markdown
reports are kept.

```bash
cargo xtask t803 fetch
cargo xtask t803 run --iut cpu --suite all --development
cargo xtask t803 run --iut metal --suite all --development
cargo xtask t803 run --iut cuda --suite all --development
```

`--suite` takes `part1`, `part15`, or `all`, and `--out-dir` sets where the
reports go. `--development` allows a dirty tree; the release verifier rejects
its reports, so release runs on a clean commit leave it off. The CPU encoder
matrix includes an HT+RGN case that needs the pinned OpenHTJ2K decoder, so run
`scripts/prepare-openhtj2k-reference.sh` first and export what it prints.

`fetch` rejects unapproved redirects, changed archive or file hashes, unsafe
archive entries, duplicate paths, unexpected case names, and oversized input.

Each backend is verified separately:

```bash
cargo xtask t803 verify --scope cpu --candidate-sha "$RC_SHA" \
  --report cpu-linux.json --report cpu-macos.json --report cpu-windows.json
cargo xtask t803 verify --scope metal --candidate-sha "$RC_SHA" --report metal.json
```

`--scope all` checks all five reports together. Verification requires every
selected decoder case with no skips, every report passing, matching source and
corpus hashes, and the right implementation, platform, and backend in each
report. A report that labels a CPU-assisted case as GPU-only is rejected.

The encoder matrix and the CPU, CUDA, and Metal implementation statements are
in `corpus/j2k-conformance/` (see its README). Encoder results are informative
under T.803, not part of decoder conformance.

T.803 doesn't test coding styles set in tile-part headers: none of its
codestreams has a tile-part COD or COC.
`crates/j2k-native/tests/tile_header_markers.rs` covers tile-part COD, COC,
QCD, and QCC overrides and their precedence. T.803 also doesn't test
robustness, security, or speed; fuzzing and benchmarks do.

## Coverage

```bash
cargo xtask coverage host --base origin/main
```

`coverage` measures the Rust lines your branch changed, using
[cargo-llvm-cov](https://github.com/taiki-e/cargo-llvm-cov) (CI pins the
version in `scripts/ensure-cargo-llvm-cov.sh`). The lane is `host`, `metal`,
or `cuda`. Without `--base`, the base is `J2K_COVERAGE_BASE`, then
`origin/$GITHUB_BASE_REF`, then `HEAD^`. It refuses to run with untracked Rust
files.

- The host lane requires 80% of changed production lines covered, and 80% of
  changed release-critical lines.
- The Metal and CUDA lanes require 80% for routing, validation, allocation,
  ownership, public API, parsing, security, and error-handling code. Kernel
  correctness is checked by comparing GPU output with the CPU on real
  hardware, not by line coverage.
  These lanes build the tests with `opt-level = 1` to fit the GPU jobs' time
  limits. Debug assertions and overflow checks stay on. The Metal lane's last
  pass, over the tests marked `#[ignore]`, decodes and encodes on one CPU
  thread.
- `#[cfg(test)]` code and test, example, bench, and fuzz targets are reported
  separately, not as uncovered production code.
- Only code that can't be instrumented on the host is excluded: CUDA device
  code, generated CUDA-Oxide host scaffolds, the shared SIMT prelude, CUDA and
  NVTX FFI declarations, and the generated codec-math DWT fragment. The PyO3
  sources in `crates/j2k-python/src/` are excluded too (see
  [Python tests](#python-tests)).

Each lane builds into a fresh target directory and uses only that build's
build-script output to decide which custom `cfg`s are active, so an earlier
run can't leak in. A package with a build script that produces no output, or
conflicting output, fails the lane. If a custom `cfg`'s value is unknown, both
branches count as changed lines.

## Miri and no_std

```bash
cargo xtask miri     # nightly with the miri component
cargo xtask no-std
```

`miri` runs the `j2k-core` and `j2k-tilecodec` tests and the `inspect::` tests
of `j2k-native` without default features. `no-std` checks the `no_std` crates
on bare-metal targets and the single-threaded wasm32 build of `j2k-native`.

## Format support matrix

[Format support](../book/format-support.md) is checked against the code:

```bash
cargo xtask public-support
cargo xtask public-support --final
```

It checks that the page has every required row and comparator, that it names
every row of `corpus/j2k-conformance/support-inventory.tsv`, and that every
test backing the matrix (listed in `xtask/src/public_support.rs`) still
exists. It doesn't run those tests. `--final` also requires the core rows to
be marked done; full validation runs it. Update the page and the inventory in
the same pull request as a codec support change.

Published benchmark numbers are checked separately, by `adoption-report` (see
[Benchmarks](benchmarks.md#the-adoption-bundle)).

## Repository lints

```bash
cargo xtask repo-lint
```

This runs the policy tests in `xtask/tests/repo_lint_support/`. They check that:

- the [crate dependency graph](architecture.md#crate-dependency-graph) matches
  `cargo metadata` and follows the dependency rules;
- workflows keep their required structure and pinned actions;
- each codec constant has one owner, and Metal gets it through
  `cargo xtask codec-math-codegen`;
- committed conformance fixtures are listed with hashes, and third-party
  fixtures carry their license notices;
- no text file embeds a local home directory, and every shell script a file
  mentions exists;
- `SECURITY.md` lists the latest release tag.

Run one policy with
`cargo test -p xtask --test repo_lint <name>`, for example
`cargo test -p xtask --test repo_lint architecture`.
