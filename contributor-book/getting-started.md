# Getting started

## Toolchain

`rust-toolchain.toml` pins the development toolchain. The workspace
`rust-version` sets the MSRV. CI checks the workspace at the MSRV and checks
`j2k-types` and `j2k-codec-math` with the older CUDA device compiler.

Fuzzing, Miri, and public API snapshots require nightly Rust.

## Building

```bash
cargo build
cargo test -p j2k
```

CPU crates need no system dependencies on Linux, macOS or Windows.

- Metal builds only on macOS. Run device tests on Apple Silicon with
  `J2K_REQUIRE_METAL_RUNTIME=1`.
- CUDA builds use prebuilt PTX on any host with matching kernel sources.
  Set `J2K_REQUIRE_CUDA_RUNTIME=1` to run device tests. After editing kernels,
  rebuild with `cargo xtask cuda-ptx --write` on Linux and commit the updated
  `ptx/` files. Each kernel pins its toolchain in `rust-toolchain.toml` and
  needs CUDA-Oxide's `cargo oxide` and libclang for bindgen.
- Missing CUDA build tools can leave placeholder PTX and a warning. Set
  `J2K_REQUIRE_CUDA_OXIDE_BUILD=1` to fail instead. See
  [CUDA builds](architecture.md#cuda) and
  [test gates](environment-variables.md#test-and-ci-gates).

## Everyday commands

Use `cargo test -p <crate>` while editing. Before opening a Rust PR, run
`cargo xtask ci`. The alias in `.cargo/config.toml` runs the `xtask` crate.
`cargo xtask help` lists all tasks.

| Command | What it does |
| --- | --- |
| `cargo xtask fmt` | `cargo fmt --all -- --check`. Run `cargo fmt --all` to fix. |
| `cargo xtask clippy` | Clippy on all targets with all features and warnings denied, plus the repo-lint test target. |
| `cargo xtask clippy-strict` | Pedantic and nursery Clippy on the packages that pass it. |
| `cargo xtask test` | Workspace tests with all features, the JPEG `scalar-only` build, doctests, examples, and the allocation probe. On macOS, `j2k-metal` runs single-threaded. |
| `cargo xtask doc` | Rustdoc with warnings denied, and `missing_docs` denied on published libraries. |
| `cargo xtask ci` | `fmt`, `codec-math-codegen`, `cuda-ptx --sources-only`, `clippy`, `panic-surface`, `test`, `doc`, and `unsafe-audit`. |

`cargo xtask test` logs skipped GPU tests and prints the count.

- `cargo xtask codec-math-codegen` checks that the generated Rust and Metal
  fragments match `j2k-codec-math`. Add `--write` to regenerate them.
- `cargo xtask cuda-ptx` checks the prebuilt CUDA PTX against the kernel
  sources (see [Architecture](architecture.md#cuda)).
- `cargo xtask panic-surface` keeps `unwrap`, `expect`, and panic macros in
  library code from growing.
- `cargo xtask unsafe-audit` checks the JPEG SIMD unsafe boundary (see
  [Architecture](architecture.md#cpu-jpeg-simd)).
- `cargo xtask metal-compile` (macOS) compiles every Metal target and runs the
  tests that need no GPU.

Testing, coverage, fuzzing, and the repository lints are in
[Testing](testing.md).

## Comparator libraries

Parity tests and benchmarks compare J2K with other codecs. They skip a
comparator that isn't installed unless you set its `J2K_REQUIRE_*` variable.

- **OpenJPEG, Grok, libjpeg-turbo.** On Ubuntu, CI installs:

  ```bash
  sudo apt-get install grokj2k-tools libgrokj2k1-dev libopenjp2-tools \
    libturbojpeg0-dev pkg-config
  ```

  On macOS the parity tests look for the tools in `/opt/homebrew/bin`. Point
  `J2K_OPENJPEG_BIN`, `J2K_GROK_BIN`, and the related variables elsewhere if
  needed. libjpeg-turbo comparisons need the `bench-libjpeg-turbo` feature of
  `j2k-jpeg` and `libturbojpeg` visible to `pkg-config`.
- **OpenJPH and OpenHTJ2K.** `scripts/prepare-openjph-reference.sh` and
  `scripts/prepare-openhtj2k-reference.sh` build pinned versions under
  `target/` and print the variables to export.
- **Kakadu** is optional and used only as a command-line comparison.

The in-process OpenJPEG comparator in `j2k-compare` builds `openjpeg-sys`'s
vendored OpenJPEG and needs no install. [Benchmarks](benchmarks.md) covers how
to run the comparisons.

## Python bindings

`crates/j2k-python` builds the `j2k` Python wheel with
[maturin](https://www.maturin.rs/). You need CPython 3.11 or later. From the
repository root:

```bash
uvx maturin build --manifest-path crates/j2k-python/Cargo.toml --release --out target/wheels
python -m pip install --no-deps --no-index --find-links target/wheels j2k
python -m pip install 'numpy>=2' 'torch>=2.12'
```

Add `--features metal` (Apple Silicon) or `--features cuda` (Linux with the
CUDA requirements above) to the maturin command for GPU output. Running the
Python tests is covered in [Testing](testing.md#python-tests).

## C and C++ package

Follow the [native package checks](../crates/j2k-c/README.md#development)
to build and test the C ABI and C++ wrapper from the repository root.
The [build instructions](../crates/j2k-c/README.md#build-from-source) list
prerequisites and archive options. Use a fresh output directory for each run.

## Repository layout

```text
book/                user guide (mdBook)
contributor-book/    this book
corpus/              small committed fixtures; metadata for external corpora
crates/              workspace crates; see Architecture
docs/                the GitHub Pages website (HTML only)
scripts/             CI planner, release scripts, comparator build scripts
xtask/               cargo xtask
  api/               public API snapshots
  release-evidence/  per-release API reviews and CUDA waivers
  routing-promotion-evidence.json
                     accepted GPU routing measurements
release-crates.json  published crates in publish order
CHANGELOG.md         unreleased changes
```

See [Testing](testing.md#where-tests-live) for tests, fuzz targets and fixtures.
