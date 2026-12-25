# Benchmarks

See [Codec tuning measurements](benchmark-notes.md) for threshold decisions,
[Performance](../book/performance.md) for published results and hardware,
[Environment variables](environment-variables.md#benchmark-harnesses) for
configuration and [T.803](testing.md#t803-conformance) for conformance.

## What there is

Build Criterion targets in each crate's `benches/` with
`cargo xtask bench-build --lane host|cuda|metal|all`. Time them with
`--profile release-bench`.

| Task | Harness in `j2k-compare` |
| --- | --- |
| Published in-process batch decode vs OpenJPEG, Grok, OpenHTJ2K and OpenJPH | `jp2k_batch_compare` |
| Region batches | `jp2k_roi_batch_compare` |
| Fixtures and mixed batches vs OpenJPEG and Grok, optionally OpenJPH and Kakadu CLI | `jp2k_fixture_compare` |
| Encode vs OpenJPEG and Grok CLI, HTJ2K interoperability with `--openjph-matrix` | `jp2k_encode_compare` |
| DICOM-style series | `jp2k_dicom_bench` |

Use the [adoption bundle](#the-adoption-bundle) for published comparisons
and the [performance guard](#performance-guard) for regressions.

## Corpora

Use generated fixtures during development. Publish only results from
external conformance data, project fixtures, reproducibly encoded natural
images or domain tiles.

| Corpus | Use | Source |
| --- | --- | --- |
| ISO/IEC 15444-4 (T.803) | Reference outputs for the conformance classes. Copyrighted: fetch with `cargo xtask t803 fetch`, never commit or upload. | Pinned in `corpus/j2k-conformance/t803-v3.toml` |
| OpenJPEG test data | Real JP2/J2K edge cases | <https://github.com/uclouvain/openjpeg-data>, pinned at `39524bd3a601d90ed8e0177559400d23945f96a9` |
| OpenJPH | HTJ2K and JPH variants | <https://github.com/aous72/OpenJPH> |
| jpylyzer test files | JP2 parser robustness, valid and invalid files. Not for throughput. | <https://github.com/openpreserve/jpylyzer-test-files> |
| Kodak | Small RGB natural images | Kodak PhotoCD mirrors |
| ImageCompression.info, Tecnick/TESTIMAGES, CLIC | Larger natural images | <https://imagecompression.info/test_images/>, TESTIMAGES, <https://www.compression.cc/>, or the `clic2025` set of <https://github.com/imazen/codec-corpus> |
| WSI, DICOM, medical tiles | Domain-specific throughput | Your own, partner, or public TCIA/IDC exports |

Keep downloads under `target/` or another ignored directory unless the
license lets us commit them. Never commit protected health information or
restricted data.

For natural images, `adoption-materialize` encodes J2K and HTJ2K inputs
before timing and records the settings.

```bash
cargo run -p xtask --features adoption -- adoption-materialize \
  --encode-fixtures target/j2k-public-corpora/kodak \
  --source-command "downloaded-from-r0k-us-kodak" \
  --license-status redistributable \
  --corpus-name kodak --corpus-category natural-image \
  --out-dir target/j2k-public-corpora/materialized-kodak
```

It accepts 8-bit gray or RGB images of at least 128x128, stages PGM/PPM,
encodes classic/HTJ2K lossless codestreams and JP2/JPH, checks CPU round trips,
and writes `fixtures.tsv` and `encode-fixtures.tsv`. `adoption-curate` keeps
native compressed files fully decoded by J2K, OpenJPEG, and optional Grok,
listing others in `skipped.tsv`. `adoption-manifest` covers prepared trees.

## Harness rules

`jp2k_batch_compare` and the other harnesses enforce comparable work:

- **Same input.** Every decoder gets the same in-memory bytes, loaded before
  timing.
- **Check pixels before timing.** Each decoder's output is compared with
  J2K's: exact for lossless, within `J2K_BATCH_COMPARE_MAX_ABS_DIFF` otherwise
  (one sample value by default). A decoder that fails stops the run, or with
  `J2K_BATCH_COMPARE_KEEP_GOING` is recorded as failed and left out of the
  timing.
- **Same output work.** Each decoder writes once to equally allocated buffers:
  one zeroed buffer per image, allocated on the caller inside the timed region
  before the batch starts and freed afterward.
  `J2K_BATCH_COMPARE_OUTPUTS=reused` allocates once before warm-up. C/C++ shims
  share `j2k_shim_common.h` row packers.
- **Thread budget.** Match `J2K_BATCH_COMPARE_THREADS` to
  `RAYON_NUM_THREADS` or the run exits. A single image uses all threads.
  Batches decode one image per worker serially. Set the count explicitly
  to prevent extra parallelism on J2K's last images.
- **Same scheduling.** Retained workers dynamically claim images for every
  decoder. `J2K_BATCH_COMPARE_SCHEDULE=static` instead assigns contiguous
  chunks to per-batch threads.
- **Rotate order.** No decoder always gets the warm cache.
  `jp2k_fixture_compare` creates separate owned inputs before timing and makes
  J2K serial per image to match OpenJPEG and Grok.

Rows include whole-process user/system CPU milliseconds and minor/major page
faults per image from `getrusage`. CPU time includes idle Rayon spinning.
Parallel efficiency is `(tiles/s at w workers) / (w * tiles/s at one worker)`.

Rotate set order across three fresh processes per published result. Report
the median of process medians. For ratios, divide within each process first.

## Running the comparators

Build the pinned reference libraries, then run the batch harness with the same
budget for every decoder:

```bash
scripts/prepare-openjph-reference.sh
scripts/prepare-openhtj2k-reference.sh
export J2K_OPENJPH_SOURCE_DIR="$PWD/target/reference/openjph-0.33.0"
export J2K_OPENJPH_LIB_DIR="$J2K_OPENJPH_SOURCE_DIR/build-reference/src/core"
export J2K_OPENHTJ2K_SOURCE_DIR="$PWD/target/t803/openhtj2k-v0.23.4"
export J2K_OPENHTJ2K_LIB_DIR="$J2K_OPENHTJ2K_SOURCE_DIR/build-reference"
# Grok: set J2K_GROK_SOURCE and J2K_GROK_ROOT to a Release build.
cargo build --profile release-bench -p j2k-compare --bin jp2k_batch_compare

J2K_BATCH_COMPARE_THREADS=8 RAYON_NUM_THREADS=8 J2K_BATCH_COMPARE_REPEATS=11 \
J2K_BATCH_COMPARE_MAX_ABS_DIFF=0 J2K_BATCH_COMPARE_KEEP_GOING=1 \
  target/release-bench/jp2k_batch_compare <set-dir> <image-count>
```

For region and zoom work, pass one image and set
`J2K_BATCH_COMPARE_VIEWPORT=<reduce>:<count>:<size>:<seed>`.

The in-repo OpenJPEG comparator links `openjpeg-sys`'s vendored OpenJPEG,
built without `NDEBUG`. For a fair OpenJPEG number, link an upstream release
build instead and say so in the report.

`jp2k_fixture_compare` walks directories for `.j2k`, `.j2c`, `.jp2`, `.jph`,
and `.jhc` files and fails if a configured directory has none:

```bash
J2K_REQUIRE_OPENJPEG=1 J2K_REQUIRE_GROK=1 \
J2K_FIXTURE_COMPARE_INCLUDE_GENERATED=0 \
J2K_FIXTURE_COMPARE_MANIFEST=corpus/vendor/fixtures.tsv \
J2K_FIXTURE_COMPARE_INPUT_DIRS="corpus/vendor/openjpeg-data:corpus/vendor/openjph:corpus/vendor/kodak-htj2k" \
cargo run -p j2k-compare --release --bin jp2k_fixture_compare
```

Publish only `J2K_FIXTURE_COMPARE_MODE=portable-native` (the default),
which runs operations native to J2K, OpenJPEG and Grok. `portable-emulated`
labels equivalent operations by `decode_method`. `capability` reports skips.
Report file-writing CLI rows (`J2K_INCLUDE_OPENJPH`, `J2K_INCLUDE_KAKADU`)
separately from in-process rows.

For encoder comparisons, use `jp2k_encode_compare`. It stages identical PNM
inputs before timing and checks decoded output. OpenJPEG and Grok use one
thread and lossless `-n 3 -b 64,64 -p LRCP`. Use `--openjph-matrix` for
Gray8, RGB8 and Gray16 interoperability only. It mixes in-process and
external timings.

## The adoption bundle

`adoption-benchmark` runs the CPU comparators and, when asked, the CUDA and
Metal benches on the same pinned manifests. `adoption-report` turns the
result into a report.

```bash
cargo run -p xtask --features adoption -- adoption-benchmark \
  --fixtures corpus/vendor/materialized/decode-fixtures \
  --manifest corpus/vendor/materialized/fixtures.tsv \
  --encode-fixtures corpus/vendor/materialized/staged-pnm \
  --encode-manifest corpus/vendor/materialized/encode-fixtures.tsv \
  --cuda-decode-batch-sizes 1,16,256,1024 \
  --out-dir target/j2k-adoption-benchmark/full
cargo run -p xtask --features adoption -- adoption-report \
  --run-dir target/j2k-adoption-benchmark/full
```

Run adoption commands through `cargo run -p xtask --features adoption --`, not
`cargo xtask`.

- Add `--require-cuda` or `--require-metal` on GPU hosts. The report then
  checks that those benches ran on the same manifests with generated inputs
  turned off.
- `--openjph` and `--kakadu` add command-line rows.
  `--require-openjph` and `--require-kakadu` fail if the tool is missing.
- `--quick --include-generated` is for local smoke checks. Its output can't be
  published.

`publication_eligible=true` requires no `publication_blockers`: debug or dirty
builds, filters, skips, too few repeats or distinct external inputs, generated
fixtures, missing hashes/categories, or `unknown`/`restricted` licenses.
`adoption-report --allow-nonpublishable` renders such runs as diagnostic-only.

Check the [TSV columns](environment-variables.md#comparator-harnesses)
for decode and encode manifests. Both need `path` and `corpus_category`.
Replace absolute paths with corpus labels or repository-relative paths
before sharing.

For a self-hosted GPU run, dispatch `GPU benchmarks` with `suite=adoption`.
All four [adoption variables](environment-variables.md#adoption-and-routing-runs)
are required.

## Other benchmarks

- **Repeated region decoding.** The `packet_directory` group of the
  `j2k-native` `direct_cpu` bench checks planes and times fresh/reused contexts
  and eight concurrent requests. Leave `J2K_PROFILE_STAGES` unset.

  ```bash
  J2K_PACKET_DIRECTORY_SOURCE=/path/to/large.jp2 \
  J2K_PACKET_DIRECTORY_REGION_SIDE=1024 J2K_PACKET_DIRECTORY_THREADS=12 \
  cargo bench -p j2k-native --bench direct_cpu -- packet_directory
  ```

- **Batches next to the global Rayon pool.** The `j2k` `batch_pool` bench
  times `decode_tiles_into` beside global-pool work before, after, or during
  each batch. `read` consumes every output. The 200 µs register-only `spin`
  isolates thread contention. Inputs can be Gray8, Gray16 or RGB8.
  See [batch settings](environment-variables.md#other-benches).

  ```bash
  RAYON_NUM_THREADS=16 J2K_BENCH_POOL_INPUTS=/path/to/codestreams \
  cargo bench -p j2k --bench batch_pool
  ```

- **HT block encode.** `cargo bench -p j2k-native --bench tier1_bitplane --
  'htj2k_cleanup_encode/encode_64x64_'` times 64x64 HT cleanup and refinement
  encoding. Record the printed seeds when citing this microbenchmark.
- **JPEG to HTJ2K on Metal.** The `jpeg_to_htj2k_external_distinct_batch`
  group compares CPU, batched CPU, and Metal on checked JPEG tiles. Leave
  `J2K_TRANSCODE_METAL_PROFILE_STAGES` unset.

  ```bash
  J2K_REQUIRE_METAL_BENCH=1 J2K_REQUIRE_TRANSCODE_WSI_ROOT=1 \
  J2K_TRANSCODE_WSI_ROOT=/path/to/jpeg-tiles J2K_TRANSCODE_WSI_TILE_LIMIT=32 \
  cargo bench --profile release-bench -p j2k-transcode-metal \
    --features bench-internals --bench dct97 -- jpeg_to_htj2k_external_distinct_batch
  ```

- **Burn batches.** `cargo bench -p j2k-ml --bench batch_decode --features cpu`
  covers 8–16-bit Gray/RGB/RGBA batches of 1–64 and separates codec output
  from Burn tensors. `cargo xtask j2k-ml-bench-cuda` and `cargo xtask
  j2k-ml-bench-metal` include staged readback/upload rows.
  `J2K_ML_BATCH_INPUT_MODE` selects distinct or repeated inputs.
  `J2K_ML_BATCH_PROCESS_MODE=profile` prints telemetry.
- **MPSGraph.** `cargo bench -p j2k-mpsgraph --bench direct_handoff` compares
  staged readback/upload with direct Metal-resident handoff, checks against
  CPU, rotates order, and reports 95% intervals. `speed_claim_qualified`
  requires 30 samples, at least 10% improvement, and nonoverlapping intervals.
- **Large regions and subsampled tiles.** Ignored characterization tests time
  owned batches on your own inputs:

  ```bash
  J2K_LARGE_REGION_INPUT=<codestream> cargo test --release -p j2k \
    --test owned_batch local_large_region_cpu_batch_characterization -- --ignored --nocapture
  J2K_REQUIRE_METAL_RUNTIME=1 J2K_LARGE_REGION_INPUT=<codestream> cargo test --release \
    -p j2k-metal --lib local_large_region_batch_characterization -- --ignored --nocapture
  J2K_REQUIRE_METAL_RUNTIME=1 J2K_SAMPLED_CORPUS=<dir> J2K_SAMPLED_COUNT=32 \
    cargo test --release -p j2k-metal --lib local_sampled_color_batch_characterization \
    -- --ignored --nocapture
  ```

- **Metal JPEG** benchmarks are described in
  [Metal JPEG decoder](metal-jpeg-decoder.md#benchmarks).

### DICOM frames and Metal profiling

Run the CPU harness on a file or directory. It compares serial and parallel
native-depth decoding, then assigns one frame per worker for a series.
The Metal example checks CPU parity outside the timed loop. Repeated inputs
can share one decode. Use `J2K_METAL_BENCH_DISTINCT` with `metal-batch` for
distinct frames. See [DICOM and profiling options](environment-variables.md#dicom-decode-and-metal-step-profiling).

```bash
cargo run --release -p j2k-compare --bin jp2k_dicom_bench -- /path/to/frames
cargo run --release -p j2k-metal --example dicom_decode_bench -- /path/to/frames
```

For color batches, compare GPU times up to successive dispatch boundaries.
For a single grayscale image, compare one execution of each step with
repeated executions on the same prepared decoder.

```bash
J2K_REQUIRE_METAL_RUNTIME=1 cargo test --profile gpu-quick -p j2k-metal --lib -- \
    decode_stage_profile --include-ignored --nocapture --test-threads=1
J2K_REQUIRE_METAL_RUNTIME=1 cargo test --profile gpu-quick -p j2k-metal --lib -- \
    single_image_step_profile --include-ignored --nocapture --test-threads=1
```

## Auto routing tables

`BackendRequest::Auto` uses checked-in measurement tables, not local
calibration. GPU routing requires identical bytes on one pinned input, a
median at least 10% faster than CPU, hybrid, and other GPU routes, and
nonoverlapping 95% intervals.

The JSON workload manifest has a corpus label, HTTPS source URL, and cases
with `id`, relative `path`, `kind` (`decode`/`encode`), `pixel_format`
(`gray8`/`rgb8`), lowercase `sha256`, and for schema 2, `codec` and `container`.
Cover multiple sizes, colors, coding modes, full/region/scaled operations, and
batches. Absolute or escaping paths, symlinks, duplicates, and hash mismatches
are rejected.

### Routing corpora

Keep each manifest with its corpus. Verified reports retain only its hash.

- **Part 15** (schema 2): from the T.803 package that `cargo xtask t803 fetch`
  downloads, the decode cases `ds0_ht_04_b12.j2k` and `file1_b12.jph` and the
  encode case `reference_jph/jph_10_0.pgm`.
- **Part 1** (schema 1): from `uclouvain/openjpeg-data` at commit
  `39524bd3a601d90ed8e0177559400d23945f96a9`.
  - Decode: `input/conformance/a2_colr.j2c` and `p0_04.j2k` as shipped, and
    OpenJPEG 2.5.4 `opj_compress` encodings of
    `input/nonregression/Bretagne1.ppm` and `Bretagne2.ppm` and of their
    BT.601 luma as PGM. RGB: `Bretagne1` and `Bretagne2` lossless (default
    options) and `Bretagne2` lossy (`-I -r 10`). Gray: both images, lossless
    and lossy.
  - Encode: the `Bretagne1`, `Bretagne2`, and `Cevennes2` PPM files and their
    luma PGM files.

  This benchmark excludes the 25-tile `Bretagne2.j2k` because the CUDA
  surface path requires a single tile for color. `CudaBatchDecoder` supports
  multi-tile color images.
- **Metal** (schema 2): from the same `Bretagne1.ppm` and `Bretagne2.ppm`.
  - Images: RGB at 256 x 256 (centre crop of `Bretagne1`), 640 x 480,
    1024 x 1024 (centre crop of `Bretagne2`), and 2048 x 2048 (centre crop of
    `Bretagne2` with its bottom 104 rows mirrored), and the BT.601 luma of the
    640 x 480, 1024 x 1024, and 2048 x 2048 images.
  - Decode: each image as Part 1 lossless and lossy (`opj_compress`, lossy
    `-I -r 10`), as HTJ2K lossless and lossy codestreams (OpenJPH 0.27.0
    `ojph_compress -reversible true`, and `-reversible false -qstep 0.01`),
    and as an HTJ2K lossless JPH file (Grok 20.3.2 `grk_compress -M 64`).
  - Encode: each image once with Part 1 and once with HTJ2K block coding.

  Measure Metal on a base Apple M4 or comparable chip. Max/Ultra measurements
  can misroute smaller Macs because their GPU/CPU balance differs.

### Regenerating routing tables

Check all Metal cases before timing. The benchmark stops at the first
mismatch, but the parity test reports every mismatch.

```bash
J2K_AUTO_ROUTING_MANIFEST=/path/manifest.json J2K_AUTO_ROUTING_ROOT=/path/corpus \
  cargo test --profile gpu-quick -p j2k-metal --test auto_routing_parity -- \
  --include-ignored --nocapture
```

Dispatch `GPU benchmarks` with `suite=routing`. The runner needs the
`J2K_AUTO_ROUTING_MANIFEST` and `J2K_AUTO_ROUTING_ROOT` repository variables.
Without a registered runner, run the workflow's `Measure and verify` step by
hand on the benchmark host. Then verify the results and regenerate the
tables:

```bash
cargo xtask auto-routing verify \
  --evidence target/gpu-benchmark/auto-routing/evidence.json \
  --external-manifest "$J2K_AUTO_ROUTING_MANIFEST" \
  --criterion-root target/criterion \
  --out target/gpu-benchmark/auto-routing/verified.json
cargo xtask promotion-codegen
```

The verifier rejects missing cases, route/output mismatches, changed Criterion
estimates, and commit/platform mismatches. Accepted results feed
`promotion-codegen`. `cargo xtask promotion-codegen --check` detects stale
tables. Workloads without accepted results remain on CPU.

On Linux, glibc's dynamic `mmap`/trim thresholds can vary CPU results by
10–70% between processes as large buffers return to the kernel. Compare at
least three interleaved processes per commit by median of process medians.
To isolate allocator effects, repeat with
`GLIBC_TUNABLES=glibc.malloc.mmap_threshold=33554432:glibc.malloc.trim_threshold=1073741824`.

### Repeated and distinct inputs

The repeated-input benchmark uses 16 copies of one codestream.

| Backend | Work per batch |
| --- | --- |
| CPU | Decode 16 times. The CUDA comparison runs the single-image decoder serially, bypassing the CPU batch scheduler. |
| CUDA | Plan, upload, and decode all 16 copies. |
| Metal | A default-session `MetalTileBatch` prepares one plan per iteration. RGB decodes once and shares the surface 16 times. Grayscale runs the plan 16 times in one submission. |

Single-image Metal runs reuse the session's cached plan. After writing
routing results, `j2k-metal`'s `auto_routing` runs separate
`auto-routing-diag_*` groups that do not affect those results.

- `session-batch-decode`: the routing batch on a `MetalTileBatch` with the
  bench session, so the plan comes from its cache.
- `cold-full-decode`: single images whose plan isn't cached yet.
- `distinct-batch-decode` and `cold-distinct-batch-decode`: sixteen distinct
  codestreams on the bench session, with their plans cached and new. The
  inputs are the case and the next files with its extension in its
  directory that match its coding system, container, dimensions,
  components, bit depth and colour space and decode alone on the CPU and on
  Metal to the same pixels.

Unavailable diagnostics print a skip reason on stderr. Consult them before
using `Repeated` rows to characterize batch throughput.

## Performance guard

```bash
cargo xtask j2k-perf-guard --lane host
```

The guard runs current benchmark sources against a baseline worktree under
`target/j2k-perf/`. It fails when an enforced median regresses beyond the
confidence intervals by both 10% and 100 ns. Use `--threshold-percent`,
`--quick`, or `--record-current NAME` / `--compare-current NAME` as needed.

`DEFAULT_BASELINE_REF` in `xtask/src/perf_guard.rs` is
`29143c8e1f00bbbe9cf5ab37b3cea882f6d52139`. GPU `smoke` and `criterion` use it
for CUDA/Metal lanes. Change it only with benchmark layout, updating the
constant, workflow default and this text together. Run the guard manually
for hot-code changes.

## Reporting results

Keep raw harness output with the report. Include the following.

- Commands, environment, CPU or GPU, OS, architecture, threads and driver
- Git revision, dirty state including untracked files, profile and debug
  assertions
- Comparator versions and build settings
- Corpus source, license, natural-image encoding and manifest coverage
- Batch sizes, repeats, samples and medians
- Skips, reasons and `publication_blockers` (must be `none` for direct
  comparisons)

Replace superseded results in [Performance](../book/performance.md).
