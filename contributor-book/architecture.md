# Architecture

The public API lives in `j2k`. Only `Auto` may fall back to the CPU.
Decoding defaults to strict. `DecodeSettings::lenient` allows specific JP2/JPH
metadata recoveries for one decode. It leaves the shared `J2kContext` and
all codestream, bounds, overflow, allocation and resource checks unchanged.
See [Format support](../book/format-support.md) for codestreams, containers
and Part 2 limits.

## Crates

| Crate | Kind | What it does |
| --- | --- | --- |
| `j2k` | codec | The public JPEG 2000 / HTJ2K API: inspect, decode, encode, recode, prepared plans, and CPU batch decode. |
| `j2k-core` | core | Shared traits, errors, geometry, pixel formats, backend requests, and device-surface traits. |
| `j2k-types` | core | Types shared by `j2k`, the engine, and the adapters: encode-stage jobs, decode and prepared plans, wavelet results, limits, encode geometry. |
| `j2k-codec-math` | support | `no_std` constants and math shared by the CPU, CUDA, and Metal code so they produce identical results. |
| `j2k-native` | engine | The CPU JPEG 2000 / HTJ2K engine behind `j2k` and the adapters. |
| `j2k-jpeg` | codec | CPU JPEG codec. |
| `j2k-jpegls` | codec | JPEG-LS codec, as DICOM uses it. |
| `j2k-tilecodec` | codec | Tile decompression (Deflate, Zstd, LZW, PackBits) and the DICOM RLE frame codec. |
| `j2k-transcode` | transcode | JPEG to HTJ2K in the coefficient domain. |
| `j2k-profile` | support | Profiling rows used by the codec and adapter crates. |
| `j2k-cuda-runtime` | CUDA runtime | Codec-neutral CUDA Driver API runtime: modules and launches, contexts, streams, events, memory pools, pinned staging, and checks on external allocations. |
| `j2k-cuda-build-support` | build support | Stages the CUDA-Oxide kernel projects and packages their PTX for the engine build scripts. |
| `j2k-cuda-j2k-engine` | CUDA engine | JPEG 2000 / HTJ2K kernels and launches: transforms, Tier-1, dequantization, final store, encode, packetization. |
| `j2k-cuda-jpeg-engine` | CUDA engine | JPEG kernels and launches: baseline decode and encode, lossless encode. |
| `j2k-cuda-transcode-engine` | CUDA engine | Transcode kernels: transforms and quantization. |
| `j2k-cuda`, `j2k-jpeg-cuda`, `j2k-transcode-cuda` | CUDA adapter | The CUDA APIs users call: batch sessions, routing, resident output, caller-owned destinations. |
| `j2k-metal-support` | support | Metal device, queue, shader library, pipelines, checked buffers, and route labels. |
| `j2k-metal`, `j2k-jpeg-metal`, `j2k-transcode-metal` | Metal adapter | The Metal APIs users call. JPEG 2000 kernels live in the private `j2k-metal::engine` module. The transcode adapter has its own kernels and doesn't depend on `j2k-metal`. |
| `j2k-mpsgraph-support` | support | Codec-independent MPSGraph submission and lifetime handling. |
| `j2k-mpsgraph` | framework | Experimental bridge from Metal-resident batches to MPSGraph. |
| `j2k-ml` | framework | Burn tensors from JPEG, JPEG 2000, and HTJ2K batches. |
| `j2k-python` | binding | The `j2k` Python wheel (PyO3): decode to DLPack tensors, sRGB and region planning, encode, wavelet bands, JPEG-LS and DICOM RLE frames, optional CUDA or MPS output. Not on crates.io. |
| `j2k-c` | binding | C ABI, C++17 wrapper, and native packages: decode, row streaming, sRGB regions, encode, JPEG-LS and DICOM RLE frames, and an optional Metal full-image route. Not on crates.io. |
| `j2k-js` | binding | The `@frames-sg/j2k` npm package: WebAssembly bindings and a Web Worker pool that decode sRGB regions in the browser. Not on crates.io. |
| `j2k-cli` | CLI | The `j2k` command: inspect, JPEG to HTJ2K transcode, and an `opj_decompress`-compatible decoder. |
| `j2k-test-support`, `j2k-transcode-test-support` | dev | Fixtures, benchmark inputs, and transcode oracles for tests, benches, and examples. |
| `j2k-alloc-probe` | dev | Counts allocations and requested bytes at codec boundaries. |
| `j2k-compare` | tooling | Comparison harnesses against other codecs. |
| `j2k-t803` | tooling | T.803 corpus, comparison, and report runner. Not on crates.io. |
| `xtask` | tooling | Repository automation (`cargo xtask`). |

## Dependency rules

Codec crates depend on core and support crates. Adapters depend on codecs,
core and support. Support and runtime crates never depend on adapters.
Transcode adapters cannot depend on `j2k-cuda` or `j2k-metal`. Published
crates cannot depend on test helpers or comparators at runtime.

- `j2k`, `j2k-native`, `j2k-jpeg`, `j2k-cuda` and `j2k-metal` handle parsing,
  grouping, decoding, scratch reuse and device work. CUDA uses J2K kernels.
- For wavelets, `j2k-types` defines selections and results, `j2k-native`
  extracts bands and `j2k` exposes the public method.
- `j2k-ml` allocates Burn tensors and orders work. Keep decoding, transforms,
  grouping and normalization out of it.
- `j2k-mpsgraph` manages graph lifetimes and checked destinations. It reuses
  Metal grouping, kernels and queues without reading pixels back.
- `j2k-python` handles interpreter conversion, DLPack ownership and PyTorch
  allocation on CUDA and Metal.
- [`j2k-c`](../crates/j2k-c/docs/architecture.md) owns pointers, handles, ABI
  versions and packaging. Leave algorithms and sample conversion in `j2k`.

`forbidden_architecture_edges_match_reviewed_migration_inventory` in
`xtask/tests/repo_lint_support/architecture_policy.rs` checks these rules
against `cargo metadata`.

### Third-party types in public APIs

Public dependency types constrain the versions an application can share.

- **Metal and MPSGraph** expose objc2 types. Keep `objc2`,
  `objc2-foundation`, `objc2-metal`, Metal Performance Shaders crates and
  `block2` on caret ranges within one minor line. Never pin them exactly.
  A new minor requires a **Breaking:** changelog entry.
  `metal_crates_use_the_objc2_stack_without_legacy_metal_or_block` checks
  the ranges.
- **ICC conversion** charges measured memory against the caller's limit.
  Keep the private `moxcms` dependency pinned exactly. For an update, rerun
  `crates/j2k/tests/icc_memory.rs` and update `icc_conversion_working_bytes`
  in `crates/j2k/src/decode/srgb8.rs`.

## Crate dependency graph

Normal dependencies between workspace crates. The repo-lint test
`architecture_dependency_graph_matches_cargo_metadata` compares this block with
`cargo metadata`, so update it in the same pull request as a `Cargo.toml`
change.

```text
j2k-codec-math -> j2k-types
j2k -> j2k-core, j2k-native, j2k-types
j2k-native -> j2k-codec-math, j2k-types, j2k-profile
j2k-test-support -> j2k-codec-math, j2k-core, j2k, j2k-jpeg, j2k-native, j2k-types
j2k-transcode-test-support -> j2k-codec-math, j2k-jpeg, j2k-native, j2k-test-support, j2k-transcode, j2k-types
j2k-cuda -> j2k-core, j2k-cuda-j2k-engine, j2k-cuda-runtime, j2k, j2k-native, j2k-profile
j2k-metal -> j2k-codec-math, j2k-core, j2k, j2k-native, j2k-metal-support, j2k-profile, j2k-types
j2k-jpeg -> j2k-codec-math, j2k-core, j2k-profile
j2k-jpeg-cuda -> j2k-core, j2k-cuda-jpeg-engine, j2k-cuda-runtime, j2k-jpeg, j2k-profile
j2k-jpeg-metal -> j2k-core, j2k-jpeg, j2k-metal-support, j2k-profile
j2k-tilecodec -> j2k-core
j2k-compare -> j2k-core, j2k, j2k-native, j2k-test-support
j2k-t803 -> j2k, j2k-codec-math, j2k-compare, j2k-core, j2k-cuda, j2k-cuda-runtime, j2k-metal, j2k-native
j2k-transcode -> j2k-codec-math, j2k-core, j2k, j2k-native, j2k-jpeg, j2k-profile, j2k-types
j2k-metal-support -> j2k-core
j2k-cuda-runtime -> j2k-core
j2k-cuda-j2k-engine -> j2k-codec-math, j2k-core, j2k-cuda-runtime, j2k-types
j2k-cuda-jpeg-engine -> j2k-codec-math, j2k-core, j2k-cuda-runtime
j2k-cuda-transcode-engine -> j2k-core, j2k-cuda-runtime
j2k-ml -> j2k, j2k-core, j2k-cuda, j2k-cuda-runtime, j2k-jpeg, j2k-metal, j2k-metal-support
j2k-python -> j2k, j2k-cuda, j2k-cuda-runtime, j2k-jpeg, j2k-jpegls, j2k-metal, j2k-metal-support, j2k-native, j2k-tilecodec
j2k-c -> j2k, j2k-jpegls, j2k-metal, j2k-tilecodec
j2k-js -> j2k
j2k-mpsgraph -> j2k, j2k-core, j2k-metal, j2k-metal-support, j2k-mpsgraph-support
j2k-transcode-metal -> j2k-codec-math, j2k-core, j2k-metal-support, j2k-transcode, j2k-types
j2k-transcode-cuda -> j2k-codec-math, j2k-core, j2k-cuda-j2k-engine, j2k-cuda-runtime, j2k-cuda-transcode-engine, j2k-native, j2k-transcode
j2k-cli -> j2k, j2k-jpeg, j2k-transcode
xtask -> j2k, j2k-codec-math, j2k-compare, j2k-native, j2k-profile, j2k-test-support
```

## CPU decode

The CPU path is the reference implementation. Every GPU route is tested
against it.

### Owned batches

The batch API returns homogeneous Gray, RGB, or RGBA groups of native `U8`,
`U16`, or `I16` samples in NCHW or NHWC order, and keeps each image's source
index. Straight and premultiplied alpha go in separate groups. Other component
layouts use the component-plane APIs. `j2k_jpeg::JpegBatchDecoder` decodes
complete 8-bit JPEGs into dense RGB8 groups the same way. Both use the
`BatchLayout` from `j2k-core`.

### Prepared plans

`j2k` prepares supported inputs into immutable plans:

- `PreparedHtj2kPlan`: per-tile HT cleanup and refinement geometry and byte
  ranges.
- `PreparedClassicPlan`: per-tile classic packet and code-block geometry and
  fragment ranges.

Plans refer to the original `Arc<[u8]>` by offset, avoiding another parse or
codestream copy. Other inputs retain metadata and use the general decoder.
For reversible grayscale and RGB, the prepared decoder reads the recorded
block ranges. A full single-tile image can write the last wavelet level into
the caller's interleaved or planar output. Regions reconstruct only the window
and wavelet halo. Tiled requests share output and reuse scratch. Batch
admission charges the selected route's live buffers.

### Scheduling

`CpuBatchDecoder` reuses worker scratch. Workers write disjoint slices of
each group's buffer. The memory limit allows at least four workers and
budgets 512 MiB per decode against half of physical memory or the lower
Linux cgroup limit.

#### Job order

`decode_tiles_*`, `CpuBatchDecoder` and `JpegBatchSession` claim jobs in
input order, a quarter of an even share of the remaining work at a time.
Result slots preserve output order. A failure stops new claims. Earlier
claims finish so the first error in input order wins. Panics take priority
and invalidate retained worker state.

#### Thread pools

Each of `j2k` and `j2k-jpeg` retains up to four dedicated Rayon pools.
`RAYON_NUM_THREADS` sizes pools, automatic worker counts and retained worker
sets. The default is one thread per core.

- J2K broadcasts jobs. With `n` threads, thread `t` runs workers `t`,
  `t + n`, etc. It cannot pick up another worker during a decode.
- JPEG worker zero runs on the caller. Workers wake the next worker before
  claiming work until all jobs are claimed. They never wait inside Rayon.
- From Rayon, or when all pools are busy, multi-worker batches spawn threads
  and decode each image serially. Rayon callers skip the stream pool because
  a waiting worker may run a job that needs its own lock. Memory admission
  limits spawned threads. Retained pools run at most one worker per core.
- A lone worker runs on the caller. For parallel image decoding the caller
  blocks in `install` on the shared `j2k-batch-shared-*` pool. Preparation
  stays on the caller. Region-scaled batches wait for memory on spawned
  threads before entering the pool. Shared jobs wait only on their own work.

With automatic scheduling, the first `worker_count` claims keep their planned
parallelism. Later claims can use spare threads for `Auto` image decoding.
Starting earlier nearly doubled the time for 16 images of 2592 × 1944 pixels
on 16 Zen 3 threads.

#### Forks

After an idle-parent fork, the child leaks inherited threadless pools and
rebuilds them on first use. This covers J2K batch and shared pools, the
`CpuBatchDecoder` stream pool and the JPEG batch pool. Never fork during
codec work. See [Multiprocessing](../book/decoding.md#multiprocessing).

#### Within one image

`CpuDecodeParallelism::Auto` preserves serial output byte for byte.

- Multi-tile full images with 1x1 sampling decode tiles concurrently. On
  failure, the serial tile loop reruns to report its error.
- Multi-tile RGB8 regions may decode one tile per thread directly into
  disjoint output columns. This requires otherwise-idle band threads, enough
  workers, and room for a decoded tile per worker. On failure, workers stop at
  their next row and the serial loop reruns for the error.
- An HT-only tile decodes its code blocks in one parallel pass, one row of
  code blocks per task.
- The inverse wavelet transform reconstructs each level in row strips, top to
  bottom, keeping only a few rows live.
- HT cleanup uses four-lane vectors for two quads when samples fit in 25 bits,
  including 16-bit medical images. Blocks with at most 13 missing bitplanes use
  16-bit lanes. x86-64 decodes codewords first and samples four quads at a
  time. Other blocks and builds without `simd` are scalar.

## Reversible 5/3 arithmetic

Reversible 5/3 reconstruction uses three interchangeable number types:

- `i32` (`idwt/integer.rs`) when `reversible_range::header_fits_i32` bounds
  every lifting sum and sample and no inverse RCT follows. Existing `f32`
  buffers hold integer bits. Apply the level shift on conversion to values,
  including in `ComponentRowSink::write_integer_rows`. Odd-origin windows one
  sample wide stay in `f32` because their half-sample must be floored.
- `f32`, which needs no check when the header proves the sums stay within
  2^24, and otherwise runs with a data check that bounds each level from the
  rows it reads.
- `i64`, which the data check switches a level or a component to before its
  `f32` sums would pass 2^24.

On AArch64, a single-threaded lossless RGB8 last level may combine `i16`,
inverse RCT, and packing (`idwt/banded/last_level/narrow.rs`), falling back to
`f32` when a coefficient is too large.

GPU backends and other inverse-RCT paths use `f32`. Converting every row before
RCT slowed 8-bit RGB on an Apple M5 Max.

## CPU JPEG SIMD

`j2k-jpeg` picks its CPU backend once, when a decoder is built. The backend
value carries the CPU-feature token needed to run SIMD code: `Scalar`,
`Avx2(ExactAvx2)`, or `Neon(fearless_simd::Neon)`. Tests that want a specific
backend get the token the same way production code does. The `scalar-only`
feature always selects `Scalar`.

AArch64 kernels use `fearless_simd`'s safe kernel boundary. x86-64 uses a
private equivalent that needs only AVX2, because `fearless_simd::Avx2` requires
all of x86-64-v3 and would turn SIMD off on CPUs that have AVX2 without the
rest.

Dispatch and arithmetic are safe Rust. Raw loads and stores are limited to
fixed-array helpers and one x86 row cursor listed in
`JPEG_SIMD_UNSAFE_BOUNDARIES` in `xtask/src/quality_commands.rs`.
`cargo xtask unsafe-audit` scans every file under the JPEG backend, IDCT
and SIMD directories. It fails if:

- any `unsafe fn` exists, or `unsafe` appears outside those modules;
- an `unsafe` block lacks a `SAFETY:` comment covering feature availability,
  bounds, alignment, aliasing, and initialization;
- the number of `unsafe` blocks goes above 24.

SIMD output is tested against the scalar output.

To add an unsafe memory helper, bring Criterion results from one host showing
it pays for itself: 95% confidence, 50 samples, a three-second warm-up, and a
ten-second measurement. If a run shows a slowdown above 2% on a
microbenchmark or 1% on end-to-end decode, rerun it with twice the
measurement time before drawing a conclusion.

## GPU adapters

GPU adapters can decode into GPU memory, including a buffer the caller owns.
A caller's buffer is the final output: pixels never go GPU to CPU to GPU, or
through a second GPU buffer. In `j2k-metal`, `J2kDecoder::decode_into_metal`
does this for one full image.

### CUDA

The CUDA engines compile Rust kernels with cuda-oxide. Host code launches
them through the Driver API via `j2k-cuda-runtime`.

Each engine build script uses `j2k-cuda-build-support` to stage the
enabled kernels in `OUT_DIR`. Local copies of `j2k-codec-math` and
`j2k-types` keep absolute paths out of the device workspace. Checkouts
and crates.io builds produce the same PTX. If a device dependency changes,
update `simt/Cargo.lock.in` or the build will fail.

`OUT_DIR/<module>.sources` records the target architecture and a digest of
the staged project, including the lockfile. The build uses
`ptx/<module>.ptx` when the accompanying `.sources` matches. Otherwise, or
with `J2K_CUDA_OXIDE_REBUILD` set, it runs `cargo oxide build`.

`cargo xtask cuda-ptx --write` rebuilds every module from source on a Linux
host with cargo-oxide and replaces the `ptx/` files. `cargo xtask cuda-ptx`
rebuilds and fails if any committed file differs; `cargo xtask release-cuda`
runs it first. `cargo xtask cuda-ptx --sources-only` checks only the digests,
on any host; `cargo xtask ci` runs it.

### Metal

`j2k-metal-support` checks Objective-C resources for nil and retains
autoreleased command resources in Rust handles. Adapters own codec kernels.

`j2k-metal` lazily builds decode, encode, profiling, and small-buffer kernel
groups. Same-device `MetalRuntime`s share them through a process cache, while
owning their queues and scratch pools. Each group caches its pipelines or its
error independently. Prepared-plan caches belong to `MetalBackendSession`.

See [Metal JPEG routing](metal-jpeg-decoder.md#routing) for JPEG-specific
kernels.

### Batches

`CudaBatchDecoder` and `MetalBatchDecoder` keep their device context, streams
or queues, pipelines, lookup tables, staging, and scratch pools across
submissions. HT entropy work is flattened across images, grouped by pass kind
(cleanup only, SigProp, MagRef), and split into bounded chunks. A device error
on one job reports which source image it came from. The final store writes one
dense destination per group, whether J2K allocated it or the caller supplied
it.

Batch decoding is tuned mainly for HTJ2K. Classic JPEG 2000 uses the same
grouping, destinations, and completion handling.

### What runs on a GPU

- Sample conversion for signed grayscale and color matches the CPU. Color
  components of mixed signedness are rejected.
- See [GPU adapter support](../book/machine-learning.md#gpu-adapter-support)
  for ROI maxshift and block limits. [GPU decoding and encoding](../book/gpu.md)
  describes each backend's responsibilities.
- Mixed precision or signedness, other component counts, and precision above
  16 bits go through the CPU component-plane APIs.
- For components with different sampling, the CPU supports all requests.
  Metal and explicit single-image CUDA support only full-image RGB.
- Under `Auto`, a shape stays on the CPU until it has been measured. See
  [Benchmarks](benchmarks.md#auto-routing-tables) for how routing tables are
  built and [Performance](../book/performance.md) for the results.

### Metal sampled-component decode

Full-image, unsigned, origin-zero RGB codestreams with subsampled components
and no multi-component transform decode on Metal through per-component plans
(`Image::build_component_grid_color_plan_with_context`). Matching component
graphs are stacked across the images of a group. A GPU pass replicates samples
onto the image grid, including partial blocks at odd edges, before the
RGB/RGBA packer. No ICC or YCbCr conversion is applied.

- Both the older full-image and tile-batch APIs and the owned batch decoder
  use this route.
- Multi-tile, offset, signed, alpha, and MCT images keep their other routes.
  A region or reduced-resolution request for a subsampled input is a
  capability error from the Metal batch decoder; decode it as a single image.
- One command buffer holds every intermediate resource until it completes, so
  stacking raises device working memory, and replication allocates full-size
  float component planes.

### CUDA sampled-component decode

A single-image explicit CUDA decode of the same images (full image, unsigned,
origin zero, one tile, no multi-component transform) uses the same
per-component plans. After the inverse wavelet, `j2k_expand_sampled_plane`
replicates each subsampled plane into an image-sized float plane from the
buffer pool, and the usual RGB store reads the replicated planes. The kernel
takes an image offset, an input window and a fill value that this route
leaves at zero; they are there for regions and non-zero origins.

- `CudaBatchDecoder`, the tile-batch calls, and region or reduced decodes
  plan every component on the image grid, so they return the planner's
  unsupported error for these images.
- `Auto` keeps images whose components differ in sampling on the CPU: no
  routing measurement covers them.

## Framework adapters

The user guide describes the
[Burn adapter](../book/machine-learning.md#burn) and the
[MPSGraph adapter](../book/machine-learning.md#mpsgraph).

`j2k-mpsgraph-support` owns an in-flight MPSGraph submission: the graph,
placeholder, feeds, targets and results, descriptor, and completion block. An
input guard keeps a standalone buffer or a resident batch alive until the
graph completes. Dropping a submission waits for completion without reading
results. Graph errors are copied out of `NSError` inside the callback. Codec
submission, tensor validation, and output allocation stay in the adapter.

## Geometry

Multi-tile encode keeps absolute tile-component coordinates through the
forward transform, subband partitioning, and packet progression, following the
reference-grid mappings in ITU-T T.800 (11/2015) B.5-B.7 and B.12 and the
symmetric extension and lifting in F.4. The CPU, Metal, and CUDA stages carry
the same origin and phase. The number of decomposition levels follows the
smallest edge tile.

Image parsing has no 60,000-pixel dimension cap. Grid arithmetic handles
clipped precinct and code-block endpoints at the `u32` boundary, and decode
allocations are bounded by structural and retained-memory budgets instead.

## Provenance

The codec started as an import of existing code (see
[NOTICES.md](../NOTICES.md)). Inherited parsing, entropy coding, packet
handling, inverse transforms, and shared tables remain under that attribution.
Later work was done with that source in view, so we make no clean-room claim.
