# GPU decoding and encoding

Add `j2k-cuda` for NVIDIA GPUs or `j2k-metal` for Apple GPUs. Both use the
[decode](decoding.md) and [encode](encoding.md) options from `j2k`.
[JPEG](jpeg.md#gpu-jpeg) and [JPEG-to-HTJ2K transcoding](transcoding.md#gpu-acceleration)
use separate GPU crates.

## How it works

The CPU reads headers and packets and locates each code block. The GPU
decodes blocks, dequantizes, runs the inverse wavelet transform, converts
color, and writes pixels. For classic JPEG 2000, Metal can share block
decoding with CPU threads even on an explicit Metal request. Reconstruction
and output stay on the GPU.

Check `residency()` before copying pixels to the host. A
`SurfaceResidency::CudaResidentDecode` or `MetalResidentDecode` surface
can feed another GPU operation directly. Both backends follow the CPU
[sample conversion rules](decoding.md#output-sample-conversion).

## Choosing a backend

| `BackendRequest` | Behavior |
| --- | --- |
| `Auto` (default) | Choose the GPU for measured workloads with faster, identical output. Use the CPU otherwise. |
| `Cuda` or `Metal` | Require the selected GPU. Unsupported inputs return an error. |
| `Cpu` | Use the CPU only. |

Routing happens before work starts. A GPU failure returns an error even
under `Auto`. See [Performance](performance.md) for measurements and
`xtask/routing-promotion-evidence.json` for exact thresholds.

Use automatic routing with the Metal adapter.

```rust
use j2k::{BackendRequest, PixelFormat};
use j2k_metal::{J2kDecoder, MetalDecodeRequest};

let mut decoder = J2kDecoder::new(&bytes)?;
let surface = decoder.decode_request_to_device(MetalDecodeRequest::full(
    PixelFormat::Rgb8,
    BackendRequest::Auto,
))?;
println!("{:?}", surface.residency());
```

`MetalDecodeRequest::region`, `scaled`, and `region_scaled` cover the other
requests. For many images, use the batch decoders, which take the same
inputs and operations as `CpuBatchDecoder` (see [Batch
decoding](decoding.md#batch-decoding)):

```rust
use j2k::EncodedImage;
use j2k_cuda::CudaBatchDecoder;

let mut decoder = CudaBatchDecoder::new();
let prepared = decoder.prepare(files.into_iter().map(EncodedImage::full).collect())?;
let result = decoder.decode_prepared(&prepared)?;
for group in result.groups() {
    let surfaces = group.surfaces(); // CUDA-resident images
}
```

## CUDA

`j2k-cuda` runs on Linux with an NVIDIA driver. Enable its `cuda-runtime`
feature:

```bash
cargo add j2k-cuda --features cuda-runtime
```

Without `cuda-runtime`, CPU paths and session types still work. Explicit
CUDA requests return `CudaUnavailable` or an unsupported-request error.

The crates ship PTX built with cuda-oxide for compute capability 8.0
(`sm_80`). The driver compiles it for Ampere and newer GPUs, including
the RTX 30 series and A100. You need no CUDA toolkit. On older GPUs,
`Auto` uses the CPU and explicit requests return `CudaUnavailable`.

To rebuild, set `J2K_CUDA_OXIDE_REBUILD=1` or select a target with
`J2K_CUDA_OXIDE_ARCH` (for example, `sm_90`). Source builds require Linux,
cuda-oxide (`cargo oxide`), and libclang. If the build cannot run, calling
a placeholder kernel returns an error. Set `J2K_REQUIRE_CUDA_OXIDE_BUILD=1`
to fail the build instead. See [Environment variables](environment-variables.md).

CUDA supports 5/3 and 9/7 decoding of classic JPEG 2000 and HTJ2K up to
16 bits per component, subject to the adapter's code-block limits.
Region decodes restrict packet and code-block planning and inverse wavelet
work to the requested window.

- Uniform subsampling produces the component grid.
- Mixed sampling requires explicit CUDA and a single unsigned RGB tile
  at the reference-grid origin with no color transform. The GPU replicates
  components onto the image grid. Region, reduced, and batch decodes reject
  these images. `Auto` uses CPU.
- `Auto` can select CUDA for `Gray8` and `Rgb8` output from classic
  codestreams, lossy HTJ2K codestreams, or lossless HTJ2K in JPH. The
  measured cases cover full images, regions, half-scale images, and
  batches of 16 copies of one input above size thresholds.

For input already on CUDA, `encode_lossless_from_cuda_buffer` and its
batch and device-output variants require HTJ2K and
`J2kEncodeValidation::External`.

### Lossless encode from host memory

`CudaLosslessEncoder` encodes host samples and follows the
`EncodeBackendPreference` in each job's options:

```rust
use j2k::{EncodeBackendPreference, J2kBlockCodingMode, J2kLosslessEncodeOptions, J2kLosslessSamples};
use j2k_cuda::CudaLosslessEncoder;

let samples = J2kLosslessSamples::new(&pixels, 2048, 2048, 3, 8, false)?;
let options = J2kLosslessEncodeOptions::default()
    .with_backend(EncodeBackendPreference::Auto)
    .with_block_coding_mode(J2kBlockCodingMode::HighThroughput);
let mut encoder = CudaLosslessEncoder::new();
let result = encoder.encode(samples, &options)?;
println!("{:?} {:?}", result.actual_backend(), result.fallback_reason());
let codestream = result.into_encoded().codestream;
```

| Preference | Behavior |
| --- | --- |
| `CpuOnly` | Always encode on CPU. |
| `Auto` | Select CUDA for measured shapes. For other shapes the CPU is the first choice, so there is no fallback reason. |
| `RequireDevice` | Fail unless CUDA can run the entire encode. |

If CUDA is unavailable or lacks a required stage for a measured shape,
`Auto` uses the CPU and reports why in `fallback_reason()`.
`encode_strict_cuda` and `encode_j2k_lossless_with_cuda` always require CUDA.

Execution errors return directly and clear cached GPU state. Results include
the requested preference and dispatch counts per stage. You can move the
encoder between threads. Calls require exclusive access (`&mut self`).

## Metal

Metal requests require macOS. Match the minor versions of `objc2` and
`objc2-metal` used by `j2k-metal`. Patch versions can differ. Pass retained
protocol objects for devices, queues, command buffers, and buffers that J2K
should own. Otherwise pass borrowed references.

In the [C API](../crates/j2k-c/docs/api.md#metal-decode),
`j2k_decoder_metal_init` creates a session per decoder and
`j2k_decoder_metal_decode_into` reuses it for full images. Both functions
return `J2K_UNSUPPORTED` in builds without the `metal` feature.

### Reuse a destination

`J2kDecoder::decode_into_metal` writes to a caller-owned
`MetalImageDestination` and waits for completion. Use `Gray8` or `Gray16`
for one component, `Rgb8` for 8-bit RGB, and `Rgb16` for 9–16-bit RGB.
Unsupported direct decodes return `MetalDirectFallback`. Full images and
tile batches also support subsampled RGB.

Tiled full, region, reduced, and direct decodes process groups of tiles
with up to 512 MiB of device memory besides output. A single tile that
exceeds this limit fails. Use `Surface::download_into` when output exceeds
one 512 MiB allocation. Multi-buffer output has no `resident_metal_image`.

For classic RGB and tiled classic grayscale, CPU workers can decode the
finest sub-bands alongside Metal. Under `Auto`, multi-tile full RGB8 and
half-size requests stay on CPU because measurements cover single tiles.

### Decode batches

Use `MetalBatchDecoder::decode_prepared` or overlap work with
`submit_prepared`. A group's output must fit one Metal allocation. For
groups with tiled images, each submission fits the 512 MiB limit. Large
groups split by image, then by tile, before `submit_prepared` returns.

- Groups of at least eight distinct classic images with unsigned 8-bit RGB
  and subsampling automatically use CPU workers for block decoding.
- `decode_prepared_cooperative(&prepared, workers)` shares block decoding
  with up to `workers` CPU threads. It needs at least eight distinct,
  full-resolution, reversible classic RGB8 images of at least 16,384 pixels
  each. Smaller batches, repeated images, grayscale, higher bit depths,
  and HTJ2K use the GPU for this work.

### Encoding on Metal

Pass a `MetalEncodeStageAccelerator` to the `j2k` encode functions:

```rust
use j2k::{encode_j2k_lossless_with_accelerator, BackendKind, J2kBlockCodingMode};
use j2k::{J2kLosslessEncodeOptions, J2kLosslessSamples};
use j2k_metal::MetalEncodeStageAccelerator;

let samples = J2kLosslessSamples::new(&pixels, 2048, 2048, 3, 8, false)?;
let options = J2kLosslessEncodeOptions::default()
    .with_block_coding_mode(J2kBlockCodingMode::HighThroughput);
let mut accelerator = MetalEncodeStageAccelerator::for_auto_host_output();
let encoded =
    encode_j2k_lossless_with_accelerator(samples, &options, BackendKind::Metal, &mut accelerator)?;
```

For host output, `Auto` selects Metal only for lossless 2048 × 2048 Gray8
or RGB8 HTJ2K. Batch calls also require more than one image. Metal prepares
coefficients and codes HT blocks. The CPU handles classic block coding,
packetization, and codestream assembly. Lossy encoding stays on CPU under
`Auto`. Explicit requests have no size threshold and return
`UnsupportedMetalRequest` for unsupported shapes.

Use `submit_lossless_batch_to_metal` for device output or
`submit_lossless_batch` for host output. Check `MetalLosslessEncodeResidency`
for device coefficient preparation, packetization, and assembly. For
zero-copy input, pass `MetalLosslessEncodeTile` with
`MetalEncodeInputStaging::AlreadyPaddedContiguous`.

Run these examples to inspect routing and stage counts.

```bash
cargo run -p j2k-metal --example decode_route_report      # which backend Auto picks
cargo run -p j2k-metal --example htj2k_encode_auto_report # encode backend and stage counts
cargo run -p j2k-metal --example resident_encode_buffer   # encode into a Metal buffer
```
