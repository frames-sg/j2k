# Transcoding JPEG to HTJ2K

`j2k-transcode` converts JPEG tiles to HTJ2K from their DCT coefficients.
It computes wavelet coefficients without first writing a pixel image.

```bash
cargo add j2k-transcode
```

To convert JPEG 2000 to HTJ2K instead, use
[`recode_j2k_to_htj2k_lossless`](encoding.md#converting-jpeg-2000-to-htj2k)
in `j2k`.

## Usage

```rust
use j2k_transcode::{jpeg_to_htj2k, JpegToHtj2kOptions};

let jpeg = std::fs::read("tile.jpg")?;
let encoded = jpeg_to_htj2k(&jpeg, &JpegToHtj2kOptions::lossless_53())?;
std::fs::write("tile.j2c", &encoded.codestream)?;

let report = &encoded.report;
println!("{}x{}, {} components", report.width, report.height, report.component_count);
```

| Preset | Result |
| --- | --- |
| `JpegToHtj2kOptions::lossless_53()` (default) | Reproduces each JPEG component's samples from the `j2k-jpeg` integer IDCT. |
| `JpegToHtj2kOptions::lossy_97()` | Uses the irreversible 9/7 wavelet. Lower `encode_options.irreversible_quantization_scale` for higher quality and larger files. |

Both presets use one decomposition level. Raise
`encode_options.num_decomposition_levels` for deeper reductions.

The [CLI](bindings.md#command-line) also supports the lossless preset with
`j2k transcode in.jpg out.j2k --htj2k --lossless-53`.

## What goes in and what comes out

Input must be 8-bit grayscale, YCbCr, or RGB JPEG with baseline (SOF0)
or progressive (SOF2) coding. Baseline components may span multiple scans.
[Strict JPEG parsing](jpeg.md#strict-and-lenient-decoding) rejects damaged
files and unsupported types, including extended sequential (SOF1).

The raw HTJ2K codestream preserves component sampling and applies no JPEG
2000 color transform. Supply the color space in the surrounding DICOM or
TIFF metadata. For JPH, set it explicitly with
[`wrap_j2k_codestream`](encoding.md#containers). The default,
`J2kFileColorSpec::Infer`, labels three components as RGB even for YCbCr.

```rust
use j2k::{wrap_j2k_codestream, J2kFileColorSpec, J2kFileWrapOptions};
use j2k_core::Colorspace;

let color = J2kFileColorSpec::Enumerated(Colorspace::YCbCr); // written as sYCC
let jph = wrap_j2k_codestream(&encoded.codestream, J2kFileWrapOptions::jph().with_color(color))?;
```

## Many tiles

Reuse a `JpegToHtj2kTranscoder` per thread to keep its buffers between
calls. For independent tiles, use `transcode_batch`.

```rust
use j2k_transcode::{JpegTileBatchInput, JpegToHtj2kOptions, JpegToHtj2kTranscoder};

let inputs: Vec<JpegTileBatchInput<'_>> =
    tiles.iter().map(|bytes| JpegTileBatchInput { bytes }).collect();
let mut transcoder = JpegToHtj2kTranscoder::default();
let batch = transcoder.transcode_batch(&inputs, &JpegToHtj2kOptions::lossless_53())?;
for (index, tile) in batch.tiles.iter().enumerate() {
    match tile {
        Ok(encoded) => { /* encoded.codestream */ }
        Err(error) => eprintln!("tile {index}: {error}"),
    }
}
```

CPU batches run on the current Rayon pool in groups that fit the host
memory limit. Results and errors follow input order. `batch.report` sums
per-tile times, which can exceed wall time when tiles run in parallel.

## 9/7 precision

`TranscodePrecision::F32` (default) produces byte-identical codestreams on
CPU, CUDA, and Metal. All three use the same binary32 operations for the
IDCT, wavelet lifting, and quantization. Each quantization step uses its
binary32 reciprocal.

Use `TranscodePrecision::F64` to reproduce binary64 output. This mode runs
only on the CPU and can produce different bytes. `Auto` chooses the CPU.
Explicit GPU requests return `TranscodeStageError::Unsupported`.

```rust
use j2k_transcode::{JpegToHtj2kOptions, TranscodePrecision};

let mut options = JpegToHtj2kOptions::lossy_97();
options.precision = TranscodePrecision::F64;
```

The 5/3 path is integer arithmetic and is unaffected.

## GPU acceleration

Use `j2k-transcode-cuda` or `j2k-transcode-metal` for GPU transforms.
The CPU assembles the HTJ2K codestream.

```rust
use j2k_transcode::{JpegToHtj2kOptions, JpegToHtj2kTranscoder};
use j2k_transcode_cuda::CudaDctToWaveletStageAccelerator;

let mut accelerator = CudaDctToWaveletStageAccelerator::for_auto();
let mut transcoder = JpegToHtj2kTranscoder::default();
let encoded = transcoder.transcode_with_accelerator(
    &jpeg,
    &JpegToHtj2kOptions::lossless_53(),
    &mut accelerator,
)?;
```

For Metal, substitute `MetalDctToWaveletStageAccelerator`. For batches,
pass either accelerator to `transcode_batch_with_accelerator`.
`new_explicit()` requires the GPU. `for_auto()` leaves unsupported or
small jobs on the CPU and also uses it when the GPU is unavailable.

| Automatic routing | CUDA | Metal |
| --- | --- | --- |
| Single transform | From 224 × 224 component samples | CPU by default |
| Same-shape 5/3 or 9/7 batch | At least 32 jobs and 224 × 224 × 32 samples | Same, except 9/7 tiles wider or taller than 1024 samples stay on CPU |

Adjust Metal single-job thresholds with `with_auto_reversible_min_samples`
and `with_auto_dwt97_min_samples`. Both backends accept
`with_auto_reversible_batch_thresholds` and `with_auto_dwt97_batch_thresholds`.
Measure your workload before lowering thresholds.

The CUDA accelerator needs the `cuda-runtime` feature and a Linux build with
the CUDA kernels; see [GPU decoding and encoding](gpu.md#cuda). Without it,
`for_auto()` stays on the CPU and `new_explicit()` returns an error.
`new_explicit_resident_ht_encode()` also keeps 9/7 code-block coefficients
on the GPU and HT-codes them there before the CPU packetizes them.

The Metal device constructors take a retained `objc2-metal`
`ProtocolObject<dyn MTLDevice>`. `jpeg_to_htj2k_with_metal_route` and its
batch form also report the requested backend, the backend each stage ran
on, the reason `Auto` stayed on the CPU, and the bytes transferred. Run
`cargo run -p j2k-transcode-metal --example jpeg_to_htj2k_route_report` to
see one.

To keep stages in GPU memory, `ResidentJpegDctGrid`, `ResidentDwtSubband`,
and `ResidentCodestreamBuffer` describe device buffers, checking their
metadata when built. On macOS,
`resident_codestream_buffer_from_metal_encoded_j2k` turns buffer-backed
`j2k-metal` encode output into a `ResidentCodestreamBuffer`.
