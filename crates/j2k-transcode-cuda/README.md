# J2K Transcode CUDA

> CUDA acceleration for [J2K](https://github.com/frames-sg/j2k)'s JPEG-to-HTJ2K transcode

[![Current Crates.io Version](https://img.shields.io/crates/v/j2k-transcode-cuda.svg)](https://crates.io/crates/j2k-transcode-cuda)
[![Documentation](https://docs.rs/j2k-transcode-cuda/badge.svg)](https://docs.rs/j2k-transcode-cuda)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

Use `CudaDctToWaveletStageAccelerator` with
[`j2k-transcode`](https://crates.io/crates/j2k-transcode) to transform JPEG
DCT coefficients, quantize, and prepare HTJ2K code blocks on NVIDIA GPUs.
The CPU assembles the codestream. Default precision matches CPU and Metal
byte for byte.

`for_auto()` selects CUDA for large jobs and batches. `new_explicit()`
rejects requests that CUDA cannot run.

CUDA requires Linux, an NVIDIA driver, and `cuda-runtime`. The prebuilt PTX
targets compute capability 8.0 or newer and needs no CUDA toolkit. To
rebuild with cuda-oxide (`cargo oxide`), set `J2K_CUDA_OXIDE_ARCH` or
`J2K_CUDA_OXIDE_REBUILD`.

[Experimental API](https://github.com/frames-sg/j2k/blob/main/book/stability.md). Minor releases may change it.

## Usage

```rust
use j2k_transcode::{JpegToHtj2kOptions, JpegToHtj2kTranscoder};
use j2k_transcode_cuda::CudaDctToWaveletStageAccelerator;

let jpeg = std::fs::read("tile.jpg")?;
let mut cuda = CudaDctToWaveletStageAccelerator::for_auto();
let encoded = JpegToHtj2kTranscoder::default().transcode_with_accelerator(
    &jpeg,
    &JpegToHtj2kOptions::lossless_53(),
    &mut cuda,
)?;
```

The [GPU acceleration](https://github.com/frames-sg/j2k/blob/main/book/transcoding.md#gpu-acceleration)
section of the J2K Book covers batches, the `Auto` thresholds, and how to
change them.

## Feature flags

- `cuda-runtime`: CUDA dispatch and the kernels. Without it, the API still
  builds, `for_auto()` runs everything on the CPU, and `new_explicit()`
  returns an error.
- `cuda-profiling`: marks CUDA stages with NVTX ranges for Nsight Systems.
  Implies `cuda-runtime`.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
