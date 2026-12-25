# J2K CUDA

> CUDA decode and encode for [J2K](https://github.com/frames-sg/j2k)

[![Current Crates.io Version](https://img.shields.io/crates/v/j2k-cuda.svg)](https://crates.io/crates/j2k-cuda)
[![Documentation](https://docs.rs/j2k-cuda/badge.svg)](https://docs.rs/j2k-cuda)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

Decode JPEG 2000 or HTJ2K into NVIDIA device memory. Both 5/3 and 9/7
support full images, regions, reductions, and batches up to 16 bits per
component. Encoding from CUDA buffers requires lossless HTJ2K.

`BackendRequest::Auto` uses CUDA for measured workloads with faster,
identical output. Explicit `Cuda` requests return errors on unsupported
input. Execution errors never trigger a CPU retry.

CUDA requires Linux, an NVIDIA driver, and `cuda-runtime`. The prebuilt PTX
targets compute capability 8.0 or newer and needs no CUDA toolkit. To
rebuild with cuda-oxide (`cargo oxide`), set `J2K_CUDA_OXIDE_ARCH` or
`J2K_CUDA_OXIDE_REBUILD`.

[Experimental API](https://github.com/frames-sg/j2k/blob/main/book/stability.md). Minor releases may change it.

## Usage

```rust
use j2k_core::{BackendRequest, DeviceSurface, ImageDecodeDevice, PixelFormat};
use j2k_cuda::J2kDecoder;

let bytes = std::fs::read("image.jph")?;
let mut decoder = J2kDecoder::new(&bytes)?;
let surface = decoder.decode_to_device(PixelFormat::Rgb8, BackendRequest::Auto)?;
println!("{:?} {:?}", surface.residency(), surface.dimensions());
```

The [GPU chapter](https://github.com/frames-sg/j2k/blob/main/book/gpu.md) of
the J2K Book covers batches, routing, encoding, and reading device memory.

## Feature flags

- `cuda-runtime`: CUDA dispatch, the kernels, and the device-memory types and
  CUDA-buffer encode functions. Without it, the API still builds, `Auto` runs
  on the CPU, and explicit CUDA requests return an error.
- `cuda-profiling`: marks CUDA stages with NVTX ranges for Nsight Systems.
  Implies `cuda-runtime`.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
