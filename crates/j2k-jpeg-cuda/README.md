# J2K JPEG CUDA

> CUDA JPEG decode and encode for [J2K](https://github.com/frames-sg/j2k)

[![Current Crates.io Version](https://img.shields.io/crates/v/j2k-jpeg-cuda.svg)](https://crates.io/crates/j2k-jpeg-cuda)
[![Documentation](https://docs.rs/j2k-jpeg-cuda/badge.svg)](https://docs.rs/j2k-jpeg-cuda)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

Decode full single-scan baseline or extended 8-bit YCbCr images to
`Rgb8` on CUDA. Sampling can be 4:2:0, 4:2:2, or 4:4:4.
`BackendRequest::Auto` uses [`j2k-jpeg`](https://crates.io/crates/j2k-jpeg)
on CPU. Explicit `Cuda` rejects unsupported requests, including regions and
reduced output.

Encode baseline JPEG from `Gray8` or `Rgb8` buffers individually or in
batches. Lossless encoding also accepts `Gray16` and `Rgb16` and matches
`j2k_jpeg::encode_jpeg_lossless` byte for byte. Both return host bytes.

CUDA requires Linux, an NVIDIA driver, and `cuda-runtime`. The prebuilt PTX
targets compute capability 8.0 or newer and needs no CUDA toolkit. To
rebuild with cuda-oxide (`cargo oxide`), set `J2K_CUDA_OXIDE_ARCH` or
`J2K_CUDA_OXIDE_REBUILD`.

[Experimental API](https://github.com/frames-sg/j2k/blob/main/book/stability.md). Minor releases may change it.

## Usage

```rust
use j2k_core::{BackendRequest, DeviceSurface, ImageDecodeDevice, PixelFormat};
use j2k_jpeg_cuda::Decoder;

let bytes = std::fs::read("photo.jpg")?;
let mut decoder = Decoder::new(&bytes)?;
let surface = decoder.decode_to_device(PixelFormat::Rgb8, BackendRequest::Cuda)?;
println!("{:?} {:?}", surface.residency(), surface.dimensions());
```

The [GPU JPEG](https://github.com/frames-sg/j2k/blob/main/book/jpeg.md#gpu-jpeg)
section of the J2K Book covers batch encode and its memory limits.

## Feature flags

- `cuda-runtime`: CUDA dispatch, the kernels, and the CUDA buffer and
  output-tile types. Without it, the API still builds, and CUDA requests
  return `Error::CudaUnavailable`.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
