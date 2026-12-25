# J2K JPEG Metal

> Metal JPEG decode and encode for [J2K](https://github.com/frames-sg/j2k)

[![Current Crates.io Version](https://img.shields.io/crates/v/j2k-jpeg-metal.svg)](https://crates.io/crates/j2k-jpeg-metal)
[![Documentation](https://docs.rs/j2k-jpeg-metal/badge.svg)](https://docs.rs/j2k-jpeg-metal)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

Decode JPEG into Metal buffers on macOS. Explicit `BackendRequest::Metal`
supports the same requests as [`j2k-jpeg`](https://crates.io/crates/j2k-jpeg),
including regions and reductions of 1/2, 1/4, and 1/8. Unsupported requests
fail before GPU work starts.

Eligible sequential 8-bit YCbCr (4:2:0, 4:2:2, or 4:4:4) and RGB 4:4:4 images
decode entirely on the GPU. Other inputs use CPU entropy decoding followed
by Metal reconstruction. `Auto` keeps single images on CPU and selects
Metal for large compatible batches of 4:2:0 or 4:2:2 tiles.

Baseline encoding runs on Metal. Lossless encoding matches
`j2k_jpeg::encode_jpeg_lossless`. The buffer and texture APIs use
[`objc2-metal`](https://crates.io/crates/objc2-metal). Other platforms
return `Error::MetalUnavailable` for Metal requests.

[Experimental API](https://github.com/frames-sg/j2k/blob/main/book/stability.md). Minor releases may change it.

## Usage

```rust
use j2k_core::{BackendRequest, DeviceSurface, ImageDecodeDevice, PixelFormat};
use j2k_jpeg_metal::Decoder;

let bytes = std::fs::read("photo.jpg")?;
let mut decoder = Decoder::new(&bytes)?;
let surface = decoder.decode_to_device(PixelFormat::Rgb8, BackendRequest::Metal)?;
println!("{:?} {:?}", surface.residency(), surface.dimensions());
```

The [GPU JPEG](https://github.com/frames-sg/j2k/blob/main/book/jpeg.md#gpu-jpeg)
section of the J2K Book lists which JPEG types run where, and covers batches
and encode.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
