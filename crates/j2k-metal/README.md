# J2K Metal

> Metal decode and encode for [J2K](https://github.com/frames-sg/j2k)

[![Current Crates.io Version](https://img.shields.io/crates/v/j2k-metal.svg)](https://crates.io/crates/j2k-metal)
[![Documentation](https://docs.rs/j2k-metal/badge.svg)](https://docs.rs/j2k-metal)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

`J2kDecoder` writes full images, regions, and reduced resolutions to
Metal buffers. `MetalBatchDecoder` groups outputs in NCHW or NHWC layout.
Lossless HTJ2K encoding can keep both input and output on the GPU.

`BackendRequest::Auto` selects Metal for measured workloads with faster,
identical output. Explicit `Metal` requests fail on unsupported inputs or
return `Error::MetalUnavailable` outside macOS. The expert APIs use
[`objc2-metal`](https://crates.io/crates/objc2-metal) protocol objects.

[Experimental API](https://github.com/frames-sg/j2k/blob/main/book/stability.md). Minor releases may change it.

## Usage

```rust
use j2k_core::{BackendRequest, DeviceSurface, ImageDecodeDevice, PixelFormat};
use j2k_metal::J2kDecoder;

let bytes = std::fs::read("image.jph")?;
let mut decoder = J2kDecoder::new(&bytes)?;
let surface = decoder.decode_to_device(PixelFormat::Rgb8, BackendRequest::Auto)?;
println!("{:?} {:?}", surface.residency(), surface.dimensions());
```

The [GPU chapter](https://github.com/frames-sg/j2k/blob/main/book/gpu.md) of
the J2K Book covers batches, routing, encoding, and decoding into your own
Metal buffers.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
