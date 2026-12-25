# J2K JPEG

> Pure-Rust JPEG decode and encode for [J2K](https://github.com/frames-sg/j2k)

[![Current Crates.io Version](https://img.shields.io/crates/v/j2k-jpeg.svg)](https://crates.io/crates/j2k-jpeg)
[![Documentation](https://docs.rs/j2k-jpeg/badge.svg)](https://docs.rs/j2k-jpeg)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

Decode full images, regions, and 1/2, 1/4, or 1/8 scale on `x86_64` or
`aarch64`. `JpegBatchDecoder` groups 8-bit inputs into dense RGB8 arrays.
Output matches libjpeg-turbo except for RGB to `Gray8` rounding, which can
differ by one level.

| Operation | JPEG support |
| --- | --- |
| Decode | 8-bit baseline, 8- or 12-bit extended and progressive DCT, and 2–16-bit lossless SOF3. |
| Encode | 8-bit baseline with standard or optimized Huffman tables, 12-bit extended, and lossless. |
| Color | Grayscale, YCbCr, RGB, CMYK, and YCCK. Four-component lossless input is unsupported. |

Strict decoding rejects files requiring recovery. Use
`DecodeOptions::with_strict(false)` for supported recoveries. Arithmetic
coding, hierarchical JPEG, and sampling factors that do not divide the
largest factor remain unsupported.

Use `prepare_tiff_jpeg_tile` for shared TIFF `JPEGTables` and the ICC helpers
for APP2 segments. See [`j2k`](https://crates.io/crates/j2k) for JPEG 2000,
[`j2k-transcode`](https://crates.io/crates/j2k-transcode) for JPEG to HTJ2K,
and [CUDA](https://crates.io/crates/j2k-jpeg-cuda) or
[Metal](https://crates.io/crates/j2k-jpeg-metal) for GPU support.

## Usage

```rust
use j2k_jpeg::{DecodeRequest, Decoder, PixelFormat};

let bytes = std::fs::read("photo.jpg")?;
let decoder = Decoder::new(&bytes)?;
let (rgb, outcome) = decoder.decode_request(DecodeRequest::full(PixelFormat::Rgb8))?;
println!("{}x{}", outcome.decoded.w, outcome.decoded.h);
```

The [JPEG chapter](https://github.com/frames-sg/j2k/blob/main/book/jpeg.md) of
the J2K Book covers regions, scaled and batch decoding, strictness, color
spaces, and the encoders.

## Feature flags

- `scalar-only`: use the portable scalar code instead of SIMD, for fuzzing
  and differential testing.
- `bench-libjpeg-turbo` and `bench-internals` are for this crate's
  benchmarks.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
