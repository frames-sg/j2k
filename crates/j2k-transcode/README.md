# J2K Transcode

> JPEG to HTJ2K transcoding for [J2K](https://github.com/frames-sg/j2k)

[![Current Crates.io Version](https://img.shields.io/crates/v/j2k-transcode.svg)](https://crates.io/crates/j2k-transcode)
[![Documentation](https://docs.rs/j2k-transcode/badge.svg)](https://docs.rs/j2k-transcode)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

Convert 8-bit baseline or progressive JPEG to raw HTJ2K directly from
DCT coefficients. Grayscale, YCbCr, and RGB inputs keep their color space
and sampling. Other JPEG types return an error.

`JpegToHtj2kOptions::lossless_53()` is the reversible default. Use
`lossy_97()` for irreversible coding. The default precision produces the
same bytes on CPU, [CUDA](https://crates.io/crates/j2k-transcode-cuda), and
[Metal](https://crates.io/crates/j2k-transcode-metal).

[Experimental API](https://github.com/frames-sg/j2k/blob/main/book/stability.md). Minor releases may change it.

## Usage

```rust
use j2k_transcode::{jpeg_to_htj2k, JpegToHtj2kOptions};

let jpeg = std::fs::read("tile.jpg")?;
let encoded = jpeg_to_htj2k(&jpeg, &JpegToHtj2kOptions::lossless_53())?;
std::fs::write("tile.j2c", &encoded.codestream)?;
```

`jpeg_to_htj2k_batch` converts many tiles in parallel. See the
[transcoding chapter](https://github.com/frames-sg/j2k/blob/main/book/transcoding.md)
of the J2K Book for batches, 9/7 precision, and GPU acceleration.

## Feature flags

- `dev-support`: internal, for J2K's own tests and benchmarks.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
