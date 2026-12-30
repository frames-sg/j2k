# J2K Native

> The JPEG 2000 and HTJ2K engine behind [J2K](https://github.com/frames-sg/j2k)

[![Current Crates.io Version](https://img.shields.io/crates/v/j2k-native.svg)](https://crates.io/crates/j2k-native)
[![Documentation](https://docs.rs/j2k-native/badge.svg)](https://docs.rs/j2k-native)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

This engine implements parsing, packet and block coding, wavelet transforms,
and encoding for [`j2k`](https://crates.io/crates/j2k). Use it directly for
the lower-level `Image` API or to build without `std`, SIMD, or threads.
It accepts the same raw codestreams and JP2/JPH files as `j2k`.

[Experimental API](https://github.com/frames-sg/j2k/blob/main/book/stability.md). Minor releases may change it.

With `std`, the second region decode of an `Image` caches packet boundaries
(up to 16 MiB). Reuse requires one tile, one tile-part, RPCL order, inline
packet headers, and no POC or PLT markers. Other layouts reparse packets
on each request.

The engine contains no unsafe code. [Notices](https://github.com/frames-sg/j2k/blob/main/NOTICES.md)
lists the ITU-T standards and test data.

## Usage

```rust
use j2k_native::{DecodeSettings, Image};

let data = std::fs::read("image.jp2")?;
let image = Image::new(&data, &DecodeSettings::default())?;
println!("{}x{}, {:?}", image.width(), image.height(), image.color_space());
let pixels = image.decode()?;
```

## Feature flags

- `std` (default): standard library support and the region packet directory.
  Without it, the crate is `no_std` with `alloc`.
- `simd` (default): SIMD code paths, through `fearless_simd`.
- `parallel` (default): multithreaded decoding and encoding, through Rayon.
- `profile` (default): stage timing rows when `J2K_PROFILE_STAGES` is set.
  Without it, profiling compiles to nothing.
- `inline-wavelet` (default): faster wavelet code on wasm32. Turn it off for a
  smaller module. Other targets ignore it.
- `logging`: decoder diagnostics through the `log` crate.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
