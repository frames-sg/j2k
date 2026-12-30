# J2K

> Pure-Rust JPEG 2000 and HTJ2K codec

[![Current Crates.io Version](https://img.shields.io/crates/v/j2k.svg)](https://crates.io/crates/j2k)
[![Documentation](https://docs.rs/j2k/badge.svg)](https://docs.rs/j2k)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

Use the safe Rust API to read and write raw JPEG 2000 and HTJ2K codestreams,
JP2, and JPH files. Decode images, regions, tiles, batches, or selected
wavelet bands. Encode losslessly or with a quality target, or convert
classic JPEG 2000 to lossless HTJ2K. See [format limits](https://github.com/frames-sg/j2k/blob/main/book/format-support.md)
for the JP2-compatible subset of JPX.

Add [`j2k-cuda`](https://crates.io/crates/j2k-cuda) or
[`j2k-metal`](https://crates.io/crates/j2k-metal) for GPU decoding.
Use [`j2k-jpeg`](https://crates.io/crates/j2k-jpeg) for regular JPEG and
[`j2k-transcode`](https://crates.io/crates/j2k-transcode) for JPEG to HTJ2K.

## Usage

Decode a file to 8-bit gray, RGB, or RGBA, depending on the image:

```rust
use j2k::J2kDecoder;

let bytes = std::fs::read("image.jp2")?;
let mut decoder = J2kDecoder::new(&bytes)?;
let (width, height) = decoder.info().dimensions;
let image = decoder.decode_srgb8()?;
println!("{width}x{height}, {:?}, {} bytes", image.layout(), image.data().len());
```

Encode 8-bit RGB pixels as lossless HTJ2K:

```rust
use j2k::{encode_j2k_lossless, J2kBlockCodingMode, J2kLosslessEncodeOptions, J2kLosslessSamples};

let samples = J2kLosslessSamples::new(&rgb, width, height, 3, 8, false)?;
let options = J2kLosslessEncodeOptions::default()
    .with_block_coding_mode(J2kBlockCodingMode::HighThroughput);
let encoded = encode_j2k_lossless(samples, &options)?;
std::fs::write("image.j2c", &encoded.codestream)?;
```

Decoding is strict by default; `DecodeSettings::lenient()` accepts a few kinds
of malformed metadata. The [decoding](https://github.com/frames-sg/j2k/blob/main/book/decoding.md)
and [encoding](https://github.com/frames-sg/j2k/blob/main/book/encoding.md)
chapters of the J2K Book cover regions, batches, output sample conversion,
lossy rate and quality targets, and lenient decoding.

## Feature flags

All three features are enabled by default.

- `simd` uses the `fearless_simd` kernels. Turn it off to build only the
  portable kernels.
- `parallel` enables Rayon for CPU decoding and encoding. To keep SIMD and
  run CPU encoding, decoding and batch preparation on the calling thread, set
  `default-features = false, features = ["simd"]` on the `j2k` dependency.
- `inline-wavelet` makes wavelet code faster on wasm32, for about 80 KB more
  after gzip. The single-threaded setup above leaves it out, so add it there if
  speed matters more than size. Other targets ignore it.

Cargo combines features across dependencies. If another crate enables
`j2k/parallel`, the whole build uses that feature. Enabling only
`j2k-native/parallel` leaves `j2k` on the calling thread.

GPU support is in the `j2k-cuda` and `j2k-metal` crates.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
