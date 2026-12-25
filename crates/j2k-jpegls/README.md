# J2K JPEG-LS

> Pure-Rust JPEG-LS decode and encode for [J2K](https://github.com/frames-sg/j2k)

[![Current Crates.io Version](https://img.shields.io/crates/v/j2k-jpegls.svg)](https://crates.io/crates/j2k-jpegls)
[![Documentation](https://docs.rs/j2k-jpegls/badge.svg)](https://docs.rs/j2k-jpegls)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

Pass a JPEG-LS codestream (ISO/IEC 14495-1, ITU-T T.87) or the encoded
frame from a DICOM file. Both lossless (`1.2.840.10008.1.2.4.80`) and
near-lossless (`1.2.840.10008.1.2.4.81`) transfer syntaxes are supported.

- Use 2–16 bits per sample and 1–255 components. Line- and sample-interleaved
  scans carry at most four components. Output is interleaved by pixel.
- Restart intervals and preset coding parameters work in both directions.
  The encoder checks its output by default. Tests compare bytes with
  CharLS on configurations both encoders support.
- Mapping tables, subsampling, point transforms, HP color transforms, and
  sides over 65,535 pixels return errors. Malformed or truncated input
  never returns a partial image.

See [`j2k-jpeg`](https://crates.io/crates/j2k-jpeg) for JPEG or
[`j2k`](https://crates.io/crates/j2k) for JPEG 2000.

## Usage

```rust
use j2k_jpegls::{encode_jpegls, Decoder, JpegLsEncodeOptions, JpegLsSamples};

let bytes = std::fs::read("image.jls")?;
let decoder = Decoder::new(&bytes)?;
let (width, height) = decoder.info().dimensions;
let image = decoder.decode()?;

let samples = JpegLsSamples::U16 { data: &pixels, width, height, components: 1 };
let encoded = encode_jpegls(samples, &JpegLsEncodeOptions::new(12).with_near(2))?;
std::fs::write("near-lossless.jls", &encoded.data)?;
```

## Feature flags

`j2k-jpegls` has no optional features.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
