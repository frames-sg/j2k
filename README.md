<div align="center">
  <img src="docs/assets/favicon.svg" alt="The J2K logo" height="120"/>
  <br /><br />

[![Rust 1.97 or later](https://img.shields.io/badge/Rust-1.97%2B-ff4d00?style=flat-square&logo=rust&logoColor=white)](https://crates.io/crates/j2k)
[![License](https://img.shields.io/badge/License-MIT%2FApache--2.0-ff4d00?style=flat-square)](#license)
[![Current Crates.io Version](https://img.shields.io/crates/v/j2k.svg?style=flat-square&color=ff4d00)](https://crates.io/crates/j2k)
[![j2k-core downloads](https://img.shields.io/crates/d/j2k-core.svg?style=flat-square&color=ff4d00&label=downloads)](https://crates.io/crates/j2k-core)
[![Full validation](https://img.shields.io/github/actions/workflow/status/frames-sg/j2k/full-validation.yml?branch=main&label=CI&style=flat-square)](https://github.com/frames-sg/j2k/actions/workflows/full-validation.yml)
[![Documentation](https://img.shields.io/badge/docs-latest-ff4d00?style=flat-square)](https://docs.rs/j2k)

  <p><b>JPEG 2000 and HTJ2K for Rust, on the CPU, CUDA, and Metal.</b></p>
</div>

---

J2K reads and writes JPEG 2000 (Part 1) and HTJ2K (Part 15) in Rust. Use it
for raw codestreams, JP2 files, or JPH files on Linux, macOS, and Windows.
The CPU codecs require no external C library.

## Features

- Decode a full image, a region, a tile, or a lower resolution.
- Decode batches in parallel and group outputs by shape for NCHW or NHWC
  tensors.
- Encode losslessly or target a quality, file size, bit rate, or PSNR.
- Transcode JPEG from DCT coefficients or convert classic JPEG 2000 to
  HTJ2K losslessly when the input permits.
- Limit memory use and handle malformed input through typed errors.

See [format support](book/format-support.md) for precision limits and the
JP2-compatible subset of JPX. J2K does not implement general Part 2 extensions.

## Getting started

```bash
cargo add j2k
```

Decode a file to 8-bit gray, RGB, or RGBA.

```rust
use j2k::J2kDecoder;

let bytes = std::fs::read("image.jp2")?;
let mut decoder = J2kDecoder::new(&bytes)?;
let (width, height) = decoder.info().dimensions;

let image = decoder.decode_srgb8()?;
println!("{width}x{height}, {:?}, {} bytes", image.layout(), image.data().len());
```

<details>
<summary>
Decode a region at reduced resolution
</summary>
<br />

Request a 1024 × 1024 region in full-resolution coordinates and decode it at
quarter resolution. The plan gives you the output size and row stride.

```rust
use j2k::{J2kDecoder, J2kScratchPool, PixelFormat, Rect};

let mut decoder = J2kDecoder::new(&bytes)?;
let mut scratch = J2kScratchPool::new();

let area = Rect { x: 4096, y: 8192, w: 1024, h: 1024 }; // full-resolution pixels
let plan = decoder.region_decode_plan(PixelFormat::Rgb8, area, 2)?;
let mut pixels = vec![0_u8; plan.buffer_bytes];
decoder.decode_region_scaled_pow2_into(
    &mut scratch,
    &mut pixels,
    plan.row_bytes,
    PixelFormat::Rgb8,
    area,
    plan.reduction_levels,
)?;
```

See [Decoding](book/decoding.md) for 16-bit and native-depth output, batches,
memory limits, and cancellation.

</details>

<details>
<summary>
Encode lossless HTJ2K
</summary>
<br />

```rust
use j2k::{encode_j2k_lossless, J2kBlockCodingMode, J2kLosslessEncodeOptions, J2kLosslessSamples};

let samples = J2kLosslessSamples::new(&rgb, width, height, 3, 8, false)?;
let options = J2kLosslessEncodeOptions::default()
    .with_block_coding_mode(J2kBlockCodingMode::HighThroughput);
let encoded = encode_j2k_lossless(samples, &options)?;
std::fs::write("image.j2c", &encoded.codestream)?;
```

The encoder checks its output against the input by default. Use
`wrap_j2k_codestream` to put the raw codestream in JP2 or JPH. See
[Encoding](book/encoding.md) for lossy encoding and rate targets.

</details>

For a runnable example, try `cargo run -p j2k --example decode_generated`.
See the [J2K Book](book/README.md) for guides and [docs.rs](https://docs.rs/j2k)
for the Rust API.

## GPU backends

|                                 | CPU | CUDA | Metal |
| ------------------------------- | --- | ---- | ----- |
| JPEG 2000 and HTJ2K decode      | Yes | Yes  | Yes   |
| JPEG 2000 and HTJ2K encode      | Yes | Yes  | Yes   |
| JPEG decode and encode          | Yes | Yes  | Yes   |
| JPEG to HTJ2K transcode         | Yes | Yes  | Yes   |
| Platforms                       | Linux, macOS, Windows | Linux, NVIDIA driver | macOS |

Add `j2k-cuda` with `cuda-runtime` or use `j2k-metal`. The CPU parses the file.
The GPU reconstructs and writes the pixels, which can stay in device memory.
For classic JPEG 2000, Metal can split block decoding with CPU threads.

`BackendRequest::Auto` selects the GPU for workloads where it measured
faster with identical output. Explicit `Cuda` and `Metal` requests return an
error if the device cannot handle the job. See [GPU setup](book/gpu.md).

<details>
<summary>
Machine learning pipelines
</summary>
<br />

- [Python](crates/j2k-python/README.md) decodes single images, mixed JPEG
  and JPEG 2000 batches, regions, and selected wavelet bands into NumPy
  arrays or PyTorch tensors. CUDA can write into PyTorch-owned memory.
  Metal returns `mps` tensors.
- [Burn](book/machine-learning.md) accepts batches from CPU, CUDA, and Metal.
  [MPSGraph](book/machine-learning.md) consumes Metal buffers directly.
- `J2kDecoder::decode_wavelets` returns selected 5/3 or 9/7 coefficients
  without the inverse transform.

</details>

## Crates

| You want to                                    | Use                                                          |
| ---------------------------------------------- | ------------------------------------------------------------ |
| Read, write, or convert JPEG 2000 and HTJ2K    | `j2k`                                                        |
| Decode and encode on an NVIDIA GPU             | `j2k` + `j2k-cuda`                                           |
| Decode and encode on an Apple GPU              | `j2k` + `j2k-metal`                                          |
| Read or write regular JPEG                     | `j2k-jpeg`, plus `j2k-jpeg-cuda` or `j2k-jpeg-metal` for GPUs |
| Read or write JPEG-LS, as in DICOM             | `j2k-jpegls`                                                 |
| Convert JPEG to HTJ2K                          | `j2k-transcode`, plus `j2k-transcode-cuda` or `j2k-transcode-metal` |
| Feed decoded images to Burn or MPSGraph        | `j2k-ml`, `j2k-mpsgraph`                                     |
| Decompress TIFF tiles (Deflate, Zstd, LZW, PackBits) or DICOM RLE frames | `j2k-tilecodec` |
| Use J2K from Python, C, or C++                 | [`j2k` on PyPI](crates/j2k-python/README.md), [`j2k-c`](crates/j2k-c/README.md) (optional Metal decode) |
| Decode in the browser                          | [`@frames-sg/j2k` on npm](crates/j2k-js/README.md)           |
| Use J2K from the shell                         | [`j2k-cli`](crates/j2k-cli/README.md)                        |

See the [architecture chapter](contributor-book/architecture.md) for shared
crates and dependencies.

<details>
<summary>
Command line and image servers
</summary>
<br />

```bash
cargo install j2k-cli
j2k inspect image.jp2                                      # size, colour, depth, tiles, levels
j2k transcode input.jpg output.j2k --htj2k --lossless-53   # JPEG to HTJ2K
j2k decode -i image.jp2 -d 0,0,1024,1024 -r 2 -o tile.png  # opj_decompress options
```

When invoked as `opj_decompress`, the binary accepts the same decode
options directly. See [Serving IIIF images](book/iiif.md) for Cantaloupe
setup and supported options.

</details>

## Correctness

The [T.803 conformance results](book/conformance.md) cover 90 Part 1 and
70 HTJ2K cases. All 160 passed on the tested CPU, CUDA, and Metal builds.
The GPU builds ran some cases on the CPU.

The public Rust API is safe. Host code documents the safety requirements
of each `unsafe` block, including FFI, SIMD, and buffer access.

## How it compares

|                                                      | Language | GPU                         | License          |
| ---------------------------------------------------- | -------- | --------------------------- | ---------------- |
| **J2K**                                              | Rust     | CUDA and Metal              | MIT / Apache-2.0 |
| [OpenJPEG](https://github.com/uclouvain/openjpeg)    | C        | none                        | BSD-2-Clause     |
| [Grok](https://github.com/GrokImageCompression/grok) | C++      | closed-source plugin        | AGPL-3.0         |
| [Kakadu](https://kakadusoftware.com)                 | C++      | none                        | commercial       |
| [OpenJPH](https://github.com/aous72/OpenJPH)         | C++      | none                        | BSD-2-Clause     |
| NVIDIA nvJPEG2000                                    | C        | CUDA only                   | proprietary      |

J2K has no runtime dependency on the other codecs in this table.
See [Performance](book/performance.md) for measurements.

## Status

The [stable crates](book/stability.md) are `j2k`, `j2k-core`, `j2k-jpeg`,
and `j2k-tilecodec`. Before 1.0, patch releases preserve the public API.
Minor releases can introduce breaking changes with migration notes.

[Releases](https://github.com/frames-sg/j2k/releases) ·
[Changelog](CHANGELOG.md) ·
[Project website](https://frames-sg.com/j2k/rust-jpeg2000-codec/)

## Contributing

Read the [contributing guidelines](CONTRIBUTING.md) and
[code of conduct](CODE_OF_CONDUCT.md). The [contributor book](contributor-book/README.md)
covers development and releases. Report vulnerabilities through
[SECURITY.md](SECURITY.md).

## License

J2K is distributed under the terms of either the [MIT License](LICENSE-MIT) or
the [Apache License, Version 2.0](LICENSE-APACHE), at your option. Third-party
code and data that J2K includes or derives from are listed in
[NOTICES.md](NOTICES.md).
