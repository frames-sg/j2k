# Getting started

## Install

Use Rust 1.97 or later. The CPU crate has no feature flags or C dependencies.

```bash
cargo add j2k
```

## Decode an image

`decode_srgb8` returns display-ready 8-bit gray, RGB, or RGBA pixels.

```rust
use j2k::J2kDecoder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read("image.jp2")?;
    let mut decoder = J2kDecoder::new(&bytes)?;
    let (width, height) = decoder.info().dimensions;

    let image = decoder.decode_srgb8()?;
    println!("{width}x{height}, {:?}, {} bytes", image.layout(), image.data().len());
    Ok(())
}
```

`J2kDecoder::new` accepts JP2, JPH, and raw JPEG 2000 or HTJ2K codestreams.
See [Decoding](decoding.md) for color handling, regions, and batches.

## Encode an image

Given interleaved 8-bit RGB bytes in `rgb`, write a lossless HTJ2K codestream.

```rust
use j2k::{encode_j2k_lossless, J2kBlockCodingMode, J2kLosslessEncodeOptions, J2kLosslessSamples};

let samples = J2kLosslessSamples::new(&rgb, width, height, 3, 8, false)?;
let options = J2kLosslessEncodeOptions::default()
    .with_block_coding_mode(J2kBlockCodingMode::HighThroughput);
let encoded = encode_j2k_lossless(samples, &options)?;
std::fs::write("image.j2c", &encoded.codestream)?;
```

By default, the encoder decodes the result and compares it with the input.
Use `wrap_j2k_codestream` for a JPH file. See [Encoding](encoding.md) for
lossy encoding, quality targets, and containers.

## Which crate do I need?

| You want to | Use |
| --- | --- |
| Read, write, or convert JPEG 2000 / HTJ2K | `j2k` |
| Decode or encode on an NVIDIA GPU | `j2k` + `j2k-cuda` with `cuda-runtime` |
| Decode or encode on an Apple GPU | `j2k` + `j2k-metal` |
| Read or write regular JPEG | `j2k-jpeg` |
| Read or write JPEG-LS, as in DICOM | `j2k-jpegls` |
| Decode batches of JPEGs into dense RGB8 tensors | `j2k_jpeg::JpegBatchDecoder` |
| Convert JPEG to HTJ2K | `j2k-transcode` (+ `j2k-transcode-cuda` or `j2k-transcode-metal`) |
| JPEG on the GPU | `j2k-jpeg-cuda` or `j2k-jpeg-metal` |
| Feed decoded images to Burn | `j2k-ml` |
| Feed decoded images to MPSGraph | `j2k-mpsgraph` |
| Feed pixels or wavelet bands to PyTorch or NumPy | The `j2k` Python package (`pip install j2k`) |
| Extract selected wavelet coefficients in Rust | `j2k::J2kDecoder::decode_wavelets` |
| Decompress Deflate, Zstd, LZW, or PackBits tiles (as in TIFF), or decode and encode DICOM RLE frames | `j2k-tilecodec` |
| Decode in the browser | The [`@frames-sg/j2k`](bindings.md#javascript) npm package |
| A command-line tool | `j2k-cli` |
| Decode or encode from C or C++ | [`j2k-c`](bindings.md#c-and-c), prebuilt or from source |

[API stability](stability.md) lists each crate's compatibility guarantees.

## Supported platforms

- The CPU codec runs on Linux, macOS, and Windows. `j2k-jpeg` and crates
  that depend on it require `x86_64` or `aarch64`.
- [CUDA](gpu.md#cuda) requires Linux, an NVIDIA driver, and compute
  capability 8.0 or newer for the prebuilt kernels. No toolkit is required.
- Metal requires macOS. On other platforms, the crates build and explicit
  Metal requests return an error.
- [Python](bindings.md#python) requires CPython 3.11 or later.
  [C and C++ packages](bindings.md#c-and-c) support Linux, macOS, and Windows.

## Runnable examples

These examples generate their own input.

```bash
cargo run -p j2k --example decode_generated
cargo run -p j2k-transcode --example jpeg_to_htj2k
cargo run -p j2k-metal --example decode_route_report   # macOS
```

See the [Rust API reference](https://docs.rs/j2k).
