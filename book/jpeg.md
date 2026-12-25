# JPEG

`j2k-jpeg` is a standalone Rust JPEG codec with no C dependencies. Decoded
bytes match libjpeg-turbo with [one grayscale exception](#decode).

```bash
cargo add j2k-jpeg
```

Builds require `x86_64` or `aarch64`.

Each dimension can be 1–65,535 pixels within the memory budget. For
libjpeg-turbo compatibility, limit both dimensions to 65,500.

## Decode

```rust
use j2k_jpeg::{Decoder, PixelFormat};

let decoder = Decoder::new(&bytes)?;
let (width, height) = decoder.info().dimensions;
let stride = width as usize * 3;
let mut rgb = vec![0_u8; stride * height as usize];
let outcome = decoder.decode_into(&mut rgb, stride, PixelFormat::Rgb8)?;
```

Use `Decoder::inspect(&bytes)` to read dimensions, color space, sampling,
frame type (`SofKind`), bit depth, and restart interval before decoding.

| Source | Output |
| --- | --- |
| 8-bit | `Gray8`, `Rgb8`, or `Rgba8` |
| 12-bit | `Gray16`, `Rgb16`, or `Rgba16` with values from 0 to 4095 |
| Lossless | 8-bit layouts through 8-bit precision, 16-bit layouts above it |

For RGB input, `Gray8` can differ from libjpeg-turbo by one level because of
rounding. Grayscale and YCbCr input return the stored luma exactly.

- `decode_scaled_into` supports half, quarter, and eighth size. DCT images
  use reduced IDCTs and libjpeg-turbo chroma interpolation. Lossless images
  use point sampling.
- `decode_region_into` and `decode_region_scaled_into` read a rectangle.
  For 8-bit sequential input, entropy decoding starts at the nearest
  restart marker and covers the required MCU rows.
- `decode_rows` streams to a `RowSink`.
- For parallel tiles, use `decode_tiles_into`, `decode_tiles_scaled_into`, or
  `decode_tiles_region_scaled_into`.

### What it decodes

- 8-bit baseline JPEG and 8- or 12-bit extended and progressive DCT JPEG.
  Sequential frames can split components across scans.
- Grayscale, YCbCr, RGB, and Adobe CMYK and YCCK, at any sampling whose
  factors divide the largest factor.
- Lossless JPEG (SOF3) at every precision from 2 to 16 bits: predictors 1-7,
  point transforms, restart intervals, and split scans. Subsampled components
  are replicated, as libjpeg-turbo does, and samples keep their native range.

Color detection checks JFIF (YCbCr), then Adobe markers, then component IDs.
Unmarked three-component lossless frames are RGB. For lossless YCbCr, J2K
centers chroma at `2^(P-1)`. Libjpeg-turbo provides no reference conversion
for this mode.

Arithmetic coding, hierarchical JPEG, four-component lossless JPEG, and
sampling whose factors don't divide the largest factor return an error.

## Strict and lenient decoding

Strict decoding is the default. `JpegError::RecoveryRequired` means the
decoder would have to conceal missing data or cannot verify completeness.
Enable supported recoveries explicitly.

```rust
use j2k_jpeg::{DecodeOptions, Decoder, JpegView};

let options = DecodeOptions::default().with_strict(false);
let decoder = Decoder::from_view(JpegView::parse_with_options(&bytes, options)?)?;
```

- Fatal entropy, restart, and marker errors are errors either way. Optional
  metadata that doesn't affect samples is a warning.
- A missing EOI marker is accepted only when the image is verifiably
  complete: a progressive file without one needs every coefficient band of
  every component at its final approximation. A file that does end with EOI
  may stop its progressive script early.
- In a single-scan file, EOI follows the last MCU, after any `0xFF` fill
  bytes. APPn and COM segments there are metadata and are skipped. Other
  bytes there, or another marker in place of EOI, are extraneous data,
  which needs recovery. Lenient decoding accepts it with the
  `ExtraneousData` warning when the marker is EOI, a restart marker, an
  APPn or COM segment, or DNL, as libjpeg-turbo does. Any other marker there
  is an error either way. A file that ends there, with all its image data
  and no EOI, decodes with the `MissingEoi` warning under either policy. A
  region that ends above the last MCU row doesn't read that far.
- A lossless file coded in several scans follows the same rule after its
  last scan. Between two of its scans, bytes other than fill before the next
  marker, or a restart marker after the scan's last MCU, are extraneous data
  too.
- For progressive and split images with a known height, a stray Define
  Number of Lines (DNL) marker after scan data requires recovery. Lenient
  decoding keeps the frame height and reports `ExtraneousData`. A DNL with
  the wrong length, a second DNL at the same scan boundary, or a DNL after
  a new table definition is still an error. The frame header must specify
  a nonzero height.
- Lenient decoding never reduces precision.
- `DecodeOutcome::recovered`, `DecodedTile::recovered`, and
  `JpegBatchGroup::recovered()` say whether a recovery was used. Cosmetic
  warnings leave them false.
- Coefficient extraction and transcoding use the same policy.

A reserved Adobe APP14 transform makes color ambiguous. Strict decoding
returns `JpegError::AmbiguousColorTransform`. Lenient decoding assumes YCbCr
for three components or YCCK for four, marks the image recovered, and reports
`AdobeApp14Ambiguous`.

For three components with a known interpretation, use
`with_color_transform(ColorTransform::ForceRgb)` or `ForceYCbCr`. Either
policy then decodes without a color recovery.

## Batch decoding into tensors

`JpegBatchDecoder` decodes complete 8-bit JPEGs into dense RGB8 groups, one
per output size:

```rust
use j2k_jpeg::{BatchLayout, JpegBatchDecodeOptions, JpegBatchDecoder, JpegBatchInput};

let mut options = JpegBatchDecodeOptions::default();
options.layout = BatchLayout::Nhwc; // [N, H, W, 3]; the default is NCHW, [N, 3, H, W]
let mut decoder = JpegBatchDecoder::new(options);

let inputs: Vec<JpegBatchInput<'_>> = tiles.iter().map(|t| JpegBatchInput::new(t)).collect();
let result = decoder.decode(&inputs)?;
for error in result.errors() {
    eprintln!("{error}");
}
for group in result.groups() {
    let (width, height) = group.dimensions();
    let rgb = group.samples();
    let inputs_in_group = group.source_indices();
}
```

Set per-image options with `JpegBatchInput::new(bytes).with_options(...)`.
Keep the bytes alive until `decode` returns. Group order can vary. Within each
group, `source_indices`, `warnings`, and `recovered` follow tensor rows.

Unsupported, oversized, or implausible inputs fail by index before output
allocation. The decoder splits large groups to fit the output and worker
budgets. Allocation and scheduling failures end the call. Use
`JpegBatchSession` for caller-owned tile buffers.

## Encode

```rust
use j2k_jpeg::{encode_jpeg_baseline, JpegEncodeOptions, JpegSamples, JpegSubsampling};

let options = JpegEncodeOptions {
    quality: 85,
    subsampling: JpegSubsampling::Ybr420,
    ..JpegEncodeOptions::default() // quality 90, 4:2:2
};
let jpeg = encode_jpeg_baseline(JpegSamples::Rgb8 { data: &rgb, width, height }, options)?;
std::fs::write("image.jpg", &jpeg.data)?;
```

- `encode_jpeg_baseline` writes 8-bit baseline (SOF0) grayscale or YCbCr
  4:4:4, 4:2:2, or 4:2:0 with the standard Huffman tables.
- `encode_jpeg_baseline_optimized` writes the same frame with Huffman tables
  built from the image, as `cjpeg -optimize` does. Pixels are identical to
  `encode_jpeg_baseline`, and the tables and entropy-coded data match
  `jpegtran -optimize` byte for byte.
- `encode_jpeg_extended12` writes 12-bit extended sequential (SOF1), DICOM's
  12-bit lossy transfer syntax, from 12-bit gray or RGB samples
  (`JpegSamples12`). It always uses optimized tables, since the standard
  tables can't code 12-bit coefficients.
- `encode_jpeg_lossless` writes lossless (SOF3) at 2 to 16 bits from `Gray8`,
  `Gray16`, `Rgb8`, or `Rgb16` samples, with predictors 1-7 (1 is DICOM's
  SV1), point transforms, and restart intervals in rows. The output matches
  libjpeg-turbo's `cjpeg -lossless` byte for byte, and DCMTK's `dcmdjpeg`
  decodes it exactly.

```rust
use j2k_jpeg::{encode_jpeg_lossless, JpegLosslessEncodeOptions, JpegLosslessSamples};

let jpeg = encode_jpeg_lossless(
    JpegLosslessSamples::Gray16 { data: &ct, width, height },
    JpegLosslessEncodeOptions::new(12), // 12-bit precision, predictor 1
)?;
```

For DICOM, encapsulate the resulting JPEG codestream as pixel data.

## Lossless crops and coefficients

The `j2k_jpeg::transcode` module works on quantized DCT coefficients. It is
experimental and hidden from the API docs.

`lossless_crop` crops a baseline JPEG without re-encoding pixels.

```rust
use j2k_jpeg::transcode::{lossless_crop, LosslessCropOptions};
use j2k_jpeg::Rect;

let area = Rect { x: 1000, y: 700, w: 512, h: 512 };
let crop = lossless_crop(&bytes, area, LosslessCropOptions::default())?;
std::fs::write("crop.jpg", &crop.data)?;
```

The standalone JPEG retains JFIF or Adobe markers, component IDs, sampling,
and quantization tables. The crop starts at the preceding MCU corner and ends
at the requested far edges, clipped to the image. Use `crop.region` to locate
the exact pixels and `LosslessCropOptions::max_working_bytes` to cap memory.

For several windows, `extract_dct_windows` with
`DctExtractOptions::quantized_only()` uses restart markers to reach the first
window and reads a single baseline scan once. It retains only the requested
blocks. Progressive and multi-scan input require all coefficients.
`estimate_dct_windows` accounts for these before entropy decoding. Use
`extract_dct_blocks` for every block.

## TIFF and ICC helpers

`prepare_tiff_jpeg_tile` combines an abbreviated tile or strip with
`JPEGTables`. It can fill zero frame dimensions from the container.

Use `extract_icc_profile`, `insert_icc_profile`, and `set_icc_profile` for ICC
profiles split across APP2 segments. Your application applies the profile.

## GPU JPEG

`j2k-jpeg-cuda` and `j2k-jpeg-metal` decode to and encode from device buffers.
An explicit [GPU request](gpu.md) fails on unsupported input.

### CUDA

Enable [`cuda-runtime`](gpu.md#cuda) for CUDA. Otherwise requests return
`CudaUnavailable`.

- Decode: an explicit CUDA request decodes the full image to `Rgb8` for
  single-scan baseline or extended 8-bit YCbCr JPEG at 4:2:0, 4:2:2, or
  4:4:4. Region and scaled requests are errors. `Auto` never picks CUDA for
  JPEG decode; it decodes on the CPU.
- Baseline encode: `encode_jpeg_baseline_from_cuda_buffer` and its batch
  form take `Gray8` or `Rgb8` CUDA buffers and return a host `EncodedJpeg`.
- Lossless encode: `encode_jpeg_lossless_from_cuda_buffer` takes `Gray8`,
  `Gray16`, `Rgb8`, or `Rgb16` CUDA buffers and produces the same bytes as
  `encode_jpeg_lossless`.

### Metal

On macOS, explicit `BackendRequest::Metal` decodes match the CPU's supported
requests and output bytes, including regions and 1/2, 1/4, and 1/8 scaling.
Unsupported requests return `UnsupportedMetalRequest` before dispatch.

| JPEG | How Metal decodes it |
| --- | --- |
| 8-bit baseline or extended YCbCr 4:2:0 or 4:2:2 wider than 4 pixels; YCbCr or RGB 4:4:4 | Entirely on the GPU |
| Grayscale; other whole-ratio sampling; narrow 4:2:0 or 4:2:2; subsampled Adobe RGB; CMYK and YCCK | Entropy decoding on the CPU, the rest on the GPU |
| Progressive 8-bit; extended and progressive 12-bit; multi-scan sequential | Entropy decoding on the CPU, the rest on the GPU |
| Lossless at 2 to 16 bits | Difference decoding on the CPU, prediction and the rest on the GPU |

CPU entropy decoding dominates single DCT images, so split decoding runs at
about CPU speed. Lossless JPEG can take twice as long. Use the [split
route](../contributor-book/metal-jpeg-decoder.md) when output stays on the GPU
or to offload IDCT and color conversion.

`Auto` uses Metal only for full-image RGB batches of at least 16 tiles. Tiles
must be 4:2:0 or 4:2:2, at least 256 × 256, without restart markers, and share
dimensions, tables, and checkpoint count. Explicit Metal batches can mix JPEG
types. Incompatible tiles use the split route.

`encode_jpeg_baseline_from_metal_buffer` and its batch form encode `Gray8` or
`Rgb8` entirely on Metal. `encode_jpeg_lossless_from_metal_buffer` also
accepts `Gray16` and `Rgb16`. It uses the CPU encoder's lossless options and
produces identical bytes. Metal predicts and packs bits. The CPU builds the
Huffman table.

Both GPU backends group consecutive baseline tiles from one buffer into
submissions with at most 512 MiB of worst-case output. `MemoryCapExceeded`
means one tile exceeds the limit or earlier frames leave too little room for
the next tile.
