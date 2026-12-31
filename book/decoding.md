# Decoding

Reuse one `J2kDecoder` for multiple regions of a JP2 or JPH file or a raw
JPEG 2000 or HTJ2K codestream. It borrows the compressed bytes and keeps
the parsed headers. See [Format support](format-support.md) for limits.

## Full images

- For display, `decode_srgb8()` returns 8-bit gray, RGB, or straight-alpha
  RGBA. It handles palettes, sampling, channel definitions, sYCC, and
  supported ICC profiles.
- To supply your own buffer, use `decode_into(&mut out, stride, format)`.
  It writes the requested `PixelFormat` without ICC conversion.
- For more than four components or mixed sample types,
  `decode_native_components()` preserves each component's bit depth,
  signedness, and sampling.

```rust
use j2k::{J2kDecoder, PixelFormat};

let mut decoder = J2kDecoder::new(&bytes)?;
let (width, height) = decoder.info().dimensions;
let stride = width as usize * 3 * 2;
let mut pixels = vec![0_u8; stride * height as usize];
let outcome = decoder.decode_into(&mut pixels, stride, PixelFormat::Rgb16)?;
```

A decode that fails part-way can leave the first rows of your buffer written.
`J2kDecoder::inspect(&bytes)` reads the image's size, components, bit depth,
color space, and tiling without decoding.

If all components share the same subsampling, the output grid is smaller
than the image dimensions in `info()`. Specify regions in full-resolution
image coordinates. Use `reference_grid().reduced_region(region, levels)`
to predict the output rectangle. The outcome's `decoded` field gives the
actual rectangle in component coordinates. A region with no samples
returns an unsupported error.

For example, a region starting at reference-grid coordinate `x` with width
`w` covers columns `ceil(x / XRsiz)..ceil((x + w) / XRsiz)`. Apply the
same rule to rows with `YRsiz`, including the image origin (T.800 B.2).
This matches `opj_decompress -d`. A reduction covers the reduced samples
that overlap those columns and rows.

When components have different sampling, the decoder repeats each sample
on the output grid. If the image starts between samples, the first sample
extends to the left or top edge. The same rule applies after reduction.
For example, a 4:2:0 image starting at (1, 1) uses the chroma at (2, 2)
for its top-left pixel. To check lossless decoding, compare each component
at its sample positions before color conversion. The RGB bytes can differ
from `opj_decompress`, which uses zero for some missing chroma values and
rounds colors differently.

## Output sample conversion

CPU, CUDA, and Metal use the same conversions for supported 1–16-bit
sources. Sixteen-bit samples use native byte order. `PixelFormat` also
defines signed `GrayI16`, `RgbI16`, and `RgbaI16` layouts.

| Output | Conversion |
| --- | --- |
| `Gray8`, `Rgb8`, `Rgba8` | Scale the unsigned range to 0–255. Clamp negative values to zero. |
| `Gray16`, `Rgb16`, `Rgba16` | Scale unsigned sources up to 8 bits to 0–65535. Preserve 9–16-bit values and store signed samples in two's complement. |
| [Native batches](#batch-decoding) | Preserve sample values and signedness as `U8`, `U16`, or `I16`. |

Alpha from the file follows the same rules. Added alpha is opaque, using
the native maximum above 8 bits. Irreversible 9/7 and scalar-quantized 5/3
output round ties to even before the level shift.

## Regions and reduced resolutions

To decode a 1024 × 1024 region at quarter resolution, drop two levels.

```rust
use j2k::{J2kDecoder, J2kScratchPool, PixelFormat, Rect};

let mut decoder = J2kDecoder::new(&bytes)?;
let mut scratch = J2kScratchPool::new();

let area = Rect { x: 4096, y: 8192, w: 1024, h: 1024 }; // full-resolution pixels
let plan = decoder.region_decode_plan(PixelFormat::Rgb8, area, 2)?;
let mut pixels = vec![0_u8; plan.buffer_bytes];
decoder.decode_region_scaled_pow2_into(
    &mut scratch, &mut pixels, plan.row_bytes, PixelFormat::Rgb8, area, plan.reduction_levels,
)?;
```

Use full-resolution image coordinates. Dropping one level halves each
dimension. `region_decode_plan` reads headers without allocating pixels.
It reports the output rectangle, reduced image size, sample interpretation,
decode route, and required buffer size. Use `buffer_bytes` for packed rows
or `buffer_len(stride)` for padded rows.

The decoder reconstructs the wavelet samples the region needs. For some
subsampled images it reconstructs the intersecting tiles. Corrupt entropy
data or a memory limit can still cause the decode to fail.

- `max_reduction_levels()` is the deepest reduction every tile and component
  supports, including tile-level overrides. A deeper request is an error;
  reductions are never clamped.
- An invalid region, a region with no samples at the requested reduction, an
  unsupported output, and a resource limit are separate errors.
- `srgb8_region_decode_plan` and `decode_region_srgb8_at_reduction` give the
  `decode_srgb8` output for a region. The plain 8-bit formats accept ICC
  profiles equivalent to sRGB; other profiles need the sRGB calls, and
  unsupported profiles are errors.
- sRGB output un-premultiplies premultiplied color at source precision, after
  the palette and before color conversion. Premultiplied CIE Lab is rejected,
  and premultiplied input with subsampled or signed components is accepted
  only as 8-bit samples that need no color conversion. Other outputs keep the
  file's alpha association.
- `decode_scaled_into` and `decode_region_scaled_into` take a `Downscale`
  (`Half`, `Quarter`, `Eighth`) instead of a level count.

## Tiles

For TIFF or DICOM tiles stored as separate codestreams, `decode_tiles_into`
writes to your buffers and returns results in input order. The default
`parallel` feature lets it decode several tiles at once. With this feature
off, CPU decoding and batch preparation run on the calling thread even
when you request several workers.

```rust
use j2k::{decode_tiles_into, PixelFormat, TileBatchOptions, TileDecodeJob};

let stride = tile_width as usize * 3;
let mut outputs = vec![vec![0_u8; stride * tile_height as usize]; tiles.len()];
let mut jobs: Vec<TileDecodeJob<'_, '_>> = tiles.iter().zip(&mut outputs)
    .map(|(input, out)| TileDecodeJob { input, out, stride })
    .collect();
let outcomes = decode_tiles_into(&mut jobs, PixelFormat::Rgb8, TileBatchOptions::default())?;
```

Use `decode_tiles_region_into`, `decode_tiles_scaled_into`, or
`decode_tiles_region_scaled_into` for regions and reductions. For tiles
within one codestream, find the tile in `reference_grid()` or
`info().tile_layout` and decode its rectangle as a region.

The library limits concurrent decodes to about half of host memory.
Workers take the next tile as they finish. For repeated calls, two limits
matter.

- **Threads.** With `parallel` enabled, the library keeps up to four pools
  separate from global Rayon. Each defaults to one thread per core. Set
  `RAYON_NUM_THREADS` before the first batch to override that count.
  Additional concurrent batches start temporary workers. These batches
  and calls from inside Rayon use one thread per tile.
- **Buffers.** Concurrent calls use separate buffers. The library retains
  up to 256 MiB between calls, freeing the largest buffers first.
  `release_tile_batch_workspaces()` releases idle buffers.

For images too large for one buffer, `decode_rows_u8_bounded` and
`decode_rows_u16_bounded` hand rows to a `RowSink` a stripe at a time.
`rows_decode_plan()` says whether the rows will stream or the image's coding
forces a whole-image decode first. Above 24 bits a row decode is always a
whole-image decode.

## Batch decoding

`CpuBatchDecoder` decodes owned images and groups the results by shape into
dense tensors. It follows the same [thread settings](#tiles) as tile batches.

```rust
use j2k::{
    BatchDecodeOptions, BatchLayout, CpuBatchDecoder, CpuBatchSamples, DecodeRequest,
    Downscale, EncodedImage,
};

let mut options = BatchDecodeOptions::default();
options.layout = BatchLayout::Nhwc;
let mut decoder = CpuBatchDecoder::new(options);

let inputs = files // Vec<Arc<[u8]>>
    .into_iter()
    .map(|bytes| EncodedImage::new(bytes, DecodeRequest::Reduced { scale: Downscale::Half }))
    .collect();
let result = decoder.decode(inputs)?; // result.errors() lists failed inputs by index
for group in result.groups() {
    let info = group.info(); // dimensions, channels, precision, layout
    if let CpuBatchSamples::U8(samples) = group.samples() {
        // image i of the group came from input group.source_indices()[i]
    }
}
```

`BatchDecodeOptions` also sets `settings` (strict or lenient), `workers`, and
`max_working_memory_bytes`. Requests can be full, region, reduced, or region
and reduced. Output is gray, RGB, or RGBA as `U8`, `U16`, or `I16` samples,
in NCHW or NHWC, without padding.

For mixed sampling factors, the CPU replicates components onto the image
grid. With uniform subsampling, group dimensions and `decoded_rects()`
use the smaller component grid. Check
`PreparedImage::reference_grid().output_sampling`. Use component planes
for other component counts, mixed precision or signedness, or more than
16 bits.

Call `prepare` once and reuse the result with `decode_prepared`. To read
several regions of one image, prepare `EncodedImage::operation_source` and
pass a `PreparedImageOperation` per region and reduction to
`decode_operations`. Call `plan_operations` first for output shapes.

| | `CpuBatchDecoder` | `MetalBatchDecoder` | `CudaBatchDecoder` |
| --- | --- | --- | --- |
| `decode_operations` | Yes | Yes, and `submit_operations` | Yes, and `submit_operations` |
| Output limit and cancellation | Yes | Yes | Yes |
| Working-memory limit | Yes | No (`Unsupported`) | No (`Unsupported`) |
| Components with different sampling | Yes | Full-image RGB only | No |
| Components that all share one sampling other than 1 | Yes | Full-image gray only | No |

All three backends agree on geometry, samples, and grouping for supported
inputs. Explicit GPU requests return an error on unsupported input.
Cancellation stops new submissions during preparation and between groups.
Submitted GPU work finishes.

The Python `Decoder`, C operation API, and [Burn adapters](machine-learning.md)
also expose these operations.

## Multiprocessing

Prefer `spawn` or `forkserver` for Python workers. If you use `fork`, fork
before the first codec call or while all J2K and JPEG calls are idle.
The child creates its own CPU batch pools. Forking during a codec call can
leave the child waiting forever on a lock held by a vanished thread.

## Limits and cancellation

Every decode is limited to 512 MiB of working memory, so a hostile file
returns an error instead of exhausting memory. The code blocks and packets that
a file declares are limited too, over all its tiles, by the size of the file
and the image. A `J2kDecodeControl` sets tighter limits for one operation and
can cancel it:

```rust
use std::num::NonZeroUsize;
use j2k::{DecodeSettings, J2kCancellationToken, J2kDecodeControl, J2kDecoder};

let token = J2kCancellationToken::new(); // call token.cancel() from another thread
let mut control = J2kDecodeControl::default();
control.max_working_memory_bytes = NonZeroUsize::new(256 << 20);
control.max_output_bytes = Some(64 << 20);
control.cancellation = Some(token.clone());

let mut decoder = J2kDecoder::new_with_control(&bytes, DecodeSettings::default(), &control)?;
let image = decoder.decode_srgb8_with_control(&control)?;
```

A control applies only to the call you pass it to. The region calls have
`*_with_control` forms, and `J2kView::parse_with_control` and
`CpuBatchDecoder::prepare_with_control` take one too.

- Working memory counts parsed metadata, plans, scratch, and buffers the
  codec allocates, but not your compressed input, an existing prepared image,
  or your output buffer. It is not a process memory limit, and it can lower
  the 512 MiB ceiling but not raise it.
- The output limit covers the packed output span, row padding included.
- Under a working-memory limit, ICC conversion needs a matrix/TRC or gray-TRC
  profile with an XYZ connection space; other profiles are `Unsupported`.
- Cancellation is checked between markers, packets, code blocks, transform
  steps, and rows, so a cancellable decode runs its blocks and rows serially.
  It can't interrupt a submitted GPU command. A cancelled decode returns
  `J2kError::Cancelled`, can leave the start of your buffer written, and
  doesn't replay rows already delivered. A token stays cancelled; reuse the
  decoder with a new one.
- A decoder keeps one reduction's parsed image between region decodes;
  `set_preparation_cache_limit_bytes` bounds it and 0 turns it off.
  `CpuBatchDecoder::set_operation_cache_limit_bytes` does the same for
  operation plans.

## Strict and lenient parsing

`J2kDecoder::new` and `J2kView::parse` are strict: malformed metadata is an
error. To accept some damaged JP2 and JPH files, pass
`DecodeSettings::lenient()` to `J2kDecoder::new_with_settings` or
`J2kView::parse_with_settings`.

Lenient mode relaxes only metadata checks. It can ignore a malformed
top-level box after the header and codestream, a malformed child box after
`ihdr` and `colr`, or malformed optional `cdef` or `pclr` boxes (keeping an
earlier complete one), and it can infer one undeclared alpha component.
Codestream and entropy validation, bounds checks, and memory limits stay as
strict. In both modes, a tile without any packets is an error. A decode that
used one of these recoveries reports `J2kDecodeWarning::LenientMetadataRecovery`.

## Partial codestreams

To show a preview as data arrives, enable
`DecodeSettings::with_partial_codestream(true)`. The input must contain
the complete main header.

```rust
use j2k::{DecodeSettings, J2kDecoder, J2kScratchPool, PixelFormat, Rect};

let settings = DecodeSettings::strict().with_partial_codestream(true);
let mut decoder = J2kDecoder::new_with_settings(&bytes_so_far, settings)?;
if let Some(reduction) = decoder.codestream_completeness()?.min_exact_reduction() {
    let (width, height) = decoder.info().dimensions;
    let area = Rect { x: 0, y: 0, w: width, h: height };
    let plan = decoder.region_decode_plan(PixelFormat::Gray16, area, reduction)?;
    let mut pixels = vec![0_u8; plan.buffer_bytes];
    decoder.decode_region_scaled_pow2_into(
        &mut J2kScratchPool::new(), &mut pixels, plan.row_bytes, PixelFormat::Gray16,
        area, reduction,
    )?;
}
```

`codestream_completeness` reads packet headers without decoding samples.

- `min_exact_reduction` gives the fewest levels to drop to decode the
  whole image exactly. It returns `None` until every tile has its lowest
  resolution and `Some(0)` once all packets arrive. At this reduction or
  deeper, samples match a decode of the complete file at that resolution.
- `tile_min_exact_reduction` gives the same bound per tile. You can decode
  regions as their tiles arrive.
- `is_complete` means all packets are present. EOC may still be missing.

The report also covers codestreams that end with EOC but lack packets, and
works with any `DecodeSettings`. Tiles whose bound is not `Some(0)` are
incomplete. Empty packets count as present, including those with headers in
PPM or PPT. To decode the tiles a file does have, enable partial codestreams.

Missing data raises `J2kError::IncompleteCodestream` (`is_truncated()`).
For progressive delivery, RPCL and RLCP send resolutions first. LRCP
requires every quality layer of a resolution before it can be decoded.

Partial decodes run on the CPU and cannot use byte copying. Raw codestreams
and JP2/JPH prefixes are accepted. Boxes before the codestream must be
complete. Normal validation still applies to the container and complete
tile-parts.

## Wavelet coefficients

`decode_wavelets` returns the wavelet coefficients of the bands you select,
without running the inverse transform:

```rust
use j2k::{J2kDecoder, WaveletSelection};

let mut decoder = J2kDecoder::new(&bytes)?;
let selection = WaveletSelection {
    resolutions: vec![0], // the LL band only; empty lists select everything
    ..WaveletSelection::default()
};
let wavelets = decoder.decode_wavelets(&selection)?;
for band in wavelets.tiles.iter().flat_map(|t| &t.components).flat_map(|c| &c.bands) {
    // band.kind, band.rect, band.quantization_step, band.samples
}
```

- Reversible 5/3 bands are exact `WaveletSamples::I64`, which needs a
  codestream coded without quantization; irreversible 9/7 bands are
  dequantized `WaveletSamples::F32`. Classic and HTJ2K both work.
- The output keeps tile and component geometry, sampling, precision,
  signedness, the transform, whether a color transform applies, and each
  band's quantization step.
- Selecting tiles, components, resolutions, or orientations skips entropy
  decoding of everything else. Packets are still parsed, and coefficient
  storage is still allocated for the active tile.
- No inverse transform, color conversion, JP2 component mapping, or ICC is
  applied. This runs on the CPU only, with no incremental refinement.

## Copying compressed bytes

If the destination accepts the same format, copy the compressed bytes
directly. This can avoid decoding and re-encoding between DICOM and TIFF.

```rust
use j2k::{CompressedPayloadKind, CompressedTransferSyntax, J2kView};
use j2k::{PassthroughDecision, PassthroughRequirements};

let view = J2kView::parse(&bytes)?;
let wanted = PassthroughRequirements::new(
    CompressedTransferSyntax::HtJpeg2000Lossless,
    CompressedPayloadKind::Jpeg2000Codestream,
)
.with_dimensions((1024, 1024));
match view.passthrough_candidate().map(|c| c.evaluate(&wanted)) {
    Some(PassthroughDecision::Copy { bytes }) => { /* write `bytes` unchanged */ }
    _ => { /* decode and re-encode */ }
}
```

The candidate describes the format, container, size, components, bit depth,
and tile layout. A file read with a lenient recovery is never a candidate.
