# Encoding

Encode interleaved samples on the CPU or pass a [GPU accelerator](gpu.md).
The result is a raw codestream. See [Containers](#containers) for JP2 and
JPH files or [Transcoding](transcoding.md) for JPEG input.

The default `parallel` feature lets CPU encodes use Rayon. Disable it on
`j2k` to keep encoding and round-trip validation on the calling thread, even
if another dependency enables `j2k-native/parallel`. Accelerators manage their
own threads.

## Lossless

```rust
use j2k::{encode_j2k_lossless, J2kBlockCodingMode, J2kLosslessEncodeOptions, J2kLosslessSamples};

let samples = J2kLosslessSamples::new(&rgb, width, height, 3, 8, false)?;
let options = J2kLosslessEncodeOptions::default()
    .with_block_coding_mode(J2kBlockCodingMode::HighThroughput)
    .with_max_decomposition_levels(Some(5));
let encoded = encode_j2k_lossless(samples, &options)?;
std::fs::write("image.j2c", &encoded.codestream)?;
```

Pack samples deeper than 8 bits in little-endian order, using the minimum
whole bytes per sample. For example, 9–16 bits take two bytes.

For interleaved input with three or four components, the default reversible
color transform applies to the first three. Disable it with
`with_reversible_transform(ReversibleTransform::None53)`. Lossy encoding
uses the irreversible color transform. Other component counts are coded
independently.

Use `encode_j2k_lossless_components` for separate sampling grids or
`encode_j2k_lossless_typed_components` for mixed precision or signedness.

### Decomposition levels

`j2k_lossless_decomposition_levels_for_options` reports the actual count.
Lossless and lossy encodes share these defaults.

LRCP (the default) and RLCP use one level. RPCL, PCRL and CPRL reduce the
shorter side to 64 samples or less. `with_max_decomposition_levels(Some(n))`
requests `n` levels in any progression.

The smallest tile limits the count, including partial edges and component
sampling. Images with a side shorter than 64 samples get no decomposition.

## Classic or HTJ2K

`J2kBlockCodingMode::Classic` (the default) writes Part 1 code blocks.
`HighThroughput` requires a Part 15 decoder. Both support the same layout
options. [Bit-depth limits](format-support.md) differ.

## Lossy

Lossy encoding uses the irreversible 9/7 wavelet. Omit the target to use
default quantization.

```rust
use j2k::{
    encode_j2k_lossy, J2kBlockCodingMode, J2kLossyEncodeOptions, J2kLossySamples,
    J2kRateTarget,
};

let samples = J2kLossySamples::new(&rgb, width, height, 3, 8, false)?;
let options = J2kLossyEncodeOptions::default()
    .with_block_coding_mode(J2kBlockCodingMode::HighThroughput)
    .with_rate_target(Some(J2kRateTarget::PsnrDb(42.0)));
let encoded = encode_j2k_lossy(samples, &options)?;
println!(
    "{} bytes, {:.2} bpp, PSNR {:?} dB",
    encoded.report.actual_bytes, encoded.report.actual_bits_per_pixel, encoded.report.psnr_db,
);
```

| Target | Meaning |
| --- | --- |
| `J2kRateTarget::Bytes(n)` | Total codestream bytes |
| `J2kRateTarget::BitsPerPixel(r)` | Codestream bits per image pixel |
| `J2kRateTarget::PsnrDb(db)` | Minimum decoded PSNR |
| `with_qfactor(Some(q))` | HTJ2K visual quality from 1 to 100, matching OpenHTJ2K quantization |

For progressive quality, pass up to 32 cumulative targets to
`with_quality_layers(vec![J2kQualityLayer::new(...), ...])`. Byte and
bits-per-pixel targets must never decrease across layers.

### How the target search works

The search varies one quantization scale. Each probe encodes the image
but can reuse the color and wavelet transforms.

- **Size or bit rate.** The search stops within 1% of the target or at the
  finest admissible scale if it fits. After `psnr_iteration_budget`
  bracketed probes (8 by default), it returns the closest result within
  the size allowance.
- **PSNR.** The search doubles the scale, bisects, then checks the final
  codestream against the minimum within `psnr_tolerance_db` (0.25 dB by
  default). It can miss a better scale if quality varies nonmonotonically.
- **Qfactor.** Use grayscale or unsubsampled RGB with at most 16 levels.
  Qfactor excludes rate targets, quality layers, regions of interest, and
  quantization profiles.

### Quantization profiles

`with_quantization_profile` scales the quantization step of each band, per
component. Each component's row has `1 + 3 * levels` weights for the levels
the encode actually uses: the final LL band, then HL, LH, and HH from the
coarsest level to the finest.

The encoder multiplies before rounding. An unrepresentable weighted
step is an error. With no profile or all weights equal to one, steps
can saturate. For 30-bit input with two guard bits, the nominal step
0.25 clips to 0.5. A weight of two fits, but weights near one can fail.

## Layout options

- `with_tile_size(Some((w, h)))` sets tile dimensions for both modes.
  Tiles need no alignment to wavelet, code-block, or precinct grids.
  For lossless encoding without ROI shifts, a high-contrast tile may
  exceed the declared precision. The encoder then retries with an extra
  guard bit for all tiles, up to seven guard bits.
- `with_progression` picks one of the five progression orders
  (`J2kProgressionOrder`).
- `with_marker_segments` adds TLM, PLT, PLM, PPM, PPT, SOP, or EPH markers
  (`J2kMarkerSegment`). TLM is checked against the tile-part lengths. PLM
  can store up to 255 bytes of packet lengths per tile-part. A length
  may take several bytes. If the encoder rejects a longer list, use PLT
  or limit the packets per tile-part.
- `with_tile_part_packet_limit` splits tiles into tile-parts.

`encode_j2k_lossless_with_roi_regions` and `encode_j2k_lossy_with_roi_regions`
encode rectangular regions of interest with the maxshift method. Each
`J2kRoiRegion` names a component, a rectangle in image pixels, and a shift;
all regions of one component must use the same shift.

## Checking the output

`J2kEncodeValidation::CpuRoundTrip` costs one full decode. This default
checks every lossless sample against the input. For lossy output it checks
geometry and fills `report.psnr_db`. A mismatch returns an error.

If you validate output yourself, use
`with_validation(J2kEncodeValidation::External)`. This skips the decode
and leaves lossy PSNR unset.

## Containers

`wrap_j2k_codestream` puts a codestream in a JP2 or JPH file:

```rust
use j2k::{wrap_j2k_codestream, J2kFileColorSpec, J2kFileWrapOptions};

let jph = wrap_j2k_codestream(&encoded.codestream, J2kFileWrapOptions::jph())?;
let jp2 = wrap_j2k_codestream(
    &classic_codestream,
    J2kFileWrapOptions::jp2().with_color(J2kFileColorSpec::IccProfile(&icc)),
)?;
```

Use JP2 for classic JPEG 2000 and JPH for HTJ2K. Other pairings fail.
`J2kFileColorSpec::Infer` selects an enumerated color space by default.

Use `with_color_specs` for multiple COLR boxes and `with_metadata` for
palettes, component mapping, and channel definitions. When rewrapping,
copy these with `J2kFileColorSpec::from_file_metadata` and
`J2kFileBoxMetadata::from_file_metadata`.

## Converting JPEG 2000 to HTJ2K

`recode_j2k_to_htj2k_lossless` turns a JPEG 2000 file or codestream into
lossless HTJ2K with identical pixels:

```rust
use j2k::{
    recode_j2k_to_htj2k_lossless, CompressedPayloadKind, J2kEncodeValidation,
    J2kProgressionOrder, J2kToHtj2kOptions,
};

let options = J2kToHtj2kOptions::new(
    CompressedPayloadKind::JphFile, // the default is a raw codestream
    J2kProgressionOrder::Rpcl,
    J2kEncodeValidation::CpuRoundTrip,
);
let recoded = recode_j2k_to_htj2k_lossless(&bytes, options)?;
println!("{:?}: {} bytes", recoded.report.mode, recoded.bytes.len());
```

`report.mode` says how it was done:

- `Passthrough`: the input already matched, so the bytes are copied.
- `CodestreamPreserving`: the HTJ2K codestream is copied into a new
  container.
- `CoefficientPreserving`: the code blocks are re-coded without decoding to
  pixels. This is used for reversible 5/3 gray and RGB images with unsigned 8-
  or 16-bit samples, subsampled ones included, and it keeps COLR, ICC, and
  CDEF metadata.
- `PixelPreserving`: anything else is decoded and re-encoded losslessly. This
  path drops palette, component-mapping, and channel-definition boxes,
  because it works on resolved pixels.

`J2kToHtj2kOptions::default().with_coefficient_only()` returns an error
instead of taking the pixel path.
