# C API reference

`include/j2k.h` declares the C API. It decodes full images, regions and
reductions into caller-owned buffers, streams rows, reports color metadata,
and encodes to rate, size or quality targets. It also handles JPEG-LS and
DICOM RLE Lossless frames. A decoder can accept successive codestreams while
retaining its configuration. The `metal` feature adds full-image GPU decode.

`include/j2k.hpp` adds move-only C++17 ownership and `j2k::error` exceptions.
Both interfaces use the codec of the `j2k` crate they were built with.

## Functions

| Function | Purpose |
| --- | --- |
| `j2k_abi_version`, `j2k_version` | The ABI revision (`J2K_ABI_VERSION`) and the library version string. The string lives as long as the library; never free it. |
| `j2k_decoder_open`, `j2k_decoder_close` | Create and destroy a decoder for one encoded image. |
| `j2k_decoder_feed`, `j2k_decoder_transfer_syntax` | Move a decoder to a new codestream, keeping its threads, settings and limits, and report how the codestream it holds is coded. |
| `j2k_decoder_info`, `j2k_decoder_component_info` | Image size, component count, resolution levels, reference grid, and per-component precision, signedness and sampling. |
| `j2k_decoder_color_info`, `j2k_decoder_icc_profile` | The color specification decoding applies, and its ICC profile. |
| `j2k_decoder_completeness` | Which reductions of a codestream opened with `J2K_OPEN_PARTIAL` decode exactly. |
| `j2k_decoder_output_info`, `j2k_decoder_decode_into` | Plan and decode a full image, region or reduction (0 to 3) in native samples. |
| `j2k_decoder_output_info_native`, `j2k_decoder_decode_full_into` | Plan and decode a full image through the core whole-image route. |
| `j2k_decoder_metal_init`, `j2k_decoder_metal_decode_into` | Create a persistent Metal session and decode a full image on the GPU when built with the `metal` feature. |
| `j2k_decoder_row_info`, `j2k_decoder_decode_rows` | Stream the full image row by row through a callback. |
| `j2k_decoder_prepare_operations`, `j2k_decoder_plan_region`, `j2k_decoder_decode_region_into`, `j2k_decoder_set_operation_cache_limit` | Exact region operations: reductions 0 to 31, 8-bit sRGB output, memory limits and cancellation. |
| `j2k_cancellation_create`, `j2k_cancellation_cancel`, `j2k_cancellation_free` | Cancellation tokens for exact operations. |
| `j2k_encode_lossless`, `j2k_encode`, `j2k_buffer_free` | Encode interleaved samples, and free the encoded buffer. |
| `j2k_jpegls_inspect`, `j2k_jpegls_decode`, `j2k_jpegls_encode` | Read, decode and encode JPEG-LS (see [JPEG-LS](#jpeg-ls)). |
| `j2k_rle_decode`, `j2k_rle_encode` | Decode and encode DICOM RLE Lossless frames (see [DICOM RLE](#dicom-rle)). |

In C++, `j2k::decoder` has `info()`, `completeness()`, `component(index)`,
`color_info()`, `icc_profile()`, `output_info()`, `decode_into()`, `feed()`,
`transfer_syntax()`, `output_info_native()`, `decode_full_into()`, `row_info()`,
`decode_rows()`, `prepare_operations()`, `plan_region()`,
`decode_region_into()`, `set_operation_cache_limit()`, `metal_init()` and
`metal_decode_into()`.
`j2k::cancellation_token` has `cancel()` and `native_handle()`, and
`j2k::encode_lossless()` and `j2k::encode()` return a `std::vector<uint8_t>`.
`j2k::jpegls_inspect()` returns a `j2k_jpegls_info`, and
`j2k::jpegls_decode()`, `j2k::jpegls_encode()`, `j2k::rle_decode()` and
`j2k::rle_encode()` return a `std::vector<uint8_t>`.
`j2k::error::status()` gives the failing `j2k_status`.

## Persistent feed and transfer syntax

`j2k_decoder_feed` replaces the codestream a live decoder holds and keeps its
threads, settings, limits and Metal session. It applies the checks from
`j2k_decoder_open` and inspects the new headers before replacing state. A
failed feed leaves the previous codestream available. The decoder copies the
input, so you can release yours after the call. Feed accepts successive
independent images; it does not append or combine codestreams.

`j2k_decoder_transfer_syntax` reports how the held codestream is coded:
`J2K_SYNTAX_UNKNOWN` (0), `J2K_SYNTAX_JPEG2000_LOSSLESS` (1),
`J2K_SYNTAX_JPEG2000_LOSSY` (2), `J2K_SYNTAX_HT_JPEG2000_LOSSLESS` (3),
`J2K_SYNTAX_HT_JPEG2000_LOSSY` (4), or `J2K_SYNTAX_OTHER` (5) when this ABI
revision doesn't name the class. Check the returned status before reading the
value. It describes the compressed coding, not the decoded sample layout; use
`j2k_decoder_output_info` for that. C++ callers use `decoder::feed` and
`decoder::transfer_syntax`.

## Decoding

1. Initialize a `j2k_open_options` with `J2K_OPEN_OPTIONS_INIT`, or pass
   `NULL` for the defaults. `flags` can set `J2K_OPEN_LENIENT` (see
   [Lenient decoding](#lenient-decoding)) and `J2K_OPEN_PARTIAL` (see
   [Partial codestreams](#partial-codestreams)); `workers` picks the threads
   (see [Limits and threading](#limits-and-threading)).
2. Call `j2k_decoder_open` with a complete raw codestream, JP2 file or JPH
   file. With `J2K_OPEN_PARTIAL`, you may pass the start of one. Input that
   has neither a JP2/JPH signature box nor SOC and SIZ markers returns
   `J2K_INVALID_INPUT`. The decoder copies the input. Opening reads headers;
   it does not validate all pixel data or promise a particular output.
3. Read the image and component metadata you need.
4. Call `j2k_decoder_output_info` to prepare a request and learn its sample
   type, dimensions, channel count, significant bits and alpha.
5. Allocate a buffer and call `j2k_decoder_decode_into` with the same
   options. It checks the layout again, so step 4 is optional. To avoid
   holding the whole image, use `j2k_decoder_decode_rows` instead (see
   [Row streaming](#row-streaming)).
6. Call `j2k_decoder_close(&decoder, ...)`. It sets the handle to `NULL`, and
   closing a `NULL` handle succeeds. Never `free` a decoder handle.

The decoder keeps the plan for the latest request. Repeating that request
reuses the plan and the codec's CPU workspaces; a different request replaces
it.

## Output layout

Output is interleaved by pixel: gray, RGB or RGBA, with `J2K_U8`,
`J2K_U16_LE` (little-endian) or `J2K_I16_LE` (little-endian two's complement)
samples. Signed sources of 8 bits or fewer come back as `J2K_I16_LE`.
`precision` gives the significant bits: a 12-bit unsigned image keeps its
0-4095 range.

J2K applies the codestream's inverse transforms and the color interpretation
it supports. Native output adds no ICC conversion, display windowing,
normalization, orientation, resizing or alpha compositing, so an RGB layout
is not necessarily sRGB. `alpha` says whether alpha is straight or
premultiplied. Representations the decoder can't produce return
`J2K_UNSUPPORTED`.

`stride` is in bytes, also for 16-bit samples, and must be at least
`row_bytes`. The buffer must hold

```text
stride * (height - 1) + row_bytes
```

bytes; the last row needs no padding. Padding between rows and bytes past the
required length are left untouched. Mind alignment and byte order before
reading 16-bit samples through a wider pointer type.

## Core whole-image route

`j2k_decoder_output_info_native` derives a full-image, full-resolution layout
from headers, without batch planning. It accepts raw codestreams with one or
three unsigned components of equal 8- to 16-bit precision. Mixed component
sampling is upsampled onto the output grid.

JP2/JPH files, regions, reductions, signed components, mixed precision,
samples under 8 or over 16 bits, uniform component subsampling and other
channel counts return `J2K_UNSUPPORTED`. Use `j2k_decoder_output_info` for
those cases. On supported input, both functions report the same layout.

`j2k_decoder_decode_full_into` decodes such a request through the core
whole-image decoder, with the same stride contract as
`j2k_decoder_decode_into` and the same output bytes. It writes straight into
your buffer, so a failure partway through may leave some rows written; check
the status before using the result. C++ callers use
`decoder::output_info_native` and `decoder::decode_full_into`.

## Regions and reductions

An all-zero rectangle selects the full image. Any other rectangle is in
full-resolution image coordinates, must have a positive width and height,
and must lie inside the image.

`reduction` 0 to 3 drops that many wavelet resolution levels. A request
deeper than the image's levels fails; the library never resizes instead. A
reduced region covers the requested source rectangle, so odd coordinates can
add a pixel at the edge. The `x`, `y`, `width` and `height` that
`j2k_decoder_output_info` returns describe the covering rectangle at the
reduced resolution; allocate from them.

Coverage follows the image's position on the JPEG 2000 reference grid: a
reduction by `2^r` spans `ceil(x0 / 2^r)` to `ceil((x0 + width) / 2^r)`,
where `x0` is the image origin. `j2k_image_info` reports the origin
(`image_x0`, `image_y0`) and the tile grid (`tile_x0`, `tile_y0`,
`tile_width`, `tile_height`), so you can align regions with tiles.

When every component shares one sampling factor other than 1
(`j2k_decoder_component_info` reports `sampling_x` and `sampling_y`),
decodes write the grid those components lie on, which is smaller than the
image size `j2k_image_info` reports. A region covers the component samples
it holds: across, those from `ceil((x0 + x) / sampling_x)` up to
`ceil((x0 + x + width) / sampling_x)`, and likewise down. The output
rectangle is relative to the first component sample in the image: subtract
`ceil(x0 / sampling_x)` from horizontal sample indices and
`ceil(y0 / sampling_y)` from vertical indices. A region between two samples
returns `J2K_UNSUPPORTED`. `j2k_decoder_row_info` and `j2k_decoder_decode_rows`
deliver that grid's rows.

## Exact region operations

`j2k_decoder_plan_region` takes a `j2k_operation_options`
(`J2K_OPERATION_OPTIONS_INIT`) and fills a `j2k_region_plan`. `reduction` is
an exact level count from 0 to 31, bounded by the levels every component and
tile has; the plan reports that common `max_reduction`. It also reports the
source rectangle, the covered output rectangle in `output`, the
interpretation, the sample metadata and the exact byte lengths. A region that
has no samples at the requested reduction returns `J2K_UNSUPPORTED`. Geometry
follows the reference-grid rules above.

`interpretation` selects the output:

- `J2K_INTERPRETATION_NATIVE` keeps the native `U8`/`U16`/`I16` samples and
  their alpha association. The plan's `route` is `J2K_ROUTE_NATIVE_CPU`: the
  CPU picks how to decode when the operation runs, so a plan doesn't check
  the entropy-coded data or promise that scratch memory will fit.
- `J2K_INTERPRETATION_SRGB8` returns 8-bit gray, RGB or RGBA in sRGB with
  straight alpha, converting the supported ICC profiles (`route` is
  `J2K_ROUTE_REGION_PLANES`). Premultiplied color is un-premultiplied at the
  source precision before sYCC conversion and quantization. Premultiplied CIE
  Lab, and premultiplied subsampled or signed input other than 8-bit mapped
  samples without color conversion, return `J2K_UNSUPPORTED`.

Allocate from `plan.output` and call `j2k_decoder_decode_region_into` with
the same options and a byte stride. An error leaves the buffer unchanged. Its
optional `j2k_output_info` result reports the actual metadata and warnings;
sRGB warnings may only be known once the decode runs.

`j2k_decoder_prepare_operations` parses the image outside any operation's
limits. It is optional. The first native operation can prepare the image
under its working limit and cancellation token. It retains the result only
after success, so a cancelled call can be retried.

After preparation, the parsed image and compressed input do not count against
later working limits. Those limits cover derived plans, current codec output
and scratch. Controlled operations release plans retained by
`j2k_decoder_output_info`. A working limit is not an RSS limit and cannot
raise the codec's own ceiling.

Operation limits:

- `max_output_bytes`, when nonzero, bounds the caller's buffer span,
  including gaps between rows. It can't raise the decoder's `max_output_bytes`
  from `j2k_decoder_open`.
- `max_working_memory_bytes`, when nonzero, bounds the codec's working
  memory. sRGB operations also parse their source under the operation's
  limits and cancellation. Under a working limit, ICC conversion counts a
  bound on its color-management state. ICC conversion requires an XYZ
  connection space and a matrix/TRC or gray-TRC profile; other profiles
  return `J2K_UNSUPPORTED`.
- `cancellation` takes a token from `j2k_cancellation_create`. Cancel it with
  `j2k_cancellation_cancel`; the operation returns `J2K_CANCELLED`.
  Cancellation is permanent, so use a new token for later work. The
  operation clones the token before codec work. Only
  `j2k_cancellation_cancel` may run at the same time as calls that use the
  token; keep it alive throughout them. `j2k_cancellation_free` releases it
  and sets the handle to `NULL`. In C++, use the move-only
  `j2k::cancellation_token` and pass `native_handle()`. Calls on the decoder
  itself are still serialized.

`j2k_decoder_set_operation_cache_limit` bounds the derived plans kept between
operations; 0 disables that cache. The parsed image stays until the decoder
is closed. Controlled operations drop unused cached plans and run with
bounded memory, so an earlier request's admission decision never carries over
to a different operation.

## Row streaming

`j2k_decoder_decode_rows` decodes the full image at full resolution and calls
your `j2k_row_callback` once per row, in order. Rows have the layout
`j2k_decoder_row_info` reports, which matches what
`j2k_decoder_output_info` reports for the full image: the same channels,
sample type, precision, alpha and row bytes. `options` must be `NULL` or
select the full image at reduction 0; anything else returns
`J2K_UNSUPPORTED`.

The decoder packs at most `max_rows_per_stripe` output rows at once (0
selects 64). `max_output_bytes` can reduce that count. Both calls return
`J2K_RESOURCE_LIMIT` if one row exceeds it. An image too large for
`j2k_decoder_output_info` can still stream because the decoder needs no
full-image packed output buffer. Internal storage depends on the image.

- An image whose tiles don't span its width decodes each stripe as a region.
- Coding the header can't describe in advance, such as HTJ2K code blocks
  mixed with classic ones, makes the image decode whole before its rows are
  delivered. The `j2k` crate's `J2kDecoder::rows_decode_plan` reports which
  plan an image gets.

Rows keep native values for 8-bit unsigned samples and for 9- to 16-bit
samples, unsigned or signed. Other precisions (unsigned below 8 bits, signed
8 bits or fewer) return `J2K_UNSUPPORTED`; decode them with
`j2k_decoder_decode_into`.

A row pointer is valid only during its callback. Return 0 to continue or
nonzero to stop: the call then returns `J2K_STOPPED`, rows already delivered
stay delivered, and the decoder stays usable. The callback runs on the
calling thread or, for a decoder with its own threads, on one of those while
the call blocks. It is never called concurrently, must not unwind, and must
not call back into the same decoder: such a call, including
`j2k_decoder_close`, returns `J2K_INVALID_ARGUMENT` and changes nothing. Close
the decoder after `j2k_decoder_decode_rows` returns. On success, the optional `out` receives
the row layout and its warnings. The C++ `decoder::decode_rows` takes a
callable that returns `true` to continue, and returns the row layout, or
`std::nullopt` when the callable stopped the decode. If the callable throws,
the decode stops and the exception is rethrown after the call.

## Metal decode

Builds with the `metal` feature decode full images on the Metal GPU.
`j2k_decoder_metal_init` and `j2k_decoder_metal_decode_into` are exported in
every build; without the feature they return `J2K_UNSUPPORTED` and leave pixel
buffers untouched, so an application can link one ABI and check the call
status.

`j2k_decoder_metal_init` creates the decoder's persistent Metal session and
is idempotent. It returns `J2K_UNSUPPORTED` when Metal is unavailable on the
host. A successful `j2k_decoder_feed` keeps the session. Every
`j2k_decoder_metal_decode_into` call reuses that session.

`j2k_decoder_metal_decode_into` writes a full-resolution image to a
caller-owned strided buffer with the same span rules as
`j2k_decoder_decode_into`. The request must use reduction 0 and the core
whole-image route, which accepts raw codestreams only. `J2K_OPEN_LENIENT` and
`J2K_OPEN_PARTIAL` do not apply, and `j2k_decoder_metal_init` must succeed
first.

The call never falls back to the CPU. It downloads into an internal staging
buffer and copies rows only after success, so every failure leaves the
destination untouched.

C++ callers use `decoder::metal_init` and `decoder::metal_decode_into`. On
non-macOS hosts the feature builds, but initialization returns
`J2K_UNSUPPORTED`.

## Color specification

`j2k_decoder_color_info` describes the JP2/JPH color specification (COLR) box
that decoding applies: the first one in the file, as ISO/IEC 15444-1 I.5.3.3
directs. `specification` is one of:

- `J2K_COLOR_ENUMERATED`, with the `EnumCS` value in `value` (16 sRGB,
  17 greyscale, 18 sYCC);
- `J2K_COLOR_ICC`, with the profile length in `icc_profile_bytes`;
- `J2K_COLOR_UNKNOWN`, with the uninterpreted COLR method in `value`;
- `J2K_COLOR_NONE` for a raw codestream.

`specifications` counts every COLR box. Later boxes are kept in the file but
not applied; `has_icc_profile` in `j2k_image_info` covers all of them.
`j2k_decoder_icc_profile` copies the applied profile into a buffer of at
least `icc_profile_bytes` bytes. A shorter buffer returns
`J2K_BUFFER_TOO_SMALL` and is left untouched; an image without an applied
profile returns `J2K_INVALID_ARGUMENT`. Native output applies no ICC
conversion; sRGB operations convert the supported profiles.

## Encoding

`j2k_encode_lossless` encodes interleaved samples described by a
`j2k_encode_options` (`J2K_ENCODE_OPTIONS_INIT`): `width`, `height`,
`components`, and a `bit_depth` of 1 to 16. Samples of up to 8 bits take one
byte; deeper samples take two, little-endian. `flags` combines:

- `J2K_ENCODE_SIGNED`: two's-complement samples.
- `J2K_ENCODE_HTJ2K`: HTJ2K block coding instead of classic JPEG 2000.
- `J2K_ENCODE_FILE`: a JP2 file (JPH with HTJ2K) instead of a raw codestream.

The encoder decodes its result and compares it with the samples before
returning it. On success the library allocates the output; release it with
`j2k_buffer_free(data, length)` exactly once. On failure `*out` is `NULL` and
`*out_len` is 0. Encoding runs on the codec's shared CPU thread pool.

`j2k_encode` takes the same samples and options, a `j2k_encode_params`
(`J2K_ENCODE_PARAMS_INIT`; `NULL` encodes exactly like `j2k_encode_lossless`)
and an optional `j2k_encode_report`. Zero fields select defaults, except
`levels`, whose default `J2K_LEVELS_AUTO` the init macro sets. The fields map
onto the codec's encode options, and the codec checks every combination:

- `mode`: `J2K_MODE_LOSSLESS` (reversible 5/3) or `J2K_MODE_LOSSY`
  (irreversible 9/7). Three lossy components use the irreversible color
  transform. Three lossless components use the reversible one unless `flags`
  has `J2K_PARAMS_NO_COLOR_TRANSFORM`.
- `levels`: the maximum number of decompositions, or `J2K_LEVELS_AUTO`. The
  image and tile size can lower it.
- `progression`: `J2K_PROGRESSION_LRCP`, `_RLCP`, `_RPCL`, `_PCRL` or
  `_CPRL`.
- `tile_width`, `tile_height`: both 0 for a single tile.
  `tile_part_packets` caps the complete packets per tile-part (1 to 65535;
  0 means no limit).
- `markers`: any of `J2K_MARKER_SOP`, `_EPH`, `_TLM`, `_PLT`, `_PLM`, `_PPM`
  and `_PPT`.
- `quality_layers`: lossless layers, 1 to 32 (0 writes one).
- Lossy targets: `rate` gives the unit (`J2K_RATE_BITS_PER_PIXEL`,
  `J2K_RATE_BYTES` or `J2K_RATE_PSNR_DB`), and `targets` holds `target_count`
  ascending values: one target for the codestream, or 2 to 32 cumulative
  layer targets. Byte targets must be whole numbers. `qfactor` (1 to 100)
  selects HTJ2K's quality factor instead of a target.
- `icc_profile`, `icc_profile_len`: with `J2K_ENCODE_FILE`, the ICC profile
  for the COLR box. Without one, the file declares the enumerated color space
  the samples imply.

Invalid field values, and combinations the library can check itself, return
`J2K_INVALID_ARGUMENT`. Combinations the codec refuses, such as a Qfactor with
classic block coding or with a rate target, return `J2K_UNSUPPORTED`. A
target the encoder can't reach returns `J2K_ENCODE_FAILED`. On success the
report holds the codestream length (without the file wrapper), its bits per
image pixel, the PSNR when the encoder measured it (otherwise 0), and the
number of quality layers. Lossless output must reproduce the samples exactly.

## Lenient decoding

`J2K_OPEN_LENIENT` accepts the JP2/JPH metadata recoveries of the codec's
lenient mode: malformed trailing or optional boxes, and an undeclared alpha
channel. Codestream validation stays strict. A request that relies on a
recovery sets `J2K_WARNING_LENIENT_RECOVERY` in `j2k_output_info.warnings`,
as returned by `j2k_decoder_output_info`, `j2k_decoder_decode_rows` and
`j2k_decoder_decode_region_into`. A strict decoder rejects such input.

## Partial codestreams

`J2K_OPEN_PARTIAL` opens input that may be only the start of a codestream,
such as the bytes a progressive viewer has fetched so far. The main header
must be complete; a JP2 or JPH file may stop inside its codestream box.

`j2k_decoder_completeness` fills a `j2k_completeness`
(`J2K_COMPLETENESS_INIT`) by reading packet headers, without decoding
samples:

- `complete` is 1 when every packet of every tile is present.
- `has_exact_reduction` is 1 when `min_exact_reduction` holds a value.
- `min_exact_reduction` is the fewest resolution levels to drop for a decode
  of the whole image that reads only data that is present.

A decode at that reduction or deeper returns the same samples as the complete
file. A decode that needs data that isn't there returns `J2K_INCOMPLETE`;
missing data is never filled in. Open a new decoder once more input arrives.

A file can also lack packets although it ends with EOC. The report covers such
files, with or without `J2K_OPEN_PARTIAL`. Without the flag, a decode fails if
any tile has no packets.

## JPEG-LS

The JPEG-LS calls read ISO/IEC 14495-1 codestreams, as stored under the DICOM
JPEG-LS lossless (1.2.840.10008.1.2.4.80) and near-lossless
(1.2.840.10008.1.2.4.81) transfer syntaxes. They take the input for the
duration of the call and need no decoder handle.

`j2k_jpegls_inspect` fills a `j2k_jpegls_info` (`J2K_JPEGLS_INFO_INIT`) from
the headers: `width`, `height`, `components`, `bit_depth` (2 to 16), `near`
(0 for lossless), `interleave` (`J2K_JPEGLS_INTERLEAVE_NONE`, `_LINE` or
`_SAMPLE`, of the first scan) and `restart_interval` (lines, or 0 without
restart markers). `row_bytes` and `buffer_bytes` give the layout
`j2k_jpegls_decode` writes. Inspection walks every marker segment but doesn't
decode samples.

`j2k_jpegls_decode` writes interleaved samples, whatever the file's interleave
mode: one byte per sample up to 8 bits, two little-endian bytes above. Rows
are `stride` bytes apart; `stride` must be at least `row_bytes`, and the
buffer must hold `stride * (height - 1) + row_bytes` bytes. Only that span is
written. Your buffer is the only bound on the image size. On error the
buffer may hold part of the image.

`j2k_jpegls_encode` encodes samples in the same layout, described by a
`j2k_jpegls_encode_options` (`J2K_JPEGLS_ENCODE_OPTIONS_INIT`): `width` and
`height` (1 to 65535), `components` (1 to 255), `bit_depth` (2 to 16),
`near` (0 for lossless, at most 255 and half the largest sample value),
`interleave` (ignored for one component; line and sample interleaving take at
most four components) and `restart_interval` (1 to 65535 lines, or 0 for
none). The encoder decodes its result and checks it against the samples
before returning it. Release the output with `j2k_buffer_free`. Invalid
options, a sample length that doesn't match, or a sample above
`2^bit_depth - 1` return `J2K_INVALID_ARGUMENT`.

Decoding rejects mapping tables, subsampled components, point transforms, HP
color transforms and images wider or taller than 65535 with
`J2K_UNSUPPORTED`, and other frame types, such as baseline JPEG, the same way.

## DICOM RLE

Use `j2k_rle_decode` or `j2k_rle_encode` for one DICOM RLE Lossless frame
(transfer syntax 1.2.840.10008.1.2.5). Initialize `j2k_rle_layout` with
`J2K_RLE_LAYOUT_INIT` and fill it from the data set.

| Field | Values |
| --- | --- |
| `rows`, `columns`, `samples_per_pixel` | 1 to 65535 each |
| `bits_allocated` | 8, 16 or 32, little-endian |
| `planar_configuration` | 0 interleaves samples by pixel. 1 separates planes. |

The RLE frame always stores samples separately. Planar configuration applies
to native pixels. Use 0 for a pixel array or the data set's value when
replacing encapsulated Pixel Data. Both layouts coincide for one sample
per pixel. Unsupported bit widths or more than 15 segments
(`samples_per_pixel * bits_allocated / 8`) return `J2K_UNSUPPORTED`.

### RLE decoding

The decoder writes `rows * columns * samples_per_pixel * bits_allocated / 8`
bytes. A larger buffer is valid. On error the buffer may hold a partial frame.

Decoding is strict by default. Set `J2K_RLE_LENIENT` in `flags` to accept
two exceptions. The optional `j2k_rle_report` (`J2K_RLE_REPORT_INIT`) records
them.

- Extra data after segment rows sets bit `i` of `overlong_segments` for
  segment `i`.
- Nonzero unused offsets set `nonzero_unused_offsets` to 1.

Conformant input reports zeros. Short segments and all other violations
fail in both modes.

### RLE encoding

Output follows DICOM PS3.5 Annex G.3 and matches pydicom byte for byte.
Release it with `j2k_buffer_free`. Passing `J2K_RLE_LENIENT` returns
`J2K_INVALID_ARGUMENT`.

## Limits and threading

`max_input_bytes` and `max_output_bytes` in `j2k_open_options` default to
512 MiB each; nonzero values replace them. The input size is checked before
the input is read or copied. Before planning, a request is rejected with
`J2K_RESOURCE_LIMIT` if its area at the requested resolution exceeds the
output limit even at one byte per pixel, so forged image or tile dimensions
can't make planning expensive. The exact output length is checked before
decoding and before anything is written to your buffer.

These limits do not cap process or codec memory. J2K has separate allocation
and structure budgets, which a request can exceed after
`j2k_decoder_output_info` succeeds (see
[supported configurations](supported.md)). Decoding uses codec-owned memory
before copying to your buffer, so peak memory includes a second output copy.
The input copy is one allocation. Exhaustion in an infallible Rust or
dependency allocation, including that copy, aborts the process.

`workers` chooses where a decoder runs. 0 uses the codec's shared,
process-wide thread pool, sized to the host; set `RAYON_NUM_THREADS` before
the first decode to change its size. 1 to 64 gives the decoder its own pool
of exactly that many threads, started by `j2k_decoder_open` and stopped by
`j2k_decoder_close`; preparation, decoding and row streaming run there while
the call blocks. Higher values return `J2K_INVALID_ARGUMENT`.

Serialize all calls on one decoder, including metadata queries and close. A
decoder may move between threads, and different decoders may run together.
There is no global error state or process-wide lock. Only explicit
`j2k_decoder_metal_*` calls use the GPU.

## Errors

Every function that returns a `j2k_status` takes an optional `j2k_error`
that you own. On failure its `code` matches the returned status and
`message` holds NUL-terminated UTF-8; a successful call clears it. There is
no thread-local "last error".

| Status | Meaning |
| --- | --- |
| `J2K_OK` | Success. |
| `J2K_INVALID_ARGUMENT` | A null or out-of-range argument, unknown flag bits, a nonzero reserved field, or a combination the library rejects. |
| `J2K_ABI_MISMATCH` | A struct's header names another ABI revision or a smaller size than this library needs. |
| `J2K_INVALID_INPUT` | The input isn't in the expected format, or is malformed or truncated. |
| `J2K_UNSUPPORTED` | A valid request the library can't serve. |
| `J2K_BUFFER_TOO_SMALL` | The output buffer is shorter than required. |
| `J2K_RESOURCE_LIMIT` | A size or memory limit was exceeded. Exact byte counts aren't always available. |
| `J2K_ALLOCATION_FAILED` | An allocation or worker thread couldn't be created. |
| `J2K_INTERNAL_ERROR` | An internal check failed. The decoder is poisoned. |
| `J2K_PANIC` | A Rust panic was caught, or the decoder is poisoned. |
| `J2K_DECODE_FAILED` | The codec failed without a narrower classification; the message has its diagnostic. This alone doesn't prove the input is corrupt. |
| `J2K_STOPPED` | A row callback asked to stop. |
| `J2K_ENCODE_FAILED` | The encoder failed, for example on an unreachable target. |
| `J2K_CANCELLED` | A cancellation token stopped the operation. |
| `J2K_INCOMPLETE` | A decoder opened with `J2K_OPEN_PARTIAL` doesn't have the data this decode needs. More input, if the file was cut off, or a deeper reduction can succeed. |

Result structures are written only on success. Ordinary errors leave pixel
buffers unchanged because J2K decodes before copying samples.
`j2k_decoder_decode_full_into`, `j2k_jpegls_decode` and `j2k_rle_decode` are
the exception: they decode straight into your buffer, which may hold part of an
image after an error. `j2k_decoder_metal_decode_into` stages the GPU result
and leaves the destination untouched on every failure, including builds
without the `metal` feature.

After `J2K_PANIC` or `J2K_INTERNAL_ERROR`, discard any output and close the
decoder: every later call on it returns `J2K_PANIC`. A panic hook may still
write to stderr. Process aborts and invalid pointer accesses can't be caught.

Pointers must point to live, suitably aligned allocations of the stated size.
Output arguments must not overlap each other, inputs or decoder storage. The
library checks for null pointers, alignment and lengths, but that doesn't
make dangling or forged pointers safe.

## ABI compatibility

Initialize every versioned struct with its `*_INIT` macro. ABI 1 structs
start with a `j2k_header` holding their size and ABI revision. A struct
smaller than the library expects, or from another ABI revision, returns
`J2K_ABI_MISMATCH`. A larger ABI 1 struct is accepted: only the known prefix
is read or written, the rest is left untouched, and an output's header
reports the size written. Fields added later must be optional for older
libraries; behavior a caller depends on needs explicit version or capability
negotiation.

ABI 1 is the first C ABI revision. Its struct layouts, status values,
function signatures and ownership rules never change in place. A breaking
change gets a new ABI revision and migration notes.

## Static linking

To link the C ABI statically, define `J2K_STATIC` and link `lib/libj2k.a`
explicitly. `pkg-config --static --libs j2k` reports the archive's private
dependencies but also includes `-lj2k`; remove that entry so the linker
doesn't pick the shared library:

```sh
cc -DJ2K_STATIC app.c /path/to/package/lib/libj2k.a \
    $(pkg-config --cflags j2k) \
    $(pkg-config --static --libs-only-l j2k | sed 's/-lj2k//')
```

CMake consumers link the exported `J2K::j2k_static` target, which defines
`J2K_STATIC` and carries the archive's private link libraries.
