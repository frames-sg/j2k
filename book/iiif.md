# Serving IIIF images

Use J2K to decode the region and resolution for an [IIIF Image API
3.0](https://iiif.io/api/image/3.0/) request. Your server handles resizing,
rotation, quality, and output encoding. For Cantaloupe, see
[setup](#cantaloupe).

## The image request

The image URL is
`{scheme}://{server}{/prefix}/{identifier}/{region}/{size}/{rotation}/{quality}.{format}`.
Apply the operations in URL order (Image API 3.0 §§2.1 and 4.6).

| Parameter | Done by | How |
| --- | --- | --- |
| region | J2K | `full`, `square`, `x,y,w,h` and `pct:x,y,w,h` all become one rectangle in image pixels, with `(0, 0)` at the top-left pixel, clipped to the image (§4.1). Pass it as the source region: `Rect { x, y, w, h }` in Rust, `x, y, width, height` in C, `region=(x, y, w, h)` in Python. |
| size | J2K, then the server | Work out the target width and height from the size form (§4.2). Decode the region at the deepest reduction whose output still covers the target ([below](#choosing-the-reduction)), then resize to the target on the server. |
| rotation | Server | Rotate the resized pixels, and mirror them for `!n`. |
| quality | Server | `color` and `default` keep the decoded sRGB samples; `gray` and `bitonal` convert them. |
| format | Server, or `j2k-jpeg` | Encode the result. For `jpg`, use `j2k_jpeg::encode_jpeg_baseline` in Rust or `j2k.encode_rgb(..., codec="jpeg")` in Python (RGB only). The C library has no JPEG encoder. |

The specification says to answer 400 (Bad Request) for a region of zero size
or wholly outside the image (§4.1), and for a size that needs upscaling
without `^` (§4.2).

### Choosing the reduction

Dropping `r` levels halves each axis `r` times. Choose the deepest supported
reduction that still covers both target dimensions, then resize.

The smallest decomposition count across all tiles and components sets the
maximum reduction. Tile-part COD and COC markers can lower it below the main
header's value. Stop when planning returns no samples.

| API | Maximum reduction | Output size before decoding |
| --- | --- | --- |
| Rust | `J2kDecoder::max_reduction_levels` | `srgb8_region_decode_plan(region, r).output_region` |
| C | `j2k_region_plan.max_reduction` | `j2k_decoder_plan_region` with `J2K_INTERPRETATION_SRGB8`, then `output.width` and `output.height` |
| Python | `inspect(data)["max_reduction"]` | `Decoder.plan_region(data, region=..., reduction=r, interpretation="srgb8")`, then `"width"` and `"height"` |

The plan includes any reduced sample that overlaps the region. The exact T.800
B.5 window uses `[ceil(x0 / 2^r), ceil(x1 / 2^r))` on each axis. Rust exposes
it as `J2kReferenceGrid::reduced_area`. For an origin of `(0, 0)` and a tile
aligned to an advertised scale factor, both windows give the IIIF tile size.

For display, request 8-bit sRGB. The decoder handles palettes, supported ICC
profiles, sYCC, and channel definitions. It returns gray, RGB, or RGBA with
straight alpha.

### Rust

```rust
use j2k::{J2kDecoder, J2kSrgb8Layout, Rect};
use j2k_jpeg::{encode_jpeg_baseline, JpegEncodeOptions, JpegSamples, JpegSubsampling};

/// The reduction and 8-bit sRGB pixels for an IIIF region (in image pixels,
/// already clipped) that will be resized to `target`.
fn decode_for_size(
    bytes: &[u8],
    region: Rect,
    target: (u32, u32),
) -> Result<(u8, j2k::J2kSrgb8Image), j2k::J2kError> {
    let mut decoder = J2kDecoder::new(bytes)?;
    let mut reduction = 0;
    for levels in 1..=decoder.max_reduction_levels()? {
        match decoder.srgb8_region_decode_plan(region, levels) {
            Ok(plan) if plan.output_region.w >= target.0 && plan.output_region.h >= target.1 => {
                reduction = levels;
            }
            _ => break,
        }
    }
    Ok((reduction, decoder.decode_region_srgb8_at_reduction(region, reduction)?))
}

/// Encode resized 8-bit gray or RGB pixels as a baseline JPEG.
fn jpeg(layout: J2kSrgb8Layout, data: &[u8], width: u32, height: u32) -> Option<Vec<u8>> {
    let (samples, subsampling) = match layout {
        J2kSrgb8Layout::Gray => (JpegSamples::Gray8 { data, width, height }, JpegSubsampling::Gray),
        J2kSrgb8Layout::Rgb => (JpegSamples::Rgb8 { data, width, height }, JpegSubsampling::Ybr420),
        _ => return None, // flatten RGBA onto a background first
    };
    let options = JpegEncodeOptions { quality: 80, subsampling, ..JpegEncodeOptions::default() };
    encode_jpeg_baseline(samples, options).ok().map(|encoded| encoded.data)
}
```

### C

```c
j2k_decoder *decoder = NULL;
j2k_error error;
j2k_operation_options request = J2K_OPERATION_OPTIONS_INIT;
j2k_region_plan plan = J2K_REGION_PLAN_INIT;
request.x = x; request.y = y; request.width = w; request.height = h;
request.interpretation = J2K_INTERPRETATION_SRGB8;
if (j2k_decoder_open(bytes, len, NULL, &decoder, &error) != J2K_OK) { /* ... */ }
if (j2k_decoder_plan_region(decoder, &request, &plan, &error) != J2K_OK) { /* ... */ }
uint32_t max_reduction = plan.max_reduction, reduction = 0;
for (uint32_t r = 1; r <= max_reduction; ++r) {
    j2k_region_plan reduced = J2K_REGION_PLAN_INIT;
    request.reduction = r;
    if (j2k_decoder_plan_region(decoder, &request, &reduced, &error) != J2K_OK ||
        reduced.output.width < target_w || reduced.output.height < target_h) break;
    reduction = r;
    plan = reduced;
}
request.reduction = reduction;
/* allocate plan.output.buffer_bytes, then: */
j2k_decoder_decode_region_into(decoder, &request, pixels, plan.output.buffer_bytes,
                               plan.output.row_bytes, NULL, &error);
```

`plan.output.channels` is 1, 3, or 4 interleaved 8-bit samples.

### Python

```python
import j2k

decoder = j2k.Decoder(layout="nhwc")
info = j2k.inspect(data)

def decode_for_size(data, region, target):
    reduction = 0
    for levels in range(1, info["max_reduction"] + 1):
        try:
            plan = decoder.plan_region(data, region=region, reduction=levels,
                                       interpretation="srgb8")
        except ValueError:  # no samples left at this reduction
            break
        if plan["width"] < target[0] or plan["height"] < target[1]:
            break
        reduction = levels
    pixels = decoder.decode_srgb8(data, region=region, reduction=reduction)
    return pixels.to_numpy()  # height x width x channels, uint8
```

`data` can be `bytes` or a read-only `mmap` of the file, which is read in
place.

### Command line

Run `opj_decompress -i image.jp2 -d x0,y0,x1,y1 -r <reduction> -o region.bmp`
or pass the same options to `j2k decode`. Output can be BMP, PNG, TIFF, or
PNM. For origin `(0, 0)`, `-d` takes `x,y,x+w,y+h`. The
[CLI](bindings.md#command-line) writes the T.800 window at the requested
reduction.

## info.json

Use J2K's header metadata for `width` and `height`. Section 5.2 also requires
`@context` (`http://iiif.io/api/image/3/context.json`), `id`, `type`
(`ImageService3`), `protocol` (`http://iiif.io/api/image`), and `profile`
(`level0`, `level1`, or `level2`).

| info.json | Rust | C | Python `inspect` |
| --- | --- | --- | --- |
| `width`, `height` | `J2kDecoder::inspect_reference_grid(bytes)?.image_size` | `j2k_image_info.width`, `.height` | `width`, `height` |
| `tiles[].width`, `.height` | `J2kReferenceGrid::tile_size` | `tile_width`, `tile_height` | `tile_width`, `tile_height` |
| `tiles[].scaleFactors` | `2^r` for `r` in `0..=max_reduction_levels()` | `2^r` up to `j2k_region_plan.max_reduction` | `2**r` up to `max_reduction` |
| `sizes` | The full image's plan at each `r` | The full image's plan at each `r` | `plan_region(data, reduction=r)` |

In Python:

```python
info = j2k.inspect(data)
decoder = j2k.Decoder()
reductions = range(info["max_reduction"] + 1)
sizes = []
for reduction in reversed(reductions):
    plan = decoder.plan_region(data, reduction=reduction)
    sizes.append({"width": plan["width"], "height": plan["height"]})
info_json = {
    "@context": "http://iiif.io/api/image/3/context.json",
    "id": identifier,
    "type": "ImageService3",
    "protocol": "http://iiif.io/api/image",
    "profile": "level1",
    "width": info["width"],
    "height": info["height"],
    "tiles": [{"width": info["tile_width"], "height": info["tile_height"],
               "scaleFactors": [2**reduction for reduction in reductions]}],
    "sizes": sizes,
}
```

Use `plan_region` for exact sizes. A nonzero origin can shift the reduced
grid.

`info.json` advertises request tiles, so the server can choose its own tile
size even for untiled images. Python's `inspect` reports image and tile-grid
origins, `tiles_x`, `tiles_y`, layers, progression order, and code-block size.
In Rust, call `J2kDecoder::inspect_coding_style` for the main header's coding
style.

## Cantaloupe

Cantaloupe's `OpenJpegProcessor` can invoke J2K through an `opj_decompress`
symlink. This configuration was checked against Cantaloupe revision
`f1845927c9d6` in `OpenJpegProcessor.java`, `CommandLocator.java`, `Key.java`,
and `cantaloupe.properties.sample`.

1. Install `j2k-cli` and link it under OpenJPEG's name in a directory of its
   own:

   ```bash
   mkdir -p /opt/j2k/bin
   ln -s "$(command -v j2k)" /opt/j2k/bin/opj_decompress
   ```

2. In `cantaloupe.properties`, select the processor for JPEG 2000 sources and
   point it at that directory:

   ```properties
   processor.selection_strategy = ManualSelectionStrategy
   processor.ManualSelectionStrategy.jp2 = OpenJpegProcessor
   OpenJpegProcessor.path_to_binaries = /opt/j2k/bin
   ```

   You can also give the full path to `opj_decompress` or leave the setting
   empty to search `PATH`.

Cantaloupe runs this command for each request.

```text
opj_decompress -quiet -i <source> [-d x0,y0,x1,y1] [-r n] -o <temp>/OpenJpegProcessor-<uuid>.bmp
```

- The BMP path links to `/dev/stdout`. J2K writes only image bytes there and
  sends diagnostics to stderr.
- Cantaloupe sets `-d` from the region and caps `-r` at the decomposition
  count it reads. It resizes, rotates, and encodes the response.
- Cantaloupe checks `opj_decompress -h` for a `vX.Y.Z` version and omits
  `-quiet` below 2.2. J2K reports no such version, so `-quiet` stays enabled.
- Cached files may lack extensions. J2K checks the signature. Cantaloupe
  treats `Unknown input file format` on stderr as a source-format error.
- Cantaloupe omits `-threads`. J2K uses `OPJ_NUM_THREADS` or defaults to one
  thread.

**Nonzero origins shift the requested region.** Cantaloupe supplies image
pixels to `-d`, but both J2K and OpenJPEG interpret them as reference-grid
coordinates and clip to the image.

`GrokProcessor` invokes `grk_decompress` with `-i`, `-d`, `-r`, and `-o`. Use
`OpenJpegProcessor` for J2K.

## Comparison with opj_decompress

We compared the command line with OpenJPEG 2.5.4's `opj_decompress` on 80
files: 17 generated (8- to 16-bit gray and RGB, signed and unsigned, tiled and
untiled, classic and HTJ2K, 5/3 and 9/7, quality layers, ICC, palette, JP2 and
JPH) and 63 from the repository's test fixtures, including images with
nonzero origins. Each file was decoded at every reduction, whole and in
regions (inside one tile, across a tile corner, at odd offsets, and starting
before the origin), to BMP and PNM, and at full resolution also to PNG and
TIFF, with the same arguments in Cantaloupe's order.

| Outcome | Cases |
| --- | --- |
| Identical samples | 2,006 |
| HTJ2K regions where OpenJPEG's region differs from its own whole-image decode, and J2K's matches the corresponding window of both tools' identical whole-image decodes | 662 |
| ICC profiles: Little CMS and J2K color management differ by at most one 8-bit step | 84 |
| Both tools fail (no samples left at a reduction, unsupported precision or components) | 60 |
| One tool fails | 36 |

J2K rejects depths above 16 bits, mixed sampling and a reduced palette image
that OpenJPEG writes. For mixed sampling OpenJPEG writes separate PNM files
or the first component as BMP. OpenJPEG fails at reduction 1 on a 6 × 6 image
with empty coarse levels.
