# Performance

Compare CPU decoders, GPU batches, and region reads on the hosts listed below.
See [Reproducing these results](#reproducing-these-results) for commands.

Ratios are **competitor time ÷ J2K time**: above 1 means J2K is faster, below
1 means the competitor is.

## Summary

- On **Apple Silicon**, J2K led the classic JPEG 2000 and HTJ2K batch
  averages. OpenHTJ2K was slightly faster on CT slices with 18 threads.
  Single-threaded JPEG batch throughput beat libjpeg-turbo by 14 to 21%.
- On **x86**, J2K led on classic JPEG 2000. At 16 threads, OpenJPH and
  Grok beat J2K on 8-bit HTJ2K batches but trailed on the single mosaic.
  OpenJPH, Grok and OpenHTJ2K beat J2K on 16-bit HTJ2K batches.
  J2K's JPEG batch throughput beat libjpeg-turbo by 30 to 44% on one
  thread and 16 to 33% on 16 threads.
- For **regions**, J2K was 1.7 to 3.2 times as fast as Grok on HTJ2K and
  1.05 to 1.4 times as fast on classic JPEG 2000. OpenJPEG returned wrong
  pixels for partial HTJ2K regions and OpenHTJ2K for tiled windows.
  OpenJPH has no region API.
- J2K's CLI beat Kakadu's in all 16 cases.
- **Metal** decoded slide tiles about ten times faster in batches than
  one call per tile. **CUDA** results depend on output layout and readback.
  At 256 lossless HTJ2K tiles without readback, the surface API took
  41 ms, `CudaBatchDecoder` 53 ms and nvJPEG2000 64 ms.
  See [how `Auto` selects a backend](#how-auto-routing-thresholds-are-chosen).

## Machines

| Name | CPU | GPU | OS |
| --- | --- | --- | --- |
| mini | Apple M4, 10 cores (4 performance, 6 efficiency) | 10-core GPU | macOS |
| studio | Apple M5 Max, 18 cores | | macOS |
| cuda | AMD Ryzen 7 5800X3D, 8 cores, 16 threads (Zen 3, AVX2, no AVX-512) | NVIDIA GeForce RTX 4070 SUPER, 12 GiB | Ubuntu 24.04 under WSL2 |
| pro | Apple M4 Pro, 12 cores (8 performance, 4 efficiency), 48 GB | 16-core GPU | macOS |

## CPU decoding compared with other libraries

Measured 2026-11-02 on mini, studio, and cuda, except for the updated
[JPEG results on cuda](#batches-of-images).

| Library | Version | Build |
| --- | --- | --- |
| J2K | `3d253077` (mini, studio), `84b93cd9` (cuda) | `release` profile (fat LTO, one codegen unit), default target CPU |
| OpenJPEG | 2.5.4 | Upstream CMake `Release`, static |
| Grok | 20.4.24 | Upstream `Release` |
| OpenJPH | 0.33.0 | Upstream `Release`. It has AVX2 code for x86 but none for NEON, so the Macs run its generic C++. |
| OpenHTJ2K | 0.23.3 | Upstream default, `-march=native` |
| libjpeg-turbo | 3.2.1 | Upstream `Release` with SIMD. Accurate integer IDCT, fancy upsampling, RGB output. |
| Kakadu | 8.4.1 | Vendor binary (native arm64), command line only, studio only |

For the November runs, we linked every decoder except Kakadu into the
benchmark process. We loaded identical codestreams before timing and allocated
output buffers during timing. Each decoder wrote the output once. We checked
samples against J2K before timing, requiring equality for lossless and a
maximum difference of 3 for 9/7.

One image used the decoder's own threads. Larger batches split the same thread
budget across workers decoding one image each. We rotated the sets and
decoders across three fresh processes with 5–11 timed repeats each. Tables
report the median of process medians. The three ratios typically agreed within
1% on Macs and 2.5% on cuda.

No input was encoded by J2K. All use 5 decomposition levels (6 for the region
image), 64 x 64 code blocks, RPCL order, and one quality layer.

| Set | Images | Codings |
| --- | --- | --- |
| Main | Kodak (24 at 768 x 512), 32 H&E tiles (512 x 512), one 4096 x 2048 tissue mosaic | HTJ2K lossless and Qfactor 90, classic lossless and 2 bpp, each from two encoders; JPEG q90 at 4:2:0 and 4:4:4 |
| Slide tiles | 64 tissue tiles (512 x 512) from each of Camelyon17 patients 000, 040, and 080, and from Aperio CMU-1 | Scanner JPEG, Kakadu classic (CMU-1-JP2K), and the same tiles re-encoded as HTJ2K and classic |
| 16-bit medical | 58 CT slices (512 x 512, 12-bit), 2 radiographs (3733 x 3439), 4 mammograms (2394 x 3062, 12-bit), 64 MR slices (256 x 256, 16-bit), from IDC | Lossless HTJ2K and classic, Gray16 output |
| Region | One 16384 x 16384 tissue image (Camelyon17 patient 000) | HTJ2K lossless and q90, classic lossless and 2 bpp; each tiled (1024 x 1024 tiles, TLM), as one tile with 256 x 256 precincts (PLT), and untiled |

### Batches of images

Geometric mean of competitor time ÷ J2K time, at 1 thread (1T) and at all of
the host's threads (allT). "Classic" is JPEG 2000 Part 1.

Main set:

| Host | Format | OpenJPH 1T | OpenJPH allT | Grok 1T | Grok allT | OpenJPEG 1T | OpenJPEG allT | OpenHTJ2K 1T | OpenHTJ2K allT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mini (10T) | HTJ2K | 2.54× | 1.91× | 2.58× | 2.07× | 4.80× | 3.73× | 1.34× | 1.27× |
| mini (10T) | Classic | – | – | 1.44× | 1.36× | 1.60× | 1.53× | 1.39× | 1.29× |
| studio (18T) | HTJ2K | 2.51× | 1.80× | 2.57× | 2.12× | 4.99× | 4.02× | 1.36× | 1.21× |
| studio (18T) | Classic | – | – | 1.36× | 1.26× | 1.60× | 1.48× | 1.36× | 1.23× |
| cuda (16T) | HTJ2K | 1.05× | 0.82× | 1.17× | 0.96× | 3.14× | 2.38× | 1.18× | 1.21× |
| cuda (16T) | Classic | – | – | 1.19× | 1.06× | 1.27× | 1.26× | 1.24× | 1.15× |

Slide tiles:

| Host | Format | OpenJPH 1T | OpenJPH allT | Grok 1T | Grok allT | OpenJPEG 1T | OpenJPEG allT | OpenHTJ2K 1T | OpenHTJ2K allT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mini (10T) | HTJ2K | 2.02× | 1.68× | 2.06× | 1.78× | 5.17× | 3.81× | 1.36× | 1.25× |
| mini (10T) | Classic | – | – | 1.49× | 1.45× | 1.78× | 1.55× | 1.32× | 1.26× |
| studio (18T) | HTJ2K | 2.00× | 1.68× | 2.07× | 2.05× | 5.48× | 4.21× | 1.36× | 1.27× |
| studio (18T) | Classic | – | – | 1.30× | 1.29× | 1.81× | 1.52× | 1.28× | 1.24× |
| cuda (16T) | HTJ2K | 1.05× | 0.83× | 1.26× | 0.91× | 2.79× | 2.02× | 1.21× | 1.09× |
| cuda (16T) | Classic | – | – | 1.20× | 1.12× | 1.32× | 1.26× | 1.18× | 1.21× |

16-bit medical:

| Host | Format | OpenJPH 1T | OpenJPH allT | Grok 1T | Grok allT | OpenJPEG 1T | OpenJPEG allT | OpenHTJ2K 1T | OpenHTJ2K allT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mini (10T) | HTJ2K | 2.39× | 1.99× | 2.62× | 2.38× | 4.19× | 3.55× | 1.26× | 1.25× |
| mini (10T) | Classic | – | – | 1.47× | 1.41× | 1.52× | 1.46× | 1.44× | 1.38× |
| studio (18T) | HTJ2K | 2.44× | 1.93× | 2.71× | 2.49× | 4.43× | 3.81× | 1.29× | 1.22× |
| studio (18T) | Classic | – | – | 1.44× | 1.38× | 1.52× | 1.46× | 1.42× | 1.36× |
| cuda (16T) | HTJ2K | 0.69× | 0.74× | 0.81× | 0.86× | 2.27× | 2.05× | 0.66× | 0.73× |
| cuda (16T) | Classic | – | – | 1.20× | 1.11× | 1.27× | 1.21× | 1.32× | 1.24× |

On studio with 18 threads, OpenHTJ2K is slightly faster on the CT slices
(0.95 to 0.97).

JPEG against libjpeg-turbo, on batches from the main set and the slide tiles,
and on the 4096 x 2048 mosaic alone (neither library threads a single image):

| Host | Main 1T | Main allT | Slide tiles 1T | Slide tiles allT | Mosaic 1T |
|---|---:|---:|---:|---:|---:|
| mini (10T) | 1.15× | 1.06× | 1.14× | 1.05× | 1.09× |
| studio (18T) | 1.17× | 0.97× | 1.21× | 1.05× | 1.13× |
| cuda (16T) | 1.30× | 1.16× | 1.44× | 1.33× | 1.28× |

On the scanner JPEG tiles alone, the 1-thread ratios range from 1.00 to 1.30
on the Macs and from 1.28 to 1.57 on cuda.

On 2026-12-12 we reran `compare` on cuda's Ryzen 7 5800X3D with libjpeg-turbo
3.2.1. Each input had its own buffer. Both decoders reused output buffers and
workers. We checked RGB byte equality before timing batches with 1 or 16
workers and the mosaic with 1.

Criterion warmed up for 250 ms and took 15 samples per set, decoder, and
worker count in three fresh processes. Ratios divide libjpeg-turbo's median of
medians by J2K's. Columns show geometric means across sets.

### Reduced-size and grayscale JPEG output

We also timed two quality-90 JPEGs of the same 768 × 512 Kodak image
(`kodim05`) on one thread. Sampling differs. Scale applies to both axes, so
1/8 produces 96 × 64. Ratios above 1 favor J2K.

| Sampling | Output | Full | 1/2 | 1/4 | 1/8 |
|---|---|---:|---:|---:|---:|
| 4:2:0 | RGB | 1.24× | 1.26× | 1.25× | 1.38× |
| 4:2:0 | Gray | 1.26× | 1.28× | 1.29× | 1.41× |
| 4:4:4 | RGB | 1.30× | 1.20× | 1.24× | 1.38× |
| 4:4:4 | Gray | 1.25× | 1.25× | 1.27× | 1.34× |

These timings include output allocation. J2K constructs a decoder per call and
libjpeg-turbo reuses a handle. Ratios use the three-process method above. All
YCbCr inputs matched in RGB and gray. For [RGB sources](jpeg.md#decode), gray
output can differ by one level.

### One large image

The 4096 x 2048 mosaic, decoded with each library's own threading:

| Host | Format | OpenJPH 1T | OpenJPH allT | Grok 1T | Grok allT | OpenJPEG 1T | OpenJPEG allT | OpenHTJ2K 1T | OpenHTJ2K allT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mini (10T) | HTJ2K | 2.53× | 10.16× | 2.81× | 2.47× | 6.98× | 8.02× | 1.22× | 1.95× |
| mini (10T) | Classic | – | – | 1.40× | 1.60× | 1.83× | 2.19× | 1.37× | 1.53× |
| studio (18T) | HTJ2K | 2.56× | 15.14× | 2.92× | 2.44× | 7.35× | 9.63× | 1.26× | 2.90× |
| studio (18T) | Classic | – | – | 1.38× | 1.35× | 1.82× | 2.49× | 1.33× | 2.15× |
| cuda (16T) | HTJ2K | 1.09× | 4.20× | 1.17× | 1.58× | 3.88× | 4.07× | 1.10× | 2.02× |
| cuda (16T) | Classic | – | – | 1.19× | 1.15× | 1.38× | 1.72× | 1.23× | 1.67× |

OpenJPH can't use more than one thread on one image, which explains most of
its all-thread ratios.

### Regions and zoom

Requests on the 16384 x 16384 image, at seeded positions: a 1024 x 1024
window at full resolution and at 1/4 resolution, a 512 x 512 thumbnail of the
whole image, and 16 full-resolution windows decoded as a batch. Geometric
mean of Grok time ÷ J2K time:

| Host | HTJ2K, 1T | HTJ2K, allT | Classic, 1T | Classic, allT |
|---|---:|---:|---:|---:|
| mini | 3.20 | 2.19 | 1.38 | 1.32 |
| studio | 3.16 | 1.93 | 1.36 | 1.05 |
| cuda | 1.71 | 2.60 | 1.22 | 1.33 |

Grok is faster on classic thumbnails and on 1/4-resolution windows of the
tiled layout at full thread count (0.20 to 0.78; see [Where J2K is
behind](#where-j2k-is-behind)), and on full-resolution windows of the 2 bpp
classic precinct layout, mostly at 1 thread (0.80 to 0.97). Where OpenJPEG's
HTJ2K output is correct (whole-image thumbnails), it is 4 to 86 times slower
than J2K. Where OpenHTJ2K's output is correct, it is 3 to 42 times slower on
HTJ2K and 2 to 22 times slower on classic.

### Kakadu

Command line against command line on studio, with J2K at `70eaacaf`. Each run
reads a 4096 x 2048 RGB codestream, decodes it, and writes a 25 MB PPM,
timed by wall clock over 9 alternating rounds, process start-up included.
Times in ms.

| Set | `j2k` 1T | Kakadu 1T | `j2k` 18T | Kakadu 18T | Max difference from source, J2K / Kakadu |
|---|---:|---:|---:|---:|---|
| classic_2bpp_kdu | 159.3 | 209.9 | 21.4 | 36.4 | 47 / 46 |
| classic_2bpp_opj | 163.2 | 208.4 | 22.7 | 36.1 | 25 / 25 |
| classic_lossless_kdu | 684.0 | 977.4 | 64.7 | 68.9 | 0 / 0 |
| classic_lossless_opj | 685.4 | 978.0 | 63.8 | 68.9 | 0 / 0 |
| ht_lossless_kdu | 45.1 | 64.3 | 20.2 | 34.6 | 0 / 0 |
| ht_lossless_ojph | 44.5 | 65.1 | 19.1 | 36.3 | 0 / 0 |
| ht_q90_kdu | 38.3 | 47.2 | 17.8 | 32.8 | 38 / 38 |
| ht_q90_ojph | 39.6 | 48.8 | 17.6 | 33.5 | 37 / 37 |

### Correctness

| Decoder | Result |
|---|---|
| All, full image | Lossless 8- and 16-bit output matches J2K exactly. 9/7 output is within 2 (Grok) or 1 (others). JPEG RGB output matches libjpeg-turbo exactly. |
| OpenJPEG 2.5.4 | Wrong pixels on every partial HTJ2K region (off by 127 to 128), in all layouts; reproduced with `opj_decompress -d`. Classic regions and full HTJ2K images are correct. |
| OpenHTJ2K 0.23.3 and 0.23.4 | Wrong pixels on windows of tiled images (off by 255); reproduced with its own `region_decode_bench -verify`. Untiled and precinct layouts are correct. |
| OpenJPH 0.33.0 | No region API |
| J2K | The batch region API rejects reduced-resolution requests that span tiles; `J2kDecoder`, used here, handles them. |

## GPU decoding

### Metal: regions of large images

On 2026-10-28, pro decoded four 1024 px tiles at a time from an 18000 × 12000
RGB image. Metal used `MetalBatchDecoder` with GPU-resident output. CPU used
four parallel `decode_region_scaled_pow2_into` calls. Pixels matched. Times
are medians of seven samples in ms.

| Input | Level 0 Metal | Level 0 CPU | Level 1 Metal | Level 1 CPU | Level 2 Metal | Level 2 CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| large-ht.j2c (HTJ2K) | 18 | 26 | 10 | 25 | 9 | 22 |
| large.jp2 (classic) | 136 | 148 | 130 | 228 | 151 | 311 |
| large-plt.jp2 (classic, PLT) | 113 | 139 | 116 | 327 | 143 | 440 |

The same requests through `CpuBatchDecoder`, measured the next day, take 1
to 9% longer than the CPU tiles.

### Metal: subsampled slide tiles

On 2026-10-28, pro ran under heavy background load. Each sample decoded 32
classic 256 × 256 YCbCr tiles with half-width chroma from `JP2K-33003-1.svs`
and `JP2K-33003-2.svs` to GPU-resident RGB8. We compared one
`MetalBatchDecoder` command buffer per batch with one
`decode_request_to_device_with_session` call per tile. Times are medians of
eight samples in ms.

| Slide | Level 0 batch | Level 0 per image | Level 1 batch | Level 1 per image | Level 2 batch | Level 2 per image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JP2K-33003-1 | 12.9 | 173.7 | 19.2 | 288.3 | 29.5 | 391.6 |
| JP2K-33003-2 | 12.1 | 142.6 | 14.5 | 132.7 | 22.9 | 187.3 |

For at least eight distinct full-image classic RGB8 inputs with subsampling,
`MetalBatchDecoder` uses CPU block decoding and Metal reconstruction. A
CPU-only batch was faster on these inputs. The table shows median ms for eight
groups of 32 level-0 tiles on 2026-10-29.

| Slide | All on Metal | CPU block decoding + Metal | CPU batch |
| --- | ---: | ---: | ---: |
| JP2K-33003-1 | 12.63 | 7.35 | 5.95 |
| JP2K-33003-2 | 14.94 | 8.52 | 6.63 |

### CUDA: batches of slide tiles

Measured 2026-10-20 on cuda (driver 610.88). Inputs are the 32 largest
level-0 tissue frames of one whole-slide DICOM export: 512 x 512 RGB8,
lossless HTJ2K, RPCL, three decomposition levels, 64 x 64 code blocks. Larger
batches repeat the same 32 tiles. Each time covers parsing, upload, decode,
synchronization, and allocating and freeing the output; "+ readback" adds the
copy to pageable host memory. Median of three process medians of 31 samples,
in ms. Every output was checked.

| Images | Surface API | `CudaBatchDecoder` | nvJPEG2000 | Surface + readback | `CudaBatchDecoder` + readback | nvJPEG2000 + readback |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 5.21 | 6.98 | 9.80 | 8.29 | 10.54 | 13.32 |
| 64 | 10.54 | 13.09 | 18.01 | 20.08 | 24.62 | 28.77 |
| 128 | 20.41 | 25.92 | 35.11 | 41.07 | 46.54 | 55.67 |
| 256 | 41.05 | 53.02 | 63.93 | 81.59 | 92.94 | 106.70 |
| 1024 | 168.49 | 219.10 | 260.07 | 330.80 | 385.00 | 427.55 |

Both J2K APIs cost 0.16 to 0.22 ms per image from 32 to 1024 images.
`CudaBatchDecoder` is slower than the surface API because it also groups
images and writes dense NHWC output.

The nvJPEG2000 comparison has three limits. All inputs were lossless,
interleaved RGB8 may be slower than native planar output, and J2K planned on
16 host threads while one thread fed nvJPEG2000. Version 0.10.0.49 used ten
decode states on ten streams.

### CUDA to Burn

A local `j2k-ml` benchmark used the same host and inputs with NCHW output.
Both Burn columns include conversion from `U8` to `f32`, division by 255, and
device synchronization per iteration. Times are medians of three process
medians in ms.

| Tiles | `CudaBatchDecoder` alone | `CudaUploadBurnDecoder` | `CudaDirectBurnDecoder` | Upload ÷ direct |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 6.84 | 18.34 | 8.08 | 2.28× |
| 128 | 25.48 | 85.28 | 28.51 | 2.99× |
| 256 | 53.72 | 162.05 | 55.87 | 2.91× |

Decoding straight into Burn's memory adds 1 to 3 ms over the codec alone. No
speed result for `j2k-mpsgraph` has been published yet.

## How `Auto` routing thresholds are chosen

`BackendRequest::Auto` uses [built-in routing
tables](https://github.com/frames-sg/j2k/blob/main/xtask/routing-promotion-evidence.json).
A GPU workload qualifies only if output bytes match the CPU, the GPU is at
least 10% faster, and the 95% confidence intervals do not overlap. Other
workloads run on the CPU.

- Metal decode (2026-11-21 on mini, at commit `57779fc2`; RGB and gray crops
  of two photographs from OpenJPEG's test data, 256 x 256 to 2048 x 2048,
  encoded by OpenJPEG, OpenJPH, and Grok): 40 of 140 cells go to Metal.
  - Single images go to Metal only when large: lossless RGB8 from
    1024 x 1024, and lossy RGB8 and Gray8 HTJ2K at 2048 x 2048, where they
    were 13% to 50% faster. At 640 x 480 and below every kind took longer on
    Metal, and Part 1 Gray8 images took 1.9 to 9 times as long at every size.
  - Half-size decodes of RGB8 HTJ2K and Part 1 lossless images go to Metal
    from a 1024 x 1024 output (15% to 20% faster). Gray8 half-size decodes
    were never 10% faster, and region decodes stay on the CPU.
  - Batches of 16 copies of one RGB8 image go to Metal from 256 x 256, 19% to
    93% faster. Metal decodes the image once and hands out 16 surfaces that
    share it, while the CPU decodes it 16 times, so these rows mostly measure
    the repeats Metal skips. A Gray8 batch runs all 16 copies on the GPU from
    one plan: Part 1 lossless goes to Metal from 1024 x 1024 and HTJ2K at
    2048 x 2048 (11% to 71% faster), and Part 1 lossy never qualified.
- Metal encode (same run): lossless HTJ2K goes to Metal only for Gray8 and
  RGB8 images of exactly 2048 x 2048: 4.5 ms on the CPU against 3.7 ms on
  Metal for Gray8, and 10.4 ms against 7.3 ms for RGB8. RGB8 at 1024 x 1024
  took the same time on both, and smaller images took 1.7 to 4.4 times as
  long on Metal. Lossy encodes took 2.5 to 21 times as long on Metal in all
  14 cases, so `Auto` encodes them on the CPU.
- CUDA decode (2026-11-21 on cuda, at commit `57779fc2`; classic images from
  OpenJPEG's test data at 256 x 149, 640 x 480, and 2592 x 1944, and the
  T.803 HTJ2K and JPH files): 28 of 44 cells go to CUDA.
  - Single classic images go to CUDA only when large. At 2592 x 1944 a full
    decode was 44% to 78% faster. At 640 x 480 only RGB8 lossless qualified
    (11% faster); the other three took 17% to 134% longer on CUDA. Regions
    and half-size decodes go to CUDA from a 1296 x 972 output, except Gray8
    lossy, where both were slower.
  - Batches of 16 copies of one classic image were 77% to 87% faster on CUDA
    at every size measured: from 256 x 149 for RGB8 lossless and from
    640 x 480 for the rest. CUDA plans, uploads, and decodes all 16 copies in
    one batch, while the CPU decodes them one after another.
  - HTJ2K and JPH decodes of the T.803 inputs (640 x 480 and 768 x 512) were
    39% to 87% faster on CUDA.

  The classic cells cover raw codestreams without JP2 color handling.
- CUDA encode took 5 to 16 times as long as the CPU in all 14 cases measured
  in the same runs, so `Auto` encodes on the CPU.

Thresholds come from one host per backend (mini for Metal, cuda for CUDA).
Compare `BackendRequest::Cpu` with an explicit GPU request on your hardware.

## Where J2K is behind

- **x86 throughput.** Going from the M4 to the Ryzen at one thread, J2K gets
  2.7 times slower on HTJ2K and 3.9 times slower on 16-bit HTJ2K, while
  OpenJPH and Grok get only 1.1 to 1.7 times slower. Part of the gap is the
  default x86-64 target, which lacks FMA and other instructions our decode
  loops use. Building with `-C target-cpu=native` helps:

  | Image set | Default ÷ native time, 1 thread |
  |---|---:|
  | CT | 1.31× |
  | Radiographs | 1.46× |
  | Mammograms | 1.53× |
  | MR | 1.04× |
  | Camelyon17 tiles; CT classic | 1.02–1.04× |

  The rest of the 16-bit HTJ2K gap isn't understood yet.
- **Reduced-resolution regions of tiled images.** Thumbnails of the tiled
  layout take as long with all threads as with one, and HTJ2K 1/4-resolution
  windows get slower with more threads on studio and cuda (lossless on cuda:
  23 ms rising to 38 ms).
- **JPEG at high thread counts.** libjpeg-turbo ties J2K at 8 to 18 threads
  on the Macs. On cuda J2K led in all 18 batch comparisons. Its smallest
  lead was 7% on the 4:2:0 H&E tiles with 16 workers.

The x86 results cover one Zen 3 CPU under WSL2. We tested no Intel, native
Linux, or AVX-512 hosts. JPEG 2000 used RPCL, one layer, and 64 × 64 blocks.
Kodak was the only natural-image set. Kakadu ran only through its CLI.

## Reproducing these results

For the x86 JPEG comparison, put each set in a directory and match the batch
size to the image count. Run this 24-image Kodak example three times with
libjpeg-turbo 3.2.1 available to `pkg-config`.

```bash
J2K_BENCH_INPUTS=/path/to/kodak-jpegs J2K_BENCH_SKIP_REPO_INPUTS=1 \
J2K_BENCH_MATCHED_BATCH_ONLY=1 J2K_BENCH_BATCH_MIXED=1 \
J2K_BENCH_BATCH_DISTINCT_STORAGE=1 J2K_BENCH_VERIFY_OUTPUTS=1 \
J2K_BENCH_BATCH_SIZES=24 J2K_BENCH_BATCH_WORKERS=1,16 \
cargo bench -p j2k-jpeg --features bench-libjpeg-turbo,bench-internals \
  --bench compare -- '^decode_batch_rgb/' --sample-size 15 \
  --warm-up-time 0.25 --measurement-time 0.8 --noplot
```

For single images, set `J2K_BENCH_INPUTS` to each JPEG and run three times per
sampling ratio.

```bash
J2K_BENCH_INPUTS=/path/to/kodim05.jpg J2K_BENCH_SKIP_REPO_INPUTS=1 \
J2K_BENCH_VERIFY_OUTPUTS=1 cargo bench -p j2k-jpeg \
  --features bench-libjpeg-turbo,bench-internals --bench compare -- \
  '^(decode_rgb|decode_gray_from_color|wsi_scaled_(rgb|gray)_q[248])/(j2k|libjpeg-turbo)/' \
  --sample-size 15 --warm-up-time 0.25 --measurement-time 0.8 --noplot
```

For JPEG 2000, use the pinned OpenJPH and OpenHTJ2K builds and a release build
of Grok. Give all decoders the same thread budget.

```bash
scripts/prepare-openjph-reference.sh
scripts/prepare-openhtj2k-reference.sh
export J2K_OPENJPH_SOURCE_DIR="$PWD/target/reference/openjph-0.33.0"
export J2K_OPENJPH_LIB_DIR="$J2K_OPENJPH_SOURCE_DIR/build-reference/src/core"
export J2K_OPENHTJ2K_SOURCE_DIR="$PWD/target/t803/openhtj2k-v0.23.4"
export J2K_OPENHTJ2K_LIB_DIR="$J2K_OPENHTJ2K_SOURCE_DIR/build-reference"
export J2K_GROK_SOURCE=/path/to/grok J2K_GROK_ROOT=/path/to/grok/build/bin
cargo build --profile release-bench -p j2k-compare --bin jp2k_batch_compare

J2K_BATCH_COMPARE_THREADS=8 RAYON_NUM_THREADS=8 J2K_BATCH_COMPARE_REPEATS=11 \
  target/release-bench/jp2k_batch_compare <image-dir> <batch-size>
```

Set `J2K_BATCH_COMPARE_MAX_ABS_DIFF=0` for lossless sets. For regions of one
image, use `J2K_BATCH_COMPARE_VIEWPORT=<reduce>:<count>:<size>:<seed>`. The
repository links OpenJPEG 2.5.3 through `openjpeg-sys` and pins OpenHTJ2K
0.23.4. These measurements used upstream OpenJPEG 2.5.4 and OpenHTJ2K 0.23.3.

A full benchmark bundle, with external corpora and every comparator, becomes
a report with:

```bash
cargo run -p xtask --features adoption -- adoption-report --run-dir target/j2k-adoption-benchmark/full
```

See [Benchmarks](../contributor-book/benchmarks.md) for other workloads,
corpora, and environment variables.
