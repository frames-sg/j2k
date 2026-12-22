# Changelog

Changes for the next release. Notes for published releases are on
[GitHub Releases](https://github.com/frames-sg/j2k/releases).

To add an entry, see [the changelog guide](contributor-book/documentation.md#changelog).

## Unreleased

### Upgrading

- **Breaking:** Rust callers that construct `j2k_native::EncodeOptions` with
  a struct literal must set the new `max_host_allocation_bytes` field. Use
  `None` for the default 512 MiB cap, or use `..Default::default()`.
- **Breaking:** Rust callers that construct `j2k_native::DecodeSettings`
  with a struct literal must set `partial_codestream`. Use `false` for
  complete inputs, or start from `DecodeSettings::strict()` or
  `DecodeSettings::lenient()`.
- **Breaking:** Rust code that exhaustively matches the rustdoc-hidden
  `j2k_jpeg::adapter::JpegFastPacketState` must handle the new
  `MalformedEntropy` and `NeedsRecovery` variants.

- **Output change:** lossless (reversible 5/3) decodes on the CPU, CUDA and
  Metal return whole numbers where a resolution is one sample wide or tall at
  an odd position, which can happen in images with a nonzero origin. That
  sample was halved to a fraction such as 169.5, which each decode route
  rounded its own way, so pixels could be one code value off.
  ([#332](https://github.com/frames-sg/j2k/pull/332),
  [#333](https://github.com/frames-sg/j2k/issues/333))

- The minimum supported Rust version is 1.97, down from 1.99. `j2k-types` and
  `j2k-codec-math` still build with Rust 1.96.
- Python wheels and command-line builds use libz-sys 1.1.33, whose bundled
  zlib fixes RUSTSEC-2026-0544. j2k calls only zlib's `inflate` and
  `deflate`, not the affected `gzprintf` and `gzwrite`.

### C and C++

- Metal decoding now distinguishes allocation failures, resource limits
  and invalid arguments from a short output buffer. A Metal setup failure
  reports `J2K_DECODE_FAILED` unless the backend is unavailable. Invalid
  DICOM RLE buffer arguments also return `J2K_INVALID_ARGUMENT`.

- With `J2K_OPEN_PARTIAL`, `j2k_decoder_feed` now accepts JP2 and JPH
  files cut off inside the codestream box, just as `j2k_decoder_open` does.

- Decode full images on the Apple GPU with the optional `metal` feature.
  `j2k_decoder_metal_init` creates one persistent Metal session per decoder
  and `j2k_decoder_metal_decode_into` reuses it, strictly without CPU
  fallback. Both symbols are exported in every build and return
  `J2K_UNSUPPORTED` when the feature is off; every failure leaves the output
  untouched. C++ adds `decoder::metal_init` and
  `decoder::metal_decode_into`.
- Build `libj2k_c.a` beside the shared library for consumers that link the C
  ABI statically. Binary packages ship the static archive as `lib/libj2k.a`
  alongside the versioned shared library, and the CMake package exports
  `J2K::j2k_static` with `J2K_STATIC` and the archive's private link
  libraries.
- Keep a decoder across codestreams with `j2k_decoder_feed`, which keeps its
  threads, settings, and limits and replaces the input only after the new
  headers pass inspection. Report the compressed transfer syntax with
  `j2k_decoder_transfer_syntax` (`J2K_SYNTAX_*`: `J2K_SYNTAX_UNKNOWN` = 0,
  `J2K_SYNTAX_JPEG2000_LOSSLESS` = 1, `J2K_SYNTAX_JPEG2000_LOSSY` = 2,
  `J2K_SYNTAX_HT_JPEG2000_LOSSLESS` = 3, `J2K_SYNTAX_HT_JPEG2000_LOSSY` = 4,
  or `J2K_SYNTAX_OTHER` = 5); callers must check the status before interpreting
  a `J2K_SYNTAX_*` output. C++ adds `decoder::feed` and
  `decoder::transfer_syntax`.
- Decode a full image through the core whole-image decoder with
  `j2k_decoder_output_info_native` and `j2k_decoder_decode_full_into`, which
  skip the batch engine's per-image planning for raw one- or
  three-component unsigned 8- to 16-bit images without uniform component
  subsampling (mixed sampling stays supported). The output samples and stride
  contract match `j2k_decoder_decode_into`. C++ adds
  `decoder::output_info_native` and `decoder::decode_full_into`.
- C and C++ whole-image batch, region, and row decodes now support JPEG 2000
  images whose components all share a subsampling factor. Output layouts
  report the component grid's dimensions and row size. Regions still use
  full-resolution image coordinates.

- Each GitHub release now has prebuilt C/C++ packages for Linux x86-64 and
  arm64 (glibc 2.28 or newer), macOS 11 or newer on Apple silicon, and
  Windows x86-64 (MSVC), each with a SHA-256 checksum, so C and C++ programs
  no longer need a Rust toolchain to build J2K. The Windows package holds
  `bin/j2k.dll` and its import library `lib/j2k.dll.lib`, and the
  quickstart covers downloading, checking and linking each one.
- `J2K_OPEN_PARTIAL` opens a codestream that may be cut off, and
  `j2k_decoder_completeness` reports which reductions decode exactly. A decode
  that needs missing data returns the new status `J2K_INCOMPLETE`.
- `j2k_jpegls_inspect`, `j2k_jpegls_decode` and `j2k_jpegls_encode` read and
  write JPEG-LS codestreams, and `j2k_rle_decode` and `j2k_rle_encode` DICOM
  RLE frames, with C++ wrappers in `j2k.hpp`. `J2K_RLE_LENIENT` accepts the
  non-conformant RLE frames some encoders write and reports what it accepted.

### Batch decoding

- Batch preparation now accepts partial JP2 and JPH codestream boxes when
  partial decoding is enabled. It validates tile transforms while building
  the plan under the caller’s memory and cancellation limits.

- CPU batch decodes (`decode_tiles_into` and the region and scaled
  variants, `CpuBatchDecoder`, and `JpegBatchSession`) now hand out images
  to workers as they finish earlier ones instead of splitting the batch into
  fixed chunks up front, so a slow image or a slow core no longer holds back
  the rest. Workers run on threads the library keeps between calls instead
  of threads spawned for every batch, and never on the global Rayon pool, so
  a batch called while that pool is busy still runs. A batch uses one thread
  per core, or `RAYON_NUM_THREADS` threads when that is set, which is also
  the default worker count. Output bytes and error reporting (the first
  failing image in input order) are unchanged.
- **Behavior change:** a batch called from inside a Rayon pool decodes each
  image on one thread, on threads of its own, so it can't deadlock with the
  pool it was called from. A one-image batch, which may decode in parallel,
  does that on the library's batch threads too instead of the global pool.
- Reusable JPEG 2000 decoder workspaces now also keep the sub-band
  coefficient storage and code-block records between images, so batches of
  similar tiles no longer allocate and zero them for every tile. The kept
  memory counts toward the decode's memory limit and is dropped first when
  a request would otherwise not fit.
- Concurrent `decode_tiles_into` calls each keep their own worker
  workspaces instead of the second call decoding with throwaway ones. Idle
  workspaces stay bounded by 256 MiB in total; above it the largest are
  released first.
- JPEG batch decodes (`decode_tiles_into` and `JpegBatchSession`) start
  their workers sooner: the work done on one thread for every image before
  decoding begins takes a third to two thirds of the time it did. With 16
  workers on an 8-core AMD Zen 3 CPU, batches of Kodak photos decode 2 to 5%
  faster and batches of whole-slide tiles up to 4% faster.
- JPEG batch decodes with several workers start them sooner: the calling
  thread now decodes as the first worker, and each worker wakes the next
  instead of the calling thread waking all of them first. With 8 to 16
  workers on a 12-core Apple M4 Pro, batches of whole-slide tiles decode 2
  to 5% faster and batches of Kodak photos about 2% faster.

- `decode_tiles_into` with the default worker count decodes batches of
  16-bit HTJ2K images such as 512×512 CT slices faster: the last images of
  a batch now decode on one thread each, as the others do, instead of in
  parallel on whole-image buffers. With 16 threads on an AMD Zen 3 CPU,
  batches of CT slices decode 7-9% faster, and 21-31% faster with glibc's
  default malloc settings; with 18 threads on an Apple M5 Max, 7-16%
  faster.

- `CpuBatchDecoder::decode_prepared` decodes each prepared image on its
  own instead of first decoding the code blocks of all the images of a
  group together, which was slower for every image measured. Batches of
  512×512 CT slices decode 1.3 times as fast on one thread and 3.7 to 5
  times as fast with 16 to 18 threads, and 256×256 MR slices 5 to 6 times
  as fast with 16 to 18 threads, on an AMD Zen 3 CPU and an Apple M5 Max.
  The `flattened_*`, `entropy_job_dispatches`,
  `cross_image_entropy_windows` and compressed-arena counters of
  `CpuBatchWorkspaceStats` now read 0.

- `CpuBatchDecoder` and `J2kDecoder::native_region_decode_plan` now accept
  images whose components all share one subsampling and decode them on that
  component grid. Group dimensions, decoded rectangles, and operation plans
  use the grid the decode writes; a region that holds no component sample
  returns an unsupported error.

### Decoding

- Full-image decoding can reuse the tile headers read to choose its output
  path. Metal can also share the headers across adjacent tile groups. The
  decoder releases the metadata at the end of the operation.

- Opening a decoder reads component and colour metadata directly from the
  parsed image. It no longer copies ICC profiles or palettes into a temporary
  inspection result.

- Python inspection and the OpenJPEG-compatible CLI reuse the parsed JPEG
  2000 header. The C region API keeps its sRGB decoder through planning and
  output validation so the same operation opens the image once.

- Lossless JPEG cropping reuses the parsed decoder for the requested
  coefficient window.

- JP2 and JPH inspection now rejects unsupported primary enumerated colour
  spaces that the decoder rejects. Secondary colour boxes remain available
  as metadata.

- Native region planning now reuses the pixel layout from open, avoiding a
  second copy of ICC metadata outside the working-memory limit. An empty
  wavelet level no longer causes a panic in debug builds.

- Opening a JPEG 2000 or HTJ2K image reuses its parsed header. A metadata
  query with `J2kDecoder::inspect` skips a copy of the component list.
- In lenient mode, `J2kView::parse_with_control` now reports a working-memory
  limit when recovered file metadata exceeds the budget.

- When a marker segment is shorter than its length field,
  `J2kDecoder::inspect` now returns `J2kError::CodestreamHeader` with the
  byte offset of the field. It previously reported an invalid JP2 box
  even for a raw codestream.

- Raw JPEG 2000 inspection now requires SIZ immediately after SOC, as
  decoding does. Raw input missing SIZ returns `Unsupported`. A JP2 payload
  missing SIZ still reports the missing marker.

- JP2 and JPH validation now recognizes a Part 15 declaration in CAP,
  even when every code block uses classic JPEG 2000 coding. A codestream
  with this declaration belongs in a JPH file.

- Repeated coding and quantization defaults in JPEG 2000 tile headers
  now take less time to process. The decoder checks every segment and
  copies only the final defaults to the components.

- JPEG 2000 images with no component overrides now open with fewer
  allocations. The decoder also skips sorting packed packet headers
  that are already in order.

- JPEG 2000 decoding now accepts a progression order change (POC) before
  the default coding style (COD) in the main header.

- The decoder now rejects PLM and PLT packet lengths above 4,294,967,295
  bytes. Previously, an oversized value could wrap to a smaller length
  and pass strict decoding.

- JPEG 2000 decoding now reads main-header packet lengths (PLM) with
  one byte count per tile-part, including lists split across segments.
  It still reads the four-byte counts written by earlier J2K encoders.
  The decoder stops at the first segment beyond the 256 allowed for
  each of PLM and PPM, and uses fewer allocations to read long lists.

- JPEG 2000 tile-part headers now reject coding and quantization fields
  that extend beyond the declared COD, COC, QCD or QCC segment. Previously,
  the decoder could read fields from the next segment.

- CUDA and Metal reject lossless JPEG 2000 images when the header cannot
  guarantee exact wavelet and color transforms on the GPU. Automatic
  selection uses the CPU for those images.

- Direct and referenced JPEG 2000 decode plans reject lossless images when
  the header cannot guarantee exact arithmetic in 32-bit floating point.
  Use the image decoder for these files. It can switch to integer arithmetic
  when a wavelet or color transform would lose precision.

- Large single-tile 8-bit grayscale images that use the CPU plane decoder
  can pack output as the final irreversible wavelet level is reconstructed,
  reducing full-image decode time without changing pixel values.

- CPU, CUDA and Metal region decoders now use the same smaller wavelet
  margins for JPEG 2000 and HTJ2K. They reconstruct fewer samples outside
  the crop and can skip damaged packets that the crop does not need.

- When a CPU batch returns `WorkerPanicked`, the session discards the
  affected worker's scratch state and can decode the next batch.

- For progressive and split JPEGs, a stray DNL marker after a scan now
  produces a recovery warning in lenient mode. Strict decoding returns
  `RecoveryRequired` instead of `InvalidMarker`.

- JPEG decoding and TIFF JPEG tile preparation now accept the full range
  of frame dimensions, up to 65,535 pixels per side. For compatibility
  with libjpeg-turbo, keep both sides at or below 65,500 pixels.

- Lossless JPEG inspection and decoding now report the minimum coded unit
  grid in samples. The JPEG-to-HTJ2K transcoder reports unsupported lossless
  JPEG input before estimating memory for DCT blocks.

- TIFF JPEG tile preparation now accepts empty quantization and Huffman
  table segments and rejects zero quantization values, as the decoder does.
  It checks the frame and the tables together in one pass over the header.

- TIFF JPEG tiles with fill bytes before the end marker now pass restart
  validation. Scan ranges exclude fill bytes before a marker or at the
  end of the input. For tiles with valid dimensions, preparation reads
  the compressed scan only when checking restart order, in a single pass.

- JPEG coefficient extraction now supports progressive and split sequential
  images with restart intervals and returns a restart index only for
  single-scan images. It rejects stray data after a restart-coded scan
  when strict decoding would reject it. Extracting dequantized blocks
  from progressive JPEGs is faster on x86-64 and Apple Silicon.

- JPEG restart indexes now accept comments and application metadata before
  the end marker, or a missing end marker after the last interval. They
  follow the view's strictness setting for stray restart and DNL markers,
  and report missing restarts at the same boundary as decoding.

- JPEG header readers now report a second start-of-image marker as
  `DuplicateMarker`. Decoding and inspection skip standalone TEM markers
  before the first scan, as they already do between scans.

- JPEG header inspection now rejects malformed tables and invalid first
  progressive scans. It counts scans correctly when markers have fill
  bytes. Both inspection and decoding report the first scan's restart
  interval even when it changes later.

- The JPEG decoder now rejects single-scan 12-bit sequential images that
  omit part of the spectrum or use successive approximation. It returns
  `InvalidScanParameters`, as it already does for 8-bit images.

- When decoding a sequential YCbCr JPEG to grayscale, the decoder can
  skip reconstructing both color channels. It still checks their encoded
  data for errors.

- Sequential JPEG decoding uses specialized paths for half, quarter and
  eighth size. On x86-64 it can also process dense scans in groups of
  blocks when decoding full-size regions.

- On x86-64, the JPEG decoder can process dense 8-bit 4:2:0 scans six
  blocks at a time when the image uses standard Huffman tables. Region
  decodes can also skip blocks in groups.

- The 8-bit progressive JPEG decoder keeps at most four rendered block
  rows per component. It still reads every scan, but renders only the
  rows needed for a region. Grayscale output from YCbCr skips chroma
  reconstruction.

- On x86-64 with AVX2, half-size and quarter-size JPEG decodes use
  vectorized inverse transforms for 8-bit images. The output matches
  the scalar decoder.

- JPEG decoding uses SIMD for RGBA output on x86-64 and Apple Silicon.
  On x86-64, cropped 4:2:0 images now convert directly to RGB without
  allocating temporary chroma rows.

- JPEG images with 4:1:1 chroma subsampling decode faster on x86-64 and
  Apple Silicon. Decoded pixels are unchanged.

- Images whose components all share one subsampling now decode to that
  component grid. Full and region outcomes report what was written, region
  coordinates map to the component samples they hold, and
  `J2kReferenceGrid::output_sampling` reports the sampling of that grid.

- A header that only the native parser reads now reports the image area as
  its size when every component shares one subsampling. It previously
  reported the smaller component grid and mapped regions onto it twice.

- Classic JPEG 2000 images decode faster on Apple Silicon by using the
  packed neighbor flags directly to look up coefficient sign contexts.

- CPU whole-image and streamed region decodes of lossless (reversible) JPEG
  2000 now return exact samples for streams whose quantization exponents let
  the wavelet or colour transform values grow past 2^24, such as corrupt or
  crafted files. Before, those values lost low bits and the result depended
  on the CPU's vector unit and decode route. Ordinary streams, including the
  16-bit T.803 `file7` files, keep the existing floating-point path.

- Large three-component full-resolution classic images below 4 coded bits
  per pixel stream on pools of 12 threads or more only from 0.8 bits per
  pixel. Before, a 3996 x 2160 image at 0.72 bits per pixel streamed on 12
  threads and decoded 3-4 times slower than on the planes, while a
  4096 x 2160 one at 0.94 decodes 26% faster streamed. Pools of 1 to 11
  threads and the 4-bit floor are unchanged.

- Single-component 1- to 16-bit grayscale CPU decodes now fuse the finest
  IDWT level directly into native sample packing, avoiding intermediate
  full-plane `f32` materialization and redundant zero-fill touches.
  ([#346](https://github.com/frames-sg/j2k/issues/346))
- Fused last-level CPU IDWT now applies when `width * height` is not a
  multiple of `SIMD_WIDTH` (8), reserving at most 7 floats of tail padding
  in component-layout coefficient buffers instead of falling back to staged
  plane storage. ([#346](https://github.com/frames-sg/j2k/issues/346))

- A final tile part with `Psot = 0` now ends at the EOC marker, as T.800
  specifies. Before, the decoder read EOC and any bytes after it, such as the
  padding at the end of a DICOM frame, as packet data.
- Region decodes into a tightly packed RGB8 buffer now decode the tiles the
  region covers in parallel under `CpuDecodeParallelism::Auto`. On a
  16384 x 16384 image in 1024 x 1024 tiles with 18 threads, a 1024 x 1024
  window at 1/4 resolution decodes 7 to 8 times faster for HTJ2K and about
  twice as fast for classic JPEG 2000, and a thumbnail of the whole image 4
  times faster for HTJ2K and 12 times for classic. Decoded bytes are
  unchanged.
- JPEG decoding is faster on x86-64 CPUs with AVX2: about 4-5% for 4:2:0
  images and 1-3% for other layouts, measured single-threaded on an AMD Zen 3
  CPU. 4:2:0 chroma upsampling and color conversion now run in one pass.
- JPEG decoding is faster on AArch64: the NEON inverse DCT now works in
  16-bit lanes with widening multiply-accumulates. Single-threaded on an
  Apple M5 Max, 4:2:0 images decode 6% faster on a Super core and 8% faster
  on a Performance core, 4:4:4 images 9% and 13%. Decoded pixels are
  unchanged.

- JPEG: grayscale JPEGs decode the same whatever sampling factors their frame
  header declares, as libjpeg-turbo decodes them. Such files used to fail or
  decode to wrong pixels. `Info::sampling` and `Info::mcu_geometry` of a
  single-component frame now report 1x1 sampling, the geometry it decodes
  with, instead of the declared factors.

- JPEG: a 12-bit or lossless scan that lists a component twice is rejected,
  as libjpeg-turbo rejects it.

- Explicit Metal JPEG decodes of damaged 4:2:0, 4:2:2 and 4:4:4 files now
  succeed or fail exactly as CPU decode does, including regions that stop
  before the damage.

- **Behavior change:** JPEG: bytes other than `0xFF` fill between a scan's
  last MCU and EOI, or another marker in place of EOI, are extraneous data.
  Strict decoding, the default, returns `JpegError::RecoveryRequired`; lenient
  decoding decodes the image with the new `Warning::ExtraneousData` and marks
  it recovered when the marker is EOI, a restart marker, APPn, COM or DNL, and
  any other marker is an error. APPn and COM segments straight after the last
  MCU are metadata: they are skipped without a warning under both policies,
  and what follows them is judged the same way. CPU, Metal and CUDA decodes
  judge it the same way wherever it lies. Before, such bytes were ignored,
  and a marker other than EOI was an error under both policies when it lay
  within a few bytes of the last MCU and went unnoticed further on. Files
  that libjpeg-turbo decodes with a "Corrupt JPEG data: extraneous bytes"
  warning now need lenient decoding.

- JPEG: CUDA now decodes JPEGs with `0xFF` fill bytes before EOI or a
  restart marker, or at the end of the input, and Metal decodes them
  entirely on the GPU. Before, explicit CUDA decode rejected them as
  unsupported, and Metal decoded their entropy data on the CPU.

- **Behavior change:** JPEG: the extraneous-data rule above now covers
  lossless files coded in several scans. Bytes other than fill after any of
  their scans, and a restart marker after a scan's last MCU, need lenient
  decoding, and a table or restart-interval segment after the last scan is
  an error. Before, such files decoded under strict decoding without a
  warning unless EOI came straight after the junk. A lossless file that ends
  inside the fill bytes of a marker after its last scan now decodes with the
  `MissingEoi` warning instead of failing as truncated.

- JPEG: a baseline, 12-bit or lossless file that has all its image data but
  ends without an EOI marker now decodes on the CPU with the `MissingEoi`
  warning, as it already did on Metal and CUDA. Most such files failed with
  a Huffman `TableExhausted` error.

- Codestreams that are cut off, such as the bytes a progressive viewer has
  fetched so far, can be decoded with
  `DecodeSettings::with_partial_codestream(true)`.
  `J2kDecoder::codestream_completeness` reports the smallest reduction whose
  data is all present, and a decode at that reduction or deeper returns the
  same samples as the complete file. A decode that needs missing data fails
  with the new `J2kError::IncompleteCodestream`. Raw codestreams and JP2/JPH
  files cut inside their codestream box are accepted; decoding runs on the CPU.

- Whole-image decodes at reduced resolution, such as `decode_scaled_into` at
  1/4 and 1/8 and `decode_native_components_at_reduction`, no longer allocate
  wavelet coefficients for the resolution levels they skip. On a 16384 x
  16384 image in 1024 x 1024 tiles on an Apple M4 Pro using all cores, an
  HTJ2K `decode_scaled_into` at 1/8 takes 7.8 ms instead of 14.8 ms and peaks
  at 54 MiB instead of 100 MiB, and a native decode at 1/32 takes 2.4 ms
  instead of 10.4 ms and peaks at 5 MiB instead of 53 MiB. Decoded bytes are
  unchanged.

- On x86-64, 16-bit HTJ2K gray images of 512×512 or more, such as
  radiographs and mammograms, decode several times faster in parallel:
  they now stream their rows on the CPU's threads instead of decoding into
  whole-image buffers, which on an AMD Zen 3 CPU with 16 threads under
  WSL2 was slower than one thread. A 3733×3439 radiograph decodes in about
  14 ms instead of 35 ms, and `decode_tiles_into` with the default worker
  count decodes two radiographs in 17 ms instead of 52 ms and four
  mammograms in 15 ms instead of 49 ms, faster than with any worker count
  chosen.

- JPEG 2000 and HTJ2K images with up to 255 quality layers now open. The limit
  was 32, which rejected DICOM frames written by JJ2000 with 33 layers.

- A JP2 or JPH file followed by up to seven zero bytes now opens. DICOM pads
  each frame to an even length, so a JP2 file of odd length stored in DICOM was
  rejected as truncated.

### Encoding

- JPEG-to-HTJ2K transcoding reuses admitted headers during extraction.
  Batch memory estimates include retained headers, restart indexes and
  coefficient metadata.

- Accelerated JPEG-to-HTJ2K batches now accept the same explicit tile
  sizes and single-layer byte targets as single-image transcoding.

- JPEG-to-HTJ2K batch reports count each 9/7 accelerator dispatch once.
  Previously, a skipped or declined operation could count the previous
  dispatch again when reusing an accelerator.

- PLM output now uses a one-byte count per tile-part so other JPEG 2000
  decoders can read it. If the packet lengths of a tile-part take more than
  255 bytes, use PLT or set a tile-part packet limit. PLT no longer splits
  a packet length across marker segments.

- Lossless multi-tile encoding can now handle high-contrast tiles that
  previously exceeded the declared bitplane count. Classic JPEG 2000 and
  HTJ2K use the same guard-bit count across all tiles.
  ([#358](https://github.com/frames-sg/j2k/issues/358))

- Metal lossless RGB encoding now honors `ReversibleTransform::None53`
  and leaves the color components independent. Previously, the device
  encoder could apply the reversible color transform even when disabled.

- CUDA HTJ2K encoding now writes multi-component images in the requested
  PCRL or CPRL order when no precinct sizes are set. Previously, validation
  could reject the output, and unchecked streams could decode incorrectly.
  Re-encode affected images from the originals.

- Lossless encodes can hold more than 512 MiB of host memory in one phase
  when the caller asks for it, for images such as 4096 x 4096 RGBA and
  larger. `J2kLosslessEncodeOptions::max_host_allocation_bytes` (and
  `with_max_host_allocation_bytes`) sets the per-phase cap on the CPU encode
  route; `None`, the default, keeps 512 MiB, so existing encodes are
  unchanged. A lower value makes the encoder refuse sooner. The
  `CpuRoundTrip` validation decode still uses the decoder's 512 MiB cap, so
  an image whose decode needs more must use `J2kEncodeValidation::External`.
  ([#335](https://github.com/frames-sg/j2k/issues/335))

- `j2k-native` now rejects encode requests with more than 7 guard bits,
  which do not fit in the JPEG 2000 quantization marker field. Such requests
  could produce a classic codestream that failed to decode or fail HTJ2K
  self-validation. ([#356](https://github.com/frames-sg/j2k/issues/356))

- Reversible 5/3 lossless encodes now dynamically raise a subband's `QCD`
  or `QCC` exponent when multi-level lifting coefficients exceed the
  nominal bitplane range, fixing failures on high-contrast 8- and 12-bit
  images for both HTJ2K and Classic J2K. A multi-tile encode still returns
  an error when a tile needs more bitplanes than the main header declares,
  because every tile shares the header's exponents.
  ([#345](https://github.com/frames-sg/j2k/issues/345))

- CPU HTJ2K block encoding now uses SIMD-dispatched cleanup, paired UVLC
  lookups, 8-byte SWAR VLC drains, and single-dispatch block quantization
  while remaining safe Rust (`#![forbid(unsafe_code)]`).
  ([#346](https://github.com/frames-sg/j2k/issues/346))

- Parallel CPU packet assembly and large single-tile codestream writes now
  use zero-initialized buffers and parallel chunk copies to avoid
  main-thread page-fault stalls before worker copies.
  ([#346](https://github.com/frames-sg/j2k/issues/346))

- Single-component 1- to 16-bit grayscale CPU lossless encodes now fuse
  sample unpacking into single-pass forward 5/3 lifting and partition
  parallel lifting stripes without lock contention.
  ([#346](https://github.com/frames-sg/j2k/issues/346))

### JPEG-LS

- New crate `j2k-jpegls` decodes and encodes JPEG-LS (ISO/IEC 14495-1)
  codestreams, lossless and near-lossless, as used by DICOM: 2 to 16 bits,
  all interleave modes, restart intervals and preset coding parameters. Its
  output matches CharLS for the same parameters; mapping tables, subsampling
  and HP color transforms return an error.

### Tile codecs

- `j2k-tilecodec` decompresses TIFF PackBits tiles (`PackBitsCodec`), and
  decodes and encodes DICOM RLE Lossless frames (`DicomRleCodec`) at 8, 16 and
  32 bits allocated. Decoding is strict by default; `decode_frame_lenient`
  also reads frames with extra data after a segment or nonzero unused header
  offsets, as some encoders write them, and reports what it accepted.

### GPU

- Metal reuses the reference grid and matching parsed image when planning
  a crop. Changing resolution replaces the separately held image.

- CUDA keeps one matching host decode plan of up to 16 MiB per decoder.
  Repeated full-image inputs that borrow the same bytes share a compressed
  payload within each planned batch group. Outputs remain independent.

- Metal can decode three-channel ICC profiles equivalent to sRGB into
  RGB8 and RGBA8 without changing the samples. This includes automatic
  selection of Metal for eligible JPH images.

- Metal reuses the decoder's parsed image for compatible full-resolution
  plans, including tiled images. Automatic routing uses the same header.
- Metal now rejects RGB8 and RGBA8 output from non-sRGB ICC profiles
  before GPU work, with the same error as the CPU decoder.

- CUDA reuses the decoder's parsed image for grayscale and RGB plans
  when the input is strict and complete and the requested resolution matches.

- `Auto` on a machine with CUDA now decodes JPEG 2000 images whose components
  differ in sampling on the CPU. An RGB8 image large enough for a measured
  CUDA route, whose chroma is subsampled, was sent to CUDA, which can't
  decode it, and the decode failed instead of running on the CPU.

- The CUDA crates now ship their kernels as prebuilt PTX, so `j2k-cuda`,
  `j2k-jpeg-cuda`, and `j2k-transcode-cuda` build working kernels without
  cuda-oxide, libclang, or a CUDA toolkit. Before, a build without cuda-oxide
  embedded placeholder kernels that returned an error when called. Set
  `J2K_CUDA_OXIDE_REBUILD=1`, or a `J2K_CUDA_OXIDE_ARCH` other than `sm_80`, to
  build the kernels from source.

- Lossy HTJ2K GPU encodes with a per-component quantization profile now use
  the staged device pipeline, preserving each component's QCD/QCC steps.
  The whole-tile route used one component's table for every component and
  could produce a codestream that failed to decode.
  ([#357](https://github.com/frames-sg/j2k/issues/357))

- **Behavior change:** `CudaLosslessEncoder::encode` with
  `EncodeBackendPreference::Auto` now uses CUDA only for image shapes where
  CUDA was measured to be faster than the CPU, the same way decode routing
  works. No shape qualifies yet, so `Auto` encodes on the CPU: CUDA-assisted
  lossless encode was slower than the CPU in every case we measured. Use
  `EncodeBackendPreference::RequireDevice` to force CUDA.

- **Behavior change:** CUDA `Auto` decode routing was re-measured with the
  current decoder. A single classic JPEG 2000 image now goes to CUDA only
  from 2592 x 1944 (RGB8 lossless from 640 x 480), and a region or half-size
  decode only from a 1296 x 972 output. The earlier tables sent images as
  small as 256 x 149 to CUDA, which is now slower than the CPU for them.
  Batches of 16 of one repeated image and the HTJ2K and JPH routes still go
  to CUDA.

- **Behavior change:** Metal `Auto` routing was re-measured on an Apple M4
  with the current decoder. A single image now goes to Metal from 1024 x 1024
  for lossless RGB8 (HTJ2K or Part 1) and from 2048 x 2048 for lossy RGB8 and
  grayscale HTJ2K, instead of from 640 x 480, and half-size RGB8 decodes go
  to Metal from a 1024 x 1024 output. Lossy encodes and 1024 x 1024 RGB8
  lossless encodes now stay on the CPU.

- `MetalTileBatch::with_session` creates a tile batch that decodes on a
  `MetalBackendSession`, so tiles reuse that session's queue and cached
  plans.

- Metal decodes on a `MetalBackendSession` no longer hash the whole
  codestream to find a cached plan, and a cached HTJ2K plan no longer keeps
  a second copy of the codestream. On an Apple M5 Max, a full decode of a
  4096 x 2048 HTJ2K lossless image (12 MB) went from 4.1 ms to 2.1 ms, and
  512 x 512 decodes are 5 to 15% faster. Batches of distinct full images
  prepare their plans in parallel.

- Waiting on Metal submissions no longer holds the `MetalSession` lock while
  the batch decodes, so Rayon tasks that share one `MetalSession` can queue
  and wait on tiles without deadlocking.

- An explicit Metal decode into a pixel format the image's colour space
  can't be written in, such as RGB8 for an image of 16 components, now
  fails before any GPU work with the error the CPU decoder returns. Before,
  Metal decoded every component first; a 50 KB file with 16,384 components
  took 12 seconds to fail.

- Explicit Metal decodes into Gray16 or RGB16, including `MetalTileBatch`
  requests, now fail with the CPU decoder's error for images whose
  components have different precisions. Before, Metal returned samples the
  CPU decoder refuses to produce.

- Explicit Metal decodes of a whole JPEG 2000 or HTJ2K image made of several
  tiles now decode a group of tiles at a time, with the group's code blocks in
  one pass per component, instead of one GPU round trip per sub-band of each
  tile. On an Apple M5 Max, a lossless 2048 x 2048 RGB8 image in 256 x 256
  tiles went from 11.2 s to 25 ms for Part 1 (the CPU takes 46 ms) and from
  1.7 s to 9 ms for HTJ2K. A group holds at most 512 MiB of device memory
  besides the output, so a 16384 x 16384 Gray8 image in 1024 x 1024 tiles,
  which failed before, now decodes in 0.75 s (45 ms for HTJ2K) with under
  700 MiB; decoded pixels are unchanged.

- Explicit Metal decodes of a tiled image whose output is over 512 MiB, the
  most one Metal allocation holds, now succeed instead of failing with
  `BufferAllocationTooLarge`: the surface keeps its rows in several buffers.
  Read such a surface with `Surface::download_into`; `resident_metal_image`,
  `metal_buffer` and `memory_range` return `None` for it, and `as_bytes`
  returns an error because its bytes don't fit one host allocation. On an
  Apple M5 Max a lossless 16384 x 16384 RGB8 image in 1024 x 1024 tiles
  decodes in 1.1 s (0.22 s for HTJ2K); the CPU takes 1.3 s (0.11 s).

- Explicit Metal region and reduced-resolution decodes of a tiled image,
  RGBA8 decodes of a tiled RGB image, and `J2kDecoder::decode_into_metal`
  of a tiled image now decode a group of tiles at a time, as full decodes
  do, instead of one GPU round trip per sub-band of each tile;
  `decode_into_metal` rejected tiled images with `MetalDirectFallback`. On
  an Apple M5 Max, a half-size decode of a lossless 2048 x 2048 RGB8 image
  in 256 x 256 tiles went from 4.3 s to 13 ms (1.2 s to 7 ms for HTJ2K), a
  region of it from 1.6 s to 9 ms, and an RGBA8 decode from 6.7 s to 30 ms.
  A half-size decode of a 16384 x 16384 Gray8 image in 1024 x 1024 tiles
  went from 16 s to 0.2 s, and the same RGB8 image, which failed, now
  decodes at half size in 0.34 s. Decoded pixels are unchanged.

- `MetalBatchDecoder` now decodes the code blocks of a tiled image's tiles
  in one pass per component, and those of several such images of one
  geometry together, instead of one pass per tile. On an Apple M5 Max a
  lossless 2048 x 2048 RGB8 image in 256 x 256 tiles went from 360 ms to
  65 ms (16 ms to 4 ms for HTJ2K), and a batch of four from 560 ms to
  100 ms; in 512 x 512 tiles, from 106 ms to 43 ms. Decoded pixels are
  unchanged.

- `MetalBatchDecoder` keeps each GPU submission of a group with a tiled
  image within the 512 MiB of device memory a single tiled decode uses:
  images that don't fit together decode a few at a time, and a tiled image
  larger than that a group of its tiles at a time, before `submit_prepared`
  returns, and a tile that alone needs more fails its group with
  `BufferAllocationTooLarge`. On an Apple M5 Max a batch of lossless
  16384 x 16384 Gray8 images in 1024 x 1024 tiles took 3 GiB of device
  memory per image and now takes 0.7 GiB in all, while a batch of four
  2048 x 2048 RGB8 images in 256 x 256 tiles takes 0.6 GiB instead of
  1 GiB and 31 ms instead of 21 ms. Decoded pixels are unchanged.

- Explicit Metal decodes of a tiled classic JPEG 2000 grayscale image now
  share each tile group's code blocks between the GPU and the CPU pool, as
  RGB images already did. On an Apple M5 Max a lossless 16384 x 16384 Gray8
  image in 1024 x 1024 tiles decodes in 0.34 s instead of 0.57 s (the CPU
  takes 0.49 s), and at half size in 0.15 s instead of 0.2 s. Decoded pixels
  are unchanged.

- Explicit Metal surface decodes of a tiled image now decode only a tile
  group rejected by the Metal kernels through the native hooks, instead of
  falling back the whole image. This lets large images complete when their
  whole decoded components exceed the host allocation limit; caller-owned
  Metal destinations remain strict and still return `MetalDirectFallback`.

- **Behavior change:** under `Auto`, a half-size Metal decode of a
  codestream with more than one tile now runs on the CPU, as full RGB8
  decodes of such codestreams already did. The routing measurements cover
  single-tile images only, and Metal took 6.8 s for a half-size decode of a
  2048 x 2048 RGB8 image in 256 x 256 tiles that the CPU decodes in 12 ms.

- Metal decodes and encodes no longer issue commands that Metal API
  validation (on in Xcode debug runs) rejects by aborting the process:
  compute dispatches with an empty grid, buffers bound at their end or
  shorter than one element, heap requests larger than the heap, and
  two-dimensional threadgroups for one-dimensional kernels. Images whose
  tiles have empty resolution levels or sub-bands, such as small edge tiles,
  classic code blocks with no coding passes, large region decodes, and
  lossless encodes did this.

### Command line

- If a sample buffer is too large to allocate, `j2k decode` and
  `opj_decompress` report the error and exit with status 1.

### Python

- `Decoder.decode` emits `RecoveredImageWarning` when a lenient JPEG 2000
  decode recovers from malformed metadata, as `decode_srgb8` already did.
- `Decoder(partial=True)` decodes codestreams that are cut off, and
  `j2k.completeness(data)` reports which reductions of such input decode
  exactly.
- `decode_jpegls`, `encode_jpegls` and `inspect_jpegls` read and write
  JPEG-LS codestreams, and `decode_rle` and `encode_rle` DICOM RLE frames,
  as native sample bytes. `decode_rle(..., lenient=True)` accepts the
  non-conformant frames some encoders write and emits a
  `RecoveredImageWarning`.

### Build and licensing

- Every published crate now ships `LICENSE-MIT` and `LICENSE-APACHE`;
  `j2k-native` keeps Hayro's license texts as `LICENSE-MIT.Hayro` and
  `LICENSE-APACHE.Hayro`. `NOTICES.md` credits cuda-oxide, whose
  `cuda-device` crate is compiled into the PTX of `j2k-cuda-runtime` and
  the CUDA engine crates.

- The Metal and MPSGraph crates no longer require one exact version of
  `objc2`, `objc2-foundation`, `objc2-metal`, the Metal Performance Shaders
  crates, and `block2`. Any patch release in the same minor line works, so an
  application can share them with J2K.

### Documentation

- The guides moved out of `docs/` into the [J2K Book](book/README.md), and
  contributor material moved into the
  [contributor book](contributor-book/README.md).
