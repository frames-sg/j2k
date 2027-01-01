# Changelog

Changes for the next release. Notes for published releases are on
[GitHub Releases](https://github.com/frames-sg/j2k/releases).

To add an entry, see [the changelog guide](contributor-book/documentation.md#changelog).

## Unreleased

If you decode files from sources you don't trust, update: see
[Security](#security).

### Upgrading

- **Output change:** when an image starts between samples of a subsampled
  component, the decoder extends the first sample to the image edge. This
  removes a green border from some sYCC images at full or reduced resolution.
  Region decodes also use samples from neighboring tiles at tile boundaries.
  ([#497](https://github.com/frames-sg/j2k/issues/497))

- **Output change:** lossy HTJ2K files with two or more quality layers,
  including JPEG transcodes, no longer get wrong refinement data. It lowered
  their quality by 2 to 4 dB at 2 bits per pixel in our three-layer tests.
  Without a size for each layer, Metal also returned an error and CUDA left out
  part of the image data. The CPU, Metal and CUDA now write the same bytes.
  Re-encode affected images from the originals; single-layer and lossless files
  are fine.

- **Output change:** in HTJ2K files with two or more quality layers, a code
  block's data no longer ends with a byte of `0xFF`, which the standard does not
  allow. A zero byte follows it.

- **Output change:** images that pair the 5/3 wavelet with scalar quantization
  decode to the same samples on the CPU, Metal and CUDA, whether you decode the
  whole image, a region, rows or a batch. Some samples change by a few code
  values. Ordinary lossless images are unchanged.

- **Output change:** some damaged HTJ2K blocks now decode to the samples the
  standard's procedure gives, the same on the CPU, Metal and CUDA.

- CUDA HTJ2K encoding now writes multi-component images in the requested PCRL or
  CPRL order when no precinct sizes are set. Without validation, the old files
  could decode incorrectly. Re-encode affected images from the originals.

- PLM output now uses a one-byte count per tile-part, so other JPEG 2000
  decoders can read it. J2K still reads the four-byte counts it wrote earlier.
  If the packet lengths of a tile-part take more than 255 bytes, use PLT or set
  a tile-part packet limit. PLT no longer splits a packet length across marker
  segments.

- Header inspection (`J2kDecoder::inspect`, the `j2k_native::inspect_*`
  functions, the C API's open call and `j2k inspect`) reads the main header with
  the decoder's parsers. It rejects headers that decoding rejects, including
  JP2 and JPH files with an unsupported primary colour space, and reports the
  values decoding uses. A marker segment that is too short now gives
  `J2kError::CodestreamHeader` with its byte offset instead of an invalid JP2
  box, and raw input without SIZ gives `Unsupported`.

- CUDA, Metal and the direct and referenced decode plans reject lossless JPEG
  2000 images whose header cannot guarantee exact results in 32-bit floating
  point. `Auto` uses the CPU for them, and the image decoder switches to integer
  arithmetic where it is needed.

- C row decoding applies `max_output_bytes` (512 MiB by default) to each row and
  each stripe. A row larger than the limit returns `J2K_RESOURCE_LIMIT`, and
  stripes hold fewer rows if `max_rows_per_stripe` rows would exceed it.

- Opening an image that has no pixels, or decoding at a reduction that leaves
  none, is now an error.

### Security

- **Output change:** the CPU decoder now fills subsampled components correctly
  near the largest JPEG 2000 grid coordinates. It could skip samples in
  release builds or panic with overflow checks enabled.
  ([#505](https://github.com/frames-sg/j2k/issues/505))

- A small file can no longer keep the CPU decoder busy by declaring a huge
  number of blocks or packets. A 130-byte file without any packets took 47
  seconds to decode as a thumbnail and is now rejected. A file that declares far
  more than its data and size justify fails with a resource limit error.

- An image without any pixels, such as an 89-byte file whose only component is
  subsampled past the image area, no longer panics the decoder. Neither does a
  reduced decode of a tiny image that leaves no pixels.

- C API: a file of under 100 bytes could make a row decode allocate several
  gigabytes. Closing a decoder from its own row callback freed memory that was
  still in use. A call into the decoder from its row callback now returns
  `J2K_INVALID_ARGUMENT` and does nothing.

- Metal JPEG decoding refuses a region that is empty or outside the image with
  `RectOutOfBounds`. Some calls returned pixels of an image decoded earlier.
  Copying a batch into a Metal buffer that is too small now fails before
  anything is written, and a damaged restart interval can't read data of the
  next one.

- When a Metal decode into your own buffer fails, the buffer is either untouched
  or cleared. It could hold parts of an image decoded earlier. If one image of a
  group fails, the whole group's output is cleared.

- Metal refuses buffer layouts of more than 4,294,967,296 samples, which its
  kernels can't address. Decodes that Metal rejects no longer use up the command
  queue; debug builds could hang after 64 of them.

- CUDA decoding works again after a failed memory allocation; the whole CUDA
  context used to stay unusable. Coefficient buffers are no longer reused while
  they are still being cleared.

### Speed

- Metal decodes consecutive batches of lossless RGB8 HTJ2K images faster. On
  Apple silicon, a large batch submitted while another is still decoding can be
  read from your input buffers in place instead of being copied.
  [Results on H&E slides and Kodak images](contributor-book/metal-htj2k-measurements.md#real-images)
  ([#521](https://github.com/frames-sg/j2k/pull/521))

- Metal decodes a single lossless RGB8 HTJ2K image faster when large areas, such
  as a flat background, have no coded wavelet detail. Large batches of textured
  images also take less time.
  [M5 Max results](contributor-book/metal-htj2k-measurements.md#metal-htj2k-reconstruction)
  ([#521](https://github.com/frames-sg/j2k/pull/521))

- Metal decodes 64-column HTJ2K code blocks with a single cleanup pass slightly
  faster. In our tests this helped
  [batches of 16 images at 512 × 512](contributor-book/metal-htj2k-measurements.md#metal-htj2k-cleanup)
  but not larger workloads.
  ([#521](https://github.com/frames-sg/j2k/pull/521))

- Metal decodes batches of distinct lossless RGB8 images faster when they share
  a wavelet grid, use the reversible color transform and are written as tightly
  packed interleaved RGB.
  [M5 Max measurements](contributor-book/metal-htj2k-measurements.md#metal-rgb8-batches)
  ([#521](https://github.com/frames-sg/j2k/pull/521))

- The JPEG 2000 and HTJ2K engine has been written anew from the ITU-T standards.
  On an Apple M5 Max it takes this much less time than 0.15.0:

  | | 1 thread | 18 threads |
  | --- | ---: | ---: |
  | JPEG 2000 decoding | 25-33% | 18-26% |
  | JPEG 2000 encoding | 39-43% | 27-32% |
  | HTJ2K decoding | 17-23% | 3-15% |
  | HTJ2K encoding | 24-29% | 4-16% |

- HTJ2K on GPUs has new block decoders and encoders for Metal and CUDA. In our
  image tests, decoding takes 8-19% less time on an Apple M5 Max and 2-10% less
  on an RTX 4070 SUPER. Coding the blocks of an image takes 73-79% less time on
  the RTX 4070 SUPER. With Metal, encoding small images with several quality
  layers takes 58-79% less.

- Region decoding on the CPU, CUDA and Metal uses smaller wavelet margins. It
  reconstructs fewer samples outside the crop and can skip damaged packets that
  the crop does not need.

- When the header of a lossless grayscale HTJ2K image shows that every wavelet
  value fits a 32-bit integer, the transform runs in integers. Large single-tile
  8-bit grayscale images can pack output while the last wavelet level is
  reconstructed.

- Opening an image reads its header once. The decoder, region plans, Metal,
  CUDA, the Python inspection functions, the C region API and the
  OpenJPEG-compatible command line reuse it, without copying ICC profiles and
  palettes. Repeated coding and quantization defaults in tile headers take less
  time to process.

- Prepared CPU batches decode reversible grayscale and RGB images straight into
  native-width output, for full images, regions and reductions.
  `CpuBatchWorkspaceStats::native_output_plan_decode_calls` counts them.

- JPEG decoding is faster in many cases: 4:1:1 images and RGBA output on x86-64
  and Apple Silicon, half, quarter and eighth size, dense scans and cropped
  4:2:0 images on x86-64, and grayscale output from YCbCr. The 8-bit progressive
  decoder keeps at most four rendered block rows per component. Pixels are
  unchanged.

- `j2k-native` builds without the `parallel` feature leave out a grayscale
  packer that only parallel decodes use. A WebAssembly decoder got 14 KB smaller
  after gzip (388 KB instead of 402 KB).

### JPEG 2000 and HTJ2K decoding

- The `j2k` crate adds a `parallel` feature, enabled by default. Disable it
  to run CPU decoding and batch preparation on the calling thread.
  ([#509](https://github.com/frames-sg/j2k/pull/509))

- The `j2k` crate enables its new `simd` feature by default. Set
  `default-features = false, features = ["parallel"]` on the `j2k` dependency
  to use the portable kernels. Parallel decoding stays enabled.
  ([#504](https://github.com/frames-sg/j2k/pull/504))

- WebAssembly builds can trade a little speed for size. `j2k` and `j2k-native`
  have a new `inline-wavelet` feature, on by default. Without it, a browser
  decoder built on `j2k-native` was 20% smaller after gzip (321 KB instead of
  402 KB). If you already set `default-features = false`, add `inline-wavelet`
  to keep the current speed on wasm32. Other targets don't change.

- A codestream in which a tile has no packets is now an error, even if it ends
  with EOC. The missing tiles used to decode to mid-gray. To decode the tiles
  that are there, set `DecodeSettings::with_partial_codestream(true)`.
  ([#502](https://github.com/frames-sg/j2k/issues/502))

- `codestream_completeness` reports tiles that lack packets in codestreams that
  end with EOC, which it used to call complete. Empty packets count as present,
  including those with headers in PPM or PPT. With partial codestreams enabled,
  a decode that needs one of the missing packets returns
  `J2kError::IncompleteCodestream`, as it does without EOC. The C and Python
  reports change in the same way.
  ([#502](https://github.com/frames-sg/j2k/issues/502))

- Missing, repeated or misordered tile-parts could give wrong pixels.
  Decoding now checks part numbers and declared counts. Partial decoding
  uses consecutive parts from zero for each tile. If packet headers in the
  main header (PPM) no longer match the parts, no tile can be decoded.
  ([#514](https://github.com/frames-sg/j2k/issues/514))

- Images with up to 255 quality layers now open. The limit was 32, which
  rejected DICOM frames written by JJ2000 with 33 layers.

- A JP2 or JPH file followed by up to seven zero bytes now opens. DICOM pads
  each frame to an even length, so a JP2 file of odd length stored in DICOM was
  rejected as truncated.

- A progression order change (POC) may now come before the default coding style
  (COD) in the main header.

- An image counts as HTJ2K when its main header declares Part 15 in CAP, or its
  COD or a COC selects HT code blocks. A codestream that declares Part 15
  belongs in a JPH file, even if all its blocks use classic coding. The reported
  transfer syntax is lossless only when every component uses the 5/3 wavelet.

- Main-header packet lengths (PLM) are read with one byte count per tile-part,
  including lists split across segments. More than 256 PLM or PPM segments, and
  PLM or PLT packet lengths above 4,294,967,295 bytes, are rejected.

- Tile-part headers now reject coding and quantization fields that extend beyond
  their COD, COC, QCD or QCC segment. The decoder could read fields from the
  next segment.

- A main header whose COD or COC has a wrong length is now rejected, in strict
  and lenient mode, when you open or inspect the image. The decoder ignored the
  length, so these files opened.
  ([#500](https://github.com/frames-sg/j2k/issues/500))

- An HTJ2K image with coded data in a band that has no bitplanes is now an error
  on one thread too. It was already an error on several threads and on GPUs.

- Lenient decoding of a damaged HTJ2K block that signals refinement passes below
  bitplane 0 decodes its cleanup pass alone. Debug builds used to panic on it,
  and on an empty wavelet level in region planning.

- `J2kView::parse_with_control` reports a working-memory limit in lenient mode
  when recovered file metadata exceeds the budget. Region planning no longer
  copies ICC metadata outside the limit.

- A serial CPU decode no longer starts Rayon's global thread pool. It used to
  ask for the pool's size when allocating working memory, which started threads
  the decode never used.

- A valid HTJ2K code block whose refinement pass arrives in several pieces no
  longer fails region and prepared decodes when one piece is empty. The empty
  piece was recorded as a payload record the decode cursor rejected.
  ([#506](https://github.com/frames-sg/j2k/issues/506))

### Batch decoding

- Batch preparation accepts partial JP2 and JPH codestream boxes when partial
  decoding is enabled. It validates tile transforms while building the plan
  under the caller's memory and cancellation limits.

- `CpuBatchDecoder::plan_operations` reports an error for an image that
  `decode_operations` would refuse. It used to return a plan.

- When a CPU batch returns `WorkerPanicked`, the session discards the affected
  worker's state and can decode the next batch.

### JPEG

- **Output change:** Metal preserves JPEG colors when the scan lists
  components in a different order than the frame header. Explicit CUDA
  requests reject these scans as unsupported.

- JPEG decoding and TIFF JPEG tile preparation accept frames of up to 65,535
  pixels per side. For compatibility with libjpeg-turbo, keep both sides at or
  below 65,500 pixels.

- Coefficient extraction supports progressive and split sequential images with
  restart intervals, and is faster for progressive images. It returns a restart
  index only for single-scan images and rejects stray data after a restart-coded
  scan when strict decoding would.

- Restart indexes accept comments and application metadata before the end
  marker, or a missing end marker after the last interval. They follow the
  view's strictness for stray restart and DNL markers.

- Header inspection rejects malformed tables and invalid first progressive
  scans, and counts scans correctly when markers have fill bytes. A second
  start-of-image marker is reported as `DuplicateMarker`, and standalone TEM
  markers before the first scan are skipped. Inspection and decoding report the
  first scan's restart interval even when it changes later.

- A stray DNL marker after a scan of a progressive or split JPEG is a recovery
  warning in lenient mode. Strict decoding returns `RecoveryRequired` instead of
  `InvalidMarker`.

- Single-scan 12-bit sequential images that omit part of the spectrum or use
  successive approximation return `InvalidScanParameters`, as 8-bit images do.

- Lossless JPEG inspection and decoding report the minimum coded unit grid in
  samples.

- TIFF JPEG tile preparation accepts empty quantization and Huffman table
  segments and fill bytes before the end marker. It rejects zero quantization
  values, a second start-of-image marker and header markers that the decoder
  rejects.

### Encoding

- With `j2k/parallel` off, CPU encoding and round-trip validation stay on
  the calling thread even if another dependency enables `j2k-native/parallel`.
  ([#512](https://github.com/frames-sg/j2k/issues/512))

- PPT segments always end with a whole packet header. When a tile's packet
  headers needed more than one segment, the encoder used to write a file that
  would not decode. A single packet header longer than a segment (65,532 bytes)
  is now an error.

- Lossless multi-tile encoding handles high-contrast tiles that exceeded the
  declared bitplane count. Classic JPEG 2000 and HTJ2K use the same guard-bit
  count across all tiles. ([#358](https://github.com/frames-sg/j2k/issues/358))

- Lossless component-plane encoding accepts planes that all share one sampling
  other than 1x1. It failed its own round-trip check.

- Metal lossless RGB encoding honors `ReversibleTransform::None53` and leaves
  the color components independent.

- `j2k-codec-math` exposes the JPEG Annex K quantization tables and the HTJ2K
  significance-propagation masks.

### JPEG to HTJ2K transcoding

- Accelerated batches accept the same explicit tile sizes and single-layer byte
  targets as single-image transcoding. Their reports count each 9/7 accelerator
  dispatch once, and memory estimates include retained headers, restart indexes
  and coefficient metadata.

- Decreasing layer byte targets, invalid precincts and invalid reversible
  code-block sizes are rejected before the image is transformed. Unsupported
  lossless JPEG input is reported before memory is estimated.

### GPU

- `Auto` uses the CPU on a machine whose NVIDIA GPU is too old for the CUDA
  kernels, such as a T4 or an RTX 20 series card. It used to pick CUDA and fail.
  Explicit CUDA requests report that CUDA is unavailable.

- Explicit CUDA decodes handle images whose components all share one
  subsampling, for full, region and reduced requests in gray and RGB. They also
  handle whole RGB images whose components differ in sampling, such as 4:2:0, if
  the components are unsigned, in one tile and without a colour transform.
  `MetalBatchDecoder` decodes full gray images with shared subsampling on Metal.

- Metal decodes that run on the CPU return the smaller component grid for images
  whose components all share one subsampling. They returned a surface of the
  image size whose last rows and columns were never decoded.

- Damaged and edge-case blocks decode as on the CPU: HTJ2K blocks of 31
  bitplanes and refinement past a block's edge on Metal and CUDA, and baseline
  JPEG zero runs past the last coefficient on CUDA.

- Metal returns the CPU decoder's error for a corrupt classic JPEG 2000 file in
  which a code block claims coding passes but holds no data. Prepared decodes
  returned an image with that block empty.

- Explicit CUDA decodes into Gray16 or RGB16 fail with the CPU decoder's error
  for images whose components have different precisions, as Metal already did.

- Metal decodes three-channel ICC profiles equivalent to sRGB into RGB8 and
  RGBA8, also with `Auto`. It rejects those outputs for other ICC profiles
  before any GPU work, with the CPU decoder's error.

- CUDA keeps one host decode plan of up to 16 MiB per decoder. Repeated
  full-image inputs that borrow the same bytes share a compressed payload within
  each batch group.

- With `J2K_METAL_PROFILE_STAGES` on, each resident Metal encode batch writes
  its stage times and counters as the `metal_encode_stage_durations_us` and
  `metal_encode_stage_counters` profile rows.

### C and C++

- Metal decoding distinguishes allocation failures, resource limits and invalid
  arguments from a short output buffer. A Metal setup failure reports
  `J2K_DECODE_FAILED` unless the backend is unavailable. Invalid DICOM RLE
  buffer arguments return `J2K_INVALID_ARGUMENT`.

- With `J2K_OPEN_PARTIAL`, `j2k_decoder_feed` accepts JP2 and JPH files cut off
  inside the codestream box, as `j2k_decoder_open` does.

### Python

- Metal batch decoding submits compatible output groups together, and classic
  RGB groups can share one GPU dispatch.

### JavaScript

- The `@frames-sg/j2k` npm package decodes JP2 and JPH files and raw codestreams
  in the browser. It runs in Web Workers and returns regions at any available
  reduction as 8-bit sRGB `ImageData`.
  ([#520](https://github.com/frames-sg/j2k/issues/520))

### Command line

- `j2k decode`, the `opj_decompress`-compatible command, decodes images whose
  components all share one subsampling. It writes their component grid at its
  own precision, as `opj_decompress` does without `-upsample`.

- If a sample buffer is too large to allocate, `j2k decode` and `opj_decompress`
  report the error and exit with status 1.
