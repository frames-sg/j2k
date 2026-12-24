# Changelog

Changes for the next release. Notes for published releases are on
[GitHub Releases](https://github.com/frames-sg/j2k/releases).

To add an entry, see [the changelog guide](contributor-book/documentation.md#changelog).

## Unreleased

### C and C++

- Metal decoding now distinguishes allocation failures, resource limits
  and invalid arguments from a short output buffer. A Metal setup failure
  reports `J2K_DECODE_FAILED` unless the backend is unavailable. Invalid
  DICOM RLE buffer arguments also return `J2K_INVALID_ARGUMENT`.

- With `J2K_OPEN_PARTIAL`, `j2k_decoder_feed` now accepts JP2 and JPH
  files cut off inside the codestream box, just as `j2k_decoder_open` does.

### Batch decoding

- Batch preparation now accepts partial JP2 and JPH codestream boxes when
  partial decoding is enabled. It validates tile transforms while building
  the plan under the caller’s memory and cancellation limits.

- Prepared CPU batches decode reversible grayscale and RGB images straight into
  native-width output, for full images, regions and reductions.
  `CpuBatchWorkspaceStats::native_output_plan_decode_calls` counts them.

### Decoding

- On a machine whose NVIDIA GPU is too old for the CUDA kernels, such as a T4 or
  an RTX 20 series card, `Auto` now uses the CPU. It used to pick CUDA and fail
  when the driver refused the kernels. Explicit CUDA requests report that CUDA
  is unavailable.

- Integer output of 5/3 images with scalar quantization now rounds ties to
  even before the level shift, like 9/7 output, on every CPU route. Samples
  close to a half can change by one. Ordinary lossless images are unaffected.

- Lenient HTJ2K decoding of a damaged block that signals refinement passes
  below bitplane 0 now decodes its cleanup pass alone. Debug builds used to
  panic on it.

- The JPEG 2000 and HTJ2K engine has been written anew from the ITU-T
  standards. Decoded pixels are unchanged, except that some damaged HTJ2K
  blocks now give the samples the standard's procedure gives. On an Apple M5
  Max, JPEG 2000 images take 25-33% less time to decode on one thread and
  18-26% less with 18, and HTJ2K images 17-23% and 3-15% less.

- HTJ2K images decode faster on GPUs, with new block decoders for Metal and
  CUDA. In our image tests they take 8-19% less time on an Apple M5 Max and
  2-10% less on an RTX 4070 SUPER. Decoded pixels are unchanged.

- When the header of a lossless grayscale HTJ2K image shows that every value of
  the inverse wavelet transform fits a 32-bit integer, the transform runs in
  integers. 8- and 16-bit gray output takes the samples without a conversion.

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

- JPEG 2000 and HTJ2K images with up to 255 quality layers now open. The limit
  was 32, which rejected DICOM frames written by JJ2000 with 33 layers.

- A JP2 or JPH file followed by up to seven zero bytes now opens. DICOM pads
  each frame to an even length, so a JP2 file of odd length stored in DICOM was
  rejected as truncated.

- Header inspection (`J2kDecoder::inspect`, the `j2k_native::inspect_*`
  functions, the C API's open call, and `j2k inspect`) reads the main header
  with the decoder's parsers. It rejects headers that decoding rejects and
  reports the values decoding uses.

- An image counts as HTJ2K when its main header declares Part 15 in CAP, or its
  COD or a COC selects HT code blocks. Inspection used to ignore COC.

- The reported transfer syntax is lossless only when every component uses the
  5/3 wavelet, including components a COC sets.

- A main header with more than 256 PLM segments is rejected; their index is one
  byte.

- TIFF JPEG tile preparation rejects a second start-of-image marker and header
  markers that the decoder rejects.

- **Output change:** images that pair the 5/3 wavelet with scalar quantization
  decode to the same samples whether you decode the whole image, a region, rows
  or a batch. Some samples differed by a few code values. Lossless images are
  unchanged.

- An HTJ2K image with coded data in a band that has no bitplanes is now an error
  on one thread too. It was already an error on several threads and on GPUs.

### Encoding

- JPEG 2000 and HTJ2K encoding on the CPU is faster. On an Apple M5 Max, JPEG
  2000 takes 39-43% less time on one thread and 27-32% less with 18, and HTJ2K
  24-29% and 4-16% less.

- HTJ2K encoding on GPUs is faster, with new block encoders for Metal and CUDA.
  Coding the blocks takes 73-79% less time on an RTX 4070 SUPER. With Metal on
  an Apple M5 Max, small images with several quality layers take 58-79% less
  time in total. The files are unchanged.

- PPT segments now always end with a whole packet header. When a tile's packet
  headers needed more than one segment, the encoder used to cut one in half and
  write a file that would not decode. A single packet header longer than a
  segment (65,532 bytes) is now an error.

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

- Lossy HTJ2K files with two or more quality layers, including JPEG transcodes,
  no longer get wrong refinement data, which lowered their decoded quality: by
  2 to 4 dB at 2 bits per pixel in our three-layer tests. The CPU, Metal and
  CUDA encoders all had this. Re-encode affected images from the originals;
  single-layer and lossless files are fine.

- In HTJ2K files with two or more quality layers, no encoder ends a code
  block's data with a byte of `0xFF` any more, which the standard does not allow.
  A zero byte now follows it.

- The Metal and CUDA encoders write the same bytes as the CPU for lossy HTJ2K
  files with two or more quality layers. Without a size for each layer, Metal
  returned an error and CUDA left out part of the image data: 55.7 dB instead of
  73.1 dB in our three-layer test. CUDA files were also larger than needed.

- JPEG-to-HTJ2K transcoding rejects decreasing layer byte targets, invalid
  precincts, and invalid reversible code-block sizes before transforming the
  image.

- `j2k-codec-math` exposes the JPEG Annex K quantization tables and the HTJ2K
  significance-propagation masks.

- Lossless component-plane encoding accepts planes that all share one sampling
  other than 1x1. It failed its own round-trip check.

### GPU

- CUDA now decodes damaged and edge-case blocks as the CPU does: HTJ2K blocks
  of 31 bitplanes, refinement past a block's edge, baseline JPEG zero runs
  past the last coefficient, and the colour rounding of 5/3 images with
  scalar quantization.

- Explicit CUDA decodes now handle whole RGB images whose components differ
  in sampling, such as 4:2:0, and return the CPU's samples. The components
  must be unsigned, in one tile, without a colour transform. Other CUDA
  requests for such images are still unsupported.

- Metal output of 5/3 images with scalar quantization now matches the CPU,
  which decides rounding the same way on every route. RGB16 output of 8-bit
  images differed in about a fifth of its bytes, and 8-bit output of deeper
  images in about one byte in a hundred.

- With `J2K_METAL_PROFILE_STAGES` on, each resident Metal encode batch now
  writes its stage times and counters as the `metal_encode_stage_durations_us`
  and `metal_encode_stage_counters` profile rows.

- Explicit CUDA decodes into Gray16 or RGB16, including batches, now fail with
  the CPU decoder's error, before any GPU work, for images whose components
  have different precisions. They returned samples the CPU decoder refuses to
  produce. Metal already did this.

- Metal no longer decodes a corrupt classic JPEG 2000 file in which a code
  block claims coding passes but holds no data. `MetalBatchDecoder` and other
  prepared decodes returned an image with that block empty. They now return
  the CPU decoder's error.

- Metal now decodes HTJ2K code blocks of 31 bitplanes whose cleanup pass
  reaches bitplane 0, such as those of a 13-bit image with a
  region-of-interest shift of 16. It used to fail on them. Damaged blocks
  whose refinement pass covers samples past the block edge now decode to the
  CPU's samples instead of changing a neighbouring one.

- Explicit CUDA decodes now handle images whose components all share one
  subsampling, for full, region and reduced requests in gray and RGB. CUDA
  used to decline them. `MetalBatchDecoder` now decodes full gray images of
  this kind on Metal.

- Metal decodes that run on the CPU now return the smaller component grid for
  images whose components all share one subsampling. They returned a surface
  of the image size whose last rows and columns were never decoded. A region
  that holds no component sample is now the CPU's unsupported error on Metal
  too.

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

- Python Metal batch decoding submits compatible output groups together, and
  classic RGB groups can share one Tier-1 dispatch.

### Command line

- `j2k decode`, the `opj_decompress`-compatible command, now decodes images
  whose components all share one subsampling. It writes their component grid
  at its own precision, as `opj_decompress` does without `-upsample`. Such
  images used to fail.

- If a sample buffer is too large to allocate, `j2k decode` and
  `opj_decompress` report the error and exit with status 1.
