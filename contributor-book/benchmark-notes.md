# Codec tuning measurements

These historical measurements explain CPU and GPU thresholds. The original
runs used different workloads and hosts. Some lack a recorded host or build
profile. Use the [benchmark procedure](benchmarks.md) to retest a threshold.
For published comparisons and GPU routing results, see
[Performance](../book/performance.md#how-auto-routing-thresholds-are-chosen).

## CPU decode

### Streaming versus component planes

In [full-image routing](../crates/j2k/src/decode/route.rs), streaming can
save enough memory to justify a small time penalty. Unless marked HTJ2K,
these comparisons used classic JPEG 2000. Sizes are in pixels.

| Workload | Streaming compared with planes |
| --- | --- |
| 512 × 512 at 6.6 bits/pixel and 768 × 512 at 9.6 | 5–10% faster on six threads, 1% slower on one, a third of the memory |
| Same sizes on 18 threads | 3–14% faster, but 4096 × 1024 was 6–7% slower |
| RGB, 256 × 256 tiles, one thread | 1% slower, 0.5–2% of the memory |
| RGB, 4096 × 4096 in 16 tiles, six threads | 116.9 vs 124.9 ms |
| Reduced output, 256 × 256 or 384 × 256, six threads | 3–12% faster. At 192 × 128 it was 1–3% slower. |
| Reduced output, 1024 × 512 and larger, 18 threads | 6–53% faster. For smaller HTJ2K outputs, streaming lost up to 59% across pool sizes. |
| HTJ2K, one thread, 2896² to 4096² at 1–12 bits/pixel | Quarter size gained 6–13% and used a fifteenth of the memory. Half size lost 1–9%. |
| Gray, 2896² to 5792², six threads | 12–15% faster. At 5792² memory fell from 459 to 68 MB. |
| Gray, 18 threads | Near parity at 5792². At 2896² and 4096² streaming was 3–14% slower. |
| Gray, one thread | Full resolution used 1/15 to 1/30 of the memory at a 0–3% slowdown. Tiled and reduced cases used 1/40 to 1/100. |
| 16-bit output, one thread | 4096 × 2048 HTJ2K gained 21–25%. Smaller images and tiles could lose 4–5%. |

At 2 bits/pixel, streaming 4096 × 2048 gained 4–7% on four to six threads
and 5% on 18. At 512 × 512 it lost 22% on six. On 12 threads streaming
gained 26% at 0.94 bits/pixel (4096 × 2160), but took 3–4 times as long
at 0.72 (3996 × 2160). At low rates Tier-1 can outrun a single synthesis
reader or leave multiple readers waiting.

### Gray16 HTJ2K

Full-resolution, untiled decode times in milliseconds. Each cell gives
**planes / streaming**. Sequential runs processed the images one at a time.
Concurrent runs used fewer images than workers.

| Host | Input | Sequential | Concurrent |
| --- | --- | ---: | ---: |
| Zen 3, 16 threads, WSL2 | Two radiographs, 3733 × 3439 and 3366 × 3006 | 70 / 27 | 58 / 17 |
| Same | Four mammograms, 2394 × 3062 | 73 / 41 | 63 / 14 |
| Same | 58 CT slices, 512 × 512 | 68 / 52 | — |
| M5 Max, 18 threads | Radiographs | 8.5 / 12.2 | 6.5 / 7.4 |
| Same | Mammograms | 10.3 / 16.0 | 6.6 / 5.3 |

The Zen 3 run used Linux 5.15 and glibc under WSL2. Native Linux was
untested. Reusing planes avoided 1,200–1,600 page faults per large image,
but sequential times still reached 39 ms for radiographs and 48 ms for
mammograms.

For the 58-slice batch, keeping late HTJ2K jobs on individual workers
reduced total time from 2.25 to 2.08 ms on M5 Max and from 7.30 to 6.75 ms
on Zen 3. Classic coding favored the pool on M5 Max (41 vs 48 ms).
On M5 Max, staging entropy across images took 14.4 ms at 18 threads,
compared with 3.0 ms for independent plans. On one thread the same
comparison was 38.8 vs 28.7 ms.

### Wavelet inlining on wasm32

A browser decoder built on `j2k-native` with `std` and `simd`, for
`wasm32-unknown-unknown` with `simd128`, `opt-level = 3`, fat LTO and
`wasm-opt -O3`. Times are the best of eight 1024 × 1024 region decodes in Node
on an Apple Silicon Mac, over two runs.

| | `inline-wavelet` on | off |
| --- | ---: | ---: |
| Module | 1,451 KB | 903 KB |
| Module, gzip | 402 KB | 321 KB |
| JPEG 2000, 9/7 | 55.1–58.2 ms | 58.1–59.4 ms |
| HTJ2K, 9/7 | 31.3–32.5 ms | 33.6–33.7 ms |
| HTJ2K, lossless | 13.8–14.2 ms | 14.9 ms |

The wavelet kernels account for about 90% of what relaxing every
`#[inline(always)]` in the decoder would save.

### Peak memory

A streamed 5661 × 8287 RGB8 scan peaked at 95 MiB with the default thread
count. Peak heap varied by up to a fifth when tiles ran concurrently.
Some cases had two peaks 3–6% apart, which short runs could miss.

### Tile and band scheduling

| Decision | Observation |
| --- | --- |
| Fork Tier-1 work | On M4 Pro, 8 KiB took about 45 µs serially. On M4 with four threads, classic tiles of 1.6–8 KiB gained 4–50% in parallel. Below 1 KiB per component the routes tied. |
| Schedule bands | For a tall HT region of 16 × 4 blocks at 88 work units per band, bands took 3.6 times as long as whole windows on four threads. |
| Split bands | For 5792² gray on 18 threads, one part per thread took 80 ms vs 70 ms for two. Splitting a batch already filling ten threads cost 1%. |
| Clear only unwritten columns | On M5 Max this cost 2% on 16-bit mammograms but gained 1.5% on 512² CT slices. Both gained on x86-64. |
| Use one reader per component | At 10–11 threads classic RGB gained 11–19% at 18000 × 12000 and 8–13% at 5661 × 8287. Smaller tiles lost 1–11% on ten threads. One reader won by 4–7% on eight. |
| Pipeline HT rows | At width 4096 on 10–18 threads, 256 rows matched 512 within 1% and used 48 vs 72 MiB. At 128 rows, 36 MiB cost 3–10% more time. Halving 116-row batches at width 18000 cost 2–5%. |
| Parallelize tiles | For a 1024² quarter-resolution window over 25 classic tiles, tile throughput relative to parallel bands was 0.89× on four threads, 1.03–1.07× on eight and 1.8× on 18. |
| Budget per tile | Tiles at least 512² peaked near 9.4 bytes/sample vs 15 for 64². One row of a 256² tile used 1,800 bytes per output sample but only 7 per tile sample. |
| Spread first-touch faults | On 4096 × 2048 RGB the first decode gained 10–15% on 4–10 threads. At 18, system time quadrupled and HTJ2K lost 3–7%. |
| Convert reversible samples | On M5 Max with one worker per core, converting integer rows before the inverse color transform cost up to 5% on RGB8. A separate shift and copy pass on 18 threads cost up to 20% on small images. |

## Encoding and transcoding

| Workload | Observation |
| --- | --- |
| M5 Max encoder handoff | Moving work to the pool cost 5% for 128² RGB8 (48 KiB) and saved 14% for 256² Gray8 HTJ2K (64 KiB). |
| M4 sub-band encoding | Two 64² blocks took 30 µs serially vs 35–80 µs on ten threads. Four blocks benefited from parallelism. |
| M4 packet formation | Ten threads cost about 100 µs to wake and join. At 6,144 blocks, both state construction and header formation saved about 80 µs each. |
| M4 tile copies | 2.2 MB took 137 µs serially vs 145–161 µs on ten threads. At 12.2 MB the times were 740 and about 550 µs. |
| Tier-1 scheduling | Fixed chunks scaled only 1.9× on ten cores. Queuing paid off from two blocks per worker on both test hosts. |
| Forward wavelet | Doubling the strip width for wide rows gave a 30% gain on 4096-wide planes. |
| Quality probes | Retaining the transform across quality decodes showed no time gain on 4096² RGB and raised peak memory. |
| M4 Pro JPEG to HTJ2K | At 224² with 4:2:0 sampling, the 9/7 lifting step took 1.9 ms in parallel at a 64² cutoff vs 0.40 ms serially. |

## JPEG and Metal

- In JPEG entropy decoding, spilling DC predictors during skips or restarts
  cost 1–3%. A kernel-local 4:4:4 pixel block cost 2–4% on x86. Rebuilding
  row state on AArch64 added 7% more instructions and 7–30% more stack
  accesses. Inlining scalar IDCT into AVX2 4:4:4 loops cost about 3%.
- On an M4 Pro with a 16-core GPU and 12 CPU cores, assigning 8–9 of 24 Kodak
  images to the CPU gave the best cooperative split at full worker count.
  At ten images the CPU limited throughput. For 64–3,072 HT blocks, the
  VLC kernel performed best with 40–150 SIMD groups.
- The classic cleanup cost model correlated with single-thread decode time
  at r = 0.985 on lossless 5/3 photographs. The SIMD group weights and
  occupancy limit came from the 16-core M4 Pro GPU.
- A shared reconstruction dispatch per level cut GPU time by about 11%
  against per-image reconstruction for 16 images of 1024² with fused lifting.
- Separate Tier-1 dispatches per tile and component took 360 ms on a 2048²
  RGB8 image in 256² tiles. For 16384² classic Gray8 in 1024² tiles, GPU-only
  block decoding took 570 ms against 500 ms on the CPU.
- Mapping new Metal buffers cost about 0.75 ms for a 29 MB output and
  0.26 ms per JPEG batch of 16 RGB tiles at 512². Pooling a small batch of
  64 RGB tiles at 16² increased latency by 9–17%.

### Metal RGB8 batches

This section and the Metal HTJ2K sections below used a 40-core M5 Max and
synthetic images. We did not measure pathology slides or other patient
images. Paired comparisons alternated the two builds in the `gpu-quick`
profile. Unless noted, images had three decomposition levels, two guard bits
and 64 × 64 code blocks, and decoded to tightly packed NHWC output. For
image `i` and channel `c`, both zero-based, the patterns were:

- Textured: `(7x + 9y + 43c + i + noise) mod 256`. The noise was the low six
  bits of xorshift32 (13, 17, 5), seeded with `0xABCDEF01 + i` and advanced
  once per sample.
- Noise: the full low byte of each xorshift32 sample.
- Flat: `110 + 18c + i`.
- Mixed: textured with a flat 384 × 384 upper-left corner.
- Mostly flat: textured only in the bottom-right 256² region.

Fusing the last 5/3 level with the reversible color transform and RGB8
packing avoids writing and reading three float planes. That traffic is 24
logical bytes per pixel, or 384 MiB for 16 images of 1024². Moving the last
vertical interpolation into the output step gave no consistent further gain.

Each cell gives median ms per batch, **separate / fused**. GPU times cover
the prepared batch's command buffers. Wall times include preparation on a
warm `MetalBatchDecoder`.

| 16 distinct images | GPU | Prepare and decode |
| --- | ---: | ---: |
| 512² textured | 0.704 / 0.605 | 1.135 / 1.020 |
| 512² mixed | 0.677 / 0.578 | 1.100 / 0.986 |
| 512² flat | 0.631 / 0.523 | 1.005 / 0.882 |
| 1024² textured | 2.595 / 1.992 | 3.215 / 2.595 |

We discarded runs that overlapped another GPU benchmark and took the median
of 10 paired rounds. Each round used four warmups and the median of 21 wall
or 13 GPU samples per variant. Outputs matched the source pixels and the
previous Metal decoder byte for byte.

#### CPU and Metal on the same batches

Median ms from in-memory codestreams to completed RGB8 output, including
preparation on each call. The CPU columns use `CpuBatchDecoder` with one
worker or the default 18-worker pool. `MetalBatchDecoder` also had the
18-thread host pool. The last column adds one `download_into` per surface
into a reusable CPU buffer. [Streams](#metal-htj2k-streams) covers later 5/3
changes.

| Input | Images | CPU 1 | CPU 18 | Metal resident | Metal to CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| HT 5/3 textured 256² | 16 | 4.246 | 0.756 | 0.596 | 0.652 |
| HT 5/3 textured 512² | 16 | 19.693 | 2.328 | 0.988 | 1.196 |
| HT 5/3 textured 512² | 32 | — | 4.050 | 1.559 | 1.942 |
| HT 5/3 textured 512² | 64 | — | 7.578 | 2.703 | 3.467 |
| HT 5/3 textured 1024² | 16 | 73.022 | 7.950 | 2.588 | 3.338 |
| HT 5/3 mixed 512² | 16 | 18.373 | 2.193 | 1.012 | 1.194 |
| HT 5/3 flat 512² | 16 | 11.970 | 1.588 | 0.863 | 1.060 |
| HT 9/7 textured 512² | 16 | 21.887 | 2.518 | 1.170 | 1.366 |
| Classic 5/3 textured 512² | 16 | 453.324 | 33.930 | 31.849 | 32.058 |

Each batch held distinct images. In the `gpu-quick` profile, we ran the
three multi-threaded cases in all six orders, warmed each for 150 ms, took
the median of 17 calls (five for classic) and then the median across orders.
The single-worker run used a separate process with one Rayon thread, three
warmups and seven timed calls. Outputs matched byte for byte, and Metal
reported GPU Tier-1 for every batch.

### Metal HTJ2K cleanup

In a 64-column block each of the 32 SIMD lanes gets two columns. Compiling
those bounds into the magnitude and sign pass (MagSgn) removed the
partial-column checks. The 16-image 512² batches had 3,072 coded blocks of
this width when textured, 2,352 when mixed and only 47 when flat.

Median ms per batch, **general / specialized**, with the fused 5/3 output
path in both builds. MagSgn is the difference between GPU times through
Tier-1 and through the preceding MEL/VLC pass. Wall time includes
preparation and GPU completion on a warm decoder, with the pixels left on
the GPU.

| Input | Images | MagSgn | GPU total | Wall time |
| --- | ---: | ---: | ---: | ---: |
| 5/3 textured 512² | 16 | 0.144 / 0.112 | 0.598 / 0.569 | 1.037 / 1.010 |
| 5/3 mixed 512² | 16 | 0.102 / 0.084 | 0.564 / 0.549 | 0.996 / 0.976 |
| 9/7 textured 512² | 16 | 0.144 / 0.113 | 0.712 / 0.684 | 1.145 / 1.137 |
| 5/3 textured 1024² | 16 | 0.582 / 0.574 | 1.982 / 1.983 | 2.557 / 2.556 |
| 5/3 textured 512² | 64 | 0.580 / 0.571 | 1.974 / 1.971 | 2.665 / 2.685 |

We took medians over ten paired GPU rounds of 13 samples per stage and 12
paired wall rounds of five sets of 21 samples, excluding warmups. With
process launch order reversed, 16 textured 512² images took 1.038 / 1.009 ms
and the slowdown at 64 images narrowed to 2.685 / 2.689 ms. Neither large
workload showed a clear wall-time gain.

Across 18 synthetic cases, all 210,759,519 output bytes matched the CPU and
the previous Metal shader. Packing two quad descriptions into one word
slowed the serial VLC pass by more than it saved.

### Metal HTJ2K reconstruction

We tested two changes against the decoder with both changes above. For
individual images, threads reconstruct output directly from LL samples where
all nine final detail maps, including the lifting halo, are zero. For dense
batches of at least 16,777,216 pixels, the final details are stored as
16-bit pairs, which halves their payload. The table gives median wall time
in ms from in-memory codestreams to completed Metal RGB8 output, including
preparation.

| 5/3 input | Images | Before | After |
| --- | ---: | ---: | ---: |
| Flat 2048² | 1 | 0.753 | 0.501 |
| Mostly flat 2048² | 1 | 0.798 | 0.562 |
| Mixed 2048² | 1 | 1.455 | 1.369 |
| Flat 1024² | 1 | 0.468 | 0.397 |
| Textured 1024² | 1 | 0.611 | 0.614 |
| Textured 512² | 16 | 1.019 | 1.031 |
| Mixed 512² | 16 | 0.990 | 0.998 |
| Textured 512² | 64 | 2.667 | 2.614 |
| Textured 1024² | 16 | 2.550 | 2.491 |
| Noise 1024² | 16 | 2.568 | 2.477 |

We ran ten paired rounds per case. After warming both processes, each round
took the median of five sets of 21 calls, with four warmups per set. Single
images used a new decoder per call. Batches used `decode_batch` on a warm
decoder with distinct images. Across 36 cases all 383,354,707 bytes matched
the previous Metal decoder and CPU output.

For 16 textured 1024² images, 16-bit details cut GPU time from 1.987 to
1.883 ms. With the launch order reversed, wall time was 2.552 / 2.471 ms for
that case and 1.007 / 1.030 ms for 16 textured 512² images, which kept float
coefficients and were slightly slower in both runs.

These experiments did not justify changing the decoder:

- Checking zero rows after loading them, or skipping just the vertical
  prediction, cost more than it saved on mixed images.
- Combining HT cleanup and 5/3 synthesis for 256 independent 60² outputs,
  each from three 30² detail blocks, took 107 µs with device scratch or
  149 µs with threadgroup scratch, against 75 µs for separate GPU passes.
  At 512² with 64² blocks, decoding every block touched by each synthesis
  tile would visit 48 distinct detail blocks 432 times per component.
- Encoding MEL state as an integer index or packing state transitions into a
  lookup table gave no consistent full-decode gain. Counting trailing zeros
  to decode residual prefixes increased GPU time through VLC by 16% on 16
  textured 512² images.

#### HTJ2K to MPSGraph

A variant of
[`direct_handoff`](../crates/j2k-mpsgraph/benches/direct_handoff.rs) decoded
16 distinct prepared images, normalized each RGB8 sample as `(x - 128) / 64`
in F32 and returned the mean square per image. Times are median ms including
graph completion and score readback, over 41 calls per path in rotating
order after eight warmups each. The differences measure the handoff cost for
this graph only.

| Texture | Read back and upload | Use completed Metal buffer | Queue decode and graph together |
| --- | ---: | ---: | ---: |
| 512² | 1.936 | 1.103 | 1.106 |
| 1024² | 5.950 | 2.608 | 3.067 |

In a separate check of the queued graph, all 62,914,560 input RGB bytes and
all F32 bit patterns of the normalized tensors matched the CPU.

### Metal HTJ2K streams

We cycled through 192 different RGB8 images in 12 batches of 16 to exceed
the 128-entry plan cache. We made three changes in turn and compared each
with the build before it:

1. Heaps: reuse larger input heaps, pack large payloads in parallel and skip
   coverage grids for complete block rows.
2. Registers: keep 5/3 rows in registers on complete grids with even
   dimensions and origins, and copy adjacent HT cleanup blocks together.
3. Pages: read large inputs from their original pages and store all 5/3
   bands and intermediate planes in 16 bits.

Each cell gives median ms per batch over eight alternating rounds,
**before / after**, from in-memory codestreams through the final wait.
Queued runs submitted two batches before waiting for the oldest. The CPU
copy adds one `download_into` per surface. Repeated runs queued a single
prepared batch and exclude preparation.

| 5/3 texture | Change | Sync | Queued | Queued with CPU copy | Repeated |
| --- | --- | ---: | ---: | ---: | ---: |
| 256² | Heaps | 0.992 / 0.791 | 0.532 / 0.402 | 0.583 / 0.460 | — |
| 256² | Registers | 0.776 / 0.700 | 0.397 / 0.375 | — | — |
| 256² | Pages | 0.717 / 0.698 | 0.383 / 0.379 | — | — |
| 512² | Heaps | 2.013 / 1.504 | 1.276 / 0.818 | 1.400 / 0.964 | < 1% change |
| 512² | Registers | 1.497 / 1.290 | 0.809 / 0.721 | 0.960 / 0.871 | 0.606 / 0.479 |
| 512² | Pages | 1.308 / 1.224 | 0.753 / 0.605 | 0.920 / 0.836 | 0.475 / 0.369 |
| 1024² | Heaps | 5.031 / 3.765 | 2.947 / 2.060 | 3.976 / 3.076 | < 1% change |
| 1024² | Registers | 3.914 / 3.037 | 2.064 / 1.818 | 3.098 / 2.855 | 1.886 / 1.349 |
| 1024² | Pages | 2.974 / 2.815 | 1.822 / 1.479 | 2.608 / 2.279 | 1.345 / 1.108 |

Measured separately on the same inputs, CPU decode with 18 workers took
0.779 ms at 256², 2.366 ms at 512² and 7.998 ms at 1024². With all three
changes, the 1024² queue delivered 11,345 MP/s. Median batch latency across
rounds was 2.92 ms.

| Other queued inputs | Heaps | Registers | Pages |
| --- | ---: | ---: | ---: |
| Mixed 512² | 0.912 / 0.690 | 0.671 / 0.630 | No consistent change (won 4 of 8) |
| Flat 512² | Stayed at 0.54 | 0.540 / 0.422 | No consistent change (won 4 of 8) |
| Textured 513² | 1.376 / 0.913 | 0.876 / 0.803 | — |

All output matched the source pixels byte for byte. The first two
comparisons each checked 1,246,298,688 bytes. To run the sync, queued and
prepare-ahead schedules, use
`cargo bench --profile gpu-quick -p j2k-metal --bench decode_stages -- metal_ht_stream`.
One benchmark iteration covers all 12 batches.

With the heap change, GPU command intervals at 1024² covered 66% of the
queued timeline before and 94% after. These timestamps don't measure core
occupancy. A third submission in flight cut throughput by 8%. Preparing
batches on another thread behind a one-batch channel took 0.357 ms at 256²,
0.766 ms at 512² and 2.136 ms at 1024². The highest Metal allocation sampled
after submission rose from 812 to 1,018 MiB during heap growth and settled
at 890 MiB. The copy pool uses up to eight extra threads.

With rows in registers, the final RGB8 kernel needs one threadgroup barrier
instead of eleven. On an interior 60 × 60 tile, logical threadgroup reads
and writes fell from 264,960 to 32,256 bytes, excluding register spills. The
final RGB stage for 16 textured 1024² images fell from 0.96 to 0.45 ms,
timed on prefixes of the same packed 5/3 path over 49 alternating rounds
with a prepared batch. Removing the last barrier by recomputing overlapping
rows took 0.51 ms. Copying adjacent blocks together saved a further 10% of
queued wall time at 1024². Planning each image in parallel slowed 512².

Registering pages for synchronous calls slowed some workloads, so the first
submission keeps the copy path. Across three 1024² runs of 12, 36 and 48
batches, 93 of 96 submissions used mapped pages. Each mapped batch averaged
52.06 MB of payload, 0.51 MB of copied ends and a 98 KB address table.
Including the first batch of each run, payload copying fell by about 96%.
The largest Metal allocation sample after submission fell from 1,022 to
865 MiB.

The 16-bit planes cover dense, aligned 5/3 batches of two or three levels
with at most 12 bitplanes, where stored magnitudes are at most `7 × 4095 + 12`. They save
108 MiB of logical traffic per batch of 16 images at 1024² and start at
4,194,304 pixels per batch. Packing just the last details keeps its
16,777,216 pixel threshold. Sharing one validated offset across the four
bands removed four bounds checks and cut a repeated 1024² batch from 1.205
to 1.108 ms.
