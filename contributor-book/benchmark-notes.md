# Codec tuning measurements

These historical measurements explain CPU and GPU thresholds. The original
runs used different workloads and hosts. Some lack a recorded host or build
profile. Use the [benchmark procedure](benchmarks.md) to retest a threshold.
For published comparisons and GPU routing results, see
[Performance](../book/performance.md#how-auto-routing-thresholds-are-chosen).

## CPU decode

### Packing predicted 5/3 rows

The narrow RGB8 path sends odd rows directly through the inverse color
transform and pack. Skipping one 16-bit write and read per component on
half the rows saves 6 MiB of logical traffic for a 1024² image. On the M5
Max, median serial decode time was 2.771 ms before and 2.759 ms after.
The change won eight of twelve alternating pairs. We used 101 timed
decodes per round after 12 warmups, a reused decoder context and the
three-level HTJ2K texture below with xorshift seed `0x12345678`.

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

On a 40-core M5 Max, fusing the last 5/3 level with the reversible color
transform and RGB8 packing saved three float planes. Writing and reading
those planes costs 24 logical bytes per pixel, or 384 MiB for 16 images
of 1024². Moving the last vertical interpolation into the output step
gave no consistent additional gain, so we kept the original lifting order.

Each cell gives median ms per batch, **separate / fused**. GPU times cover
the prepared batch's command buffers. Wall times include preparation on a
warm `MetalBatchDecoder`. The last column includes two copies per surface.
`as_bytes()` already returned an owned vector on Metal, and `to_vec()`
copied it again. See the single-copy comparison below.

| 16 distinct images | GPU | Prepare and decode | With two CPU copies |
| --- | ---: | ---: | ---: |
| 512² textured | 0.704 / 0.605 | 1.135 / 1.020 | 1.532 / 1.457 |
| 512² mixed | 0.677 / 0.578 | 1.100 / 0.986 | 1.521 / 1.420 |
| 512² flat | 0.631 / 0.523 | 1.005 / 0.882 | 1.428 / 1.321 |
| 1024² textured | 2.595 / 1.992 | 3.215 / 2.595 | 4.540 / 3.936 |

We used synthetic HTJ2K images with three decomposition levels, two guard
bits and tightly packed NHWC output. For image `i` and channel `c`, both
zero-based, the texture was `(7x + 9y + 43c + i + noise) mod 256`. Noise
used the low six bits of xorshift32 (13, 17, 5), seeded with
`0xABCDEF01 + i` and advanced once per sample. Flat pixels were
`110 + 18c + i`. Mixed images had a flat 384 × 384 upper-left corner.

We alternated order in the `gpu-quick` profile and discarded runs that
overlapped another GPU benchmark. We took the median of 10 paired rounds
for GPU and resident output and eight with a CPU copy. Each round used
four warmups and the median of 21 wall or 13 GPU samples per variant.
Outputs matched the source pixels and the previous Metal decoder byte for
byte. We did not measure pathology slides in this run.

#### CPU and Metal on the same batches

Median ms from in-memory codestreams to completed NHWC RGB8 output, including
preparation on each call. The CPU columns use `CpuBatchDecoder` with one
worker or the default 18-worker pool. Metal used `MetalBatchDecoder` with
the 18-thread host pool. The last column adds one `download_into` per
surface into a reusable CPU buffer. All outputs matched byte for byte.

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

We reused the synthetic patterns and `gpu-quick` profile above. Each batch
contained distinct images. We ran the three multi-threaded cases in all six
orders, warming each for 150 ms before taking the median of 17 calls (five
for classic), then taking the median across orders. The single-worker run
used a separate process with one Rayon thread, three warmups and seven
timed calls. Metal reported GPU Tier-1 for every batch.

### Metal HTJ2K cleanup

On the same M5 Max, a 64-column block gives each of the 32 SIMD lanes two
columns. Compiling those bounds into the magnitude and sign pass (MagSgn)
removed the need to check for a partial column. The textured 16-image
512² batch had 3,072 coded blocks of this width, the mixed batch had 2,352
and the flat batch had only 47.

Median ms per batch, **general / specialized**, using the RGB fixtures
above with the fused 5/3 output path enabled in both builds. MagSgn is
the difference between GPU times through Tier-1 and through the preceding
MEL/VLC pass. Wall time includes preparation and GPU completion on a warm
decoder. The pixels stayed on the GPU during timing.

| Input | Images | MagSgn | GPU total | Wall time |
| --- | ---: | ---: | ---: | ---: |
| 5/3 textured 512² | 16 | 0.144 / 0.112 | 0.598 / 0.569 | 1.037 / 1.010 |
| 5/3 mixed 512² | 16 | 0.102 / 0.084 | 0.564 / 0.549 | 0.996 / 0.976 |
| 9/7 textured 512² | 16 | 0.144 / 0.113 | 0.712 / 0.684 | 1.145 / 1.137 |
| 5/3 textured 1024² | 16 | 0.582 / 0.574 | 1.982 / 1.983 | 2.557 / 2.556 |
| 5/3 textured 512² | 64 | 0.580 / 0.571 | 1.974 / 1.971 | 2.665 / 2.685 |

We alternated the order of the two shaders in the `gpu-quick` profile.
We took medians over ten paired GPU rounds of 13 samples per stage and
12 paired wall rounds of five sets of 21 samples, excluding warmups.
With process launch order reversed, 16 textured 512² images again took
less time (1.038 / 1.009 ms). At 64 images the small slowdown narrowed
to 2.685 / 2.689 ms. Neither large workload showed a clear wall-time gain.

Across 18 synthetic cases, all 210,759,519 output bytes matched both
the CPU and the previous Metal shader. Packing two quad descriptions
into one word slowed the serial VLC pass enough to outweigh the savings.

### Metal HTJ2K reconstruction

We tested two changes on the 40-core M5 Max against the decoder with both
RGB8 batch fusion and the 64-column MagSgn specialization above. The table
gives median wall time in ms from in-memory codestreams to completed Metal
RGB8 output, including preparation. The images used the same synthetic
5/3 patterns, three decomposition levels and 64 × 64 code blocks as above.

| Input | Images | Before | After |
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

For mostly flat images only the bottom-right 256² region had texture.
Noise used the full low byte of each xorshift32 sample. We alternated
order over ten paired rounds per case in the `gpu-quick` profile. After
warming both processes, we took the median of five sets of 21 calls per
round, with four warmups per set. Single images used a new decoder per
call. Batches used `decode_batch` on a warm decoder with distinct images.
Across 36 cases all 383,354,707 bytes matched the previous Metal decoder
and CPU output. These measurements used no patient images.

For individual images, checking all nine final detail maps including the
lifting halo let a thread reconstruct four output pixels from neighboring
LL samples. Checking zero rows after loading them and skipping just the
vertical prediction both cost more than they saved on mixed images.

For dense batches, storing adjacent signed 16-bit coefficients in one
word halved the final detail payload. The original scratch allocation
stays in place. For 16 textured 1024² images, GPU time fell from 1.987 to
1.883 ms. We kept separate kernels and limited packing to batches of at
least 16,777,216 pixels. A second run with the opposite launch order took
2.552 / 2.471 ms for that case and 1.007 / 1.030 ms for 16 textured 512²
images. The smaller case retained float coefficients and showed a slight
slowdown in both runs.

Two other experiments did not justify changing the decoder.

- Combining HT cleanup and 5/3 synthesis for 256 independent 60² outputs
  took 107 µs with device scratch or 149 µs with threadgroup scratch,
  against 75 µs for separate GPU passes. Each output used three 30²
  detail blocks. At 512² with 64² blocks, decoding every block touched
  by each synthesis tile would visit 48 distinct detail blocks 432 times
  per component.
- Encoding MEL state as an integer index or packing state transitions
  into a lookup table gave no consistent full-decode gain. Counting
  trailing zeros to decode residual prefixes increased GPU time through
  VLC by 16% on 16 textured 512² images.

#### HTJ2K to MPSGraph

We used the existing `j2k-mpsgraph` adapter with a variant of
[`direct_handoff`](../crates/j2k-mpsgraph/benches/direct_handoff.rs).
It decoded 16 distinct prepared images, normalized each RGB8 sample as
`(x - 128) / 64` in F32 and returned the mean square per image. Times
are median ms including graph completion and score readback. We rotated
the order over 41 calls per path after eight warmups each.

| Texture | Read back and upload | Use completed Metal buffer | Queue decode and graph together |
| --- | ---: | ---: | ---: |
| 512² | 1.936 | 1.103 | 1.106 |
| 1024² | 5.950 | 2.608 | 3.067 |

Separately, we read back the input and full normalized tensors from the
queued graph. All 62,914,560 RGB bytes and all F32 bit patterns matched
the CPU. The difference between paths measures the cost of the handoff
for this graph. The adapter already supported both resident paths.

### Metal HTJ2K streams

We cycled through 192 different RGB8 images in 12 batches of 16 to exceed
the 128-entry plan cache. On the same M5 Max, we timed preparation from
in-memory codestreams through completion, including the final wait. Each
cell gives median ms per batch across eight alternating rounds. The paired
columns show **before / after** reusing larger input heaps, packing large
payloads in parallel and skipping coverage grids for complete block rows.

| 5/3 texture | CPU 18 | Metal sync | Metal queued | Prepare ahead | Queued with CPU copy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256² | 0.775 | 0.992 / 0.791 | 0.532 / 0.402 | 0.357 | 0.583 / 0.460 |
| 512² | 2.342 | 2.013 / 1.504 | 1.276 / 0.818 | 0.766 | 1.400 / 0.964 |
| 1024² | 7.968 | 5.031 / 3.765 | 2.947 / 2.060 | 2.136 | 3.976 / 3.076 |

Queued runs submitted two batches before waiting for the oldest. Preparing
ahead added a producer running `prepare_batch` with a one-batch channel.
Only the last column used `download_into` for each surface. At 1024²,
queued throughput reached 8,145 MP/s, with 4.07 ms between starting a
batch and retiring it. A third submission cut throughput by 8%.

At 1024², GPU command intervals covered 66% of the queued timeline before
and 94% after. The union of those intervals took 1.92 ms per batch, so
closing the remaining gaps alone could yield at most about 1.07×. These
timestamps don't measure core occupancy. The highest Metal allocation
sampled after submission rose from 812 to 1,018 MiB during heap growth
and settled at 890 MiB. The copy pool uses up to eight extra threads.

At 512², queued mixed images went from 0.912 to 0.690 ms. Flat images
stayed at 0.54 ms. Textured 513² images went from 1.376 to 0.913 ms.
Reusing one prepared batch already kept the queue busy. Times changed
by less than 1% at 512² and 1024² with two submissions in flight.

We used the synthetic patterns above and checked all 1,246,298,688
output bytes against the source pixels on CPU and both Metal builds.
To exercise the three resident schedules, run
`cargo bench --profile gpu-quick -p j2k-metal --bench decode_stages -- metal_ht_stream`.
One benchmark iteration covers all 12 batches.

#### Keeping 5/3 rows in registers

For complete grids with even dimensions and even origins, each thread
keeps four row pairs in registers. Neighboring SIMD groups exchange three
horizontal pairs per column. The final RGB8 kernel needs one threadgroup
barrier instead of eleven. On an interior 60 × 60 tile, this cuts logical
threadgroup reads and writes from 264,960 to 32,256 bytes. These counts
exclude device memory and any register spills.

For 16 textured 1024² images, the final RGB stage fell from 0.96 to
0.45 ms. We timed prefixes of the same packed 5/3 path on a prepared
batch, alternating order for 49 rounds. Removing the last barrier by
recomputing overlapping rows took 0.51 ms. With the faster GPU path,
copying adjacent HT cleanup blocks together saved a further 10% of
queued wall time at 1024². Planning each image in parallel slowed 512².

We repeated the stream comparison above with both changes enabled.
Times are median ms per batch over eight alternating rounds,
**previous / new**. The last column repeats a single prepared batch
with two submissions in flight. The other columns include preparation.

| Texture | CPU 18 | Sync | Queued | Queued with CPU copy | Repeated |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256² | 0.777 | 0.776 / 0.700 | 0.397 / 0.375 | — | — |
| 512² | 2.350 | 1.497 / 1.290 | 0.809 / 0.721 | 0.960 / 0.871 | 0.606 / 0.479 |
| 1024² | 7.974 | 3.914 / 3.037 | 2.064 / 1.818 | 3.098 / 2.855 | 1.886 / 1.349 |

Queued 512² batches went from 0.540 to 0.422 ms for flat images and
0.671 to 0.630 ms for mixed images. At 513² the last level kept the
general kernel and queued time fell from 0.876 to 0.803 ms. The same
1,246,298,688 output bytes matched the original pixels in both builds.

#### Mapping input pages and packing intermediate planes

On a cache miss with another submission outstanding, Metal can read
whole pages of large, single-chunk HT cleanup inputs directly. A block
that crosses an unaligned end stays contiguous in a copy of that end.
Registering pages for synchronous calls slowed some workloads, so the
first submission keeps the copy path. Cache hits reuse either layout.

Across three 1024² runs of 12, 36 and 48 batches, 93 of 96 submissions
used mapped pages. Each mapped batch averaged 52.06 MB of payload,
0.51 MB of copied ends and a 98 KB address table. Including the first
batch of each run, payload copying fell by about 96%. The largest Metal
allocation sample after submission fell from 1,022 to 865 MiB.

For dense, aligned three-level 5/3 batches with at most 12 bitplanes,
16-bit storage also covers the earlier bands and both intermediate
planes. The maximum stored magnitude is bounded by `7 × 4095 + 12`.
Writing and reading those values saves 108 MiB of logical traffic per
batch of 16 RGB8 images at 1024². The lifting arithmetic and scratch
allocation sizes stay the same. Packing all levels starts at 4,194,304
pixels per batch. Packing just the last details retains the 16,777,216
pixel threshold.

On these full grids, all four bands share the same validated offset.
Using it directly removed four bounds checks and cut the time for a
repeated 1024² batch from 1.205 to 1.108 ms.

We compared the combined changes with the register-based decoder above.
These are median ms per batch on the M5 Max over eight alternating rounds
in `gpu-quick`, **previous / new**. Queued runs include preparation and
retirement with two batches in flight. Repeated runs reuse one prepared
batch. We measured CPU decode separately on the same inputs. Both Metal
builds matched the source pixels byte for byte.

| Texture | CPU 18 | Sync | Queued | Repeated |
| --- | ---: | ---: | ---: | ---: |
| 256² | 0.779 | 0.717 / 0.698 | 0.383 / 0.379 | — |
| 512² | 2.366 | 1.308 / 1.224 | 0.753 / 0.605 | 0.475 / 0.369 |
| 1024² | 7.998 | 2.974 / 2.815 | 1.822 / 1.479 | 1.345 / 1.108 |

At 1024² the queue delivered 11,345 MP/s. Median batch latency across
rounds was 2.92 ms. Including one CPU download per surface, queued time
fell from 2.608 to 2.279 ms at 1024² and from 0.920 to 0.836 ms at 512².
For mixed and flat 512² images we saw no consistent change. The new
decoder won four of eight paired rounds for each pattern.
