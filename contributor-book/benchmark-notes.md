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
