# Metal HTJ2K batch measurements

These measurements used a 40-core M5 Max. [Real images](#real-images)
covers H&E slides and photographs. The other sections used synthetic images.
Paired comparisons alternated the two builds in the `gpu-quick` profile.
Unless noted, images had three decomposition levels, two guard bits and
64 × 64 code blocks, and decoded to tightly packed NHWC output. For image `i`
and channel `c`, both zero-based, the synthetic patterns were:

- Textured: `(7x + 9y + 43c + i + noise) mod 256`. The noise was the low six
  bits of xorshift32 (13, 17, 5), seeded with `0xABCDEF01 + i` and advanced
  once per sample.
- Noise: the full low byte of each xorshift32 sample.
- Flat: `110 + 18c + i`.
- Mixed: textured with a flat 384 × 384 upper-left corner.
- Mostly flat: textured only in the bottom-right 256² region.

## Real images

All the changes on this page together, against the decoder without them. Each
cell gives median ms per batch of 16 RGB8 images, **before / after**, from
in-memory codestreams to completed Metal output. Slide tiles are 512² unless
noted.

| Input | Queued | Sync | CPU | Queued, five levels |
| --- | ---: | ---: | ---: | ---: |
| GT450, tissue | 1.044 / 0.715 | 1.691 / 1.546 | 2.476 | 1.111 / 0.814 |
| AT2, tissue | 1.010 / 0.755 | 1.699 / 1.366 | 2.472 | 1.075 / 0.813 |
| S360, tissue | 1.152 / 0.693 | 1.875 / 1.542 | 2.458 | 1.263 / 0.812 |
| Philips, tissue | 1.019 / 0.747 | 1.640 / 1.410 | 2.487 | 1.099 / 0.817 |
| CPTAC, tissue | 1.108 / 0.695 | 1.850 / 1.489 | 2.512 | 1.188 / 0.816 |
| CMU-1, tissue | 1.229 / 0.694 | 2.128 / 1.641 | 2.446 | 1.321 / 0.840 |
| GT450, region | 0.901 / 0.729 | 1.521 / 1.370 | 2.376 | 0.952 / 0.818 |
| AT2, region | 0.932 / 0.676 | 1.560 / 1.085 | 2.477 | 0.991 / 0.776 |
| S360, region | 1.046 / 0.729 | 1.687 / 1.415 | 2.487 | 1.109 / 0.814 |
| Philips, region | 0.805 / 0.595 | 1.380 / 1.043 | 2.340 | 0.846 / 0.669 |
| CPTAC, region | 1.044 / 0.706 | 1.726 / 1.463 | 2.494 | 1.102 / 0.788 |
| CMU-1, region | 0.894 / 0.734 | 1.490 / 1.301 | 2.419 | 0.928 / 0.796 |
| GT450, tissue 1024² | 2.898 / 1.716 | 4.422 / 2.801 | 8.358 | 2.960 / 1.842 |
| S360, tissue 1024² | 3.149 / 1.616 | 4.912 / 2.682 | 8.412 | 3.215 / 1.772 |
| CMU-1, tissue 1024² | 3.173 / 1.821 | 4.852 / 2.987 | 8.302 | 3.317 / 1.906 |
| Kodak 512² crops | 1.078 / 0.705 | 1.803 / 1.383 | 2.492 | 1.143 / 0.813 |
| Kodak 768 × 512 | 1.022 / 0.683 | 1.353 / 1.013 | 3.452 | 1.042 / 0.694 |

Queued batches of tissue tiles took 25% to 44% less time at 512² and 41% to
49% less at 1024². Slide regions took 18% to 32% less and Kodak images 33% to
35% less. Files with five levels keep intermediate planes in float and
usually saved a few points less. At three levels, queued Metal decoding was
3.3 to 5.2 times as fast as the CPU after the changes.

- **Tissue** sets are 192 random tiles that are mostly tissue. **Region** sets
  are 12 runs of 16 neighboring tiles, 8% to 36% tissue, so they include
  blank background. The slides are four from PLISM, one from CPTAC and
  OpenSlide's CMU-1. We cut level-0 pixels and encoded them as lossless HTJ2K.
- **Kodak** sets use the 24 images and their flips, with portrait images
  rotated. The 96 full images fit the plan cache; the other sets don't.
- Queued runs submitted two batches before waiting for the oldest. Sync runs
  waited for each batch. The CPU column uses `CpuBatchDecoder` with 18 workers.
- We took medians over four alternating processes per build, each reporting
  the median of repeated passes. In every set, each queued run after the
  changes beat every run before them. Sync times varied more, and the two
  builds overlapped for GT450 tissue.

Real tissue is easier to compress than our textured pattern: 9 to 16 bits per
pixel against 25. The pattern therefore overstates the savings. In the same
run it took 53% less time at 512² and 56% less at 1024². Every decoded pixel
matched the source in both builds.

## Metal RGB8 batches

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

### CPU and Metal on the same batches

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

## Metal HTJ2K cleanup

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

## Metal HTJ2K reconstruction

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

### HTJ2K to MPSGraph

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

## Metal HTJ2K streams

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
with at most 12 bitplanes, where stored magnitudes are at most
`7 × 4095 + 12`. They save 108 MiB of logical traffic per batch of 16 images
at 1024² and start at 4,194,304 pixels per batch. Packing just the last
details keeps its 16,777,216 pixel threshold. Sharing one validated offset
across the four bands removed four bounds checks and cut a repeated 1024²
batch from 1.205 to 1.108 ms.
