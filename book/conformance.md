# Conformance

The JPEG 2000 conformance suite (ISO/IEC 15444-4:2024, ITU-T T.803 v3)
groups codestreams and reference images by profile and class. To qualify
for a class, a decoder must pass every case within its sample tolerance.
Release reports cover CPU and Metal. An approved CUDA waiver defers the
CUDA report until after publication.

## What J2K covers

| CPU decoder | Classes and readers |
| --- | --- |
| JPEG 2000 Part 1 | Profile-1 Cclass-1 and Cclass-1HF, Annex G JP2 |
| HTJ2K Part 15 | DS1-HM Cclass-1h at MMAGB 15 (includes DS1-HT, DS0-HM, DS0-HT), Cclass-1HFh at MMAGB 20, Annex G JPH at MMAGB 15 |

CUDA and Metal reports cover the same classes separately. Claims apply
only to the named classes for each release. T.803 v3 has no Cclass-2h
test set. [Part 2 support](format-support.md) is limited to the
JP2-compatible JPX input required by Annex G.

## Results

See [GitHub Releases](https://github.com/frames-sg/j2k/releases) for
per-release reports.

| Backend | Platform | Cases passed | Where the cases ran |
| --- | --- | --- | --- |
| CPU | Linux x86-64, macOS arm64, Windows x86-64 | 160 of 160 on each | CPU |
| CUDA | NVIDIA GeForce RTX 4070 SUPER | 160 of 160 | 81 partly on the GPU, 79 on the CPU |
| Metal | Apple M4 | 160 of 160 | 81 partly on the GPU, 79 on the CPU |

The 160 cases are 90 Part 1 cases (decoder and JP2) and 70 Part 15 cases: 60
codestream comparisons and the ten Annex G JPH families. No case was skipped.
For each Part 15 test set, the suite picks the largest BMAGB that does not
exceed the class's MMAGB.

On a GPU backend, parsing always runs on the CPU, and so does Annex G JP2
color and component handling. In the 81 hybrid cases, the GPU runs the
stages it supports among block decoding, dequantization, the inverse wavelet
transform, the color transform, and output. No case runs entirely on the GPU.
Which stages ran where comes from dispatch counters recorded during the run.

The reports also cross-check one codestream with OpenJPEG: `p0_13.j2k`, which
has 257 components and uses the multi-component transform, is decoded by both
and its component metadata and samples compared before any T.803
normalization.

## Encoder checks

T.803 treats encoder testing as informative, so these results are not part of
the conformance statement. The implementation statements for the CPU, CUDA,
and Metal encoders, and the test matrix, are in `corpus/j2k-conformance/`.

For the Annex D legality check, the OpenJPEG build pinned for T.804
decodes 55 of 56 CPU cases and all 35 CUDA and Metal cases. OpenJPEG
rejects HTJ2K blocks with RGN markers. The remaining CPU case uses
OpenHTJ2K to check ROI interoperability and has no T.804 result.

Lossless output must match the source. J2K defines its own lossy rate
and PSNR checks. Reports identify the backend for each stage.

## Gaps in the suite

Of the 94 T.803 codestreams, 18 change a component's wavelet with a
main-header COC marker. None sets COD or COC in a tile-part header.
J2K tests tile-part COD, COC, QCD, and QCC precedence separately, including
tiles with different wavelets, decomposition levels, and component
transforms. Two-tile streams built from OpenJPEG encodes match OpenJPEG
2.5.4 on decode.

T.803 measures neither robustness nor speed. See [fuzzing](../contributor-book/testing.md#fuzzing)
and [Performance](performance.md).

## Running the suite

The test codestreams are copyrighted, so they aren't in the repository.
`fetch` downloads them from the URL pinned in
`corpus/j2k-conformance/t803-v3.toml`, checks every hash, and unpacks them
under `target/t803/`:

```bash
cargo xtask t803 fetch
cargo xtask t803 run --iut cpu --suite all
cargo xtask t803 run --iut cuda --suite all    # Linux with an NVIDIA GPU
cargo xtask t803 run --iut metal --suite all   # macOS
```

`--suite` also accepts `part1` or `part15`. Reports, in JSON and Markdown, go
to `target/t803/reports/`. `run` refuses a working tree with uncommitted
changes or untracked files unless you add `--development`, which marks the
reports as development runs.

How the runner works and how release reports are verified is described in
the [contributor book](../contributor-book/testing.md).
