# The J2K Book

Start with [a first decode and encode](getting-started.md). For signatures
and error types, see the [Rust API](https://docs.rs/j2k).

## Chapters

| Task | Guide |
| --- | --- |
| Read images, regions, tiles, batches, or wavelet bands | [Decoding](decoding.md) |
| Write JPEG 2000 or HTJ2K and choose a quality or size target | [Encoding](encoding.md) |
| Convert JPEG to HTJ2K from DCT coefficients | [Transcoding](transcoding.md) |
| Read, write, or crop JPEG | [JPEG](jpeg.md) |
| Choose a CPU, CUDA, or Metal backend | [GPU decoding and encoding](gpu.md) |
| Decode into Burn tensors or MPSGraph | [Machine learning](machine-learning.md) |
| Use Python, C, C++, or the CLI | [Bindings](bindings.md) |
| Serve regions with Cantaloupe | [Serving IIIF images](iiif.md) |

## Reference

- [Format support](format-support.md) and [T.803 conformance](conformance.md)
- [Performance](performance.md) and [environment variables](environment-variables.md)
- [API stability](stability.md) and [release notes](https://github.com/frames-sg/j2k/releases)

## Elsewhere

- [Contributor book](../contributor-book/README.md)
- [Reporting a vulnerability](../SECURITY.md)
