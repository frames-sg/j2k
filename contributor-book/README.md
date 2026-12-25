# The J2K contributor book

For your first change, read the [contribution guidelines](../CONTRIBUTING.md)
and [set up your toolchain](getting-started.md). For API usage, see the
[J2K Book](../book/README.md).

## How the workspace is organized

The `j2k` crate exposes the Rust API. The CPU engine lives in `j2k-native`.
See [Architecture](architecture.md) for the GPU backends, bindings, tools,
and dependency rules.

## Chapters

| Task | Guide |
| --- | --- |
| Build a crate or binding | [Getting started](getting-started.md) |
| Trace JPEG decoding and routing on Metal | [Metal JPEG decoder](metal-jpeg-decoder.md) |
| Choose tests, fixtures, fuzz targets, and conformance checks | [Testing](testing.md) |
| Compare codecs or reproduce measurements | [Benchmarks](benchmarks.md) |
| Check PR requirements and GPU coverage | [CI and GPU validation](ci.md) |
| Update API snapshots and check compatibility | [Public API changes](public-api.md) |
| Validate and publish a release | [Releasing](releasing.md) |
| Configure tests, benchmarks, and xtask | [Environment variables](environment-variables.md) |
| Edit a guide, crate README, or changelog | [Writing documentation](documentation.md) |
