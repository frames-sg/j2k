# j2k-c module layout

`j2k-c` exposes the workspace codecs through a C ABI and a C++ wrapper.

| Path | Responsibility |
| --- | --- |
| `src/abi.rs` | Fixed-width C values and versioned structs |
| `src/ffi.rs` | Raw pointers, handle ownership, struct-header checks, catching panics |
| `src/decoder.rs` | The owned decoder: one cached prepared request, limits, native sample copies, the decoder's own thread pool, and the optional persistent Metal session |
| `src/operations.rs` | Exact region planning and decoding, sRGB output, operation limits and cancellation |
| `src/rows.rs` | Row streaming through the caller's callback |
| `src/encode.rs` | Lossless and lossy encoding, JP2/JPH wrapping |
| `src/jpegls.rs` | JPEG-LS inspection, decoding and encoding through `j2k-jpegls` |
| `src/rle.rs` | DICOM RLE frames through `j2k-tilecodec` |
| `src/error.rs` | Mapping codec and batch errors to status codes, bounded messages |
| `include/j2k.h` | The C API, mirroring the structs in `src/abi.rs`; compiled by a separate consumer test |
| `include/j2k.hpp` | Header-only C++ ownership and exceptions |
| `native/` | C and C++ examples, and the consumer tests run against an installed package |
| `cmake/`, `pkgconfig/` | CMake package and pkg-config templates |
| `scripts/package.py` | Builds the shared library and the relocatable package, optionally as an archive with a `.sha256` file, and collects dependency license notices |
| `scripts/test_package.py` | Checks an archive's checksum, unpacks it into a new directory, and builds and runs the consumer tests and examples against it |

`j2k` owns parsing, support checks, geometry, preparation, entropy decoding,
inverse transforms, color interpretation and encoding. The adapter keeps
input and workspaces in `EncodedImage`, `CpuBatchDecoder` and `PreparedBatch`.
It uses `J2kDecoder` for row streaming and sRGB regions.

The `metal` feature enables a persistent `j2k-metal` session for explicit
full-image decodes. Default packages are CPU-only. Metal copies the result
into caller storage. Free encoded output with `j2k_buffer_free`.

An explicit worker count gives the decoder its own Rayon pool.
See the [API reference](api.md) for limits and defaults.

All raw-pointer code stays in `src/ffi.rs`, and every unsafe block says what
it assumes about storage and ownership. The ABI uses opaque handles,
fixed-width status values, size and version headers, and per-call error
structs owned by the caller. No Rust enum, string, vector or panic crosses
it.

`include/j2k.h` is maintained by hand alongside the Rust declarations. A
layout change needs layout tests and a C and C++ consumer build. Don't add an
ABI symbol without documenting its ownership and errors in `docs/api.md` and
adding a test that calls it the way a C caller would.

Ship `j2k-c` as a native package only. `scripts/package.py` never uploads
its output. Keep [supported configurations](supported.md) in sync with the
bindings.
