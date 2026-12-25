# J2K C

> C and C++ API for [J2K](https://github.com/frames-sg/j2k)

[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

`j2k-c` provides a C ABI over the `j2k` codec, a header-only C++17 wrapper,
and relocatable shared and static packages for CMake and pkg-config. Packaged
applications need no Rust toolchain.

The API inspects and decodes JPEG 2000 and HTJ2K, streams rows, converts
regions to 8-bit sRGB, and encodes raw codestreams, JP2 and JPH. It also
decodes and encodes JPEG-LS and DICOM RLE Lossless frames. See
[Supported configurations](docs/supported.md) for sample layouts, limits and
rejections. The `metal` feature adds full-image Metal decode without CPU
fallback. Slide-container readers are outside this API.

The crate isn't published to crates.io. It ships as the native packages that
`scripts/package.py` builds, attached to each GitHub release.

## Download a prebuilt package

Each [GitHub release](https://github.com/frames-sg/j2k/releases) has packages
for Linux, macOS and Windows with SHA-256 files. The
[quickstart](docs/quickstart.md#download-a-prebuilt-package) lists supported
platforms and shows CMake, pkg-config and runtime deployment.

## Build from source

With the workspace's pinned Rust toolchain, Python 3 and CMake 3.20 or newer,
from the repository root:

```sh
python3 crates/j2k-c/scripts/package.py --output dist/j2k-c
cmake -S dist/j2k-c/examples -B target/examples -DCMAKE_PREFIX_PATH="$PWD/dist/j2k-c"
cmake --build target/examples
target/examples/j2k_decode image.jp2
target/examples/j2k_decode_cpp image.jp2
```

The package holds the headers, the shared library, CMake files, the examples,
these docs, and license notices for every package the library links or builds
with. macOS and GNU/Linux packages also hold the static archive
`lib/libj2k.a` and pkg-config files. Packaging builds for the host (macOS,
GNU/Linux, or x86-64 Windows with Visual Studio's C++ tools), doesn't
cross-compile, and refuses to overwrite an existing output directory or
archive. `--archive tar.gz` or `--archive zip` also writes an archive of the
package and its `.sha256` file; `--name` sets the archive's name.

See [Link your application](docs/quickstart.md#link-your-application) for
CMake and pkg-config examples.

## Metal decode

The default build and the prebuilt packages are CPU-only. On macOS, build with
the `metal` feature to enable strict full-image GPU decoding:

```sh
cargo build -p j2k-c --release --features metal
```

Initialize once per decoder with `j2k_decoder_metal_init`. Subsequent calls
to `j2k_decoder_metal_decode_into` reuse the session and leave the destination
untouched on failure. Both symbols exist in every build. Initialization
returns `J2K_UNSUPPORTED` without Metal. See the [Metal API](docs/api.md#metal-decode)
for C++ calls and error handling.

- [Quickstart](docs/quickstart.md), which is also the package's `README.md`
- [API reference](docs/api.md)
- [Supported configurations](docs/supported.md)
- [Module layout](docs/architecture.md), for contributors
- [Release notes](https://github.com/frames-sg/j2k/releases)

## Development

Rust tests cover the adapter. The native consumer tests build C and C++
programs against an assembled package. Before changing the ABI or packaging,
run:

```sh
cargo clippy -p j2k-c --lib --all-features --locked -- -D warnings
cargo clippy -p j2k-c --tests --examples --all-features --locked -- -D warnings -A clippy::disallowed_methods -A clippy::disallowed_macros
cargo test -p j2k-c --locked
J2K_REQUIRE_METAL_RUNTIME=1 cargo test -p j2k-c --features metal --locked
python3 crates/j2k-c/scripts/package.py --output dist/j2k-c
cargo run -p j2k-c --locked --example make_fixture -- target/fixture.j2c
cmake -S crates/j2k-c/native/tests -B target/native-tests -DCMAKE_PREFIX_PATH="$PWD/dist/j2k-c" -DJ2K_FIXTURE="$PWD/target/fixture.j2c"
cmake --build target/native-tests
ctest --test-dir target/native-tests --output-on-failure
```

The native tests also need pkg-config, except on Windows. To test an archive
the way a consumer uses it, unpacked into a new directory:

```sh
python3 crates/j2k-c/scripts/package.py --name j2k-c-test --archive tar.gz
python3 crates/j2k-c/scripts/test_package.py dist/j2k-c-test.tar.gz --fixture target/fixture.j2c --work target/consumer
```

Keep `include/j2k.h`, the Rust ABI definitions in `src/abi.rs`, the examples
and `docs/api.md` in step. A change to supported formats, limits or sample
handling updates `docs/supported.md` and gets an entry in the root
[`CHANGELOG.md`](../../CHANGELOG.md). ABI 1 layouts and ownership rules don't
change in place: an incompatible change needs a new ABI revision. Raw pointers
stay in `src/ffi.rs`, with a safety comment on each unsafe block.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
