# API stability

Check the release tier before depending on a crate.

| Tier | Crates | What we promise |
| --- | --- | --- |
| Stable | `j2k`, `j2k-core`, `j2k-jpeg`, `j2k-tilecodec` | The API for applications. Documented behavior is the long-term compatibility promise. |
| Experimental | `j2k-native`, `j2k-cuda`, `j2k-metal`, `j2k-jpeg-cuda`, `j2k-jpeg-metal`, `j2k-jpegls`, `j2k-transcode`, `j2k-transcode-cuda`, `j2k-transcode-metal`, `j2k-ml`, `j2k-mpsgraph` | Minor releases can change the API. Check [feature and hardware limits](format-support.md). |
| Implementation | `j2k-codec-math`, `j2k-profile`, `j2k-types`, `j2k-cuda-build-support`, `j2k-cuda-runtime`, `j2k-cuda-j2k-engine`, `j2k-cuda-jpeg-engine`, `j2k-cuda-transcode-engine`, `j2k-metal-support`, `j2k-mpsgraph-support` | Internal dependencies with the same release rules as experimental crates. |
| Binary | `j2k-cli` | The commands, output, and exit codes described [below](#command-line). |

[release-crates.json](../release-crates.json) records these tiers.
The C and Python packages are outside the Rust API policy. For the C ABI,
compare `J2K_ABI_VERSION` with `j2k_abi_version()` at runtime.

## Breaking changes

Before 1.0, patch releases preserve each published crate's public API.
Minor releases can break it. [Release notes](https://github.com/frames-sg/j2k/releases)
list each break and the migration steps.

From 1.0, only a major version can break a stable crate's public API.

## Command line

`j2k-cli` installs the `j2k` binary, which has three commands:

- `j2k inspect <file>`
- `j2k transcode <input.jpg> <output.j2k> --htj2k --lossless-53`
- `j2k decode <opj_decompress options>`

Run under the name `opj_decompress` (for example through a symlink), the
binary takes `opj_decompress` options directly. The options and output
formats are described in [Python, C, JavaScript, and the command line](bindings.md).

Exit codes and output:

- `0` on success. `inspect` and `transcode` print one summary line to stdout.
  `decode` writes only the `-o` file and prints nothing to stdout.
- `1` on a runtime failure, such as an unreadable file or unsupported input.
- `2` on an argument error: an unknown command, a missing `inspect` file, or
  malformed or unsupported `transcode` or `decode` arguments.
- Help, and running with no command, print usage to stderr and return `0`.

Run as `opj_decompress`, the binary follows that tool's conventions instead:
every failure, argument errors included, returns `1`, and `-h` prints usage
to stdout and returns `1`.

`inspect` ignores arguments after the file name. Omit them for compatibility.
