# Python, C, JavaScript, and the command line

## Python

Use Python 3.11 or later. Install the NumPy or PyTorch extra for array or
tensor output.

```sh
pip install j2k            # or "j2k[torch]" / "j2k[numpy]"
```

PyPI provides CPU wheels for Linux x86-64 and Metal wheels for Apple
Silicon. For CUDA, build with Maturin and `--features cuda` on Linux.

```python
from pathlib import Path
import j2k

data = Path("image.jp2").read_bytes()
print(j2k.inspect(data))
decoder = j2k.Decoder(layout="nchw")
image = decoder.decode(data).to_torch()               # [C, H, W]
small = decoder.decode(data, reduction=1).to_numpy()  # half resolution
```

JPEG 2000 and HTJ2K decodes preserve the native sample type (`uint8`,
`uint16`, or `int16`). CPU batches also accept 8-bit JPEG. CUDA writes to
PyTorch device memory and Metal returns `mps` tensors. JPEG-LS and DICOM
RLE use sample bytes.

See the [Python README](../crates/j2k-python/README.md) for regions,
prepared batches, wavelet coefficients, CPU encoding, and tensor ownership.
The decoder also accepts [partial codestreams](decoding.md#partial-codestreams).

## C and C++

Use `j2k.h` for C or `j2k.hpp` for C++17. Reuse a decoder across
codestreams, stream full images by row, or decode regions and reduced
resolutions into your own buffers. Set `J2K_OPEN_PARTIAL` to open a prefix.

The CPU library also supports lossless and lossy encoding, JPEG-LS, and
DICOM RLE. The optional `metal` feature adds explicit full-image GPU decode
through `j2k_decoder_metal_init` and `j2k_decoder_metal_decode_into`.

[Download a prebuilt package](../crates/j2k-c/docs/quickstart.md#download-a-prebuilt-package)
from [GitHub Releases](https://github.com/frames-sg/j2k/releases) for Linux,
macOS, or Windows. The package includes shared and static libraries, CMake
and pkg-config files. To build from source, run this from the repository root.

```sh
python3 crates/j2k-c/scripts/package.py --output dist/j2k-c
```

```cmake
find_package(J2K CONFIG REQUIRED)
target_link_libraries(your_application PRIVATE J2K::j2k)
```

```cpp
#include <j2k.hpp>

j2k::decoder decoder(encoded.data(), encoded.size());
auto info = decoder.output_info();
std::vector<uint8_t> pixels(static_cast<size_t>(info.buffer_bytes));
decoder.decode_into(pixels.data(), pixels.size(), static_cast<size_t>(info.row_bytes));
```

Read the sample type and depth from `info`. The buffer may hold U8, U16, or
I16 samples. See the [C README](../crates/j2k-c/README.md),
[API reference](../crates/j2k-c/docs/api.md), and
[supported configurations](../crates/j2k-c/docs/supported.md).

## JavaScript

The `@frames-sg/j2k` npm package decodes in the browser, in Web Workers.

```js
import { J2kDecoder } from "@frames-sg/j2k";

const image = await new J2kDecoder().open(bytes);
const region = { x: 4096, y: 8192, width: 1024, height: 1024 };
const pixels = await image.decode({ region, reduction: 2 }); // ImageData
```

It takes a whole JP2 or JPH file or raw codestream. See the
[JavaScript README](../crates/j2k-js/README.md) for cancellation, memory use
and hosting.

## Command line

```bash
cargo install j2k-cli
j2k inspect image.jp2                                       # size, color space, depth, levels, tiles
j2k transcode input.jpg output.j2k --htj2k --lossless-53   # JPEG to HTJ2K
j2k decode -i image.jp2 -d 0,0,1024,1024 -r 2 -o tile.png  # opj_decompress options
```

Run the binary as `opj_decompress` to pass decode options directly.
The [CLI README](../crates/j2k-cli/README.md) lists supported options and
output differences. See [Serving IIIF images](iiif.md) for Cantaloupe setup.

`transcode` converts [JPEG to HTJ2K](transcoding.md). For general image
encoding, use the library.
