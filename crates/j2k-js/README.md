# @frames-sg/j2k

> JPEG 2000 and HTJ2K decoding in the browser, from
> [J2K](https://github.com/frames-sg/j2k)

[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

Decode JP2 and JPH files and raw codestreams to RGBA pixels. The decoder is
J2K compiled to WebAssembly, and it runs in Web Workers so the page stays
responsive.

## Usage

```sh
npm install @frames-sg/j2k@alpha
```

```js
import { J2kDecoder } from "@frames-sg/j2k";

const decoder = new J2kDecoder();
const response = await fetch("slide.jp2");
const image = await decoder.open(new Uint8Array(await response.arrayBuffer()));
const { width, height, tiles, maxReduction } = image.info;

const pixels = await image.decode({
  region: { x: 4096, y: 8192, width: 1024, height: 1024 },
  reduction: 2,
});
canvas.width = pixels.width;
canvas.height = pixels.height;
canvas.getContext("2d").putImageData(pixels, 0, 0);
```

`decode()` returns an `ImageData` in 8-bit sRGB. It converts palettes, sYCC
and supported ICC profiles, as `decode_srgb8` does in Rust.

- **`region`** is in full-resolution pixels, whatever the reduction. Leave it
  out to decode the whole image.
- **`reduction`** drops that many resolution levels. Each one halves the width
  and height. The limit is `info.maxReduction`.
- **`signal`** takes an `AbortSignal`. Aborting rejects the decode at once. If
  it's already running, the worker finishes it before taking another.

Call `decode()` as often as you like. Each worker runs one decode at a time and
the rest wait in order. `new J2kDecoder({ workers: 4 })` sets the most workers
to start. The default is one fewer than the CPU's threads, up to 8.

## Memory

Each worker that decodes an image keeps its own copy of the compressed file.
Call `image.close()` when you're done with an image and `decoder.close()` when
you're done decoding. For large files, use fewer workers.

## Bundlers and hosting

The package finds its worker and `.wasm` file with
`new URL(..., import.meta.url)`, which Vite and webpack 5 understand.

Serve the `.wasm` file as `application/wasm`, and serve the package from your
own origin, because browsers don't start workers from another one. The browser
needs WebAssembly SIMD.

## Development

You need Node.js, the Rust target `wasm32-unknown-unknown`, and the
`wasm-bindgen` command at the version pinned in `Cargo.toml`:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.126 --locked
```

Then, from `crates/j2k-js`:

```sh
npm ci
npm run build
npm run fixtures
npx playwright install
npm test
```

The tests compare decodes in Chromium, Firefox and WebKit with the native
decoder.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
