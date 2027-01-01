// SPDX-License-Identifier: MIT OR Apache-2.0
/// <reference lib="webworker" />

import { Image, initSync } from "./wasm/j2k.js";
import type { ImageInfo, Request, Response } from "./protocol.js";

declare const self: DedicatedWorkerGlobalScope;

const images = new Map<number, Image>();

function info(image: Image): ImageInfo {
  const raw = image.info();
  const { width, height, components, bitDepth, maxReduction } = raw;
  const tiles = { width: raw.tileWidth, height: raw.tileHeight, columns: raw.tileColumns, rows: raw.tileRows };
  raw.free();
  return { width, height, components, bitDepth, tiles, maxReduction };
}

function reply(run: () => [Response, Transferable[]]) {
  try {
    self.postMessage(...run());
  } catch (error) {
    // A trap, such as running out of memory, leaves the instance unusable.
    const crashed = error instanceof WebAssembly.RuntimeError;
    self.postMessage({ type: "error", message: (error as Error).message, crashed } satisfies Response);
  }
}

self.onmessage = ({ data: request }: MessageEvent<Request>) => {
  switch (request.type) {
    case "start":
      initSync({ module: request.module });
      break;
    case "load":
      images.set(request.image, new Image(request.bytes));
      break;
    case "unload":
      images.get(request.image)!.free();
      images.delete(request.image);
      break;
    case "info":
      reply(() => [{ type: "info", info: info(images.get(request.image)!) }, []]);
      break;
    case "decode":
      reply(() => {
        const { x, y, width, height } = request.region;
        const pixels = images.get(request.image)!.decode(x, y, width, height, request.reduction);
        const size = { width: pixels.width, height: pixels.height };
        const rgba = new Uint8ClampedArray(pixels.intoRgba().buffer as ArrayBuffer);
        return [{ type: "pixels", ...size, rgba }, [rgba.buffer]];
      });
  }
};
