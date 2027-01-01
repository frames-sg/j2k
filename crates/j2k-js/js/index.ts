// SPDX-License-Identifier: MIT OR Apache-2.0

import { WorkerPool, type Source } from "./pool.js";
import type { ImageInfo, Region } from "./protocol.js";

export type { ImageInfo, Region };

export interface DecoderOptions {
  /** The most Web Workers to start. Defaults to one fewer than the CPU's threads, up to 8. */
  workers?: number;
}

export interface DecodeOptions {
  /** The part of the image to decode, in full-resolution pixels. Defaults to all of it. */
  region?: Region;
  /** Resolution levels to drop. Each one halves the width and height. Defaults to 0. */
  reduction?: number;
  /** Rejects the decode when aborted. A decode that hasn't started never runs. */
  signal?: AbortSignal;
}

/** Decodes JPEG 2000 and HTJ2K images in Web Workers. */
export class J2kDecoder {
  private readonly workers: number;
  private pool: Promise<WorkerPool> | undefined;
  private nextId = 0;
  private closed = false;

  constructor(options: DecoderOptions = {}) {
    this.workers = options.workers ?? Math.min(8, Math.max(1, navigator.hardwareConcurrency - 1));
    if (!Number.isInteger(this.workers) || this.workers < 1) {
      throw new RangeError("workers must be a positive integer");
    }
  }

  /**
   * Read the headers of a JP2 or JPH file or a raw codestream.
   *
   * The image refers to `bytes`, so don't change or transfer them until you
   * close it.
   */
  async open(bytes: Uint8Array): Promise<J2kImage> {
    if (this.closed) throw closedError("decoder");
    this.pool ??= startPool(this.workers);
    const pool = await this.pool;
    if (this.closed) throw closedError("decoder");
    const source = { id: this.nextId++, bytes };
    try {
      const { info } = await pool.run(source, { type: "info", image: source.id });
      return new J2kImage(pool, source, info);
    } catch (error) {
      pool.unload(source, closedError("image"));
      throw error;
    }
  }

  /** Stop the workers. Unfinished decodes reject. */
  close() {
    this.closed = true;
    // If the pool didn't start, `open()` already reported why.
    this.pool?.then((pool) => pool.close(closedError("decoder")), () => {});
  }
}

/** An open image. Create one with {@link J2kDecoder.open}. */
export class J2kImage {
  private closed = false;

  /** @internal */
  constructor(
    private readonly pool: WorkerPool,
    private readonly source: Source,
    readonly info: ImageInfo,
  ) {}

  /** Decode to 8-bit sRGB pixels with straight alpha. */
  async decode({ region, reduction = 0, signal }: DecodeOptions = {}): Promise<ImageData> {
    if (this.closed) throw closedError("image");
    const { width, height, maxReduction } = this.info;
    const { x, y, width: w, height: h } = region ?? { x: 0, y: 0, width, height };
    // WebAssembly would wrap or truncate these instead of rejecting them.
    if (![x, y, w, h].every((n) => Number.isInteger(n) && n >= 0) || x + w > width || y + h > height) {
      throw new RangeError(`region must use whole pixels inside the ${width} × ${height} image`);
    }
    if (!Number.isInteger(reduction) || reduction < 0 || reduction > maxReduction) {
      throw new RangeError(`reduction must be an integer from 0 to ${maxReduction}`);
    }
    const request = { type: "decode", image: this.source.id, region: { x, y, width: w, height: h }, reduction } as const;
    const pixels = await this.pool.run(this.source, request, signal);
    return new ImageData(pixels.rgba, pixels.width, pixels.height);
  }

  /** Free the workers' copies of the file. Decodes that haven't started reject. */
  close() {
    this.closed = true;
    this.pool.unload(this.source, closedError("image"));
  }
}

async function startPool(workers: number): Promise<WorkerPool> {
  const module = await WebAssembly.compileStreaming(fetch(new URL("./wasm/j2k_bg.wasm", import.meta.url)));
  return new WorkerPool(module, workers);
}

function closedError(what: string) {
  return new Error(`The J2K ${what} is closed`);
}
