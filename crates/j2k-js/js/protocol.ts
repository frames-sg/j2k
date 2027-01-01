// SPDX-License-Identifier: MIT OR Apache-2.0

/** A rectangle in full-resolution pixels. */
export interface Region {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ImageInfo {
  readonly width: number;
  readonly height: number;
  readonly components: number;
  /** Bits per sample in the file. Decoded pixels always have 8. */
  readonly bitDepth: number;
  /** The tile grid. An untiled image has one tile. */
  readonly tiles: {
    readonly width: number;
    readonly height: number;
    readonly columns: number;
    readonly rows: number;
  };
  /** The most resolution levels `decode()` can drop. */
  readonly maxReduction: number;
}

export type Request =
  | { type: "start"; module: WebAssembly.Module }
  | { type: "load"; image: number; bytes: Uint8Array }
  | { type: "unload"; image: number }
  | { type: "info"; image: number }
  | { type: "decode"; image: number; region: Region; reduction: number };

/** Sent once for each `info` and `decode` request, in order. */
export type Response =
  | { type: "info"; info: ImageInfo }
  | { type: "pixels"; width: number; height: number; rgba: Uint8ClampedArray<ArrayBuffer> }
  | { type: "error"; message: string; crashed: boolean };
