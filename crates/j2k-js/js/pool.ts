// SPDX-License-Identifier: MIT OR Apache-2.0

import type { Request, Response } from "./protocol.js";

type InfoRequest = Extract<Request, { type: "info" }>;
type DecodeRequest = Extract<Request, { type: "decode" }>;
type InfoResult = Extract<Response, { type: "info" }>;
type PixelsResult = Extract<Response, { type: "pixels" }>;

/** The compressed file, which each worker copies the first time it needs it. */
export interface Source {
  readonly id: number;
  readonly bytes: Uint8Array;
}

interface Job {
  source: Source;
  request: InfoRequest | DecodeRequest;
  resolve(result: InfoResult | PixelsResult): void;
  reject(reason: unknown): void;
}

interface Slot {
  worker: Worker;
  loaded: Set<number>;
  job: Job | undefined;
}

/** Runs one job at a time on each worker, starting workers as they're needed. */
export class WorkerPool {
  private slots: Slot[] = [];
  private queue: Job[] = [];

  constructor(
    private readonly module: WebAssembly.Module,
    private readonly size: number,
  ) {}

  run(source: Source, request: InfoRequest): Promise<InfoResult>;
  run(source: Source, request: DecodeRequest, signal?: AbortSignal): Promise<PixelsResult>;
  run(source: Source, request: InfoRequest | DecodeRequest, signal?: AbortSignal): Promise<InfoResult | PixelsResult> {
    return new Promise((resolve, reject) => {
      signal?.throwIfAborted();
      const job: Job = { source, request, resolve, reject };
      // A running decode can't be interrupted, so its result is dropped.
      signal?.addEventListener("abort", () => {
        this.queue = this.queue.filter((queued) => queued !== job);
        reject(signal.reason);
      });
      this.queue.push(job);
      this.dispatch();
    });
  }

  /** Free the workers' copies of `source` and reject its queued jobs. */
  unload(source: Source, reason: Error) {
    for (const job of this.queue) if (job.source === source) job.reject(reason);
    this.queue = this.queue.filter((job) => job.source !== source);
    for (const slot of this.slots) {
      if (slot.loaded.delete(source.id)) this.post(slot, { type: "unload", image: source.id });
    }
  }

  close(reason: Error) {
    for (const { worker, job } of this.slots) {
      worker.terminate();
      job?.reject(reason);
    }
    for (const job of this.queue) job.reject(reason);
    this.slots = [];
    this.queue = [];
  }

  private dispatch() {
    while (this.queue.length > 0) {
      const { source, request } = this.queue[0];
      const idle = this.slots.filter((slot) => !slot.job);
      const slot = idle.find(({ loaded }) => loaded.has(source.id)) ?? idle[0] ?? this.start();
      if (!slot) return;
      slot.job = this.queue.shift();
      if (!slot.loaded.has(source.id)) {
        slot.loaded.add(source.id);
        this.post(slot, { type: "load", image: source.id, bytes: source.bytes });
      }
      this.post(slot, request);
    }
  }

  private start(): Slot | undefined {
    if (this.slots.length === this.size) return undefined;
    const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    const slot: Slot = { worker, loaded: new Set(), job: undefined };
    worker.onmessage = ({ data }: MessageEvent<Response>) => {
      if (data.type === "error") this.fail(slot, new Error(data.message), data.crashed);
      else this.finish(slot, (job) => job.resolve(data));
    };
    worker.onerror = (event) => {
      this.fail(slot, new Error(event.message || "The J2K worker failed to load"), true);
    };
    this.slots.push(slot);
    this.post(slot, { type: "start", module: this.module });
    return slot;
  }

  private fail(slot: Slot, error: Error, crashed: boolean) {
    if (crashed) {
      slot.worker.terminate();
      this.slots = this.slots.filter((other) => other !== slot);
    }
    this.finish(slot, (job) => job.reject(error));
  }

  private finish(slot: Slot, settle: (job: Job) => void) {
    const job = slot.job!;
    slot.job = undefined;
    settle(job);
    this.dispatch();
  }

  private post(slot: Slot, request: Request) {
    slot.worker.postMessage(request);
  }
}
