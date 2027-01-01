// SPDX-License-Identifier: MIT OR Apache-2.0
import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.goto("/tests/page.html");
  await page.evaluate(async () => {
    const { J2kDecoder } = await import("/dist/index.js");
    globalThis.J2kDecoder = J2kDecoder;
    globalThis.load = async (name) => {
      const response = await fetch(`/target/fixtures/${name}`);
      return new Uint8Array(await response.arrayBuffer());
    };
    globalThis.failure = (promise) => promise.then(() => "resolved", (error) => `${error.name}: ${error.message}`);
  });
});

test("reports what the headers say", async ({ page }) => {
  const info = await page.evaluate(async () => {
    const image = await new J2kDecoder().open(await load("tiled.j2c"));
    return image.info;
  });
  expect(info).toEqual({
    width: 512,
    height: 384,
    components: 3,
    bitDepth: 8,
    tiles: { width: 128, height: 128, columns: 4, rows: 3 },
    maxReduction: expect.any(Number),
  });
  expect(info.maxReduction).toBeGreaterThan(0);
});

for (const name of ["tiled.j2c", "gray.jp2", "lossy.jph", "alpha.jp2"]) {
  test(`decodes ${name} to the same pixels as the native decoder`, async ({ page }) => {
    const results = await page.evaluate(async (name) => {
      const image = await new J2kDecoder({ workers: 2 }).open(await load(name));
      const { width, height, maxReduction } = image.info;
      const region = {
        x: Math.floor(width / 4) + 1,
        y: Math.floor(height / 4) + 1,
        width: Math.floor(width / 2),
        height: Math.floor(height / 2),
      };
      const cases = {
        full: undefined,
        region: { region },
        reduced: { region, reduction: Math.min(2, maxReduction) },
      };
      return Promise.all(Object.entries(cases).map(async ([suffix, options]) => {
        const [pixels, expected] = await Promise.all([image.decode(options), load(`${name}.${suffix}.rgba`)]);
        const differing = expected.filter((value, i) => value !== pixels.data[i]).length;
        return { suffix, sameLength: expected.length === pixels.data.length, differing };
      }));
    }, name);
    expect(results).toEqual(["full", "region", "reduced"].map((suffix) => ({ suffix, sameLength: true, differing: 0 })));
  });
}

test("starts no more workers than asked", async ({ page }) => {
  await page.evaluate(async () => {
    const image = await new J2kDecoder({ workers: 3 }).open(await load("tiled.j2c"));
    await Promise.all(Array.from({ length: 12 }, () => image.decode()));
  });
  expect(page.workers()).toHaveLength(3);
});

test("rejects bad input and keeps working", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const decoder = new J2kDecoder({ workers: 1 });
    const junk = await failure(decoder.open(new TextEncoder().encode("not an image")));
    const image = await decoder.open(await load("tiled.j2c"));
    const outside = await failure(image.decode({ region: { x: 500, y: 0, width: 100, height: 100 } }));
    const fraction = await failure(image.decode({ region: { x: 0.5, y: 0, width: 100, height: 100 } }));
    const tooDeep = await failure(image.decode({ reduction: image.info.maxReduction + 1 }));
    const { width } = await image.decode();
    return { junk, outside, fraction, tooDeep, width };
  });
  expect(result.junk).toMatch(/^Error: ./);
  expect(result.outside).toMatch(/^RangeError: region/);
  expect(result.fraction).toMatch(/^RangeError: region/);
  expect(result.tooDeep).toMatch(/^RangeError: reduction/);
  expect(result.width).toBe(512);
});

test("aborts queued and running decodes", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const image = await new J2kDecoder({ workers: 1 }).open(await load("tiled.j2c"));
    const abort = new AbortController();
    const running = failure(image.decode({ signal: abort.signal }));
    const queued = failure(image.decode({ signal: abort.signal }));
    const kept = image.decode();
    // `decode()` queues its job before it returns.
    abort.abort();
    const late = failure(image.decode({ signal: abort.signal }));
    return { aborted: await Promise.all([running, queued, late]), width: (await kept).width };
  });
  for (const message of result.aborted) expect(message).toMatch(/^AbortError/);
  expect(result.width).toBe(512);
});

test("closing rejects unfinished decodes", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const decoder = new J2kDecoder({ workers: 1 });
    const bytes = await load("tiled.j2c");
    const [first, second] = [await decoder.open(bytes), await decoder.open(bytes)];
    const running = first.decode();
    const queued = failure(first.decode());
    first.close();
    const image = [await queued, await failure(first.decode())];
    const finished = (await running).width;
    const pending = failure(second.decode());
    decoder.close();
    return { image, finished, decoder: [await pending, await failure(decoder.open(bytes))] };
  });
  expect(result.image).toEqual(Array(2).fill("Error: The J2K image is closed"));
  expect(result.finished).toBe(512);
  expect(result.decoder).toEqual(Array(2).fill("Error: The J2K decoder is closed"));
  await expect.poll(() => page.workers().length).toBe(0);
});

test("replaces a worker that fails to load", async ({ page }) => {
  await page.route("**/worker.js", (route) => route.abort(), { times: 1 });
  const result = await page.evaluate(async () => {
    const decoder = new J2kDecoder({ workers: 1 });
    const bytes = await load("tiled.j2c");
    const failed = await failure(decoder.open(bytes));
    const { width } = await (await decoder.open(bytes)).decode();
    return { failed, width };
  });
  expect(result.failed).toMatch(/^Error: /);
  expect(result.width).toBe(512);
});
