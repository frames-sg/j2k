// SPDX-License-Identifier: MIT OR Apache-2.0
// Serve the crate directory to the browser tests.
import { createReadStream, existsSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";

const root = join(import.meta.dirname, "..");
const types = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm" };

createServer((request, response) => {
  const path = join(root, normalize(new URL(request.url, "http://localhost").pathname));
  if (!existsSync(path)) return response.writeHead(404).end();
  response.writeHead(200, { "Content-Type": types[extname(path)] ?? "application/octet-stream" });
  createReadStream(path).pipe(response);
}).listen(4173, "localhost");
