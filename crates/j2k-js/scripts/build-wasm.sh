#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Build the WebAssembly module and its JavaScript glue into dist/wasm.
# Needs the wasm32-unknown-unknown target and the wasm-bindgen CLI at the
# version pinned in Cargo.toml.
set -euo pipefail
cd "$(dirname "$0")/.."

# Without simd128 the `simd` feature falls back to scalar code on wasm32.
RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128" \
  cargo build --locked --release --lib --target wasm32-unknown-unknown -p j2k-js
wasm-bindgen --target web --omit-default-module-path --out-dir dist/wasm --out-name j2k \
  ../../target/wasm32-unknown-unknown/release/j2k_js.wasm
npx wasm-opt -O3 --enable-bulk-memory --enable-nontrapping-float-to-int --enable-simd \
  dist/wasm/j2k_bg.wasm -o dist/wasm/j2k_bg.wasm
