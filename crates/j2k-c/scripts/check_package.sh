#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Check the package in dist/j2k-c, then use it from C and C++ after moving it.
# Run from the repository root after package.py.

set -euo pipefail

echo "== Inspect the packaged shared library"
abi=$(sed -En 's/^pub const J2K_ABI_VERSION: u32 = ([0-9]+);$/\1/p' crates/j2k-c/src/abi.rs)
test -n "$abi"
if [[ "$(uname -s)" == "Linux" ]]; then
  lib="dist/j2k-c/lib/libj2k.so.$abi"
  readelf -d "$lib" | grep -F "Library soname: [libj2k.so.$abi]"
  test "$(readlink dist/j2k-c/lib/libj2k.so)" = "libj2k.so.$abi"
  nm -D --defined-only "$lib"
  echo "Newest required glibc symbol version (package floor):"
  objdump -T "$lib" | grep -o 'GLIBC_[0-9][0-9.]*' | sort -uV | tail -n 1
  ldd --version | head -n 1
else
  lib="dist/j2k-c/lib/libj2k.$abi.dylib"
  test "$(otool -D "$lib" | tail -n 1)" = "@rpath/libj2k.$abi.dylib"
  otool -L "$lib" | grep -F "@rpath/libj2k.$abi.dylib (compatibility version $abi.0.0,"
  test "$(readlink dist/j2k-c/lib/libj2k.dylib)" = "libj2k.$abi.dylib"
  nm -gU "$lib"
  otool -l "$lib" | grep -A4 LC_BUILD_VERSION
fi
if strings "$lib" | grep -F "$HOME/"; then
  echo "::error::$lib embeds runner-local paths"
  exit 1
fi

echo "== Inspect the packaged static archive"
archive="dist/j2k-c/lib/libj2k.a"
test -f "$archive"
test -s "$archive"
if [[ "$(uname -s)" == "Linux" ]]; then
  symbols=$(nm -g --defined-only "$archive" | awk 'NF == 3 && $2 == "T" { print $3 }')
else
  # Xcode's nm predates the LLVM version that produced the archive.
  llvm_nm="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/llvm-nm"
  symbols=$("$llvm_nm" --extern-only --defined-only "$archive" \
    | awk 'NF == 3 && $2 == "T" { sub(/^_/, "", $3); print $3 }')
fi
for sym in \
  j2k_decoder_feed \
  j2k_decoder_transfer_syntax \
  j2k_decoder_output_info_native \
  j2k_decoder_decode_full_into \
  j2k_decoder_decode_region_into \
  j2k_decoder_metal_init \
  j2k_decoder_metal_decode_into; do
  grep -qxF "$sym" <<< "$symbols" || {
    echo "::error::Missing expected symbol $sym in $archive"
    exit 1
  }
done
j2k_count=$(grep -c '^j2k_' <<< "$symbols" || true)
echo "Exported j2k_* symbols in $archive: $j2k_count"
test "$j2k_count" -ge 20
if strings "$archive" | grep -F "$HOME/"; then
  echo "::error::$archive embeds runner-local paths"
  exit 1
fi

echo "== Test a relocated package from C and C++"
mv dist/j2k-c "dist/relocated package"
cargo run -p j2k-c --locked --example make_fixture -- target/fixture.j2c
cmake -S crates/j2k-c/native/tests -B target/native-tests -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/dist/relocated package" -DJ2K_FIXTURE="$PWD/target/fixture.j2c"
cmake --build target/native-tests
ctest --test-dir target/native-tests --output-on-failure
cmake -S "dist/relocated package/examples" -B target/examples -DCMAKE_PREFIX_PATH="$PWD/dist/relocated package"
cmake --build target/examples
target/examples/j2k_decode target/fixture.j2c
target/examples/j2k_decode_cpp target/fixture.j2c
