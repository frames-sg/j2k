// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sets `inline_wavelet`, which forces the wavelet kernels inline.
//!
//! Only wasm32 can turn it off. Elsewhere the kernels run inside a runtime
//! SIMD dispatch, and one that isn't inlined there loses the dispatched
//! instruction set.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(inline_wavelet)");
    let wasm32 = std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32");
    let enabled = std::env::var_os("CARGO_FEATURE_INLINE_WAVELET").is_some();
    if enabled || !wasm32 {
        println!("cargo::rustc-cfg=inline_wavelet");
    }
}
