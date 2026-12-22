// SPDX-License-Identifier: MIT OR Apache-2.0

#[inline(always)]
fn simt_load<T: Copy>(ptr: *const T, index: usize) -> T {
    // SAFETY: CUDA-Oxide kernels pass validated device buffers and launch-bounded
    // indices to these helpers. Callers keep the element type aligned with the
    // buffer ABI for each kernel job.
    unsafe { *ptr.add(index) }
}

#[inline(always)]
fn simt_store<T>(ptr: *mut T, index: usize, value: T) {
    // SAFETY: CUDA-Oxide kernels pass validated device buffers and launch-bounded
    // indices to these helpers. Callers keep writes within the destination
    // buffer capacity checked by the host-side runtime.
    unsafe {
        *ptr.add(index) = value;
    }
}

#[inline(always)]
#[allow(
    dead_code,
    reason = "shared SIMT prelude: const pointer offsets are used only by HT codec kernels"
)]
fn simt_const_ptr_at<T>(ptr: *const T, index: usize) -> *const T {
    // SAFETY: The returned pointer is used by callers that already validated the
    // base device buffer and index range for the active kernel job.
    unsafe { ptr.add(index) }
}

#[inline(always)]
#[allow(
    dead_code,
    reason = "shared SIMT prelude: mutable pointer offsets are used only by HT decode and transcode kernels"
)]
fn simt_mut_ptr_at<T>(ptr: *mut T, index: usize) -> *mut T {
    // SAFETY: The returned pointer is used by callers that already validated the
    // base device buffer and index range for the active kernel job.
    unsafe { ptr.add(index) }
}

#[inline(always)]
#[allow(
    dead_code,
    reason = "shared SIMT prelude: exact binary32 FMA is used by J2K transform kernels"
)]
fn fused_mul_add_f32(multiplicand: f32, multiplier: f32, addend: f32) -> f32 {
    let output: f32;
    // SAFETY: this is a pure register-only IEEE binary32 FMA with no memory,
    // control-flow, or lane-participation contract.
    unsafe {
        cuda_device::ptx_asm!(
            "fma.rn.f32 %0, %1, %2, %3;",
            out("=f") output,
            in("f") multiplicand,
            in("f") multiplier,
            in("f") addend,
            options(register_only),
        );
    }
    output
}
