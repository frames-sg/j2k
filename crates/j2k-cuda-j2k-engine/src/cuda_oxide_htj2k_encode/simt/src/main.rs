#![allow(
    clippy::manual_div_ceil,
    reason = "CUDA device toolchain compatibility requires explicit integer ceiling division"
)]
#![allow(
    clippy::too_many_arguments,
    reason = "flat device helpers mirror CUDA ABI buffers and launch metadata"
)]
#![allow(
    clippy::too_many_lines,
    reason = "HT device kernels keep bitstream state local to preserve control flow and register layout"
)]
use cuda_device::{kernel, thread};
use cuda_host::cuda_module;

include!("../../../cuda_oxide_simt_prelude.rs");

mod analysis;
mod block;

use analysis::{params_from_job, params_from_multi_job};
use block::encode_block;

const ENCODE_STATUS_OK: u32 = 0;
const ENCODE_STATUS_FAIL: u32 = 1;
const ENCODE_STATUS_UNSUPPORTED: u32 = 2;

const HT_MAX_BITPLANES: u32 = 30;
const HT_MEL_SIZE: u32 = 192;
const HT_VLC_SIZE: u32 = 3072 - HT_MEL_SIZE;
const HT_MS_SIZE: u32 = ((16384 * 16) + 14) / 15;
const HT_MEL_OFFSET: u32 = HT_MS_SIZE;
const HT_VLC_OFFSET: u32 = HT_MS_SIZE + HT_MEL_SIZE;
const HT_MAX_CODEBLOCK_WIDTH: u32 = 1024;
const HT_MAX_CODEBLOCK_SAMPLES: u32 = 4096;
const HT_COMPACT_ASSEMBLE_FLAG: u32 = 0x8000_0000;
const HT_COMPACT_LENGTH_MASK: u32 = 0x7fff;

#[repr(C)]
#[derive(Clone, Copy)]
struct J2kHtEncodeParams {
    width: u32,
    height: u32,
    coefficient_stride: u32,
    total_bitplanes: u32,
    output_capacity: u32,
    target_coding_passes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct J2kHtEncodeStatus {
    code: u32,
    detail: u32,
    data_len: u32,
    num_coding_passes: u32,
    num_zero_bitplanes: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct J2kHtEncodeJob {
    coefficient_offset: u32,
    coefficient_stride: u32,
    width: u32,
    height: u32,
    total_bitplanes: u32,
    output_offset: u32,
    output_capacity: u32,
    target_coding_passes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct J2kHtEncodeMultiInputJob {
    coefficient_ptr: u64,
    coefficient_offset: u32,
    coefficient_stride: u32,
    width: u32,
    height: u32,
    total_bitplanes: u32,
    output_offset: u32,
    output_capacity: u32,
    target_coding_passes: u32,
}

#[inline(always)]
fn min_u32(a: u32, b: u32) -> u32 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn max_u32(a: u32, b: u32) -> u32 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn unsigned_magnitude(value: i32) -> u32 {
    let bits = value as u32;
    if value < 0 {
        (!bits).wrapping_add(1)
    } else {
        bits
    }
}

#[inline(always)]
fn leading_zeros32(value: u32) -> u32 {
    value.leading_zeros()
}

#[inline(always)]
fn load_i32(ptr: *const i32, index: u32) -> i32 {
    simt_load(ptr, index as usize)
}

#[inline(always)]
fn load_u8(ptr: *const u8, index: u32) -> u8 {
    simt_load(ptr, index as usize)
}

#[inline(always)]
fn load_u16(ptr: *const u16, index: u32) -> u16 {
    simt_load(ptr, index as usize)
}

#[inline(always)]
fn load_job<T: Copy>(ptr: *const T, index: u32) -> T {
    simt_load(ptr, index as usize)
}

#[inline(always)]
fn store_u8(ptr: *mut u8, index: u32, value: u8) {
    simt_store(ptr, index as usize, value);
}

#[inline(always)]
fn set_status(
    status: *mut J2kHtEncodeStatus,
    code: u32,
    detail: u32,
    data_len: u32,
    passes: u32,
    zbp: u32,
) {
    unsafe {
        (*status).code = code;
        (*status).detail = detail;
        (*status).data_len = data_len;
        (*status).num_coding_passes = passes;
        (*status).num_zero_bitplanes = zbp;
        (*status).reserved0 = 0;
        (*status).reserved1 = 0;
        (*status).reserved2 = 0;
    }
}

#[inline(always)]
fn set_status_with_segments(
    status: *mut J2kHtEncodeStatus,
    code: u32,
    detail: u32,
    data_len: u32,
    passes: u32,
    zbp: u32,
    cleanup_len: u32,
    sigprop_len: u32,
    reserved: u32,
) {
    unsafe {
        (*status).code = code;
        (*status).detail = detail;
        (*status).data_len = data_len;
        (*status).num_coding_passes = passes;
        (*status).num_zero_bitplanes = zbp;
        (*status).reserved0 = cleanup_len;
        (*status).reserved1 = sigprop_len;
        (*status).reserved2 = reserved;
    }
}

#[inline(always)]
fn pack_compact_assembly_lengths(mel_len: u32, vlc_len: u32) -> u32 {
    HT_COMPACT_ASSEMBLE_FLAG
        | (mel_len & HT_COMPACT_LENGTH_MASK)
        | ((vlc_len & HT_COMPACT_LENGTH_MASK) << 15)
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub unsafe fn j2k_htj2k_encode_codeblocks(
        coefficients: *const i32,
        out: *mut u8,
        jobs: *const J2kHtEncodeJob,
        vlc_table0: *const u16,
        vlc_table1: *const u16,
        uvlc_table: *const u8,
        statuses: *mut J2kHtEncodeStatus,
        job_count: u64,
    ) {
        // Residual codes are computed. The table is only a part of the interface.
        let _ = uvlc_table;
        let job_idx = thread::blockIdx_x();
        if u64::from(job_idx) >= job_count || thread::threadIdx_x() != 0 {
            return;
        }
        let job = load_job(jobs, job_idx);
        let params = params_from_job(job);
        let coeffs = simt_const_ptr_at(coefficients, job.coefficient_offset as usize);
        encode_block::<false, false>(
            coeffs,
            simt_mut_ptr_at(out, job.output_offset as usize),
            params,
            vlc_table0,
            vlc_table1,
            simt_mut_ptr_at(statuses, job_idx as usize),
        );
    }

    #[kernel]
    pub unsafe fn j2k_htj2k_encode_codeblocks_multi_input(
        out: *mut u8,
        jobs: *const J2kHtEncodeMultiInputJob,
        vlc_table0: *const u16,
        vlc_table1: *const u16,
        uvlc_table: *const u8,
        statuses: *mut J2kHtEncodeStatus,
        job_count: u64,
    ) {
        // Residual codes are computed. The table is only a part of the interface.
        let _ = uvlc_table;
        let job_idx = thread::blockIdx_x();
        if u64::from(job_idx) >= job_count || thread::threadIdx_x() != 0 {
            return;
        }
        let job = load_job(jobs, job_idx);
        let params = params_from_multi_job(job);
        let coefficients = job.coefficient_ptr as usize as *const i32;
        let coeffs = simt_const_ptr_at(coefficients, job.coefficient_offset as usize);
        encode_block::<false, false>(
            coeffs,
            simt_mut_ptr_at(out, job.output_offset as usize),
            params,
            vlc_table0,
            vlc_table1,
            simt_mut_ptr_at(statuses, job_idx as usize),
        );
    }

    #[kernel]
    pub unsafe fn j2k_htj2k_encode_codeblocks_multi_input_cleanup(
        out: *mut u8,
        jobs: *const J2kHtEncodeMultiInputJob,
        vlc_table0: *const u16,
        vlc_table1: *const u16,
        uvlc_table: *const u8,
        statuses: *mut J2kHtEncodeStatus,
        job_count: u64,
    ) {
        // Residual codes are computed. The table is only a part of the interface.
        let _ = uvlc_table;
        let job_idx = thread::blockIdx_x();
        if u64::from(job_idx) >= job_count || thread::threadIdx_x() != 0 {
            return;
        }
        let job = load_job(jobs, job_idx);
        let params = params_from_multi_job(job);
        let coefficients = job.coefficient_ptr as usize as *const i32;
        let coeffs = simt_const_ptr_at(coefficients, job.coefficient_offset as usize);
        encode_block::<true, false>(
            coeffs,
            simt_mut_ptr_at(out, job.output_offset as usize),
            params,
            vlc_table0,
            vlc_table1,
            simt_mut_ptr_at(statuses, job_idx as usize),
        );
    }

    #[kernel]
    pub unsafe fn j2k_htj2k_encode_codeblocks_multi_input_cleanup_64(
        out: *mut u8,
        jobs: *const J2kHtEncodeMultiInputJob,
        vlc_table0: *const u16,
        vlc_table1: *const u16,
        uvlc_table: *const u8,
        statuses: *mut J2kHtEncodeStatus,
        job_count: u64,
    ) {
        // Residual codes are computed. The table is only a part of the interface.
        let _ = uvlc_table;
        let job_idx = thread::blockIdx_x();
        if u64::from(job_idx) >= job_count || thread::threadIdx_x() != 0 {
            return;
        }
        let job = load_job(jobs, job_idx);
        let params = params_from_multi_job(job);
        let coefficients = job.coefficient_ptr as usize as *const i32;
        let coeffs = simt_const_ptr_at(coefficients, job.coefficient_offset as usize);
        encode_block::<true, true>(
            coeffs,
            simt_mut_ptr_at(out, job.output_offset as usize),
            params,
            vlc_table0,
            vlc_table1,
            simt_mut_ptr_at(statuses, job_idx as usize),
        );
    }
}

fn main() {}
