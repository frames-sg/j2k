#![allow(
    static_mut_refs,
    reason = "CUDA shared-memory statics are accessed through device-scoped references"
)]

use cuda_device::atomic::{AtomicOrdering, BlockAtomicU32};
use cuda_device::{kernel, thread, warp, SharedArray};
use cuda_host::cuda_module;
use j2k_codec_math::htj2k::HT_MAX_SCRATCH;

mod block;

use block::{decode_block, decode_symbols, mag_sgn_value, signed_sample, Tables};

include!("../../../cuda_oxide_simt_prelude.rs");

const HT_STATUS_OK: u32 = 0;
const HT_STATUS_FAIL: u32 = 1;
const HT_STATUS_UNSUPPORTED: u32 = 2;
const HT_ROI_SHIFT_MASK: u32 = 0xff;
const HT_IRREVERSIBLE_MIDPOINT_FLAG: u32 = 1 << 8;

const HT_MAX_WIDTH: u32 = 256;
const HT_MAX_HEIGHT: u32 = 256;
const HT_MAX_COEFFICIENTS: u32 = 4096;
const HT_MAX_SSTR: u32 = 264;

#[repr(C)]
#[derive(Clone, Copy)]
struct J2kHtCleanupParams {
    width: u32,
    height: u32,
    coded_len: u32,
    cleanup_length: u32,
    refinement_length: u32,
    missing_msbs: u32,
    num_bitplanes: u32,
    reconstruction: u32,
    number_of_coding_passes: u32,
    output_stride: u32,
    output_offset: u32,
    dequantization_step: f32,
    stripe_causal: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct J2kHtCleanupBatchJob {
    coded_offset: u32,
    width: u32,
    height: u32,
    coded_len: u32,
    cleanup_length: u32,
    refinement_length: u32,
    missing_msbs: u32,
    num_bitplanes: u32,
    reconstruction: u32,
    number_of_coding_passes: u32,
    output_stride: u32,
    output_offset: u32,
    dequantization_step: f32,
    stripe_causal: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct J2kHtCleanupMultiBatchJob {
    output_ptr: u64,
    coded_offset: u32,
    width: u32,
    height: u32,
    coded_len: u32,
    cleanup_length: u32,
    refinement_length: u32,
    missing_msbs: u32,
    num_bitplanes: u32,
    number_of_coding_passes: u32,
    output_stride: u32,
    output_offset: u32,
    dequantization_step: f32,
    stripe_causal: u32,
    reconstruction: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct J2kHtStatus {
    code: u32,
    detail: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct J2kCoefficientClearTarget {
    output_ptr: u64,
    words: u64,
}

const COEFFICIENT_CLEAR_TARGETS_PER_BATCH: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct J2kCoefficientClearBatch {
    targets: [J2kCoefficientClearTarget; COEFFICIENT_CLEAR_TARGETS_PER_BATCH],
    target_count: u32,
    blocks_per_target: u32,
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
fn store_status(status: *mut J2kHtStatus, code: u32, detail: u32) {
    unsafe {
        (*status).code = code;
        (*status).detail = detail;
        (*status).reserved0 = 0;
        (*status).reserved1 = 0;
    }
}

#[inline(always)]
fn floor_log2_nonzero(value: u32) -> u32 {
    31 - value.max(1).leading_zeros()
}

#[inline(always)]
fn sample_mask(bit: u32) -> u32 {
    1 << (4 + bit)
}

#[inline(always)]
fn coefficient_to_float_bits(value: u32, k_max: u32, scale: f32, reconstruction: u32) -> u32 {
    let roi_shift = reconstruction & HT_ROI_SHIFT_MASK;
    let irreversible_midpoint = reconstruction & HT_IRREVERSIBLE_MIDPOINT_FLAG != 0;
    if !irreversible_midpoint {
        let coefficient = signed_sample(value, k_max);
        let magnitude = if coefficient < 0 {
            (-coefficient) as u32
        } else {
            coefficient as u32
        };
        let shifted = if roi_shift != 0 && magnitude >= 1 << roi_shift {
            (magnitude >> roi_shift) as i32
        } else {
            magnitude as i32
        };
        return ((if coefficient < 0 { -shifted } else { shifted }) as f32 * scale).to_bits();
    }

    let fixed_scale = f32::from_bits((k_max + 96) << 23);
    let magnitude = (value & 0x7fff_ffff) as f32 * fixed_scale;
    let roi_scale = f32::from_bits((127 - roi_shift) << 23);
    let roi_threshold = f32::from_bits((127 + roi_shift) << 23);
    let reconstructed = if roi_shift != 0 && magnitude >= roi_threshold {
        magnitude * roi_scale
    } else {
        magnitude
    };
    let coefficient = if value & 0x8000_0000 != 0 {
        -reconstructed
    } else {
        reconstructed
    };
    (coefficient * scale).to_bits()
}

#[inline(always)]
fn decoded_cleanup_sample_bits(value: u32, params: J2kHtCleanupParams, dequantize: bool) -> u32 {
    if dequantize {
        coefficient_to_float_bits(
            value,
            params.num_bitplanes + (params.reconstruction & HT_ROI_SHIFT_MASK),
            params.dequantization_step,
            params.reconstruction,
        )
    } else {
        value
    }
}

#[inline(always)]
fn store_decoded_sample(
    decoded_data: *mut u32,
    index: u32,
    value: u32,
    params: J2kHtCleanupParams,
    dequantize: bool,
) {
    simt_store(
        decoded_data,
        index as usize,
        decoded_cleanup_sample_bits(value, params, dequantize),
    );
}

#[inline(always)]
fn cleanup_scup(
    coded_data: *const u8,
    params: J2kHtCleanupParams,
    status: *mut J2kHtStatus,
    cleanup_only: bool,
    dequantize: bool,
) -> u32 {
    store_status(status, HT_STATUS_OK, 0);

    let mut num_passes = params.number_of_coding_passes;
    if num_passes > 1 && params.refinement_length == 0 {
        num_passes = 1;
    }
    if cleanup_only && params.refinement_length != 0 {
        store_status(status, HT_STATUS_UNSUPPORTED, 17);
        return 0;
    }
    if dequantize
        && (!cleanup_only || params.number_of_coding_passes > 1 || params.refinement_length != 0)
    {
        store_status(status, HT_STATUS_UNSUPPORTED, 18);
        return 0;
    }
    if params.width == 0 || params.height == 0 {
        return 0;
    }
    if params.width > HT_MAX_WIDTH
        || params.height > HT_MAX_HEIGHT
        || params.width * params.height > HT_MAX_COEFFICIENTS
    {
        store_status(status, HT_STATUS_UNSUPPORTED, 1);
        return 0;
    }
    let roi_shift = params.reconstruction & HT_ROI_SHIFT_MASK;
    if params.num_bitplanes == 0
        || params.num_bitplanes > 31
        || roi_shift > 31 - params.num_bitplanes
    {
        store_status(status, HT_STATUS_FAIL, 2);
        return 0;
    }
    if num_passes > 3 || params.missing_msbs > 30 {
        store_status(status, HT_STATUS_FAIL, 3);
        return 0;
    }
    let lcup = params.cleanup_length;
    if lcup < 2 || params.coded_len < lcup + params.refinement_length {
        store_status(status, HT_STATUS_FAIL, 4);
        return 0;
    }
    let scup = ((load_u8(coded_data, lcup - 1) as u32) << 4)
        + (load_u8(coded_data, lcup - 2) as u32 & 0x0f);
    if scup < 2 || scup > lcup || scup > 4079 {
        store_status(status, HT_STATUS_FAIL, 5);
        return 0;
    }

    let quad_rows = (params.height + 1) / 2;
    let sstr = (params.width + 9) & !7;
    if sstr > HT_MAX_SSTR || (sstr * (quad_rows + 1)) as usize > HT_MAX_SCRATCH {
        store_status(status, HT_STATUS_UNSUPPORTED, 6);
        return 0;
    }

    scup
}

// One warp consumes at most 32 quads (3968 bits) per prefix sum. A circular
// 8192-bit window retains that chunk, fetch lookahead, and the final byte group
// without storing the entire MagSgn segment in shared memory.
const HT_MAG_WORDS: usize = 256;
const HT_VN_ROW: usize = HT_MAX_WIDTH as usize + 2;

#[inline(always)]
fn warp_prefix_sum(mut value: u32, lane: u32) -> u32 {
    let mut delta = 1;
    while delta < 32 {
        let previous = warp::shuffle_up(value, delta);
        if lane >= delta {
            value += previous;
        }
        delta *= 2;
    }
    value
}

#[inline(always)]
fn fill_magsgn_window(
    data: *const u8,
    data_len: u32,
    words: *mut u32,
    byte_cursor: &mut u32,
    loaded_bits: &mut u32,
    needed_bits: u32,
    lane: u32,
) {
    while *byte_cursor < data_len && *loaded_bits < needed_bits {
        let byte_index = *byte_cursor + lane;
        let present = byte_index < data_len;
        let stuffed = present && byte_index != 0 && load_u8(data, byte_index - 1) == 0xff;
        let stuffed_mask = warp::ballot(stuffed);
        let offset = *loaded_bits + lane * 8 - (stuffed_mask & warp::lanemask_lt()).count_ones();
        let end = *loaded_bits + 8 * (data_len - *byte_cursor).min(32) - stuffed_mask.count_ones();
        // Each lane clears a distinct new word; preserve the partial word from
        // the previous group, then merge adjacent bytes atomically.
        let clear = (*loaded_bits + 31) / 32 + lane;
        if clear < (end + 31) / 32 {
            simt_store(words, clear as usize % HT_MAG_WORDS, 0);
        }
        warp::sync_mask(u32::MAX);
        if present {
            let byte = load_u8(data, byte_index) as u32 & if stuffed { 0x7f } else { 0xff };
            let word = (offset / 32) as usize;
            let shift = offset % 32;
            // SAFETY: `words` is this block's `HT_MAG_WORDS` shared-memory
            // window; the index is reduced modulo its length and is only ever
            // accessed atomically while lanes merge bytes into shared words.
            unsafe {
                BlockAtomicU32::from_ptr(simt_mut_ptr_at(words, word % HT_MAG_WORDS))
                    .fetch_or(byte << shift, AtomicOrdering::Relaxed);
            }
            if shift + 8 - stuffed as u32 > 32 {
                // SAFETY: as above, the wrapped index stays inside the window.
                unsafe {
                    BlockAtomicU32::from_ptr(simt_mut_ptr_at(words, (word + 1) % HT_MAG_WORDS))
                        .fetch_or(byte >> (32 - shift), AtomicOrdering::Relaxed);
                }
            }
        }
        warp::sync_mask(u32::MAX);
        *loaded_bits = end;
        *byte_cursor += 32;
    }
}

#[inline(always)]
fn magsgn_word(words: *const u32, index: u32, valid_bits: u32) -> u32 {
    let start = index * 32;
    if start >= valid_bits {
        return u32::MAX;
    }
    let value = simt_load(words, index as usize % HT_MAG_WORDS);
    if valid_bits - start < 32 {
        value | (u32::MAX << (valid_bits - start))
    } else {
        value
    }
}

#[inline(always)]
fn magsgn_fetch(words: *const u32, offset: u32, valid_bits: u32) -> u32 {
    let word = offset / 32;
    let shift = offset % 32;
    let value = magsgn_word(words, word, valid_bits) >> shift;
    if shift == 0 {
        value
    } else {
        value | (magsgn_word(words, word + 1, valid_bits) << (32 - shift))
    }
}

#[inline(always)]
fn decode_cleanup_magsgn_warp(
    coded_data: *const u8,
    symbols: *const u16,
    words: *mut u32,
    vn_rows: *mut u32,
    params: J2kHtCleanupParams,
    status: *mut J2kHtStatus,
    output: *mut u32,
    dequantize: bool,
) {
    let lane = thread::threadIdx_x();
    let scup = ((load_u8(coded_data, params.cleanup_length - 1) as u32) << 4)
        + (load_u8(coded_data, params.cleanup_length - 2) as u32 & 0xf);
    let mut byte_cursor = 0;
    let mut valid_bits = 0;
    let mut index = lane as usize;
    while index < 2 * HT_VN_ROW {
        simt_store(vn_rows, index, 0);
        index += 32;
    }
    warp::sync_mask(u32::MAX);
    let p = 30 - params.missing_msbs;
    let sstr = (params.width + 9) & !7;
    let quads = (params.width + 1) / 2;
    let mut bit_base = 0;
    let mut y = 0;
    while y < params.height {
        let row = ((y / 2) & 1) as usize * HT_VN_ROW;
        let prev = HT_VN_ROW - row;
        let mut quad_base = 0;
        while quad_base < quads {
            let quad = quad_base + lane;
            let x = quad * 2;
            let active = quad < quads;
            let mut inf = 0;
            let mut uq = 0;
            if active {
                let symbol = (y / 2 * sstr + quad * 2) as usize;
                inf = simt_load(symbols, symbol) as u32;
                uq = simt_load(symbols, symbol + 1) as u32;
                if y != 0 {
                    let previous = simt_load(vn_rows.cast_const(), prev + x as usize)
                        | simt_load(vn_rows.cast_const(), prev + x as usize + 1)
                        | simt_load(vn_rows.cast_const(), prev + x as usize + 2)
                        | simt_load(vn_rows.cast_const(), prev + x as usize + 3);
                    let gamma = inf & 0xf0;
                    uq += if gamma & gamma.wrapping_sub(0x10) != 0 {
                        floor_log2_nonzero(previous | 2)
                    } else {
                        1
                    };
                }
            }
            if warp::ballot(active && uq > params.missing_msbs + 2) != 0 {
                if lane == 0 {
                    store_status(status, HT_STATUS_FAIL, if y == 0 { 13 } else { 14 });
                }
                return;
            }
            let sample_count = if x + 1 < params.width { 4 } else { 2 };
            let mut count = 0;
            let mut bit = 0;
            while bit < sample_count {
                if inf & sample_mask(bit) != 0 {
                    count += uq - ((inf >> (12 + bit)) & 1);
                }
                bit += 1;
            }
            let prefix = warp_prefix_sum(count, lane);
            let mut offset = bit_base + prefix - count;
            bit_base += warp::shuffle(prefix, 31);
            fill_magsgn_window(
                coded_data,
                params.cleanup_length - scup,
                words,
                &mut byte_cursor,
                &mut valid_bits,
                bit_base + 32,
                lane,
            );
            if active {
                bit = 0;
                while bit < sample_count {
                    let mut value = 0;
                    let mut vn = 0;
                    if inf & sample_mask(bit) != 0 {
                        let ms = magsgn_fetch(words.cast_const(), offset, valid_bits);
                        let length = uq - ((inf >> (12 + bit)) & 1);
                        offset += length;
                        (value, vn) = mag_sgn_value(ms, length, inf, bit, p);
                    }
                    let sample_x = x + bit / 2;
                    let sample_y = y + bit % 2;
                    if sample_y < params.height {
                        store_decoded_sample(
                            output,
                            params.output_offset + sample_y * params.output_stride + sample_x,
                            value,
                            params,
                            dequantize,
                        );
                    }
                    if bit & 1 != 0 {
                        simt_store(vn_rows, row + sample_x as usize + 1, vn);
                    }
                    bit += 1;
                }
            }
            quad_base += 32;
        }
        warp::sync_mask(u32::MAX);
        y += 2;
    }
}

#[inline(always)]
fn params_from_batch_job(job: J2kHtCleanupBatchJob) -> J2kHtCleanupParams {
    J2kHtCleanupParams {
        width: job.width,
        height: job.height,
        coded_len: job.coded_len,
        cleanup_length: job.cleanup_length,
        refinement_length: job.refinement_length,
        missing_msbs: job.missing_msbs,
        num_bitplanes: job.num_bitplanes,
        reconstruction: job.reconstruction,
        number_of_coding_passes: job.number_of_coding_passes,
        output_stride: job.output_stride,
        output_offset: job.output_offset,
        dequantization_step: job.dequantization_step,
        stripe_causal: job.stripe_causal,
    }
}

#[inline(always)]
fn params_from_multi_job(job: J2kHtCleanupMultiBatchJob) -> J2kHtCleanupParams {
    J2kHtCleanupParams {
        width: job.width,
        height: job.height,
        coded_len: job.coded_len,
        cleanup_length: job.cleanup_length,
        refinement_length: job.refinement_length,
        missing_msbs: job.missing_msbs,
        num_bitplanes: job.num_bitplanes,
        reconstruction: job.reconstruction,
        number_of_coding_passes: job.number_of_coding_passes,
        output_stride: job.output_stride,
        output_offset: job.output_offset,
        dequantization_step: job.dequantization_step,
        stripe_causal: job.stripe_causal,
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub unsafe fn j2k_htj2k_decode_cleanup_symbols(
        coded_data: *const u8,
        jobs: *const J2kHtCleanupMultiBatchJob,
        vlc_table0: *const u16,
        vlc_table1: *const u16,
        uvlc_table0: *const u16,
        uvlc_table1: *const u16,
        status: *mut J2kHtStatus,
        job_count: u32,
        scratch: *mut u16,
        dequantize: u32,
        jobs_per_block: u32,
    ) {
        static mut TABLES: SharedArray<u16, 2624> = SharedArray::UNINIT;
        let lane = thread::threadIdx_x();
        let tables = unsafe { TABLES.as_mut_ptr() };
        let mut index = lane;
        while index < 2624 {
            let value = if index < 1024 {
                load_u16(vlc_table0, index)
            } else if index < 2048 {
                load_u16(vlc_table1, index - 1024)
            } else if index < 2368 {
                load_u16(uvlc_table0, index - 2048)
            } else {
                load_u16(uvlc_table1, index - 2368)
            };
            simt_store(tables, index as usize, value);
            index += 32;
        }
        thread::sync_threads();
        let gid = thread::blockIdx_x() * jobs_per_block + lane;
        if lane >= jobs_per_block || gid >= job_count {
            return;
        }
        let job = load_job(jobs, gid);
        let params = params_from_multi_job(job);
        let data = simt_const_ptr_at(coded_data, job.coded_offset as usize);
        let status = simt_mut_ptr_at(status, gid as usize);
        let scup = cleanup_scup(data, params, status, true, dequantize != 0);
        if scup == 0 {
            return;
        }
        // The host allocates `HT_MAX_SCRATCH` u16 entries per job (`cleanup_scratch`), `gid <
        // job_count`, and only this thread touches job `gid`'s slice. The two u16 of a quad are
        // stored as one u32: they begin at an even entry, and the allocation is aligned to more.
        let words = simt_mut_ptr_at(scratch, gid as usize * HT_MAX_SCRATCH).cast::<u32>();
        // The next kernel checks the exponent bounds.
        decode_symbols::<1>(
            data,
            params.cleanup_length,
            scup,
            words,
            ((params.width + 9) & !7) / 2,
            params.width,
            params.height,
            Tables {
                vlc0: tables,
                vlc1: simt_const_ptr_at(tables, 1024),
                uvlc0: simt_const_ptr_at(tables, 2048),
                uvlc1: simt_const_ptr_at(tables, 2368),
            },
        );
    }

    #[kernel]
    pub unsafe fn j2k_htj2k_decode_cleanup_magsgn(
        coded_data: *const u8,
        jobs: *const J2kHtCleanupMultiBatchJob,
        statuses: *mut J2kHtStatus,
        job_count: u32,
        scratch: *const u16,
        dequantize: u32,
    ) {
        static mut WORDS: SharedArray<u32, HT_MAG_WORDS> = SharedArray::UNINIT;
        static mut VN: SharedArray<u32, { 2 * HT_VN_ROW }> = SharedArray::UNINIT;
        let gid = thread::blockIdx_x();
        if gid >= job_count || simt_load(statuses.cast_const(), gid as usize).code != HT_STATUS_OK {
            return;
        }
        let job = load_job(jobs, gid);
        if job.width == 0 || job.height == 0 {
            return;
        }
        decode_cleanup_magsgn_warp(
            simt_const_ptr_at(coded_data, job.coded_offset as usize),
            simt_const_ptr_at(scratch, gid as usize * HT_MAX_SCRATCH),
            unsafe { WORDS.as_mut_ptr() },
            unsafe { VN.as_mut_ptr() },
            params_from_multi_job(job),
            simt_mut_ptr_at(statuses, gid as usize),
            job.output_ptr as usize as *mut u32,
            dequantize != 0,
        );
    }

    #[kernel]
    pub unsafe fn j2k_htj2k_decode_codeblocks(
        coded_data: *const u8,
        decoded_data: *mut u32,
        jobs: *const J2kHtCleanupBatchJob,
        vlc_table0: *const u16,
        vlc_table1: *const u16,
        uvlc_table0: *const u16,
        uvlc_table1: *const u16,
        status: *mut J2kHtStatus,
        job_count: u32,
    ) {
        let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if gid >= job_count {
            return;
        }
        let job = load_job(jobs, gid);
        decode_block(
            simt_const_ptr_at(coded_data, job.coded_offset as usize),
            decoded_data,
            params_from_batch_job(job),
            Tables {
                vlc0: vlc_table0,
                vlc1: vlc_table1,
                uvlc0: uvlc_table0,
                uvlc1: uvlc_table1,
            },
            simt_mut_ptr_at(status, gid as usize),
        );
    }

    #[kernel]
    pub unsafe fn j2k_htj2k_decode_codeblocks_multi(
        coded_data: *const u8,
        jobs: *const J2kHtCleanupMultiBatchJob,
        vlc_table0: *const u16,
        vlc_table1: *const u16,
        uvlc_table0: *const u16,
        uvlc_table1: *const u16,
        status: *mut J2kHtStatus,
        job_count: u32,
    ) {
        let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if gid >= job_count {
            return;
        }
        let job = load_job(jobs, gid);
        decode_block(
            simt_const_ptr_at(coded_data, job.coded_offset as usize),
            job.output_ptr as usize as *mut u32,
            params_from_multi_job(job),
            Tables {
                vlc0: vlc_table0,
                vlc1: vlc_table1,
                uvlc0: uvlc_table0,
                uvlc1: uvlc_table1,
            },
            simt_mut_ptr_at(status, gid as usize),
        );
    }

    #[kernel]
    pub unsafe fn j2k_htj2k_clear_coefficient_targets(params: J2kCoefficientClearBatch) {
        let target_index = thread::blockIdx_y();
        if target_index >= params.target_count {
            return;
        }
        let target = params.targets[target_index as usize];
        let output = target.output_ptr as usize as *mut u32;
        let mut word = u64::from(thread::blockIdx_x() * thread::blockDim_x())
            + u64::from(thread::threadIdx_x());
        let stride = u64::from(params.blocks_per_target * thread::blockDim_x());
        while word < target.words {
            simt_store(output, word as usize, 0);
            word += stride;
        }
    }
}

fn main() {}
