// SPDX-License-Identifier: MIT OR Apache-2.0

// The serial MEL/VLC walk uses one lane per block. Store each quad's (U << 16) |
// entry in its own output at (q, 2r) for widths up to 64 and (2q, 2r) otherwise.
// Packing narrow rows halves memory traffic.
//
// MagSgn uses one SIMD group per block. Each lane derives a quad's bit count from
// that entry and the previous row's exponents. A prefix sum locates its bits in
// the shared destuffed window before the samples overwrite the entry.

constant uint J2K_HT_SIMD_LANES = 32u;
constant uint J2K_HT_SIMD_BLOCKS_PER_GROUP = 4u;
// 8192 destuffed bits. One 32-quad chunk consumes at most 3968 bits, and each
// refill appends at most 1024 bits, so live bits never wrap onto themselves.
constant uint J2K_HT_SIMD_WINDOW_WORDS = 256u;
constant uint J2K_HT_SIMD_WINDOW_MASK = J2K_HT_SIMD_WINDOW_WORDS - 1u;
constant uint J2K_HT_SIMD_REFILL_BYTES = J2K_HT_SIMD_LANES * 4u;

// The VLC kernels run `lanes_per_simd` blocks per 32-thread SIMD group (the
// remaining lanes exit). Fewer blocks per group means less divergence between
// the serial walks; more means fewer groups to issue. The host picks the ratio
// from the job count.
struct J2kHtVlcDispatchParams {
    uint job_count;
    uint lanes_per_simd;
    uint mapped;
};

struct HtJobData {
    device const uchar *bytes;
};
static_assert(sizeof(HtJobData) == sizeof(ulong), "one GPU address per job");

inline device const uchar *ht_job_data(device const uchar *base, uint offset, uint index, uint mapped) {
    return mapped != 0u
        ? reinterpret_cast<device const HtJobData *>(base)[index].bytes
        : base + offset;
}

inline bool ht_vlc_job_index(
    J2kHtVlcDispatchParams dispatch,
    uint grid_x,
    thread uint &job_index
) {
    const uint lane = grid_x % J2K_HT_SIMD_LANES;
    job_index = (grid_x / J2K_HT_SIMD_LANES) * dispatch.lanes_per_simd + lane;
    return lane < dispatch.lanes_per_simd && job_index < dispatch.job_count;
}

// Bytes past `len` read as 0xFF, and a byte following 0xFF contributes
// only its low seven bits, as in `ht_unstuff_forward`.
inline void ht_simd_window_refill(
    device const uchar *data,
    uint len,
    threadgroup uint *window,
    thread uint &raw_pos,
    thread uint &window_end,
    thread uint &prev_ff,
    uint lane
) {
    const uint first_empty = (window_end + 31u) >> 5;
    window[(first_empty + lane) & J2K_HT_SIMD_WINDOW_MASK] = 0u;

    const uint base = raw_pos + lane * 4u;
    uint raw[4];
    for (uint j = 0u; j < 4u; ++j) {
        const uint k = base + j;
        raw[j] = k < len ? uint(data[k]) : 0xFFu;
    }
    const uint last_ff = raw[3] == 0xFFu ? 1u : 0u;
    const uint left_ff = simd_shuffle_up(last_ff, 1u);
    uint stuffed = lane == 0u ? prev_ff : left_ff;

    uint bits = 0u;
    uint count = 0u;
    for (uint j = 0u; j < 4u; ++j) {
        const uint value = stuffed != 0u ? (raw[j] & 0x7Fu) : raw[j];
        bits |= value << count;
        count += 8u - stuffed;
        stuffed = raw[j] == 0xFFu ? 1u : 0u;
    }

    const uint offset = window_end + simd_prefix_exclusive_sum(count);
    const uint total = simd_sum(count);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint word = offset >> 5;
    const uint shift = offset & 31u;
    threadgroup atomic_uint *atomic_window = (threadgroup atomic_uint *)window;
    atomic_fetch_or_explicit(
        &atomic_window[word & J2K_HT_SIMD_WINDOW_MASK], bits << shift, memory_order_relaxed
    );
    if (shift != 0u && shift + count > 32u) {
        atomic_fetch_or_explicit(
            &atomic_window[(word + 1u) & J2K_HT_SIMD_WINDOW_MASK],
            bits >> (32u - shift),
            memory_order_relaxed
        );
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    raw_pos += J2K_HT_SIMD_REFILL_BYTES;
    window_end += total;
    prev_ff = simd_broadcast(last_ff, J2K_HT_SIMD_LANES - 1u);
}

inline uint ht_simd_window_read32(threadgroup const uint *window, uint bit) {
    const uint word = bit >> 5;
    const uint shift = bit & 31u;
    const uint lo = window[word & J2K_HT_SIMD_WINDOW_MASK];
    if (shift == 0u) {
        return lo;
    }
    const uint hi = window[(word + 1u) & J2K_HT_SIMD_WINDOW_MASK];
    return (lo >> shift) | (hi << (32u - shift));
}

// WHY: The host packs only square power-of-two bands that start at a multiple
// of their size, so the mask yields the offset inside the band. Packed column
// pairs fill the first half of the f32 span.
inline J2kHtCleanupParams ht_packed_params(J2kHtCleanupParams params) {
    const uint mask = params.output_stride * params.output_stride - 1u;
    params.output_offset -= (params.output_offset & mask) / 2u;
    params.output_stride /= 2u;
    return params;
}

inline short ht_packed_sample(uint word, HtScale scale) {
    const int magnitude = int((word & 0x7FFFFFFFu) >> scale.fraction);
    return short((word & 0x80000000u) != 0u ? -magnitude : magnitude);
}

template<bool Narrow, bool FullRow = false, bool Packed = false>
inline void decode_ht_cleanup_magsgn_impl(
    device const uchar *coded_data,
    device uint *decoded_data,
    J2kHtCleanupParams params,
    device J2kHtStatus *status,
    threadgroup uint *v_n,
    threadgroup uint *window,
    uint lane
) {
    // The VLC kernel already reported validation failures; skip those blocks.
    HtCleanupGeometry geometry;
    uint detail = 0u;
    if (ht_cleanup_validate(coded_data, params, geometry, detail) != J2K_HT_STATUS_OK) {
        return;
    }

    const uint width = FullRow ? 2u * J2K_HT_SIMD_LANES : params.width;
    const uint height = params.height;
    const uint stride = params.output_stride;
    const uint quads = FullRow ? J2K_HT_SIMD_LANES : geometry.quads;
    const uint p = 30u - params.missing_msbs;
    const uint uq_limit = params.missing_msbs + 2u;
    const uint magsgn_len = params.cleanup_length - geometry.scup;
    const HtScale scale = ht_scale(params);

    uint raw_pos = 0u;
    uint window_end = 0u;
    uint prev_ff = 0u;
    uint bit_pos = 0u;
    uint previous_vn = 0u;
    uint previous_edge_vn = 0u;

    for (uint row = 0u; row < geometry.quad_rows; ++row) {
        const uint y = row * 2u;
        const bool second_row_present = y + 1u < height;
        device uint *row_out = decoded_data + params.output_offset + y * stride;
        uint carry_v_n3 = 0u;

        for (uint chunk = 0u; chunk < quads; chunk += J2K_HT_SIMD_LANES) {
            const uint q = chunk + lane;
            const bool active = q < quads;
            const bool has_right = active && q * 2u + 1u < width;

            const uint right_vn = Narrow ? simd_shuffle_down(previous_vn, 1u) : 0u;
            uint inf = 0u;
            uint uq = 0u;
            if (active) {
                // A narrow row has one chunk, and its prefix sum below orders
                // every lane's read of these words before any lane's writes.
                const uint quad_word = row_out[Narrow ? q : q * 2u];
                inf = quad_word & 0xFFFFu;
                const uint u_q = quad_word >> 16u;
                if (row == 0u) {
                    uq = u_q;
                } else {
                    uint gamma = inf & 0xF0u;
                    gamma &= gamma - 0x10u;
                    uint emax = Narrow
                        ? previous_vn | (q + 1u < quads ? right_vn : previous_edge_vn)
                        : v_n[q] | v_n[q + 1u];
                    emax = 31u - clz(emax | 2u);
                    const uint kappa = gamma != 0u ? emax : 1u;
                    uq = u_q + kappa;
                }
            }
            if (simd_any(active && uq > uq_limit)) {
                if (lane == 0u) {
                    set_ht_status(status, J2K_HT_STATUS_FAIL, row == 0u ? 13u : 14u);
                }
                return;
            }

            // Samples are consumed in column-major quad order: 0 and 1 always,
            // 2 and 3 only when the quad's right column exists.
            const uint m0 = (inf & sample_mask(0u)) != 0u ? uq - ((inf >> 12u) & 1u) : 0u;
            const uint m1 = (inf & sample_mask(1u)) != 0u ? uq - ((inf >> 13u) & 1u) : 0u;
            const uint m2 = has_right && (inf & sample_mask(2u)) != 0u
                ? uq - ((inf >> 14u) & 1u) : 0u;
            const uint m3 = has_right && (inf & sample_mask(3u)) != 0u
                ? uq - ((inf >> 15u) & 1u) : 0u;
            const uint quad_bits = m0 + m1 + m2 + m3;
            const uint lane_bit = simd_prefix_exclusive_sum(quad_bits);
            const uint chunk_bits = simd_sum(quad_bits);

            while (window_end < bit_pos + chunk_bits + 32u) {
                ht_simd_window_refill(
                    coded_data, magsgn_len, window, raw_pos, window_end, prev_ff, lane
                );
            }

            uint v_n1 = 0u;
            uint v_n3 = 0u;
            if (active) {
                // All cursors lie at or before the chunk's end, and the
                // window has another 32 valid bits. Issue the reads together,
                // then mask insignificant and absent samples. Usually the two
                // samples of a column are in the same 32 bits.
                const uint cursor = bit_pos + lane_bit;
                const uint ms0 = ht_simd_window_read32(window, cursor);
                const uint ms2 = ht_simd_window_read32(window, cursor + m0 + m1);
                uint ms1 = ms0 >> (m0 & 31u);
                uint ms3 = ms2 >> (m2 & 31u);
                if (uq_limit > 16u) {
                    ms1 = ht_simd_window_read32(window, cursor + m0);
                    ms3 = ht_simd_window_read32(window, cursor + m0 + m1 + m2);
                }
                const uint sig0 = 0u - uint((inf & sample_mask(0u)) != 0u);
                const uint sig1 = 0u - uint((inf & sample_mask(1u)) != 0u);
                const uint sig2 = 0u - uint(has_right && (inf & sample_mask(2u)) != 0u);
                const uint sig3 = 0u - uint(has_right && (inf & sample_mask(3u)) != 0u);
                const uint v0 = ht_mag_sgn_value(ms0, m0, (inf >> 8u) & 1u);
                const uint v1 = ht_mag_sgn_value(ms1, m1, (inf >> 9u) & 1u);
                const uint v2 = ht_mag_sgn_value(ms2, m2, (inf >> 10u) & 1u);
                const uint v3 = ht_mag_sgn_value(ms3, m3, (inf >> 11u) & 1u);
                const uint value0 = ht_sample_word(v0, p) & sig0;
                const uint value1 = ht_sample_word(v1, p) & sig1;
                const uint value2 = ht_sample_word(v2, p) & sig2;
                const uint value3 = ht_sample_word(v3, p) & sig3;
                v_n1 = (v1 | 1u) & sig1;
                v_n3 = (v3 | 1u) & sig3;
                device uint *out = row_out + q * 2u;
                if (Packed) {
                    row_out[q] = as_type<uint>(short2(
                        ht_packed_sample(value0, scale), ht_packed_sample(value2, scale)));
                    row_out[stride + q] = as_type<uint>(short2(
                        ht_packed_sample(value1, scale), ht_packed_sample(value3, scale)));
                } else {
                    const uint2 top = uint2(ht_sample_bits(value0, scale), ht_sample_bits(value2, scale));
                    const uint2 bottom = uint2(ht_sample_bits(value1, scale), ht_sample_bits(value3, scale));
                    if (has_right) {
                        *(device packed_uint2 *)out = top;
                        if (second_row_present) {
                            *(device packed_uint2 *)(out + stride) = bottom;
                        }
                    } else {
                        out[0] = top.x;
                        if (second_row_present) {
                            out[stride] = bottom.x;
                        }
                    }
                }
            }
            bit_pos += chunk_bits;

            // Every lane has read the previous row's exponents; publish this row's.
            if (!Narrow) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint left_v_n3 = simd_shuffle_up(v_n3, 1u);
            if (Narrow) {
                previous_vn = (lane == 0u ? 0u : left_v_n3) | v_n1;
            } else if (active) {
                v_n[q] = (lane == 0u ? carry_v_n3 : left_v_n3) | v_n1;
            }
            const uint last_lane = min(J2K_HT_SIMD_LANES - 1u, quads - 1u - chunk);
            carry_v_n3 = simd_shuffle(v_n3, ushort(last_lane));
        }
        if (Narrow) {
            previous_edge_vn = carry_v_n3;
        } else {
            if (lane == 0u) {
                v_n[quads] = carry_v_n3;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Common code blocks fit one SIMD group across a quad row. Keep that row's
// exponent context in registers and exchange it directly between lanes.
inline void decode_ht_cleanup_magsgn(
    device const uchar *coded_data,
    device uint *decoded_data,
    J2kHtCleanupParams params,
    device J2kHtStatus *status,
    threadgroup uint *v_n,
    threadgroup uint *window,
    uint lane
) {
    // WHY: A 64-column block gives every lane two columns. Constant bounds
    // let the compiler remove the partial-column checks and the chunk loop.
    if (params.width == 2u * J2K_HT_SIMD_LANES) {
        decode_ht_cleanup_magsgn_impl<true, true>(
            coded_data, decoded_data, params, status, v_n, window, lane
        );
    } else if (params.width < 2u * J2K_HT_SIMD_LANES) {
        decode_ht_cleanup_magsgn_impl<true>(
            coded_data, decoded_data, params, status, v_n, window, lane
        );
    } else {
        decode_ht_cleanup_magsgn_impl<false>(
            coded_data, decoded_data, params, status, v_n, window, lane
        );
    }
}

inline void decode_ht_cleanup_vlc(
    device const uchar *coded_data,
    device uint *decoded_data,
    J2kHtCleanupParams params,
    constant ushort *vlc_table0,
    constant ushort *vlc_table1,
    device J2kHtStatus *status
) {
    HtCleanupGeometry geometry;
    uint detail = 0u;
    const uint code = ht_cleanup_validate(coded_data, params, geometry, detail);
    set_ht_status(status, code, detail);
    if (code != J2K_HT_STATUS_OK || geometry.quads == 0u) {
        return;
    }
    device uint *words = decoded_data + params.output_offset;
    device const uint *idle = (device const uint *)status;
    if (params.width <= 64u && params.width != 1u) {
        ht_decode_symbols<2u, 1u>(coded_data, words, params, geometry, vlc_table0, vlc_table1, idle);
    } else {
        // With one sample, both places for the word of a quad are the same.
        ht_decode_symbols<8u, 2u>(coded_data, words, params, geometry, vlc_table0, vlc_table1, idle);
    }
}

kernel void j2k_decode_ht_cleanup_vlc_batched(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    constant ushort *vlc_table0 [[buffer(3)]],
    constant ushort *vlc_table1 [[buffer(4)]],
    constant ushort *uvlc_table0 [[buffer(5)]],
    constant ushort *uvlc_table1 [[buffer(6)]],
    device J2kHtStatus *status [[buffer(7)]],
    constant J2kHtVlcDispatchParams &dispatch [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    uint job_index = 0u;
    if (!ht_vlc_job_index(dispatch, gid, job_index)) {
        return;
    }
    const constant J2kHtCleanupBatchJob &job = jobs[job_index];
    const J2kHtCleanupParams params = ht_cleanup_params_from_job(job, 1u, job.output_offset);
    decode_ht_cleanup_vlc(
        ht_job_data(coded_data, job.coded_offset, job_index, dispatch.mapped), decoded_data, params,
        vlc_table0, vlc_table1, status + job_index
    );
}

kernel void j2k_decode_ht_cleanup_vlc_batched_i16(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    constant ushort *vlc_table0 [[buffer(3)]],
    constant ushort *vlc_table1 [[buffer(4)]],
    device J2kHtStatus *status [[buffer(7)]],
    constant J2kHtVlcDispatchParams &dispatch [[buffer(9)]],
    constant uint &packed_width [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    uint job_index = 0u;
    if (!ht_vlc_job_index(dispatch, gid, job_index)) {
        return;
    }
    const constant J2kHtCleanupBatchJob &job = jobs[job_index];
    J2kHtCleanupParams params = ht_cleanup_params_from_job(job, 1u, job.output_offset);
    if (packed_width == 0xFFFFFFFFu || job.output_stride == packed_width) {
        params = ht_packed_params(params);
    }
    decode_ht_cleanup_vlc(
        ht_job_data(coded_data, job.coded_offset, job_index, dispatch.mapped), decoded_data, params,
        vlc_table0, vlc_table1, status + job_index
    );
}

kernel void j2k_decode_ht_cleanup_vlc_repeated_batched(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    constant J2kHtRepeatedBatchParams &repeated [[buffer(3)]],
    constant ushort *vlc_table0 [[buffer(4)]],
    constant ushort *vlc_table1 [[buffer(5)]],
    constant ushort *uvlc_table0 [[buffer(6)]],
    constant ushort *uvlc_table1 [[buffer(7)]],
    device J2kHtStatus *status [[buffer(8)]],
    constant J2kHtVlcDispatchParams &dispatch [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint job_index = 0u;
    if (!ht_vlc_job_index(dispatch, gid.x, job_index) || gid.y >= repeated.batch_count) {
        return;
    }
    const constant J2kHtCleanupBatchJob &job = jobs[job_index];
    const J2kHtCleanupParams params = ht_cleanup_params_from_job(
        job, 1u, job.output_offset + gid.y * repeated.output_plane_len
    );
    decode_ht_cleanup_vlc(
        coded_data + job.coded_offset, decoded_data, params,
        vlc_table0, vlc_table1, status + gid.y * repeated.job_count + job_index
    );
}

kernel void j2k_decode_ht_cleanup_magsgn_batched(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    device J2kHtStatus *status [[buffer(7)]],
    constant J2kHtVlcDispatchParams &dispatch [[buffer(9)]],
    uint gid [[thread_position_in_grid]],
    uint simd_index [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint v_n[J2K_HT_SIMD_BLOCKS_PER_GROUP][J2K_HT_MAX_VN];
    threadgroup uint window[J2K_HT_SIMD_BLOCKS_PER_GROUP][J2K_HT_SIMD_WINDOW_WORDS];

    const uint job_index = gid / J2K_HT_SIMD_LANES;
    const constant J2kHtCleanupBatchJob &job = jobs[job_index];
    const J2kHtCleanupParams params = ht_cleanup_params_from_job(job, 1u, job.output_offset);
    decode_ht_cleanup_magsgn(
        ht_job_data(coded_data, job.coded_offset, job_index, dispatch.mapped), decoded_data, params, status + job_index,
        v_n[simd_index], window[simd_index], lane
    );
}

kernel void j2k_decode_ht_cleanup_magsgn_batched_i16(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    device J2kHtStatus *status [[buffer(7)]],
    constant uint &packed_width [[buffer(10)]],
    constant J2kHtVlcDispatchParams &dispatch [[buffer(9)]],
    uint gid [[thread_position_in_grid]],
    uint simd_index [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint v_n[J2K_HT_SIMD_BLOCKS_PER_GROUP][J2K_HT_MAX_VN];
    threadgroup uint window[J2K_HT_SIMD_BLOCKS_PER_GROUP][J2K_HT_SIMD_WINDOW_WORDS];

    const uint job_index = gid / J2K_HT_SIMD_LANES;
    const constant J2kHtCleanupBatchJob &job = jobs[job_index];
    const J2kHtCleanupParams params = ht_cleanup_params_from_job(job, 1u, job.output_offset);
    if (packed_width == 0xFFFFFFFFu || job.output_stride == packed_width) {
        decode_ht_cleanup_magsgn_impl<true, true, true>(
            ht_job_data(coded_data, job.coded_offset, job_index, dispatch.mapped), decoded_data, ht_packed_params(params), status + job_index,
            v_n[simd_index], window[simd_index], lane
        );
        return;
    }
    decode_ht_cleanup_magsgn(
        ht_job_data(coded_data, job.coded_offset, job_index, dispatch.mapped), decoded_data, params, status + job_index,
        v_n[simd_index], window[simd_index], lane
    );
}

kernel void j2k_decode_ht_cleanup_magsgn_repeated_batched(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    constant J2kHtRepeatedBatchParams &repeated [[buffer(3)]],
    device J2kHtStatus *status [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]],
    uint simd_index [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint v_n[J2K_HT_SIMD_BLOCKS_PER_GROUP][J2K_HT_MAX_VN];
    threadgroup uint window[J2K_HT_SIMD_BLOCKS_PER_GROUP][J2K_HT_SIMD_WINDOW_WORDS];

    const uint job_index = gid.x / J2K_HT_SIMD_LANES;
    if (job_index >= repeated.job_count || gid.y >= repeated.batch_count) {
        return;
    }
    const constant J2kHtCleanupBatchJob &job = jobs[job_index];
    const J2kHtCleanupParams params = ht_cleanup_params_from_job(
        job, 1u, job.output_offset + gid.y * repeated.output_plane_len
    );
    decode_ht_cleanup_magsgn(
        coded_data + job.coded_offset, decoded_data, params,
        status + gid.y * repeated.job_count + job_index,
        v_n[simd_index], window[simd_index], lane
    );
}
