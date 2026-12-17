inline bool jpeg_decode_idct_deposit_region_block_or_skip(
    thread BitReader &br,
    device const uchar *bytes,
    uint len,
    constant PreparedHuffman &dc_table,
    constant PreparedHuffman &ac_table,
    constant ushort *quant,
    thread int &prev_dc,
    device JpegDecodeStatus *status,
    device uchar *plane,
    uint stride,
    uint width,
    uint height,
    uint origin_x,
    uint origin_y,
    uint block_x,
    uint block_y,
    uint block_width,
    uint block_height,
    thread short coeffs[64],
    thread uchar pixels[64]
) {
    if (!block_intersects_rect(
        block_x,
        block_y,
        block_width,
        block_height,
        origin_x,
        origin_y,
        width,
        height
    )) {
        return decode_block_skip(br, bytes, len, dc_table, ac_table, prev_dc, status);
    }

    bool dc_only = false;
    if (!decode_block(br, bytes, len, dc_table, ac_table, quant, prev_dc, status, coeffs, dc_only)) {
        return false;
    }
    idct_block(coeffs, dc_only, pixels);
    deposit_block_region(plane, stride, width, height, origin_x, origin_y, block_x, block_y, pixels);
    return true;
}

inline bool jpeg_decode_deposit_scaled_region_block_or_skip(
    thread BitReader &br,
    device const uchar *bytes,
    uint len,
    constant PreparedHuffman &dc_table,
    constant PreparedHuffman &ac_table,
    constant ushort *quant,
    thread int &prev_dc,
    device JpegDecodeStatus *status,
    device uchar *plane,
    uint stride,
    uint width,
    uint height,
    uint origin_x,
    uint origin_y,
    uint block_x,
    uint block_y,
    uint block_width,
    uint block_height,
    uint scale_shift,
    thread short coeffs[64]
) {
    if (!block_intersects_rect(
        block_x,
        block_y,
        block_width,
        block_height,
        origin_x,
        origin_y,
        width,
        height
    )) {
        return decode_block_skip(br, bytes, len, dc_table, ac_table, prev_dc, status);
    }

    bool dc_only = false;
    if (!decode_block(br, bytes, len, dc_table, ac_table, quant, prev_dc, status, coeffs, dc_only)) {
        return false;
    }
    deposit_scaled_block_region(
        plane,
        stride,
        width,
        height,
        origin_x,
        origin_y,
        block_x,
        block_y,
        scale_shift,
        coeffs,
        dc_only
    );
    return true;
}

inline bool jpeg_decode_deposit_scaled_block(
    thread BitReader &br,
    device const uchar *bytes,
    uint len,
    constant PreparedHuffman &dc_table,
    constant PreparedHuffman &ac_table,
    constant ushort *quant,
    thread int &prev_dc,
    device JpegDecodeStatus *status,
    device uchar *plane,
    uint stride,
    uint width,
    uint height,
    uint block_x,
    uint block_y,
    uint scale_shift,
    thread short coeffs[64]
) {
    bool dc_only = false;
    if (!decode_block(br, bytes, len, dc_table, ac_table, quant, prev_dc, status, coeffs, dc_only)) {
        return false;
    }
    deposit_scaled_block(plane, stride, width, height, block_x, block_y, scale_shift, coeffs, dc_only);
    return true;
}

inline void jpeg_decode_clear_meta_quad(device uint *meta, uint base) {
    for (uint index = 0u; index < 4u; ++index) { meta[base + index] = 0u; }
}

inline uint jpeg_clamped_extent(uint origin, uint span, uint limit) {
    return min(span, limit - min(origin, limit));
}

inline bool jpeg_skip_h2v2_boundary_repair_row(uint row, uint row_count, uint mcu_rows, bool has_top_edge, bool has_bottom_edge) {
    return mcu_rows > 1u && ((has_top_edge && row == 0u) || (has_bottom_edge && row + 1u == row_count));
}

inline uchar h2v1_boundary_left_from_samples(uchar left, uchar right) { return uchar((3u * uint(left) + uint(right) + 2u) >> 2); }

inline uchar h2v1_boundary_right_from_samples(uchar left, uchar right) { return uchar((3u * uint(right) + uint(left) + 1u) >> 2); }

inline void jpeg_write_ycbcr_rgba(
    texture2d<float, access::write> out,
    uint2 pos,
    uchar y_value,
    uchar cb_value,
    uchar cr_value,
    uint alpha
) {
    out.write(rgba_float_ycbcr(y_value, cb_value, cr_value, alpha), pos);
}

inline void jpeg_write_h2v2_boundary_pair(
    texture2d<float, access::write> out,
    uint2 left_pos,
    uint2 right_pos,
    uchar left_y,
    uchar right_y,
    uint left_cb_sum,
    uint left_cr_sum,
    uint right_cb_sum,
    uint right_cr_sum,
    uint alpha
) {
    const uchar left_cb = h2v2_boundary_left_from_sums(left_cb_sum, right_cb_sum);
    const uchar left_cr = h2v2_boundary_left_from_sums(left_cr_sum, right_cr_sum);
    const uchar right_cb = h2v2_boundary_right_from_sums(left_cb_sum, right_cb_sum);
    const uchar right_cr = h2v2_boundary_right_from_sums(left_cr_sum, right_cr_sum);
    jpeg_write_ycbcr_rgba(out, left_pos, left_y, left_cb, left_cr, alpha);
    jpeg_write_ycbcr_rgba(out, right_pos, right_y, right_cb, right_cr, alpha);
}

enum JpegPlaneDecodeMode { JpegFullPlane, JpegRegionPlane, JpegScaledPlane, JpegScaledRegionPlane };

struct JpegEntropyPlane {
    device uchar *samples;
    constant PreparedHuffman *dc;
    constant PreparedHuffman *ac;
    constant ushort *quant;
};

struct JpegScanThread {
    BitReader reader;
    uint first_mcu;
    uint end_mcu;
    uint entropy_end;
    uint tile;
    int y_dc;
    int cb_dc;
    int cr_dc;
};

struct JpegRestartScan {
    uint interval;
    uint offset_count;
    uint first_mcu;
    uint entropy_len;
    device const uint *offsets;
};

struct JpegBatchScan {
    uint segments;
    uint tiles;
    device const uint *offsets;
    device const uint *lengths;
};

inline bool jpeg_start_scan(JpegRestartScan scan, uint gid, uint mcus,
    device const JpegEntropyCheckpoint *checkpoints, thread JpegScanThread &state) {
    state.tile = 0u;
    state.entropy_end = scan.entropy_len;
    return configure_entropy_thread(gid, mcus, scan.interval, scan.offset_count,
        scan.first_mcu, scan.offsets, checkpoints, state.reader, state.first_mcu,
        state.end_mcu, state.y_dc, state.cb_dc, state.cr_dc);
}

inline bool jpeg_start_scan(JpegBatchScan scan, uint gid, uint mcus,
    device const JpegEntropyCheckpoint *checkpoints, thread JpegScanThread &state) {
    return configure_batch_entropy_thread(gid, mcus, scan.segments, scan.tiles,
        scan.offsets, scan.lengths, checkpoints, state.reader, state.tile, state.first_mcu,
        state.end_mcu, state.entropy_end, state.y_dc, state.cb_dc, state.cr_dc);
}

inline bool jpeg_decode_texture_block(
    thread JpegScanThread &scan, device const uchar *bytes, device JpegDecodeStatus *status,
    constant PreparedHuffman &dc_table, constant PreparedHuffman &ac_table, constant ushort *quant,
    thread int &dc, thread short *coefficients, thread uchar *pixels
) {
    bool dc_only = false;
    if (!decode_block(scan.reader, bytes, scan.entropy_end, dc_table, ac_table, quant,
            dc, status, coefficients, dc_only)) {
        return false;
    }
    idct_block(coefficients, dc_only, pixels);
    return true;
}

struct JpegPlaneWindow {
    uint2 size;
    uint2 origin;
    uint shift;
};

template<JpegPlaneDecodeMode Mode>
inline bool jpeg_decode_planar_block(
    thread JpegScanThread &state, device const uchar *bytes, device JpegDecodeStatus *status,
    JpegEntropyPlane plane, thread int &dc, JpegPlaneWindow window, uint2 position,
    thread short *coefficients, thread uchar *pixels
) {
    const uint width = window.size.x;
    const uint height = window.size.y;
    const uint scale = window.shift;
    if (Mode == JpegScaledRegionPlane) {
        const uint edge = 8u >> scale;
        return jpeg_decode_deposit_scaled_region_block_or_skip(state.reader, bytes, state.entropy_end,
            *plane.dc, *plane.ac, plane.quant, dc, status, plane.samples, width, width, height,
            window.origin.x, window.origin.y, position.x, position.y, edge, edge, scale, coefficients);
    }
    if (Mode == JpegRegionPlane) {
        return jpeg_decode_idct_deposit_region_block_or_skip(state.reader, bytes, state.entropy_end,
            *plane.dc, *plane.ac, plane.quant, dc, status, plane.samples, width, width, height,
            window.origin.x, window.origin.y, position.x, position.y, 8u, 8u, coefficients, pixels);
    }
    if (Mode == JpegScaledPlane) {
        return jpeg_decode_deposit_scaled_block(state.reader, bytes, state.entropy_end,
            *plane.dc, *plane.ac, plane.quant, dc, status, plane.samples, width, width, height,
            position.x, position.y, scale, coefficients);
    }
    return decode_idct_deposit_block(state.reader, bytes, state.entropy_end,
        *plane.dc, *plane.ac, plane.quant, dc, status, plane.samples, width, width, height,
        position.x, position.y, coefficients);
}

// Keep the full 4:2:0 and 4:4:4 batch kernels specialized. The shared
// loop slowed small texture batches in the Metal decode benchmark.
template<uint Horizontal, uint Vertical, JpegPlaneDecodeMode Mode, typename Scan>
inline void jpeg_decode_planar_scan(
    Scan scan, uint gid, device const uchar *bytes, device const JpegEntropyCheckpoint *checkpoints,
    device JpegDecodeStatus *statuses, uint2 mcu_grid, JpegEntropyPlane y, JpegEntropyPlane cb,
    JpegEntropyPlane cr, JpegPlaneWindow luma, uint2 chroma_size
) {
    JpegScanThread state = {};
    if (!jpeg_start_scan(scan, gid, mcu_grid.x * mcu_grid.y, checkpoints, state)) {
        return;
    }
    device JpegDecodeStatus *status = statuses + gid;
    init_decode_status(status);

    // At reduced 4:2:0 resolutions the chroma IDCT retains one extra scale step.
    const bool full_chroma = Horizontal == 2u && Vertical == 2u && luma.shift != 0u;
    const JpegPlaneWindow chroma = {chroma_size,
        full_chroma ? luma.origin : luma.origin / uint2(Horizontal, Vertical),
        full_chroma ? luma.shift - 1u : luma.shift};
    y.samples += state.tile * luma.size.x * luma.size.y;
    const uint chroma_offset = state.tile * chroma_size.x * chroma_size.y;
    cb.samples += chroma_offset;
    cr.samples += chroma_offset;
    const uint luma_edge = 8u >> luma.shift;
    const uint chroma_edge = 8u >> chroma.shift;
    thread short coefficients[64];
    thread uchar pixels[64];
    uint mx = 0u;
    uint my = 0u;
    init_mcu_cursor(state.first_mcu, mcu_grid.x, mx, my);
    for (uint mcu = state.first_mcu; mcu < state.end_mcu; ++mcu) {
        const uint2 base = uint2(mx * Horizontal, my * Vertical) * luma_edge;
        for (uint by = 0u; by < Vertical; ++by) {
            for (uint bx = 0u; bx < Horizontal; ++bx) {
                if (!jpeg_decode_planar_block<Mode>(state, bytes, status, y, state.y_dc,
                        luma, base + uint2(bx, by) * luma_edge, coefficients, pixels)) {
                    return;
                }
            }
        }
        const uint2 pos = uint2(mx, my) * chroma_edge;
        if (!jpeg_decode_planar_block<Mode>(state, bytes, status, cb, state.cb_dc, chroma,
                pos, coefficients, pixels) ||
            !jpeg_decode_planar_block<Mode>(state, bytes, status, cr, state.cr_dc, chroma,
                pos, coefficients, pixels)) {
            return;
        }
        advance_mcu_cursor(mx, my, mcu_grid.x);
    }
}

#define JPEG_PLANAR_INPUTS \
    gid, entropy, entropy_checkpoints, status, uint2(params.mcus_per_row, params.mcu_rows), \
    JpegEntropyPlane{y_plane, &y_dc, &y_ac, y_quant}, \
    JpegEntropyPlane{cb_plane, &cb_dc, &cb_ac, cb_quant}, \
    JpegEntropyPlane{cr_plane, &cr_dc, &cr_ac, cr_quant}

#define JPEG_RESTART_SCAN JpegRestartScan{params.restart_interval_mcus, params.restart_offset_count, \
    params.restart_start_mcu, params.entropy_len, restart_offsets}
#define JPEG_BATCH_SCAN JpegBatchScan{params.segment_count, params.tile_count, entropy_offsets, entropy_lens}
