kernel void jpeg_decode_fast422(JPEG_ENTROPY_PLANES(JpegFast420Params)) {
    const JpegPlaneWindow luma = {uint2(params.width, params.height), uint2(0u), 0u};
    jpeg_decode_planar_scan<2u, 1u, JpegFullPlane>(
        JPEG_RESTART_SCAN, JPEG_PLANAR_INPUTS, luma, uint2(params.chroma_width, params.chroma_height));
}

kernel void jpeg_decode_fast422_batch(JPEG_BATCH_ENTROPY_PLANES(JpegFast420BatchParams)) {
    const JpegPlaneWindow luma = {uint2(params.width, params.height), uint2(0u), 0u};
    jpeg_decode_planar_scan<2u, 1u, JpegFullPlane>(
        JPEG_BATCH_SCAN, JPEG_PLANAR_INPUTS, luma, uint2(params.chroma_width, params.chroma_height));
}

#ifdef J2K_TEST_BATCH_KERNELS
kernel void jpeg_decode_fast422_rgba_texture_batch(
    device const uchar *entropy [[buffer(0)]],
    JPEG_ENTROPY_TABLES(JpegFast422TextureBatchParams),
    JPEG_BATCH_SEGMENTS,
    device uint *boundary_meta [[buffer(18)]],
    device uchar *boundary_samples [[buffer(19)]],
    texture2d<float, access::write> out [[texture(0)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.segment_count) {
        return;
    }

    const uint total_mcus = params.mcus_per_row * params.mcu_rows;
    const uint status_index = params.tile_index * params.segment_count + gid;
    device JpegDecodeStatus *thread_status = status + status_index;
    init_decode_status(thread_status);
    const uint boundary_meta_base = fast422_boundary_meta_base(status_index);
    jpeg_decode_clear_meta_quad(boundary_meta, boundary_meta_base);

    JpegScanThread scan = {};
    const JpegBatchScan batch = {params.segment_count, params.tile_index + 1u, entropy_offsets, entropy_lens};
    if (!jpeg_start_scan(batch, status_index, total_mcus, entropy_checkpoints, scan) || scan.tile != params.tile_index) {
        return;
    }

    thread short coeffs[64];
    thread uchar y_left_pixels[64];
    thread uchar y_right_pixels[64];
    thread uchar cb_pixels[64];
    thread uchar cr_pixels[64];
    thread uchar prev_y_right_pixels[64];
    thread uchar prev_cb_pixels[64];
    thread uchar prev_cr_pixels[64];
    bool have_prev_horizontal = false;

    uint mx = 0u;
    uint my = 0u;
    init_mcu_cursor(scan.first_mcu, params.mcus_per_row, mx, my);
    for (uint mcu_index = scan.first_mcu; mcu_index < scan.end_mcu; ++mcu_index) {
        const uint y_x = mx * 16u;
        const uint y_y = my * 8u;

        if (!jpeg_decode_texture_block(scan, entropy, thread_status, y_dc, y_ac, y_quant,
                scan.y_dc, coeffs, y_left_pixels)) {
            return;
        }

        if (!jpeg_decode_texture_block(scan, entropy, thread_status, y_dc, y_ac, y_quant,
                scan.y_dc, coeffs, y_right_pixels)) {
            return;
        }

        if (!jpeg_decode_texture_block(scan, entropy, thread_status, cb_dc, cb_ac, cb_quant,
                scan.cb_dc, coeffs, cb_pixels)) {
            return;
        }

        if (!jpeg_decode_texture_block(scan, entropy, thread_status, cr_dc, cr_ac, cr_quant,
                scan.cr_dc, coeffs, cr_pixels)) {
            return;
        }

        const uint copy_width = jpeg_clamped_extent(y_x, 16u, params.width);
        const uint copy_height = jpeg_clamped_extent(y_y, 8u, params.height);
        const bool starts_mid_row = mcu_index == scan.first_mcu && mx > 0u;
        const bool ends_mid_row = mcu_index + 1u >= scan.end_mcu && mx + 1u < params.mcus_per_row;
        const uint boundary_sample_base = fast422_boundary_sample_base(status_index);
        if (starts_mid_row) {
            boundary_meta[boundary_meta_base] = y_x;
            boundary_meta[boundary_meta_base + 1u] = y_y;
            boundary_meta[boundary_meta_base + 2u] = 1u;
            for (uint by = 0u; by < copy_height; ++by) {
                boundary_samples[boundary_sample_base + by] = y_left_pixels[by * 8u];
                boundary_samples[boundary_sample_base + 8u + by] = cb_pixels[by * 8u];
                boundary_samples[boundary_sample_base + 16u + by] = cr_pixels[by * 8u];
            }
        }
        if (ends_mid_row) {
            boundary_meta[boundary_meta_base + 3u] = 1u;
            for (uint by = 0u; by < copy_height; ++by) {
                boundary_samples[boundary_sample_base + 24u + by] = y_right_pixels[by * 8u + 7u];
                boundary_samples[boundary_sample_base + 32u + by] = cb_pixels[by * 8u + 7u];
                boundary_samples[boundary_sample_base + 40u + by] = cr_pixels[by * 8u + 7u];
            }
        }
        if (have_prev_horizontal && mx > 0u) {
            const uint prev_x = y_x - 1u;
            for (uint by = 0u; by < copy_height; ++by) {
                thread const uchar *cb_row = cb_pixels + by * 8u;
                thread const uchar *cr_row = cr_pixels + by * 8u;
                thread const uchar *prev_cb_row = prev_cb_pixels + by * 8u;
                thread const uchar *prev_cr_row = prev_cr_pixels + by * 8u;
                const uchar y_value = prev_y_right_pixels[by * 8u + 7u];
                const uchar cb_value = h2v1_boundary_left_from_samples(prev_cb_row[7], cb_row[0]);
                const uchar cr_value = h2v1_boundary_left_from_samples(prev_cr_row[7], cr_row[0]);
                jpeg_write_ycbcr_rgba(out, uint2(prev_x, y_y + by), y_value, cb_value, cr_value, params.alpha);
            }
        }

        const uint local_sample_base = mx * 8u;
        const bool has_right_mcu = mx + 1u < params.mcus_per_row;
        const uint last_chroma_x = params.chroma_width * 2u - 1u;
        for (uint by = 0u; by < copy_height; ++by) {
            thread const uchar *cb_row = cb_pixels + by * 8u;
            thread const uchar *cr_row = cr_pixels + by * 8u;
            const uchar left_cb = mx == 0u || starts_mid_row
                ? cb_row[0]
                : prev_cb_pixels[by * 8u + 7u];
            const uchar left_cr = mx == 0u || starts_mid_row
                ? cr_row[0]
                : prev_cr_pixels[by * 8u + 7u];
            for (uint bx = 0u; bx < copy_width; ++bx) {
                const uint x = y_x + bx;
                if (starts_mid_row && bx == 0u) {
                    continue;
                }
                if (has_right_mcu && bx == 15u && (x & 1u) == 1u && x != last_chroma_x) {
                    continue;
                }
                const uchar y_value = bx < 8u
                    ? y_left_pixels[by * 8u + bx]
                    : y_right_pixels[by * 8u + (bx - 8u)];
                const uchar cb_value = h2v1_sample_thread_local(
                    cb_row,
                    params.chroma_width,
                    x,
                    local_sample_base,
                    left_cb
                );
                const uchar cr_value = h2v1_sample_thread_local(
                    cr_row,
                    params.chroma_width,
                    x,
                    local_sample_base,
                    left_cr
                );
                jpeg_write_ycbcr_rgba(out, uint2(x, y_y + by), y_value, cb_value, cr_value, params.alpha);
            }
        }

        for (uint i = 0u; i < 64u; ++i) {
            prev_y_right_pixels[i] = y_right_pixels[i];
            prev_cb_pixels[i] = cb_pixels[i];
            prev_cr_pixels[i] = cr_pixels[i];
        }
        have_prev_horizontal = true;
        advance_mcu_cursor(mx, my, params.mcus_per_row);
    }
}

kernel void jpeg_resolve_fast422_rgba_texture_boundaries(
    device const uint *boundary_meta [[buffer(0)]],
    device const uchar *boundary_samples [[buffer(1)]],
    constant JpegFast422TextureBatchParams &params [[buffer(2)]],
    texture2d<float, access::write> out [[texture(0)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u || gid >= params.segment_count) {
        return;
    }

    const uint record_index = params.tile_index * params.segment_count + gid;
    const uint previous_record_index = record_index - 1u;
    const uint meta_base = fast422_boundary_meta_base(record_index);
    const uint previous_meta_base = fast422_boundary_meta_base(previous_record_index);
    if (boundary_meta[meta_base + 2u] == 0u || boundary_meta[previous_meta_base + 3u] == 0u) {
        return;
    }

    const uint x = boundary_meta[meta_base];
    const uint y = boundary_meta[meta_base + 1u];
    if (x == 0u || x >= params.width || y >= params.height) {
        return;
    }

    const uint sample_base = fast422_boundary_sample_base(record_index);
    const uint previous_sample_base = fast422_boundary_sample_base(previous_record_index);
    const uint copy_height = min(8u, params.height - y);
    for (uint by = 0u; by < copy_height; ++by) {
        const uchar left_y = boundary_samples[previous_sample_base + 24u + by];
        const uchar left_cb = boundary_samples[previous_sample_base + 32u + by];
        const uchar left_cr = boundary_samples[previous_sample_base + 40u + by];
        const uchar right_y = boundary_samples[sample_base + by];
        const uchar right_cb = boundary_samples[sample_base + 8u + by];
        const uchar right_cr = boundary_samples[sample_base + 16u + by];
        const uchar resolved_left_cb = h2v1_boundary_left_from_samples(left_cb, right_cb);
        const uchar resolved_left_cr = h2v1_boundary_left_from_samples(left_cr, right_cr);
        const uchar resolved_right_cb = h2v1_boundary_right_from_samples(left_cb, right_cb);
        const uchar resolved_right_cr = h2v1_boundary_right_from_samples(left_cr, right_cr);
        const uint row_y = y + by;
        jpeg_write_ycbcr_rgba(out, uint2(x - 1u, row_y), left_y, resolved_left_cb, resolved_left_cr, params.alpha);
        jpeg_write_ycbcr_rgba(out, uint2(x, row_y), right_y, resolved_right_cb, resolved_right_cr, params.alpha);
    }
}
#endif

kernel void jpeg_decode_fast422_region(JPEG_ENTROPY_PLANES(JpegFast420Params)) {
    const JpegPlaneWindow luma = {uint2(params.width, params.height), uint2(params.origin_x, params.origin_y), 0u};
    jpeg_decode_planar_scan<2u, 1u, JpegRegionPlane>(
        JPEG_RESTART_SCAN, JPEG_PLANAR_INPUTS, luma, uint2(params.chroma_width, params.chroma_height));
}

kernel void jpeg_decode_fast422_scaled(JPEG_ENTROPY_PLANES(JpegFast420ScaledParams)) {
    const JpegPlaneWindow luma = {uint2(params.scaled_width, params.scaled_height), uint2(0u), params.scale_shift};
    jpeg_decode_planar_scan<2u, 1u, JpegScaledPlane>(
        JPEG_RESTART_SCAN, JPEG_PLANAR_INPUTS, luma, uint2(params.chroma_width, params.chroma_height));
}

kernel void jpeg_decode_fast422_scaled_region(JPEG_ENTROPY_PLANES(JpegFast420ScaledParams)) {
    const JpegPlaneWindow luma = {uint2(params.scaled_width, params.scaled_height), uint2(params.origin_x, params.origin_y), params.scale_shift};
    jpeg_decode_planar_scan<2u, 1u, JpegScaledRegionPlane>(
        JPEG_RESTART_SCAN, JPEG_PLANAR_INPUTS, luma, uint2(params.chroma_width, params.chroma_height));
}

kernel void jpeg_decode_fast422_scaled_region_batch(JPEG_BATCH_ENTROPY_PLANES(JpegFastRegionScaledBatchParams)) {
    const JpegPlaneWindow luma = {uint2(params.scaled_width, params.scaled_height), uint2(params.origin_x, params.origin_y), params.scale_shift};
    jpeg_decode_planar_scan<2u, 1u, JpegScaledRegionPlane>(
        JPEG_BATCH_SCAN, JPEG_PLANAR_INPUTS, luma, uint2(params.chroma_width, params.chroma_height));
}

kernel void jpeg_decode_fast420_region(JPEG_ENTROPY_PLANES(JpegFast420Params)) {
    const JpegPlaneWindow luma = {uint2(params.width, params.height), uint2(params.origin_x, params.origin_y), 0u};
    jpeg_decode_planar_scan<2u, 2u, JpegRegionPlane>(
        JPEG_RESTART_SCAN, JPEG_PLANAR_INPUTS, luma, uint2(params.chroma_width, params.chroma_height));
}

kernel void jpeg_decode_fast420_scaled(JPEG_ENTROPY_PLANES(JpegFast420ScaledParams)) {
    const JpegPlaneWindow luma = {uint2(params.scaled_width, params.scaled_height), uint2(0u), params.scale_shift};
    jpeg_decode_planar_scan<2u, 2u, JpegScaledPlane>(
        JPEG_RESTART_SCAN, JPEG_PLANAR_INPUTS, luma, uint2(params.chroma_width, params.chroma_height));
}

kernel void jpeg_decode_fast420_scaled_region(JPEG_ENTROPY_PLANES(JpegFast420ScaledParams)) {
    const JpegPlaneWindow luma = {uint2(params.scaled_width, params.scaled_height), uint2(params.origin_x, params.origin_y), params.scale_shift};
    jpeg_decode_planar_scan<2u, 2u, JpegScaledRegionPlane>(
        JPEG_RESTART_SCAN, JPEG_PLANAR_INPUTS, luma, uint2(params.chroma_width, params.chroma_height));
}

kernel void jpeg_decode_fast420_scaled_region_batch(JPEG_BATCH_ENTROPY_PLANES(JpegFastRegionScaledBatchParams)) {
    const JpegPlaneWindow luma = {uint2(params.scaled_width, params.scaled_height), uint2(params.origin_x, params.origin_y), params.scale_shift};
    jpeg_decode_planar_scan<2u, 2u, JpegScaledRegionPlane>(
        JPEG_BATCH_SCAN, JPEG_PLANAR_INPUTS, luma, uint2(params.chroma_width, params.chroma_height));
}
