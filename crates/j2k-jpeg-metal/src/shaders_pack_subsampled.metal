#define JPEG_BUFFER_PACK(Params, Grid) \
    device const uchar *y_plane [[buffer(0)]], \
    device const uchar *cb_plane [[buffer(1)]], \
    device const uchar *cr_plane [[buffer(2)]], \
    device uchar *out [[buffer(3)]], \
    constant Params &params [[buffer(4)]], \
    Grid gid [[thread_position_in_grid]]

#define JPEG_TEXTURE_PACK(Params, Grid) \
    device const uchar *y_plane [[buffer(0)]], \
    device const uchar *cb_plane [[buffer(1)]], \
    device const uchar *cr_plane [[buffer(2)]], \
    constant Params &params [[buffer(3)]], \
    texture2d<float, access::write> out [[texture(0)]], \
    Grid gid [[thread_position_in_grid]]

enum JpegChromaSampling { JpegH2V1, JpegH2V2 };

template<JpegChromaSampling Sampling, typename Params>
inline uchar2 jpeg_pack_chroma(
    device const uchar *cb_plane, device const uchar *cr_plane,
    constant Params &params, uint2 source
) {
    uchar cb;
    uchar cr;
    if (Sampling == JpegH2V2) {
        jpeg_sample_420_chroma(cb_plane, cr_plane, params.chroma_width, params.chroma_height,
            params.chroma_mode, source.x, source.y, cb, cr);
    } else {
        jpeg_sample_422_chroma(cb_plane, cr_plane, params.chroma_width, params.chroma_height,
            params.chroma_mode, source.x, source.y, cb, cr);
    }
    return uchar2(cb, cr);
}

template<JpegChromaSampling Sampling, typename Params>
inline void jpeg_pack_subsampled_pixel(
    device const uchar *y_plane, device const uchar *cb_plane, device const uchar *cr_plane,
    device uchar *out, constant Params &params, uint2 gid,
    uint2 source, uint2 source_size, uint output_format
) {
    if (gid.x >= params.width || gid.y >= params.height || any(source >= source_size)) {
        return;
    }
    const uchar y = y_plane[source.y * source_size.x + source.x];
    const uint row_offset = gid.y * params.out_stride;
    if (output_format == OUT_GRAY) {
        out[row_offset + gid.x] = y;
        return;
    }
    const uchar2 chroma = jpeg_pack_chroma<Sampling>(cb_plane, cr_plane, params, source);
    const uint offset = row_offset + gid.x * (output_format == OUT_RGB ? 3u : 4u);
    store_rgb_ycbcr(out, offset, y, chroma.x, chroma.y);
    if (output_format == OUT_RGBA) {
        out[offset + 3u] = uchar(params.alpha);
    }
}

template<JpegChromaSampling Sampling>
inline void jpeg_pack_windowed_rgb_batch(
    device const uchar *y_plane, device const uchar *cb_plane, device const uchar *cr_plane,
    device uchar *out, constant JpegWindowedPackBatchParams &params, uint3 gid
) {
    if (gid.z >= params.tile_count) {
        return;
    }
    const uint y_base = gid.z * params.src_width * params.src_height;
    const uint chroma_base = gid.z * params.chroma_width * params.chroma_height;
    const uint out_base = gid.z * params.out_stride * params.height;
    jpeg_pack_subsampled_pixel<Sampling>(y_plane + y_base, cb_plane + chroma_base,
        cr_plane + chroma_base, out + out_base, params, gid.xy,
        gid.xy + uint2(params.src_x, params.src_y), uint2(params.src_width, params.src_height), OUT_RGB);
}

template<JpegChromaSampling Sampling>
inline void jpeg_pack_windowed_texture(
    device const uchar *y_plane, device const uchar *cb_plane, device const uchar *cr_plane,
    constant JpegWindowedTexturePackBatchParams &params, texture2d<float, access::write> out, uint2 gid
) {
    const uint2 source = gid + uint2(params.src_x, params.src_y);
    if (gid.x >= params.width || gid.y >= params.height ||
        source.x >= params.src_width || source.y >= params.src_height) {
        return;
    }
    const uint y_base = params.tile_index * params.src_width * params.src_height;
    const uint chroma_base = params.tile_index * params.chroma_width * params.chroma_height;
    const uchar2 chroma = jpeg_pack_chroma<Sampling>(cb_plane + chroma_base, cr_plane + chroma_base, params, source);
    const uchar y = y_plane[y_base + source.y * params.src_width + source.x];
    out.write(rgba_float_ycbcr(y, chroma.x, chroma.y, params.alpha), gid);
}

kernel void jpeg_pack_420(JPEG_BUFFER_PACK(JpegFast420Params, uint2)) {
    jpeg_pack_subsampled_pixel<JpegH2V2>(y_plane, cb_plane, cr_plane, out, params, gid,
        gid, uint2(params.width, params.height), params.out_format);
}

kernel void jpeg_pack_420_rgb(JPEG_BUFFER_PACK(JpegFast420Params, uint2)) {
    jpeg_pack_subsampled_pixel<JpegH2V2>(y_plane, cb_plane, cr_plane, out, params, gid,
        gid, uint2(params.width, params.height), OUT_RGB);
}

kernel void jpeg_pack_420_rgb_batch(JPEG_BUFFER_PACK(JpegFast420BatchParams, uint3)) {
    const uint x0 = gid.x * 2u;
    const uint y0 = gid.y * 2u;
    if (x0 >= params.width || y0 >= params.height || gid.z >= params.tile_count) {
        return;
    }

    const uint y_plane_base = gid.z * params.width * params.height;
    const uint chroma_plane_base = gid.z * params.chroma_width * params.chroma_height;
    device const uchar *tile_y_plane = y_plane + y_plane_base;
    device const uchar *tile_cb_plane = cb_plane + chroma_plane_base;
    device const uchar *tile_cr_plane = cr_plane + chroma_plane_base;

    const uint x1 = x0 + 1u;
    const uint out_base = gid.z * params.out_stride * params.height;

    const uint chroma_y = min(y0 / 2u, params.chroma_height - 1u);
    const uint near_y = (y0 & 1u) == 0u
        ? (chroma_y == 0u ? 0u : chroma_y - 1u)
        : min(chroma_y + 1u, params.chroma_height - 1u);
    device const uchar *curr_cb = tile_cb_plane + chroma_y * params.chroma_width;
    device const uchar *near_cb = tile_cb_plane + near_y * params.chroma_width;
    device const uchar *curr_cr = tile_cr_plane + chroma_y * params.chroma_width;
    device const uchar *near_cr = tile_cr_plane + near_y * params.chroma_width;

    uchar cb0;
    uchar cb1;
    uchar cr0;
    uchar cr1;
    h2v2_sample_even_pair(near_cb, curr_cb, params.chroma_width, x0, cb0, cb1);
    h2v2_sample_even_pair(near_cr, curr_cr, params.chroma_width, x0, cr0, cr1);

    const uint y_idx0 = y0 * params.width + x0;
    const uint out_idx0 = out_base + y0 * params.out_stride + x0 * 3u;
    store_rgb_ycbcr(out, out_idx0, tile_y_plane[y_idx0], cb0, cr0);
    if (x1 < params.width) {
        store_rgb_ycbcr(out, out_idx0 + 3u, tile_y_plane[y_idx0 + 1u], cb1, cr1);
    }

    const uint y1 = y0 + 1u;
    if (y1 >= params.height) {
        return;
    }

    const uint chroma_y1 = min(y1 / 2u, params.chroma_height - 1u);
    const uint near_y1 = (y1 & 1u) == 0u
        ? (chroma_y1 == 0u ? 0u : chroma_y1 - 1u)
        : min(chroma_y1 + 1u, params.chroma_height - 1u);
    device const uchar *curr_cb1 = tile_cb_plane + chroma_y1 * params.chroma_width;
    device const uchar *near_cb1 = tile_cb_plane + near_y1 * params.chroma_width;
    device const uchar *curr_cr1 = tile_cr_plane + chroma_y1 * params.chroma_width;
    device const uchar *near_cr1 = tile_cr_plane + near_y1 * params.chroma_width;

    h2v2_sample_even_pair(near_cb1, curr_cb1, params.chroma_width, x0, cb0, cb1);
    h2v2_sample_even_pair(near_cr1, curr_cr1, params.chroma_width, x0, cr0, cr1);

    const uint y_idx1 = y1 * params.width + x0;
    const uint out_idx1 = out_base + y1 * params.out_stride + x0 * 3u;
    store_rgb_ycbcr(out, out_idx1, tile_y_plane[y_idx1], cb0, cr0);
    if (x1 < params.width) {
        store_rgb_ycbcr(out, out_idx1 + 3u, tile_y_plane[y_idx1 + 1u], cb1, cr1);
    }
}

kernel void jpeg_pack_420_rgba(JPEG_BUFFER_PACK(JpegFast420Params, uint2)) {
    jpeg_pack_subsampled_pixel<JpegH2V2>(y_plane, cb_plane, cr_plane, out, params, gid,
        gid, uint2(params.width, params.height), OUT_RGBA);
}

kernel void jpeg_pack_420_rgba_texture(JPEG_TEXTURE_PACK(JpegTexturePackBatchParams, uint2)) {
    const uint x0 = gid.x * 2u;
    const uint y0 = gid.y * 2u;
    if (x0 >= params.width || y0 >= params.height) {
        return;
    }

    const uint y_plane_base = params.tile_index * params.width * params.height;
    const uint chroma_plane_base = params.tile_index * params.chroma_width * params.chroma_height;
    device const uchar *tile_y_plane = y_plane + y_plane_base;
    device const uchar *tile_cb_plane = cb_plane + chroma_plane_base;
    device const uchar *tile_cr_plane = cr_plane + chroma_plane_base;

    const uint chroma_y = min(y0 / 2u, params.chroma_height - 1u);
    const uint near_y = (y0 & 1u) == 0u
        ? (chroma_y == 0u ? 0u : chroma_y - 1u)
        : min(chroma_y + 1u, params.chroma_height - 1u);
    device const uchar *curr_cb = tile_cb_plane + chroma_y * params.chroma_width;
    device const uchar *near_cb = tile_cb_plane + near_y * params.chroma_width;
    device const uchar *curr_cr = tile_cr_plane + chroma_y * params.chroma_width;
    device const uchar *near_cr = tile_cr_plane + near_y * params.chroma_width;

    uchar cb0;
    uchar cb1;
    uchar cr0;
    uchar cr1;
    h2v2_sample_even_pair(near_cb, curr_cb, params.chroma_width, x0, cb0, cb1);
    h2v2_sample_even_pair(near_cr, curr_cr, params.chroma_width, x0, cr0, cr1);

    const uint y_idx0 = y0 * params.width + x0;
    out.write(
        rgba_float_ycbcr(tile_y_plane[y_idx0], cb0, cr0, params.alpha),
        uint2(x0, y0)
    );
    const uint x1 = x0 + 1u;
    if (x1 < params.width) {
        out.write(
            rgba_float_ycbcr(tile_y_plane[y_idx0 + 1u], cb1, cr1, params.alpha),
            uint2(x1, y0)
        );
    }

    const uint y1 = y0 + 1u;
    if (y1 >= params.height) {
        return;
    }

    const uint chroma_y1 = min(y1 / 2u, params.chroma_height - 1u);
    const uint near_y1 = (y1 & 1u) == 0u
        ? (chroma_y1 == 0u ? 0u : chroma_y1 - 1u)
        : min(chroma_y1 + 1u, params.chroma_height - 1u);
    device const uchar *curr_cb1 = tile_cb_plane + chroma_y1 * params.chroma_width;
    device const uchar *near_cb1 = tile_cb_plane + near_y1 * params.chroma_width;
    device const uchar *curr_cr1 = tile_cr_plane + chroma_y1 * params.chroma_width;
    device const uchar *near_cr1 = tile_cr_plane + near_y1 * params.chroma_width;

    h2v2_sample_even_pair(near_cb1, curr_cb1, params.chroma_width, x0, cb0, cb1);
    h2v2_sample_even_pair(near_cr1, curr_cr1, params.chroma_width, x0, cr0, cr1);

    const uint y_idx1 = y1 * params.width + x0;
    out.write(
        rgba_float_ycbcr(tile_y_plane[y_idx1], cb0, cr0, params.alpha),
        uint2(x0, y1)
    );
    if (x1 < params.width) {
        out.write(
            rgba_float_ycbcr(tile_y_plane[y_idx1 + 1u], cb1, cr1, params.alpha),
            uint2(x1, y1)
        );
    }
}

kernel void jpeg_pack_422_rgb(JPEG_BUFFER_PACK(JpegFast420Params, uint2)) {
    jpeg_pack_subsampled_pixel<JpegH2V1>(y_plane, cb_plane, cr_plane, out, params, gid,
        gid, uint2(params.width, params.height), OUT_RGB);
}

kernel void jpeg_pack_422_rgb_batch(JPEG_BUFFER_PACK(JpegFast420BatchParams, uint3)) {
    const uint x0 = gid.x * 2u;
    if (x0 >= params.width || gid.y >= params.height || gid.z >= params.tile_count) {
        return;
    }

    const uint y_plane_base = gid.z * params.width * params.height;
    const uint chroma_plane_base = gid.z * params.chroma_width * params.chroma_height;
    device const uchar *tile_y_plane = y_plane + y_plane_base;
    device const uchar *tile_cb_plane = cb_plane + chroma_plane_base;
    device const uchar *tile_cr_plane = cr_plane + chroma_plane_base;

    const uint x1 = x0 + 1u;
    const uint y_idx = gid.y * params.width + x0;
    const uint chroma_y = min(gid.y, params.chroma_height - 1u);
    device const uchar *curr_cb = tile_cb_plane + chroma_y * params.chroma_width;
    device const uchar *curr_cr = tile_cr_plane + chroma_y * params.chroma_width;

    uchar cb0;
    uchar cb1;
    uchar cr0;
    uchar cr1;
    h2v1_sample_even_pair(curr_cb, params.chroma_width, x0, cb0, cb1);
    h2v1_sample_even_pair(curr_cr, params.chroma_width, x0, cr0, cr1);

    const uint out_base = gid.z * params.out_stride * params.height;
    const uint out_idx = out_base + gid.y * params.out_stride + x0 * 3u;
    store_rgb_ycbcr(out, out_idx, tile_y_plane[y_idx], cb0, cr0);
    if (x1 < params.width) {
        store_rgb_ycbcr(out, out_idx + 3u, tile_y_plane[y_idx + 1u], cb1, cr1);
    }
}

kernel void jpeg_pack_422_rgba_texture(JPEG_TEXTURE_PACK(JpegTexturePackBatchParams, uint2)) {
    const uint x0 = gid.x * 2u;
    if (x0 >= params.width || gid.y >= params.height) {
        return;
    }

    const uint y_plane_base = params.tile_index * params.width * params.height;
    const uint chroma_plane_base = params.tile_index * params.chroma_width * params.chroma_height;
    device const uchar *tile_y_plane = y_plane + y_plane_base;
    device const uchar *tile_cb_plane = cb_plane + chroma_plane_base;
    device const uchar *tile_cr_plane = cr_plane + chroma_plane_base;

    const uint y_idx = gid.y * params.width + x0;
    const uint chroma_y = min(gid.y, params.chroma_height - 1u);
    device const uchar *curr_cb = tile_cb_plane + chroma_y * params.chroma_width;
    device const uchar *curr_cr = tile_cr_plane + chroma_y * params.chroma_width;

    uchar cb0;
    uchar cb1;
    uchar cr0;
    uchar cr1;
    h2v1_sample_even_pair(curr_cb, params.chroma_width, x0, cb0, cb1);
    h2v1_sample_even_pair(curr_cr, params.chroma_width, x0, cr0, cr1);

    out.write(
        rgba_float_ycbcr(tile_y_plane[y_idx], cb0, cr0, params.alpha),
        uint2(x0, gid.y)
    );
    const uint x1 = x0 + 1u;
    if (x1 < params.width) {
        out.write(
            rgba_float_ycbcr(tile_y_plane[y_idx + 1u], cb1, cr1, params.alpha),
            uint2(x1, gid.y)
        );
    }
}

kernel void jpeg_pack_422_rgba(JPEG_BUFFER_PACK(JpegFast420Params, uint2)) {
    jpeg_pack_subsampled_pixel<JpegH2V1>(y_plane, cb_plane, cr_plane, out, params, gid,
        gid, uint2(params.width, params.height), OUT_RGBA);
}

kernel void jpeg_pack_422_windowed(JPEG_BUFFER_PACK(JpegFast420WindowedPackParams, uint2)) {
    jpeg_pack_subsampled_pixel<JpegH2V1>(y_plane, cb_plane, cr_plane, out, params, gid,
        gid + uint2(params.src_x, params.src_y), uint2(params.src_width, params.src_height), params.out_format);
}

kernel void jpeg_pack_422_windowed_rgb(JPEG_BUFFER_PACK(JpegFast420WindowedPackParams, uint2)) {
    jpeg_pack_subsampled_pixel<JpegH2V1>(y_plane, cb_plane, cr_plane, out, params, gid,
        gid + uint2(params.src_x, params.src_y), uint2(params.src_width, params.src_height), OUT_RGB);
}

kernel void jpeg_pack_422_windowed_rgb_batch(JPEG_BUFFER_PACK(JpegWindowedPackBatchParams, uint3)) {
    jpeg_pack_windowed_rgb_batch<JpegH2V1>(y_plane, cb_plane, cr_plane, out, params, gid);
}

kernel void jpeg_pack_422_windowed_rgba_texture(JPEG_TEXTURE_PACK(JpegWindowedTexturePackBatchParams, uint2)) {
    jpeg_pack_windowed_texture<JpegH2V1>(y_plane, cb_plane, cr_plane, params, out, gid);
}

kernel void jpeg_pack_422_windowed_rgba(JPEG_BUFFER_PACK(JpegFast420WindowedPackParams, uint2)) {
    jpeg_pack_subsampled_pixel<JpegH2V1>(y_plane, cb_plane, cr_plane, out, params, gid,
        gid + uint2(params.src_x, params.src_y), uint2(params.src_width, params.src_height), OUT_RGBA);
}

kernel void jpeg_pack_420_windowed(JPEG_BUFFER_PACK(JpegFast420WindowedPackParams, uint2)) {
    jpeg_pack_subsampled_pixel<JpegH2V2>(y_plane, cb_plane, cr_plane, out, params, gid,
        gid + uint2(params.src_x, params.src_y), uint2(params.src_width, params.src_height), params.out_format);
}

kernel void jpeg_pack_420_windowed_rgb(JPEG_BUFFER_PACK(JpegFast420WindowedPackParams, uint2)) {
    jpeg_pack_subsampled_pixel<JpegH2V2>(y_plane, cb_plane, cr_plane, out, params, gid,
        gid + uint2(params.src_x, params.src_y), uint2(params.src_width, params.src_height), OUT_RGB);
}

kernel void jpeg_pack_420_windowed_rgb_batch(JPEG_BUFFER_PACK(JpegWindowedPackBatchParams, uint3)) {
    jpeg_pack_windowed_rgb_batch<JpegH2V2>(y_plane, cb_plane, cr_plane, out, params, gid);
}

kernel void jpeg_pack_420_windowed_rgba_texture(JPEG_TEXTURE_PACK(JpegWindowedTexturePackBatchParams, uint2)) {
    jpeg_pack_windowed_texture<JpegH2V2>(y_plane, cb_plane, cr_plane, params, out, gid);
}

kernel void jpeg_copy_rgb8_to_rgba_texture(
    device const uchar *rgb [[buffer(0)]],
    constant JpegRgb8ToRgbaTextureParams &params [[buffer(1)]],
    texture2d<float, access::write> out [[texture(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    const uint idx = gid.y * params.in_stride + gid.x * 3u;
    out.write(float4(
        float(rgb[idx]) / 255.0f,
        float(rgb[idx + 1u]) / 255.0f,
        float(rgb[idx + 2u]) / 255.0f,
        float(params.alpha) / 255.0f
    ), gid);
}

kernel void jpeg_pack_420_windowed_rgba(JPEG_BUFFER_PACK(JpegFast420WindowedPackParams, uint2)) {
    jpeg_pack_subsampled_pixel<JpegH2V2>(y_plane, cb_plane, cr_plane, out, params, gid,
        gid + uint2(params.src_x, params.src_y), uint2(params.src_width, params.src_height), OUT_RGBA);
}
