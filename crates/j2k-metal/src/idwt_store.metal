// SPDX-License-Identifier: MIT OR Apache-2.0

// Must shift, round and pack samples exactly as the
// `j2k_store_component_gray_*` kernels do.

struct J2kStoreGrayU8 {
    static uchar pack(float value, float max_value, float u8_scale, float) {
        return scale_to_u8(value, max_value, u8_scale);
    }
};

struct J2kStoreGrayU16 {
    static ushort pack(float value, float max_value, float, float u16_scale) {
        return pack_to_u16(value, max_value, u16_scale);
    }
};

struct J2kStoreGrayI16 {
    static short pack(float value, float max_value, float, float) {
        return j2k_pack_native_i16(value, max_value);
    }
};

struct J2kStoreGrayI8WidenedU16 {
    static ushort pack(float value, float max_value, float, float) {
        return j2k_pack_signed_narrow_u16(value, max_value);
    }
};

template<typename Store, typename Sample>
struct J2kIdwtGrayStoreWriter {
    device Sample *out;
    J2kGrayStoreParams params;

    void write(uint x, uint y, float value) const {
        // Coordinates before the window wrap and fail the bound checks.
        const uint gx = x - params.source_x;
        const uint gy = y - params.source_y;
        if (gx >= params.copy_width || gy >= params.copy_height) {
            return;
        }
        out[params.output_item_offset + (params.output_y + gy) * params.output_stride +
            params.output_x + gx] =
            Store::pack(
                j2k_shift_centered_sample(value, params.addend, true),
                params.max_value,
                params.u8_scale,
                params.u16_scale
            );
    }
};

#define J2K_IDWT_GRAY_STORE_KERNELS(STORE, SAMPLE, SUFFIX)                                   \
kernel void j2k_idwt_reversible53_fused_2d_store_##SUFFIX(                                  \
    device const float *ll [[buffer(0)]],                                                     \
    device const float *hl [[buffer(1)]],                                                     \
    device const float *lh [[buffer(2)]],                                                     \
    device const float *hh [[buffer(3)]],                                                     \
    device SAMPLE *out [[buffer(4)]],                                                         \
    constant J2kIdwtSingleDecompositionParams &params [[buffer(5)]],                          \
    constant J2kGrayStoreParams &store [[buffer(6)]],                                         \
    uint2 group [[threadgroup_position_in_grid]],                                             \
    uint2 local [[thread_position_in_threadgroup]]                                            \
) {                                                                                           \
    threadgroup float tile[(J2K_IDWT53_2D_TILE_H + 2u * J2K_IDWT53_HALO) * J2K_IDWT53_2D_STRIDE]; \
    const J2kGrayStoreParams store_params = store;                                            \
    idwt53_fused_2d_core(                                                                     \
        ll, hl, lh, hh, J2kIdwtGrayStoreWriter<STORE, SAMPLE>{out, store_params}, params,     \
        group, local, tile                                                                    \
    );                                                                                        \
}                                                                                             \
kernel void j2k_idwt_irreversible97_fused_2d_store_##SUFFIX(                                \
    device const float *ll [[buffer(0)]],                                                     \
    device const float *hl [[buffer(1)]],                                                     \
    device const float *lh [[buffer(2)]],                                                     \
    device const float *hh [[buffer(3)]],                                                     \
    device SAMPLE *out [[buffer(4)]],                                                         \
    constant J2kIdwtSingleDecompositionParams &params [[buffer(5)]],                          \
    constant J2kIdwt97LiftSteps &horizontal [[buffer(6)]],                                    \
    constant J2kIdwt97LiftSteps &vertical [[buffer(7)]],                                      \
    constant J2kGrayStoreParams &store [[buffer(8)]],                                         \
    uint2 group [[threadgroup_position_in_grid]],                                             \
    uint2 local [[thread_position_in_threadgroup]]                                            \
) {                                                                                           \
    threadgroup float tile[(J2K_IDWT97_2D_TILE_H + 2u * J2K_IDWT97_HALO) * J2K_IDWT97_2D_STRIDE]; \
    const J2kGrayStoreParams store_params = store;                                            \
    idwt97_fused_2d_core(                                                                     \
        ll, hl, lh, hh, J2kIdwtGrayStoreWriter<STORE, SAMPLE>{out, store_params}, params,     \
        horizontal, vertical, group, local, tile                                              \
    );                                                                                        \
}

J2K_IDWT_GRAY_STORE_KERNELS(J2kStoreGrayU8, uchar, u8)
J2K_IDWT_GRAY_STORE_KERNELS(J2kStoreGrayU16, ushort, u16)
J2K_IDWT_GRAY_STORE_KERNELS(J2kStoreGrayI16, short, i16)
J2K_IDWT_GRAY_STORE_KERNELS(J2kStoreGrayI8WidenedU16, ushort, i8_widened_u16)

// A stacked batch's last level written straight into its dense grayscale
// group: the component store's shift, then the group pack's shift and pack,
// as `j2k_store_component_repeated` and `j2k_store_component_repeated_gray_*`
// apply them one after the other.
struct J2kStackedGrayStoreParams {
    uint source_x;
    uint source_y;
    uint copy_width;
    uint copy_height;
    uint output_stride;
    uint image_stride;
    float addend;
    uint round_centered;
    float max_value;
    float u8_scale;
    float u16_scale;
    uint reserved;
};

template<typename Store, typename Sample>
struct J2kIdwtStackedGrayStoreWriter {
    device Sample *out;
    J2kStackedGrayStoreParams params;

    void write(uint x, uint y, float value) const {
        const uint gx = x - params.source_x;
        const uint gy = y - params.source_y;
        if (gx >= params.copy_width || gy >= params.copy_height) {
            return;
        }
        const float stored =
            j2k_shift_centered_sample(value, params.addend, params.round_centered != 0u);
        out[gy * params.output_stride + gx] = Store::pack(
            j2k_shift_centered_sample(stored, 0.0f, true),
            params.max_value,
            params.u8_scale,
            params.u16_scale
        );
    }
};

#define J2K_IDWT_STACKED_GRAY_STORE_KERNELS(STORE, SAMPLE, SUFFIX)                           \
kernel void j2k_idwt_reversible53_fused_2d_batched_gray_store_##SUFFIX(                      \
    device const float *ll [[buffer(0)]],                                                     \
    device const float *hl [[buffer(1)]],                                                     \
    device const float *lh [[buffer(2)]],                                                     \
    device const float *hh [[buffer(3)]],                                                     \
    device SAMPLE *out [[buffer(4)]],                                                         \
    constant J2kRepeatedIdwtSingleDecompositionParams &params [[buffer(5)]],                  \
    constant J2kStackedGrayStoreParams &store [[buffer(6)]],                                  \
    uint3 group [[threadgroup_position_in_grid]],                                             \
    uint3 local [[thread_position_in_threadgroup]]                                            \
) {                                                                                           \
    threadgroup float tile[(J2K_IDWT53_2D_TILE_H + 2u * J2K_IDWT53_HALO) * J2K_IDWT53_2D_STRIDE]; \
    if (group.z >= params.batch_count) {                                                      \
        return;                                                                               \
    }                                                                                         \
    const J2kStackedGrayStoreParams store_params = store;                                     \
    idwt53_fused_2d_core(                                                                     \
        ll + group.z * params.ll_instance_stride,                                             \
        hl + group.z * params.hl_instance_stride,                                             \
        lh + group.z * params.lh_instance_stride,                                             \
        hh + group.z * params.hh_instance_stride,                                             \
        J2kIdwtStackedGrayStoreWriter<STORE, SAMPLE>{                                         \
            out + ulong(group.z) * store_params.image_stride, store_params},                  \
        params, group.xy, local.xy, tile                                                      \
    );                                                                                        \
}                                                                                             \
kernel void j2k_idwt_irreversible97_fused_2d_batched_gray_store_##SUFFIX(                    \
    device const float *ll [[buffer(0)]],                                                     \
    device const float *hl [[buffer(1)]],                                                     \
    device const float *lh [[buffer(2)]],                                                     \
    device const float *hh [[buffer(3)]],                                                     \
    device SAMPLE *out [[buffer(4)]],                                                         \
    constant J2kRepeatedIdwtSingleDecompositionParams &params [[buffer(5)]],                  \
    constant J2kIdwt97LiftSteps &horizontal [[buffer(6)]],                                    \
    constant J2kIdwt97LiftSteps &vertical [[buffer(7)]],                                      \
    constant J2kStackedGrayStoreParams &store [[buffer(8)]],                                  \
    uint3 group [[threadgroup_position_in_grid]],                                             \
    uint3 local [[thread_position_in_threadgroup]]                                            \
) {                                                                                           \
    threadgroup float tile[(J2K_IDWT97_2D_TILE_H + 2u * J2K_IDWT97_HALO) * J2K_IDWT97_2D_STRIDE]; \
    if (group.z >= params.batch_count) {                                                      \
        return;                                                                               \
    }                                                                                         \
    const J2kStackedGrayStoreParams store_params = store;                                     \
    idwt97_fused_2d_core(                                                                     \
        ll + group.z * params.ll_instance_stride,                                             \
        hl + group.z * params.hl_instance_stride,                                             \
        lh + group.z * params.lh_instance_stride,                                             \
        hh + group.z * params.hh_instance_stride,                                             \
        J2kIdwtStackedGrayStoreWriter<STORE, SAMPLE>{                                         \
            out + ulong(group.z) * store_params.image_stride, store_params},                  \
        params, horizontal, vertical, group.xy, local.xy, tile                                \
    );                                                                                        \
}

J2K_IDWT_STACKED_GRAY_STORE_KERNELS(J2kStoreGrayU8, uchar, u8)
J2K_IDWT_STACKED_GRAY_STORE_KERNELS(J2kStoreGrayU16, ushort, u16)
J2K_IDWT_STACKED_GRAY_STORE_KERNELS(J2kStoreGrayI16, short, i16)

// The last 5/3 or 9/7 level of three colour components fused with
// `j2k_pack_mct_rgb8`: each component's tile is synthesized in turn into the
// shared tile, the first two are kept in registers, and every pixel is packed
// from its three samples, so the float planes are never written or read back.
// Code-block cells a high-pass sub-band has no data for read as zero, so they
// are never zeroed. Thread `local` owns rows `ty0 + local.y + 8k` and columns
// `tx0 + 2 local.x + j`.
template<uint ROWS>
inline void idwt_keep_tile(
    thread float (&kept)[ROWS][2],
    threadgroup const float *tile,
    uint stride,
    J2kIdwtTile t,
    uint2 local
) {
    for (uint k = 0u; k < ROWS; ++k) {
        const uint y = t.ty0 + local.y + k * J2K_IDWT53_2D_ROWS;
        for (uint j = 0u; j < 2u; ++j) {
            const uint x = t.tx0 + 2u * local.x + j;
            kept[k][j] = (y < t.ty1 && x < t.tx1) ? tile[(y - t.ly0) * stride + x - t.lx0] : 0.0f;
        }
    }
}

template<uint ROWS>
inline void idwt_pack_tile_mct_rgb8(
    thread const float (&first)[ROWS][2],
    thread const float (&second)[ROWS][2],
    threadgroup const float *tile,
    uint stride,
    J2kIdwtTile t,
    uint2 local,
    constant J2kMctRgb8PackParams &pack,
    device uchar *out
) {
    for (uint k = 0u; k < ROWS; ++k) {
        const uint y = t.ty0 + local.y + k * J2K_IDWT53_2D_ROWS;
        for (uint j = 0u; j < 2u; ++j) {
            const uint x = t.tx0 + 2u * local.x + j;
            if (y < t.ty1 && x < t.tx1) {
                j2k_store_mct_rgb8_pixel(
                    first[k][j], second[k][j], tile[(y - t.ly0) * stride + x - t.lx0], pack, out,
                    y * pack.out_stride + x * 3u
                );
            }
        }
    }
}

inline bool idwt53_no_detail(
    constant J2kIdwtSingleDecompositionParams &, uint2, J2kDenseBands
) {
    return false;
}

// WHY: Only group-uniform inputs can decide whether to skip the tile barriers.
inline bool idwt53_no_detail(
    constant J2kIdwtSingleDecompositionParams &p, uint2 origin, J2kSparseBands maps
) {
    if ((p.x0 | p.y0 | p.output_x | p.output_y | p.ll_x | p.ll_y |
         p.hl_x | p.hl_y | p.lh_x | p.lh_y | p.hh_x | p.hh_y) != 0u ||
        p.ll_width != ceil_div2_u32(p.width) || p.ll_height != ceil_div2_u32(p.height)) {
        return false;
    }
    // WHY: Include both lifting halos before clipping to each band. The
    // corners cover the whole rectangle only for at most two cells per axis.
    const uint2 tile = uint2(J2K_IDWT53_2D_TILE_W, J2K_IDWT53_2D_TILE_H);
    const uint2 first = (max(origin, J2K_IDWT53_HALO) - J2K_IDWT53_HALO) / 2u;
    const uint2 last = origin / 2u + (tile + J2K_IDWT53_HALO - 1u) / 2u;
    const uint2 sizes[3] = {
        uint2(p.hl_width, p.hl_height), uint2(p.lh_width, p.lh_height),
        uint2(p.hh_width, p.hh_height)
    };
    for (uint i = 0u; i < 3u; ++i) {
        const J2kBandCells b = maps.bands[i];
        if (b.offset == 0u || any(sizes[i] == 0u)) {
            return false;
        }
        const uint2 lo = min(first, sizes[i] - 1u) >> b.shift;
        const uint2 hi = min(last, sizes[i] - 1u) >> b.shift;
        if (any(hi - lo > 1u)) {
            return false;
        }
        const uint a = b.offset + lo.y * b.row_cells;
        const uint c = b.offset + hi.y * b.row_cells;
        if ((maps.cells[a + lo.x] | maps.cells[a + hi.x] |
             maps.cells[c + lo.x] | maps.cells[c + hi.x]) != 0u) {
            return false;
        }
    }
    return true;
}

// WHY: Zero detail makes the low-pass correction zero. Odd samples still
// interpolate, with horizontal rounding before vertical rounding.
inline float4 idwt53_ll_quad(device const float *ll, uint2 size, uint x, uint y) {
    const uint bx = x >> 1u;
    const uint by = y >> 1u;
    const uint right = min(bx + 1u, size.x - 1u);
    const uint below = min(by + 1u, size.y - 1u);
    const float a = ll[by * size.x + bx];
    const float b = ll[by * size.x + right];
    const float c = ll[below * size.x + bx];
    const float d = ll[below * size.x + right];
    const float top = reversible53_update(0.0f, a, b);
    const float bottom = reversible53_update(0.0f, c, d);
    return float4(
        a,
        top,
        reversible53_update(0.0f, a, c),
        reversible53_update(0.0f, top, bottom)
    );
}

inline void idwt53_pack_ll_rgb8(
    device const float *ll0, device const float *ll1, device const float *ll2,
    uint2 origin, uint2 local, constant J2kMctRgb8PackParams &pack, device uchar *out
) {
    const uint2 size = uint2(pack.width, pack.height);
    const uint2 ll_size = (size + 1u) >> 1u;
    const uint2 end = min(origin + uint2(J2K_IDWT53_2D_TILE_W, J2K_IDWT53_2D_TILE_H), size);
    const uint x = origin.x + 2u * local.x;
    if (x >= end.x) {
        return;
    }
    for (uint y = origin.y + 2u * local.y; y < end.y; y += 2u * J2K_IDWT53_2D_ROWS) {
        const float4 first = idwt53_ll_quad(ll0, ll_size, x, y);
        const float4 second = idwt53_ll_quad(ll1, ll_size, x, y);
        const float4 third = idwt53_ll_quad(ll2, ll_size, x, y);
        for (uint j = 0u; j < 2u && y + j < end.y; ++j) {
            for (uint i = 0u; i < 2u && x + i < end.x; ++i) {
                const uint k = 2u * j + i;
                j2k_store_mct_rgb8_pixel(first[k], second[k], third[k], pack, out,
                    (y + j) * pack.out_stride + (x + i) * 3u);
            }
        }
    }
}

#define J2K_IDWT_MCT_RGB8_BANDS                                                                \
    device const float *ll0 [[buffer(0)]], device const float *hl0 [[buffer(1)]],               \
    device const float *lh0 [[buffer(2)]], device const float *hh0 [[buffer(3)]],               \
    device const float *ll1 [[buffer(4)]], device const float *hl1 [[buffer(5)]],               \
    device const float *lh1 [[buffer(6)]], device const float *hh1 [[buffer(7)]],               \
    device const float *ll2 [[buffer(8)]], device const float *hl2 [[buffer(9)]],               \
    device const float *lh2 [[buffer(10)]], device const float *hh2 [[buffer(11)]],             \
    device uchar *out [[buffer(12)]],                                                          \
    constant J2kMctRgb8PackParams &pack [[buffer(13)]],                                        \
    constant J2kIdwtSingleDecompositionParams &params0 [[buffer(14)]],                         \
    constant J2kIdwtSingleDecompositionParams &params1 [[buffer(15)]],                         \
    constant J2kIdwtSingleDecompositionParams &params2 [[buffer(16)]],                         \
    device const uchar *cells [[buffer(23)]],                                                  \
    constant J2kBandCells *band_cells [[buffer(24)]]

#define J2K_IDWT_DENSE_BANDS(first) J2kDenseBands()
#define J2K_IDWT_SPARSE_BANDS(first) J2kSparseBands{cells, band_cells + (first)}
#define J2K_IDWT_MCT_RGB8_KERNELS(SUFFIX, BANDS)                                             \
kernel void j2k_idwt_reversible53_fused_2d_mct_rgb8##SUFFIX(                                \
    J2K_IDWT_MCT_RGB8_BANDS,                                                                 \
    uint2 group [[threadgroup_position_in_grid]],                                            \
    uint2 local [[thread_position_in_threadgroup]]                                           \
) {                                                                                          \
    threadgroup float tile[(J2K_IDWT53_2D_TILE_H + 2u * J2K_IDWT53_HALO) * J2K_IDWT53_2D_STRIDE]; \
    const uint2 origin = group * uint2(J2K_IDWT53_2D_TILE_W, J2K_IDWT53_2D_TILE_H);           \
    if (idwt53_no_detail(params0, origin, BANDS(0u)) &&                                       \
        idwt53_no_detail(params1, origin, BANDS(3u)) &&                                       \
        idwt53_no_detail(params2, origin, BANDS(6u))) {                                       \
        idwt53_pack_ll_rgb8(ll0, ll1, ll2, origin, local, pack, out);                         \
        return;                                                                               \
    }                                                                                         \
    float first[8][2];                                                                       \
    float second[8][2];                                                                      \
    const J2kIdwtTile t =                                                                    \
        idwt53_fused_2d_tile(ll0, hl0, lh0, hh0, params0, group, local, tile, BANDS(0u));    \
    if (!t.valid) {                                                                          \
        return;                                                                              \
    }                                                                                        \
    idwt_keep_tile<8>(first, tile, J2K_IDWT53_2D_STRIDE, t, local);                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
    idwt53_fused_2d_tile(ll1, hl1, lh1, hh1, params1, group, local, tile, BANDS(3u));        \
    idwt_keep_tile<8>(second, tile, J2K_IDWT53_2D_STRIDE, t, local);                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
    idwt53_fused_2d_tile(ll2, hl2, lh2, hh2, params2, group, local, tile, BANDS(6u));        \
    idwt_pack_tile_mct_rgb8<8>(first, second, tile, J2K_IDWT53_2D_STRIDE, t, local, pack, out); \
}                                                                                            \
kernel void j2k_idwt_irreversible97_fused_2d_mct_rgb8##SUFFIX(                              \
    J2K_IDWT_MCT_RGB8_BANDS,                                                                 \
    constant J2kIdwt97LiftSteps &horizontal0 [[buffer(17)]],                                 \
    constant J2kIdwt97LiftSteps &vertical0 [[buffer(18)]],                                   \
    constant J2kIdwt97LiftSteps &horizontal1 [[buffer(19)]],                                 \
    constant J2kIdwt97LiftSteps &vertical1 [[buffer(20)]],                                   \
    constant J2kIdwt97LiftSteps &horizontal2 [[buffer(21)]],                                 \
    constant J2kIdwt97LiftSteps &vertical2 [[buffer(22)]],                                   \
    uint2 group [[threadgroup_position_in_grid]],                                            \
    uint2 local [[thread_position_in_threadgroup]]                                           \
) {                                                                                          \
    threadgroup float tile[(J2K_IDWT97_2D_TILE_H + 2u * J2K_IDWT97_HALO) * J2K_IDWT97_2D_STRIDE]; \
    float first[7][2];                                                                       \
    float second[7][2];                                                                      \
    const J2kIdwtTile t = idwt97_fused_2d_tile(                                              \
        ll0, hl0, lh0, hh0, params0, horizontal0, vertical0, group, local, tile, BANDS(0u)   \
    );                                                                                       \
    if (!t.valid) {                                                                          \
        return;                                                                              \
    }                                                                                        \
    idwt_keep_tile<7>(first, tile, J2K_IDWT97_2D_STRIDE, t, local);                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
    idwt97_fused_2d_tile(                                                                    \
        ll1, hl1, lh1, hh1, params1, horizontal1, vertical1, group, local, tile, BANDS(3u)   \
    );                                                                                       \
    idwt_keep_tile<7>(second, tile, J2K_IDWT97_2D_STRIDE, t, local);                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
    idwt97_fused_2d_tile(                                                                    \
        ll2, hl2, lh2, hh2, params2, horizontal2, vertical2, group, local, tile, BANDS(6u)   \
    );                                                                                       \
    idwt_pack_tile_mct_rgb8<7>(first, second, tile, J2K_IDWT97_2D_STRIDE, t, local, pack, out); \
}

J2K_IDWT_MCT_RGB8_KERNELS(, J2K_IDWT_DENSE_BANDS)
J2K_IDWT_MCT_RGB8_KERNELS(_sparse, J2K_IDWT_SPARSE_BANDS)

template<typename Bands>
inline void idwt53_stacked_mct_rgb8(
    device const float *ll, device const float *hl, device const float *lh, device const float *hh,
    device uchar *out, constant J2kRepeatedIdwtSingleDecompositionParams &params,
    constant J2kMctRgb8PackParams &pack, uint3 group, uint3 local, threadgroup float *tile,
    Bands bands
) {
    // WHY: The stack contains every Y plane, then every Cb, then every Cr.
    const uint count = params.batch_count / 3u;
    if (idwt53_full_even_grid(params)) {
        auto edges = reinterpret_cast<threadgroup J2k53Boundary *>(tile);
        const uint2 size = uint2(params.width, params.height) / 2u;
        const int2 pos = idwt53_strip_origin(group.xy, local.xy);
        J2k53Strip strips[3];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 3u; ++c) {
            const ulong i = group.z + c * count;
            strips[c] = idwt53_horizontal_strip(
                ll + i * params.ll_instance_stride, hl + i * params.hl_instance_stride,
                lh + i * params.lh_instance_stride, hh + i * params.hh_instance_stride,
                size, pos, local.xy, edges + c * J2K_IDWT53_EDGES, bands);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 3u; ++c) {
            idwt53_vertical_strip(strips[c], size.y, pos.y, local.xy, edges + c * J2K_IDWT53_EDGES);
        }
        out += ulong(group.z) * pack.height * pack.out_stride;
        for (uint j = 0u; j < 4u; ++j) {
            if (idwt53_strip_owns(local.xy, j, pos, size)) {
                const uint x = 2u * uint(pos.x);
                const uint y = 2u * uint(pos.y + int(j));
                const float4 cb = strips[1].rows[j];
                const float4 cr = strips[2].rows[j];
                const float4 green = strips[0].rows[j] - floor((cr + cb) * 0.25f);
                const uchar4 r = uchar4(clamp(rint(cr + green) + 128.0f, 0.0f, 255.0f));
                const uchar4 g = uchar4(clamp(rint(green) + 128.0f, 0.0f, 255.0f));
                const uchar4 b = uchar4(clamp(rint(cb + green) + 128.0f, 0.0f, 255.0f));
                for (uint k = 0u; k < 4u; ++k) {
                    const uint offset = (y + (k >> 1u)) * pack.out_stride + (x + (k & 1u)) * 3u;
                    out[offset] = r[k];
                    out[offset + 1u] = g[k];
                    out[offset + 2u] = b[k];
                }
            }
        }
        return;
    }
    float kept[2][8][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 3u; ++c) {
        const ulong i = group.z + c * count;
        const J2kIdwtTile t = idwt53_fused_2d_tile(
            ll + i * params.ll_instance_stride, hl + i * params.hl_instance_stride,
            lh + i * params.lh_instance_stride, hh + i * params.hh_instance_stride,
            params, group.xy, local.xy, tile, bands);
        if (c < 2u) {
            idwt_keep_tile<8>(kept[c], tile, J2K_IDWT53_2D_STRIDE, t, local.xy);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            idwt_pack_tile_mct_rgb8<8>(kept[0], kept[1], tile, J2K_IDWT53_2D_STRIDE, t, local.xy,
                pack, out + ulong(group.z) * pack.height * pack.out_stride);
        }
    }
}

#define J2K_IDWT53_STACKED_RGB8_KERNEL(SUFFIX, BANDS)                                         \
kernel void j2k_idwt53_stacked_mct_rgb8##SUFFIX(                                              \
    device const float *ll [[buffer(0)]],                                                     \
    device const float *hl [[buffer(1)]],                                                     \
    device const float *lh [[buffer(2)]],                                                     \
    device const float *hh [[buffer(3)]],                                                     \
    device uchar *out [[buffer(4)]],                                                          \
    constant J2kRepeatedIdwtSingleDecompositionParams &params [[buffer(5)]],                  \
    constant J2kMctRgb8PackParams &pack [[buffer(6)]],                                        \
    uint3 group [[threadgroup_position_in_grid]],                                             \
    uint3 local [[thread_position_in_threadgroup]]                                            \
) {                                                                                           \
    threadgroup float tile[(J2K_IDWT53_2D_TILE_H + 2u * J2K_IDWT53_HALO) * J2K_IDWT53_2D_STRIDE];\
    idwt53_stacked_mct_rgb8(ll, hl, lh, hh, out, params, pack, group, local, tile, BANDS);  \
}

J2K_IDWT53_STACKED_RGB8_KERNEL(, J2kDenseBands())
J2K_IDWT53_STACKED_RGB8_KERNEL(_i16, J2kI16Bands{params.packed_coefficients != 0u})
