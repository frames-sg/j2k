// SPDX-License-Identifier: MIT OR Apache-2.0

struct J2kNativeColorBatchStoreParams {
    uint width;
    uint height;
    uint plane_stride;
    uint output_row_stride;
    uint output_item_stride;
    uint batch_count;
    uint layout;
    uint mct;
    uint transform;
    uint is_signed;
    uint bit_depths[4];
};

template<typename Sample>
inline void j2k_store_native_channel(device Sample *output, uint index, float value, uint depth) {
    output[index] = Sample(j2k_unsigned_native_sample(value, depth));
}

inline void j2k_store_native_channel(device short *output, uint index, float value, uint depth) {
    output[index] = j2k_pack_native_i16(value, float((1u << (depth - 1u)) - 1u));
}

template<uint Channels, typename Sample>
inline void j2k_store_native_color_batch(
    device const float *plane0, device const float *plane1, device const float *plane2,
    device const float *alpha, device Sample *output,
    constant J2kNativeColorBatchStoreParams &params, uint3 gid
) {
    if (gid.x >= params.width || gid.y >= params.height || gid.z >= params.batch_count) {
        return;
    }
    const uint plane_idx = gid.z * params.plane_stride + gid.y * params.width + gid.x;
    const float3 rgb = j2k_native_color_samples(
        plane0[plane_idx], plane1[plane_idx], plane2[plane_idx], params.mct,
        params.transform, params.is_signed, params.bit_depths[0], params.bit_depths[1], params.bit_depths[2]
    );
    const uint item_start = gid.z * params.output_item_stride;
    for (uint channel = 0u; channel < 3u; ++channel) {
        const uint index = j2k_native_color_output_index(params.width, params.height,
            params.output_row_stride, item_start, params.layout, gid.xy, Channels, channel);
        j2k_store_native_channel(output, index, rgb[channel], params.bit_depths[channel]);
    }
    if (Channels == 4u) {
        const uint index = j2k_native_color_output_index(params.width, params.height,
            params.output_row_stride, item_start, params.layout, gid.xy, Channels, 3u);
        j2k_store_native_channel(output, index, alpha[plane_idx], params.bit_depths[3]);
    }
}

kernel void j2k_store_native_rgb_batch_u8(
    device const float *plane0 [[buffer(0)]],
    device const float *plane1 [[buffer(1)]],
    device const float *plane2 [[buffer(2)]],
    device uchar *output [[buffer(3)]],
    constant J2kNativeColorBatchStoreParams &params [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    j2k_store_native_color_batch<3u>(plane0, plane1, plane2, nullptr, output, params, gid);
}

kernel void j2k_store_native_rgb_batch_u16(
    device const float *plane0 [[buffer(0)]],
    device const float *plane1 [[buffer(1)]],
    device const float *plane2 [[buffer(2)]],
    device ushort *output [[buffer(3)]],
    constant J2kNativeColorBatchStoreParams &params [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    j2k_store_native_color_batch<3u>(plane0, plane1, plane2, nullptr, output, params, gid);
}

kernel void j2k_store_native_rgb_batch_i16(
    device const float *plane0 [[buffer(0)]],
    device const float *plane1 [[buffer(1)]],
    device const float *plane2 [[buffer(2)]],
    device short *output [[buffer(3)]],
    constant J2kNativeColorBatchStoreParams &params [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    j2k_store_native_color_batch<3u>(plane0, plane1, plane2, nullptr, output, params, gid);
}

kernel void j2k_store_native_rgba_batch_u8(
    device const float *plane0 [[buffer(0)]],
    device const float *plane1 [[buffer(1)]],
    device const float *plane2 [[buffer(2)]],
    device const float *plane3 [[buffer(3)]],
    device uchar *output [[buffer(4)]],
    constant J2kNativeColorBatchStoreParams &params [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    j2k_store_native_color_batch<4u>(plane0, plane1, plane2, plane3, output, params, gid);
}

kernel void j2k_store_native_rgba_batch_u16(
    device const float *plane0 [[buffer(0)]],
    device const float *plane1 [[buffer(1)]],
    device const float *plane2 [[buffer(2)]],
    device const float *plane3 [[buffer(3)]],
    device ushort *output [[buffer(4)]],
    constant J2kNativeColorBatchStoreParams &params [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    j2k_store_native_color_batch<4u>(plane0, plane1, plane2, plane3, output, params, gid);
}

kernel void j2k_store_native_rgba_batch_i16(
    device const float *plane0 [[buffer(0)]],
    device const float *plane1 [[buffer(1)]],
    device const float *plane2 [[buffer(2)]],
    device const float *plane3 [[buffer(3)]],
    device short *output [[buffer(4)]],
    constant J2kNativeColorBatchStoreParams &params [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    j2k_store_native_color_batch<4u>(plane0, plane1, plane2, plane3, output, params, gid);
}
