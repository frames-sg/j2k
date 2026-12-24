// SPDX-License-Identifier: MIT OR Apache-2.0

#include <metal_stdlib>
using namespace metal;

// Each thread zeroes four words with one 16-byte store; the buffer is bound
// at offset 0, so every full group of four is aligned. The thread covering
// the tail stores word by word.
kernel void j2k_zero_u32_buffer(
    device uint *buffer [[buffer(0)]],
    constant uint &word_count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint first = gid * 4u;
    if (first >= word_count) {
        return;
    }
    if (word_count - first >= 4u) {
        reinterpret_cast<device uint4 *>(buffer)[gid] = uint4(0u);
        return;
    }
    for (uint word = first; word < word_count; ++word) {
        buffer[word] = 0u;
    }
}

struct J2kZeroRect {
    uint offset;
    uint width;
    uint height;
    uint stride;
};

// Zeroes one rectangle per threadgroup, rows across the threadgroup's rows
// and words across its lanes.
kernel void j2k_zero_u32_rects(
    device uint *buffer [[buffer(0)]],
    device const J2kZeroRect *rects [[buffer(1)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 local [[thread_position_in_threadgroup]],
    uint3 threads [[threads_per_threadgroup]]
) {
    const J2kZeroRect rect = rects[group.x];
    for (uint row = local.y; row < rect.height; row += threads.y) {
        device uint *line = buffer + rect.offset + row * rect.stride;
        for (uint x = local.x; x < rect.width; x += threads.x) {
            line[x] = 0u;
        }
    }
}

// Marks `failed[0]` when any of `count` Tier-1 statuses is not OK. A status
// record is `stride_words` words and starts with its code, where zero is OK.
// With `indexed` set, status `indices[gid]` is read instead of status `gid`.
// Every thread that writes stores the same value, so the order is irrelevant.
struct J2kFailedStatusScanParams {
    uint count;
    uint stride_words;
    uint indexed;
    uint reserved;
};

kernel void j2k_flag_failed_statuses(
    device const uint *statuses [[buffer(0)]],
    device uint *failed [[buffer(1)]],
    constant J2kFailedStatusScanParams &params [[buffer(2)]],
    device const uint *indices [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.count) {
        return;
    }
    const uint status = params.indexed != 0u ? indices[gid] : gid;
    if (statuses[status * params.stride_words] != 0u) {
        failed[0] = 1u;
    }
}

// The pixel bytes of an image group bound at its first row: `rows` rows of
// `row_bytes` bytes, `row_pitch` bytes apart, in each of `images` images
// `image_stride` bytes apart. Offsets are 64-bit: a caller-owned group may
// span more than 4 GiB.
struct J2kZeroImageRowsParams {
    ulong image_stride;
    ulong row_pitch;
    uint row_bytes;
    uint rows;
    uint images;
    uint reserved;
};

// Zeroes every pixel byte of the group when `failed[0]` is set and writes
// nothing otherwise, so a decode whose Tier-1 failed leaves no samples that
// later stages derived from stale scratch. Row padding is never written.
// One thread per row.
kernel void j2k_zero_image_rows_if_failed(
    device uchar *output [[buffer(0)]],
    device const uint *failed [[buffer(1)]],
    constant J2kZeroImageRowsParams &params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.rows || gid.y >= params.images || failed[0] == 0u) {
        return;
    }
    device uchar *row =
        output + ulong(gid.y) * params.image_stride + ulong(gid.x) * params.row_pitch;
    for (uint byte = 0u; byte < params.row_bytes; ++byte) {
        row[byte] = uchar(0);
    }
}

struct J2kValidateBytesParams {
    uint byte_len;
};

struct J2kValidateBytesStatus {
    uint code;
    uint index;
    uint expected;
    uint actual;
};

kernel void j2k_validate_bytes_equal(
    device const uchar *actual [[buffer(0)]],
    device const uchar *expected [[buffer(1)]],
    device J2kValidateBytesStatus *status [[buffer(2)]],
    constant J2kValidateBytesParams &params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) {
        return;
    }

    status[0].code = 0u;
    status[0].index = 0u;
    status[0].expected = 0u;
    status[0].actual = 0u;

    for (uint i = 0u; i < params.byte_len; ++i) {
        const uchar actual_byte = actual[i];
        const uchar expected_byte = expected[i];
        if (actual_byte != expected_byte) {
            status[0].code = 1u;
            status[0].index = i;
            status[0].expected = uint(expected_byte);
            status[0].actual = uint(actual_byte);
            return;
        }
    }
}

struct J2kCopyInterleavedParams {
    uint src_width;
    uint src_height;
    uint src_stride;
    uint dst_width;
    uint dst_height;
    uint dst_stride;
    uint bytes_per_pixel;
};

kernel void j2k_copy_interleaved_padded(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant J2kCopyInterleavedParams &params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.dst_width || gid.y >= params.dst_height) {
        return;
    }

    const uint dst_idx = gid.y * params.dst_stride + gid.x * params.bytes_per_pixel;
    const bool inside_src = gid.x < params.src_width && gid.y < params.src_height;
    const uint src_idx = gid.y * params.src_stride + gid.x * params.bytes_per_pixel;
    for (uint byte_idx = 0u; byte_idx < params.bytes_per_pixel; ++byte_idx) {
        dst[dst_idx + byte_idx] = inside_src ? src[src_idx + byte_idx] : uchar(0);
    }
}

struct J2kCopyRowsParams {
    uint row_bytes;
    uint rows;
    uint src_offset;
    uint src_stride;
    uint dst_offset;
    uint dst_stride;
};

// Copies `rows` rows of `row_bytes` bytes between buffers of different row
// strides. The offsets are applied here, so they need no binding alignment.
kernel void j2k_copy_rows(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant J2kCopyRowsParams &params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.row_bytes || gid.y >= params.rows) {
        return;
    }
    dst[params.dst_offset + gid.y * params.dst_stride + gid.x] =
        src[params.src_offset + gid.y * params.src_stride + gid.x];
}

// As j2k_copy_rows, from RGB8 rows to RGBA8 rows of `row_bytes` (four per
// pixel) whose alpha is opaque.
kernel void j2k_copy_rows_rgb8_to_rgba8(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant J2kCopyRowsParams &params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.row_bytes || gid.y >= params.rows) {
        return;
    }
    const uint channel = gid.x & 3u;
    const uint pixel = gid.x >> 2u;
    dst[params.dst_offset + gid.y * params.dst_stride + gid.x] = channel == 3u
        ? uchar(255)
        : src[params.src_offset + gid.y * params.src_stride + pixel * 3u + channel];
}
