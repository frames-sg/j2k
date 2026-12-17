// SPDX-License-Identifier: MIT OR Apache-2.0

#include <metal_stdlib>
using namespace metal;

struct JpegPackParams {
    uint width;
    uint height;
    uint out_stride;
    uint alpha;
    uint mode;
    uint out_format;
};

struct JpegBaselineEncodeParams {
    uint input_offset_bytes;
    uint input_width;
    uint input_height;
    uint output_width;
    uint output_height;
    uint pitch_bytes;
    uint mcus_per_row;
    uint mcu_rows;
    uint restart_interval_mcus;
    uint format;
    uint components;
    uint max_h;
    uint max_v;
    uint h0;
    uint v0;
    uint h1;
    uint v1;
    uint h2;
    uint v2;
    uint entropy_offset_bytes;
    uint entropy_capacity;
};

struct JpegBaselineEncodeHuffmanTable {
    ushort codes[256];
    uchar lens[256];
};

struct JpegBaselineEncodeStatus {
    uint code;
    uint entropy_len;
    uint detail;
    uint reserved;
};

struct JpegBaselineBitWriter {
    uint pos;
    uchar current;
    uint used;
    bool overflow;
};

struct JpegBaselineRawBitWriter {
    uint bits;
    bool overflow;
};

struct JpegFast420Params {
    uint width;
    uint height;
    uint chroma_width;
    uint chroma_height;
    uint mcus_per_row;
    uint mcu_rows;
    uint restart_interval_mcus;
    uint restart_offset_count;
    uint restart_start_mcu;
    uint entropy_len;
    uint out_stride;
    uint alpha;
    uint out_format;
    uint origin_x;
    uint origin_y;
    uint chroma_mode;
};

struct JpegFast420ScaledParams {
    uint scaled_width;
    uint scaled_height;
    uint chroma_width;
    uint chroma_height;
    uint mcus_per_row;
    uint mcu_rows;
    uint restart_interval_mcus;
    uint restart_offset_count;
    uint restart_start_mcu;
    uint entropy_len;
    uint scale_shift;
    uint origin_x;
    uint origin_y;
};

struct JpegFast444Params {
    uint width;
    uint height;
    uint mcus_per_row;
    uint mcu_rows;
    uint restart_interval_mcus;
    uint restart_offset_count;
    uint restart_start_mcu;
    uint entropy_len;
    uint origin_x;
    uint origin_y;
};

struct JpegFast444ScaledParams {
    uint scaled_width;
    uint scaled_height;
    uint mcus_per_row;
    uint mcu_rows;
    uint restart_interval_mcus;
    uint restart_offset_count;
    uint restart_start_mcu;
    uint entropy_len;
    uint scale_shift;
    uint origin_x;
    uint origin_y;
};

struct JpegFast420WindowedPackParams {
    uint src_width;
    uint src_height;
    uint chroma_width;
    uint chroma_height;
    uint src_x;
    uint src_y;
    uint width;
    uint height;
    uint out_stride;
    uint alpha;
    uint out_format;
    uint chroma_mode;
};

struct JpegFast420BatchParams {
    uint width;
    uint height;
    uint chroma_width;
    uint chroma_height;
    uint mcus_per_row;
    uint mcu_rows;
    uint segment_count;
    uint tile_count;
    uint out_stride;
    uint alpha;
};

struct JpegFastRegionScaledBatchParams {
    uint scaled_width;
    uint scaled_height;
    uint chroma_width;
    uint chroma_height;
    uint mcus_per_row;
    uint mcu_rows;
    uint segment_count;
    uint tile_count;
    uint scale_shift;
    uint origin_x;
    uint origin_y;
};

struct JpegFast444TextureBatchParams {
    uint width;
    uint height;
    uint mcus_per_row;
    uint mcu_rows;
    uint segment_count;
    uint tile_index;
    uint alpha;
    uint mode;
};

struct JpegFast422TextureBatchParams {
    uint width;
    uint height;
    uint chroma_width;
    uint chroma_height;
    uint mcus_per_row;
    uint mcu_rows;
    uint segment_count;
    uint tile_index;
    uint alpha;
};

struct JpegFast420TextureBatchParams {
    uint width;
    uint height;
    uint chroma_width;
    uint chroma_height;
    uint mcus_per_row;
    uint mcu_rows;
    uint segment_count;
    uint tile_index;
    uint alpha;
};

struct JpegWindowedPackBatchParams {
    uint src_width;
    uint src_height;
    uint chroma_width;
    uint chroma_height;
    uint src_x;
    uint src_y;
    uint width;
    uint height;
    uint tile_count;
    uint out_stride;
    uint alpha;
    uint mode;
    uint out_format;
    uint chroma_mode;
};

struct JpegWindowedTexturePackBatchParams {
    uint src_width;
    uint src_height;
    uint chroma_width;
    uint chroma_height;
    uint src_x;
    uint src_y;
    uint width;
    uint height;
    uint tile_index;
    uint alpha;
    uint chroma_mode;
};

struct JpegTexturePackBatchParams {
    uint width;
    uint height;
    uint chroma_width;
    uint chroma_height;
    uint tile_index;
    uint alpha;
    uint mode;
};

struct JpegRgb8ToRgbaTextureParams {
    uint width;
    uint height;
    uint in_stride;
    uint alpha;
};

struct JpegDecodeStatus {
    uint code;
    uint detail;
    uint position;
    uint reserved;
};

struct JpegEntropyCheckpoint {
    uint mcu_index;
    uint entropy_pos;
    ulong bit_acc;
    uint bit_count;
    int y_prev_dc;
    int cb_prev_dc;
    int cr_prev_dc;
    uint reserved;
    uint reserved_tail;
};

struct PreparedHuffman {
    int min_code[17];
    int max_code[17];
    int val_offset[17];
    uchar values[256];
    // (code length << 8) | symbol for codes of at most 9 bits; 0 otherwise.
    ushort fast[512];
    // (value << 8) | (run << 4) | total length when an AC code and its extra
    // bits fit in the 9-bit lookahead; 0 otherwise.
    short fast_ac[512];
    ushort values_len;
};

struct BitReader {
    uint pos;
    ulong acc;
    uint bits;
};

constant uint MODE_GRAY = 0;
constant uint MODE_YCBCR = 1;
constant uint MODE_RGB = 2;

// How the pack kernels map subsampled chroma planes onto output pixels,
// following libjpeg-turbo's upsampler choice for the decode scale.
// CHROMA_FANCY: triangle-filter upsampling (h2v1/h2v2_fancy_upsample).
// CHROMA_REPLICATE: each chroma sample repeated (smoothing off at 1/8 scale or
//   for chroma at most two samples wide).
// CHROMA_UNSAMPLED: chroma planes already at output resolution (4:2:0 decoded
//   below full size with libjpeg-turbo's larger chroma IDCT).
constant uint CHROMA_FANCY = 0;
constant uint CHROMA_REPLICATE = 1;
constant uint CHROMA_UNSAMPLED = 2;

constant uint OUT_GRAY = 0;
constant uint OUT_RGB = 1;
constant uint OUT_RGBA = 2;

constant uint JPEG_BASELINE_ENCODE_FORMAT_GRAY8 = 0;
constant uint JPEG_BASELINE_ENCODE_STATUS_OK = 0;
constant uint JPEG_BASELINE_ENCODE_STATUS_OVERFLOW = 1;
constant uint JPEG_BASELINE_ENCODE_STATUS_MISSING_HUFFMAN = 2;
constant uint JPEG_BASELINE_ENCODE_STATUS_INVALID_PARAMS = 3;
// Six baseline blocks * 250 worst-case raw entropy bytes, rounded up for
// byte-addressed per-MCU scratch.
constant uint JPEG_BASELINE_ENCODE_SEGMENT_BYTES = 1536;

constant uint FAST420_STATUS_OK = 0;
constant uint FAST420_STATUS_TRUNCATED = 1;
constant uint FAST420_STATUS_HUFFMAN = 2;

inline void init_decode_status(device JpegDecodeStatus *status) {
    status->code = FAST420_STATUS_OK;
    status->detail = 0;
    status->position = 0;
    status->reserved = 0;
}

constant ushort ZIGZAG[64] = {
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

inline uchar clamp_u8(int value) {
    return uchar(clamp(value, 0, 255));
}

inline short clamp_i16(int value) {
    return short(clamp(value, int(short(-32768)), int(short(32767))));
}

inline uint component_h(constant JpegBaselineEncodeParams &params, uint component) {
    if (component == 0u) {
        return params.h0;
    }
    if (component == 1u) {
        return params.h1;
    }
    return params.h2;
}

inline uint component_v(constant JpegBaselineEncodeParams &params, uint component) {
    if (component == 0u) {
        return params.v0;
    }
    if (component == 1u) {
        return params.v1;
    }
    return params.v2;
}

// j2k_codec_math::jpeg::ycbcr::rgb_to_y, rgb_to_cb and rgb_to_cr at 8 bits,
// the forward transform every baseline encoder backend applies, clamped.
inline uchar rgb_to_ycbcr_component(uchar3 rgb, uint component) {
    const int r = int(rgb.x);
    const int g = int(rgb.y);
    const int b = int(rgb.z);
    const int chroma_offset =
        (128 << CODEC_MATH_JPEG_YCBCR_FRACTION_BITS) + CODEC_MATH_JPEG_YCBCR_ROUND;
    if (component == 0u) {
        return clamp_u8((CODEC_MATH_JPEG_YCBCR_FIX_0_29900 * r
            + CODEC_MATH_JPEG_YCBCR_FIX_0_58700 * g
            + CODEC_MATH_JPEG_YCBCR_FIX_0_11400 * b
            + CODEC_MATH_JPEG_YCBCR_ROUND) >> CODEC_MATH_JPEG_YCBCR_FRACTION_BITS);
    }
    if (component == 1u) {
        return clamp_u8((-CODEC_MATH_JPEG_YCBCR_FIX_0_16874 * r
            - CODEC_MATH_JPEG_YCBCR_FIX_0_33126 * g
            + CODEC_MATH_JPEG_YCBCR_FIX_0_50000 * b
            + chroma_offset) >> CODEC_MATH_JPEG_YCBCR_FRACTION_BITS);
    }
    return clamp_u8((CODEC_MATH_JPEG_YCBCR_FIX_0_50000 * r
        - CODEC_MATH_JPEG_YCBCR_FIX_0_41869 * g
        - CODEC_MATH_JPEG_YCBCR_FIX_0_08131 * b
        + chroma_offset) >> CODEC_MATH_JPEG_YCBCR_FRACTION_BITS);
}

// The CPU encoder codes every sample beyond its image as the nearest image
// sample, so a frame that extends beyond the input repeats the input's last
// column and row. The host validates a non-empty input.
inline uint jpeg_encode_input_offset(
    constant JpegBaselineEncodeParams &params,
    uint x,
    uint y,
    uint bytes_per_pixel
) {
    return min(y, params.input_height - 1u) * params.pitch_bytes
        + min(x, params.input_width - 1u) * bytes_per_pixel;
}

inline uchar3 jpeg_encode_read_rgb(
    device const uchar *input,
    constant JpegBaselineEncodeParams &params,
    uint x,
    uint y
) {
    const uint offset = jpeg_encode_input_offset(params, x, y, 3u);
    return uchar3(input[offset], input[offset + 1u], input[offset + 2u]);
}

inline uchar jpeg_encode_sample_component(
    device const uchar *input,
    constant JpegBaselineEncodeParams &params,
    uint component,
    uint x,
    uint y
) {
    if (params.format == JPEG_BASELINE_ENCODE_FORMAT_GRAY8) {
        return input[jpeg_encode_input_offset(params, x, y, 1u)];
    }
    return rgb_to_ycbcr_component(jpeg_encode_read_rgb(input, params, x, y), component);
}

inline void jpeg_encode_sample_block(
    device const uchar *input,
    constant JpegBaselineEncodeParams &params,
    uint component,
    uint mcu_x,
    uint mcu_y,
    uint block_x,
    uint block_y,
    thread uchar block[64]
) {
    const uint comp_h = component_h(params, component);
    const uint comp_v = component_v(params, component);
    const uint x_scale = params.max_h / comp_h;
    const uint y_scale = params.max_v / comp_v;
    const uint mcu_origin_x = mcu_x * params.max_h * 8u;
    const uint mcu_origin_y = mcu_y * params.max_v * 8u;

    for (uint y = 0u; y < 8u; y++) {
        for (uint x = 0u; x < 8u; x++) {
            uchar value;
            if (component == 0u || params.components == 1u) {
                const uint sx = min(mcu_origin_x + block_x * 8u + x, params.output_width - 1u);
                const uint sy = min(mcu_origin_y + block_y * 8u + y, params.output_height - 1u);
                value = jpeg_encode_sample_component(input, params, component, sx, sy);
            } else {
                uint sum = 0u;
                for (uint dy = 0u; dy < y_scale; dy++) {
                    for (uint dx = 0u; dx < x_scale; dx++) {
                        const uint sx = min(
                            mcu_origin_x + (block_x * 8u + x) * x_scale + dx,
                            params.output_width - 1u
                        );
                        const uint sy = min(
                            mcu_origin_y + (block_y * 8u + y) * y_scale + dy,
                            params.output_height - 1u
                        );
                        sum += uint(jpeg_encode_sample_component(input, params, component, sx, sy));
                    }
                }
                value = uchar(sum / (x_scale * y_scale));
            }
            block[y * 8u + x] = value;
        }
    }
}

// The 16 coefficients whose (u, v) parities are (u_odd, v_odd), exactly as
// j2k_codec_math::jpeg::fdct defines them for every baseline encoder backend.
// Integer arithmetic keeps the result independent of the GPU and of the
// compiler's floating-point math mode. Each coefficient is F(u, v) * 2^32 as
// the fold against the generated basis, whose entries are split into a signed
// high half and an unsigned low half so both 16-term sums stay inside int.
inline void jpeg_encode_fdct_quadrant(
    thread const int folded[16],
    uint u_odd,
    uint v_odd,
    constant uchar *quant,
    thread int coeffs[64]
) {
    for (uint v = v_odd; v < 8u; v += 2u) {
        for (uint u = u_odd; u < 8u; u += 2u) {
            const uint natural = v * 8u + u;
            constant short *basis_high = CODEC_MATH_JPEG_FDCT_BASIS_HIGH + natural * 16u;
            constant ushort *basis_low = CODEC_MATH_JPEG_FDCT_BASIS_LOW + natural * 16u;
            int high = 0;
            int low = 0;
            for (uint index = 0u; index < 16u; index++) {
                high += folded[index] * int(basis_high[index]);
                low += folded[index] * int(basis_low[index]);
            }
            const long scaled = long(high) * 65536 + long(low);
            const ulong magnitude = ulong(scaled < 0 ? -scaled : scaled);
            // Round half away from zero:
            // floor((|S| + q * 2^31) / (q * 2^32)) = floor(floor(... / 2^32) / q).
            // A zero quantizer divides by one, as in codec-math.
            const uint divisor = max(uint(quant[natural]), 1u);
            const ulong half_step = ulong(divisor) << (CODEC_MATH_JPEG_FDCT_FRACTION_BITS - 1u);
            const uint quotient =
                uint((magnitude + half_step) >> CODEC_MATH_JPEG_FDCT_FRACTION_BITS) / divisor;
            coeffs[natural] = scaled < 0 ? -int(quotient) : int(quotient);
        }
    }
}

// Forward DCT and quantization, in natural order. Because
// K_u(7 - x) = (-1)^u K_u(x), the 8x8 block folds exactly into four 4x4
// integer quadrants, one per (u, v) parity, before the fixed-point basis.
inline void jpeg_encode_fdct_quantize(
    thread const uchar block[64],
    constant uchar *quant,
    thread int coeffs[64]
) {
    thread int even_even[16];
    thread int odd_even[16];
    thread int even_odd[16];
    thread int odd_odd[16];
    for (uint y = 0u; y < 4u; y++) {
        for (uint x = 0u; x < 4u; x++) {
            const int near_near = int(block[y * 8u + x]) - 128;
            const int near_far = int(block[y * 8u + 7u - x]) - 128;
            const int far_near = int(block[(7u - y) * 8u + x]) - 128;
            const int far_far = int(block[(7u - y) * 8u + 7u - x]) - 128;
            const uint index = y * 4u + x;
            even_even[index] = (near_near + near_far) + (far_near + far_far);
            odd_even[index] = (near_near - near_far) + (far_near - far_far);
            even_odd[index] = (near_near + near_far) - (far_near + far_far);
            odd_odd[index] = (near_near - near_far) - (far_near - far_far);
        }
    }
    jpeg_encode_fdct_quadrant(even_even, 0u, 0u, quant, coeffs);
    jpeg_encode_fdct_quadrant(odd_even, 1u, 0u, quant, coeffs);
    jpeg_encode_fdct_quadrant(even_odd, 0u, 1u, quant, coeffs);
    jpeg_encode_fdct_quadrant(odd_odd, 1u, 1u, quant, coeffs);
}

inline void jpeg_encode_push_raw_byte(
    device uchar *entropy,
    uint capacity,
    thread JpegBaselineBitWriter &writer,
    uchar byte
) {
    if (writer.pos >= capacity) {
        writer.overflow = true;
        return;
    }
    entropy[writer.pos] = byte;
    writer.pos += 1u;
}

inline void jpeg_encode_push_data_byte(
    device uchar *entropy,
    uint capacity,
    thread JpegBaselineBitWriter &writer,
    uchar byte
) {
    jpeg_encode_push_raw_byte(entropy, capacity, writer, byte);
    if (!writer.overflow && byte == 0xff) {
        jpeg_encode_push_raw_byte(entropy, capacity, writer, 0x00);
    }
}

// Append at most one source byte whose valid bits occupy the low `len` bits.
// Unlike jpeg_encode_write_bits, this emits a completed byte at once instead
// of replaying every bit; it is used by the segment compaction pass.
inline void jpeg_encode_append_raw_bits(
    device uchar *entropy,
    uint capacity,
    thread JpegBaselineBitWriter &writer,
    ushort bits,
    uint len
) {
    if (len == 0u || writer.overflow) {
        return;
    }
    if (writer.used == 0u && len == 8u) {
        jpeg_encode_push_data_byte(entropy, capacity, writer, uchar(bits));
        return;
    }
    const uint available = 8u - writer.used;
    if (len < available) {
        writer.current = uchar((ushort(writer.current) << len) | bits);
        writer.used += len;
        return;
    }

    const uint remaining = len - available;
    writer.current = uchar(
        (ushort(writer.current) << available)
        | (bits >> remaining)
    );
    jpeg_encode_push_data_byte(entropy, capacity, writer, writer.current);
    writer.current = 0;
    writer.used = 0u;
    if (writer.overflow || remaining == 0u) {
        return;
    }
    writer.current = uchar(bits & ushort((1u << remaining) - 1u));
    writer.used = remaining;
}

inline void jpeg_encode_align_with_ones(
    device uchar *entropy,
    uint capacity,
    thread JpegBaselineBitWriter &writer
) {
    if (writer.used == 0u) {
        return;
    }
    const uint remaining = 8u - writer.used;
    writer.current = uchar((writer.current << remaining) | uchar((1u << remaining) - 1u));
    jpeg_encode_push_data_byte(entropy, capacity, writer, writer.current);
    writer.current = 0;
    writer.used = 0u;
}

inline void jpeg_encode_push_restart_marker(
    device uchar *entropy,
    uint capacity,
    thread JpegBaselineBitWriter &writer,
    uint rst
) {
    jpeg_encode_align_with_ones(entropy, capacity, writer);
    if (writer.overflow) {
        return;
    }
    jpeg_encode_push_raw_byte(entropy, capacity, writer, 0xff);
    jpeg_encode_push_raw_byte(entropy, capacity, writer, uchar(0xd0u + (rst & 0x07u)));
}

inline uint jpeg_encode_magnitude_category(int value) {
    if (value == 0) {
        return 0u;
    }
    uint abs_value = value < 0 ? uint(-value) : uint(value);
    uint size = 0u;
    while (abs_value > 0u) {
        size += 1u;
        abs_value >>= 1u;
    }
    return size;
}

inline ushort jpeg_encode_magnitude_bits(int value, uint size) {
    if (size == 0u) {
        return 0;
    }
    if (value >= 0) {
        return ushort(value);
    }
    return ushort(value + int((1u << size) - 1u));
}

inline void jpeg_encode_write_raw_bits(
    device uchar *entropy,
    uint capacity,
    thread JpegBaselineRawBitWriter &writer,
    ushort code,
    uint len
) {
    uint remaining = len;
    while (remaining > 0u) {
        const uint byte_position = writer.bits >> 3u;
        if (byte_position >= capacity) {
            writer.overflow = true;
            return;
        }
        const uint bit_position = writer.bits & 7u;
        if (bit_position == 0u) {
            entropy[byte_position] = 0;
        }
        const uint take = min(8u - bit_position, remaining);
        const uint source_shift = remaining - take;
        const ushort mask = ushort((1u << take) - 1u);
        const uchar chunk = uchar((code >> source_shift) & mask);
        entropy[byte_position] |= uchar(chunk << (8u - bit_position - take));
        writer.bits += take;
        remaining -= take;
    }
}

inline bool jpeg_encode_write_raw_symbol(
    device uchar *entropy,
    uint capacity,
    thread JpegBaselineRawBitWriter &writer,
    constant JpegBaselineEncodeHuffmanTable &table,
    uint symbol,
    device JpegBaselineEncodeStatus *status
) {
    const uint len = uint(table.lens[symbol]);
    if (len == 0u) {
        status->code = JPEG_BASELINE_ENCODE_STATUS_MISSING_HUFFMAN;
        status->detail = symbol;
        return false;
    }
    jpeg_encode_write_raw_bits(entropy, capacity, writer, table.codes[symbol], len);
    if (writer.overflow) {
        status->code = JPEG_BASELINE_ENCODE_STATUS_OVERFLOW;
        return false;
    }
    return true;
}

inline bool jpeg_encode_raw_block(
    device const int *coeffs,
    thread int &prev_dc,
    constant JpegBaselineEncodeHuffmanTable &dc_table,
    constant JpegBaselineEncodeHuffmanTable &ac_table,
    device uchar *entropy,
    uint capacity,
    thread JpegBaselineRawBitWriter &writer,
    device JpegBaselineEncodeStatus *status
) {
    const int diff = coeffs[0] - prev_dc;
    prev_dc = coeffs[0];
    const uint dc_size = jpeg_encode_magnitude_category(diff);
    if (!jpeg_encode_write_raw_symbol(entropy, capacity, writer, dc_table, dc_size, status)) {
        return false;
    }
    if (dc_size > 0u) {
        jpeg_encode_write_raw_bits(
            entropy,
            capacity,
            writer,
            jpeg_encode_magnitude_bits(diff, dc_size),
            dc_size
        );
        if (writer.overflow) {
            status->code = JPEG_BASELINE_ENCODE_STATUS_OVERFLOW;
            return false;
        }
    }

    uint zero_run = 0u;
    for (uint k = 1u; k < 64u; ++k) {
        const int coeff = coeffs[ZIGZAG[k]];
        if (coeff == 0) {
            zero_run += 1u;
            continue;
        }
        while (zero_run >= 16u) {
            if (!jpeg_encode_write_raw_symbol(entropy, capacity, writer, ac_table, 0xf0u, status)) {
                return false;
            }
            zero_run -= 16u;
        }
        const uint size = jpeg_encode_magnitude_category(coeff);
        const uint symbol = (zero_run << 4u) | size;
        if (!jpeg_encode_write_raw_symbol(entropy, capacity, writer, ac_table, symbol, status)) {
            return false;
        }
        jpeg_encode_write_raw_bits(
            entropy,
            capacity,
            writer,
            jpeg_encode_magnitude_bits(coeff, size),
            size
        );
        if (writer.overflow) {
            status->code = JPEG_BASELINE_ENCODE_STATUS_OVERFLOW;
            return false;
        }
        zero_run = 0u;
    }
    if (zero_run > 0u) {
        return jpeg_encode_write_raw_symbol(entropy, capacity, writer, ac_table, 0u, status);
    }
    return true;
}

inline uint jpeg_encode_blocks_per_mcu(
    constant JpegBaselineEncodeParams &params
) {
    uint blocks = params.h0 * params.v0;
    if (params.components > 1u) {
        blocks += params.h1 * params.v1;
    }
    if (params.components > 2u) {
        blocks += params.h2 * params.v2;
    }
    return blocks;
}

// Buffer layout used by bind_fast_decode_entropy_inputs for every JPEG sampling layout.
#define JPEG_ENTROPY_TABLES(Params) \
    constant Params &params [[buffer(4)]], \
    constant ushort *y_quant [[buffer(5)]], \
    constant ushort *cb_quant [[buffer(6)]], \
    constant ushort *cr_quant [[buffer(7)]], \
    constant PreparedHuffman &y_dc [[buffer(8)]], \
    constant PreparedHuffman &y_ac [[buffer(9)]], \
    constant PreparedHuffman &cb_dc [[buffer(10)]], \
    constant PreparedHuffman &cb_ac [[buffer(11)]], \
    constant PreparedHuffman &cr_dc [[buffer(12)]], \
    constant PreparedHuffman &cr_ac [[buffer(13)]]

#define JPEG_ENTROPY_COMPONENTS(Params) \
    device const uchar *entropy [[buffer(0)]], \
    device uchar *y_plane [[buffer(1)]], \
    device uchar *cb_plane [[buffer(2)]], \
    device uchar *cr_plane [[buffer(3)]], \
    JPEG_ENTROPY_TABLES(Params)

#define JPEG_ENTROPY_PLANES(Params) \
    JPEG_ENTROPY_COMPONENTS(Params), \
    device const uint *restart_offsets [[buffer(14)]], \
    device JpegDecodeStatus *status [[buffer(15)]], \
    device const JpegEntropyCheckpoint *entropy_checkpoints [[buffer(16)]], \
    uint gid [[thread_position_in_grid]]

#define JPEG_BATCH_SEGMENTS \
    device const uint *entropy_offsets [[buffer(14)]], \
    device const uint *entropy_lens [[buffer(15)]], \
    device JpegDecodeStatus *status [[buffer(16)]], \
    device const JpegEntropyCheckpoint *entropy_checkpoints [[buffer(17)]]

#define JPEG_BATCH_ENTROPY_PLANES(Params) \
    JPEG_ENTROPY_COMPONENTS(Params), \
    JPEG_BATCH_SEGMENTS, \
    uint gid [[thread_position_in_grid]]
