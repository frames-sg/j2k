#include <metal_stdlib>
using namespace metal;

struct J2kHtCleanupParams {
    uint width;
    uint height;
    uint coded_len;
    uint cleanup_length;
    uint refinement_length;
    uint missing_msbs;
    uint num_bitplanes;
    uint roi_shift;
    uint number_of_coding_passes;
    uint output_stride;
    uint output_offset;
    float dequantization_step;
    uint stripe_causal;
    uint irreversible_midpoint;
};

struct J2kHtCleanupBatchJob {
    uint coded_offset;
    uint width;
    uint height;
    uint coded_len;
    uint cleanup_length;
    uint refinement_length;
    uint missing_msbs;
    uint num_bitplanes;
    uint roi_shift;
    uint number_of_coding_passes;
    uint output_stride;
    uint output_offset;
    float dequantization_step;
    uint stripe_causal;
    uint irreversible_midpoint;
};

struct J2kHtRepeatedBatchParams {
    uint job_count;
    uint output_plane_len;
    uint batch_count;
};

struct J2kHtStatus {
    uint code;
    uint detail;
    uint reserved0;
    uint reserved1;
};

constant uint J2K_HT_STATUS_OK = 0u;
constant uint J2K_HT_STATUS_FAIL = 1u;
constant uint J2K_HT_STATUS_UNSUPPORTED = 2u;

constant uint J2K_HT_MAX_WIDTH = 256u;
constant uint J2K_HT_MAX_HEIGHT = 256u;
constant uint J2K_HT_MAX_COEFFICIENTS = 4096u;
constant uint J2K_HT_MAX_SSTR = 264u;
constant uint J2K_HT_MAX_VN = 130u;

inline void set_ht_status(device J2kHtStatus *status, uint code, uint detail) {
    status->code = code;
    status->detail = detail;
    status->reserved0 = 0u;
    status->reserved1 = 0u;
}

inline uint sample_mask(uint bit) {
    return 1u << (4u + bit);
}

struct HtCleanupGeometry {
    uint scup;
    uint quads;
    uint quad_rows;
};

// Validation shared by all kernels. Returns the failing status code (and
// sets `detail`) or J2K_HT_STATUS_OK.
inline uint ht_cleanup_validate(
    device const uchar *coded_data,
    J2kHtCleanupParams params,
    thread HtCleanupGeometry &geometry,
    thread uint &detail
) {
    detail = 0u;
    geometry.scup = 0u;
    geometry.quads = 0u;
    geometry.quad_rows = 0u;
    if (params.number_of_coding_passes > 3u) {
        detail = 3u;
        return J2K_HT_STATUS_FAIL;
    }
    // Empty blocks decode nothing and report OK; callers then see zero rows.
    if (params.width == 0u || params.height == 0u) {
        return J2K_HT_STATUS_OK;
    }
    if (params.width > J2K_HT_MAX_WIDTH || params.height > J2K_HT_MAX_HEIGHT ||
        params.width * params.height > J2K_HT_MAX_COEFFICIENTS) {
        detail = 1u;
        return J2K_HT_STATUS_UNSUPPORTED;
    }
    if (params.num_bitplanes == 0u || params.num_bitplanes > 31u ||
        params.roi_shift > 31u - params.num_bitplanes) {
        detail = 2u;
        return J2K_HT_STATUS_FAIL;
    }
    if (params.missing_msbs > 30u) {
        detail = 3u;
        return J2K_HT_STATUS_FAIL;
    }
    const uint lcup = params.cleanup_length;
    if (lcup < 2u || params.coded_len < lcup + params.refinement_length) {
        detail = 4u;
        return J2K_HT_STATUS_FAIL;
    }
    const uint scup = (uint(coded_data[lcup - 1u]) << 4u) + uint(coded_data[lcup - 2u] & uchar(0x0F));
    if (scup < 2u || scup > lcup || scup > 4079u) {
        detail = 5u;
        return J2K_HT_STATUS_FAIL;
    }
    const uint quad_rows = (params.height + 1u) / 2u;
    const uint sstr = (params.width + 9u) & ~7u;
    if (sstr > J2K_HT_MAX_SSTR || sstr * (quad_rows + 1u) > J2K_HT_MAX_SCRATCH) {
        detail = 6u;
        return J2K_HT_STATUS_UNSUPPORTED;
    }
    const uint quads = (params.width + 1u) / 2u;
    if (quads + 2u > J2K_HT_MAX_VN) {
        detail = 12u;
        return J2K_HT_STATUS_UNSUPPORTED;
    }
    geometry.scup = scup;
    geometry.quads = quads;
    geometry.quad_rows = quad_rows;
    return J2K_HT_STATUS_OK;
}

// The HT block decoder (Rec. ITU-T T.814, clause 7). It goes over all quads of a block in up
// to three steps:
//
// 1. `ht_decode_symbols` reads the MEL and VLC bit-streams and stores a word for each quad;
// 2. `ht_decode_refinement` reads the segment of the SigProp and MagRef passes, whose bits
//    depend on nothing but the significance of samples, and adds them to these words;
// 3. `ht_decode_samples` reads the MagSgn bit-stream and turns the words into samples.
//
// The words need no memory of their own: the word of a quad is where one of its samples goes.
//
// Word of a quad, where a set has four bits for its samples in the order of the standard (top
// left, bottom left, top right, bottom right):
//
//     from bit 0     the entry of the VLC table: length of the codeword (3 bits), u_off (1), and
//                    three sets: significance, EMB^1 and EMB^k
//     from bit 16    u_q, with kappa_q included in the first row of quads, where it is always 1
//     from bit 24    a set: the bit of MagRef for samples that are significant after the cleanup
//                    pass, and for others whether SigProp makes them significant
//     from bit 28    a set: the signs of samples that SigProp makes significant
constant uint HT_SIGNIFICANT = 4u;
constant uint HT_EMB_1 = 8u;
constant uint HT_EMB_K = 12u;
constant uint HT_U = 16u;
constant uint HT_REFINED = 24u;
constant uint HT_NEW_SIGN = 28u;

// Table 3 for the next three bits, as four bits each: length and value of the prefix, and
// length of prefix and suffix together.
constant uint HT_PREFIX_LENGTHS = 0x12131213u;
constant uint HT_PREFIX_VALUES = 0x12131215u;
constant uint HT_RESIDUAL_LENGTHS = 0x12141218u;

// ---- Byte-streams

// Bytes of a segment. Reading four bytes at any place takes four reads, and an aligned word only one.
// So the words between are aligned in memory, and the bytes before and after them are read when it is
// opened. Nothing outside of the segment is read.
struct HtBytes {
    device const uint *words;
    uint count;
    // Up to three bytes, the first one lowest, and zeros above them.
    uint low;
    uint low_count;
    uint high;
    uint high_count;
};

// `count` bytes, 0 to 3, the first one lowest, and zeros above them.
inline uint ht_some_bytes(device const uchar *bytes, uint count, device const uchar *idle) {
    bytes = count != 0u ? bytes : idle;
    uint word = 0u;
    for (uint i = 0u; i < 3u; ++i) {
        const uint byte = bytes[i < count ? i : 0u];
        word |= i < count ? byte << (8u * i) : 0u;
    }
    return word;
}

// `idle` is a word that can be read when there is nothing to read.
inline HtBytes ht_open(device const uchar *bytes, uint length, device const uint *idle) {
    HtBytes b;
    b.low_count = min(uint(0ul - ulong(bytes)) & 3u, length);
    b.high_count = (length - b.low_count) & 3u;
    b.count = (length - b.low_count) >> 2u;
    b.words = b.count != 0u ? (device const uint *)(bytes + b.low_count) : idle;
    b.low = ht_some_bytes(bytes, b.low_count, (device const uchar *)idle);
    b.high = ht_some_bytes(bytes + (length - b.high_count), b.high_count, (device const uchar *)idle);
    return b;
}

inline uint ht_swap_bytes(uint word) {
    return as_type<uint>(as_type<uchar4>(word).wzyx);
}

// The first `count` bytes of a word, 0 to 3, in reverse order.
inline uint ht_swap_some(uint word, uint count) {
    return (ht_swap_bytes(word) >> 8u) >> (24u - 8u * count);
}

// Drops the stuffed bits of four bytes in a byte-stream, the first one lowest. They are the top bits
// of the bytes that `stuffed` has a bit for. Returns how many bits are left.
inline uint ht_drop_bits(thread uint &bytes, uint stuffed) {
    // In the first and in the third byte: the rest of each half moves down.
    const uint tops = stuffed & 0x00800080u;
    const uint moved = (tops << 9u) - tops;
    const uint halves = (bytes & ~moved) | ((bytes >> 1u) & moved);
    // What is left above the bits of a half goes away, and the second half closes up.
    const uint low = 16u - popcount(stuffed & 0xFFFFu);
    const uint high = 16u - popcount(stuffed >> 16u);
    bytes = extract_bits(halves, 0u, low) | extract_bits(halves, 16u, high) << low;
    return low + high;
}

// Bytes of 0xFF, as the top bit of each.
inline uint ht_full_bytes(uint bytes) {
    return bytes & ((bytes & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
}

// Forward byte-streams of 7.1.2 and 7.1.5: the top bit after a byte of 0xFF is stuffed.
// `after_full` is 0x80 if that is the case for the first of the four bytes, and otherwise 0.
inline uint ht_unstuff_forward(thread uint &bytes, thread uint &after_full) {
    const uint full = ht_full_bytes(bytes);
    const uint stuffed = (full << 8u) | after_full;
    after_full = full >> 24u;
    return ht_drop_bits(bytes, stuffed);
}

// Backward byte-streams of 7.1.4 and 7.1.6, with the bytes in reading order: the top bit is stuffed if
// the other bits are ones and the byte before is greater than 0x8F.
inline uint ht_unstuff_backward(thread uint &bytes, uint before) {
    const uint previous = (bytes << 8u) | before;
    const uint stuffed = ((bytes & 0x7F7F7F7Fu) + 0x01010101u)
        & ((previous & 0x7F7F7F7Fu) + 0x70707070u) & previous & 0x80808080u;
    return ht_drop_bits(bytes, stuffed);
}

// The MEL byte-stream of 7.1.3, which begins at the top of each byte. Returns its bits in reading order,
// and their number.
//
// The first bit after a byte of 0xFF is stuffed. Here the bit before it is dropped instead, which is
// a 1, and the stuffed bit is made a 1. That is the same, and makes it a case for `ht_drop_bits`.
// `after_full` is 1 if it concerns the first of the four bytes.
inline uint ht_unstuff_mel(thread uint &bytes, thread uint &after_full) {
    const uint full = ht_full_bytes(bytes);
    bytes = reverse_bits(ht_swap_bytes(bytes)) | (full << 1u) | after_full;
    after_full = full >> 31u;
    return ht_drop_bits(bytes, full);
}

// ---- Bit-streams

// The next bits of a bit-stream, the first one lowest, with zeros after them.
struct HtWindow {
    uint low;
    uint high;
    uint count;
};

// Adds bits if there are less than 32 in the window. Returns whether that is so.
inline bool ht_append(thread HtWindow &w, uint bits, uint count) {
    const bool room = w.count < 32u;
    const ulong moved = ulong(bits) << (w.count & 31u);
    w.low |= room ? uint(moved) : 0u;
    w.high = room ? uint(moved >> 32u) : w.high;
    w.count += room ? count : 0u;
    return room;
}

// Takes up to 31 bits away.
inline void ht_skip(thread HtWindow &w, uint count) {
    count &= 31u;
    w.low = uint(((ulong(w.high) << 32u) | w.low) >> count);
    w.high >>= count;
    w.count -= count;
}

inline HtWindow ht_window(uint bits, uint count) {
    HtWindow w;
    w.low = bits;
    w.high = 0u;
    w.count = count;
    return w;
}

// The bits of the first bytes of a segment that is read forward. `after_full` is what the next word
// needs for `ht_unstuff_mel`, or for `ht_unstuff_forward`.
template<bool MEL>
inline HtWindow ht_first_window(HtBytes b, thread uint &after_full) {
    // They go to the top of a word, because it matters what the last of them is.
    const uint free = 32u - 8u * b.low_count;
    uint bits = b.low << (free & 31u);
    after_full = 0u;
    const uint count = MEL ? ht_unstuff_mel(bits, after_full) : ht_unstuff_forward(bits, after_full);
    return ht_window(free < 32u ? bits >> free : 0u, count - free);
}

struct HtSymbols {
    // The part of a cleanup segment that both MEL and VLC read, MEL forward and VLC backward.
    HtBytes bytes;

    HtWindow vlc;
    // Unread words, and the last byte read.
    uint vlc_left;
    uint vlc_before;
    // The next four unread bytes: their bits, how many these are, and the last byte.
    uint vlc_next;
    uint vlc_next_count;
    uint vlc_next_last;
    // The bytes after the whole words, and zeros once they have been read.
    uint vlc_end;

    HtWindow mel;
    // Number of the next word, and the word itself.
    uint mel_at;
    uint mel_next;
    uint mel_after_full;
    // The last bytes, and ones after them.
    uint mel_end;
    // MEL_k as so many ones, and one more.
    uint mel_state;

    // The next symbols of MEL, the first one lowest. After them so many symbols 0, and then a 1 if
    // `one` is 1.
    uint symbols;
    uint symbol_count;
    uint zeros;
    uint one;
};

// ---- MEL

// The next four bytes. After the end there are ones.
inline uint ht_mel_load(thread const HtSymbols &s) {
    const uint word = s.bytes.words[min(s.mel_at, max(s.bytes.count, 1u) - 1u)];
    return s.mel_at < s.bytes.count ? word : s.mel_at == s.bytes.count ? s.mel_end : 0xFFFFFFFFu;
}

// Appends `mel_next` if there is room.
inline void ht_mel_append(thread HtSymbols &s) {
    uint bits = s.mel_next;
    uint after_full = s.mel_after_full;
    const uint count = ht_unstuff_mel(bits, after_full);
    if (ht_append(s.mel, bits, count)) {
        s.mel_after_full = after_full;
        s.mel_at += 1u;
    }
}

// Events of 7.3.3, until there are enough symbols or not enough bits. The last event ends with symbol
// number `end`, which is `one`.
inline void ht_mel_events(thread HtSymbols &s, uint wanted, thread uint &end, thread uint &one) {
    while (end + one < wanted && s.mel.count >= 6u) {
        // Table 2: MEL_E goes up at these states.
        const uint e = popcount(s.mel_state & 0x1A48u);
        // A bit 1 for a whole run, or a bit 0 and the length of the run.
        const uint whole = 1u << e;
        const uint run = min(reverse_bits(s.mel.low) >> (31u - e), whole);
        const bool complete = run == whole;
        s.mel_state = complete ? min(s.mel_state * 2u + 1u, 0x1FFFu) : (s.mel_state >> 1u) | 1u;
        ht_skip(s.mel, complete ? 1u : 1u + e);
        end += one + run;
        one = complete ? 0u : 1u;
        s.symbols ^= one << (end & 31u);
    }
}

// Makes sure that at least `wanted` symbols are there, 32 at most.
inline void ht_mel_fill(thread HtSymbols &s, uint wanted) {
    ht_mel_append(s);
    uint end = s.symbol_count + s.zeros;
    uint one = s.one;
    s.symbols ^= one << (end & 31u);
    ht_mel_events(s, wanted, end, one);
    while (end + one < wanted) {
        // Rare: many bits for few symbols.
        s.mel_next = ht_mel_load(s);
        ht_mel_append(s);
        ht_mel_events(s, wanted, end, one);
    }
    s.mel_next = ht_mel_load(s);
    // Beyond 32 symbols, what has been put in for `one` is taken out again.
    const bool fits = end < 32u;
    s.symbols ^= fits ? 0u : one << (end & 31u);
    s.symbol_count = fits ? end + one : 32u;
    s.zeros = fits ? 0u : end - 32u;
    s.one = fits ? 0u : one;
}

// ---- VLC

// How many words ahead of its use VLC is brought to the cache.
constant uint HT_WORDS_AHEAD = 8u;

// Nothing waits for a read whose result is not used. Without this, one of 32 threads or another
// waits for memory most of the time.
inline void ht_vlc_prefetch(thread const HtSymbols &s) {
    (void)*(device const volatile uint *)(s.bytes.words + (max(s.vlc_left, HT_WORDS_AHEAD) - HT_WORDS_AHEAD));
}

// The next four bytes in reading order.
inline uint ht_vlc_load(thread const HtSymbols &s) {
    const uint word = ht_swap_bytes(s.bytes.words[max(s.vlc_left, 1u) - 1u]);
    return s.vlc_left != 0u ? word : s.vlc_end;
}

// Prepares `vlc_next` from what `ht_vlc_load` had.
inline void ht_vlc_prepare(thread HtSymbols &s, uint bytes) {
    s.vlc_next_last = bytes >> 24u;
    s.vlc_next_count = ht_unstuff_backward(bytes, s.vlc_before);
    s.vlc_next = bytes;
}

// Appends `vlc_next` if there is room.
inline void ht_vlc_append(thread HtSymbols &s) {
    const bool taken = ht_append(s.vlc, s.vlc_next, s.vlc_next_count);
    s.vlc_before = taken ? s.vlc_next_last : s.vlc_before;
    s.vlc_end = taken && s.vlc_left == 0u ? 0u : s.vlc_end;
    s.vlc_left -= taken && s.vlc_left != 0u ? 1u : 0u;
}

// ---- Step 1

// How many quads a word of `HtLine` has.
constant uint HT_LINE_QUADS = 16u;

// What contexts need from the row of quads above: for each quad, whether the sample above its left
// half or the one to the left of that is significant. A word has 16 quads, in its even bits. `edge`
// is about the place after the last quad, if there is no word for it.
template<uint WORDS>
struct HtLine {
    uint word[WORDS];
    uint edge;
};

// 7.3.5: the context of a quad times 128, from the entry of the quad to the left. For rows after the first
// one, `near` has the bits of `HtLine` from this quad on.
template<bool FIRST>
inline uint ht_context(uint left, uint near) {
    if (FIRST) {
        return ((left << 2u) & 0x380u) | ((left << 3u) & 0x80u);
    }
    return ((near & 5u) << 7u) | ((left & 0xC0u) != 0u ? 0x100u : 0u);
}

// Takes a MEL symbol if `wanted` is 1. Returns 1 if that symbol is 0.
inline uint ht_take_zero(thread HtSymbols &s, uint wanted) {
    const uint zero = wanted & ~s.symbols;
    s.symbols >>= wanted;
    s.symbol_count -= wanted;
    return zero;
}

// Decodes the pair of quads `q` and `q + 1`. `near` has the bits of `HtLine` from quad `q` on. `left` is the
// entry of the quad to the left, and then of the second one here. If there is no second quad, its
// entry is 0. Returns the words of both quads.
//
// Each read is followed by work that does not depend on it, as far as there is any. The order of the
// statements matters for the speed.
template<bool FIRST>
inline uint2 ht_decode_pair(thread HtSymbols &s, constant ushort *table, uint near, bool second, thread uint &left) {
    uint context = ht_context<FIRST>(left, near);
    uint entry0 = table[context | (s.vlc.low & 0x7Fu)];

    // Now there are at least 28 bits. That is always enough: a pair takes up to 30, but not if these are
    // the bits of four bytes with stuffed ones.
    ht_vlc_append(s);
    const uint vlc_bytes = ht_vlc_load(s);
    // 7.3.5: a quad with context 0 has a symbol, which is 0 if no sample is significant.
    const uint zero0 = ht_take_zero(s, context == 0u ? 1u : 0u);

    entry0 = zero0 != 0u ? 0u : entry0;
    uint bits = s.vlc.low >> (entry0 & 7u);
    context = ht_context<FIRST>(entry0, near >> 2u);
    uint entry1 = table[context | (bits & 0x7Fu)];

    ht_vlc_prepare(s, vlc_bytes);
    const uint zero1 = ht_take_zero(s, second && context == 0u ? 1u : 0u);

    entry1 = !second || zero1 != 0u ? 0u : entry1;
    bits >>= entry1 & 7u;
    left = entry1;

    // 7.3.6
    const uint some0 = (entry0 & 8u) != 0u ? 15u : 0u;
    const uint some1 = (entry1 & 8u) != 0u ? 15u : 0u;
    uint more = 0u;
    bool short_prefix = false;
    if (FIRST) {
        // kappa_q, and 2 more after a symbol 1, which there is for two residuals. After a symbol 0, only
        // one of them is above 2.
        const uint both = (entry0 & entry1 & 8u) >> 3u;
        const uint zero = ht_take_zero(s, both);
        more = 1u + 2u * (both - zero);
        short_prefix = zero != 0u;
    }
    const uint place0 = (bits & 7u) * 4u;
    const uint prefix0 = (HT_PREFIX_LENGTHS >> place0) & some0;
    const uint length0 = (HT_RESIDUAL_LENGTHS >> place0) & some0;
    uint u0 = (HT_PREFIX_VALUES >> place0) & some0;
    bits >>= prefix0;
    const uint place1 = (bits & 7u) * 4u;
    uint prefix1 = (HT_PREFIX_LENGTHS >> place1) & some1;
    uint length1 = (HT_RESIDUAL_LENGTHS >> place1) & some1;
    uint u1 = (HT_PREFIX_VALUES >> place1) & some1;
    if (FIRST) {
        const bool one_bit = short_prefix && u0 > 2u;
        prefix1 = one_bit ? 1u : prefix1;
        length1 = one_bit ? 1u : length1;
        u1 = one_bit ? 1u + (bits & 1u) : u1;
    }
    ht_skip(s.vlc, (entry0 & 7u) + (entry1 & 7u) + length0 + length1);
    if (s.vlc.count < 7u) {
        // Rare. The next codeword can have seven bits.
        ht_vlc_append(s);
        ht_vlc_prepare(s, ht_vlc_load(s));
    }
    // The suffixes come after both prefixes. From 28 up there would be an extension. It is not read,
    // because U_q is out of range in any case.
    bits >>= prefix1;
    u0 += bits & ((1u << (length0 - prefix0)) - 1u);
    bits >>= length0 - prefix0;
    u1 += bits & ((1u << (length1 - prefix1)) - 1u);
    return uint2(entry0 | (u0 + more) << HT_U, entry1 | (u1 + more) << HT_U);
}

// Decodes a row of quads, and stores their words `STEP` apart.
template<uint WORDS, uint STEP, bool FIRST>
inline void ht_decode_symbol_row(
    device uint *words,
    uint quads,
    constant ushort *table,
    thread HtSymbols &s,
    thread HtLine<WORDS> &line
) {
    const uint chunks = (quads + HT_LINE_QUADS - 1u) / HT_LINE_QUADS;
    uint left = 0u;
    uint carry = 0u;
    uint q = 0u;
    for (uint chunk = 0u; chunk < WORDS; ++chunk) {
        uint now = 0u;
        if (chunk < chunks) {
            if (FIRST) {
                // A symbol for each quad, and one for each pair.
                ht_mel_fill(s, 24u);
            } else if ((chunk & 1u) == 0u) {
                // For two words, a symbol for each quad without a significant sample above it.
                const uint first = line.word[0];
                const uint then = line.word[1u % WORDS];
                ht_mel_fill(s, popcount(~(first | first >> 2u) & 0x55555555u) + popcount(~(then | then >> 2u) & 0x55555555u));
            }
            ht_vlc_prefetch(s);
            uint near = line.word[0];
            const uint next = chunk + 1u == chunks ? line.edge : line.word[1u % WORDS];
            const uint end = min(quads, q + HT_LINE_QUADS);
            for (; q < end; q += 2u) {
                const bool second = q + 1u < quads;
                const uint2 pair = ht_decode_pair<FIRST>(s, table, near, second, left);
                if (STEP == 1u) {
                    *(device packed_uint2 *)(words + q) = pair;
                } else {
                    // A quad outside of the block has no place. Its word goes away under the first one.
                    words[(q + (second ? 1u : 0u)) * STEP] = pair.y;
                    words[q * STEP] = pair.x;
                }
                near = (near >> 4u) | (next << 28u);
                const uint below = ((pair.x & 0xA0u) >> 5u) | ((pair.y & 0xA0u) >> 3u);
                now = (now >> 4u) | (below | carry) << 28u;
                carry = below >> 4u;
            }
            const uint pairs = (((quads - 1u) & 15u) >> 1u) + 1u;
            if (chunk + 1u == chunks && pairs != 8u) {
                // A word that is not full has room for the bit after its last quad.
                now = (now >> (32u - 4u * pairs)) | carry << (4u * pairs);
                carry = 0u;
            }
        }
        // The words move along, so that no index depends on the chunk: that would put them into memory.
        for (uint i = 1u; i < WORDS; ++i) {
            line.word[i - 1u] = line.word[i];
        }
        line.word[WORDS - 1u] = now;
    }
    line.edge = carry;
}

// Finds MEL and VLC in the last `length` bytes of a cleanup segment, which ends at `end`.
inline HtSymbols ht_open_symbols(device const uchar *end, uint length, device const uint *idle) {
    HtSymbols s;
    // The last twelve bits are the length, and count as ones.
    const uint last = uint(end[-2]) | 0x0Fu;
    s.bytes = ht_open(end - length, length - 2u, idle);

    // initVLC. If the first three bits are ones, the one after them is stuffed. It should be 0. If it
    // is not, it stays where the next bit goes, and that one becomes a 1.
    s.vlc = ht_window(last >> 4u, (last & 0x70u) == 0x70u ? 3u : 4u);
    uint bits = ht_swap_some(s.bytes.high, s.bytes.high_count);
    const uint count = ht_unstuff_backward(bits, last);
    ht_append(s.vlc, bits, count - (32u - 8u * s.bytes.high_count));
    s.vlc_before = s.bytes.high_count != 0u ? s.bytes.high & 0xFFu : last;
    s.vlc_end = ht_swap_some(s.bytes.low, s.bytes.low_count);
    s.vlc_left = s.bytes.count;
    ht_vlc_prepare(s, ht_vlc_load(s));
    ht_vlc_append(s);
    ht_vlc_prepare(s, ht_vlc_load(s));

    s.mel = ht_first_window<true>(s.bytes, s.mel_after_full);
    s.mel_end = s.bytes.high | (0xFFFFFF00u | last) << (8u * s.bytes.high_count);
    s.mel_at = 0u;
    s.mel_next = ht_mel_load(s);
    s.mel_state = 1u;
    s.symbols = 0u;
    s.symbol_count = 0u;
    s.zeros = 0u;
    s.one = 0u;
    return s;
}

// Step 1: a word for each quad, in the first line of its samples. The first one is in the place of the
// first sample, and the others follow `STEP` words apart. Whether U_q is in range is not looked at.
//
// WORDS is 2 for blocks up to 64 samples wide, and 8 for others. Blocks that are one sample wide
// need a STEP of 2. `idle` is a word in memory that can be read.
template<uint WORDS, uint STEP>
inline void ht_decode_symbols(
    device const uchar *data,
    device uint *words,
    J2kHtCleanupParams params,
    HtCleanupGeometry geometry,
    constant ushort *first_table,
    constant ushort *other_table,
    device const uint *idle
) {
    HtSymbols s = ht_open_symbols(data + params.cleanup_length, geometry.scup, idle);
    HtLine<WORDS> line;
    for (uint i = 0u; i < WORDS; ++i) {
        line.word[i] = 0u;
    }
    line.edge = 0u;
    ht_decode_symbol_row<WORDS, STEP, true>(words, geometry.quads, first_table, s, line);
    for (uint row = 1u; row < geometry.quad_rows; ++row) {
        ht_decode_symbol_row<WORDS, STEP, false>(words + 2u * row * params.output_stride, geometry.quads, other_table, s, line);
    }
}

// ---- Step 2

// The bit-stream of SigProp, or of MagRef if BACKWARD. There are zeros after its end.
struct HtRefinement {
    HtWindow window;
    // Number of the next word of the byte-stream.
    uint at;
    // For the next byte: `after_full` of `ht_unstuff_forward`, or the byte before it.
    uint state;
};

template<bool BACKWARD>
inline HtRefinement ht_open_refinement(HtBytes b) {
    HtRefinement r;
    r.at = 0u;
    if (BACKWARD) {
        // 7.1.6 begins as if there had been a byte of 0xFF.
        uint bits = ht_swap_some(b.high, b.high_count);
        const uint count = ht_unstuff_backward(bits, 0xFFu);
        r.window = ht_window(bits, count - (32u - 8u * b.high_count));
        r.state = b.high_count != 0u ? b.high & 0xFFu : 0xFFu;
    } else {
        r.window = ht_first_window<false>(b, r.state);
    }
    return r;
}

// Afterwards there are at least 28 bits.
template<bool BACKWARD>
inline void ht_refill(thread HtRefinement &r, HtBytes b) {
    const uint at = min(r.at, max(b.count, 1u) - 1u);
    uint bits = b.words[BACKWARD ? max(b.count, 1u) - 1u - at : at];
    bits = BACKWARD ? ht_swap_bytes(bits) : bits;
    const uint end = BACKWARD ? ht_swap_some(b.low, b.low_count) : b.high;
    bits = r.at < b.count ? bits : r.at == b.count ? end : 0u;
    uint state = r.state;
    const uint last = bits >> 24u;
    const uint count = BACKWARD ? ht_unstuff_backward(bits, state) : ht_unstuff_forward(bits, state);
    if (ht_append(r.window, bits, count)) {
        r.state = BACKWARD ? last : state;
        r.at += 1u;
    }
}

// Takes a bit for each of up to 16 samples in `set`, and puts it in its place.
inline uint ht_take_bits(thread HtRefinement &r, uint set) {
    uint bits = 0u;
    uint taken = 0u;
    for (uint i = 0u; i < 16u; ++i) {
        const uint one = (set >> i) & 1u;
        bits |= ((r.window.low >> taken) & one) << i;
        taken += one;
    }
    ht_skip(r.window, taken);
    return bits;
}

// Eight columns of a stripe are a word with four bits for each, the top line lowest. A set of a quad has two
// bits in each of two columns.
inline uint ht_set_to_columns(uint set) {
    return (set & 3u) | ((set & 12u) << 2u);
}

inline uint ht_columns_to_set(uint columns) {
    return (columns & 3u) | ((columns >> 2u) & 12u);
}

// The words of the quads of a block, from step 1 with a STEP of 2.
struct HtQuads {
    device uint *words;
    uint row_stride;
    uint rows;
    uint quads;
};

// The word of a quad, or 0 if there is none.
inline uint ht_quad(HtQuads g, uint row, uint quad) {
    const bool present = row < g.rows && quad < g.quads;
    const uint word = g.words[present ? row * g.row_stride + 2u * quad : 0u];
    return present ? word : 0u;
}

struct HtColumns {
    // Samples that are significant after the cleanup pass.
    uint significant;
    // Those that are so or have a significant sample above or below them. In the stripe above,
    // SigProp counts as well.
    uint vertical;
};

// The columns of four quads from `quad` on. The stripe begins with row `row` of quads.
inline HtColumns ht_load_columns(HtQuads g, uint row, uint quad, bool causal) {
    HtColumns c;
    c.significant = 0u;
    c.vertical = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        const uint top = (ht_quad(g, row, quad + i) >> HT_SIGNIFICANT) & 15u;
        const uint bottom = (ht_quad(g, row + 1u, quad + i) >> HT_SIGNIFICANT) & 15u;
        c.significant |= (ht_set_to_columns(top) | ht_set_to_columns(bottom) << 2u) << (8u * i);

        // For the first row, the one above it is a number that is too large.
        const uint above = ht_quad(g, row - 1u, quad + i);
        const uint last_line = (((above >> HT_SIGNIFICANT) | (above >> HT_REFINED)) >> 1u) & 5u;
        const uint below = causal ? 0u : ht_quad(g, row + 2u, quad + i);
        const uint first_line = (below >> HT_SIGNIFICANT) & 5u;
        c.vertical |= (ht_set_to_columns(last_line) | ht_set_to_columns(first_line) << 3u) << (8u * i);
    }
    const uint set = c.significant;
    c.vertical |= set | ((set << 1u) & 0xEEEEEEEEu) | ((set >> 1u) & 0x77777777u);
    return c;
}

// The magnitude bits of SigProp for a column. `coded` has the samples with a neighbour that is
// significant, `open` the insignificant ones, and `left` the samples that just became significant in
// the column to the left. Returns those that become significant.
inline uint ht_propagate(thread HtRefinement &sig_prop, uint coded, uint open, uint left) {
    coded = (coded | left | left << 1u | left >> 1u) & open;
    uint taken = 0u;
    uint added = 0u;
    for (uint line = 0u; line < 4u; ++line) {
        const uint one = (coded >> line) & 1u;
        const uint bit = (sig_prop.window.low >> taken) & one;
        taken += one;
        added |= bit << line;
        coded |= (bit << (line + 1u)) & open;
    }
    ht_skip(sig_prop.window, taken);
    return added;
}

// Step 2: 7.4 and 7.5. Adds the bits of a refinement segment, which must not be empty, to the words of quads.
//
// Samples outside of the block that fill up quads count as neighbours in SigProp, but are not coded
// there. In MagRef they have bits.
inline void ht_decode_refinement(
    device const uchar *segment,
    HtQuads g,
    J2kHtCleanupParams params,
    device const uint *idle
) {
    const HtBytes bytes = ht_open(segment, params.refinement_length, idle);
    HtRefinement sig_prop = ht_open_refinement<false>(bytes);
    HtRefinement mag_ref = ht_open_refinement<true>(bytes);
    const bool has_mag_ref = params.number_of_coding_passes > 2u;
    const bool causal = params.stripe_causal != 0u;

    for (uint row = 0u; row < g.rows; row += 2u) {
        const uint lines = min(params.height - 2u * row, 4u);
        HtColumns here = ht_load_columns(g, row, 0u, causal);
        uint before = 0u;
        uint added = 0u;
        for (uint quad = 0u; quad < g.quads; quad += 4u) {
            const HtColumns next = ht_load_columns(g, row, quad + 4u, causal);
            // Samples of the block that are not significant, and those of them with a neighbour that is.
            const uint columns = min(params.width - 2u * quad, 8u);
            const uint inside = (0xFFFFFFFFu >> (32u - 4u * columns)) & (0x11111111u * ((1u << lines) - 1u));
            const uint open = ~here.significant & inside;
            const uint near = here.vertical | here.vertical << 4u | here.vertical >> 4u
                | before >> 28u | next.vertical << 28u;
            const uint coded = near & open;

            uint news = 0u;
            uint signs = 0u;
            uint refined = 0u;
            for (uint first = 0u; first < 32u; first += 16u) {
                // Four columns, first the magnitudes of all samples, and then the signs.
                ht_refill<false>(sig_prop, bytes);
                for (uint column = first; column < first + 16u; column += 4u) {
                    added = ht_propagate(sig_prop, coded >> column, (open >> column) & 15u, added);
                    news |= added << column;
                }
                ht_refill<false>(sig_prop, bytes);
                signs |= ht_take_bits(sig_prop, (news >> first) & 0xFFFFu) << first;
                if (has_mag_ref) {
                    ht_refill<true>(mag_ref, bytes);
                    refined |= ht_take_bits(mag_ref, (here.significant >> first) & 0xFFFFu) << first;
                }
            }

            for (uint i = 0u; i < 8u; ++i) {
                const uint low = i >> 2u;
                const uint q = quad + (i & 3u);
                if (q < g.quads && row + low < g.rows) {
                    const uint at = 8u * (i & 3u) + 2u * low;
                    g.words[(row + low) * g.row_stride + 2u * q] |=
                        ht_columns_to_set((news | refined) >> at) << HT_REFINED
                        | ht_columns_to_set(signs >> at) << HT_NEW_SIGN;
                }
            }
            before = here.vertical;
            here = next;
        }
    }
}

// ---- Samples as float

// How words become the samples of a block. It does the same as `coefficient_to_float`, with all that
// is the same for the whole block worked out before.
struct HtScale {
    // For integer samples: the bits below the lowest bit-plane, and from which magnitude on they are
    // moved down by `roi_shift`.
    uint fraction;
    uint integer_limit;
    uint roi_shift;
    // For samples with a fraction: the value of bit 0, and from which magnitude on there is one
    // more factor.
    float unit;
    float limit;
    float roi_unit;
    // The sign that a magnitude of 0 can have.
    uint zero_sign;
    float step;
};

inline HtScale ht_scale(J2kHtCleanupParams params) {
    const uint fraction = 31u - (params.num_bitplanes + params.roi_shift);
    const bool midpoint = params.irreversible_midpoint != 0u;
    const bool roi = params.roi_shift != 0u;
    HtScale s;
    s.fraction = midpoint ? 0u : fraction;
    s.integer_limit = roi && !midpoint ? 1u << params.roi_shift : 0xFFFFFFFFu;
    s.roi_shift = params.roi_shift;
    s.unit = midpoint ? as_type<float>((127u - fraction) << 23u) : 1.0f;
    s.limit = roi && midpoint ? as_type<float>((127u + params.roi_shift) << 23u) : INFINITY;
    s.roi_unit = as_type<float>((127u - params.roi_shift) << 23u);
    s.zero_sign = midpoint ? 0x80000000u : 0u;
    s.step = params.dequantization_step;
    return s;
}

inline uint ht_sample_bits(uint word, HtScale s) {
    uint magnitude = (word & 0x7FFFFFFFu) >> s.fraction;
    magnitude = magnitude >= s.integer_limit ? magnitude >> s.roi_shift : magnitude;
    // Products with powers of two are exact.
    float value = float(magnitude) * s.unit;
    value = value >= s.limit ? value * s.roi_unit : value;
    const uint sign = word & (magnitude != 0u ? 0x80000000u : s.zero_sign);
    return as_type<uint>(as_type<float>(as_type<uint>(value) | sign) * s.step);
}

// ---- Step 3

// 7.3.8: sign and magnitude of a sample from its `m_n` bits, 1 to 32: the sign in bit 0, and above it
// the magnitude less 1.
inline uint ht_mag_sgn_value(uint bits, uint m_n, uint known) {
    return (bits & ((2u << (m_n - 1u)) - 1u)) | known << m_n;
}

// The word of a significant sample: its magnitude at bit-plane `p` and a half of that
// bit-plane. A magnitude that is one bit-plane too large reaches the sign.
inline uint ht_sample_word(uint value, uint p) {
    return (value << 31u) | ((value >> 1u) + 1u) << p | (1u << p) >> 1u;
}

// The MagSgn bit-stream. There are ones after its end.
struct HtMagSgn {
    HtBytes bytes;
    HtWindow window;
    // Number of the next word of the byte-stream.
    uint at;
    uint after_full;
};

inline HtMagSgn ht_open_mag_sgn(device const uchar *data, uint length, device const uint *idle) {
    HtMagSgn s;
    s.bytes = ht_open(data, length, idle);
    s.window = ht_first_window<false>(s.bytes, s.after_full);
    s.at = 0u;
    s.bytes.high |= 0xFFFFFFFFu << (8u * s.bytes.high_count);
    return s;
}

// Has the word that is needed after some more quads brought to the cache.
inline void ht_prefetch(thread const HtMagSgn &s) {
    const uint at = min(s.at + HT_WORDS_AHEAD, max(s.bytes.count, 1u) - 1u);
    (void)*(device const volatile uint *)(s.bytes.words + at);
}

// Afterwards there are at least 28 bits, and 32 after two refills.
inline void ht_refill(thread HtMagSgn &s) {
    const uint word = s.bytes.words[min(s.at, max(s.bytes.count, 1u) - 1u)];
    uint bits = s.at < s.bytes.count ? word : s.at == s.bytes.count ? s.bytes.high : 0xFFFFFFFFu;
    uint after_full = s.after_full;
    const uint count = ht_unstuff_forward(bits, after_full);
    if (ht_append(s.window, bits, count)) {
        s.after_full = after_full;
        s.at += 1u;
    }
}

// Up to this U_q, two samples have at most 28 bits, which are there after one refill.
constant uint HT_SMALL_BOUND = 14u;

// The next `m_n` bits, up to 32, with anything above them. If SMALL, they must be in the window.
template<bool SMALL>
inline uint ht_take_field(thread HtMagSgn &s, uint m_n) {
    if (!SMALL) {
        ht_refill(s);
        ht_refill(s);
    }
    const uint bits = s.window.low;
    if (SMALL) {
        ht_skip(s.window, m_n);
    } else {
        // It can be 32, but only 31 can be skipped at once.
        ht_skip(s.window, m_n >> 1u);
        ht_skip(s.window, m_n - (m_n >> 1u));
    }
    return bits;
}

// What is the same for all samples of a block.
struct HtPlanes {
    // The bit-plane of the cleanup pass, and as numbers the one below it and the one below that.
    uint p;
    uint half_bit;
    uint quarter;
    bool mag_ref;
};

// The word of sample `i` of a quad with bound U_q. `y` becomes 2 * magnitude - 1, or 0.
template<bool SMALL, bool REFINED>
inline uint ht_decode_sample(thread HtMagSgn &s, HtPlanes planes, uint word, uint i, uint bound, thread uint &y) {
    const bool significant = ((word >> (HT_SIGNIFICANT + i)) & 1u) != 0u;
    const uint m_n = significant ? bound - ((word >> (HT_EMB_K + i)) & 1u) : 0u;
    const uint value = ht_mag_sgn_value(ht_take_field<SMALL>(s, m_n), m_n, (word >> (HT_EMB_1 + i)) & 1u);
    y = significant ? value | 1u : 0u;
    uint sample = ht_sample_word(value, planes.p);
    if (REFINED) {
        const uint bit = (word >> (HT_REFINED + i)) & 1u;
        // The half is there already, and is a 1.
        const uint old = (sample ^ (bit != 0u ? 0u : planes.half_bit)) | planes.quarter;
        const uint sign = (word >> (HT_NEW_SIGN + i)) << 31u;
        const uint added = bit != 0u ? sign | planes.half_bit | planes.quarter : 0u;
        return significant ? (planes.mag_ref ? old : sample) : added;
    }
    return significant ? sample : 0u;
}

// Step 3: turns the words of quads into samples. SMALL is for blocks whose U_q is never more than
// HT_SMALL_BOUND, and REFINED for those that went through step 2.
//
// Returns 0, or the detail for the status if U_q is out of range somewhere.
template<bool SMALL, bool REFINED>
inline uint ht_decode_samples(
    device const uchar *data,
    HtQuads g,
    J2kHtCleanupParams params,
    HtCleanupGeometry geometry,
    device const uint *idle
) {
    HtMagSgn s = ht_open_mag_sgn(data, params.cleanup_length - geometry.scup, idle);
    const uint stride = params.output_stride;
    const uint most = params.missing_msbs + 2u;
    const HtScale scale = ht_scale(params);
    HtPlanes planes;
    planes.p = 30u - params.missing_msbs;
    planes.half_bit = (1u << planes.p) >> 1u;
    planes.quarter = planes.half_bit >> 1u;
    planes.mag_ref = params.number_of_coding_passes > 2u;
    // For each quad, y of the sample above its left half combined with y of the one to the left of that,
    // and one more after the last quad.
    uint above[J2K_HT_MAX_WIDTH / 2u + 1u];
    for (uint i = 0u; i <= g.quads; ++i) {
        above[i] = 0u;
    }
    for (uint row = 0u; row < g.rows; ++row) {
        device uint *line = g.words + row * g.row_stride;
        const bool low = 2u * row + 1u < params.height;
        uint near = above[0];
        // y of the lower right sample of the quad to the left.
        uint left = 0u;
        bool good = true;
        ht_prefetch(s);
        for (uint q = 0u; q < g.quads; ++q) {
            uint word = line[2u * q];
            const uint next = above[q + 1u];
            uint bound = (word >> HT_U) & 63u;
            if (row != 0u) {
                // 7.3.7: the largest exponent less 1 is the position of the highest bit of all four y.
                const bool several = popcount(word & (15u << HT_SIGNIFICANT)) > 1u;
                bound += several ? 31u - clz(near | next | 2u) : 1u;
            }
            near = next;
            good = good && bound <= most;
            bound = min(bound, most);
            // Samples to the right of the block have no bits, and count for nothing here.
            const bool right = 2u * q + 1u < params.width;
            word = right ? word : word & ~(12u << HT_SIGNIFICANT);

            uint y1, y3, unused;
            if (SMALL) {
                ht_refill(s);
            }
            const uint sample0 = ht_decode_sample<SMALL, REFINED>(s, planes, word, 0u, bound, unused);
            const uint sample1 = ht_decode_sample<SMALL, REFINED>(s, planes, word, 1u, bound, y1);
            if (SMALL) {
                ht_refill(s);
            }
            const uint sample2 = ht_decode_sample<SMALL, REFINED>(s, planes, word, 2u, bound, unused);
            const uint sample3 = ht_decode_sample<SMALL, REFINED>(s, planes, word, 3u, bound, y3);
            above[q] = left | y1;
            left = y3;

            const uint2 top = uint2(ht_sample_bits(sample0, scale), ht_sample_bits(sample2, scale));
            const uint2 bottom = uint2(ht_sample_bits(sample1, scale), ht_sample_bits(sample3, scale));
            if (right) {
                *(device packed_uint2 *)(line + 2u * q) = top;
                if (low) {
                    *(device packed_uint2 *)(line + 2u * q + stride) = bottom;
                }
            } else {
                line[2u * q] = top.x;
                if (low) {
                    line[2u * q + stride] = bottom.x;
                }
            }
        }
        above[g.quads] = left;
        if (!good) {
            return row == 0u ? 13u : 14u;
        }
    }
    return 0u;
}

// Decodes a block to samples. If not ALL_PASSES, only its cleanup pass.
template<bool ALL_PASSES>
inline void ht_decode_block(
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
    HtQuads g;
    g.words = decoded_data + params.output_offset;
    g.row_stride = 2u * params.output_stride;
    g.rows = geometry.quad_rows;
    g.quads = geometry.quads;
    device const uint *idle = (device const uint *)status;
    if (params.width <= 64u) {
        ht_decode_symbols<2u, 2u>(coded_data, g.words, params, geometry, vlc_table0, vlc_table1, idle);
    } else {
        ht_decode_symbols<8u, 2u>(coded_data, g.words, params, geometry, vlc_table0, vlc_table1, idle);
    }

    const bool small = params.missing_msbs + 2u <= HT_SMALL_BOUND;
    const bool refined = ALL_PASSES && params.number_of_coding_passes > 1u
        && params.refinement_length != 0u && params.missing_msbs < 29u;
    if (refined) {
        ht_decode_refinement(coded_data + params.cleanup_length, g, params, idle);
        detail = small ? ht_decode_samples<true, true>(coded_data, g, params, geometry, idle)
            : ht_decode_samples<false, true>(coded_data, g, params, geometry, idle);
    } else {
        detail = small ? ht_decode_samples<true, false>(coded_data, g, params, geometry, idle)
            : ht_decode_samples<false, false>(coded_data, g, params, geometry, idle);
    }
    if (detail != 0u) {
        set_ht_status(status, J2K_HT_STATUS_FAIL, detail);
    }
}

// The kernels do not read the tables for residuals: `ht_decode_pair` works these out faster. They
// keep their places among the arguments.

kernel void j2k_decode_ht_cleanup(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupParams &params [[buffer(2)]],
    constant ushort *vlc_table0 [[buffer(3)]],
    constant ushort *vlc_table1 [[buffer(4)]],
    constant ushort *uvlc_table0 [[buffer(5)]],
    constant ushort *uvlc_table1 [[buffer(6)]],
    device J2kHtStatus *status [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) {
        return;
    }

    ht_decode_block<true>(
        coded_data, decoded_data, params,
        vlc_table0, vlc_table1, status
    );
}

kernel void j2k_decode_ht_cleanup_cleanup_only(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupParams &params [[buffer(2)]],
    constant ushort *vlc_table0 [[buffer(3)]],
    constant ushort *vlc_table1 [[buffer(4)]],
    constant ushort *uvlc_table0 [[buffer(5)]],
    constant ushort *uvlc_table1 [[buffer(6)]],
    device J2kHtStatus *status [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) {
        return;
    }

    ht_decode_block<false>(
        coded_data, decoded_data, params,
        vlc_table0, vlc_table1, status
    );
}

kernel void j2k_decode_ht_cleanup_batched(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    constant ushort *vlc_table0 [[buffer(3)]],
    constant ushort *vlc_table1 [[buffer(4)]],
    constant ushort *uvlc_table0 [[buffer(5)]],
    constant ushort *uvlc_table1 [[buffer(6)]],
    device J2kHtStatus *status [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    const constant J2kHtCleanupBatchJob &job = jobs[gid];

    J2kHtCleanupParams params;
    params.width = job.width;
    params.height = job.height;
    params.coded_len = job.coded_len;
    params.cleanup_length = job.cleanup_length;
    params.refinement_length = job.refinement_length;
    params.missing_msbs = job.missing_msbs;
    params.num_bitplanes = job.num_bitplanes;
    params.roi_shift = job.roi_shift;
    params.number_of_coding_passes = job.number_of_coding_passes;
    params.output_stride = job.output_stride;
    params.output_offset = job.output_offset;
    params.dequantization_step = job.dequantization_step;
    params.stripe_causal = job.stripe_causal;
    params.irreversible_midpoint = job.irreversible_midpoint;

    ht_decode_block<true>(
        coded_data + job.coded_offset, decoded_data, params,
        vlc_table0, vlc_table1, status + gid
    );
}

inline J2kHtCleanupParams ht_cleanup_params_from_job(
    const constant J2kHtCleanupBatchJob &job,
    uint coding_passes,
    uint output_offset
) {
    J2kHtCleanupParams params;
    params.width = job.width;
    params.height = job.height;
    params.coded_len = job.coded_len;
    params.cleanup_length = job.cleanup_length;
    params.refinement_length = job.refinement_length;
    params.missing_msbs = job.missing_msbs;
    params.num_bitplanes = job.num_bitplanes;
    params.roi_shift = job.roi_shift;
    params.number_of_coding_passes = coding_passes;
    params.output_stride = job.output_stride;
    params.output_offset = output_offset;
    params.dequantization_step = job.dequantization_step;
    params.stripe_causal = job.stripe_causal;
    params.irreversible_midpoint = job.irreversible_midpoint;
    return params;
}

template<uint CodingPasses>
inline void decode_ht_cleanup_batched_specialized(
    device const uchar *coded_data,
    device uint *decoded_data,
    constant J2kHtCleanupBatchJob *jobs,
    constant ushort *vlc_table0,
    constant ushort *vlc_table1,
    device J2kHtStatus *status,
    uint gid
) {
    const constant J2kHtCleanupBatchJob &job = jobs[gid];

    const J2kHtCleanupParams params =
        ht_cleanup_params_from_job(job, CodingPasses, job.output_offset);

    ht_decode_block<true>(
        coded_data + job.coded_offset, decoded_data, params,
        vlc_table0, vlc_table1, status + gid
    );
}

kernel void j2k_decode_ht_cleanup_batched_cleanup_only(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    constant ushort *vlc_table0 [[buffer(3)]],
    constant ushort *vlc_table1 [[buffer(4)]],
    constant ushort *uvlc_table0 [[buffer(5)]],
    constant ushort *uvlc_table1 [[buffer(6)]],
    device J2kHtStatus *status [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    const constant J2kHtCleanupBatchJob &job = jobs[gid];
    const J2kHtCleanupParams params =
        ht_cleanup_params_from_job(job, 1u, job.output_offset);
    ht_decode_block<false>(
        coded_data + job.coded_offset, decoded_data, params,
        vlc_table0, vlc_table1, status + gid
    );
}

kernel void j2k_decode_ht_cleanup_batched_sigprop(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    constant ushort *vlc_table0 [[buffer(3)]],
    constant ushort *vlc_table1 [[buffer(4)]],
    constant ushort *uvlc_table0 [[buffer(5)]],
    constant ushort *uvlc_table1 [[buffer(6)]],
    device J2kHtStatus *status [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    decode_ht_cleanup_batched_specialized<2u>(
        coded_data, decoded_data, jobs,
        vlc_table0, vlc_table1, status, gid
    );
}

kernel void j2k_decode_ht_cleanup_batched_magref(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    constant ushort *vlc_table0 [[buffer(3)]],
    constant ushort *vlc_table1 [[buffer(4)]],
    constant ushort *uvlc_table0 [[buffer(5)]],
    constant ushort *uvlc_table1 [[buffer(6)]],
    device J2kHtStatus *status [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    decode_ht_cleanup_batched_specialized<3u>(
        coded_data, decoded_data, jobs,
        vlc_table0, vlc_table1, status, gid
    );
}

template<uint CodingPasses>
inline void decode_ht_cleanup_repeated_batched_specialized(
    device const uchar *coded_data,
    device uint *decoded_data,
    constant J2kHtCleanupBatchJob *jobs,
    constant J2kHtRepeatedBatchParams &repeated,
    constant ushort *vlc_table0,
    constant ushort *vlc_table1,
    device J2kHtStatus *status,
    uint2 gid
) {
    if (gid.x >= repeated.job_count || gid.y >= repeated.batch_count) {
        return;
    }

    const constant J2kHtCleanupBatchJob &job = jobs[gid.x];
    const J2kHtCleanupParams params = ht_cleanup_params_from_job(
        job,
        CodingPasses,
        job.output_offset + gid.y * repeated.output_plane_len
    );

    ht_decode_block<true>(
        coded_data + job.coded_offset, decoded_data, params,
        vlc_table0, vlc_table1, status + gid.y * repeated.job_count + gid.x
    );
}

kernel void j2k_decode_ht_cleanup_repeated_batched_cleanup_only(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    constant J2kHtRepeatedBatchParams &repeated [[buffer(3)]],
    constant ushort *vlc_table0 [[buffer(4)]],
    constant ushort *vlc_table1 [[buffer(5)]],
    constant ushort *uvlc_table0 [[buffer(6)]],
    constant ushort *uvlc_table1 [[buffer(7)]],
    device J2kHtStatus *status [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= repeated.job_count || gid.y >= repeated.batch_count) {
        return;
    }
    const constant J2kHtCleanupBatchJob &job = jobs[gid.x];
    const J2kHtCleanupParams params = ht_cleanup_params_from_job(
        job,
        1u,
        job.output_offset + gid.y * repeated.output_plane_len
    );
    ht_decode_block<false>(
        coded_data + job.coded_offset, decoded_data, params,
        vlc_table0, vlc_table1, status + gid.y * repeated.job_count + gid.x
    );
}

kernel void j2k_decode_ht_cleanup_repeated_batched_sigprop(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    constant J2kHtRepeatedBatchParams &repeated [[buffer(3)]],
    constant ushort *vlc_table0 [[buffer(4)]],
    constant ushort *vlc_table1 [[buffer(5)]],
    constant ushort *uvlc_table0 [[buffer(6)]],
    constant ushort *uvlc_table1 [[buffer(7)]],
    device J2kHtStatus *status [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    decode_ht_cleanup_repeated_batched_specialized<2u>(
        coded_data, decoded_data, jobs, repeated,
        vlc_table0, vlc_table1, status, gid
    );
}

kernel void j2k_decode_ht_cleanup_repeated_batched_magref(
    device const uchar *coded_data [[buffer(0)]],
    device uint *decoded_data [[buffer(1)]],
    constant J2kHtCleanupBatchJob *jobs [[buffer(2)]],
    constant J2kHtRepeatedBatchParams &repeated [[buffer(3)]],
    constant ushort *vlc_table0 [[buffer(4)]],
    constant ushort *vlc_table1 [[buffer(5)]],
    constant ushort *uvlc_table0 [[buffer(6)]],
    constant ushort *uvlc_table1 [[buffer(7)]],
    device J2kHtStatus *status [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    decode_ht_cleanup_repeated_batched_specialized<3u>(
        coded_data, decoded_data, jobs, repeated,
        vlc_table0, vlc_table1, status, gid
    );
}
