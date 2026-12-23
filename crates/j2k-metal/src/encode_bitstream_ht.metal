// The HTJ2K block encoder: ITU-T T.814 (06/2019), Annex F. One thread encodes one code block.
//
// Clause, figure, table and formula numbers are those of T.814.

constant uint J2K_HT_MAX_BITPLANES = 30u;
constant uint J2K_HT_MAX_SAMPLES = 16384u;
constant uint J2K_HTE_MAX_WIDTH = 1024u;
constant uint J2K_HT_MS_BYTES_PER_SAMPLE_FLOOR = 5u;
constant uint J2K_HT_MEL_SIZE = 192u;
constant uint J2K_HT_VLC_SIZE = 3072u - J2K_HT_MEL_SIZE;
constant uint J2K_HT_MS_SIZE = ((16384u * 16u) + 14u) / 15u;

struct J2kHtEncodeParams {
    uint width;
    uint height;
    uint total_bitplanes;
    uint cleanup_bitplane;
    uint target_coding_passes;
    uint output_capacity;
};

struct J2kHtEncodeStatus {
    uint code;
    uint detail;
    uint data_len;
    uint num_coding_passes;
    uint num_zero_bitplanes;
    uint cleanup_length;
    uint sigprop_length;
    uint magref_length;
};

inline uint j2k_ht_scaled_scratch_size(uint max_size, uint sample_count) {
    const ulong scaled =
        (ulong(max_size) * ulong(sample_count) + ulong(J2K_HT_MAX_SAMPLES - 1u)) /
        ulong(J2K_HT_MAX_SAMPLES);
    return uint(max(ulong(1u), scaled));
}

inline uint j2k_ht_sample_count(J2kHtEncodeParams params) {
    return params.width * params.height;
}

inline uint j2k_ht_ms_size(J2kHtEncodeParams params) {
    const uint sample_count = j2k_ht_sample_count(params);
    const uint scaled = j2k_ht_scaled_scratch_size(J2K_HT_MS_SIZE, sample_count);
    const uint floor = sample_count * J2K_HT_MS_BYTES_PER_SAMPLE_FLOOR;
    return min(J2K_HT_MS_SIZE, max(scaled, floor));
}

inline uint j2k_ht_output_size(J2kHtEncodeParams params) {
    return j2k_ht_ms_size(params) + J2K_HT_MEL_SIZE + J2K_HT_VLC_SIZE;
}

// ---------------------------------------------------------------------------------------------
// Byte-streams with stuffed bits (F.4).
//
// Bits collect in a register and go to memory 32 at a time. Only then it matters which bytes
// they make, and few words need a stuffed bit at all.

struct J2kHteStream {
    // The first bit is the lowest one.
    uint bits;
    // Always less than 32.
    uint count;
    // How many words have been written.
    uint words;
    // Whether the last byte written has an influence on the next one: it was 0xFF, or above 0x8F
    // in a stream that is read backward.
    bool guarded;
};

// Where the words of a stream go. A stream that does not fit writes its last word again and
// again. That is found out from its length later.
struct J2kHteRoom {
    device uint *start;
    uint words;
};

// The bits of a word that have to be stuffed ones, in a stream that is read forward: the top of
// each byte that follows 0xFF.
inline uint j2k_hte_gaps_forward(uint word, bool guarded) {
    const uint full = ((word & 0x7F7F7F7Fu) + 0x01010101u) & word & 0x80808080u;
    return full << 8u | select(0u, 0x80u, guarded);
}

// The same for a stream that is read backward: the top of each byte with seven bits set that
// follows one above 0x8F.
inline uint j2k_hte_gaps_backward(uint word, bool guarded) {
    const uint low = word & 0x7F7F7F7Fu;
    const uint high = (low + 0x70707070u) & word & 0x80808080u;
    return (high << 8u | select(0u, 0x80u, guarded)) & (low + 0x01010101u);
}

inline uint j2k_hte_swap_bytes(uint word) {
    return as_type<uint>(as_type<uchar4>(word).wzyx);
}

// Appends up to 30 bits. The last word of the room is the first one of a stream that is read
// backward, so that its bytes are in their final order.
template <bool backward>
inline void j2k_hte_put(thread J2kHteStream &s, J2kHteRoom room, uint value, uint length) {
    uint word = s.bits | value << s.count;
    uint count = s.count + length;
    if (count >= 32u) {
        uint next = value >> 1u >> (31u - s.count);
        uint gaps = backward ? j2k_hte_gaps_backward(word, s.guarded) : j2k_hte_gaps_forward(word, s.guarded);
        while (gaps != 0u) {
            // The lowest one. It moves what is above it, which changes the bytes there.
            const uint done = gaps ^ (gaps - 1u);
            next = next + next + (word >> 31u);
            word += word & ~(done >> 1u);
            ++count;
            gaps = (backward ? j2k_hte_gaps_backward(word, false) : j2k_hte_gaps_forward(word, false)) & ~done;
        }
        const uint at = min(s.words, room.words - 1u);
        room.start[backward ? room.words - 1u - at : at] = backward ? j2k_hte_swap_bytes(word) : word;
        ++s.words;
        s.guarded = word >= (backward ? 0x90000000u : 0xFF000000u);
        word = next;
        count -= 32u;
    }
    s.bits = word;
    s.count = count;
}

// Appends two values of up to 30 bits each to a stream that is read forward.
inline void j2k_hte_put_two(thread J2kHteStream &s, J2kHteRoom room, uint2 value, uint2 length) {
    const uint low = value.x | value.y << length.x;
    const uint high = value.y >> 1u >> (31u - length.x);
    const uint3 word = uint3(
        s.bits | low << s.count,
        low >> 1u >> (31u - s.count) | high << s.count,
        high >> 1u >> (31u - s.count));
    const uint count = s.count + length.x + length.y;
    const uint full = count / 32u;
    const bool guarded = word.x >= 0xFF000000u;
    const uint gaps = select(0u, j2k_hte_gaps_forward(word.x, s.guarded), full >= 1u) |
        select(0u, j2k_hte_gaps_forward(word.y, guarded), full >= 2u);
    if (gaps != 0u) {
        j2k_hte_put<false>(s, room, value.x, length.x);
        j2k_hte_put<false>(s, room, value.y, length.y);
        return;
    }
    // Words that are not full yet are written again later. That is faster than a decision.
    *(device packed_uint2 *)(room.start + min(s.words, room.words - 2u)) = word.xy;
    s.words += full;
    s.guarded = full == 0u ? s.guarded : (full == 1u ? guarded : word.y >= 0xFF000000u);
    s.bits = full == 0u ? word.x : (full == 1u ? word.y : word.z);
    s.count = count % 32u;
}

// ---------------------------------------------------------------------------------------------
// MEL (F.3 and F.4).

struct J2kHteMel {
    // The first bit is the highest one of `count`.
    uint bits;
    uint count;
    uint words;
    // Whether the last byte written is 0xFF.
    bool guarded;
    // MEL_k and MEL_run.
    uint k;
    uint run;
    // Symbols that are not coded yet, the first one lowest.
    uint symbols;
    uint waiting;
};

// Table 2.
inline uint j2k_hte_mel_exponent(uint k) {
    return (k < 8u ? 0x22111000u >> (4u * k) : 0x54332u >> (4u * k - 32u)) & 7u;
}

// emitMELBit for up to six bits.
inline void j2k_hte_put_mel(thread J2kHteMel &m, J2kHteRoom room, uint value, uint length) {
    m.count += length;
    if (m.count < 32u) {
        m.bits = m.bits << length | value;
        return;
    }
    const uint left = m.count - 32u;
    const uint raw = m.bits << (length - left) | value >> left;
    uint word = raw;
    uint gaps = 0u;
    for (uint shift = 0u; shift < 32u; shift += 8u) {
        // A stuffed bit goes to the top of the byte.
        const uint below = ~0u >> shift;
        if (m.guarded) {
            word = (word & ~below) | (word & below) >> 1u;
            ++gaps;
        }
        m.guarded = extract_bits(word, 24u - shift, 8u) == 0xFFu;
    }
    room.start[min(m.words, room.words - 1u)] = j2k_hte_swap_bytes(word);
    ++m.words;
    m.bits = (value & ((1u << left) - 1u)) | (raw & ((1u << gaps) - 1u)) << left;
    m.count = left + gaps;
}

inline void j2k_hte_note_symbol(thread J2kHteMel &m, bool present, bool symbol) {
    m.symbols |= select(0u, 1u << m.waiting, present && symbol);
    m.waiting += uint(present);
}

// encodeMEL for all symbols that wait. Each turn makes one codeword, or finds that the symbols
// that are left are only a part of one. There are no branches for these cases, because then the
// threads of a group would wait for each other in each turn.
inline void j2k_hte_code_symbols(thread J2kHteMel &m, J2kHteRoom room) {
    while (m.waiting != 0u) {
        const uint e = j2k_hte_mel_exponent(m.k);
        const uint missing = (1u << e) - m.run;
        const uint zeros = min(ctz(m.symbols), m.waiting);
        const uint run = m.run + zeros;
        const bool whole = zeros >= missing;
        const bool rest = !whole && zeros == m.waiting;
        const uint used = whole ? missing : min(zeros + 1u, m.waiting);
        j2k_hte_put_mel(m, room, whole ? 1u : (rest ? 0u : run), whole ? 1u : (rest ? 0u : 1u + e));
        m.run = rest ? run : 0u;
        m.k = whole ? min(m.k + 1u, 12u) : (rest ? m.k : max(m.k, 1u) - 1u);
        m.symbols = m.symbols >> (used - 1u) >> 1u;
        m.waiting -= used;
    }
}

// ---------------------------------------------------------------------------------------------
// The cleanup pass (F.2 and F.3).

struct J2kHteCoder {
    J2kHteStream mag_sgn;
    J2kHteStream vlc;
    J2kHteMel mel;
    // The largest magnitude so far.
    uint largest;
};

struct J2kHteRooms {
    J2kHteRoom mag_sgn;
    J2kHteRoom mel;
    J2kHteRoom vlc;
};

// Two lines, and the line above them.
struct J2kHteLines {
    device const int *above;
    device const int *top;
    device const int *bottom;
    uint width;
    // The bit-plane that is coded. If there is no bottom line, all of it is shifted out.
    uint plane;
    uint bottom_plane;
};

// What a pair of quads takes from its neighbours to the left.
struct J2kHteBefore {
    // The part of the context that depends on the quad to the left.
    uint context;
    // The larger magnitude of the last two columns in the line above.
    uint above;
};

// What the refinement passes need to know about a pair of quads. A column has four bits here, the
// first one lowest: two samples that are significant, and their bits in the next bit-plane. In
// the upper half are the signs in the same way.
inline uint j2k_hte_note_pair(uint4 a, uint4 b, int4 top, int4 bottom, uint next) {
    const uint4 columns = uint4(1u, 0x10u, 0x100u, 0x1000u);
    const uint4 one =
        select(uint4(0u), columns, a != 0u) +
        select(uint4(0u), columns * 2u, b != 0u) +
        select(uint4(0u), columns * 4u, (uint4(abs(top)) & next) != 0u) +
        select(uint4(0u), columns * 8u, (uint4(abs(bottom)) & next) != 0u) +
        select(uint4(0u), columns * 0x10000u, top < 0) +
        select(uint4(0u), columns * 0x20000u, bottom < 0);
    return one.x + one.y + one.z + one.w;
}

// Table 3 for two quads, in the order of Figure 4: prefixes, then suffixes. There are no
// extensions, because a residual is less than 32 here. If `short_second`, the second prefix is a
// single bit. Returns the bits and their number.
inline uint2 j2k_hte_residuals(uint2 u, bool short_second) {
    uint2 prefix = select(select(uint2(0u), uint2(4u), u < 5u), u, u < 3u);
    uint2 prefix_length = min(u, 3u);
    uint2 suffix = select(u - 5u, uint2(u == 4u), u < 5u);
    uint2 suffix_length = select(select(uint2(5u), uint2(1u), u < 5u), uint2(0u), u < 3u);
    if (short_second) {
        prefix.y = u.y - 1u;
        prefix_length.y = 1u;
    }
    const uint length = prefix_length.x + prefix_length.y;
    return uint2(
        prefix.x | prefix.y << prefix_length.x | (suffix.x | suffix.y << suffix_length.x) << length,
        length + suffix_length.x + suffix_length.y);
}

// Four columns of the two lines, and those one further to the right in the line above.
struct J2kHteColumns {
    int4 top;
    int4 bottom;
    int4 after;
};

// Codes a pair of quads. `outside` are the columns that the block does not have.
template <bool first_row, bool refined>
inline uint j2k_hte_code_pair(
    thread J2kHteCoder &s,
    thread const J2kHteRooms &rooms,
    device const ushort *table,
    J2kHteColumns columns,
    uint plane,
    uint bottom_plane,
    bool4 outside,
    thread J2kHteBefore &before
) {
    const int4 top = columns.top;
    const int4 bottom = columns.bottom;
    // Magnitudes by columns: x and y belong to the first quad, z and w to the second one.
    uint4 a = uint4(abs(top));
    uint4 b = uint4(abs(bottom));
    uint4 column = max(a, b);
    s.largest = max(s.largest, max(max(column.x, column.y), max(column.z, column.w)));
    a = select(a >> plane, uint4(0u), outside);
    b = select(b >> bottom_plane, uint4(0u), outside);
    column = max(a, b);
    const uint2 largest = max(column.xz, column.yw);
    // For each quad: how many of the first one, two, three and four samples are significant, a
    // byte each from the lowest one on. The upper half of the lowest byte is rho.
    const uint4 column_counts =
        select(uint4(0u), uint4(0x01010111u, 0x01010040u, 0x01010111u, 0x01010040u), a != 0u) +
        select(uint4(0u), uint4(0x01010120u, 0x01000080u, 0x01010120u, 0x01000080u), b != 0u);
    const uint2 counts = column_counts.xz + column_counts.yw;

    uint2 context;
    uint2 predictor = 1u;
    if (first_row) {
        // Formula (1)
        const uint2 rho = counts >> 4u & 15u;
        const uint2 near = rho >> 1u | (rho & 1u);
        context = uint2(before.context, near.x);
        before.context = near.y;
    } else {
        // Formula (2). `above` has the larger magnitude of two columns each, from x - 1 on.
        const uint4 c = uint4(abs(columns.after)) >> plane;
        const uint3 above = uint3(before.above, max(c.x, c.y), max(c.z, c.w));
        const uint3 some = uint3(above != 0u);
        const uint2 near = select(uint2(0u), uint2(2u), (counts & 0xC0u) != 0u);
        context = some.xy + 4u * some.yz + uint2(before.context, near.x);
        before = J2kHteBefore{near.y, above.z};
        // Formula (5). For a magnitude m > 1 the exponent less 1 is the number of bits of m - 1.
        predictor = select(predictor, 32u - clz(max(max(above.xy, above.yz), 2u) - 1u), counts >= 0x02000000u);
    }
    const bool second = !outside.z;
    context.y = second ? context.y : 0u;

    // Formula (F.2)
    const uint2 bound = max(33u - clz(max(largest, 1u) - 1u), predictor);
    const uint2 residual = bound - predictor;
    const uint2 top_bit = uint2(1u) << (bound - 1u);
    // The EMB pattern: the samples with the largest exponent, if there is a residual.
    const uint4 limit = select(top_bit >> 1u, uint2(~0u), residual == 0u).xxyy;
    const uint4 column_pattern =
        select(uint4(0u), uint4(1u, 4u, 1u, 4u), a > limit) +
        select(uint4(0u), uint4(2u, 8u, 2u, 8u), b > limit);
    const uint2 index = context * 256u + (counts & 0xF0u) + column_pattern.xz + column_pattern.yw;
    // A codeword from bit 8 on, its length from bit 4 on, and the known bits of the EMB pattern.
    const uint2 entry = uint2(table[index.x], table[index.y]);

    // Room for the up to three symbols of this pair.
    if (s.mel.waiting > (first_row ? 29u : 30u)) {
        j2k_hte_code_symbols(s.mel, rooms.mel);
    }
    j2k_hte_note_symbol(s.mel, context.x == 0u, counts.x != 0u);
    j2k_hte_note_symbol(s.mel, context.y == 0u && second, counts.y != 0u);

    // MagSgn values, without the top bit if it is known.
    const uint4 entries = entry.xxyy;
    const uint4 rest = (top_bit - 1u).xxyy;
    const uint4 va = (2u * max(a, 1u) - select(uint4(2u), uint4(1u), top < 0 && a != 0u)) &
        select(uint4(~0u), rest, (entries & uint4(1u, 4u, 1u, 4u)) != 0u);
    const uint4 vb = (2u * max(b, 1u) - select(uint4(2u), uint4(1u), bottom < 0 && b != 0u)) &
        select(uint4(~0u), rest, (entries & uint4(2u, 8u, 2u, 8u)) != 0u);
    // The number of bits in the first one, two, three and four fields of a quad, a byte each: U
    // for each significant sample, less the known bits. The products first put the four bits into
    // four bytes and then add them up.
    const uint2 known = ((entry & 15u) * 0x204081u & 0x01010101u) * 0x01010101u;
    const uint2 lengths = bound * (counts & 0x07070701u) - known;
    if (max(bound.x, bound.y) <= 15u) {
        const uint2 left_length = lengths >> 8u & 0xFFu;
        const uint2 right_length = (lengths >> 24u) - left_length;
        const uint2 left_value = va.xz | vb.xz << (lengths & 31u);
        const uint2 right_value = va.yw | vb.yw << ((lengths >> 16u) - left_length & 31u);
        j2k_hte_put_two(s.mag_sgn, rooms.mag_sgn, uint2(left_value.x, right_value.x), uint2(left_length.x, right_length.x));
        j2k_hte_put_two(s.mag_sgn, rooms.mag_sgn, uint2(left_value.y, right_value.y), uint2(left_length.y, right_length.y));
    } else {
        for (uint i = 0u; i < 8u; ++i) {
            const uint sum = lengths[i / 4u];
            const uint length = extract_bits(sum - (sum << 8u), i % 4u * 8u, 8u);
            const uint value = i % 2u == 0u ? va[i / 2u] : vb[i / 2u];
            j2k_hte_put_two(s.mag_sgn, rooms.mag_sgn, uint2(value & 0xFFFFu, value >> 16u),
                uint2(min(length, 16u), max(length, 16u) - 16u));
        }
    }

    uint2 u = residual;
    bool short_second = false;
    if (first_row && u.x != 0u && u.y != 0u) {
        const bool both = min(u.x, u.y) > 2u;
        j2k_hte_note_symbol(s.mel, true, both);
        u -= both ? 2u : 0u;
        short_second = !both && u.x > 2u;
    }
    const uint2 codeword = entry >> 8u;
    const uint2 codeword_length = entry >> 4u & 15u;
    const uint codewords_length = codeword_length.x + codeword_length.y;
    const uint2 residuals = j2k_hte_residuals(u, short_second);
    j2k_hte_put<true>(s.vlc, rooms.vlc,
        codeword.x | codeword.y << codeword_length.x | residuals.x << codewords_length,
        codewords_length + residuals.y);

    return refined ? j2k_hte_note_pair(a, b, top, bottom, 1u << (plane - 1u)) : 0u;
}

// The columns from `x` on, all of which the block has.
template <bool first_row>
inline J2kHteColumns j2k_hte_load(J2kHteLines lines, uint x) {
    J2kHteColumns columns;
    columns.top = int4(*(device const packed_int4 *)(lines.top + x));
    columns.bottom = int4(*(device const packed_int4 *)(lines.bottom + x));
    columns.after = int4(0);
    if (!first_row) {
        // At the end of the line, the last one is the first sample of the next line.
        columns.after = int4(*(device const packed_int4 *)(lines.above + x + 1u));
        columns.after.w = x + 4u < lines.width ? columns.after.w : 0;
    }
    return columns;
}

inline int4 j2k_hte_load_some(device const int *line, uint4 x) {
    return int4(line[x.x], line[x.y], line[x.z], line[x.w]);
}

// The same if some of the columns are outside of the block. What is there does not matter, but it
// must not have a magnitude that the block does not have.
template <bool first_row>
inline J2kHteColumns j2k_hte_load_last(J2kHteLines lines, uint4 x, bool4 outside) {
    x = min(x, lines.width - 1u);
    J2kHteColumns columns;
    columns.top = j2k_hte_load_some(lines.top, x);
    columns.bottom = j2k_hte_load_some(lines.bottom, x);
    columns.after = int4(0);
    if (!first_row) {
        const int4 above = select(j2k_hte_load_some(lines.above, x), int4(0), outside);
        columns.after = int4(above.yzw, 0);
    }
    return columns;
}

// Codes a row of quads.
template <bool first_row, bool refined>
inline void j2k_hte_code_row(
    thread J2kHteCoder &s,
    thread const J2kHteRooms &rooms,
    device const ushort *table,
    J2kHteLines lines,
    thread uint *notes
) {
    J2kHteBefore before = {0u, first_row ? 0u : uint(abs(lines.above[0])) >> lines.plane};
    uint x = 0u;
    if (lines.width >= 4u) {
        // Each pair is coded while the samples of the next one are on their way.
        J2kHteColumns next = j2k_hte_load<first_row>(lines, 0u);
        for (; x + 4u <= lines.width; x += 4u) {
            const J2kHteColumns columns = next;
            next = j2k_hte_load<first_row>(lines, min(x + 4u, lines.width - 4u));
            const uint note = j2k_hte_code_pair<first_row, refined>(
                s, rooms, table, columns, lines.plane, lines.bottom_plane, bool4(false), before);
            if (refined) {
                notes[x / 4u] = note;
            }
        }
    }
    if (x < lines.width) {
        const uint4 at = x + uint4(0u, 1u, 2u, 3u);
        const bool4 outside = at >= lines.width;
        const uint note = j2k_hte_code_pair<first_row, refined>(
            s, rooms, table, j2k_hte_load_last<first_row>(lines, at, outside), lines.plane,
            lines.bottom_plane, outside, before);
        if (refined) {
            notes[x / 4u] = note;
        }
    }
    j2k_hte_code_symbols(s.mel, rooms.mel);
}

// ---------------------------------------------------------------------------------------------
// SigProp and MagRef (7.4 and 7.5).

struct J2kHteRefiner {
    J2kHteStream sig_prop;
    J2kHteStream mag_ref;
    // SigProp is read forward and MagRef backward, so that they can share this.
    J2kHteRoom room;
};

// Four columns of a stripe, which are coded together. A column has four bits, the top line
// lowest.
struct J2kHteGroup {
    uint significant;
    uint next;
    uint negative;
    // Samples with a significant neighbour above or below, or that are significant.
    uint vertical;
};

constant uint J2K_HTE_GROUPS = J2K_HTE_MAX_WIDTH / 4u;

struct J2kHteNotes {
    // For four rows of quads: those of a stripe, and of the one after or before it.
    uint pairs[4][J2K_HTE_GROUPS];
    // Samples of the last line of the stripe above that are significant after SigProp, in the
    // lowest bit of each column.
    ushort above[J2K_HTE_GROUPS];
};

// `row` is that of the first quads of the stripe.
inline J2kHteGroup j2k_hte_group(thread const J2kHteNotes &notes, uint row, uint at) {
    const uint upper = notes.pairs[row & 3u][at];
    const uint lower = notes.pairs[(row + 1u) & 3u][at];
    const uint below = notes.pairs[(row + 2u) & 3u][at];
    J2kHteGroup g;
    g.significant = (upper & 0x3333u) | (lower & 0x3333u) << 2u;
    g.next = (upper >> 2u & 0x3333u) | (lower & 0xCCCCu);
    g.negative = upper >> 16u | lower >> 16u << 2u;
    g.vertical = g.significant | (g.significant << 1u & 0xEEEEu) | (g.significant >> 1u & 0x7777u) |
        notes.above[at] | (below & 0x1111u) << 3u;
    return g;
}

// In both halves of `value`, moves the bits under `mask` together at the lower end.
inline uint2 j2k_hte_gather(uint value, uint mask) {
    value &= mask;
    // In pairs: down by one if the lower bit is not wanted.
    uint moved = value & 0xAAAAAAAAu & ~(mask << 1u);
    value = (value ^ moved) | moved >> 1u;
    uint count = mask - (mask >> 1u & 0x55555555u);
    // In sets of four: the upper pair goes down by two less what the lower one has.
    uint few = ~count >> 1u & 0x11111111u;
    moved = value & few * 12u;
    value = (value ^ moved) | moved >> 1u;
    few &= ~count;
    moved = value & few * 6u;
    value = (value ^ moved) | moved >> 1u;
    count = (count & 0x33333333u) + (count >> 2u & 0x33333333u);
    const uint2 fours = uint2(value & 0xFFFFu, value >> 16u);
    // For each set of four, how many bits come before it: sums of up to three counts.
    const uint2 places = uint2(count & 0xFFFFu, count >> 16u) * 0x1110u;
    return (fours & 0xFu) |
        (fours >> 4u & 0xFu) << (places >> 4u & 0xFu) |
        (fours >> 8u & 0xFu) << (places >> 8u & 0xFu) |
        (fours >> 12u) << (places >> 12u & 0xFu);
}

// Codes the stripe whose first quads are in row `row`. It has `lines` lines.
inline void j2k_hte_refine_stripe(
    thread J2kHteRefiner &r, thread J2kHteNotes &notes, uint row, uint width, uint lines, bool with_mag_ref
) {
    const uint inside_lines = 0x1111u * ((1u << lines) - 1u);
    J2kHteGroup here = j2k_hte_group(notes, row, 0u);
    uint vertical_before = 0u;
    // Neighbours, in the next column, of samples that have become significant.
    uint fresh = 0u;
    for (uint x = 0u; x < width; x += 4u) {
        const uint at = x / 4u;
        J2kHteGroup after = {0u, 0u, 0u, 0u};
        if (x + 4u < width) {
            after = j2k_hte_group(notes, row, at + 1u);
        }
        const uint inside = width - x < 4u ? inside_lines & ((1u << 4u * (width - x)) - 1u) : inside_lines;
        const uint open = inside & ~here.significant;
        const uint ones = here.next & open;
        const uint near = here.vertical | here.vertical << 4u | here.vertical >> 4u |
            vertical_before >> 12u | after.vertical << 12u;
        uint coded = 0u;
        uint found = 0u;
        for (uint column = 0xFu; column < 0x10000u; column <<= 4u) {
            // The samples of this column that are coded whatever comes before them in it. Each one
            // that becomes significant makes the one below it coded as well: the carry of the
            // sum runs through all of them.
            const uint start = (near | fresh) & open & column;
            const uint run = ones & column;
            const uint reached = ((((start & run) + run) ^ run) | start) & open & column;
            const uint new_ones = reached & run;
            coded |= reached;
            found |= new_ones;
            fresh = new_ones << 3u | new_ones << 4u | new_ones << 5u;
        }
        fresh >>= 16u;
        const uint coded_count = popcount(coded);
        const uint found_count = popcount(found);
        const uint2 bits = j2k_hte_gather((here.next & 0xFFFFu) | here.negative << 16u, coded | found << 16u);
        j2k_hte_put_two(r.sig_prop, r.room, bits, uint2(coded_count, found_count));
        notes.above[at] = ushort((here.significant | found) >> 3u & 0x1111u);
        if (with_mag_ref) {
            const uint2 refined = j2k_hte_gather(here.next, here.significant);
            j2k_hte_put<true>(r.mag_ref, r.room, refined.x, popcount(here.significant));
        }
        vertical_before = here.vertical;
        here = after;
    }
}

// ---------------------------------------------------------------------------------------------
// The ends of the byte-streams (F.4), and putting them together.

// The bytes of a stream that do not make a whole word, in the order they have in memory.
struct J2kHteTail {
    ulong bytes;
    uint length;
};

inline void j2k_hte_push_back(thread J2kHteTail &tail, uint byte) {
    tail.bytes |= ulong(byte) << (8u * tail.length);
    ++tail.length;
}

inline void j2k_hte_push_front(thread J2kHteTail &tail, uint byte) {
    tail.bytes = tail.bytes << 8u | byte;
    ++tail.length;
}

// Takes whole bytes off a stream.
inline J2kHteTail j2k_hte_tail_forward(thread J2kHteStream &s) {
    J2kHteTail tail = {0ul, 0u};
    for (uint most = s.guarded ? 7u : 8u; s.count >= most; most = s.guarded ? 7u : 8u) {
        const uint byte = extract_bits(s.bits, 0u, most);
        j2k_hte_push_back(tail, byte);
        s.bits >>= most;
        s.count -= most;
        s.guarded = byte == 0xFFu;
    }
    return tail;
}

inline J2kHteTail j2k_hte_tail_backward(thread J2kHteStream &s) {
    J2kHteTail tail = {0ul, 0u};
    for (;;) {
        const uint most = s.guarded && (s.bits & 0x7Fu) == 0x7Fu ? 7u : 8u;
        if (s.count < most) {
            return tail;
        }
        const uint byte = extract_bits(s.bits, 0u, most);
        j2k_hte_push_front(tail, byte);
        s.bits >>= most;
        s.count -= most;
        s.guarded = byte > 0x8Fu;
    }
}

inline J2kHteTail j2k_hte_tail_mel(thread J2kHteMel &m) {
    J2kHteTail tail = {0ul, 0u};
    for (uint most = m.guarded ? 7u : 8u; m.count >= most; most = m.guarded ? 7u : 8u) {
        m.count -= most;
        const uint byte = extract_bits(m.bits, m.count, most);
        j2k_hte_push_back(tail, byte);
        m.guarded = byte == 0xFFu;
    }
    return tail;
}

// termMSPacker. A last byte of 0xFF does not count in `length`, but it is still there: in `tail` or,
// if that is empty, in memory.
inline void j2k_hte_end_mag_sgn(thread J2kHteStream &s, thread J2kHteTail &tail, thread uint &length) {
    tail = j2k_hte_tail_forward(s);
    if (s.count > 0u) {
        const uint byte = (s.bits | ~0u << s.count) & (s.guarded ? 0x7Fu : 0xFFu);
        if (byte != 0xFFu) {
            j2k_hte_push_back(tail, byte);
        }
    }
    length = 4u * s.words + tail.length - uint(s.count == 0u && s.guarded);
}

// termMELandVLCPackers. The two can share a byte, but not the one with the low bits of Scup.
inline void j2k_hte_end_mel_and_vlc(
    thread J2kHteMel &m, thread J2kHteStream &vlc, J2kHteRoom room, thread J2kHteTail &mel_tail, thread J2kHteTail &vlc_tail
) {
    // termMEL
    if (m.run > 0u) {
        j2k_hte_put_mel(m, room, 1u, 1u);
    }
    mel_tail = j2k_hte_tail_mel(m);
    vlc_tail = j2k_hte_tail_backward(vlc);
    const uint empty = (m.guarded ? 7u : 8u) - m.count;
    const uint mel_byte = extract_bits(m.bits, 0u, m.count) << empty;
    // This includes a stuffed bit.
    const uint mel_mask = 0xFFu << empty & 0xFFu;
    const uint vlc_mask = (1u << vlc.count) - 1u;
    if ((mel_mask | vlc_mask) == 0u) {
        return;
    }
    const uint both = mel_byte | vlc.bits;
    const bool agree = (((both ^ mel_byte) & mel_mask) | ((both ^ vlc.bits) & vlc_mask)) == 0u;
    if (agree && both != 0xFFu && 4u * vlc.words + vlc_tail.length > 1u) {
        j2k_hte_push_back(mel_tail, both);
    } else {
        j2k_hte_push_back(mel_tail, mel_byte);
        j2k_hte_push_front(vlc_tail, vlc.bits);
    }
}

// Appends bytes to the segments. It writes whole words.
struct J2kHteWriter {
    device uint *to;
    // Bytes that do not make a word yet, and the number of their bits.
    uint held;
    uint count;
};

// Appends up to four bytes.
inline void j2k_hte_write(thread J2kHteWriter &w, uint bytes, uint length) {
    const uint word = w.held | bytes << w.count;
    const uint next = bytes >> 1u >> (31u - w.count);
    w.count += 8u * length;
    const bool full = w.count >= 32u;
    if (full) {
        *w.to++ = word;
    }
    w.held = full ? next : word;
    w.count %= 32u;
}

inline void j2k_hte_write_tail(thread J2kHteWriter &w, J2kHteTail tail) {
    j2k_hte_write(w, uint(tail.bytes), min(tail.length, 4u));
    j2k_hte_write(w, uint(tail.bytes >> 32u), max(tail.length, 4u) - 4u);
}

// Appends words from a place in memory that is not before the one they go to.
inline void j2k_hte_write_words(thread J2kHteWriter &w, device const uint *from, uint length) {
    for (uint i = 0u; i < length % 4u; ++i) {
        j2k_hte_write(w, *from++, 4u);
    }
    for (uint i = 0u; i < length / 4u; ++i) {
        const uint4 words = uint4(*(device const packed_uint4 *)from);
        const uint4 next = words >> 1u >> (31u - w.count);
        *(device packed_uint4 *)w.to = words << w.count | uint4(w.held, next.xyz);
        w.held = next.w;
        w.to += 4;
        from += 4;
    }
}

inline void j2k_hte_write_rest(thread const J2kHteWriter &w) {
    device uchar *to = (device uchar *)w.to;
    for (uint at = 0u; at < w.count; at += 8u) {
        *to++ = uchar(w.held >> at);
    }
}

// The outcome for a block: `code` and `detail` of its status, and the lengths of the segments.
struct J2kHteResult {
    uint code;
    uint detail;
    uint cleanup;
    uint sig_prop;
    uint mag_ref;
};

inline J2kHteResult j2k_hte_failure(uint detail) {
    return J2kHteResult{J2K_ENCODE_STATUS_FAIL, detail, 0u, 0u, 0u};
}

// Encodes a block to `out`, which has `words` words. They are also the scratch space: each stream
// has a room in it, in the order that the segments have. So at the end everything moves down.
template <bool refined>
inline J2kHteResult j2k_hte_encode(
    device const int *coefficients,
    device uint *out,
    uint words,
    J2kHtEncodeParams params,
    device const ushort *vlc_table0,
    device const ushort *vlc_table1
) {
    const uint width = params.width;
    const uint height = params.height;
    // A quad has up to 15 bits of VLC, and a sample up to two bits of SigProp or one of MagRef.
    // With stuffing 15 bits can take two bytes.
    const uint quads = (width + 1u) / 2u * ((height + 1u) / 2u);
    const uint vlc_words = min(quads / 2u + 2u, J2K_HT_VLC_SIZE / 4u);
    const uint mel_words = J2K_HT_MEL_SIZE / 4u;
    const uint refinement_words = refined ? width * height / 15u + 2u : 0u;
    const uint mag_sgn_words = words - vlc_words - mel_words - refinement_words;
    J2kHteRooms rooms;
    rooms.mag_sgn = J2kHteRoom{out, mag_sgn_words};
    rooms.mel = J2kHteRoom{out + mag_sgn_words, mel_words};
    rooms.vlc = J2kHteRoom{rooms.mel.start + mel_words, vlc_words};

    J2kHteCoder s;
    s.mag_sgn = J2kHteStream{0u, 0u, 0u, false};
    // initVLCPacker, with the byte that it writes at once.
    s.vlc = J2kHteStream{0xFFFu, 12u, 0u, false};
    s.mel = J2kHteMel{0u, 0u, 0u, false, 0u, 0u, 0u, 0u};
    s.largest = 0u;
    J2kHteRefiner r;
    r.sig_prop = J2kHteStream{0u, 0u, 0u, false};
    // initMRPacker
    r.mag_ref = J2kHteStream{0u, 0u, 0u, true};
    r.room = J2kHteRoom{rooms.vlc.start + vlc_words, refinement_words};
    const bool with_mag_ref = params.target_coding_passes == 3u;
    J2kHteNotes notes;
    if (refined) {
        for (uint i = 0u; i < (width + 3u) / 4u; ++i) {
            notes.above[i] = 0u;
        }
    }

    const uint rows = (height + 1u) / 2u;
    for (uint row = 0u; row < rows; ++row) {
        J2kHteLines lines;
        lines.top = coefficients + 2u * row * width;
        lines.above = lines.top - (row == 0u ? 0u : width);
        lines.width = width;
        lines.plane = params.cleanup_bitplane;
        const bool whole = 2u * row + 1u < height;
        lines.bottom = whole ? lines.top + width : lines.top;
        lines.bottom_plane = whole ? lines.plane : 31u;
        thread uint *to = notes.pairs[row & 3u];
        if (row == 0u) {
            j2k_hte_code_row<true, refined>(s, rooms, vlc_table0, lines, to);
        } else {
            j2k_hte_code_row<false, refined>(s, rooms, vlc_table1, lines, to);
        }
        // SigProp needs the first line of the next stripe.
        if (refined && row > 0u && row % 2u == 0u) {
            j2k_hte_refine_stripe(r, notes, row - 2u, width, 4u, with_mag_ref);
        }
    }

    if (s.largest == 0u) {
        return J2kHteResult{J2K_ENCODE_STATUS_OK, 0u, 0u, 0u, 0u};
    }
    if (s.largest >> params.total_bitplanes != 0u) {
        return j2k_hte_failure(2u);
    }
    J2kHteTail mel_tail;
    J2kHteTail vlc_tail;
    j2k_hte_end_mel_and_vlc(s.mel, s.vlc, rooms.mel, mel_tail, vlc_tail);
    J2kHteTail mag_sgn_tail;
    uint mag_sgn_length;
    j2k_hte_end_mag_sgn(s.mag_sgn, mag_sgn_tail, mag_sgn_length);
    const uint mel_length = 4u * s.mel.words + mel_tail.length;
    const uint vlc_length = 4u * s.vlc.words + vlc_tail.length;
    if (mel_length > 4u * mel_words) {
        return j2k_hte_failure(30u);
    }
    if (vlc_length > 4u * vlc_words) {
        return j2k_hte_failure(31u);
    }
    // `j2k_hte_put_two` writes one word more than it has. If MagSgn would have fitted without the
    // refinement passes, it is the capacity that is too small.
    if (s.mag_sgn.words + 2u > mag_sgn_words) {
        return j2k_hte_failure(mag_sgn_length > j2k_ht_ms_size(params) ? 32u : 4u);
    }

    // Scup goes to the last twelve bits of the segment, which are the first ones of VLC.
    const uint suffix = mel_length + vlc_length;
    const uint scup = (suffix & 15u) << 16u | suffix >> 4u << 24u;
    device uint *vlc = rooms.vlc.start + vlc_words - s.vlc.words;
    if (s.vlc.words > 0u) {
        rooms.vlc.start[vlc_words - 1u] = (rooms.vlc.start[vlc_words - 1u] & 0xF0FFFFu) | scup;
    } else {
        const uint at = 8u * vlc_tail.length - 16u;
        vlc_tail.bytes = (vlc_tail.bytes & ((0xF0ul << at) | ((1ul << at) - 1ul))) | ulong(scup >> 16u) << at;
    }

    J2kHteWriter writer = {out + s.mag_sgn.words, 0u, 0u};
    j2k_hte_write_tail(writer, mag_sgn_tail);
    if (mag_sgn_length < 4u * s.mag_sgn.words + mag_sgn_tail.length) {
        // Takes the last byte away.
        if (writer.count == 0u) {
            writer.held = *--writer.to;
            writer.count = 32u;
        }
        writer.count -= 8u;
        writer.held &= (1u << writer.count) - 1u;
    }
    j2k_hte_write_words(writer, rooms.mel.start, s.mel.words);
    j2k_hte_write_tail(writer, mel_tail);
    j2k_hte_write_tail(writer, vlc_tail);
    j2k_hte_write_words(writer, vlc, s.vlc.words);
    J2kHteResult result = {J2K_ENCODE_STATUS_OK, s.largest, mag_sgn_length + suffix, 0u, 0u};
    if (!refined) {
        j2k_hte_write_rest(writer);
        return result;
    }

    // The last stripe, with nothing below it.
    for (uint i = 0u; i < (width + 3u) / 4u; ++i) {
        notes.pairs[rows & 3u][i] = 0u;
        notes.pairs[(rows + 1u) & 3u][i] = 0u;
    }
    const uint last = (rows - 1u) / 2u * 2u;
    j2k_hte_refine_stripe(r, notes, last, width, height - 2u * last, with_mag_ref);

    // termSPPacker, but with at least one byte.
    J2kHteTail sig_prop_tail = j2k_hte_tail_forward(r.sig_prop);
    result.sig_prop = 4u * r.sig_prop.words + sig_prop_tail.length;
    if (r.sig_prop.count > 0u || r.sig_prop.guarded || result.sig_prop == 0u) {
        j2k_hte_push_back(sig_prop_tail, r.sig_prop.bits);
        ++result.sig_prop;
    }
    J2kHteTail mag_ref_tail = {0ul, 0u};
    if (with_mag_ref) {
        // Bytes of its own for MagRef, and at least one.
        mag_ref_tail = j2k_hte_tail_backward(r.mag_ref);
        result.mag_ref = 4u * r.mag_ref.words + mag_ref_tail.length;
        if (r.mag_ref.count > 0u || result.mag_ref == 0u) {
            j2k_hte_push_front(mag_ref_tail, r.mag_ref.bits);
            ++result.mag_ref;
        }
    }
    j2k_hte_write_words(writer, r.room.start, r.sig_prop.words);
    j2k_hte_write_tail(writer, sig_prop_tail);
    j2k_hte_write_tail(writer, mag_ref_tail);
    j2k_hte_write_words(writer, r.room.start + refinement_words - r.mag_ref.words, r.mag_ref.words);
    j2k_hte_write_rest(writer);
    return result;
}

// Moves `length` bytes from `words` to `out`, which is `distance` bytes before: 1 to 3.
inline void j2k_hte_move_down(device uchar *out, device uint *words, uint distance, uint length) {
    device const uchar *from = (device const uchar *)words;
    for (uint i = 0u; i < distance; ++i) {
        out[i] = from[i];
    }
    uint done = distance;
    uint low = words[0];
    for (; done + 4u <= length; done += 4u) {
        const uint high = words[1];
        *words++ = low >> 8u * distance | high << (32u - 8u * distance);
        low = high;
    }
    for (; done < length; ++done) {
        out[done] = out[done + distance];
    }
}

// `out` is `misalignment` bytes after the start of a word.
inline void j2k_encode_ht_code_block_impl(
    device const int *coefficients,
    device uchar *out,
    uint misalignment,
    J2kHtEncodeParams params,
    device const ushort *vlc_table0,
    device const ushort *vlc_table1,
    device J2kHtEncodeStatus *status
) {
    J2kHteResult r;
    const uint passes = params.target_coding_passes;
    const bool supported = params.width != 0u && params.width <= J2K_HTE_MAX_WIDTH &&
        params.height != 0u && params.height <= J2K_HT_MAX_SAMPLES &&
        params.total_bitplanes != 0u && params.total_bitplanes <= J2K_HT_MAX_BITPLANES &&
        params.cleanup_bitplane < params.total_bitplanes &&
        passes != 0u && passes <= 3u && (passes == 1u || params.cleanup_bitplane != 0u) &&
        j2k_ht_sample_count(params) <= J2K_HT_MAX_SAMPLES &&
        params.output_capacity >= j2k_ht_output_size(params);
    if (supported) {
        const uint distance = -misalignment & 3u;
        device uint *words = (device uint *)(out + distance);
        const uint count = (params.output_capacity - distance) / 4u;
        if (passes == 1u) {
            r = j2k_hte_encode<false>(coefficients, words, count, params, vlc_table0, vlc_table1);
        } else {
            r = j2k_hte_encode<true>(coefficients, words, count, params, vlc_table0, vlc_table1);
        }
        if (distance != 0u && r.cleanup != 0u) {
            j2k_hte_move_down(out, words, distance, r.cleanup + r.sig_prop + r.mag_ref);
        }
    } else {
        r = J2kHteResult{J2K_ENCODE_STATUS_UNSUPPORTED, 1u, 0u, 0u, 0u};
    }
    const bool failed = r.code != J2K_ENCODE_STATUS_OK;
    const bool coded = r.cleanup != 0u;
    status->code = r.code;
    status->detail = r.detail;
    status->data_len = r.cleanup + r.sig_prop + r.mag_ref;
    status->num_coding_passes = coded ? passes : 0u;
    status->num_zero_bitplanes = failed ? 0u : params.total_bitplanes - (coded ? params.cleanup_bitplane + 1u : 0u);
    status->cleanup_length = r.cleanup;
    status->sigprop_length = r.sig_prop;
    status->magref_length = r.mag_ref;
}

struct J2kHtEncodeBatchJob {
    uint coefficient_offset;
    uint output_offset;
    uint width;
    uint height;
    uint total_bitplanes;
    uint cleanup_bitplane;
    uint target_coding_passes;
    uint output_capacity;
};

kernel void j2k_encode_ht_code_block(
    device const int *coefficients [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant J2kHtEncodeParams &params [[buffer(2)]],
    device const ushort *vlc_table0 [[buffer(3)]],
    device const ushort *vlc_table1 [[buffer(4)]],
    device const uchar *uvlc_table [[buffer(5)]],
    device J2kHtEncodeStatus *status [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) {
        return;
    }
    j2k_encode_ht_code_block_impl(coefficients, out, 0u, params, vlc_table0, vlc_table1, status);
}

kernel void j2k_encode_ht_code_blocks(
    device const int *coefficients [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    device const J2kHtEncodeBatchJob *jobs [[buffer(2)]],
    device const ushort *vlc_table0 [[buffer(3)]],
    device const ushort *vlc_table1 [[buffer(4)]],
    device const uchar *uvlc_table [[buffer(5)]],
    device J2kHtEncodeStatus *statuses [[buffer(6)]],
    constant uint &job_count [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= job_count) {
        return;
    }
    const J2kHtEncodeBatchJob job = jobs[gid];
    J2kHtEncodeParams params;
    params.width = job.width;
    params.height = job.height;
    params.total_bitplanes = job.total_bitplanes;
    params.cleanup_bitplane = job.cleanup_bitplane;
    params.target_coding_passes = job.target_coding_passes;
    params.output_capacity = job.output_capacity;
    j2k_encode_ht_code_block_impl(
        coefficients + job.coefficient_offset,
        out + job.output_offset,
        job.output_offset & 3u,
        params,
        vlc_table0,
        vlc_table1,
        statuses + gid
    );
}
