// SPDX-License-Identifier: MIT OR Apache-2.0

//! The HTJ2K block encoder: ITU-T T.814 (06/2019), Annex F. One thread encodes one code block.
//!
//! Clause, figure, table and formula numbers are those of T.814. The Metal version is
//! `ht_encode.metal`. It has the same design, but there the threads of a group wait for each other
//! at every branch. Here a thread is alone, so that a branch which leaves out work is welcome.

use super::{
    leading_zeros32, load_i32, load_u16, load_u8, max_u32, min_u32, pack_compact_assembly_lengths,
    set_status, set_status_with_segments, simt_const_ptr_at, simt_load, simt_mut_ptr_at,
    simt_store, store_u8, unsigned_magnitude, J2kHtEncodeParams, J2kHtEncodeStatus,
    ENCODE_STATUS_FAIL, ENCODE_STATUS_OK, ENCODE_STATUS_UNSUPPORTED, HT_MAX_BITPLANES,
    HT_MAX_CODEBLOCK_SAMPLES, HT_MAX_CODEBLOCK_WIDTH, HT_MEL_OFFSET, HT_MEL_SIZE, HT_MS_SIZE,
    HT_VLC_OFFSET, HT_VLC_SIZE,
};

/// Where the VLC byte-stream begins. It is read backward from there.
const VLC_END: u32 = HT_VLC_OFFSET + HT_VLC_SIZE;
/// Room for one bit for each column, at the end of the output.
const COLUMN_BITS_SIZE: u32 = HT_MAX_CODEBLOCK_WIDTH / 8;

/// `length` bits from bit `at` on.
#[inline(always)]
fn field(value: u32, at: u32, length: u32) -> u32 {
    (value >> at) & ((1 << length) - 1)
}

/// The number of bits up to the highest one that is set.
#[inline(always)]
fn bit_length(value: u32) -> u32 {
    32 - leading_zeros32(value)
}

#[inline(always)]
fn is_word_aligned(ptr: *const u8) -> bool {
    (ptr as usize) & 3 == 0
}

/// Four bytes, the first one lowest. There is no rule for where a block has its output.
#[inline(always)]
fn load_word(ptr: *const u8, at: u32) -> u32 {
    let ptr = simt_const_ptr_at(ptr, at as usize);
    if is_word_aligned(ptr) {
        simt_load(ptr as *const u32, 0)
    } else {
        u32::from(load_u8(ptr, 0))
            | u32::from(load_u8(ptr, 1)) << 8
            | u32::from(load_u8(ptr, 2)) << 16
            | u32::from(load_u8(ptr, 3)) << 24
    }
}

#[inline(always)]
fn store_word(ptr: *mut u8, at: u32, word: u32) {
    let ptr = simt_mut_ptr_at(ptr, at as usize);
    if is_word_aligned(ptr) {
        simt_store(ptr as *mut u32, 0, word);
    } else {
        store_u8(ptr, 0, word as u8);
        store_u8(ptr, 1, (word >> 8) as u8);
        store_u8(ptr, 2, (word >> 16) as u8);
        store_u8(ptr, 3, (word >> 24) as u8);
    }
}

/// Moves bytes to a place that is not behind them.
#[inline(always)]
fn move_down(out: *mut u8, to: u32, from: u32, length: u32) {
    let mut done = 0;
    while done + 4 <= length {
        store_word(out, to + done, load_word(out, from + done));
        done += 4;
    }
    while done < length {
        store_u8(out, to + done, load_u8(out, from + done));
        done += 1;
    }
}

/// A byte-stream with stuffed bits (F.4).
///
/// Bits collect in a register and go to memory 32 at a time. Only then it matters which bytes they
/// make, and few words need a stuffed bit at all.
#[derive(Clone, Copy)]
struct Stream {
    /// The first bit is the lowest one.
    bits: u64,
    /// Less than 32, except on the way.
    count: u32,
    /// Bytes that have been written, or would have been if there was room for them.
    length: u32,
    /// Whether the last byte written has an influence on the next one: it was 0xFF, or above 0x8F in
    /// a stream that is read backward.
    guarded: bool,
}

/// The space for a stream: for one that is read backward, `start` is the lower end.
#[derive(Clone, Copy)]
struct Room {
    out: *mut u8,
    start: u32,
    size: u32,
}

/// The bits of a word that have to be stuffed ones: the top of each byte that follows 0xFF. In a
/// stream that is read backward it is the top of each byte with seven bits set that follows one
/// above 0x8F.
#[inline(always)]
fn gaps<const BACKWARD: bool>(word: u32, guarded: bool) -> u32 {
    let low = word & 0x7F7F_7F7F;
    let ends = low + 0x0101_0101;
    let before = if guarded { 0x80 } else { 0 };
    if BACKWARD {
        let high = (low + 0x7070_7070) & word & 0x8080_8080;
        ((high << 8) | before) & ends
    } else {
        ((ends & word & 0x8080_8080) << 8) | before
    }
}

/// Writes a word, if there are bits for one.
#[inline(always)]
fn flush<const BACKWARD: bool>(mut s: Stream, room: Room) -> Stream {
    if s.count < 32 {
        return s;
    }
    let mut found = gaps::<BACKWARD>(s.bits as u32, s.guarded);
    while found != 0 {
        // The lowest one. It moves what is above it, which changes the bytes there.
        let done = found ^ (found - 1);
        let above = !u64::from(done >> 1);
        s.bits += s.bits & above;
        s.count += 1;
        found = gaps::<BACKWARD>(s.bits as u32, false) & !done;
    }
    let word = s.bits as u32;
    if s.length + 4 <= room.size {
        if BACKWARD {
            let swapped =
                (word >> 24) | ((word >> 8) & 0xFF00) | ((word << 8) & 0xFF_0000) | (word << 24);
            store_word(room.out, room.start + room.size - s.length - 4, swapped);
        } else {
            store_word(room.out, room.start + s.length, word);
        }
    }
    s.length += 4;
    s.guarded = word >= if BACKWARD { 0x9000_0000 } else { 0xFF00_0000 };
    s.bits >>= 32;
    s.count -= 32;
    s
}

/// Appends up to 30 bits. Together with 31 that wait and two stuffed ones they fit into 64.
#[inline(always)]
fn put<const BACKWARD: bool>(mut s: Stream, room: Room, value: u32, length: u32) -> Stream {
    s.bits |= u64::from(value) << s.count;
    s.count += length;
    flush::<BACKWARD>(s, room)
}

#[inline(always)]
fn put_byte<const BACKWARD: bool>(mut s: Stream, room: Room, byte: u32) -> Stream {
    if s.length < room.size {
        let at = if BACKWARD {
            room.size - 1 - s.length
        } else {
            s.length
        };
        store_u8(room.out, room.start + at, byte as u8);
    }
    s.length += 1;
    s
}

/// How many bits the next byte takes.
#[inline(always)]
fn next_byte_bits<const BACKWARD: bool>(s: Stream) -> u32 {
    if s.guarded && (!BACKWARD || s.bits & 0x7F == 0x7F) {
        7
    } else {
        8
    }
}

/// Writes the whole bytes that are left.
#[inline(always)]
fn put_whole_bytes<const BACKWARD: bool>(mut s: Stream, room: Room) -> Stream {
    let mut most = next_byte_bits::<BACKWARD>(s);
    while s.count >= most {
        let byte = field(s.bits as u32, 0, most);
        s = put_byte::<BACKWARD>(s, room, byte);
        s.guarded = byte > if BACKWARD { 0x8F } else { 0xFE };
        s.bits >>= most;
        s.count -= most;
        most = next_byte_bits::<BACKWARD>(s);
    }
    s
}

/// The MEL coder with its byte-stream (F.3 and F.4).
#[derive(Clone, Copy)]
struct Mel {
    /// Bits that do not make a byte yet, the first one highest.
    bits: u32,
    count: u32,
    length: u32,
    /// Whether the last byte is 0xFF.
    guarded: bool,
    /// `MEL_k` and `MEL_run`.
    k: u32,
    run: u32,
}

/// Table 2.
#[inline(always)]
fn mel_exponent(k: u32) -> u32 {
    let (row, at) = if k < 8 {
        (0x2211_1000, k)
    } else {
        (0x5_4332, k - 8)
    };
    field(row, 4 * at, 3)
}

/// emitMELBit for up to six bits.
#[inline(always)]
fn put_mel(mut m: Mel, room: Room, value: u32, length: u32) -> Mel {
    m.bits = (m.bits << length) | value;
    m.count += length;
    let most = if m.guarded { 7 } else { 8 };
    if m.count >= most {
        m.count -= most;
        let byte = m.bits >> m.count;
        if m.length < room.size {
            store_u8(room.out, room.start + m.length, byte as u8);
        }
        m.length += 1;
        m.guarded = byte == 0xFF;
        m.bits = field(m.bits, 0, m.count);
    }
    m
}

/// encodeMEL
#[inline(always)]
fn code_symbol(mut m: Mel, room: Room, symbol: bool) -> Mel {
    let e = mel_exponent(m.k);
    if symbol {
        m = put_mel(m, room, m.run, 1 + e);
        m.run = 0;
        m.k = max_u32(m.k, 1) - 1;
    } else {
        m.run += 1;
        if m.run >> e != 0 {
            m = put_mel(m, room, 1, 1);
            m.run = 0;
            m.k = min_u32(m.k + 1, 12);
        }
    }
    m
}

/// The state of the cleanup pass.
#[derive(Clone, Copy)]
struct Coder {
    mag_sgn: Stream,
    vlc: Stream,
    mel: Mel,
    /// The largest magnitude so far.
    largest: u32,
    /// What the next quad takes from the one to its left: a part of the context.
    left: u32,
    /// The larger magnitude of the two columns before the next quad and in it, in the line above.
    above: u32,
}

#[derive(Clone, Copy)]
struct Rooms {
    mag_sgn: Room,
    mel: Room,
    vlc: Room,
}

/// Two lines, and the line above them.
#[derive(Clone, Copy)]
struct Lines {
    above: *const i32,
    top: *const i32,
    width: u32,
    stride: u32,
    has_bottom: bool,
    /// The bit-plane that is coded.
    plane: u32,
}

/// The two samples in a column of a quad. Samples outside of the block are 0.
#[derive(Clone, Copy)]
struct Column {
    top: i32,
    bottom: i32,
    /// The magnitude in the line above, but one column further to the right.
    above: u32,
}

/// The columns of two quads.
#[derive(Clone, Copy)]
struct Pair(Column, Column, Column, Column);

/// Loads a column. `INSIDE` if it is known that the block has it.
#[inline(always)]
fn load_column<const FIRST_ROW: bool, const INSIDE: bool>(lines: Lines, x: u32) -> Column {
    let mut column = Column {
        top: 0,
        bottom: 0,
        above: 0,
    };
    if INSIDE || x < lines.width {
        column.top = load_i32(lines.top, x);
        if lines.has_bottom {
            column.bottom = load_i32(lines.top, lines.stride + x);
        }
        if !FIRST_ROW && x + 1 < lines.width {
            column.above = unsigned_magnitude(load_i32(lines.above, x + 1));
        }
    }
    column
}

#[inline(always)]
fn load_pair<const FIRST_ROW: bool>(lines: Lines, x: u32) -> Pair {
    if x + 4 <= lines.width {
        Pair(
            load_column::<FIRST_ROW, true>(lines, x),
            load_column::<FIRST_ROW, true>(lines, x + 1),
            load_column::<FIRST_ROW, true>(lines, x + 2),
            load_column::<FIRST_ROW, true>(lines, x + 3),
        )
    } else {
        Pair(
            load_column::<FIRST_ROW, false>(lines, x),
            load_column::<FIRST_ROW, false>(lines, x + 1),
            load_column::<FIRST_ROW, false>(lines, x + 2),
            load_column::<FIRST_ROW, false>(lines, x + 3),
        )
    }
}

/// What is known about a quad after the table lookup.
#[derive(Clone, Copy)]
struct Quad {
    /// Magnitudes in the bit-planes that are coded, in the order of Figure 2.
    m: (u32, u32, u32, u32),
    /// How many of the first one, two, three and four samples are significant, a byte each from the
    /// lowest one on. The upper half of the lowest byte is rho.
    counts: u32,
    /// `U_q` and `u_q`
    bound: u32,
    residual: u32,
    /// The codeword from bit 8 on, its length from bit 4 on, and the known bits of the EMB pattern.
    entry: u32,
}

/// Codes the MEL symbol of the quad in two columns and looks up its codeword.
#[inline(always)]
fn begin_quad<const FIRST_ROW: bool>(
    mut s: Coder,
    rooms: Rooms,
    table: *const u16,
    plane: u32,
    left: Column,
    right: Column,
) -> (Coder, Quad) {
    let all = (
        unsigned_magnitude(left.top),
        unsigned_magnitude(left.bottom),
        unsigned_magnitude(right.top),
        unsigned_magnitude(right.bottom),
    );
    let largest = max_u32(max_u32(all.0, all.1), max_u32(all.2, all.3));
    s.largest = max_u32(s.largest, largest);
    let m = (
        all.0 >> plane,
        all.1 >> plane,
        all.2 >> plane,
        all.3 >> plane,
    );
    let largest = largest >> plane;
    let counts = (if m.0 != 0 { 0x0101_0111 } else { 0 })
        + (if m.1 != 0 { 0x0101_0120 } else { 0 })
        + (if m.2 != 0 { 0x0101_0040 } else { 0 })
        + (if m.3 != 0 { 0x0100_0080 } else { 0 });
    let rho = field(counts, 4, 4);

    let mut context = s.left;
    let mut near = 0;
    if FIRST_ROW {
        // Formula (1)
        s.left = (rho >> 1) | (rho & 1);
    } else {
        // Formula (2)
        let after = max_u32(left.above, right.above);
        near = max_u32(s.above, after) >> plane;
        context |= u32::from(s.above >> plane != 0) | (u32::from(after >> plane != 0) << 2);
        s.above = after;
        s.left = if rho > 3 { 2 } else { 0 };
    }
    if context == 0 {
        s.mel = code_symbol(s.mel, rooms.mel, rho != 0);
    }

    let mut quad = Quad {
        m,
        counts,
        bound: 1,
        residual: 0,
        entry: 0,
    };
    let mut pattern = 0;
    if rho != 0 {
        // Formula (5). For a magnitude m > 1 the exponent less 1 is the number of bits of m - 1.
        let several = counts >= 0x0200_0000;
        let predictor = if !FIRST_ROW && several && near > 2 {
            bit_length(near - 1)
        } else {
            1
        };
        // Formula (F.2)
        quad.bound = max_u32(1 + bit_length(largest - 1), predictor);
        quad.residual = quad.bound - predictor;
        if quad.residual != 0 {
            // The EMB pattern: the samples with the largest exponent.
            let limit = (1 << ((quad.bound - 1) & 31)) >> 1;
            pattern = u32::from(m.0 > limit)
                | (u32::from(m.1 > limit) << 1)
                | (u32::from(m.2 > limit) << 2)
                | (u32::from(m.3 > limit) << 3);
        }
    }
    // The first entry stands for a quad without a codeword.
    let index = (context << 8) | (rho << 4) | pattern;
    if index != 0 {
        quad.entry = u32::from(load_u16(table, index));
    }
    (s, quad)
}

/// The MagSgn value of a sample, without the top bit if it is known.
#[inline(always)]
fn mag_sgn_value(m: u32, sample: i32, is_known: bool, top_bit: u32) -> u32 {
    if m == 0 {
        return 0;
    }
    let value = (m - 1).wrapping_mul(2) | u32::from(sample < 0);
    if is_known {
        value & (top_bit - 1)
    } else {
        value
    }
}

/// Codes the MagSgn fields of a quad.
#[inline(always)]
fn end_quad(mut s: Stream, room: Room, quad: Quad, left: Column, right: Column) -> Stream {
    if quad.counts == 0 {
        return s;
    }
    let known = quad.entry & 15;
    let top_bit = 1 << ((quad.bound - 1) & 31);
    let v = (
        mag_sgn_value(quad.m.0, left.top, known & 1 != 0, top_bit),
        mag_sgn_value(quad.m.1, left.bottom, known & 2 != 0, top_bit),
        mag_sgn_value(quad.m.2, right.top, known & 4 != 0, top_bit),
        mag_sgn_value(quad.m.3, right.bottom, known & 8 != 0, top_bit),
    );
    // The number of bits in the first one, two, three and four fields, a byte each: `U_q` for each
    // significant sample, less the known bits. The products first put the four bits into four
    // bytes and then add them up.
    let known_sums = ((known * 0x20_4081) & 0x0101_0101).wrapping_mul(0x0101_0101);
    let ends = (quad.bound.wrapping_mul(quad.counts & 0x0707_0701)).wrapping_sub(known_sums);
    let end = (ends & 31, field(ends, 8, 8), field(ends, 16, 8), ends >> 24);
    if end.3 <= 30 {
        let value = v.0 | (v.1 << end.0) | (v.2 << (end.1 & 31)) | (v.3 << (end.2 & 31));
        return put::<false>(s, room, value, end.3);
    }
    if quad.bound <= 15 {
        s = put::<false>(s, room, v.0 | (v.1 << end.0), end.1);
        let third = end.2 - end.1;
        return put::<false>(s, room, v.2 | (v.3 << (third & 31)), end.3 - end.1);
    }
    let first = field(ends, 0, 8);
    s = put_wide(s, room, v.0, first);
    s = put_wide(s, room, v.1, end.1.wrapping_sub(first));
    s = put_wide(s, room, v.2, end.2.wrapping_sub(end.1));
    put_wide(s, room, v.3, end.3.wrapping_sub(end.2))
}

/// Appends up to 32 bits.
#[inline(always)]
fn put_wide(mut s: Stream, room: Room, value: u32, length: u32) -> Stream {
    let first = min_u32(length, 16);
    s = put::<false>(s, room, value & 0xFFFF, first);
    put::<false>(s, room, value >> 16, length - first)
}

/// Prefix and suffix of a residual (Table 3), and their lengths. There are no extensions, because a
/// residual is less than 32 here.
#[derive(Clone, Copy)]
struct ResidualCode {
    prefix: u32,
    prefix_length: u32,
    suffix: u32,
    suffix_length: u32,
}

#[inline(always)]
fn residual_code(u: u32) -> ResidualCode {
    let (prefix, suffix, suffix_length) = if u < 3 {
        (u, 0, 0)
    } else if u < 5 {
        (4, u - 3, 1)
    } else {
        (0, u - 5, 5)
    };
    ResidualCode {
        prefix,
        prefix_length: min_u32(u, 3),
        suffix,
        suffix_length,
    }
}

/// Codes a pair of quads. `second` says whether the block has the second one.
#[inline(always)]
fn code_pair<const FIRST_ROW: bool>(
    mut s: Coder,
    rooms: Rooms,
    table: *const u16,
    plane: u32,
    pair: Pair,
    second: bool,
) -> Coder {
    let (c0, c1, c2, c3) = (pair.0, pair.1, pair.2, pair.3);
    // Both lookups come first, so that they are under way together.
    let (after, quad_1) = begin_quad::<FIRST_ROW>(s, rooms, table, plane, c0, c1);
    s = after;
    let mut quad_2 = Quad {
        m: (0, 0, 0, 0),
        counts: 0,
        bound: 1,
        residual: 0,
        entry: 0,
    };
    if second {
        let (after, quad) = begin_quad::<FIRST_ROW>(s, rooms, table, plane, c2, c3);
        s = after;
        quad_2 = quad;
    }
    s.mag_sgn = end_quad(s.mag_sgn, rooms.mag_sgn, quad_1, c0, c1);
    s.mag_sgn = end_quad(s.mag_sgn, rooms.mag_sgn, quad_2, c2, c3);

    // Figure 4: both codewords, then the prefixes and the suffixes of the residuals.
    let mut length = field(quad_1.entry, 4, 4);
    let mut bits = quad_1.entry >> 8;
    bits |= (quad_2.entry >> 8) << length;
    length += field(quad_2.entry, 4, 4);
    let (mut u1, mut u2) = (quad_1.residual, quad_2.residual);
    if u1 | u2 != 0 {
        let mut short_second = false;
        if FIRST_ROW && u1 != 0 && u2 != 0 {
            // One more symbol tells which code there is (7.3.6).
            let both = min_u32(u1, u2) > 2;
            s.mel = code_symbol(s.mel, rooms.mel, both);
            if both {
                u1 -= 2;
                u2 -= 2;
            }
            short_second = !both && u1 > 2;
        }
        let code_1 = residual_code(u1);
        let mut code_2 = residual_code(u2);
        if short_second {
            code_2.prefix = u2 - 1;
            code_2.prefix_length = 1;
        }
        bits |= code_1.prefix << length;
        length += code_1.prefix_length;
        bits |= code_2.prefix << length;
        length += code_2.prefix_length;
        bits |= code_1.suffix << length;
        length += code_1.suffix_length;
        bits |= code_2.suffix << length;
        length += code_2.suffix_length;
    }
    s.vlc = put::<true>(s.vlc, rooms.vlc, bits, length);
    s
}

/// Codes a row of quads.
#[inline(always)]
fn code_row<const FIRST_ROW: bool>(
    mut s: Coder,
    rooms: Rooms,
    table: *const u16,
    lines: Lines,
) -> Coder {
    s.left = 0;
    s.above = if FIRST_ROW {
        0
    } else {
        unsigned_magnitude(load_i32(lines.above, 0))
    };
    // Each pair is coded while the samples of the next one are on their way.
    let mut next = load_pair::<FIRST_ROW>(lines, 0);
    let mut x = 0;
    while x < lines.width {
        let pair = next;
        let second = x + 2 < lines.width;
        x += 4;
        if x < lines.width {
            next = load_pair::<FIRST_ROW>(lines, x);
        }
        s = code_pair::<FIRST_ROW>(s, rooms, table, lines.plane, pair, second);
    }
    s
}

/// termMSPacker. The last byte is not 0xFF.
#[inline(always)]
fn end_mag_sgn(mut s: Stream, room: Room) -> Stream {
    s = put_whole_bytes::<false>(s, room);
    if s.count > 0 {
        let most = if s.guarded { 7 } else { 8 };
        let byte = field(s.bits as u32 | (!0 << s.count), 0, most);
        if byte != 0xFF {
            s = put_byte::<false>(s, room, byte);
        }
    } else if s.guarded {
        s.length -= 1;
    }
    s
}

/// termMEL and termMELandVLCPackers. Both can share a byte, but not the one with the low bits of
/// Scup.
#[inline(always)]
fn end_mel_and_vlc(mut m: Mel, mut vlc: Stream, rooms: Rooms) -> (Mel, Stream) {
    if m.run > 0 {
        m = put_mel(m, rooms.mel, 1, 1);
    }
    vlc = put_whole_bytes::<true>(vlc, rooms.vlc);
    let empty = (if m.guarded { 7 } else { 8 }) - m.count;
    let mel_byte = m.bits << empty;
    // This includes a stuffed bit.
    let mel_mask = (0xFF << empty) & 0xFF;
    let vlc_byte = vlc.bits as u32;
    let vlc_mask = (1 << vlc.count) - 1;
    if mel_mask | vlc_mask != 0 {
        let both = mel_byte | vlc_byte;
        let agree = ((both ^ mel_byte) & mel_mask) | ((both ^ vlc_byte) & vlc_mask) == 0;
        let shared = agree && both != 0xFF && vlc.length > 1;
        if m.length < rooms.mel.size {
            let byte = if shared { both } else { mel_byte };
            store_u8(rooms.mel.out, rooms.mel.start + m.length, byte as u8);
        }
        m.length += 1;
        if !shared {
            vlc = put_byte::<true>(vlc, rooms.vlc, vlc_byte);
        }
    }
    (m, vlc)
}

/// Four columns of a stripe, which the refinement passes code together. A column has four bits, the
/// top line lowest.
#[derive(Clone, Copy)]
struct Group {
    significant: u32,
    /// The bit-plane below the one of the cleanup pass.
    next: u32,
    negative: u32,
    /// Samples that are significant or have a significant neighbour above or below.
    vertical: u32,
}

/// The part of a block that has a stripe and the line below it.
#[derive(Clone, Copy)]
struct Stripe {
    samples: *const i32,
    width: u32,
    stride: u32,
    /// Lines of the block from here on.
    lines: u32,
    /// The bit-plane of the cleanup pass.
    plane: u32,
}

/// Loads the columns from `x` on. `above` has a bit for each one: whether the sample above the stripe
/// is significant after `SigProp`.
#[inline(always)]
fn load_group(stripe: Stripe, x: u32, above: u32) -> Group {
    let mut g = Group {
        significant: 0,
        next: 0,
        negative: 0,
        vertical: 0,
    };
    let columns = min_u32(stripe.width - x, 4);
    let lines = min_u32(stripe.lines, 4);
    let mut line = 0;
    while line < lines {
        let mut column = 0;
        while column < columns {
            let sample = load_i32(stripe.samples, line * stripe.stride + x + column);
            let bits = unsigned_magnitude(sample) >> (stripe.plane - 1);
            let bit = 1 << (4 * column + line);
            g.significant |= if bits > 1 { bit } else { 0 };
            g.next |= if bits & 1 != 0 { bit } else { 0 };
            g.negative |= if sample < 0 { bit } else { 0 };
            column += 1;
        }
        line += 1;
    }
    // One bit for each column, moved to the lowest line.
    g.vertical = (above | (above << 3) | (above << 6) | (above << 9)) & 0x1111;
    if stripe.lines > 4 {
        let mut column = 0;
        while column < columns {
            let sample = load_i32(stripe.samples, 4 * stripe.stride + x + column);
            if unsigned_magnitude(sample) >> stripe.plane != 0 {
                g.vertical |= 8 << (4 * column);
            }
            column += 1;
        }
    }
    g.vertical |= g.significant | ((g.significant << 1) & 0xEEEE) | ((g.significant >> 1) & 0x7777);
    g
}

/// Moves the bits of `value` under `mask` together at the lower end, and counts them. Both have 16
/// bits.
#[inline(always)]
fn gather(value: u32, mask: u32) -> (u32, u32) {
    let mut value = value & mask;
    // In pairs: down by one if the lower bit is not wanted.
    let mut moved = value & 0xAAAA & !(mask << 1);
    value = (value ^ moved) | (moved >> 1);
    let mut count = mask - ((mask >> 1) & 0x5555);
    // In sets of four: the upper pair goes down by two less what the lower one has.
    let mut few = (!count >> 1) & 0x1111;
    moved = value & (few * 12);
    value = (value ^ moved) | (moved >> 1);
    few &= !count;
    moved = value & (few * 6);
    value = (value ^ moved) | (moved >> 1);
    count = (count & 0x3333) + ((count >> 2) & 0x3333);
    // For each set of four, how many bits come before it: sums of up to three counts.
    let places = count * 0x1110;
    let last = field(places, 12, 4);
    let bits = (value & 15)
        | (field(value, 4, 4) << field(places, 4, 4))
        | (field(value, 8, 4) << field(places, 8, 4))
        | ((value >> 12) << last);
    (bits, last + (count >> 12))
}

/// `SigProp` and `MagRef` for a stripe (7.4 and 7.5). `column_bits` has the bits for `load_group`, and
/// gets those for the next stripe.
#[inline(always)]
fn refine_stripe(
    mut sig_prop: Stream,
    mut mag_ref: Stream,
    sig_prop_room: Room,
    mag_ref_room: Room,
    stripe: Stripe,
    column_bits: *mut u8,
    with_mag_ref: bool,
) -> (Stream, Stream) {
    let inside_lines = 0x1111 * ((1 << min_u32(stripe.lines, 4)) - 1);
    let mut above_bits = load_word(column_bits, 0);
    let mut new_above_bits = 0;
    let mut here = load_group(stripe, 0, above_bits & 15);
    let mut vertical_before = 0;
    // Neighbours, in the next column, of samples that have become significant.
    let mut fresh = 0;
    let mut x = 0;
    while x < stripe.width {
        let next_x = x + 4;
        let mut after = Group {
            significant: 0,
            next: 0,
            negative: 0,
            vertical: 0,
        };
        above_bits >>= 4;
        if next_x < stripe.width {
            if next_x & 31 == 0 {
                above_bits = load_word(column_bits, next_x / 8);
            }
            after = load_group(stripe, next_x, above_bits & 15);
        }
        let inside = if stripe.width - x < 4 {
            field(inside_lines, 0, 4 * (stripe.width - x))
        } else {
            inside_lines
        };
        let open = inside & !here.significant;
        let near = (here.vertical
            | (here.vertical << 4)
            | (here.vertical >> 4)
            | (vertical_before >> 12)
            | (after.vertical << 12)
            | fresh)
            & open;
        fresh = 0;
        let mut found = 0;
        if near != 0 {
            let ones = here.next & open;
            let mut coded = 0;
            let mut column = 0xF;
            while column < 0x1_0000 {
                // The samples of this column that are coded whatever comes before them in it. Each
                // one that becomes significant makes the one below it coded as well: the carry of
                // the sum runs through all of them.
                let start = (near | fresh) & open & column;
                let run = ones & column;
                let reached = ((((start & run) + run) ^ run) | start) & open & column;
                let new_ones = reached & run;
                coded |= reached;
                found |= new_ones;
                fresh = (new_ones << 3) | (new_ones << 4) | (new_ones << 5);
                column <<= 4;
            }
            // The line below the stripe has the place of the column after the next one.
            fresh = field(fresh, 16, 4);
            // Four columns of magnitude bits, then their signs.
            let (bits, count) = gather(here.next, coded);
            sig_prop = put::<false>(sig_prop, sig_prop_room, bits, count);
            let (bits, count) = gather(here.negative, found);
            sig_prop = put::<false>(sig_prop, sig_prop_room, bits, count);
        }
        if with_mag_ref {
            let (bits, count) = gather(here.next, here.significant);
            mag_ref = put::<true>(mag_ref, mag_ref_room, bits, count);
        }
        let last_line = ((here.significant | found) >> 3) & 0x1111;
        let last_line = (last_line | (last_line >> 3) | (last_line >> 6) | (last_line >> 9)) & 15;
        new_above_bits |= last_line << (x & 31);
        if next_x & 31 == 0 || next_x >= stripe.width {
            store_word(column_bits, x / 32 * 4, new_above_bits);
            new_above_bits = 0;
        }
        vertical_before = here.vertical;
        here = after;
        x = next_x;
    }
    (sig_prop, mag_ref)
}

/// Appends the refinement passes to a cleanup segment of `at` bytes. Returns the lengths of `SigProp`
/// and `MagRef`, or zeros if there is not enough space.
#[inline(always)]
fn refine(
    coefficients: *const i32,
    out: *mut u8,
    params: J2kHtEncodeParams,
    at: u32,
) -> (u32, u32) {
    let with_mag_ref = params.target_coding_passes == 3;
    // MagRef is written from the end of the space on, but for the bits of the columns.
    let end = params.output_capacity - COLUMN_BITS_SIZE;
    if at + 8 > end {
        return (0, 0);
    }
    let column_bits = simt_mut_ptr_at(out, end as usize);
    let mut i = 0;
    while i < COLUMN_BITS_SIZE {
        store_word(column_bits, i, 0);
        i += 4;
    }
    let room = Room {
        out,
        start: at,
        size: end - at,
    };
    let mut sig_prop = Stream {
        bits: 0,
        count: 0,
        length: 0,
        guarded: false,
    };
    // initMRPacker
    let mut mag_ref = Stream {
        guarded: true,
        ..sig_prop
    };
    let mut y = 0;
    while y < params.height {
        let stripe = Stripe {
            samples: simt_const_ptr_at(coefficients, (y * params.coefficient_stride) as usize),
            width: params.width,
            stride: params.coefficient_stride,
            lines: params.height - y,
            plane: params.target_coding_passes - 1,
        };
        (sig_prop, mag_ref) = refine_stripe(
            sig_prop,
            mag_ref,
            room,
            room,
            stripe,
            column_bits,
            with_mag_ref,
        );
        y += 4;
    }
    // termSPPacker, but with at least one byte.
    sig_prop = put_whole_bytes::<false>(sig_prop, room);
    if sig_prop.count > 0 || sig_prop.guarded || sig_prop.length == 0 {
        sig_prop = put_byte::<false>(sig_prop, room, sig_prop.bits as u32);
    }
    if with_mag_ref {
        // Bytes of its own for MagRef, and at least one.
        mag_ref = put_whole_bytes::<true>(mag_ref, room);
        if mag_ref.count > 0 || mag_ref.length == 0 {
            mag_ref = put_byte::<true>(mag_ref, room, mag_ref.bits as u32);
        }
    }
    if sig_prop.length + mag_ref.length > room.size {
        return (0, 0);
    }
    move_down(
        out,
        at + sig_prop.length,
        end - mag_ref.length,
        mag_ref.length,
    );
    (sig_prop.length, mag_ref.length)
}

/// Encodes a block and sets its status.
///
/// With one pass the parts of the cleanup segment stay where they are written, and `reserved2` of
/// the status has the lengths of two of them. With `CLEANUP_ONLY` more passes are refused, and with
/// `FIXED_64` all blocks that do not have 64 by 64 samples without gaps between the lines.
#[inline(always)]
pub(super) fn encode_block<const CLEANUP_ONLY: bool, const FIXED_64: bool>(
    coefficients: *const i32,
    out: *mut u8,
    mut params: J2kHtEncodeParams,
    vlc_table0: *const u16,
    vlc_table1: *const u16,
    status: *mut J2kHtEncodeStatus,
) {
    if FIXED_64 {
        if params.width != 64 || params.height != 64 || params.coefficient_stride != 64 {
            set_status(status, ENCODE_STATUS_UNSUPPORTED, 1, 0, 0, 0);
            return;
        }
        // Now the compiler knows it as well.
        params.width = 64;
        params.height = 64;
        params.coefficient_stride = 64;
    }
    let width = params.width;
    let height = params.height;
    let stride = params.coefficient_stride;
    if width == 0
        || height == 0
        || stride < width
        || width > HT_MAX_CODEBLOCK_WIDTH
        || height > HT_MAX_CODEBLOCK_SAMPLES
        || width * height > HT_MAX_CODEBLOCK_SAMPLES
        || params.total_bitplanes == 0
        || params.total_bitplanes > HT_MAX_BITPLANES
        || params.output_capacity < VLC_END
    {
        set_status(status, ENCODE_STATUS_UNSUPPORTED, 1, 0, 0, 0);
        return;
    }
    let passes = params.target_coding_passes;
    if passes == 0 || passes > 3 || (CLEANUP_ONLY && passes != 1) {
        set_status(status, ENCODE_STATUS_UNSUPPORTED, 5, 0, 0, 0);
        return;
    }

    let rooms = Rooms {
        mag_sgn: Room {
            out,
            start: 0,
            size: HT_MS_SIZE,
        },
        mel: Room {
            out,
            start: HT_MEL_OFFSET,
            size: HT_MEL_SIZE,
        },
        vlc: Room {
            out,
            start: HT_VLC_OFFSET,
            size: HT_VLC_SIZE,
        },
    };
    let empty = Stream {
        bits: 0,
        count: 0,
        length: 0,
        guarded: false,
    };
    // initVLCPacker. After the byte that it writes, the words of VLC are aligned if the output is.
    let vlc = Stream {
        bits: 15,
        count: 4,
        length: 0,
        guarded: true,
    };
    let mut s = Coder {
        mag_sgn: empty,
        vlc: put_byte::<true>(vlc, rooms.vlc, 0xFF),
        mel: Mel {
            bits: 0,
            count: 0,
            length: 0,
            guarded: false,
            k: 0,
            run: 0,
        },
        largest: 0,
        left: 0,
        above: 0,
    };
    let mut lines = Lines {
        above: coefficients,
        top: coefficients,
        width,
        stride,
        has_bottom: height > 1,
        plane: if CLEANUP_ONLY { 0 } else { passes - 1 },
    };
    s = code_row::<true>(s, rooms, vlc_table0, lines);
    let mut y = 2;
    while y < height {
        lines.above = simt_const_ptr_at(coefficients, ((y - 1) * stride) as usize);
        lines.top = simt_const_ptr_at(coefficients, (y * stride) as usize);
        lines.has_bottom = y + 1 < height;
        s = code_row::<false>(s, rooms, vlc_table1, lines);
        y += 2;
    }

    if s.largest == 0 {
        set_status(status, ENCODE_STATUS_OK, 0, 0, 0, params.total_bitplanes);
        return;
    }
    if s.largest >> params.total_bitplanes != 0 {
        set_status(status, ENCODE_STATUS_FAIL, 2, 0, 0, 0);
        return;
    }
    if params.total_bitplanes < passes {
        set_status(status, ENCODE_STATUS_UNSUPPORTED, 5, 0, 0, 0);
        return;
    }
    let mag_sgn_length = end_mag_sgn(s.mag_sgn, rooms.mag_sgn).length;
    let (mel, vlc) = end_mel_and_vlc(s.mel, s.vlc, rooms);
    if mag_sgn_length > HT_MS_SIZE || mel.length > HT_MEL_SIZE || vlc.length > HT_VLC_SIZE {
        set_status(status, ENCODE_STATUS_FAIL, 3, 0, 0, 0);
        return;
    }
    let suffix = mel.length + vlc.length;
    let cleanup = mag_sgn_length + suffix;
    let mut sig_prop = 0;
    let mut mag_ref = 0;
    let mut reserved = pack_compact_assembly_lengths(mel.length, vlc.length);
    if passes != 1 {
        reserved = 0;
        move_down(out, mag_sgn_length, HT_MEL_OFFSET, mel.length);
        move_down(
            out,
            mag_sgn_length + mel.length,
            VLC_END - vlc.length,
            vlc.length,
        );
        // Scup goes to the last twelve bits.
        let before = load_u8(out, cleanup - 2);
        store_u8(out, cleanup - 2, (before & 0xF0) | (suffix & 15) as u8);
        store_u8(out, cleanup - 1, (suffix >> 4) as u8);
        (sig_prop, mag_ref) = refine(coefficients, out, params, cleanup);
        if sig_prop == 0 {
            set_status(status, ENCODE_STATUS_FAIL, 4, 0, 0, 0);
            return;
        }
    }
    set_status_with_segments(
        status,
        ENCODE_STATUS_OK,
        s.largest,
        cleanup + sig_prop + mag_ref,
        passes,
        params.total_bitplanes - passes,
        cleanup,
        sig_prop,
        reserved,
    );
}
