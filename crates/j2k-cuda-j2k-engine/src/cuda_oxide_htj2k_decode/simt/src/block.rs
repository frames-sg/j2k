// SPDX-License-Identifier: MIT OR Apache-2.0

//! The HT block decoder (Rec. ITU-T T.814, clause 7) for one thread per code block.
//!
//! It goes over all quads of a block in up to three steps:
//!
//! 1. [`decode_symbols`] reads the MEL and VLC bit-streams and stores a word for each quad;
//! 2. `decode_refinement` reads the segment of the `SigProp` and `MagRef` passes, whose bits depend
//!    on nothing but the significance of samples, and adds them to these words;
//! 3. `decode_samples` reads the `MagSgn` bit-stream and turns the words into samples.
//!
//! For blocks with only a cleanup pass, the second and third step can be done by another kernel.
//! Otherwise the words need no memory of their own: the word of a quad is where one of its
//! samples goes.
//!
//! Word of a quad, where a set has four bits for its samples in the order of the standard (top
//! left, bottom left, top right, bottom right):
//!
//! - from bit 0, the entry of the VLC table: length of the codeword (3 bits), `u_off` (1), and three
//!   sets: significance, EMB^1 and EMB^k;
//! - from bit 16, `u_q`, with `kappa_q` included in the first row of quads, where it is always 1;
//! - from bit 24, a set: the bit of `MagRef` for samples that are significant after the cleanup
//!   pass, and for others whether `SigProp` makes them significant;
//! - from bit 28, a set: the signs of samples that `SigProp` makes significant.
//!
//! In memory, the first two parts are two `u16`.

use super::{
    cleanup_scup, simt_const_ptr_at, simt_load, simt_mut_ptr_at, simt_store, store_status,
    J2kHtCleanupParams, J2kHtStatus, HT_MAX_WIDTH, HT_STATUS_FAIL,
};

const SIGNIFICANT: u32 = 4;
const EMB_1: u32 = 8;
const EMB_K: u32 = 12;
const U: u32 = 16;
const REFINED: u32 = 24;
const NEW_SIGN: u32 = 28;

/// The value of a decoded word: sign in bit 31, magnitude below it with the first of `planes`
/// (1 to 31) bit-planes in bit 30. Bits below the last bit-plane are dropped.
#[inline(always)]
pub(crate) fn signed_sample(word: u32, planes: u32) -> i32 {
    let magnitude = ((word & 0x7fff_ffff) >> (31 - planes)).cast_signed();
    // All ones for a negative sample: then this is the two's complement of the magnitude.
    let sign = word.cast_signed() >> 31;
    (magnitude ^ sign) - sign
}

/// 7.3.8 for significant sample `sample` of a quad with table entry `entry`, whose `m_n` bits
/// (1 to 32) are the lowest of `bits`. `p` is the bit-plane of the cleanup pass.
///
/// The first result is the word of the sample, with a half of the last bit-plane. A magnitude that is
/// one bit-plane too large reaches the sign. The second result is `2 * magnitude - 1`, whose
/// highest bit gives the exponent.
#[inline(always)]
pub(crate) fn mag_sgn_value(bits: u32, m_n: u32, entry: u32, sample: u32, p: u32) -> (u32, u32) {
    let known = (entry >> (EMB_1 + sample)) & 1;
    let mask = (2_u32 << (m_n - 1)).wrapping_sub(1);
    // The sign is in bit 0, and above it the magnitude less 1. With 32 bits none is known.
    let value = (bits & mask) | known.wrapping_shl(m_n);
    let word = value << 31 | ((value >> 1) + 1) << p | (1 << p) >> 1;
    (word, value | 1)
}

#[inline(always)]
fn low_bits(value: u32, count: u32) -> u32 {
    value & ((1 << count) - 1)
}

// ---- Byte-streams

/// Bytes of a segment. The words between are aligned in memory, and the bytes before and after
/// them are read when it is opened. Nothing outside of the segment is read.
#[derive(Clone, Copy)]
struct Bytes {
    words: *const u32,
    count: u32,
    /// Up to three bytes, the first one lowest, and zeros above them.
    low: u32,
    low_count: u32,
    high: u32,
    high_count: u32,
}

#[inline(always)]
fn some_bytes(bytes: *const u8, first: u32, count: u32) -> u32 {
    let mut word = 0;
    let mut i = 0;
    while i < count {
        word |= u32::from(simt_load(bytes, (first + i) as usize)) << (8 * i);
        i += 1;
    }
    word
}

#[inline(always)]
fn open(bytes: *const u8, length: u32) -> Bytes {
    let to_alignment = (bytes as usize as u32).wrapping_neg() & 3;
    let low_count = to_alignment.min(length);
    let high_count = (length - low_count) & 3;
    Bytes {
        words: simt_const_ptr_at(bytes, low_count as usize).cast(),
        count: (length - low_count) / 4,
        low: some_bytes(bytes, 0, low_count),
        low_count,
        high: some_bytes(bytes, length - high_count, high_count),
        high_count,
    }
}

impl Bytes {
    /// Word `at` of a segment that is read forward, the first byte lowest. `end` is what comes after
    /// the whole words, and `after` everything after that.
    #[inline(always)]
    fn forward(self, at: u32, end: u32, after: u32) -> u32 {
        if at < self.count {
            simt_load(self.words, at as usize)
        } else if at == self.count {
            end
        } else {
            after
        }
    }

    /// Word `at` of a segment that is read backward, the byte that is read first lowest. There are
    /// zeros after the end.
    #[inline(always)]
    fn backward(self, at: u32) -> u32 {
        if at < self.count {
            simt_load(self.words, (self.count - 1 - at) as usize).swap_bytes()
        } else if at == self.count {
            swap_some(self.low, self.low_count)
        } else {
            0
        }
    }
}

/// The first `count` bytes of a word, 0 to 3, in reverse order.
#[inline(always)]
fn swap_some(word: u32, count: u32) -> u32 {
    word.swap_bytes() >> 8 >> (24 - 8 * count)
}

/// Drops the stuffed bits of four bytes in a byte-stream, the first one lowest. They are the top
/// bits of the bytes that `stuffed` has a bit for. Returns what is left and the number of its
/// bits.
#[inline(always)]
fn drop_bits(bytes: u32, stuffed: u32) -> (u32, u32) {
    // In the first and in the third byte: the rest of each half moves down.
    let tops = stuffed & 0x0080_0080;
    let moved = (tops << 9).wrapping_sub(tops);
    let halves = (bytes & !moved) | ((bytes >> 1) & moved);
    // What is left above the bits of a half goes away, and the second half closes up.
    let low = 16 - (stuffed & 0xffff).count_ones();
    let high = 16 - (stuffed >> 16).count_ones();
    (
        low_bits(halves, low) | low_bits(halves >> 16, high) << low,
        low + high,
    )
}

/// Bytes of 0xFF, as the top bit of each.
#[inline(always)]
fn full_bytes(bytes: u32) -> u32 {
    bytes & ((bytes & 0x7f7f_7f7f) + 0x0101_0101) & 0x8080_8080
}

/// The bits of four bytes, their number, and what the next call needs for its last argument, which is
/// 0 at the start.
type Unstuffed = (u32, u32, u32);

/// Forward byte-streams of 7.1.2 and 7.1.5: the top bit after a byte of 0xFF is stuffed.
#[inline(always)]
fn unstuff_forward(bytes: u32, after_full: u32) -> Unstuffed {
    let full = full_bytes(bytes);
    let (bits, count) = drop_bits(bytes, full << 8 | after_full);
    (bits, count, full >> 24)
}

/// The MEL byte-stream of 7.1.3, which begins at the top of each byte.
///
/// The first bit after a byte of 0xFF is stuffed. Here the bit before it is dropped instead, which
/// is a 1, and the stuffed bit is made a 1. That is the same, and makes it a case for `drop_bits`.
#[inline(always)]
fn unstuff_mel(bytes: u32, after_full: u32) -> Unstuffed {
    let full = full_bytes(bytes);
    let reading_order = bytes.swap_bytes().reverse_bits();
    let (bits, count) = drop_bits(reading_order | full << 1 | after_full, full);
    (bits, count, full >> 31)
}

/// Backward byte-streams of 7.1.4 and 7.1.6, with the bytes in reading order: the top bit is
/// stuffed if the other bits are ones and the byte before is greater than 0x8F. Returns the bits and
/// their number.
#[inline(always)]
fn unstuff_backward(bytes: u32, before: u32) -> (u32, u32) {
    let previous = bytes << 8 | before;
    let stuffed = ((bytes & 0x7f7f_7f7f) + 0x0101_0101)
        & ((previous & 0x7f7f_7f7f) + 0x7070_7070)
        & previous
        & 0x8080_8080;
    drop_bits(bytes, stuffed)
}

// ---- Bit-streams

/// The next bits of a bit-stream, the first one lowest, with zeros after them.
#[derive(Clone, Copy)]
struct Window {
    bits: u64,
    count: u32,
}

impl Window {
    /// Whether 32 bits can be added.
    #[inline(always)]
    fn has_room(self) -> bool {
        self.count <= 32
    }

    #[inline(always)]
    fn append(&mut self, bits: u32, count: u32) {
        self.bits |= u64::from(bits) << self.count;
        self.count += count;
    }

    /// Takes up to 32 bits away.
    #[inline(always)]
    fn skip(&mut self, count: u32) {
        self.bits >>= count;
        self.count -= count;
    }
}

/// The bits of the first bytes of a segment that is read forward, and what the next word needs for its
/// last argument.
#[inline(always)]
fn first_window<const MEL: bool>(b: Bytes) -> (Window, u32) {
    // They go to the top of a word, because it matters what the last of them is.
    let free = 32 - 8 * b.low_count;
    let bytes = (u64::from(b.low) << free) as u32;
    let (bits, count, after_full) = if MEL {
        unstuff_mel(bytes, 0)
    } else {
        unstuff_forward(bytes, 0)
    };
    let window = Window {
        bits: u64::from(bits) >> free,
        count: count - free,
    };
    (window, after_full)
}

// ---- Step 1

#[derive(Clone, Copy)]
struct Vlc {
    window: Window,
    /// Number of the next word of the byte-stream.
    at: u32,
    /// The byte that was read last.
    before: u32,
}

impl Vlc {
    /// Afterwards there are more than 32 bits, or at least 28. That is always enough for a pair of
    /// quads: it takes up to 30, but not if these are the bits that four bytes with four stuffed
    /// ones have.
    #[inline(always)]
    fn refill(&mut self, bytes: Bytes) {
        if self.window.has_room() {
            let word = bytes.backward(self.at);
            let (bits, count) = unstuff_backward(word, self.before);
            self.window.append(bits, count);
            self.before = word >> 24;
            self.at += 1;
        }
    }
}

#[derive(Clone, Copy)]
struct Mel {
    window: Window,
    /// Number of the next word of the byte-stream.
    at: u32,
    after_full: u32,
    /// The last bytes, and ones after them.
    end: u32,
    /// `MEL_k` as so many ones, and one more.
    state: u32,
    /// The next symbols, the first one lowest. After them so many symbols 0, and then a 1 if `one` is
    /// 1.
    symbols: u32,
    count: u32,
    zeros: u32,
    one: u32,
}

impl Mel {
    #[inline(always)]
    fn refill(&mut self, bytes: Bytes) {
        if self.window.has_room() {
            let word = bytes.forward(self.at, self.end, u32::MAX);
            let (bits, count, after_full) = unstuff_mel(word, self.after_full);
            self.window.append(bits, count);
            self.after_full = after_full;
            self.at += 1;
        }
    }

    /// Reads events of 7.3.3 until at least `wanted` symbols are there, 32 at most.
    #[inline(always)]
    fn fill(&mut self, bytes: Bytes, wanted: u32) {
        // Where the event that was read last ends, without its 1.
        let mut end = self.count + self.zeros;
        let mut one = self.one;
        self.symbols ^= one << (end & 31);
        while end + one < wanted {
            self.refill(bytes);
            // Table 2: MEL_E goes up at these states.
            let e = (self.state & 0x1a48).count_ones();
            // A bit 1 for a whole run, or a bit 0 and the length of the run.
            let whole = 1 << e;
            let run = ((self.window.bits as u32).reverse_bits() >> (31 - e)).min(whole);
            end += one + run;
            if run == whole {
                one = 0;
                self.state = (self.state * 2 + 1).min(0x1fff);
                self.window.skip(1);
            } else {
                one = 1;
                self.state = self.state >> 1 | 1;
                self.window.skip(1 + e);
            }
            self.symbols ^= one << (end & 31);
        }
        if end < 32 {
            self.count = end + one;
            self.zeros = 0;
            self.one = 0;
        } else {
            // What has been put in for `one` is taken out again.
            self.symbols ^= one << (end & 31);
            self.count = 32;
            self.zeros = end - 32;
            self.one = one;
        }
    }

    /// The next symbol if `wanted` is 1, and 0 if it is 0.
    #[inline(always)]
    fn take(&mut self, wanted: u32) -> u32 {
        let symbol = self.symbols & wanted;
        self.symbols >>= wanted;
        self.count -= wanted;
        symbol
    }
}

/// Finds VLC and MEL in the last `scup` bytes of a cleanup segment. Both read the same bytes, MEL
/// forward and VLC backward.
#[inline(always)]
fn open_symbols(data: *const u8, cleanup_length: u32, scup: u32) -> (Bytes, Vlc, Mel) {
    // The last twelve bits are the length, and count as ones.
    let last = u32::from(simt_load(data, (cleanup_length - 2) as usize)) | 0x0f;
    let begin = simt_const_ptr_at(data, (cleanup_length - scup) as usize);
    let bytes = open(begin, scup - 2);

    // initVLC. If the first three bits are ones, the one after them is stuffed. It should be 0. If it
    // is not, it stays where the next bit goes, and that one becomes a 1.
    let mut vlc = Vlc {
        window: Window {
            bits: u64::from(last >> 4),
            count: if last & 0x70 == 0x70 { 3 } else { 4 },
        },
        at: 0,
        before: last,
    };
    if bytes.high_count != 0 {
        let word = swap_some(bytes.high, bytes.high_count);
        let (bits, count) = unstuff_backward(word, last);
        vlc.window.append(bits, count - (32 - 8 * bytes.high_count));
        vlc.before = bytes.high & 0xff;
    }

    let (window, after_full) = first_window::<true>(bytes);
    let mel = Mel {
        window,
        at: 0,
        after_full,
        end: bytes.high | (0xffff_ff00 | last) << (8 * bytes.high_count),
        state: 1,
        symbols: 0,
        count: 0,
        zeros: 0,
        one: 0,
    };
    (bytes, vlc, mel)
}

/// The tables in the layout of `ht_tables.rs`.
#[derive(Clone, Copy)]
pub(crate) struct Tables {
    pub(crate) vlc0: *const u16,
    pub(crate) vlc1: *const u16,
    pub(crate) uvlc0: *const u16,
    pub(crate) uvlc1: *const u16,
}

/// Quads in a word of [`Line`].
const LINE_QUADS: u32 = 16;

/// What contexts need from the row of quads above: for each quad, whether the sample above its left
/// half or the one to the left of that is significant. A word has 16 quads, in its even bits.
type Line = [u32; (HT_MAX_WIDTH / 2 / LINE_QUADS + 1) as usize];

/// A quad's context times 128, from whether one of the two samples to the left is
/// significant. For rows after the first one, `near` has the bits of `Line` from this quad on.
#[inline(always)]
fn context<const FIRST: bool>(left: u32, near: u32) -> u32 {
    if FIRST {
        (left << 2 & 0x380) | (left << 3 & 0x80)
    } else {
        (near & 5) << 7 | if left & 0xc0 != 0 { 0x100 } else { 0 }
    }
}

/// Decodes a row of quads, and stores their words `STEP` apart. If the last pair of quads has only
/// one in the block, the table entry of the other one is 0, and its word is only stored if `STEP` is 1.
#[inline(always)]
fn decode_symbol_row<const FIRST: bool, const STEP: u32>(
    bytes: Bytes,
    vlc: &mut Vlc,
    mel: &mut Mel,
    line: &mut Line,
    words: *mut u32,
    quads: u32,
    table: *const u16,
    residuals: *const u16,
) {
    let mut left = 0;
    let mut carry = 0;
    let mut near = line[0];
    let mut chunk = 0;
    while chunk * LINE_QUADS < quads {
        let next = line[(chunk + 1) as usize];
        // Each quad can take a symbol, and in the first row each pair one more. But quads with a
        // significant sample above them never do.
        mel.fill(
            bytes,
            if FIRST {
                24
            } else {
                (!(near | near >> 2) & 0x5555_5555).count_ones()
            },
        );
        let end = quads.min((chunk + 1) * LINE_QUADS);
        let mut now = 0;
        let mut place = 0;
        let mut q = chunk * LINE_QUADS;
        while q < end {
            let second = q + 1 < quads;
            vlc.refill(bytes);
            let window = vlc.window.bits as u32;

            // 7.3.5: a quad with context 0 has a symbol, which is 0 if no sample is significant.
            let c = context::<FIRST>(left, near);
            let wanted = u32::from(c == 0);
            let mut entry0 = 0;
            if mel.take(wanted) == wanted {
                entry0 = u32::from(simt_load(table, (c | window & 0x7f) as usize));
            }
            let mut used = entry0 & 7;

            let c = context::<FIRST>(entry0, near >> 2);
            let mut entry1 = 0;
            if second {
                let wanted = u32::from(c == 0);
                if mel.take(wanted) == wanted {
                    entry1 = u32::from(simt_load(table, (c | window >> used & 0x7f) as usize));
                }
            }
            used += entry1 & 7;
            left = entry1;
            near = near >> 4 | next << 28;

            let columns = (entry0 & 0xa0) >> 5 | (entry1 & 0xa0) >> 3 | carry;
            now |= columns << place;
            carry = columns >> 4;
            place += 4;

            // 7.3.6. In the first row there is a symbol for a pair with two residuals.
            let mut index = (entry0 & 8) << 3 | (entry1 & 8) << 4;
            if FIRST && index == 192 && mel.take(1) == 1 {
                index = 256;
            }
            let bits = window >> used;
            let entry = u32::from(simt_load(residuals, (index | bits & 63) as usize));
            let prefixes = entry & 7;
            let suffixes = entry >> 3 & 15;
            let suffix0 = entry >> 7 & 7;
            let bits = bits >> prefixes;
            // A suffix from 28 up would have an extension. It is not read, because U_q is out of
            // range in any case.
            let kappa = u32::from(FIRST);
            let u0 = kappa + (entry >> 10 & 7) + low_bits(bits, suffix0);
            let u1 = kappa + (entry >> 13) + low_bits(bits >> suffix0, suffixes - suffix0);
            vlc.window.skip(used + prefixes + suffixes);

            simt_store(words, (q * STEP) as usize, entry0 | u0 << U);
            if second || STEP == 1 {
                simt_store(words, ((q + 1) * STEP) as usize, entry1 | u1 << U);
            }
            q += 2;
        }
        line[chunk as usize] = now;
        near = next;
        chunk += 1;
        // After 16 quads, the bit after them has no room in this word.
        if place == 32 {
            line[chunk as usize] = carry;
        } else {
            line[chunk as usize - 1] = now | carry << place;
        }
    }
}

/// Step 1: a word for each quad of a cleanup segment of `cleanup_length` bytes, whose MEL and VLC part
/// has `scup`. Rows of quads are `row_stride` words apart in `words`, and quads `STEP` words.
///
/// Whether `U_q` is in range is not looked at here.
#[inline(always)]
pub(crate) fn decode_symbols<const STEP: u32>(
    data: *const u8,
    cleanup_length: u32,
    scup: u32,
    words: *mut u32,
    row_stride: u32,
    width: u32,
    height: u32,
    tables: Tables,
) {
    let (bytes, mut vlc, mut mel) = open_symbols(data, cleanup_length, scup);
    let quads = width.div_ceil(2);
    let rows = height.div_ceil(2);
    let mut line: Line = [0; (HT_MAX_WIDTH / 2 / LINE_QUADS + 1) as usize];
    decode_symbol_row::<true, STEP>(
        bytes,
        &mut vlc,
        &mut mel,
        &mut line,
        words,
        quads,
        tables.vlc0,
        tables.uvlc0,
    );
    let mut row = 1;
    while row < rows {
        let words = simt_mut_ptr_at(words, (row * row_stride) as usize);
        decode_symbol_row::<false, STEP>(
            bytes,
            &mut vlc,
            &mut mel,
            &mut line,
            words,
            quads,
            tables.vlc1,
            tables.uvlc1,
        );
        row += 1;
    }
}

// ---- Step 2

/// The bit-stream of `SigProp`, or of `MagRef` if `BACKWARD`. There are zeros after its end.
#[derive(Clone, Copy)]
struct Refinement<const BACKWARD: bool> {
    window: Window,
    /// Number of the next word of the byte-stream.
    at: u32,
    /// For the next byte: the last argument of `unstuff_forward`, or the byte before it.
    state: u32,
}

impl<const BACKWARD: bool> Refinement<BACKWARD> {
    #[inline(always)]
    fn open(b: Bytes) -> Self {
        if !BACKWARD {
            let (window, state) = first_window::<false>(b);
            return Self {
                window,
                at: 0,
                state,
            };
        }
        // 7.1.6 begins as if there had been a byte of 0xFF.
        let (bits, count) = unstuff_backward(swap_some(b.high, b.high_count), 0xff);
        Self {
            window: Window {
                bits: u64::from(bits),
                count: count - (32 - 8 * b.high_count),
            },
            at: 0,
            state: if b.high_count != 0 {
                b.high & 0xff
            } else {
                0xff
            },
        }
    }

    /// Afterwards there are at least 28 bits.
    #[inline(always)]
    fn refill(&mut self, bytes: Bytes) {
        if self.window.has_room() {
            if BACKWARD {
                let word = bytes.backward(self.at);
                let (bits, count) = unstuff_backward(word, self.state);
                self.window.append(bits, count);
                self.state = word >> 24;
            } else {
                let word = bytes.forward(self.at, bytes.high, 0);
                let (bits, count, state) = unstuff_forward(word, self.state);
                self.window.append(bits, count);
                self.state = state;
            }
            self.at += 1;
        }
    }

    /// Takes a bit for each of up to 16 samples in `set`, and puts it in its place.
    #[inline(always)]
    fn take(&mut self, set: u32) -> u32 {
        let next = self.window.bits as u32;
        let mut taken = 0;
        let mut bits = 0;
        let mut left = set;
        while left != 0 {
            let lowest = left & left.wrapping_neg();
            if next >> taken & 1 != 0 {
                bits |= lowest;
            }
            taken += 1;
            left ^= lowest;
        }
        self.window.skip(taken);
        bits
    }
}

/// The words of the quads of a block.
#[derive(Clone, Copy)]
struct Quads {
    words: *mut u32,
    row_stride: u32,
    rows: u32,
    quads: u32,
}

impl Quads {
    /// The word of a quad, or 0 if there is none.
    #[inline(always)]
    fn get(self, row: u32, quad: u32) -> u32 {
        if row < self.rows && quad < self.quads {
            simt_load(
                self.words.cast_const(),
                (row * self.row_stride + 2 * quad) as usize,
            )
        } else {
            0
        }
    }
}

/// Eight columns of a stripe, in words with four bits for each, the top line lowest.
#[derive(Clone, Copy)]
struct Columns {
    /// Samples that are significant after the cleanup pass.
    significant: u32,
    /// Those that are so or have a significant sample above or below them. In the stripe above,
    /// `SigProp` counts as well.
    vertical: u32,
}

/// The place in a word of `Columns` for a set of a quad, two bits in each of its two columns.
#[inline(always)]
fn set_to_columns(set: u32) -> u32 {
    (set & 3) | (set & 12) << 2
}

#[inline(always)]
fn columns_to_set(columns: u32) -> u32 {
    (columns & 3) | (columns >> 2 & 12)
}

/// The columns of four quads from `quad` on. The stripe begins with row `row` of quads.
#[inline(always)]
fn load_columns(quads: Quads, row: u32, quad: u32, causal: bool) -> Columns {
    let mut significant = 0;
    let mut around = 0;
    let mut i = 0;
    while i < 4 {
        let q = quad + i;
        let top = quads.get(row, q) >> SIGNIFICANT & 15;
        let bottom = quads.get(row + 1, q) >> SIGNIFICANT & 15;
        let set = set_to_columns(top) | set_to_columns(bottom) << 2;
        significant |= set << (8 * i);

        let above = quads.get(row.wrapping_sub(1), q);
        let last_line = (above >> SIGNIFICANT | above >> REFINED) >> 1 & 5;
        let below = if causal { 0 } else { quads.get(row + 2, q) };
        let first_line = below >> SIGNIFICANT & 5;
        around |= (set_to_columns(last_line) | set_to_columns(first_line) << 3) << (8 * i);
        i += 1;
    }
    let lines = (significant << 1 & 0xeeee_eeee) | (significant >> 1 & 0x7777_7777);
    Columns {
        significant,
        vertical: significant | around | lines,
    }
}

/// Step 2: 7.4 and 7.5. Adds the bits of a refinement segment to the words of quads.
///
/// Samples outside of the block that fill up quads count as neighbours in `SigProp`, but are not coded
/// there. In `MagRef` they have bits.
#[inline(always)]
fn decode_refinement(
    segment: *const u8,
    length: u32,
    quads: Quads,
    params: J2kHtCleanupParams,
    mag_ref: bool,
) {
    let bytes = open(segment, length);
    let mut sig_prop = Refinement::<false>::open(bytes);
    let mut refined = Refinement::<true>::open(bytes);
    let causal = params.stripe_causal != 0;

    let mut row = 0;
    while row < quads.rows {
        let lines = (params.height - 2 * row).min(4);
        let mut before = 0;
        let mut here = load_columns(quads, row, 0, causal);
        let mut added = 0;
        let mut quad = 0;
        while quad < quads.quads {
            let next = load_columns(quads, row, quad + 4, causal);
            // Samples of the block that are not significant, and those of them with a neighbour that is.
            let columns = (params.width - 2 * quad).min(8);
            let inside = (u32::MAX >> (32 - 4 * columns)) & (0x1111_1111 * ((1 << lines) - 1));
            let open = !here.significant & inside;
            let near = here.vertical
                | here.vertical << 4
                | here.vertical >> 4
                | before >> 28
                | next.vertical << 28;
            let coded = near & open;

            let mut news = 0;
            let mut signs = 0;
            let mut magnitudes = 0;
            let mut first = 0;
            while first < 32 {
                // Four columns, first the magnitudes of all samples, and then the signs.
                sig_prop.refill(bytes);
                let mut column = first;
                while column < first + 16 {
                    added = propagate(&mut sig_prop, coded >> column, open >> column & 15, added);
                    news |= added << column;
                    column += 4;
                }
                sig_prop.refill(bytes);
                signs |= sig_prop.take(news >> first & 0xffff) << first;
                if mag_ref {
                    refined.refill(bytes);
                    magnitudes |= refined.take(here.significant >> first & 0xffff) << first;
                }
                first += 16;
            }

            store_columns(quads, row, quad, news | magnitudes, signs);
            before = here.vertical;
            here = next;
            quad += 4;
        }
        row += 2;
    }
}

/// The magnitude bits of `SigProp` for a column. `coded` has the samples with a neighbour that is
/// significant, `open` the insignificant ones, and `left` the samples that just became significant in
/// the column to the left. Returns those that become significant.
#[inline(always)]
fn propagate(sig_prop: &mut Refinement<false>, coded: u32, open: u32, left: u32) -> u32 {
    let mut coded = (coded | left | left << 1 | left >> 1) & open;
    let next = sig_prop.window.bits as u32;
    let mut taken = 0;
    let mut added = 0;
    let mut line = 0;
    while line < 4 {
        let one = coded >> line & 1;
        let bit = next >> taken & one;
        taken += one;
        added |= bit << line;
        coded |= bit << (line + 1) & open;
        line += 1;
    }
    sig_prop.window.skip(taken);
    added
}

#[inline(always)]
fn store_columns(quads: Quads, row: u32, quad: u32, bits: u32, signs: u32) {
    let mut lower = 0;
    while lower < 2 && row + lower < quads.rows {
        let mut i = 0;
        while i < 4 && quad + i < quads.quads {
            let at = 8 * i + 2 * lower;
            let index = ((row + lower) * quads.row_stride + 2 * (quad + i)) as usize;
            let word = simt_load(quads.words.cast_const(), index)
                | columns_to_set(bits >> at) << REFINED
                | columns_to_set(signs >> at) << NEW_SIGN;
            simt_store(quads.words, index, word);
            i += 1;
        }
        lower += 1;
    }
}

// ---- Step 3

/// The `MagSgn` bit-stream. There are ones after its end.
#[derive(Clone, Copy)]
struct MagSgn {
    bytes: Bytes,
    /// The last bytes, and ones after them.
    end: u32,
    window: Window,
    at: u32,
    after_full: u32,
}

impl MagSgn {
    #[inline(always)]
    fn open(data: *const u8, length: u32) -> Self {
        let bytes = open(data, length);
        let (window, after_full) = first_window::<false>(bytes);
        Self {
            bytes,
            end: bytes.high | u32::MAX << (8 * bytes.high_count),
            window,
            at: 0,
            after_full,
        }
    }

    /// Takes the next `count` bits, 1 to 32. There can be anything above them.
    #[inline(always)]
    fn take(&mut self, count: u32) -> u32 {
        while self.window.count < count {
            let word = self.bytes.forward(self.at, self.end, u32::MAX);
            let (bits, added, after_full) = unstuff_forward(word, self.after_full);
            self.window.append(bits, added);
            self.after_full = after_full;
            self.at += 1;
        }
        let bits = self.window.bits as u32;
        self.window.skip(count);
        bits
    }
}

/// What refinement passes make of the word of a sample. `significant` is about the cleanup pass, and
/// `half` is the bit-plane below that pass, as a number.
#[inline(always)]
fn refine(value: u32, entry: u32, sample: u32, significant: bool, half: u32, mag_ref: bool) -> u32 {
    let bit = entry >> (REFINED + sample) & 1;
    let quarter = half >> 1;
    if significant {
        if mag_ref {
            // The half is there already, and is a 1.
            (if bit != 0 { value } else { value ^ half }) | quarter
        } else {
            value
        }
    } else if bit != 0 {
        (entry >> (NEW_SIGN + sample)) << 31 | half | quarter
    } else {
        0
    }
}

/// Step 3: turns the words of quads into samples. `mag_ref` is only of interest if `refined`.
///
/// Returns 0, or the detail for the status if `U_q` is out of range somewhere.
#[inline(always)]
fn decode_samples(
    data: *const u8,
    length: u32,
    quads: Quads,
    params: J2kHtCleanupParams,
    refined: bool,
    mag_ref: bool,
) -> u32 {
    let mut mag_sgn = MagSgn::open(data, length);
    let p = 30 - params.missing_msbs;
    let half = (1 << p) >> 1;
    let stride = params.output_stride;
    // For each quad, 2 * magnitude - 1 for the sample above its left half and the one to the left of
    // that, combined, and one more after the last quad.
    let mut above = [0_u32; (HT_MAX_WIDTH / 2 + 1) as usize];
    let mut row = 0;
    while row < quads.rows {
        let y = 2 * row;
        let line = simt_mut_ptr_at(quads.words, (y * stride) as usize);
        let mut near = above[0];
        let mut left = 0;
        let mut quad = 0;
        while quad < quads.quads {
            let x = 2 * quad;
            let entry = simt_load(line.cast_const(), x as usize);
            let next = above[(quad + 1) as usize];
            let mut bound = entry >> U & 63;
            if row != 0 {
                // 7.3.7: the largest exponent less 1 is the position of the highest bit of all four.
                let set = entry >> SIGNIFICANT & 15;
                bound += if set & set.wrapping_sub(1) != 0 {
                    31 - (near | next | 2).leading_zeros()
                } else {
                    1
                };
            }
            near = next;
            if bound > params.missing_msbs + 2 {
                return if row == 0 { 13 } else { 14 };
            }

            let mut combined = left;
            left = 0;
            let mut sample = 0;
            // Samples to the right of the block have no bits, and count for nothing here.
            let samples = if x + 1 < params.width { 4 } else { 2 };
            while sample < samples {
                let significant = entry >> (SIGNIFICANT + sample) & 1 != 0;
                let mut value = 0;
                if significant {
                    let m_n = bound - (entry >> (EMB_K + sample) & 1);
                    let bits = mag_sgn.take(m_n);
                    let exponent_bits;
                    (value, exponent_bits) = mag_sgn_value(bits, m_n, entry, sample, p);
                    if sample == 1 {
                        combined |= exponent_bits;
                    } else if sample == 3 {
                        left = exponent_bits;
                    }
                }
                if refined {
                    value = refine(value, entry, sample, significant, half, mag_ref);
                }
                let lower = sample & 1;
                if y + lower < params.height {
                    simt_store(line, (lower * stride + x + sample / 2) as usize, value);
                }
                sample += 1;
            }
            above[quad as usize] = combined;
            quad += 1;
        }
        above[quad as usize] = left;
        row += 1;
    }
    0
}

/// Decodes all passes of a block. `decoded_data` gets words with the sign on top, the first
/// bit-plane below it, and a half of the last bit-plane that was decoded.
#[inline(always)]
pub(crate) fn decode_block(
    coded_data: *const u8,
    decoded_data: *mut u32,
    params: J2kHtCleanupParams,
    tables: Tables,
    status: *mut J2kHtStatus,
) {
    let scup = cleanup_scup(coded_data, params, status, false, false);
    if scup == 0 {
        return;
    }
    let quads = Quads {
        words: simt_mut_ptr_at(decoded_data, params.output_offset as usize),
        row_stride: 2 * params.output_stride,
        rows: params.height.div_ceil(2),
        quads: params.width.div_ceil(2),
    };
    let length = params.cleanup_length;
    decode_symbols::<2>(
        coded_data,
        length,
        scup,
        quads.words,
        quads.row_stride,
        params.width,
        params.height,
        tables,
    );
    let refined = params.number_of_coding_passes > 1
        && params.refinement_length != 0
        && params.missing_msbs < 29;
    let mag_ref = params.number_of_coding_passes > 2;
    if refined {
        let segment = simt_const_ptr_at(coded_data, length as usize);
        decode_refinement(segment, params.refinement_length, quads, params, mag_ref);
    }
    let detail = decode_samples(coded_data, length - scup, quads, params, refined, mag_ref);
    if detail != 0 {
        store_status(status, HT_STATUS_FAIL, detail);
    }
}
