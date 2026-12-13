// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bit-level reader over an entropy-coded JPEG scan. Presents three core
//! operations: `peek_bits(n)` to examine the next up-to-32 bits, `consume_bits(n)`
//! to advance past them, and `read_bits(n)` which combines both. Internally
//! refills a 64-bit accumulator from the scan bytes, inlines `0xFF 0x00`
//! unstuffing (T.81 §F.1.2.3), and stops refilling when it hits a marker.
//!
//! When the reader hits a marker mid-refill, it sets `marker()` to `Some(code)`
//! and leaves the input cursor pointing at the marker's leading `0xFF`. The
//! MCU loop calls [`BitReader::take_marker`] at segment boundaries to observe
//! and consume RST markers; observing a non-RST marker (e.g. EOI) is how the
//! MCU loop detects end-of-scan without a separate length cursor.

use crate::error::{HuffmanFailure, JpegError};

mod terminal;

/// Maximum bits the accumulator can hold. Kept at 64 so a single `u64` is
/// enough; refill replenishes up to 56 bits at a time, leaving 8 bits of head
/// room so a peek of up to 8 bits never needs a refill.
const ACC_BITS: u8 = 64;

/// Refill threshold. Every call that consumes bits ensures `bits >= 56`
/// before returning so the next 16-bit peek can always succeed without a
/// mid-decode refill.
const REFILL_THRESHOLD: u8 = 56;

/// The error of a refill that ran out of scan data.
#[cold]
fn table_exhausted() -> JpegError {
    JpegError::HuffmanDecode {
        mcu: 0,
        reason: HuffmanFailure::TableExhausted,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BitReaderSnapshot {
    pub(crate) pos: usize,
    pub(crate) acc: u64,
    pub(crate) bits: u8,
}

/// Hot loops copy the reader into a local, decode, and write it back so the
/// accumulator stays in registers; `Clone` (not `Copy`) keeps those copies
/// explicit.
#[derive(Clone)]
pub(crate) struct BitReader<'a> {
    bytes: &'a [u8],
    /// Cursor into `bytes`. Always either (a) past the last consumed byte, or
    /// (b) pointing at the leading `0xFF` of a marker the refill paused at.
    pos: usize,
    /// MSB-first bit accumulator. The `bits` most-significant bits contain
    /// the next coded bits. The lower (`64 - bits`) bits are either zero or a
    /// prefix of the not-yet-counted byte at `pos`, preloaded by the bulk
    /// refill; every later refill ORs identical values into those positions.
    acc: u64,
    /// Number of valid bits in `acc`, 0..=64.
    bits: u8,
    /// Synthetic one bits appended for terminal Huffman lookahead since the
    /// last reset. Real bits are always consumed before synthetic ones, so
    /// the unread synthetic count is `min(synthetic_pushed, bits)`. Deriving
    /// it keeps this bookkeeping out of `consume_bits`.
    synthetic_pushed: u8,
    /// Set when refill stopped at a marker. Cleared by [`Self::take_marker`].
    marker: Option<u8>,
    /// Cursor immediately after the observed marker code, including FF fill.
    marker_end: usize,
    /// Pad Huffman lookahead at the end of the input as at a marker, so a
    /// scan cut off before its terminating marker decodes as if EOI followed.
    allow_eof_padding: bool,
}

impl<'a> BitReader<'a> {
    /// Build a reader over an entropy-coded scan. `bytes` must start at the
    /// first entropy byte — i.e. the byte *after* an SOS payload, what
    /// `ParsedHeader.sos_offset` points at.
    ///
    /// The end of `bytes` ends the scan as an EOI marker would: a file with
    /// all its entropy data and no EOI decodes like the same file with one,
    /// and the scan's finish reports `Warning::MissingEoi`.
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self::new_with_eof_padding(bytes, true)
    }

    /// [`Self::new`], with the end of `bytes` ending the scan only when
    /// `allow_eof_padding` is set. Without it, Huffman lookahead that runs
    /// off the end of the input is an error.
    pub(crate) fn new_with_eof_padding(bytes: &'a [u8], allow_eof_padding: bool) -> Self {
        Self {
            bytes,
            pos: 0,
            acc: 0,
            bits: 0,
            synthetic_pushed: 0,
            marker: None,
            marker_end: 0,
            allow_eof_padding,
        }
    }

    /// Ensure at least `n` bits are in the accumulator, refilling as needed.
    /// Returns `HuffmanDecode { TableExhausted }` if the scan is truncated.
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    pub(crate) fn ensure_bits(&mut self, n: u8) -> Result<(), JpegError> {
        if self.has_bits(n) || self.try_refill_bulk(n) {
            return Ok(());
        }
        // A `match`, not `ok_or`: a `Result<Self, _>` temporary would bring
        // back the shared-slot layout the slow path avoids.
        match self.clone().ensure_bits_slow(n) {
            Some(refilled) => {
                *self = refilled;
                Ok(())
            }
            None => Err(table_exhausted()),
        }
    }

    /// Byte-at-a-time refill for windows holding `0xFF`, markers, or the
    /// input tail; `None` when the scan is truncated. Taking and returning the
    /// reader by value keeps callers' local readers from escaping, so their
    /// accumulators stay in registers. The result is an `Option`, not a
    /// `Result`: an error payload sharing the return slot with the reader
    /// makes LLVM split the reader's fields at the error's field boundaries,
    /// and the callers' hot loops then rebuild the slice length and cursor
    /// from pieces kept on the stack.
    #[cold]
    #[inline(never)]
    fn ensure_bits_slow(mut self, n: u8) -> Option<Self> {
        while self.bits < n {
            if !self.refill_one_byte() {
                return None;
            }
        }
        Some(self)
    }

    /// Branch-light refill: when the next eight input bytes contain no `0xFF`
    /// (no stuffing and no marker), OR them in with one big-endian load and
    /// count every whole byte that fits, leaving `bits` in `56..=63`. A window
    /// containing one `FF00` pair is unstuffed in registers; other `0xFF`
    /// windows contribute only their preceding ordinary bytes. Returns
    /// whether the accumulator now contains `needed` bits, leaving it unchanged
    /// when the checked byte-at-a-time path is still needed.
    #[inline(always)]
    fn try_refill_bulk(&mut self, needed: u8) -> bool {
        const ONES: u64 = 0x0101_0101_0101_0101;
        const HIGHS: u64 = 0x8080_8080_8080_8080;
        const LOWS: u64 = 0x7f7f_7f7f_7f7f_7f7f;
        let Some(window) = self
            .bytes
            .get(self.pos..)
            .and_then(|tail| tail.first_chunk::<8>())
        else {
            return false;
        };
        let word = u64::from_be_bytes(*window);
        // Increment only the low seven bits of each byte. No increment can
        // carry into another byte, and its high bit is set exactly for 0x7F.
        // Intersecting with the original high bits therefore finds every FF
        // without the cross-byte false positives of a subtract-based scan.
        let exact = (word & LOWS).wrapping_add(ONES) & word & HIGHS;
        if exact != 0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a u64 leading-zero byte count is in 0..=8"
            )]
            let prefix = (exact.leading_zeros() >> 3) as u8;
            // The terminal path also records the marker for finish_scan.
            // Keep its eager observation unchanged; only defer stuffed data.
            if self.bytes.get(self.pos + usize::from(prefix) + 1) != Some(&0) {
                return false;
            }
            let capacity = (ACC_BITS - 1 - self.bits) >> 3;
            if prefix < 7 && exact & exact.wrapping_sub(1) == 0 && capacity > prefix {
                // A single FF00 pair contributes seven data bytes. Remove its
                // zero byte in registers; no other FF in this window means no
                // marker or second escape can be crossed by this fast refill.
                let head_bits = (prefix + 1) << 3;
                let head_mask = u64::MAX << (ACC_BITS - head_bits);
                let unstuffed = (word & head_mask) | ((word << 8) & !head_mask);
                let added_bits = capacity << 3;
                if self.bits + added_bits >= needed {
                    self.acc |= unstuffed >> self.bits;
                    self.pos += usize::from(capacity) + 1;
                    self.bits += added_bits;
                    return true;
                }
            }
            let whole_bytes = prefix.min(capacity);
            if whole_bytes == 0 {
                return false;
            }
            let added_bits = whole_bytes << 3;
            if self.bits + added_bits < needed {
                return false;
            }
            let prefix_word = word & (u64::MAX << (ACC_BITS - added_bits));
            self.acc |= prefix_word >> self.bits;
            self.pos += usize::from(whole_bytes);
            self.bits += added_bits;
            return true;
        }
        self.acc |= word >> self.bits;
        let whole_bytes = (ACC_BITS - 1 - self.bits) >> 3;
        self.pos += usize::from(whole_bytes);
        self.bits += whole_bytes << 3;
        true
    }

    /// Fill the accumulator to at least `n` bits, padding with `1` bits when
    /// refill pauses at a marker (end of entropy segment). Matches
    /// libjpeg-turbo's `FILL_BIT_BUFFER_SLOW` policy so a trailing short
    /// Huffman code immediately before EOI still decodes; bits over-read past
    /// the true end of the stream are guaranteed to be `1` — any such
    /// over-read yields invalid Huffman codes rather than spurious short-code
    /// matches.
    ///
    /// The end of the input pads the same way unless the reader was built
    /// without EOF padding, which returns `TableExhausted` there. Only `0xFF`
    /// fill bytes left at the end, the start of a marker that was cut off,
    /// count as the end of the input.
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    pub(crate) fn ensure_bits_padded(&mut self, n: u8) -> Result<(), JpegError> {
        if self.has_bits(n) || self.try_refill_bulk(n) {
            return Ok(());
        }
        match self.clone().ensure_bits_padded_slow(n) {
            Some(refilled) => {
                *self = refilled;
                Ok(())
            }
            None => Err(table_exhausted()),
        }
    }

    /// The refill behind [`Self::ensure_bits_padded`]; `None` when the scan
    /// is truncated. An `Option` for the reason given on
    /// [`Self::ensure_bits_slow`].
    #[cold]
    #[inline(never)]
    fn ensure_bits_padded_slow(mut self, n: u8) -> Option<Self> {
        let mut refilled = false;
        while self.bits < n {
            if !self.refill_one_byte() {
                // No byte and no marker: the input is used up, or only the
                // `0xFF` fill bytes of a marker that was cut off remain.
                if self.marker.is_none() && !self.allow_eof_padding {
                    return None;
                }
                while self.bits < n {
                    self.acc |= 1u64 << (ACC_BITS - 1 - self.bits);
                    self.bits += 1;
                    self.synthetic_pushed = self.synthetic_pushed.saturating_add(1);
                }
                return Some(self);
            }
            refilled = true;
        }
        if refilled {
            self.refill_to_threshold();
        }
        Some(self)
    }

    /// Refill one byte of data into the accumulator. Returns `true` if a
    /// byte was added, `false` if the refill paused at a marker or ran out
    /// of input.
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    fn refill_one_byte(&mut self) -> bool {
        if self.marker.is_some() || self.pos >= self.bytes.len() {
            return false;
        }
        let b = self.bytes[self.pos];
        if b == 0xFF {
            let mut code_pos = self.pos + 1;
            while code_pos < self.bytes.len() && self.bytes[code_pos] == 0xff {
                code_pos += 1;
            }
            if code_pos >= self.bytes.len() {
                return false;
            }
            let next = self.bytes[code_pos];
            if next == 0x00 {
                self.push_byte(0xFF);
                self.pos = code_pos + 1;
                true
            } else {
                self.pos = code_pos - 1;
                self.marker = Some(next);
                self.marker_end = code_pos + 1;
                false
            }
        } else {
            self.push_byte(b);
            self.pos += 1;
            true
        }
    }

    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    fn push_byte(&mut self, b: u8) {
        let shift = ACC_BITS - 8 - self.bits;
        self.acc |= u64::from(b) << shift;
        self.bits += 8;
    }

    /// Return the next `n` bits (MSB-first) without advancing. Caller must
    /// have ensured enough bits via `ensure_bits`. `n <= 16` on the hot path
    /// (Huffman codes up to 16 bits).
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the shifted accumulator is masked to the requested at-most-32-bit field"
    )]
    pub(crate) fn peek_bits(&self, n: u8) -> u32 {
        debug_assert!(
            n <= 32 && self.has_bits(n),
            "peek_bits({n}) requires a u32 result and at most {} buffered bits",
            self.bits
        );
        if n == 0 {
            0
        } else {
            (self.acc >> (ACC_BITS - n)) as u32
        }
    }

    /// Whether `n` bits are buffered: the test with which [`Self::ensure_bits`]
    /// and [`Self::ensure_bits_padded`] decide not to refill.
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    pub(crate) fn has_bits(&self, n: u8) -> bool {
        self.bits >= n
    }

    /// Advance past `n` bits previously examined with `peek_bits`.
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    pub(crate) fn consume_bits(&mut self, n: u8) {
        debug_assert!(
            n <= self.bits,
            "consume_bits({n}) with only {} buffered",
            self.bits
        );
        self.acc <<= n;
        self.bits -= n;
    }

    /// Combined peek + consume. Refills as needed.
    #[expect(
        clippy::inline_always,
        reason = "progressive refinement reads single bits per coefficient; an out-of-line call spills the reader"
    )]
    #[inline(always)]
    pub(crate) fn read_bits(&mut self, n: u8) -> Result<u32, JpegError> {
        self.ensure_bits(n)?;
        let v = self.peek_bits(n);
        self.consume_bits(n);
        self.top_up_to_threshold();
        Ok(v)
    }

    /// Read one bit like `read_bits(1)` but without the trailing top-up.
    ///
    /// A top-up loads the fewest bytes that leave at least 56 buffered bits
    /// (or stops at a marker), and it never unloads bytes, so the loaded
    /// frontier after a top-up depends only on the bits consumed so far. A
    /// run of deferred reads followed by one [`Self::finish_deferred_bits`]
    /// therefore leaves the same observable reader state as the same run of
    /// `read_bits(1)` calls. Callers must finish before any Huffman decode,
    /// restart marker, or end-of-scan check.
    #[expect(
        clippy::inline_always,
        reason = "progressive refinement reads single bits per coefficient"
    )]
    #[inline(always)]
    pub(crate) fn read_bit_deferred(&mut self) -> Result<bool, JpegError> {
        self.ensure_bits(1)?;
        let bit = self.peek_bits(1) != 0;
        self.consume_bits(1);
        Ok(bit)
    }

    /// Complete a run of [`Self::read_bit_deferred`] calls.
    #[expect(
        clippy::inline_always,
        reason = "progressive refinement tops up once per run of correction bits"
    )]
    #[inline(always)]
    pub(crate) fn finish_deferred_bits(&mut self) {
        self.top_up_to_threshold();
    }

    /// After consuming bits, top up the accumulator so the next Huffman peek
    /// can always examine 16 bits without further refill.
    fn refill_to_threshold(&mut self) {
        if self.bits < REFILL_THRESHOLD && !self.try_refill_bulk(REFILL_THRESHOLD) {
            while self.bits < REFILL_THRESHOLD && self.refill_one_byte() {}
        }
    }

    /// [`Self::refill_to_threshold`] for hot loops that keep the reader in a
    /// local: the bulk path is inline and the byte-at-a-time path takes the
    /// reader by value, so the local never escapes.
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    fn top_up_to_threshold(&mut self) {
        if self.bits < REFILL_THRESHOLD && !self.try_refill_bulk(REFILL_THRESHOLD) {
            *self = self.clone().top_up_to_threshold_slow();
        }
    }

    #[cold]
    #[inline(never)]
    fn top_up_to_threshold_slow(mut self) -> Self {
        while self.bits < REFILL_THRESHOLD && self.refill_one_byte() {}
        self
    }

    /// Signed-value extension per T.81 §F.2.2.1 ("EXTEND" procedure). `ssss`
    /// is the category — a non-zero value in `1..=15` — and the return is the
    /// signed coefficient value.
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    #[expect(
        clippy::cast_possible_wrap,
        reason = "JPEG receive-extend reads at most 15 bits before converting to signed arithmetic"
    )]
    pub(crate) fn receive_extend(&mut self, ssss: u8) -> Result<i32, JpegError> {
        if ssss == 0 {
            return Ok(0);
        }
        self.ensure_bits(ssss)?;
        let v = self.peek_bits(ssss) as i32;
        self.consume_bits(ssss);
        let threshold = 1i32 << (ssss - 1);
        Ok(if v < threshold {
            v + ((-1i32) << ssss) + 1
        } else {
            v
        })
    }

    /// Consume and return the marker that paused the last refill. Returns
    /// `None` if no marker has been observed. The MCU loop calls this at
    /// restart-interval boundaries to observe `RST0..=RST7` and resume.
    pub(crate) fn take_marker(&mut self) -> Option<u8> {
        let m = self.marker.take()?;
        self.pos = self.marker_end;
        self.marker_end = 0;
        Some(m)
    }

    /// By-value [`Self::consume_restart_marker`] for hot loops that keep the
    /// reader in a local: passing `&mut` to an out-of-line call would force
    /// the whole reader into memory for the entire loop. The reader and the
    /// result come back side by side, not as a `Result<(Self, u8), _>`, for
    /// the reason given on [`Self::ensure_bits_slow`]; callers keep their
    /// reader unchanged on error.
    #[cold]
    #[inline(never)]
    pub(crate) fn restarted(
        mut self,
        expected_rst: u8,
        mcu_at: u32,
        mcu_total: u32,
    ) -> (Self, Result<u8, JpegError>) {
        let next_rst = self.consume_restart_marker(expected_rst, mcu_at, mcu_total);
        (self, next_rst)
    }

    /// Consume the next restart marker and return the following RST index.
    ///
    /// Entropy decoders normally prefetch far enough to observe the marker.
    /// When at most one byte's legal alignment padding remains buffered, one
    /// refill attempt probes the next byte without discarding an `ensure_bits`
    /// error. A missing marker is a scan-position failure rather than a
    /// Huffman-symbol failure, so it retains the caller's MCU coordinates.
    pub(crate) fn consume_restart_marker(
        &mut self,
        expected_rst: u8,
        mcu_at: u32,
        mcu_total: u32,
    ) -> Result<u8, JpegError> {
        if self.marker.is_none() && self.bits <= 7 {
            self.refill_one_byte();
        }
        let marker = self
            .take_marker()
            .ok_or(JpegError::UnexpectedEoi { mcu_at, mcu_total })?;
        let expected = 0xd0 | expected_rst;
        if marker != expected {
            return Err(JpegError::RestartMismatch {
                offset: self.position(),
                expected: expected_rst,
                found: marker,
            });
        }

        self.reset_at_restart();
        Ok((expected_rst + 1) & 0x07)
    }

    /// Current cursor into the input. Used only by diagnostics; not part of
    /// hot-path APIs.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    pub(crate) fn snapshot(&self) -> BitReaderSnapshot {
        let real_bits = self.unread_real_bits();
        let acc = if real_bits == 0 {
            0
        } else {
            self.acc & (u64::MAX << (ACC_BITS - real_bits))
        };
        BitReaderSnapshot {
            pos: self.pos,
            acc,
            bits: real_bits,
        }
    }

    /// Reset the bit accumulator at a restart interval boundary. Called by
    /// the MCU loop after observing an RST marker.
    pub(crate) fn reset_at_restart(&mut self) {
        self.acc = 0;
        self.bits = 0;
        self.synthetic_pushed = 0;
    }

    pub(crate) fn from_snapshot(bytes: &'a [u8], snapshot: BitReaderSnapshot) -> Self {
        Self {
            bytes,
            pos: snapshot.pos,
            acc: snapshot.acc,
            bits: snapshot.bits,
            synthetic_pushed: 0,
            marker: None,
            marker_end: 0,
            allow_eof_padding: true,
        }
    }
}

/// The refill state of a [`BitReader`], copied into locals by a block decoder
/// so its coefficient loop keeps the accumulator in registers.
///
/// A window changes only as the reader itself would: [`Self::refill`] is the
/// reader's own refill for input without `0xFF`, and [`Self::consume`] is
/// [`BitReader::consume_bits`]. Everything else (`0xFF` bytes, markers, the
/// input tail, errors) goes through the reader: the caller writes the window
/// back with [`BitReader::set_window`], calls the reader, and takes a new
/// window.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BitWindow {
    acc: u64,
    bits: u32,
    pos: usize,
}

impl BitWindow {
    /// Whether `n` bits are buffered, as [`BitReader::has_bits`].
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    pub(crate) fn has_bits(&self, n: u32) -> bool {
        self.bits >= n
    }

    /// The next `n` bits, `1..=32`, as [`BitReader::peek_bits`].
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "at most 32 bits remain after the shift"
    )]
    pub(crate) fn peek(&self, n: u32) -> usize {
        (self.acc >> (u32::from(ACC_BITS) - n)) as usize
    }

    /// Advance past `n` buffered bits, as [`BitReader::consume_bits`].
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    pub(crate) fn consume(&mut self, n: u32) {
        self.acc <<= n;
        self.bits -= n;
    }

    /// The `len - skip` bits that follow the next `skip` bits, or zero when
    /// `len <= skip`: at most 15 of them, with `skip <= 16` and `len` no more
    /// than the buffered bits. A value entry that ends past its lookup window
    /// reads its missing magnitude bits this way before it is consumed.
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "at most 15 magnitude bits follow a lookup window"
    )]
    pub(crate) fn bits_after(&self, skip: u32, len: u32) -> i32 {
        debug_assert!(
            skip <= 16 && (1..=self.bits).contains(&len) && len <= skip + MOST_BITS_AFTER
        );
        // The 15 bits after `skip`, cut down to the ones `len` covers: none
        // when the count reaches 15.
        let following = ((self.acc << skip) >> (u32::from(ACC_BITS) - MOST_BITS_AFTER)) as u32;
        (following >> (skip + MOST_BITS_AFTER - len)) as i32
    }

    /// The refill [`BitReader::ensure_bits`] and
    /// [`BitReader::ensure_bits_padded`] perform when the next eight bytes of
    /// `bytes` hold no `0xFF`. Returns `false`, leaving the window unchanged,
    /// for every other input; the caller then refills through the reader.
    /// A window with 56 or more bits has no room for another whole byte.
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a refill adds at most seven bytes"
    )]
    pub(crate) fn refill(&mut self, bytes: &[u8]) -> bool {
        if self.bits >= u32::from(REFILL_THRESHOLD) {
            return false;
        }
        let (acc, pos) = refill_window(self.acc, self.bits, self.pos, bytes);
        // Below 56 buffered bits a refill adds at least one whole byte, so an
        // unchanged cursor means it did not happen.
        let whole_bytes = pos - self.pos;
        self.acc = acc;
        self.pos = pos;
        self.bits += (whole_bytes as u32) << 3;
        whole_bytes != 0
    }
}

/// Most bits [`BitWindow::bits_after`] returns.
const MOST_BITS_AFTER: u32 = 15;

/// [`BitWindow::refill`] on the window's fields: the refilled accumulator and
/// cursor, or both unchanged. A function of its own that takes and returns
/// registers: inlined, its constants and the input slice would compete with
/// the coefficient loop's state for registers.
#[inline(never)]
fn refill_window(acc: u64, bits: u32, pos: usize, bytes: &[u8]) -> (u64, usize) {
    let Some(window) = bytes.get(pos..).and_then(|tail| tail.first_chunk::<8>()) else {
        return (acc, pos);
    };
    let word = u64::from_be_bytes(*window);
    if word_has_ff(word) {
        return (acc, pos);
    }
    let whole_bytes = (u32::from(ACC_BITS) - 1 - bits) >> 3;
    (acc | (word >> bits), pos + whole_bytes as usize)
}

/// Whether any byte of `word` is `0xFF`.
#[expect(
    clippy::inline_always,
    reason = "measured bit-buffer hot path requires cross-helper inlining"
)]
#[inline(always)]
fn word_has_ff(word: u64) -> bool {
    // Increment only the low seven bits of each byte: the carry reaches a
    // byte's high bit exactly for 0x7F, so the intersection with the original
    // high bits is nonzero exactly when a byte is 0xFF.
    let low_sevens = word & 0x7f7f_7f7f_7f7f_7f7f;
    low_sevens.wrapping_add(0x0101_0101_0101_0101) & word & 0x8080_8080_8080_8080 != 0
}

impl BitReader<'_> {
    /// The reader's refill state, for a block decoder's locals.
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    pub(crate) fn window(&self) -> BitWindow {
        BitWindow {
            acc: self.acc,
            bits: u32::from(self.bits),
            pos: self.pos,
        }
    }

    /// Refill `window` to at least `n` bits as [`Self::ensure_bits_padded`]
    /// does, for the inputs [`BitWindow::refill`] leaves to the reader. On
    /// error the reader holds `window` unchanged.
    #[cold]
    #[inline(never)]
    pub(crate) fn refill_window_padded(
        &mut self,
        window: BitWindow,
        n: u8,
    ) -> Result<BitWindow, JpegError> {
        self.set_window(window);
        self.ensure_bits_padded(n)?;
        Ok(self.window())
    }

    /// Everything that decides what the reader does next, with the
    /// accumulator cut to its buffered bits: the bits below them may or may
    /// not be preloaded.
    #[cfg(test)]
    pub(crate) fn state(&self) -> (usize, u64, u8, u8, Option<u8>, usize) {
        let acc = match self.bits {
            0 => 0,
            bits => self.acc & (u64::MAX << (ACC_BITS - bits.min(ACC_BITS))),
        };
        (
            self.pos,
            acc,
            self.bits,
            self.synthetic_pushed,
            self.marker,
            self.marker_end,
        )
    }

    /// Write back a window taken from this reader with [`Self::window`].
    #[expect(
        clippy::inline_always,
        reason = "measured bit-buffer hot path requires cross-helper inlining"
    )]
    #[inline(always)]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a window buffers at most 63 bits"
    )]
    pub(crate) fn set_window(&mut self, window: BitWindow) {
        self.acc = window.acc;
        self.bits = window.bits as u8;
        self.pos = window.pos;
    }
}

// Readers at an arbitrary data position, for entropy checkpoints that must
// not depend on refill read-ahead (cache, persisted and speculative index
// builds). Kept apart from the refill paths.
impl<'a> BitReader<'a> {
    /// Canonical position of the next unread real bit: the raw offset of the
    /// data byte that holds it and the bit's index from that byte's MSB.
    ///
    /// Unlike [`Self::snapshot`], the result does not depend on how far
    /// earlier refills read ahead, so two readers at the same point of the
    /// coded stream always agree. A data `0xFF` starts at the first `0xFF`
    /// of its `FF.. 00` run; a reader parked on a marker reports the
    /// marker's first fill byte. [`Self::from_data_position`] inverts it.
    pub(crate) fn data_position(&self) -> (usize, u8) {
        let mut start = self.pos;
        if self.marker.is_some() {
            // A refill that observed a marker parks on its last 0xFF; the
            // earlier fill bytes belong to the marker, not to the data.
            while start > 0 && self.bytes[start - 1] == 0xFF {
                start -= 1;
            }
        }
        let real_bits = self.unread_real_bits();
        for _ in 0..real_bits.div_ceil(8) {
            start = previous_data_byte(self.bytes, start);
        }
        (start, (8 - real_bits % 8) % 8)
    }

    /// Raw offset just past the data byte that holds the last bit read, or
    /// the reader's start when it read none: where the entropy-coded data
    /// the reader has consumed ends. The rest of a partly read byte is
    /// padding. Like [`Self::data_position`], it doesn't depend on how far
    /// refills read ahead.
    pub(crate) fn data_end(&self) -> usize {
        let (byte, bit) = self.data_position();
        if bit == 0 {
            return byte;
        }
        let mut end = byte + 1;
        if self.bytes.get(byte) == Some(&0xFF) {
            // A data 0xFF is a `FF.. 00` run; the run ends after its 00.
            while self.bytes.get(end) == Some(&0xFF) {
                end += 1;
            }
            end += 1;
        }
        end.min(self.bytes.len())
    }

    /// The input this reader reads.
    pub(crate) const fn input(&self) -> &'a [u8] {
        self.bytes
    }

    /// Reader positioned at a [`Self::data_position`] of `bytes`, or `None`
    /// when `byte`/`bit` cannot name a data bit there (past the end, or a
    /// partly read byte that is not data).
    pub(crate) fn from_data_position(bytes: &'a [u8], byte: usize, bit: u8) -> Option<Self> {
        if bit >= 8 || byte > bytes.len() {
            return None;
        }
        let mut reader = Self::new(bytes);
        reader.pos = byte;
        if bit == 0 {
            return Some(reader);
        }
        let mut next = byte + 1;
        let value = *bytes.get(byte)?;
        if value == 0xFF {
            while bytes.get(next) == Some(&0xFF) {
                next += 1;
            }
            if bytes.get(next) != Some(&0x00) {
                return None;
            }
            next += 1;
        }
        reader.pos = next;
        reader.acc = (u64::from(value) << (ACC_BITS - 8)) << bit;
        reader.bits = 8 - bit;
        Some(reader)
    }
}

/// Raw offset where the data byte ending at `end` starts: one ordinary byte,
/// or a whole `FF.. 00` run, which refill decodes as a single `0xFF`.
fn previous_data_byte(bytes: &[u8], end: usize) -> usize {
    if end >= 2 && bytes[end - 1] == 0x00 && bytes[end - 2] == 0xFF {
        let mut start = end - 2;
        while start > 0 && bytes[start - 1] == 0xFF {
            start -= 1;
        }
        start
    } else {
        end - 1
    }
}

#[cfg(test)]
mod position_tests {
    use super::BitReader;

    /// Readers rebuilt from `data_position` at every bit of a stream with
    /// stuffing, filled stuffing, and a filled terminal marker read the same
    /// bits and report the same position as the reader they came from.
    #[test]
    fn data_position_round_trips_at_every_bit() {
        let data = [
            0x12, 0xFF, 0x00, 0x00, 0x7F, 0xFF, 0xFF, 0x00, 0xA5, 0xFF, 0x00, 0xFF, 0x00, 0x3C,
            0xC3, 0x01, 0xFF, 0xFF, 0xD9,
        ];
        let data_bits = 11 * 8;
        for step in 1..=13u8 {
            let mut reader = BitReader::new(&data);
            let mut consumed = 0;
            while consumed < data_bits {
                let (byte, bit) = reader.data_position();
                let mut rebuilt =
                    BitReader::from_data_position(&data, byte, bit).expect("valid data position");
                assert_eq!(rebuilt.data_position(), (byte, bit), "consumed {consumed}");
                let take = step.min(u8::try_from(data_bits - consumed).unwrap());
                let expected = reader.read_bits(take).unwrap();
                assert_eq!(
                    rebuilt.read_bits(take).unwrap(),
                    expected,
                    "consumed {consumed}"
                );
                assert_eq!(rebuilt.data_position(), reader.data_position());
                consumed += usize::from(take);
            }
            assert_eq!(reader.data_position(), (16, 0));
        }
    }

    #[test]
    fn data_position_rejects_positions_that_are_not_data() {
        let data = [0x12, 0xFF, 0xD9];
        assert!(BitReader::from_data_position(&data, 1, 3).is_none());
        assert!(BitReader::from_data_position(&data, 4, 0).is_none());
        assert!(BitReader::from_data_position(&data, 0, 8).is_none());
        assert!(BitReader::from_data_position(&data, 3, 0).is_some());
    }
}

#[cfg(test)]
mod window_tests {
    use super::tests::next_random;
    use super::*;

    /// Scan bytes with `0xFF` data, stuffing and a terminal marker roughly
    /// every `ff_every` bytes (never when zero).
    fn window_test_bytes(state: &mut u64, len: usize, ff_every: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        while bytes.len() < len {
            let byte = next_random(state).to_le_bytes()[0];
            if byte == 0xFF || (ff_every != 0 && next_random(state).is_multiple_of(ff_every)) {
                if ff_every != 0 {
                    bytes.extend_from_slice(&[0xFF, 0x00]);
                }
            } else {
                bytes.push(byte);
            }
        }
        if ff_every != 0 {
            bytes.extend_from_slice(&[0xFF, 0xD9]);
        }
        bytes
    }

    /// A window that refills where the reader does, and hands every refill
    /// it cannot make to the reader, stays in the reader's state bit for bit.
    #[test]
    fn window_refills_and_consumes_exactly_as_the_reader() {
        let mut state = 0x243f_6a88_85a3_08d3u64;
        for ff_every in [0, 3, 9, 40] {
            let bytes = window_test_bytes(&mut state, 600, ff_every);
            let mut reader = BitReader::new(&bytes);
            let mut through_window = BitReader::new(&bytes);
            let mut window_refills = 0;
            loop {
                let need = 1 + u8::try_from(next_random(&mut state) % 16).unwrap();
                let expected = reader.ensure_bits_padded(need);

                let mut window = through_window.window();
                let refilled = if window.has_bits(u32::from(need)) {
                    Ok(())
                } else if window.refill(&bytes) {
                    window_refills += 1;
                    Ok(())
                } else {
                    // The window is unchanged, so the reader refills from
                    // the same state.
                    assert_eq!(window.acc, through_window.acc);
                    through_window
                        .refill_window_padded(window, need)
                        .map(|refilled| window = refilled)
                };
                assert_eq!(refilled, expected);
                if expected.is_err() {
                    break;
                }
                through_window.set_window(window);
                assert_eq!(through_window.state(), reader.state());
                if reader.unread_real_bits() == 0 {
                    break;
                }

                let take = 1 + u8::try_from(next_random(&mut state) % u64::from(need)).unwrap();
                assert_eq!(
                    window.peek(u32::from(take)),
                    usize::try_from(reader.peek_bits(take)).unwrap()
                );
                reader.consume_bits(take);
                window.consume(u32::from(take));
                through_window.set_window(window);
                assert_eq!(through_window.state(), reader.state());
            }
            assert!(window_refills > 0 || ff_every == 3, "ff_every {ff_every}");
        }
    }

    #[test]
    fn bits_after_reads_the_bits_between_skip_and_len() {
        let mut state = 0x1319_8a2e_0370_7344u64;
        for _ in 0..2000 {
            let acc = next_random(&mut state);
            let window = BitWindow {
                acc,
                bits: 63,
                pos: 0,
            };
            for skip in [8u32, 12] {
                for len in 1..=skip + 15 {
                    let expected = if len <= skip {
                        0
                    } else {
                        (acc << skip) >> (64 - (len - skip))
                    };
                    assert_eq!(
                        window.bits_after(skip, len),
                        i32::try_from(expected).unwrap(),
                        "acc {acc:#x} skip {skip} len {len}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn reads_bits_in_msb_first_order() {
        let data = [0b1011_0010u8, 0b0110_0100];
        let mut br = BitReader::new(&data);
        assert_eq!(br.read_bits(1).unwrap(), 0b1);
        assert_eq!(br.read_bits(3).unwrap(), 0b011);
        assert_eq!(br.read_bits(8).unwrap(), 0b0010_0110);
        assert_eq!(br.read_bits(2).unwrap(), 0b01);
        assert_eq!(br.read_bits(2).unwrap(), 0b00);
    }

    #[test]
    fn unstuffs_ff00_sequence_as_single_ff_data_byte() {
        let data = [0xFFu8, 0x00, 0x55];
        let mut br = BitReader::new(&data);
        assert_eq!(br.read_bits(8).unwrap(), 0xFF);
        assert_eq!(br.read_bits(8).unwrap(), 0x55);
    }

    #[test]
    fn stops_at_rst_marker_and_exposes_code() {
        let data = [0x42u8, 0xFF, 0xD3, 0x99];
        let mut br = BitReader::new(&data);
        assert_eq!(br.read_bits(8).unwrap(), 0x42);
        let err = br.read_bits(8).unwrap_err();
        assert!(matches!(err, JpegError::HuffmanDecode { .. }));
        assert_eq!(br.take_marker(), Some(0xD3));
    }

    #[test]
    fn stops_at_eoi_marker() {
        let data = [0x11u8, 0x22, 0xFF, 0xD9];
        let mut br = BitReader::new(&data);
        assert_eq!(br.read_bits(8).unwrap(), 0x11);
        assert_eq!(br.read_bits(8).unwrap(), 0x22);
        let err = br.read_bits(8).unwrap_err();
        assert!(matches!(err, JpegError::HuffmanDecode { .. }));
        assert_eq!(br.take_marker(), Some(0xD9));
    }

    #[test]
    fn padded_huffman_lookahead_prefetches_reservoir_without_consuming_bits() {
        let data = [0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0];
        let mut br = BitReader::new(&data);

        br.ensure_bits_padded(12).unwrap();

        let snapshot = br.snapshot();
        assert!(
            snapshot.bits >= 56,
            "expected full hot-path reservoir, got {} bits",
            snapshot.bits
        );
        assert_eq!(br.peek_bits(16), 0x1234);
    }

    #[test]
    fn peek_does_not_advance_cursor() {
        let data = [0xAB, 0xCD];
        let mut br = BitReader::new(&data);
        br.ensure_bits(16).unwrap();
        assert_eq!(br.peek_bits(8), 0xAB);
        assert_eq!(br.peek_bits(8), 0xAB);
        br.consume_bits(4);
        assert_eq!(br.peek_bits(8), 0xBC);
    }

    #[test]
    fn receive_extend_matches_t81_f_2_2_1() {
        for (raw, ssss, expected) in [
            (0b010u16, 3u8, -5i32),
            (0b000u16, 3u8, -7i32),
            (0b111u16, 3u8, 7i32),
            (0b100u16, 3u8, 4i32),
            (0b0u16, 1u8, -1i32),
            (0b1u16, 1u8, 1i32),
        ] {
            let data =
                [u8::try_from(raw << (8 - ssss))
                    .expect("test magnitude is aligned within one byte")];
            let mut br = BitReader::new(&data);
            let got = br.receive_extend(ssss).unwrap();
            assert_eq!(got, expected, "ssss={ssss} raw={raw:b}");
        }
    }

    #[test]
    fn refills_across_many_bytes_without_losing_bits() {
        let data = [0xAAu8; 12];
        let mut br = BitReader::new(&data);
        for i in 0..96 {
            let bit = br.read_bits(1).unwrap();
            let expected = u32::from(i % 2 == 0);
            assert_eq!(bit, expected, "bit {i}");
        }
    }

    #[test]
    fn reports_huffman_failure_on_truncated_scan() {
        let data = [0x55u8];
        let mut br = BitReader::new(&data);
        let _ = br.read_bits(8).unwrap();
        let err = br.read_bits(1).unwrap_err();
        assert!(matches!(
            err,
            JpegError::HuffmanDecode {
                reason: HuffmanFailure::TableExhausted,
                ..
            }
        ));
    }

    /// Huffman lookahead past the end of the input, or past the fill bytes
    /// of a marker that was cut off, is padded with ones and leaves the data
    /// read so far where it ended. Value bits are never padded, and a reader
    /// built without EOF padding fails the lookahead.
    #[test]
    fn huffman_lookahead_is_padded_at_the_end_of_the_input() {
        for data in [&[0x55u8][..], &[0x55, 0xFF], &[0x55, 0xFF, 0xFF]] {
            let mut br = BitReader::new(data);
            br.ensure_bits_padded(16).unwrap();
            assert_eq!(br.peek_bits(16), 0x55FF);
            br.consume_bits(8);
            assert_eq!(br.unread_real_bits(), 0);
            assert_eq!(br.data_end(), 1);
            assert_eq!(br.take_marker(), None);

            let mut value = BitReader::new(data);
            assert_eq!(value.read_bits(8).unwrap(), 0x55);
            assert!(value.read_bits(1).is_err());

            let mut restored = BitReader::from_snapshot(data, BitReader::new(data).snapshot());
            restored.ensure_bits_padded(16).unwrap();
            assert_eq!(restored.peek_bits(16), 0x55FF);

            let mut unpadded = BitReader::new_with_eof_padding(data, false);
            assert!(matches!(
                unpadded.ensure_bits_padded(16),
                Err(JpegError::HuffmanDecode {
                    reason: HuffmanFailure::TableExhausted,
                    ..
                })
            ));
        }
    }

    #[test]
    fn snapshot_roundtrips_reader_state() {
        let data = [0xABu8, 0xCD, 0xEF];
        let mut br = BitReader::new(&data);
        assert_eq!(br.read_bits(5).unwrap(), 0b10101);
        let snapshot = br.snapshot();
        let expected = br.read_bits(7).unwrap();

        let mut restored = BitReader::from_snapshot(&data, snapshot);
        assert_eq!(restored.read_bits(7).unwrap(), expected);
    }

    #[test]
    fn snapshot_excludes_synthetic_terminal_lookahead() {
        let data = [0xabu8];
        let mut br = BitReader::new_with_eof_padding(&data, true);
        br.ensure_bits_padded(16).unwrap();

        let snapshot = br.snapshot();
        assert_eq!(snapshot.bits, 8);
        assert_eq!(snapshot.acc, 0xab_u64 << 56);

        let mut restored = BitReader::from_snapshot(&data, snapshot);
        assert_eq!(restored.read_bits(8).unwrap(), 0xab);
        assert!(restored.read_bits(1).is_err());
    }

    #[test]
    fn restart_markers_consume_fill_and_advance_the_expected_sequence() {
        let data = [0xff, 0xff, 0xd0, 0xff, 0xd1];
        let mut br = BitReader::new(&data);

        let next = br.consume_restart_marker(0, 1, 3).unwrap();
        assert_eq!(next, 1);
        assert_eq!(br.position(), 3);

        let next = br.consume_restart_marker(next, 2, 3).unwrap();
        assert_eq!(next, 2);
        assert_eq!(br.position(), data.len());
    }

    #[test]
    fn restart_marker_probe_accepts_unprefetched_marker_after_buffered_padding() {
        let data = [0xaf, 0xff, 0xd0];
        let mut br = BitReader::from_snapshot(
            &data,
            BitReaderSnapshot {
                pos: 1,
                acc: 0x0f_u64 << 60,
                bits: 4,
            },
        );

        assert_eq!(br.consume_restart_marker(0, 16, 2_048).unwrap(), 1);
        assert_eq!(br.position(), data.len());
        assert_eq!(br.snapshot().bits, 0);
    }

    #[test]
    fn wrong_restart_marker_preserves_offset_and_buffered_padding() {
        let data = [0xa0, 0xff, 0xd1];
        let mut br = BitReader::new(&data);
        assert_eq!(br.read_bits(4).unwrap(), 0x0a);
        assert_eq!(br.snapshot().bits, 4);

        let error = br.consume_restart_marker(0, 4, 9).unwrap_err();
        assert_eq!(
            error,
            JpegError::RestartMismatch {
                offset: data.len(),
                expected: 0,
                found: 0xd1,
            }
        );
        assert_eq!(br.snapshot().bits, 4);
    }

    #[test]
    fn missing_or_truncated_restart_marker_keeps_mcu_coordinates() {
        for data in [&[][..], &[0xff][..]] {
            let mut br = BitReader::new(data);
            assert_eq!(
                br.consume_restart_marker(0, 7, 11).unwrap_err(),
                JpegError::UnexpectedEoi {
                    mcu_at: 7,
                    mcu_total: 11,
                }
            );
        }
    }

    #[test]
    fn stuffed_ff_is_entropy_data_not_a_restart_marker() {
        let data = [0xff, 0x00, 0xff, 0xd0];
        let mut br = BitReader::new(&data);

        assert_eq!(
            br.consume_restart_marker(0, 2, 5).unwrap_err(),
            JpegError::UnexpectedEoi {
                mcu_at: 2,
                mcu_total: 5,
            }
        );
        assert_eq!(br.snapshot().bits, 8);
    }

    #[test]
    fn validated_restart_discards_only_then_buffered_padding() {
        let data = [0xa0, 0xff, 0xd0];
        let mut br = BitReader::new(&data);
        assert_eq!(br.read_bits(4).unwrap(), 0x0a);
        assert_eq!(br.snapshot().bits, 4);

        assert_eq!(br.consume_restart_marker(0, 1, 2).unwrap(), 1);
        assert_eq!(br.snapshot().bits, 0);
    }

    /// Deterministic xorshift so failures reproduce from the printed seed.
    pub(crate) fn next_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Byte-stuffs `payload` (every data `0xFF` becomes `0xFF 0x00`) and
    /// terminates it with `marker`, like an entropy segment.
    fn stuffed_segment(payload: &[u8], marker: u8) -> Vec<u8> {
        let mut segment = Vec::with_capacity(payload.len() * 2 + 2);
        for &byte in payload {
            segment.push(byte);
            if byte == 0xff {
                segment.push(0x00);
            }
        }
        segment.extend_from_slice(&[0xff, marker]);
        segment
    }

    fn reference_bits(payload: &[u8], bit_pos: usize, n: u8) -> u32 {
        (0..usize::from(n)).fold(0u32, |value, i| {
            let bit = payload
                .get((bit_pos + i) / 8)
                .map_or(1, |byte| (byte >> (7 - (bit_pos + i) % 8)) & 1);
            (value << 1) | u32::from(bit)
        })
    }

    #[test]
    fn bulk_refill_matches_bitwise_reference_across_stuffing_and_markers() {
        for seed in 1..=400u64 {
            let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            let len = (next_random(&mut rng) % 48) as usize;
            // Dense 0xFF so stuffing lands at every offset of the 8-byte window.
            let payload: Vec<u8> = (0..len)
                .map(|_| match next_random(&mut rng) % 4 {
                    0 => 0xff,
                    _ => next_random(&mut rng).to_le_bytes()[0],
                })
                .collect();
            let marker = if seed % 2 == 0 { 0xd9 } else { 0xd0 };
            let segment = stuffed_segment(&payload, marker);
            let mut br = BitReader::new(&segment);

            let total_bits = payload.len() * 8;
            let mut bit_pos = 0usize;
            while bit_pos < total_bits + 24 {
                let n = 1 + (next_random(&mut rng) % 16) as u8;
                br.ensure_bits_padded(n)
                    .unwrap_or_else(|err| panic!("seed {seed}: padded ensure failed: {err:?}"));
                assert_eq!(
                    br.peek_bits(n),
                    reference_bits(&payload, bit_pos, n),
                    "seed {seed}: {n} bits at bit {bit_pos}"
                );
                br.consume_bits(n);
                bit_pos += usize::from(n);
                assert_eq!(
                    usize::from(br.unread_real_bits()),
                    usize::from(br.bits).min(total_bits.saturating_sub(bit_pos)),
                    "seed {seed}: real-bit accounting at bit {bit_pos}"
                );
            }
            assert_eq!(br.take_marker(), Some(marker), "seed {seed}");
            assert_eq!(br.position(), segment.len(), "seed {seed}");
        }
    }

    #[test]
    fn bulk_refill_snapshot_restores_only_counted_bits() {
        for stuffed in [false, true] {
            let payload: Vec<u8> = (0u8..=40)
                .map(|i| {
                    if stuffed && i % 7 == 2 {
                        0xff
                    } else {
                        i.wrapping_mul(37)
                    }
                })
                .collect();
            let segment = stuffed_segment(&payload, 0xd9);
            let mut br = BitReader::new(&segment);
            for n in [3u8, 11, 7, 16, 1, 9, 13] {
                br.ensure_bits_padded(n).unwrap();
                br.consume_bits(n);
                let snapshot = br.snapshot();
                let mut original = br.clone();
                let mut restored = BitReader::from_snapshot(&segment, snapshot);
                for width in [5u8, 12, 16, 2] {
                    assert_eq!(
                        restored.read_bits(width).unwrap(),
                        original.read_bits(width).unwrap()
                    );
                }
            }
        }
    }
}
