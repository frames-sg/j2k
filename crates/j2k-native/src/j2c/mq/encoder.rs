// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;
use core::hint::select_unpredictable as select;

use super::{MqContext, INTERVAL_MIN};
use crate::j2c::mq::Error;

/// Position of the carry bit "c" of the C register in Table C.1.
const CARRY_BIT: u32 = 27;
/// Shifts before the first byte is complete (Figure C.10).
const FIRST_BYTE_SHIFTS: u32 = 12;
/// More bytes than one decision and a flush can complete.
const RESERVE: usize = 4;
/// Bytes that are cleared at once to be written later.
const CHUNK: usize = 1024;
/// Unused bits at the top of a 32-bit register that holds A.
const ABOVE_INTERVAL: u32 = u32::BITS - 16;

/// Arithmetic encoder (C.2).
///
/// One encoder can write several codeword segments back to back: [`flush`] or
/// [`flush_predictable`] terminates a segment and starts the next one.
///
/// In a hot loop, move the encoder into a local variable and store it back
/// afterwards, so that the registers can stay in CPU registers. There,
/// [`reserve_decisions`] now and then and [`encode_reserved`] for each decision
/// are faster than [`encode`].
///
/// [`encode`]: Self::encode
/// [`encode_reserved`]: Self::encode_reserved
/// [`flush`]: Self::flush
/// [`flush_predictable`]: Self::flush_predictable
/// [`reserve_decisions`]: Self::reserve_decisions
#[derive(Clone, Debug)]
pub(crate) struct MqEncoder {
    /// The output, followed by bytes that are free to be written.
    buffer: Vec<u8>,
    /// Bytes in `buffer` that can no longer change.
    len: usize,
    /// The newest byte, B in Figure C.9. A carry can still increment it. Before
    /// the first byte of a segment it stands for the byte in front of the
    /// segment and is zero.
    held: u32,
    /// Whether `held` is a byte of the segment.
    holding: bool,
    /// The A register.
    interval: u32,
    /// The C register, laid out as in Table C.1.
    code: u32,
    /// Shifts left until the next byte is complete, CT.
    countdown: u32,
}

impl Default for MqEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MqEncoder {
    /// How much room is kept behind the output, in bytes.
    pub(crate) const MARGIN: usize = RESERVE;

    /// Creates an encoder with an empty output (INITENC, Figure C.10).
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            buffer: Vec::new(),
            len: 0,
            held: 0,
            holding: false,
            interval: INTERVAL_MIN,
            code: 0,
            countdown: FIRST_BYTE_SHIFTS,
        }
    }

    /// Discards all output and starts over, keeping the allocation.
    pub(crate) fn clear(&mut self) {
        self.len = 0;
        self.start_segment();
    }

    fn start_segment(&mut self) {
        self.held = 0;
        self.holding = false;
        self.interval = INTERVAL_MIN;
        self.code = 0;
        self.countdown = FIRST_BYTE_SHIFTS;
    }

    /// Encodes the decision `bit` (the lowest bit is used) in context `cx` and
    /// adapts the context (ENCODE, Figures C.3 to C.7).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if the output cannot grow. The encoder and the
    /// context are then unchanged and the call can be repeated.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    pub(crate) fn encode(&mut self, cx: &mut MqContext, bit: u32) -> Result<(), Error> {
        self.make_room(RESERVE)?;
        self.encode_reserved(cx, bit);
        Ok(())
    }

    /// Makes room for the next `decisions` calls of
    /// [`encode_reserved`](Self::encode_reserved). Calls of `encode` and runs do
    /// not count.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if the output cannot grow. The encoder is then
    /// unchanged.
    #[inline(always)]
    pub(crate) fn reserve_decisions(&mut self, decisions: usize) -> Result<(), Error> {
        // 15 shifts at most complete two bytes at most.
        let bytes = decisions
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(RESERVE))
            .ok_or(Error::OutOfMemory)?;
        self.make_room(bytes)
    }

    /// Like [`encode`](Self::encode), but without a check for room, for hot loops.
    /// [`reserve_decisions`](Self::reserve_decisions) makes room.
    ///
    /// Without room, bytes are lost. The next flush then returns an error, and the
    /// encoder has to be [cleared](Self::clear).
    #[inline(always)]
    pub(crate) fn encode_reserved(&mut self, cx: &mut MqContext, bit: u32) {
        // As in the decoder, which decisions renormalize is hard to predict, so
        // the only branch is for completed bytes.
        let own = *cx;
        let [after_mps, after_lps] = own.successors();
        let qe = own.qe();
        let lps = (bit & 1) != u32::from(own.mps());
        let upper = self.interval - qe;
        // The MPS takes the upper sub-interval unless that is the smaller one,
        // which is `upper < qe` but known earlier.
        let in_upper = lps == (self.interval >> 1 < qe);
        let size = select(in_upper, upper, qe);
        let mut code = self.code + select(in_upper, qe, 0);

        // RENORME, Figure C.8, taking all steps up to the next byte at once.
        let upper_shift = upper.leading_zeros() - ABOVE_INTERVAL;
        let shift = select(in_upper, upper_shift, own.lower_shift());
        let mut left = shift;
        let mut countdown = self.countdown;
        while left >= countdown {
            left -= countdown;
            (code, countdown) = self.complete_byte(code << countdown);
        }
        self.interval = size << shift;
        self.code = code << left;
        self.countdown = countdown - left;
        *cx = select(
            lps,
            after_lps,
            select(upper >= INTERVAL_MIN, own, after_mps),
        );
    }

    /// Encodes the MPS of context `cx` as often as it needs no renormalization,
    /// but at most `limit` times. Returns how often. The result is the same as
    /// with single calls of [`encode`](Self::encode); the context does not
    /// change.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    pub(crate) fn put_mps_run(&mut self, cx: MqContext, limit: u32) -> u32 {
        // In Figure C.7 such a decision moves Qe from A to C.
        let qe = cx.qe();
        let room = self.interval - INTERVAL_MIN;
        let count = if u64::from(qe) * u64::from(limit) <= u64::from(room) {
            limit
        } else {
            cx.divide_by_qe(room)
        };
        self.interval -= count * qe;
        self.code += count * qe;
        count
    }

    /// Terminates the segment (FLUSH, Figures C.11 and C.12) and prepares for
    /// another one. Contexts are not touched. Returns the total output length,
    /// which is where the next segment starts.
    ///
    /// The segment never ends in 0xFF. A segment without decisions still takes
    /// two bytes.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if the output cannot grow. The encoder is then
    /// unchanged and the call can be repeated.
    pub(crate) fn flush(&mut self) -> Result<usize, Error> {
        self.make_room(RESERVE)?;
        let bound = self.code + self.interval;
        self.code |= 0xFFFF;
        if self.code >= bound {
            self.code -= 0x8000;
        }
        for _ in 0..2 {
            (self.code, self.countdown) = self.complete_byte(self.code << self.countdown);
        }
        Ok(self.finish_segment())
    }

    /// Like [`flush`](Self::flush), with the steps that D.4.2 prescribes for
    /// predictable termination. A segment can then be empty.
    ///
    /// # Errors
    ///
    /// The same as for `flush`.
    pub(crate) fn flush_predictable(&mut self) -> Result<usize, Error> {
        self.make_room(RESERVE)?;
        // k in D.4.2: bits that have to leave the code register.
        let mut needed = FIRST_BYTE_SHIFTS as i32 - self.countdown as i32;
        while needed > 0 {
            (self.code, self.countdown) = self.complete_byte(self.code << self.countdown);
            needed -= self.countdown as i32;
        }
        Ok(self.finish_segment())
    }

    /// Writes the last byte unless it is 0xFF, and starts another segment.
    fn finish_segment(&mut self) -> usize {
        if self.holding && self.held != 0xFF {
            self.write(self.held);
            self.len += 1;
        }
        self.start_segment();
        self.len
    }

    /// The bytes that are final. After a flush this is the whole output; before
    /// it, one more byte may be pending because a carry can still change it.
    #[must_use]
    pub(crate) fn bytes(&self) -> &[u8] {
        self.buffer.get(..self.len).unwrap_or_default()
    }

    /// Returns the output, dropping whatever was encoded since the last flush
    /// and is not in [`bytes`](Self::bytes) yet.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn into_bytes(mut self) -> Vec<u8> {
        self.buffer.truncate(self.len);
        self.buffer
    }

    /// A length `n` such that the first `n` bytes of the finished output are
    /// enough to decode every decision encoded so far, for use as a coding pass
    /// length (D.4.3).
    ///
    /// The value can exceed the final length by a few bytes when little or
    /// nothing is encoded afterwards; use the smaller of the two. It is an upper
    /// bound, not the shortest possible length. If the last byte within the
    /// length is 0xFF it can be left to the next pass, as B.10.7 requires.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn sufficient_len(&self) -> usize {
        // The decoder compares Chigh, which lines up with bits 15..0 of C. The
        // first incomplete byte will be taken from bit 26 after `countdown`
        // more shifts, so its top bit is now at 26 - countdown, and all bits
        // from there down to bit 0 are needed. A byte holds 8 of them, or 7
        // after 0xFF, which cannot happen twice in a row. A held 0xFE can still
        // become 0xFF.
        let mut needed = (CARRY_BIT - self.countdown) as i32;
        let mut width = if self.held >= 0xFE { 7 } else { 8 };
        let mut len = self.len + usize::from(self.holding);
        while needed > 0 {
            needed -= width;
            width = 15 - width;
            len += 1;
        }
        len
    }

    /// The most bytes that `segments` segments with `decisions` decisions in all
    /// can take, if each of `contexts` contexts starts from any state. `None` if
    /// that is too large to express.
    ///
    /// This is the worst case, several times what real data take.
    #[must_use]
    pub(crate) const fn max_len(
        decisions: usize,
        contexts: usize,
        segments: usize,
    ) -> Option<usize> {
        // Each decision shifts by 15 at most. But a state with a small Qe is only
        // reached by many cheap decisions, so that a context makes no more than 6
        // shifts per decision and 22 in addition. A unit test proves this from
        // Table C.2.
        let Some(shifts) = decisions.checked_mul(6) else {
            return None;
        };
        let Some(extra) = contexts.checked_mul(22) else {
            return None;
        };
        let Some(shifts) = shifts.checked_add(extra) else {
            return None;
        };
        // The byte after 0xFF is 0x8F at most, so two bytes take 15 shifts or
        // more. A flush adds less than 32 shifts, and another two bytes because
        // of rounding.
        let Some(ends) = segments.checked_mul(8) else {
            return None;
        };
        (shifts / 15 * 2 + 2).checked_add(ends)
    }

    /// The bytes allocated for the output.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.buffer.capacity()
    }

    /// Makes sure that `bytes` more bytes can be written. Fails if some have been
    /// lost already.
    #[inline(always)]
    fn make_room(&mut self, bytes: usize) -> Result<(), Error> {
        if self.buffer.len().saturating_sub(self.len) < bytes {
            // The buffer is passed on by value. Its address would tie the whole
            // encoder to memory.
            let (buffer, result) = grow(core::mem::take(&mut self.buffer), self.len, bytes);
            self.buffer = buffer;
            result?;
        }
        Ok(())
    }

    /// Stores a byte at the end of the output, without counting it yet.
    #[inline(always)]
    fn write(&mut self, byte: u32) {
        if let Some(free) = self.buffer.get_mut(self.len) {
            *free = byte as u8;
        }
    }

    /// BYTEOUT, Figure C.9. Returns the new C and CT.
    #[inline(always)]
    fn complete_byte(&mut self, mut code: u32) -> (u32, u32) {
        if self.held != 0xFF {
            // A segment's first byte never carries: C stays below 2^27 until 12
            // shifts have been made, so the byte in front is not affected.
            self.held += code >> CARRY_BIT;
            code &= !(1 << CARRY_BIT);
        }
        self.write(self.held);
        self.len += usize::from(self.holding);
        self.holding = true;
        // After 0xFF the carry bit becomes the stuffed top bit of the byte.
        let width = if self.held == 0xFF { 7 } else { 8 };
        let below = CARRY_BIT - width;
        self.held = code >> below;
        (code & ((1 << below) - 1), width)
    }
}

/// Provides `bytes` free bytes after the first `used` ones. Only allocates if
/// the capacity does not suffice.
#[cold]
#[inline(never)]
fn grow(mut buffer: Vec<u8>, used: usize, bytes: usize) -> (Vec<u8>, Result<(), Error>) {
    let needed = used.checked_add(bytes);
    let Some(needed) = needed.filter(|_| used <= buffer.len()) else {
        return (buffer, Err(Error::OutOfMemory));
    };
    if buffer.capacity() < needed {
        // At least doubles the capacity.
        let additional = (needed - buffer.len()).max(buffer.len()).max(64);
        if let Err(error) = buffer.try_reserve(additional) {
            return (buffer, Err(error.into()));
        }
    }
    let len = needed.max(buffer.len() + CHUNK).min(buffer.capacity());
    buffer.resize(len, 0);
    (buffer, Ok(()))
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{MqEncoder, INTERVAL_MIN};
    use crate::j2c::mq::MqContext;

    /// What `max_len` relies on: in any sequence of decisions of one context, the
    /// shifts exceed 6 per decision by 22 at most, whatever the other contexts do
    /// to A in between.
    #[test]
    fn a_context_cannot_shift_much_more_than_six_per_decision() {
        let contexts: Vec<MqContext> = (0..47).map(|i| MqContext::new(i, 0).unwrap()).collect();
        // The transitions with the most shifts they can take for any A.
        let mut edges = Vec::new();
        for (from, cx) in contexts.iter().enumerate() {
            let qe = cx.qe();
            let (mut mps, mut lps) = (0, 0);
            for interval in INTERVAL_MIN..0x1_0000 {
                let upper = interval - qe;
                let shifts = |size: u32| i64::from(size.leading_zeros()) - 16;
                mps = mps.max(shifts(upper.max(qe)));
                lps = lps.max(shifts(upper.min(qe)));
            }
            let [after_mps, after_lps] = cx.successors().map(|next| usize::from(next.index()));
            // An MPS changes the state only if it renormalizes. Counting its
            // shifts without a change as well is on the safe side.
            edges.push((from, from, mps));
            edges.push((from, after_mps, mps));
            edges.push((from, after_lps, lps));
        }
        // The largest excess over 6 per decision on the way to each state. It
        // settles, because no cycle takes more than 6 per decision.
        let mut excess = [0i64; 47];
        for round in 0.. {
            assert!(round < 48, "a cycle takes more than 6 shifts per decision");
            let before = excess;
            for &(from, to, shifts) in &edges {
                excess[to] = excess[to].max(excess[from] + shifts - 6);
            }
            if excess == before {
                break;
            }
        }
        assert_eq!(excess.iter().max(), Some(&22));
    }

    #[test]
    fn longest_output_is_not_underestimated() {
        assert_eq!(MqEncoder::max_len(usize::MAX, 1, 1), None);
        assert_eq!(MqEncoder::max_len(1, usize::MAX, 1), None);
        assert_eq!(MqEncoder::max_len(1, 1, usize::MAX), None);
        // An LPS in the state with the smallest Qe, over and over in new
        // contexts, takes 15 shifts each time.
        for count in 0..200 {
            let mut encoder = MqEncoder::new();
            for _ in 0..count {
                let mut cx = MqContext::new(45, 0).unwrap();
                encoder.encode(&mut cx, 1).unwrap();
            }
            let len = encoder.flush().unwrap();
            assert!(len <= MqEncoder::max_len(count, count, 1).unwrap());
        }
    }
}
