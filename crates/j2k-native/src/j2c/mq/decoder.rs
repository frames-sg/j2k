// SPDX-License-Identifier: MIT OR Apache-2.0

use core::hint::select_unpredictable as select;

use super::MqContext;

/// Position of the 16-bit A register and of Chigh in their 64-bit registers.
const TOP_SHIFT: u32 = 48;
/// The smallest interval that needs no renormalization, 0x8000 in A.
const INTERVAL_MIN: u64 = 0x8000 << TOP_SHIFT;
/// Number of bits below Chigh, all usable for bits read ahead.
const LOOKAHEAD_BITS: u32 = TOP_SHIFT;
/// Bytes loaded at once when none of them needs special treatment.
const BULK_BYTES: usize = LOOKAHEAD_BITS as usize / 8;

/// Arithmetic decoder (C.3) over the bytes of one codeword segment.
///
/// Decisions are the ones the software-conventions decoder of Annex J.1 makes,
/// for every input. On data written by an encoder that is the same as Annex C.
/// The two differ only on invalid data, after a byte 0x80 to 0x8F that follows
/// 0xFF has moved the code value out of the interval.
///
/// When the segment is exhausted, or a marker (0xFF followed by a byte above
/// 0x8F) is reached, the decoder keeps supplying 1 bits as C.3.4 and D.4.1
/// specify, so decoding can continue indefinitely and never fails.
///
/// In a hot loop, work on a local copy (`let mut local = decoder.clone()`) and
/// store it back afterwards, so that the registers can stay in CPU registers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MqDecoder<'a> {
    data: &'a [u8],
    /// Index of the next unread byte, BP + 1 in the standard's terms.
    next: usize,
    /// The A register in the top 16 bits, zeros below.
    interval: u64,
    /// The C register of Annex J.1 with Chigh in the top 16 bits: the distance
    /// from the code value to the top of the interval. Bits shifted out are
    /// lost, as they are in a 32-bit register.
    distance: u64,
    /// Number of bits below Chigh that have been read; plays the role of CT.
    /// All lower bits of `distance` are zero.
    ahead: i32,
}

impl<'a> MqDecoder<'a> {
    /// Starts decoding at the first byte of `data` (INITDEC, Figure J.1).
    #[must_use]
    pub(crate) fn new(data: &'a [u8]) -> Self {
        let first = data.first().copied().unwrap_or(0xFF);
        let mut decoder = Self {
            data,
            next: 1,
            interval: INTERVAL_MIN,
            // The first byte is followed by a shift of 7, for which nothing has
            // been read yet.
            distance: u64::from(first ^ 0xFF) << (TOP_SHIFT + 7),
            ahead: -7,
        };
        decoder.refill();
        decoder
    }

    /// Decodes one decision in context `cx` and adapts the context (DECODE,
    /// Figure J.2). Returns 0 or 1.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    pub(crate) fn decode(&mut self, cx: &mut MqContext) -> u32 {
        // Whether a decision renormalizes is close to random in real data. All
        // outcomes are therefore computed and selected, without a branch.
        let own = *cx;
        let [after_mps, after_lps] = own.successors();
        let qe = own.qe_top();
        // A >= 0x8000 > Qe, so this neither wraps nor becomes zero.
        let upper = self.interval.wrapping_sub(qe);
        let (beyond, in_upper) = self.distance.overflowing_sub(upper);
        // The same as `upper < qe`, but known earlier.
        let exchanged = self.interval >> 1 < qe;

        // Figure C.18, all steps at once. For the lower sub-interval the number
        // of steps depends on Qe only.
        let upper_shift = upper.leading_zeros();
        let lower_shift = own.lower_shift();
        let shift = select(in_upper, upper_shift, lower_shift);
        self.interval = select(in_upper, upper, qe) << shift;
        self.distance = select(
            in_upper,
            self.distance << upper_shift,
            beyond << lower_shift,
        );
        self.ahead -= shift as i32;

        // Figures C.16 and C.17. The larger sub-interval belongs to the MPS, so
        // an exchange swaps the meaning of the two.
        let after_upper = select(
            exchanged,
            after_lps,
            select(upper >= INTERVAL_MIN, own, after_mps),
        );
        let after_lower = select(exchanged, after_mps, after_lps);
        *cx = select(in_upper, after_upper, after_lower);

        self.refill();
        let if_upper = u32::from(own.mps()) ^ u32::from(exchanged);
        select(in_upper, if_upper, if_upper ^ 1)
    }

    /// The number of decisions in context `cx` that are certain to come next and
    /// to be its MPS without renormalization, and therefore without changing the
    /// context. The decision after them is an LPS or renormalizes.
    ///
    /// Asking pays off when many decisions in the same, strongly skewed context
    /// are expected. Before every decision of ordinary data it makes decoding
    /// slower, because whether the answer is zero is hard to predict for the CPU.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    #[must_use]
    pub(crate) fn mps_run(&self, cx: MqContext) -> u32 {
        // In Figure J.2 such a decision only subtracts Qe from A. It is one as
        // long as the result is not below 0x8000 and is above Chigh.
        let until_renormalization = self.interval - INTERVAL_MIN;
        let until_lower = (self.interval - 1).saturating_sub(self.distance);
        let amount = until_renormalization.min(until_lower) >> TOP_SHIFT;
        // Below 0x8000, because A is below 0x10000.
        cx.divide_by_qe(amount as u32)
    }

    /// Consumes up to `limit` of the decisions counted by
    /// [`mps_run`](Self::mps_run) at once and returns how many were consumed:
    /// the smaller of `limit` and the count. The decoder is left as if they had
    /// been decoded one by one; the context does not change.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    pub(crate) fn take_mps_run(&mut self, cx: MqContext, limit: u32) -> u32 {
        let count = self.mps_run(cx).min(limit);
        // count * Qe <= A - 0x8000
        self.interval -= cx.qe_top().wrapping_mul(u64::from(count));
        count
    }

    /// Supplies the bits that RENORMD (Figure C.18) would have read during the
    /// last shift, if it needed more than were there. `ahead` is then negative.
    #[inline(always)]
    fn refill(&mut self) {
        // A shift is at most 15 and a batch has at least 7 bits, so this runs
        // three times at most.
        while self.ahead < 0 {
            // These bits belong where the register was when it ran out, so they
            // are shifted by as much as it has been shifted since.
            let late = self.ahead.unsigned_abs();
            let batch = read_ahead(self.data, self.next);
            self.distance = self.distance.wrapping_add(batch.addend << late);
            self.ahead += batch.bits as i32;
            self.next = batch.next;
        }
    }
}

/// Bits to add to the distance register, aligned below Chigh. The value is
/// negative (as a wrapped number) if it starts with a carry.
struct Batch {
    addend: u64,
    bits: u32,
    next: usize,
}

/// Performs as many BYTEIN procedures (Figure J.3) as fit and are safe to do
/// early. The caller has used up every bit read before.
///
/// A byte that follows 0xFF is entered one position higher, so its top bit
/// lands on a bit that was read earlier. If that bit is set it is a carry, and
/// applying it before the standard would could change decisions on invalid data.
/// Such a byte is therefore only taken as the first of a batch, when the
/// standard reads it too. All other bytes only fill empty positions, which no
/// decision looks at until they are shifted into Chigh.
#[cold]
#[inline(never)]
fn read_ahead(data: &[u8], mut next: usize) -> Batch {
    let mut after_ff = next
        .checked_sub(1)
        .and_then(|last| data.get(last))
        .is_some_and(|&byte| byte == 0xFF);

    if !after_ff {
        if let Some(chunk) = data.get(next..).and_then(|rest| rest.first_chunk::<8>()) {
            let bytes = u64::from_be_bytes(*chunk) >> (64 - LOOKAHEAD_BITS);
            if !contains_ff(bytes) {
                return Batch {
                    addend: bytes ^ ((1 << LOOKAHEAD_BITS) - 1),
                    bits: LOOKAHEAD_BITS,
                    next: next + BULK_BYTES,
                };
            }
        }
    }

    let mut addend = 0u64;
    let mut bits = 0;
    while bits + 8 <= LOOKAHEAD_BITS {
        let room = LOOKAHEAD_BITS - bits;
        let byte = match data.get(next) {
            Some(&byte) if !after_ff || byte <= 0x8F => byte,
            // End of data or a marker: 1 bits from here on, which are zeros in
            // the distance, without advancing.
            _ => {
                bits = LOOKAHEAD_BITS;
                break;
            }
        };
        if after_ff {
            if byte > 0x7F && bits != 0 {
                break;
            }
            addend = addend.wrapping_add(0x7F_u64.wrapping_sub(byte.into()) << (room - 7));
            bits += 7;
        } else {
            addend = addend.wrapping_add(u64::from(byte ^ 0xFF) << (room - 8));
            bits += 8;
        }
        after_ff = byte == 0xFF;
        next += 1;
    }
    Batch { addend, bits, next }
}

/// Whether any byte of `word` is 0xFF.
#[inline]
fn contains_ff(word: u64) -> bool {
    const LOW_BITS: u64 = 0x0101_0101_0101_0101;
    const HIGH_BITS: u64 = LOW_BITS << 7;
    // 0xFF bytes become zero; subtracting 1 from each byte then borrows into
    // the top bit of the lowest zero byte.
    let inverted = !word;
    inverted.wrapping_sub(LOW_BITS) & word & HIGH_BITS != 0
}

#[cfg(test)]
mod tests {
    use super::contains_ff;

    #[test]
    fn finds_ff_in_every_byte_position() {
        for fill in 0..=0xFEu8 {
            let word = u64::from_ne_bytes([fill; 8]);
            assert!(!contains_ff(word), "{fill:#x}");
            for position in 0..8 {
                assert!(contains_ff(word | (0xFF << (8 * position))));
            }
        }
        for high in 0..=0xFFu64 {
            for low in 0..=0xFFu64 {
                let expected = high == 0xFF || low == 0xFF;
                assert_eq!(contains_ff((high << 8) | low), expected);
            }
        }
    }
}
