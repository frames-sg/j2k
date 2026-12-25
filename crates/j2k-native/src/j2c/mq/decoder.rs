// SPDX-License-Identifier: MIT OR Apache-2.0

use core::hint::select_unpredictable as select;

use super::MqContext;

/// Position of the 16-bit A register and of Chigh in their 64-bit registers.
const TOP_SHIFT: u32 = 48;
/// The smallest interval that needs no renormalization, 0x8000 in A.
const INTERVAL_MIN: u64 = 0x8000 << TOP_SHIFT;
const LOOKAHEAD_BITS: u32 = TOP_SHIFT;
const BULK_BYTES: usize = LOOKAHEAD_BITS as usize / 8;

/// Use the software conventions of T.800 J.1. They agree with Annex C on valid
/// data. On damaged input, 0x80–0x8F following 0xFF can carry the code value
/// outside the interval. At exhaustion or a marker (0xFF followed by a byte
/// above 0x8F), supply ones indefinitely (C.3.4, D.4.1).
///
/// Decode on a local copy and write it back after the loop to keep state in
/// registers.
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
    /// INITDEC, Figure J.1.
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

    /// DECODE, Figure J.2. Returns 0 or 1.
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
    /// Use when many decisions are expected in the same strongly skewed
    /// context; ordinary data does not provide such a predictable run.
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

/// In BYTEIN (Figure J.3), the byte after 0xFF enters one bit higher. Its high
/// bit can carry into previously read data and change decisions on malformed
/// input. Read that byte only at the start of a batch. Other bytes fill unused
/// positions until they shift into Chigh.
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
