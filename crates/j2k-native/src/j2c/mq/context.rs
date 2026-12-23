// SPDX-License-Identifier: MIT OR Apache-2.0

use core::fmt;

/// Table C.2 as printed: Qe, NMPS, NLPS, SWITCH.
const PROBABILITY_ROWS: [(u16, u8, u8, u8); 47] = [
    (0x5601, 1, 1, 1),
    (0x3401, 2, 6, 0),
    (0x1801, 3, 9, 0),
    (0x0AC1, 4, 12, 0),
    (0x0521, 5, 29, 0),
    (0x0221, 38, 33, 0),
    (0x5601, 7, 6, 1),
    (0x5401, 8, 14, 0),
    (0x4801, 9, 14, 0),
    (0x3801, 10, 14, 0),
    (0x3001, 11, 17, 0),
    (0x2401, 12, 18, 0),
    (0x1C01, 13, 20, 0),
    (0x1601, 29, 21, 0),
    (0x5601, 15, 14, 1),
    (0x5401, 16, 14, 0),
    (0x5101, 17, 15, 0),
    (0x4801, 18, 16, 0),
    (0x3801, 19, 17, 0),
    (0x3401, 20, 18, 0),
    (0x3001, 21, 19, 0),
    (0x2801, 22, 19, 0),
    (0x2401, 23, 20, 0),
    (0x2201, 24, 21, 0),
    (0x1C01, 25, 22, 0),
    (0x1801, 26, 23, 0),
    (0x1601, 27, 24, 0),
    (0x1401, 28, 25, 0),
    (0x1201, 29, 26, 0),
    (0x1101, 30, 27, 0),
    (0x0AC1, 31, 28, 0),
    (0x09C1, 32, 29, 0),
    (0x08A1, 33, 30, 0),
    (0x0521, 34, 31, 0),
    (0x0441, 35, 32, 0),
    (0x02A1, 36, 33, 0),
    (0x0221, 37, 34, 0),
    (0x0141, 38, 35, 0),
    (0x0111, 39, 36, 0),
    (0x0085, 40, 37, 0),
    (0x0049, 41, 38, 0),
    (0x0025, 42, 39, 0),
    (0x0015, 43, 40, 0),
    (0x0009, 44, 41, 0),
    (0x0005, 45, 42, 0),
    (0x0001, 45, 43, 0),
    (0x5601, 46, 46, 0),
];

// Layout of a context word: Qe in the top 16 bits, its reciprocal in the next
// 32, then the shift, and 2 * index + MPS in the lowest 7.
const QE_FIELD: u64 = 0xFFFF << 48;
const RECIPROCAL_SHIFT: u32 = 16;
const LOWER_SHIFT_SHIFT: u32 = 8;
const SLOT_FIELD: u64 = 0x7F;
/// Fraction bits of the reciprocal.
const RECIPROCAL_BITS: u32 = 30;

/// The context at slot `2 * index + MPS`. Slots past the last row of Table C.2
/// repeat that row; they fill up the tables and are never used.
const fn context_at(slot: usize) -> MqContext {
    let last = PROBABILITY_ROWS.len() - 1;
    let index = if slot / 2 < last { slot / 2 } else { last };
    let qe = PROBABILITY_ROWS[index].0 as u64;
    let lower_shift = qe.leading_zeros() as u64 - 48;
    let reciprocal = (1 << RECIPROCAL_BITS) / qe + 1;
    MqContext(
        qe << 48
            | reciprocal << RECIPROCAL_SHIFT
            | lower_shift << LOWER_SHIFT_SHIFT
            | (index << 1 | slot & 1) as u64,
    )
}

/// All contexts by slot. A masked slot is always in range.
#[cfg(test)]
static CONTEXTS: [MqContext; 128] = {
    let mut contexts = [MqContext::INITIAL; 128];
    let mut slot = 0;
    while slot < contexts.len() {
        contexts[slot] = context_at(slot);
        slot += 1;
    }
    contexts
};

/// The contexts that follow each slot after a renormalizing MPS and after an
/// LPS, with SWITCH applied.
static SUCCESSORS: [[MqContext; 2]; 128] = {
    let mut successors = [[MqContext::INITIAL; 2]; 128];
    let mut slot = 0;
    while slot < 2 * PROBABILITY_ROWS.len() {
        let mps = slot & 1;
        let (_, nmps, nlps, switch) = PROBABILITY_ROWS[slot / 2];
        successors[slot] = [
            context_at((nmps as usize) << 1 | mps),
            context_at((nlps as usize) << 1 | (mps ^ switch as usize)),
        ];
        slot += 1;
    }
    successors
};

/// The adaptive state of one coding context: I(CX) and MPS(CX).
///
/// A context takes 8 bytes and carries what the coder needs to know about its
/// state, which saves a table lookup per decision. Setting one to any state is a
/// single copy, and filling an array is a plain memory fill.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct MqContext(u64);

impl MqContext {
    /// Table D.7, UNIFORM context: index 46, MPS 0.
    pub(crate) const UNIFORM: Self = context_at(46 << 1);
    /// Table D.7, run-length context: index 3, MPS 0.
    pub(crate) const RUN_LENGTH: Self = context_at(3 << 1);
    /// Table D.7, all-zero-neighbours context (label 0): index 4, MPS 0.
    pub(crate) const ZERO_NEIGHBOURS: Self = context_at(4 << 1);
    /// Table D.7, every other context: index 0, MPS 0. Also the default.
    pub(crate) const INITIAL: Self = context_at(0);

    /// Creates a context at row `index` of Table C.2 with the given more
    /// probable symbol. Returns `None` if `index > 46` or `mps > 1`.
    #[inline]
    #[must_use]
    #[cfg(test)]
    pub(crate) const fn new(index: u8, mps: u8) -> Option<Self> {
        if index as usize >= PROBABILITY_ROWS.len() || mps > 1 {
            return None;
        }
        Some(CONTEXTS[(index << 1 | mps) as usize & (CONTEXTS.len() - 1)])
    }

    /// The current row of Table C.2, I(CX).
    #[inline]
    #[must_use]
    pub(crate) const fn index(self) -> u8 {
        self.slot() as u8 >> 1
    }

    /// The current more probable symbol, MPS(CX): 0 or 1.
    #[inline]
    #[must_use]
    pub(crate) const fn mps(self) -> u8 {
        self.0 as u8 & 1
    }

    #[inline(always)]
    const fn slot(self) -> usize {
        (self.0 & SLOT_FIELD) as usize
    }

    /// Qe, aligned with the top of a 64-bit register.
    #[inline(always)]
    pub(super) const fn qe_top(self) -> u64 {
        self.0 & QE_FIELD
    }

    /// Qe as a number.
    #[inline(always)]
    pub(super) const fn qe(self) -> u32 {
        (self.0 >> 48) as u32
    }

    /// Shifts that bring an interval of Qe back to at least 0x8000.
    #[inline(always)]
    pub(super) const fn lower_shift(self) -> u32 {
        (self.0 >> LOWER_SHIFT_SHIFT) as u32 & 15
    }

    /// The contexts after a renormalizing MPS and after an LPS.
    #[inline(always)]
    pub(super) fn successors(self) -> [Self; 2] {
        SUCCESSORS[self.slot()]
    }

    /// `amount / Qe`, rounded down, for `amount < 0x8000`.
    ///
    /// The reciprocal is too large by at most 1, which moves the product by
    /// less than `2^30 / Qe` because `amount * Qe < 2^30`. That is too little to
    /// reach the next integer.
    #[inline(always)]
    pub(super) const fn divide_by_qe(self, amount: u32) -> u32 {
        let reciprocal = (self.0 >> RECIPROCAL_SHIFT) as u32;
        ((amount as u64 * reciprocal as u64) >> RECIPROCAL_BITS) as u32
    }
}

impl Default for MqContext {
    fn default() -> Self {
        Self::INITIAL
    }
}

impl fmt::Debug for MqContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MqContext")
            .field("index", &self.index())
            .field("mps", &self.mps())
            .finish()
    }
}

#[cfg(test)]
#[expect(clippy::similar_names, reason = "names follow T.800")]
mod tests {
    use super::{MqContext, PROBABILITY_ROWS};

    #[test]
    fn every_state_follows_from_its_row() {
        for index in 0..47u8 {
            for mps in 0..2u8 {
                let (qe, nmps, nlps, switch) = PROBABILITY_ROWS[usize::from(index)];
                let cx = MqContext::new(index, mps).unwrap();
                assert_eq!((cx.index(), cx.mps()), (index, mps));
                assert_eq!(cx.qe_top(), u64::from(qe) << 48);
                assert_eq!((cx.qe_top() << cx.lower_shift()).leading_zeros(), 0);
                assert_eq!(cx.lower_shift() + 16, u32::from(qe).leading_zeros());
                let expected = [(nmps, mps), (nlps, mps ^ switch)];
                assert_eq!(
                    cx.successors().map(|next| (next.index(), next.mps())),
                    expected
                );
            }
        }
    }

    #[test]
    fn quotients_are_exact() {
        for index in 0..47 {
            let cx = MqContext::new(index, 0).unwrap();
            let qe = u32::from(PROBABILITY_ROWS[usize::from(index)].0);
            for amount in 0..0x8000 {
                assert_eq!(cx.divide_by_qe(amount), amount / qe, "{amount} / {qe}");
            }
        }
    }

    #[test]
    fn rejects_states_outside_the_table() {
        assert_eq!(MqContext::new(47, 0), None);
        assert_eq!(MqContext::new(255, 1), None);
        assert_eq!(MqContext::new(0, 2), None);
    }

    #[test]
    fn named_states_match_table_d7() {
        assert_eq!(MqContext::new(46, 0), Some(MqContext::UNIFORM));
        assert_eq!(MqContext::new(3, 0), Some(MqContext::RUN_LENGTH));
        assert_eq!(MqContext::new(4, 0), Some(MqContext::ZERO_NEIGHBOURS));
        assert_eq!(MqContext::new(0, 0), Some(MqContext::INITIAL));
        assert_eq!(MqContext::default(), MqContext::INITIAL);
        assert_eq!(core::mem::size_of::<[MqContext; 256]>(), 2048);
    }
}
