// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared JPEG 2000 classic Tier-1 probability and context tables.

/// One JPEG 2000 MQ probability-state transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassicMqState {
    /// Probability estimate.
    pub qe: u32,
    /// Next state after an MPS event.
    pub nmps: u8,
    /// Next state after an LPS event.
    pub nlps: u8,
    /// Whether an LPS event switches the MPS bit.
    pub switch: bool,
}

/// Table C.2 of T.800 as printed: Qe, NMPS, NLPS and SWITCH.
const PROBABILITY_ROWS: [(u32, u8, u8, u8); 47] = [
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

/// MQ values and state transitions from ITU-T T.800 Table C.2.
pub const MQ_STATES: [ClassicMqState; 47] = {
    let mut states = [ClassicMqState {
        qe: 0,
        nmps: 0,
        nlps: 0,
        switch: false,
    }; 47];
    let mut i = 0;
    while i < states.len() {
        let row = PROBABILITY_ROWS[i];
        states[i] = ClassicMqState {
            qe: row.0,
            nmps: row.1,
            nlps: row.2,
            switch: row.3 == 1,
        };
        i += 1;
    }
    states
};

const fn mq_qe_values() -> [u32; 47] {
    let mut values = [0; 47];
    let mut i = 0;
    while i < values.len() {
        values[i] = PROBABILITY_ROWS[i].0;
        i += 1;
    }
    values
}

const fn packed_mq_transitions() -> [u32; 47] {
    let mut values = [0; 47];
    let mut i = 0;
    while i < values.len() {
        let row = PROBABILITY_ROWS[i];
        values[i] = u32::from_le_bytes([row.1, row.2, row.3, 0]);
        i += 1;
    }
    values
}

/// Primitive MQ probability values for device compilers that cannot lower arrays of structs.
pub const MQ_QE_VALUES: [u32; 47] = mq_qe_values();
/// Packed MQ MPS/LPS transitions and switch flag for device lookup tables.
pub const PACKED_MQ_TRANSITION_VALUES: [u32; 47] = packed_mq_transitions();

/// Returns the bit position of the half-bin term used to reconstruct an
/// irreversible coefficient after the final decoded coding pass.
///
/// `None` means there is no non-zero coefficient to reconstruct or the pass
/// count is inconsistent with the number of decoded bitplanes.
pub const fn irreversible_midpoint_bit(
    magnitude: u64,
    decoded_bitplanes: u32,
    number_of_coding_passes: u32,
) -> Option<u32> {
    if magnitude == 0 || decoded_bitplanes == 0 || number_of_coding_passes == 0 {
        return None;
    }

    let final_pass = number_of_coding_passes - 1;
    let decoded_plane = final_pass.div_ceil(3);
    let Some(mut lowest_decoded_bit) = decoded_bitplanes.checked_sub(decoded_plane + 1) else {
        return None;
    };
    if lowest_decoded_bit >= u64::BITS {
        return None;
    }

    // A final significance-propagation pass does not refine coefficients that
    // were already significant. A newly significant coefficient has the
    // current bit set, distinguishing the two cases without decoder state.
    if final_pass % 3 == 1 && magnitude & (1_u64 << lowest_decoded_bit) == 0 {
        lowest_decoded_bit += 1;
    }

    if lowest_decoded_bit < u64::BITS {
        Some(lowest_decoded_bit)
    } else {
        None
    }
}

/// Returns the bit to set in a reversible (5/3) coefficient's magnitude when
/// its code block's coding passes stopped before its lowest bit-planes.
///
/// T.800 E.1.2.2 reconstructs a fully decoded reversible coefficient exactly
/// (Equation E-7) and otherwise as `q ± r·2^(Mb−Nb)` (Equation E-8), with the
/// reconstruction parameter `r` chosen by the decoder (E.1.1.2). With
/// `r = 1/2` and `b` undecoded low bit-planes the offset is `2^(b−1)`, the
/// same placement as [`irreversible_midpoint_bit`], and it stays an integer.
/// The undecoded bits are zero, so setting the returned bit adds the offset.
///
/// `None` means the coefficient is zero, fully decoded, or the pass count is
/// inconsistent with the number of decoded bitplanes; it is then unchanged.
// `#[inline]` exports the MIR the cuda-oxide device compiler needs; rustc
// exports it unprompted only for leaf functions like `irreversible_midpoint_bit`.
#[inline]
pub const fn reversible_midpoint_bit(
    magnitude: u64,
    decoded_bitplanes: u32,
    number_of_coding_passes: u32,
) -> Option<u32> {
    match irreversible_midpoint_bit(magnitude, decoded_bitplanes, number_of_coding_passes) {
        Some(lowest_decoded_bit) if lowest_decoded_bit > 0 => Some(lowest_decoded_bit - 1),
        _ => None,
    }
}

/// Sign-coding context and XOR bit indexed by packed cardinal-neighbor state.
///
/// Each neighbor has two bits: the lower one if it is significant and positive,
/// the upper one if it is significant and negative. The vertical neighbors have
/// the lowest and the highest pair, the horizontal ones those in between. A
/// neighbor with both bits can't be, and its entries are 0.
pub const SIGN_CONTEXT_LOOKUP: [(u8, u8); 256] = {
    let mut table = [(0, 0); 256];
    let mut index = 0;
    while index < table.len() {
        if index & index >> 1 & 0x55 == 0 {
            table[index] = sign_context(
                contribution(index >> 2) + contribution(index >> 4),
                contribution(index) + contribution(index >> 6),
            );
        }
        index += 1;
    }
    table
};

/// What the neighbor in the lowest two bits adds to its contribution in T.800
/// Table D.2.
const fn contribution(neighbors: usize) -> i32 {
    match neighbors & 3 {
        1 => 1,
        2 => -1,
        _ => 0,
    }
}

/// T.800 Table D.3: the context and the XOR bit. The contributions are the sums
/// of two neighbors, and Table D.2 limits them to -1 to 1.
const fn sign_context(horizontal: i32, vertical: i32) -> (u8, u8) {
    match (horizontal.signum(), vertical.signum()) {
        (1, 1) => (13, 0),
        (1, 0) => (12, 0),
        (1, _) => (11, 0),
        (0, 1) => (10, 0),
        (0, 0) => (9, 0),
        // The other half of the table has the same contexts with the XOR bit.
        (0, _) => (10, 1),
        (_, 1) => (11, 1),
        (_, 0) => (12, 1),
        (_, _) => (13, 1),
    }
}

const fn packed_sign_contexts() -> [u16; 256] {
    let mut values = [0; 256];
    let mut index = 0;
    while index < values.len() {
        let (context, xor) = SIGN_CONTEXT_LOOKUP[index];
        values[index] = context as u16 | ((xor as u16) << 8);
        index += 1;
    }
    values
}

/// Packed sign context in the low byte and XOR bit in the high byte.
pub const PACKED_SIGN_CONTEXT_LOOKUP: [u16; 256] = packed_sign_contexts();

/// Zero-coding contexts for LL and LH sub-bands.
///
/// The index of these tables has a bit for each significant neighbor: bits 0
/// and 6 for the vertical ones, 2 and 4 for the horizontal ones, and the odd
/// bits for the diagonal ones.
pub const ZERO_CTX_LL_LH_LOOKUP: [u8; 256] = zero_contexts(Direction::Horizontal);

/// Zero-coding contexts for HL sub-bands.
pub const ZERO_CTX_HL_LOOKUP: [u8; 256] = zero_contexts(Direction::Vertical);

/// Zero-coding contexts for HH sub-bands.
pub const ZERO_CTX_HH_LOOKUP: [u8; 256] = zero_contexts(Direction::Diagonal);

/// The neighbors that a sub-band looks at first.
#[derive(Clone, Copy)]
enum Direction {
    Horizontal,
    Vertical,
    Diagonal,
}

const fn zero_contexts(first: Direction) -> [u8; 256] {
    let mut table = [0; 256];
    let mut index = 0;
    while index < table.len() {
        let vertical = (index & 0x41).count_ones();
        let horizontal = (index & 0x14).count_ones();
        let diagonal = (index & 0xAA).count_ones();
        table[index] = match first {
            Direction::Horizontal => zero_context(horizontal, vertical, diagonal),
            Direction::Vertical => zero_context(vertical, horizontal, diagonal),
            Direction::Diagonal => zero_context_hh(diagonal, horizontal + vertical),
        };
        index += 1;
    }
    table
}

/// The first two columns of T.800 Table D.1, which only swap the directions.
const fn zero_context(along: u32, across: u32, diagonal: u32) -> u8 {
    match (along, across, diagonal) {
        (2, _, _) => 8,
        (1, 1.., _) => 7,
        (1, 0, 1..) => 6,
        (1, 0, 0) => 5,
        (_, 2, _) => 4,
        (_, 1, _) => 3,
        (_, _, 2..) => 2,
        (_, _, 1) => 1,
        (_, _, 0) => 0,
    }
}

/// The last column of T.800 Table D.1.
const fn zero_context_hh(diagonal: u32, others: u32) -> u8 {
    match (diagonal, others) {
        (3.., _) => 8,
        (2, 1..) => 7,
        (2, 0) => 6,
        (1, 2..) => 5,
        (1, 1) => 4,
        (1, 0) => 3,
        (0, 2..) => 2,
        (0, 1) => 1,
        (0, 0) => 0,
    }
}

#[cfg(test)]
mod tests {
    use core::hint::black_box;

    use super::*;

    #[test]
    fn irreversible_midpoint_bit_tracks_the_last_decoded_pass() {
        assert_eq!(irreversible_midpoint_bit(4, 3, 1), Some(2));
        assert_eq!(irreversible_midpoint_bit(2, 3, 2), Some(1));
        assert_eq!(irreversible_midpoint_bit(4, 3, 2), Some(2));
        assert_eq!(irreversible_midpoint_bit(4, 3, 3), Some(1));
    }

    #[test]
    fn irreversible_midpoint_bit_rejects_empty_or_inconsistent_state() {
        assert_eq!(irreversible_midpoint_bit(0, 3, 1), None);
        assert_eq!(irreversible_midpoint_bit(4, 0, 1), None);
        assert_eq!(irreversible_midpoint_bit(4, 3, 0), None);
        assert_eq!(irreversible_midpoint_bit(1, 1, 5), None);
    }

    #[test]
    fn reversible_midpoint_bit_sits_below_the_lowest_decoded_bit() {
        // Three bitplanes allow 1 + 3 * 2 = 7 passes; a complete block is exact.
        assert_eq!(reversible_midpoint_bit(5, 3, 7), None);
        // A final magnitude-refinement pass refines every significant coefficient.
        assert_eq!(reversible_midpoint_bit(4, 3, 6), None);
        // A final significance pass leaves 0b100 unrefined at bit 0 but not 0b001.
        assert_eq!(reversible_midpoint_bit(4, 3, 5), Some(0));
        assert_eq!(reversible_midpoint_bit(1, 3, 5), None);
        // After bit-plane 1's cleanup pass, bit 0 is undecoded.
        assert_eq!(reversible_midpoint_bit(4, 3, 4), Some(0));
        // After the first cleanup pass, bits 1 and 0 are undecoded.
        assert_eq!(reversible_midpoint_bit(4, 3, 1), Some(1));
        assert_eq!(reversible_midpoint_bit(0, 3, 1), None);
        assert_eq!(reversible_midpoint_bit(1, 1, 5), None);
    }

    #[test]
    fn device_tables_match_their_structured_sources_at_runtime() {
        let build_qe: fn() -> [u32; 47] = mq_qe_values;
        let build_transitions: fn() -> [u32; 47] = packed_mq_transitions;
        let build_sign_contexts: fn() -> [u16; 256] = packed_sign_contexts;

        let qe = black_box(build_qe)();
        let transitions = black_box(build_transitions)();
        let sign_contexts = black_box(build_sign_contexts)();

        for (index, state) in MQ_STATES.iter().copied().enumerate() {
            assert_eq!(qe[index], state.qe);
            assert_eq!(
                transitions[index],
                u32::from(state.nmps)
                    | (u32::from(state.nlps) << 8)
                    | (u32::from(state.switch) << 16)
            );
        }
        for (index, (context, xor)) in SIGN_CONTEXT_LOOKUP.iter().copied().enumerate() {
            assert_eq!(
                sign_contexts[index],
                u16::from(context) | (u16::from(xor) << 8)
            );
        }
    }
}
