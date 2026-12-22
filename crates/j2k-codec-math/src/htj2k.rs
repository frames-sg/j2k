// SPDX-License-Identifier: MIT OR Apache-2.0

//! HTJ2K decode limits shared by host launch code and device kernels.

/// Maximum `u16` symbol-scratch entries the cleanup decoder uses for one code
/// block. Host scratch allocations and device scratch views must agree on it.
pub const HT_MAX_SCRATCH: usize = 3096;

/// The MEL coder's run-length exponent `E_MEL[k]` for each state `k`. The
/// encoder and decoder step `k` through these thresholds as runs complete.
pub const MEL_EXPONENTS: [u8; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5];

/// Samples made eligible for significance propagation by each newly
/// significant sample of a 4×4 stripe group.
///
/// Bits are ordered as `4 * column + row`. Each mask includes the sample,
/// the sample below it, and the three nearest samples in the next column.
pub const SIGPROP_SPREAD_MASKS: [u32; 16] = [
    0x33, 0x76, 0xEC, 0xC8, 0x330, 0x760, 0xEC0, 0xC80, 0x3300, 0x7600, 0xEC00, 0xC800, 0x33000,
    0x76000, 0xEC000, 0xC8000,
];
