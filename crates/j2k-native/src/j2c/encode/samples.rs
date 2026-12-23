// SPDX-License-Identifier: MIT OR Apache-2.0

use super::MAX_PART1_SAMPLE_BIT_DEPTH;

pub(super) fn raw_pixel_bytes_per_sample(bit_depth: u8) -> Result<usize, &'static str> {
    if bit_depth == 0 || bit_depth > MAX_PART1_SAMPLE_BIT_DEPTH {
        return Err("unsupported bit depth");
    }
    Ok(usize::from(bit_depth).div_ceil(8).max(1))
}

pub(super) fn read_le_sample_value(bytes: &[u8], bit_depth: u8) -> u64 {
    let mut raw = 0_u64;
    for (shift, byte) in bytes.iter().enumerate() {
        raw |= u64::from(*byte) << (shift * 8);
    }
    let mask = (1_u64 << bit_depth) - 1;
    raw & mask
}

pub(super) fn sign_extend_sample(raw: u64, bit_depth: u8) -> i64 {
    let shift = 64 - u32::from(bit_depth);
    i64::from_ne_bytes((raw << shift).to_ne_bytes()) >> shift
}

/// Whether two images have the same samples. Bits above the bit depth don't
/// count.
pub(super) fn native_samples_equal(expected: &[u8], actual: &[u8], bit_depth: u8) -> bool {
    let Ok(sample_bytes) = raw_pixel_bytes_per_sample(bit_depth) else {
        return false;
    };
    let samples = |bytes| {
        <[u8]>::chunks_exact(bytes, sample_bytes)
            .map(|sample| read_le_sample_value(sample, bit_depth))
    };
    expected.len() == actual.len() && samples(expected).eq(samples(actual))
}
