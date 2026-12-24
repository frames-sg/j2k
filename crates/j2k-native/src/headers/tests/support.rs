// SPDX-License-Identifier: MIT OR Apache-2.0

//! Building input, and a small random number generator.

use crate::headers::segments::{Parsed, SegmentError};
use std::prelude::rust_2021::*;

/// The bytes of a text in hexadecimal digits. Blanks are for the reader.
pub(crate) fn hex(text: &str) -> Vec<u8> {
    let digits: Vec<u32> = text.chars().filter_map(|c| c.to_digit(16)).collect();
    let blanks = text.chars().filter(|c| c.is_whitespace()).count();
    assert_eq!(digits.len() + blanks, text.chars().count(), "{text}");
    assert_eq!(digits.len() % 2, 0, "{text}");
    digits
        .chunks(2)
        .map(|pair| u8::try_from(pair[0] * 16 + pair[1]).unwrap())
        .collect()
}

/// A box with a 32-bit length.
pub(crate) fn boxed(kind: [u8; 4], contents: &[u8]) -> Vec<u8> {
    let length = u32::try_from(contents.len() + 8).unwrap();
    [length.to_be_bytes().as_slice(), &kind, contents].concat()
}

/// Checks that `bytes` are one segment, that every shorter piece has the fault
/// `error`, and that bytes after the segment change nothing. Those stay in
/// `bytes`. Gives the segment.
pub(crate) fn whole<'a, T: Copy + PartialEq + std::fmt::Debug>(
    bytes: &'a mut Vec<u8>,
    error: SegmentError,
    parse: impl Fn(&'a [u8]) -> Result<Parsed<T>, SegmentError>,
) -> T {
    let length = bytes.len();
    bytes.extend([0xFF, 0x90, 1, 2, 3, 4, 5]);
    let bytes: &'a [u8] = bytes;
    let parsed = parse(&bytes[..length]).unwrap();
    assert_eq!(parsed.used, length);
    assert_eq!(parse(bytes), Ok(parsed));
    for cut in 0..length {
        assert_eq!(parse(&bytes[..cut]), Err(error), "cut to {cut} bytes");
    }
    parsed.segment
}

/// `SplitMix64`: enough for tests, and the same on every machine.
pub(crate) struct Random(pub u64);

impl Random {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number below `end`.
    pub(crate) fn below(&mut self, end: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(end).unwrap()).unwrap()
    }

    pub(crate) fn byte(&mut self) -> u8 {
        self.next().to_be_bytes()[0]
    }

    pub(crate) fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
}

/// Fewer rounds under Miri, which is some hundred times slower.
pub(crate) fn rounds(count: usize) -> usize {
    if cfg!(miri) {
        count / 500
    } else {
        count
    }
}
