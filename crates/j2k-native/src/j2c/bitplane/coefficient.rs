// SPDX-License-Identifier: MIT OR Apache-2.0

/// A decoded coefficient: the sign in the top bit, set for negative, and the
/// magnitude in the 63 bits below it.
pub(crate) type Coefficient = u64;

const SIGN: u64 = 1 << 63;

/// Reads a [`Coefficient`].
pub(crate) trait SignMagnitude {
    fn magnitude(&self) -> u64;
    fn get_i64(&self) -> i64;
}

impl SignMagnitude for Coefficient {
    #[inline]
    fn magnitude(&self) -> u64 {
        self & !SIGN
    }

    #[inline]
    fn get_i64(&self) -> i64 {
        let magnitude = self.magnitude().cast_signed();
        if self & SIGN != 0 {
            -magnitude
        } else {
            magnitude
        }
    }
}
