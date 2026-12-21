//! JPEG constants and helpers shared by CPU and device backends.

use core::fmt;

/// Integer forward DCT and quantization of baseline JPEG, the coefficients
/// every baseline encoder backend produces.
pub mod fdct;
/// Integer "slow" inverse DCT (ISLOW): fixed-point constants and the 1-D,
/// pass, and block transforms shared by CPU and device backends.
pub mod idct;
/// Lossless (SOF3) prediction and difference coding.
pub mod lossless;
/// libjpeg's "fancy" (triangle-filter) 2:1 chroma upsampling.
pub mod upsample;
/// Fixed-point JPEG (JFIF) colour conversion, in units of `2^-16`.
pub mod ycbcr;

/// T.81 zigzag order from stream coefficient index to natural 8x8 index.
#[rustfmt::skip]
pub const ZIGZAG: [u8; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// T.81 Annex K.1 luminance quantization table in natural order.
pub const ANNEX_K_LUMA_QUANTIZATION: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// T.81 Annex K.1 chrominance quantization table in natural order.
pub const ANNEX_K_CHROMA_QUANTIZATION: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// Canonical JPEG Huffman table derivation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonicalHuffmanDerivation {
    /// Smallest code for each code length; `i32::MAX` when absent.
    pub min_code: [i32; 17],
    /// Largest code for each code length; `-1` when absent.
    pub max_code: [i32; 17],
    /// Value-index offset for each code length.
    pub val_offset: [i32; 17],
    /// Canonical Huffman code for each value index.
    pub huffcode: [u16; 256],
    /// Canonical Huffman code length for each value index.
    pub huffsize: [u8; 256],
    /// Number of valid entries in `huffcode` and `huffsize`.
    pub huffsize_len: usize,
}

/// Error returned by [`derive_canonical_huffman`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanonicalHuffmanError {
    /// BITS entries describe more than 256 symbols.
    BitsExceedTableCapacity,
    /// BITS counts do not match the supplied HUFFVAL length.
    BitsValuesLenMismatch,
    /// Canonical code assignment overflowed the JPEG 16-bit code space.
    CodeOverflow,
}

impl fmt::Display for CanonicalHuffmanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BitsExceedTableCapacity => f.write_str("BITS exceed table capacity"),
            Self::BitsValuesLenMismatch => f.write_str("BITS do not match HUFFVAL length"),
            Self::CodeOverflow => f.write_str("canonical code overflow"),
        }
    }
}

/// Derive canonical JPEG Huffman codes and slow-path decode bounds from the
/// T.81 DHT `BITS` vector and HUFFVAL length.
///
/// The caller owns the HUFFVAL bytes; this helper derives only the canonical
/// code metadata shared by CPU and device backends.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "JPEG Huffman lengths and value counts are bounded to 16 and 256, which fit every converted integer type"
)]
pub const fn derive_canonical_huffman(
    bits: &[u8; 16],
    values_len: usize,
) -> Result<CanonicalHuffmanDerivation, CanonicalHuffmanError> {
    if values_len > 256 {
        return Err(CanonicalHuffmanError::BitsExceedTableCapacity);
    }

    let mut huffsize = [0u8; 256];
    let mut huffsize_len = 0usize;
    let mut len_minus_1 = 0usize;
    while len_minus_1 < bits.len() {
        let len = (len_minus_1 + 1) as u8;
        let mut remaining = bits[len_minus_1];
        while remaining != 0 {
            if huffsize_len >= values_len || huffsize_len >= huffsize.len() {
                return Err(CanonicalHuffmanError::BitsExceedTableCapacity);
            }
            huffsize[huffsize_len] = len;
            huffsize_len += 1;
            remaining -= 1;
        }
        len_minus_1 += 1;
    }
    if huffsize_len != values_len {
        return Err(CanonicalHuffmanError::BitsValuesLenMismatch);
    }

    let mut huffcode = [0u16; 256];
    let mut code = 0u32;
    let mut si = if huffsize_len == 0 { 0 } else { huffsize[0] };
    let mut idx = 0usize;
    while idx < huffsize_len {
        let size = huffsize[idx];
        while size != si {
            code <<= 1;
            si = si.saturating_add(1);
        }
        if si > 16 || code >= (1u32 << si) {
            return Err(CanonicalHuffmanError::CodeOverflow);
        }
        huffcode[idx] = code as u16;
        code = match code.checked_add(1) {
            Some(next) => next,
            None => return Err(CanonicalHuffmanError::CodeOverflow),
        };
        idx += 1;
    }

    let mut min_code = [i32::MAX; 17];
    let mut max_code = [-1i32; 17];
    let mut val_offset = [0i32; 17];
    let mut cursor = 0usize;
    let mut len_minus_1 = 0usize;
    while len_minus_1 < bits.len() {
        let len = len_minus_1 + 1;
        let count = bits[len_minus_1] as usize;
        if count == 0 {
            len_minus_1 += 1;
            continue;
        }
        min_code[len] = huffcode[cursor] as i32;
        max_code[len] = huffcode[cursor + count - 1] as i32;
        val_offset[len] = cursor as i32 - min_code[len];
        cursor += count;
        len_minus_1 += 1;
    }

    Ok(CanonicalHuffmanDerivation {
        min_code,
        max_code,
        val_offset,
        huffcode,
        huffsize,
        huffsize_len,
    })
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use super::*;
    use alloc::string::ToString;

    #[test]
    fn zigzag_is_a_permutation_of_one_block() {
        let mut seen = [false; 64];
        for &idx in &ZIGZAG {
            assert!(idx < 64);
            assert!(!seen[idx as usize], "duplicate zigzag index {idx}");
            seen[idx as usize] = true;
        }
        assert!(seen.into_iter().all(|entry| entry));
    }

    #[test]
    fn canonical_huffman_derivation_matches_t81_luma_dc_table() {
        let bits = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
        let Ok(canonical) = derive_canonical_huffman(&bits, 12) else {
            panic!("canonical table should derive");
        };

        assert_eq!(canonical.huffsize_len, 12);
        assert_eq!(
            &canonical.huffsize[..12],
            &[2, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9]
        );
        assert_eq!(
            &canonical.huffcode[..12],
            &[0, 2, 3, 4, 5, 6, 14, 30, 62, 126, 254, 510]
        );
        assert_eq!(canonical.min_code[2], 0);
        assert_eq!(canonical.max_code[3], 6);
        assert_eq!(canonical.val_offset[3], -1);
    }

    #[test]
    fn canonical_huffman_derivation_rejects_mismatched_value_count() {
        let bits = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

        assert_eq!(
            derive_canonical_huffman(&bits, 0),
            Err(CanonicalHuffmanError::BitsExceedTableCapacity)
        );
        assert_eq!(
            derive_canonical_huffman(&bits, 2),
            Err(CanonicalHuffmanError::BitsValuesLenMismatch)
        );
    }

    #[test]
    fn canonical_huffman_error_display_is_stable() {
        let errors = [
            CanonicalHuffmanError::BitsExceedTableCapacity,
            CanonicalHuffmanError::BitsValuesLenMismatch,
            CanonicalHuffmanError::CodeOverflow,
        ];
        assert_eq!(
            errors.map(|error| error.to_string()),
            [
                "BITS exceed table capacity",
                "BITS do not match HUFFVAL length",
                "canonical code overflow",
            ]
        );
    }

    #[test]
    fn canonical_huffman_derivation_accepts_complete_decoder_table() {
        let bits = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

        let derived = derive_canonical_huffman(&bits, 2).expect("complete prefix table derives");
        assert_eq!(&derived.huffcode[..2], &[0, 1]);
    }

    #[test]
    fn idct_constants_match_existing_integer_backend() {
        assert_eq!(idct::CONST_BITS, 13);
        assert_eq!(idct::PASS1_BITS, 2);
        assert_eq!(idct::FIX_0_298631336, 2_446);
        assert_eq!(idct::FIX_0_390180644, 3_196);
        assert_eq!(idct::FIX_0_541196100, 4_433);
        assert_eq!(idct::FIX_0_765366865, 6_270);
        assert_eq!(idct::FIX_0_899976223, 7_373);
        assert_eq!(idct::FIX_1_175875602, 9_633);
        assert_eq!(idct::FIX_1_501321110, 12_299);
        assert_eq!(idct::FIX_1_847759065, 15_137);
        assert_eq!(idct::FIX_1_961570560, 16_069);
        assert_eq!(idct::FIX_2_053119869, 16_819);
        assert_eq!(idct::FIX_2_562915447, 20_995);
        assert_eq!(idct::FIX_3_072711026, 25_172);
    }
}
